"""将 TO 轨迹转换为 My_unitree_go2_gym AMP mocap JSON 格式

- 掐掉头尾各 1s (过短轨迹不裁剪)
- 50Hz (FrameDuration=0.02), 与原始 TO 轨迹一致, AMPLoader 可按 FrameDuration 正常读取
- 输出目录: datasets/

帧布局 (49 维, 与 AMPLoader 一致):
  root_pos(3) | root_rot_xyzw(4) | joint_pos(12) | foot_pos_local(12)
  | lin_vel(3) | ang_vel(3) | joint_vel(12)
"""
import json
import os
import glob
import numpy as np
from to_go2.trajgen import load_txt
from to_go2.kinematics import quat_to_rot

OUT_DIR = "/home/zju/TO/datasets"
TRIM = 1.0  # 头尾各裁剪秒数
FRAME_DT = 0.02  # 50 Hz


def wxyz_to_xyzw(q):
    w, x, y, z = q
    return np.array([x, y, z, w])


def ang_vel_from_quat(quat_wxyz, dt):
    """由相邻四元数估计角速度 (世界系)"""
    n = len(quat_wxyz)
    w = np.zeros((n, 3))
    for i in range(n):
        i0 = max(i - 1, 0)
        i1 = min(i + 1, n - 1)
        q0 = quat_wxyz[i0] / np.linalg.norm(quat_wxyz[i0])
        q1 = quat_wxyz[i1] / np.linalg.norm(quat_wxyz[i1])
        if np.dot(q0, q1) < 0:
            q1 = -q1
        # q_err = q1 * conj(q0) in wxyz
        w0, x0, y0, z0 = q0
        w1, x1, y1, z1 = q1
        # conj(q0)=(w0,-x0,-y0,-z0); q1*conj(q0)
        we = w1 * w0 + x1 * x0 + y1 * y0 + z1 * z0
        xe = w1 * (-x0) + x1 * w0 + y1 * (-z0) - z1 * (-y0)
        ye = w1 * (-y0) - x1 * (-z0) + y1 * w0 + z1 * (-x0)
        ze = w1 * (-z0) + x1 * (-y0) - y1 * (-x0) + z1 * w0
        # 2 * imag / dt_span, small-angle
        denom = max((i1 - i0) * dt, 1e-9)
        # ensure we >= 0 for shortest path
        if we < 0:
            xe, ye, ze, we = -xe, -ye, -ze, -we
        w[i] = 2.0 * np.array([xe, ye, ze]) / denom
    return w


def to_amp_frames(d):
    t = d["t"]
    dt = float(t[1] - t[0]) if len(t) > 1 else FRAME_DT
    base = d["base_pos"]
    quat = d["base_quat"]  # wxyz
    q = d["q"]
    dq = d["dq"]
    feet_w = d["feet"]  # (N,4,3)

    N = len(t)
    foot_local = np.zeros((N, 12))
    for i in range(N):
        R = quat_to_rot(quat[i])
        for j in range(4):
            foot_local[i, 3 * j:3 * j + 3] = R.T @ (feet_w[i, j] - base[i])

    lin_vel = np.gradient(base, dt, axis=0)
    ang_vel = ang_vel_from_quat(quat, dt)

    frames = []
    for i in range(N):
        row = np.concatenate([
            base[i],
            wxyz_to_xyzw(quat[i]),
            q[i],
            foot_local[i],
            lin_vel[i],
            ang_vel[i],
            dq[i],
        ])
        assert row.shape[0] == 49
        frames.append([float(f"{v:.6f}") for v in row])
    return frames, dt


def trim_traj(d, trim=TRIM):
    t = d["t"]
    T = float(t[-1] - t[0])
    if T <= 2 * trim + 0.4:
        # 过短不裁 (如 stand 2s)
        return d, False
    t0, t1 = t[0] + trim, t[-1] - trim
    m = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
    out = {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(t) else v) for k, v in d.items()}
    # feet already sliced if same length
    return out, True


def convert_one(src_path, out_path):
    d = load_txt(src_path)
    d, trimmed = trim_traj(d)
    frames, dt = to_amp_frames(d)
    # 若原始不是精确 50Hz, 仍写实际 dt; 我们的轨迹是 0.02
    motion = {
        "LoopMode": "Wrap",
        "FrameDuration": float(f"{dt:.6f}"),
        "EnableCycleOffsetPosition": True,
        "EnableCycleOffsetRotation": True,
        "MotionWeight": 0.5,
        "Frames": frames,
    }
    with open(out_path, "w") as f:
        json.dump(motion, f, indent=2)
        f.write("\n")
    dur = (len(frames) - 1) * dt
    return len(frames), dur, trimmed, dt


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    srcs = sorted(glob.glob("/home/zju/TO/trajectories/go2_*.txt"))
    srcs = [p for p in srcs if os.path.basename(p) != "go2_trot_to.txt"]
    print(f"convert {len(srcs)} files -> {OUT_DIR}  (50Hz, trim ±{TRIM}s)")
    for src in srcs:
        name = os.path.basename(src)
        out = os.path.join(OUT_DIR, name)
        n, dur, trimmed, dt = convert_one(src, out)
        tag = "trimmed" if trimmed else "no-trim"
        print(f"  {name}: N={n} T={dur:.2f}s dt={dt:.3f} [{tag}]")
    print("done")


if __name__ == "__main__":
    main()
