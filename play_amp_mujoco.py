"""MuJoCo 播放转换后的 AMP mocap 数据集 (datasets/*.txt)

按键:
  [  上一个
  ]  下一个
  R  重播当前

用法:
  python3 play_amp_mujoco.py
  python3 play_amp_mujoco.py --dir datasets --motion datasets/go2_trot_forward_v0.6.txt
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import mujoco
import mujoco.viewer

KEY_LEFT_BRACKET = 91
KEY_RIGHT_BRACKET = 93
KEY_R = 82


def quat_xyzw_to_wxyz(q):
    x, y, z, w = q
    return np.array([w, x, y, z])


def load_amp(path):
    with open(path) as f:
        j = json.load(f)
    frames = np.asarray(j["Frames"], dtype=float)
    dt = float(j["FrameDuration"])
    return {
        "frames": frames,
        "dt": dt,
        "T": (len(frames) - 1) * dt,
        "name": os.path.basename(path),
    }


def discover(amp_dir):
    preferred = ["go2_stand_2s.txt"]
    patterns = [
        "forward", "backward", "left", "right",
        "forward_left", "forward_right", "backward_left", "backward_right",
        "turn_left", "turn_right", "spin_left", "spin_right",
    ]
    speeds_default = [0.3, 0.6, 1.0]
    speeds_lateral = [0.3, 0.5, 0.6]
    for p in patterns:
        speeds = speeds_lateral if p in ("left", "right") else speeds_default
        preferred += [f"go2_trot_{p}_v{s:.1f}.txt" for s in speeds]
    paths, seen = [], set()
    for name in preferred:
        p = os.path.join(amp_dir, name)
        if os.path.isfile(p):
            paths.append(p)
            seen.add(os.path.realpath(p))
    for p in sorted(glob.glob(os.path.join(amp_dir, "go2_*.txt"))):
        if os.path.realpath(p) not in seen:
            paths.append(p)
    return paths


def apply_frame(data, frame):
    """frame: 49-dim AMP layout"""
    root_pos = frame[0:3]
    root_quat_wxyz = quat_xyzw_to_wxyz(frame[3:7])
    q = frame[7:19]
    data.qpos[:3] = root_pos
    data.qpos[3:7] = root_quat_wxyz / (np.linalg.norm(root_quat_wxyz) + 1e-12)
    data.qpos[7:19] = q
    # 速度 (可选, 动力学模式用)
    data.qvel[:3] = frame[31:34]
    data.qvel[3:6] = frame[34:37]
    data.qvel[6:18] = frame[37:49]


def main():
    parser = argparse.ArgumentParser(description="播放 AMP 格式 mocap 数据集")
    parser.add_argument("--dir", default="/home/zju/TO/datasets")
    parser.add_argument("--motion", nargs="*", default=None)
    parser.add_argument("--model", default="/home/zju/TO/models/scene_go2_flat.xml")
    parser.add_argument("--realtime", type=int, default=1)
    parser.add_argument("--loop", type=int, default=1)
    args = parser.parse_args()

    paths = args.motion if args.motion else discover(args.dir)
    if not paths:
        raise SystemExit(f"未找到 AMP 数据: {args.dir}")

    bank = [load_amp(p) for p in paths]
    idx = {"i": 0, "t": 0.0, "reset": True}

    print("AMP 数据集:")
    for i, m in enumerate(bank):
        print(f"  [{i}] {m['name']}  T={m['T']:.2f}s  dt={m['dt']:.3f}s  N={len(m['frames'])}")
    print("按键: [ 上一个 | ] 下一个 | R 重播")

    def on_key(keycode):
        if keycode == KEY_LEFT_BRACKET:
            idx["i"] = (idx["i"] - 1) % len(bank)
            idx["t"] = 0.0
            idx["reset"] = True
            print(f"<- [{idx['i']}] {bank[idx['i']]['name']}")
        elif keycode == KEY_RIGHT_BRACKET:
            idx["i"] = (idx["i"] + 1) % len(bank)
            idx["t"] = 0.0
            idx["reset"] = True
            print(f"-> [{idx['i']}] {bank[idx['i']]['name']}")
        elif keycode == KEY_R:
            idx["t"] = 0.0
            idx["reset"] = True
            print(f"replay [{idx['i']}] {bank[idx['i']]['name']}")

    model = mujoco.MjModel.from_xml_path(args.model)
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)
    apply_frame(data, bank[0]["frames"][0])
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.fixedcamid = -1
            viewer.cam.trackbodyid = -1

        step = 0
        while viewer.is_running():
            m = bank[idx["i"]]
            frames, dt, T = m["frames"], m["dt"], m["T"]
            if idx["reset"]:
                apply_frame(data, frames[0])
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                idx["reset"] = False

            t = idx["t"] % T if args.loop else min(idx["t"], T)
            # 线性插值帧
            u = t / dt
            i0 = int(np.floor(u))
            i1 = min(i0 + 1, len(frames) - 1)
            i0 = min(i0, len(frames) - 1)
            a = u - i0
            fr = (1 - a) * frames[i0] + a * frames[i1]

            apply_frame(data, fr)
            mujoco.mj_forward(model, data)

            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.fixedcamid = -1
                viewer.cam.trackbodyid = -1

            viewer.sync()
            if args.realtime and step % 2 == 0:
                time.sleep(0.002 * 2 * 0.9)
            idx["t"] += 0.002
            step += 1


if __name__ == "__main__":
    main()
