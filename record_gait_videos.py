"""离屏录制各步态轨迹视频 (mp4)

用法:
  python3 record_gait_videos.py
  python3 record_gait_videos.py --gaits pace hop --fps 50

输出:
  results/videos/{gait}/go2_{gait}_forward_v*.mp4
"""
import argparse
import glob
import os
import numpy as np
import mujoco
import imageio.v2 as imageio
from scipy.interpolate import CubicSpline
from to_go2.trajgen import load_txt
from to_go2.config import TOConfig

GAITS = ("pace", "bound", "walk", "hop")
TRAJ_ROOT = "/home/zju/TO/trajectories"
VID_ROOT = "/home/zju/TO/results/videos"


def render_traj(traj_path, out_mp4, model_path, width=640, height=480, fps=50):
    traj = load_txt(traj_path)
    ts = traj["t"]
    T = float(ts[-1])
    base_s = CubicSpline(ts, traj["base_pos"], axis=0)
    quat_s = CubicSpline(ts, traj["base_quat"], axis=0)
    q_s = CubicSpline(ts, traj["q"], axis=0)

    model = mujoco.MjModel.from_xml_path(model_path)
    model.opt.timestep = 0.002
    # 离屏缓冲需 ≥ 输出分辨率
    model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(height, model.vis.global_.offheight)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=width)

    # 跟随机身的自由相机
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = 2.2
    cam.elevation = -20
    cam.azimuth = 135

    dt = 1.0 / fps
    n_frames = int(np.floor(T / dt)) + 1
    writer = imageio.get_writer(
        out_mp4, fps=fps, codec="libx264", quality=8,
        pixelformat="yuv420p", macro_block_size=None,
    )
    try:
        for i in range(n_frames):
            t = min(i * dt, T)
            data.qpos[:3] = base_s(t)
            qz = quat_s(t)
            data.qpos[3:7] = qz / np.linalg.norm(qz)
            data.qpos[7:19] = q_s(t)
            data.qvel[:] = 0
            mujoco.mj_forward(model, data)

            cam.lookat[:] = data.qpos[:3]
            renderer.update_scene(data, camera=cam)
            writer.append_data(renderer.render())
    finally:
        writer.close()
        renderer.close()
    print(f"  saved {out_mp4}  ({n_frames} frames, T={T:.2f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaits", nargs="*", default=list(GAITS))
    ap.add_argument("--traj-root", default=TRAJ_ROOT)
    ap.add_argument("--vid-root", default=VID_ROOT)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    cfg = TOConfig()
    model_path = cfg.mujoco_scene

    for gait in args.gaits:
        traj_dir = os.path.join(args.traj_root, gait)
        vid_dir = os.path.join(args.vid_root, gait)
        os.makedirs(vid_dir, exist_ok=True)
        paths = sorted(glob.glob(os.path.join(traj_dir, f"go2_{gait}_*.txt")))
        if not paths:
            print(f"[skip] no traj in {traj_dir}")
            continue
        print(f"\n=== record {gait}: {len(paths)} files ===")
        for p in paths:
            name = os.path.splitext(os.path.basename(p))[0] + ".mp4"
            out = os.path.join(vid_dir, name)
            render_traj(p, out, model_path, args.width, args.height, args.fps)
    print("\ndone")


if __name__ == "__main__":
    main()
