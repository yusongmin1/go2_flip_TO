"""录制 Unitree A2 各步态视频

输出: results/videos/a2/{gait}/*.mp4  与 results/videos/a2/*.mp4 (trot)
"""
import argparse
import glob
import os
import numpy as np
import mujoco
import imageio.v2 as imageio
from scipy.interpolate import CubicSpline
from to_go2.trajgen import load_txt
from to_go2.config import TOConfig, apply_robot_preset

TRAJ_ROOT = "/home/zju/TO/trajectories/a2"
VID_ROOT = "/home/zju/TO/results/videos/a2"
GAITS = ("trot", "pace", "bound", "walk", "hop")


def render_traj(traj_path, out_mp4, model_path, width=640, height=480, fps=50):
    traj = load_txt(traj_path)
    ts = traj["t"]
    T = float(ts[-1])
    base_s = CubicSpline(ts, traj["base_pos"], axis=0)
    quat_s = CubicSpline(ts, traj["base_quat"], axis=0)
    q_s = CubicSpline(ts, traj["q"], axis=0)

    model = mujoco.MjModel.from_xml_path(model_path)
    model.opt.timestep = 0.002
    model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(height, model.vis.global_.offheight)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=width)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = 3.2
    cam.elevation = -18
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
    ap.add_argument("--fps", type=int, default=50)
    args = ap.parse_args()

    cfg = TOConfig()
    apply_robot_preset(cfg, "a2")
    model_path = cfg.mujoco_scene

    for gait in args.gaits:
        traj_dir = TRAJ_ROOT if gait == "trot" else os.path.join(TRAJ_ROOT, gait)
        vid_dir = VID_ROOT if gait == "trot" else os.path.join(VID_ROOT, gait)
        os.makedirs(vid_dir, exist_ok=True)
        paths = sorted(glob.glob(os.path.join(traj_dir, f"a2_{gait}_*.txt")))
        if not paths:
            print(f"[skip] no traj in {traj_dir}")
            continue
        print(f"\n=== A2 record {gait}: {len(paths)} files ===")
        for p in paths:
            out = os.path.join(vid_dir, os.path.splitext(os.path.basename(p))[0] + ".mp4")
            render_traj(p, out, model_path, fps=args.fps)
    print("\ndone")


if __name__ == "__main__":
    main()
