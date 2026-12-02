"""录制 X30 / AS2-W 视频 → results/videos/{robot}/"""
import argparse
import glob
import os
import numpy as np
import mujoco
import imageio.v2 as imageio
from scipy.interpolate import CubicSpline
from to_go2.trajgen import load_txt
from to_go2.config import TOConfig, apply_robot_preset
from to_go2.mujoco_apply import apply_frame, wheel_angles_from_traj

ROOT_T = "/home/zju/TO/trajectories"
ROOT_V = "/home/zju/TO/results/videos"


def render_one(traj_path, out_mp4, cfg, width=640, height=480, fps=50, cam_dist=3.5):
    traj = load_txt(traj_path)
    ts = traj["t"]
    T = float(ts[-1])
    base_s = CubicSpline(ts, traj["base_pos"], axis=0)
    quat_s = CubicSpline(ts, traj["base_quat"], axis=0)
    q_s = CubicSpline(ts, traj["q"], axis=0)
    wheels = wheel_angles_from_traj(traj, cfg)
    wheel_s = CubicSpline(ts, wheels, axis=0) if wheels is not None else None

    model = mujoco.MjModel.from_xml_path(cfg.mujoco_scene)
    model.opt.timestep = 0.002
    model.vis.global_.offwidth = max(width, int(model.vis.global_.offwidth))
    model.vis.global_.offheight = max(height, int(model.vis.global_.offheight))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=width)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = cam_dist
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
            wq = wheel_s(t) if wheel_s is not None else None
            apply_frame(model, data, cfg, base_s(t), quat_s(t), q_s(t), wq)
            cam.lookat[:] = data.qpos[:3]
            renderer.update_scene(data, camera=cam)
            writer.append_data(renderer.render())
    finally:
        writer.close()
        renderer.close()
    print(f"  saved {out_mp4} ({n_frames} frames)")


def collect_trajs(robot):
    root = os.path.join(ROOT_T, robot)
    paths = sorted(glob.glob(os.path.join(root, f"{robot}_*.txt")))
    paths += sorted(glob.glob(os.path.join(root, "*", f"{robot}_*.txt")))
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="*", default=["x30", "as2w"])
    ap.add_argument("--fps", type=int, default=50)
    args = ap.parse_args()

    for robot in args.robots:
        cfg = TOConfig()
        apply_robot_preset(cfg, robot)
        paths = collect_trajs(robot)
        if not paths:
            print(f"[skip] no traj for {robot}")
            continue
        print(f"\n=== record {robot}: {len(paths)} ===")
        cam_dist = 3.8 if robot == "x30" else 3.0
        for p in paths:
            rel = os.path.relpath(p, os.path.join(ROOT_T, robot))
            out_dir = os.path.join(ROOT_V, robot, os.path.dirname(rel))
            os.makedirs(out_dir, exist_ok=True)
            out = os.path.join(out_dir, os.path.splitext(os.path.basename(p))[0] + ".mp4")
            render_one(p, out, cfg, fps=args.fps, cam_dist=cam_dist)
    print("\ndone")


if __name__ == "__main__":
    main()
