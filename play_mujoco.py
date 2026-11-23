"""MuJoCo 播放器 — 运动学回放 TO 轨迹 (无控制, 用于模仿学习)

用法:
  python3 play_mujoco.py                          # 默认轨迹
  python3 play_mujoco.py --traj trajectories/go2_trot_to.txt --mode kinematic
  python3 play_mujoco.py --mode dynamics          # 动力学模式(足端有真实接触)
  python3 play_mujoco.py --export export.npz      # 顺便导出 50Hz 仿真观测序列

mode:
  kinematic — 直接覆写 qpos, 机器人严格贴轨迹(基座晃动=0)
  dynamics  — 覆写 qpos+qvel 后 mj_step, 接触力真实, 仍无控制器
"""
import argparse
import time
import numpy as np
import mujoco
import mujoco.viewer
from scipy.interpolate import CubicSpline
from to_go2.trajgen import load_txt
from to_go2.config import TOConfig


def main():
    parser = argparse.ArgumentParser(description="Go2 TO 轨迹运动学回放 (模仿学习用)")
    parser.add_argument("--traj", type=str, default="/home/zju/TO/trajectories/go2_trot_to.txt")
    parser.add_argument("--model", type=str, default=None, help="MuJoCo 场景 xml")
    parser.add_argument("--mode", choices=["kinematic", "dynamics"], default="kinematic")
    parser.add_argument("--realtime", type=int, default=1)
    parser.add_argument("--loop", type=int, default=1)
    parser.add_argument("--export", type=str, default=None, help="导出观测 npz 路径")
    args = parser.parse_args()

    cfg = TOConfig()
    model_path = args.model or cfg.mujoco_scene
    traj = load_txt(args.traj)
    ts = traj["t"]
    T_total = ts[-1]

    model = mujoco.MjModel.from_xml_path(model_path)
    model.opt.timestep = cfg.sim_dt
    data = mujoco.MjData(model)

    base_spline = CubicSpline(ts, traj["base_pos"], axis=0)
    quat_spline = CubicSpline(ts, traj["base_quat"], axis=0)
    q_spline = CubicSpline(ts, traj["q"], axis=0)
    dq_spline = q_spline.derivative()

    def set_qpos(t):
        qz = quat_spline(t)
        data.qpos[:3] = base_spline(t)
        data.qpos[3:7] = qz / np.linalg.norm(qz)
        data.qpos[7:19] = q_spline(t)

    # 初始
    set_qpos(0.0)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)

    sim_dt = cfg.sim_dt
    export_rows = [] if args.export else None

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 3.5
        viewer.cam.azimuth = 95
        viewer.cam.elevation = -22
        viewer.cam.lookat[:] = np.array([1.4, -0.3, 0.35])

        step = 0
        while viewer.is_running():
            t_wall = step * sim_dt
            t = t_wall % T_total if args.loop else min(t_wall, T_total)

            if args.mode == "kinematic":
                q_prev = data.qpos[7:19].copy()
                set_qpos(t)
                data.qvel[:3] = (base_spline(min(t + sim_dt, T_total)) - data.qpos[:3]) / sim_dt
                data.qvel[6:18] = (data.qpos[7:19] - q_prev) / sim_dt
                mujoco.mj_forward(model, data)
            else:
                q_prev = data.qpos[7:19].copy()
                set_qpos(t)
                data.qvel[:3] = 0
                data.qvel[6:18] = (data.qpos[7:19] - q_prev) / sim_dt
                mujoco.mj_step(model, data)

            # 导出 50Hz 观测
            if export_rows is not None and step % int(0.02 / sim_dt) == 0:
                export_rows.append(np.concatenate([
                    [t], data.qpos[:7], data.qpos[7:19], dq_spline(min(t, T_total)),
                    data.qvel[3:6],
                ]))

            # 可视化: 参考质心线(蓝) + 支撑锚点(红)
            if step % 10 == 0:
                with viewer.lock():
                    viewer.user_scn.ngeom = 44
                    tt = np.linspace(max(t - 1.2, 0), min(t + 1.2, T_total), 40)
                    for j, tv in enumerate(tt):
                        p = base_spline(tv)
                        mujoco.mjv_initGeom(viewer.user_scn.geoms[j], mujoco.mjtGeom.mjGEOM_SPHERE,
                                            np.array([0.012, 0.012, 0.012]), p,
                                            np.eye(3).flatten(), np.array([0.2, 0.6, 0.9, 0.5]))
                    ct = traj["contact"][min(int(t / cfg.dt), len(ts) - 1)]
                    for i in range(4):
                        ft = traj["feet"][min(int(t / cfg.dt), len(ts) - 1), i]
                        color = np.array([0.9, 0.2, 0.2, 0.9]) if ct[i] > 0.5 else np.array([0.9, 0.9, 0.2, 0.4])
                        mujoco.mjv_initGeom(viewer.user_scn.geoms[40 + i], mujoco.mjtGeom.mjGEOM_SPHERE,
                                            np.array([0.02, 0.02, 0.02]), ft,
                                            np.eye(3).flatten(), color)

            viewer.sync()
            if args.realtime and step % 4 == 0:
                time.sleep(sim_dt * 4 * 0.9)
            step += 1

    if export_rows:
        arr = np.array(export_rows)
        np.savez(args.export, t=arr[:, 0], qpos=arr[:, 1:8], q=arr[:, 8:20],
                 dq=arr[:, 20:32], base_angvel=arr[:, 32:35])
        print(f"导出 {arr.shape[0]} 帧观测 -> {args.export}")


if __name__ == "__main__":
    main()
