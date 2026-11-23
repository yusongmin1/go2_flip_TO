"""MuJoCo sim2sim 播放器 — 多数据集运动学回放, [ ] 切换轨迹

用法:
  python3 play_mujoco.py
  python3 play_mujoco.py --dir trajectories --mode kinematic

按键:
  [  上一个数据集
  ]  下一个数据集
  R  当前轨迹重头播放
"""
import argparse
import glob
import os
import time
import numpy as np
import mujoco
import mujoco.viewer
from scipy.interpolate import CubicSpline
from to_go2.trajgen import load_txt
from to_go2.config import TOConfig


# GLFW key codes
KEY_LEFT_BRACKET = 91   # [
KEY_RIGHT_BRACKET = 93  # ]
KEY_R = 82


class TrajBank:
    """多轨迹缓存 + 样条"""

    def __init__(self, paths):
        self.paths = list(paths)
        self.names = [os.path.basename(p) for p in self.paths]
        self._cache = {}
        self.idx = 0

    def __len__(self):
        return len(self.paths)

    def load(self, i):
        i = i % len(self.paths)
        if i not in self._cache:
            traj = load_txt(self.paths[i])
            ts = traj["t"]
            self._cache[i] = {
                "traj": traj,
                "ts": ts,
                "T": float(ts[-1]),
                "dt": float(ts[1] - ts[0]) if len(ts) > 1 else 0.02,
                "base": CubicSpline(ts, traj["base_pos"], axis=0),
                "quat": CubicSpline(ts, traj["base_quat"], axis=0),
                "q": CubicSpline(ts, traj["q"], axis=0),
            }
            print(f"[load] [{i}] {self.names[i]}  T={self._cache[i]['T']:.2f}s  N={len(ts)}")
        return self._cache[i]

    def current(self):
        return self.load(self.idx)

    def name(self):
        return self.names[self.idx]

    def prev(self):
        self.idx = (self.idx - 1) % len(self.paths)
        return self.current()

    def next(self):
        self.idx = (self.idx + 1) % len(self.paths)
        return self.current()


def discover_trajs(traj_dir, extra=None):
    """按固定顺序发现数据集, 缺省用全部 go2_trot_*.txt"""
    preferred = [
        "go2_trot_forward.txt",
        "go2_trot_backward.txt",
        "go2_trot_left.txt",
        "go2_trot_right.txt",
        "go2_trot_forward_left.txt",
        "go2_trot_forward_right.txt",
        "go2_trot_backward_left.txt",
        "go2_trot_backward_right.txt",
        "go2_trot_turn_left.txt",
        "go2_trot_turn_right.txt",
        "go2_trot_spin_left.txt",
        "go2_trot_spin_right.txt",
    ]
    paths = []
    seen = set()
    for name in preferred:
        p = os.path.join(traj_dir, name)
        if os.path.isfile(p):
            paths.append(p)
            seen.add(os.path.realpath(p))
    # 兼容旧名: 仅当没有 forward 时才加入
    legacy = os.path.join(traj_dir, "go2_trot_to.txt")
    if os.path.isfile(legacy) and os.path.realpath(legacy) not in seen:
        if not any(os.path.basename(p) == "go2_trot_forward.txt" for p in paths):
            paths.insert(0, legacy)
            seen.add(os.path.realpath(legacy))
    for p in sorted(glob.glob(os.path.join(traj_dir, "go2_trot_*.txt"))):
        rp = os.path.realpath(p)
        if rp not in seen and os.path.basename(p) != "go2_trot_to.txt":
            paths.append(p)
            seen.add(rp)
    if extra:
        for p in extra:
            if os.path.isfile(p) and p not in seen:
                paths.append(p)
                seen.add(p)
    return paths


def main():
    parser = argparse.ArgumentParser(description="Go2 sim2sim 多轨迹播放 ([ ] 切换)")
    parser.add_argument("--dir", type=str, default="/home/zju/TO/trajectories")
    parser.add_argument("--traj", type=str, nargs="*", default=None, help="额外/指定轨迹文件")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--mode", choices=["kinematic", "dynamics"], default="kinematic")
    parser.add_argument("--realtime", type=int, default=1)
    parser.add_argument("--loop", type=int, default=1)
    args = parser.parse_args()

    cfg = TOConfig()
    model_path = args.model or cfg.mujoco_scene
    paths = discover_trajs(args.dir, args.traj)
    if not paths:
        raise SystemExit(f"未找到轨迹文件: {args.dir}")

    bank = TrajBank(paths)
    print("数据集列表:")
    for i, n in enumerate(bank.names):
        print(f"  [{i}] {n}")
    print("按键: [ 上一个 | ] 下一个 | R 重播")

    model = mujoco.MjModel.from_xml_path(model_path)
    model.opt.timestep = cfg.sim_dt
    data = mujoco.MjData(model)
    sim_dt = cfg.sim_dt

    state = {
        "t_play": 0.0,       # 当前轨迹播放时间
        "need_reset": True,  # 切换后重置
        "msg": "",
    }

    def apply_traj(pack, t):
        qz = pack["quat"](t)
        data.qpos[:3] = pack["base"](t)
        data.qpos[3:7] = qz / np.linalg.norm(qz)
        data.qpos[7:19] = pack["q"](t)

    def on_key(keycode):
        if keycode == KEY_LEFT_BRACKET:
            bank.prev()
            state["t_play"] = 0.0
            state["need_reset"] = True
            state["msg"] = f"<- [{bank.idx}] {bank.name()}"
            print(state["msg"])
        elif keycode == KEY_RIGHT_BRACKET:
            bank.next()
            state["t_play"] = 0.0
            state["need_reset"] = True
            state["msg"] = f"-> [{bank.idx}] {bank.name()}"
            print(state["msg"])
        elif keycode == KEY_R:
            state["t_play"] = 0.0
            state["need_reset"] = True
            print(f"replay [{bank.idx}] {bank.name()}")

    pack = bank.current()
    apply_traj(pack, 0.0)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        # MuJoCo 默认 [ ] 会 Cycle cameras; 模型含 pie_head_depth 固定相机,
        # 一按 ] 就会切进头部相机把自由视角锁死. 这里强制保持 FREE, 不改 lookat.
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.fixedcamid = -1
            viewer.cam.trackbodyid = -1

        step = 0
        while viewer.is_running():
            pack = bank.current()
            T = pack["T"]
            if state["need_reset"]:
                apply_traj(pack, 0.0)
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                state["need_reset"] = False

            t = state["t_play"]
            if args.loop:
                t = t % T
            else:
                t = min(t, T)

            if args.mode == "kinematic":
                q_prev = data.qpos[7:19].copy()
                apply_traj(pack, t)
                data.qvel[:3] = (pack["base"](min(t + sim_dt, T)) - data.qpos[:3]) / sim_dt
                data.qvel[6:18] = (data.qpos[7:19] - q_prev) / sim_dt
                mujoco.mj_forward(model, data)
            else:
                q_prev = data.qpos[7:19].copy()
                apply_traj(pack, t)
                data.qvel[:3] = 0
                data.qvel[6:18] = (data.qpos[7:19] - q_prev) / sim_dt
                mujoco.mj_step(model, data)

            # [ ] 与 MuJoCo「Cycle cameras」冲突, 每帧强制回 FREE, 不改 lookat/方位
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.fixedcamid = -1
                viewer.cam.trackbodyid = -1
                if step % 10 == 0:
                    viewer.user_scn.ngeom = 44
                    tt = np.linspace(max(t - 1.2, 0), min(t + 1.2, T), 40)
                    for j, tv in enumerate(tt):
                        p = pack["base"](tv)
                        mujoco.mjv_initGeom(
                            viewer.user_scn.geoms[j], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.012, 0.012, 0.012]), p,
                            np.eye(3).flatten(), np.array([0.2, 0.6, 0.9, 0.5]),
                        )
                    traj = pack["traj"]
                    ki = min(int(t / pack["dt"]), len(pack["ts"]) - 1)
                    ct = traj["contact"][ki]
                    for i in range(4):
                        ft = traj["feet"][ki, i]
                        color = (np.array([0.9, 0.2, 0.2, 0.9]) if ct[i] > 0.5
                                 else np.array([0.9, 0.9, 0.2, 0.4]))
                        mujoco.mjv_initGeom(
                            viewer.user_scn.geoms[40 + i], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.02, 0.02, 0.02]), ft,
                            np.eye(3).flatten(), color,
                        )

            viewer.sync()
            if args.realtime and step % 4 == 0:
                time.sleep(sim_dt * 4 * 0.9)
            state["t_play"] += sim_dt
            step += 1


if __name__ == "__main__":
    main()
