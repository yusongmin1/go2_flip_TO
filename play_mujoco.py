"""MuJoCo 多机器人 / 全数据集运动学回放

用法:
  python3 play_mujoco.py
  python3 play_mujoco.py --dir trajectories --robot a2
  python3 play_mujoco.py --traj trajectories/hop/go2_hop_forward_v0.3.txt

按键:
  [ / ]     上一条 / 下一条轨迹 (当前机器人)
  , / .     上一个 / 下一个机器人 (会重载模型)
  1/2/3/4   直接切 go2 / a2 / x30 / as2w
  R         当前轨迹重播
"""
import argparse
import glob
import os
import time

import numpy as np
import mujoco
import mujoco.viewer
from scipy.interpolate import CubicSpline

from to_go2.config import TOConfig, apply_robot_preset
from to_go2.mujoco_apply import apply_frame, wheel_angles_from_traj
from to_go2.trajgen import load_txt

ROBOTS = ("go2", "a2", "x30", "as2w")

KEY_LEFT_BRACKET = 91   # [
KEY_RIGHT_BRACKET = 93  # ]
KEY_COMMA = 44          # ,
KEY_PERIOD = 46         # .
KEY_R = 82
KEY_1, KEY_2, KEY_3, KEY_4 = 49, 50, 51, 52

CAM_DIST = {"go2": 2.8, "a2": 3.2, "x30": 3.8, "as2w": 3.0}


def infer_robot(path: str) -> str:
    p = os.path.realpath(path).replace("\\", "/")
    base = os.path.basename(p).lower()
    for r in ("as2w", "x30", "go2", "a2"):
        if base.startswith(r + "_"):
            return r
    segs = set(p.split("/"))
    for r in ("as2w", "x30", "a2", "go2"):
        if r in segs:
            return r
    return "go2"


def discover_trajs(traj_dir, extra=None, robot=None):
    """递归收集轨迹; robot=None 时收集全部, 否则只收该机型。"""
    paths, seen = [], set()

    def add(p):
        if not os.path.isfile(p):
            return
        rp = os.path.realpath(p)
        if rp in seen:
            return
        if robot is not None and infer_robot(p) != robot:
            return
        paths.append(p)
        seen.add(rp)

    # 优先顺序: stand → trot 各方向 → 其余
    patterns = [
        "forward", "backward", "left", "right",
        "forward_left", "forward_right", "backward_left", "backward_right",
        "turn_left", "turn_right", "spin_left", "spin_right",
    ]
    preferred = ["go2_stand_2s.txt"]
    v06_only = {
        "forward_left", "forward_right", "backward_left", "backward_right",
        "turn_left", "turn_right",
    }
    for pat in patterns:
        if pat in ("left", "right"):
            speeds = [0.3, 0.5, 0.6]
        elif pat in v06_only:
            speeds = [0.6]
        else:
            speeds = [0.3, 0.6, 1.0]
        preferred += [f"go2_trot_{pat}_v{s:.1f}.txt" for s in speeds]
    for name in preferred:
        add(os.path.join(traj_dir, name))

    # 递归全部 *.txt
    for p in sorted(glob.glob(os.path.join(traj_dir, "**", "*.txt"), recursive=True)):
        add(p)

    if extra:
        for pat in extra:
            matches = sorted(glob.glob(pat)) if any(c in pat for c in "*?[") else [pat]
            for q in matches:
                add(q)

    # 按机器人分组, 组内保留发现顺序 (stand/trot 优先, 其余按路径字顺)
    grouped = {r: [] for r in ROBOTS}
    other = []
    for p in paths:
        r = infer_robot(p)
        (grouped[r] if r in grouped else other).append(p)
    out = []
    for r in ROBOTS:
        out.extend(grouped[r])
    out.extend(other)
    return out


class TrajBank:
    def __init__(self, paths):
        self.paths = list(paths)
        self.names = [os.path.relpath(p, "/home/zju/TO") if p.startswith("/home/zju/TO")
                      else os.path.basename(p) for p in self.paths]
        self.robots = [infer_robot(p) for p in self.paths]
        self._cache = {}
        self.idx = 0

    def __len__(self):
        return len(self.paths)

    def indices_for(self, robot):
        return [i for i, r in enumerate(self.robots) if r == robot]

    def load(self, i, cfg):
        i = i % len(self.paths)
        key = (i, cfg.robot)
        if key not in self._cache:
            traj = load_txt(self.paths[i])
            ts = traj["t"]
            wheels = wheel_angles_from_traj(traj, cfg)
            pack = {
                "traj": traj,
                "ts": ts,
                "T": float(ts[-1]),
                "dt": float(ts[1] - ts[0]) if len(ts) > 1 else 0.02,
                "base": CubicSpline(ts, traj["base_pos"], axis=0),
                "quat": CubicSpline(ts, traj["base_quat"], axis=0),
                "q": CubicSpline(ts, traj["q"], axis=0),
                "wheel": CubicSpline(ts, wheels, axis=0) if wheels is not None else None,
                "robot": self.robots[i],
            }
            self._cache[key] = pack
            print(f"[load] [{i}] {self.names[i]}  robot={self.robots[i]}  "
                  f"T={pack['T']:.2f}s  N={len(ts)}")
        return self._cache[key]

    def name(self):
        return self.names[self.idx]


def make_cfg(robot: str) -> TOConfig:
    cfg = TOConfig(robot=robot)
    apply_robot_preset(cfg, robot)
    return cfg


def play_session(bank, all_paths_by_robot, robot, start_idx, args):
    """播放一个机器人会话; 返回 (next_robot, next_idx, action)
    action: 'quit' | 'switch_robot' | 'continue'
    """
    cfg = make_cfg(robot)
    if args.model and getattr(args, "_model_robot", robot) == robot:
        cfg.mujoco_scene = args.model
    ids = bank.indices_for(robot)
    if not ids:
        print(f"[warn] 无 {robot} 轨迹, 跳过")
        # 切到下一个有数据的机器人
        for r in ROBOTS:
            if all_paths_by_robot.get(r):
                return r, 0, "switch_robot"
        return robot, 0, "quit"

    # start_idx: 在该机器人列表中的下标
    local = int(np.clip(start_idx, 0, len(ids) - 1))
    bank.idx = ids[local]

    model = mujoco.MjModel.from_xml_path(cfg.mujoco_scene)
    model.opt.timestep = cfg.sim_dt
    data = mujoco.MjData(model)

    state = {
        "t_play": 0.0,
        "need_reset": True,
        "action": "continue",  # continue | switch_robot | quit
        "next_robot": robot,
        "next_local": local,
        "wall0": time.perf_counter(),  # 墙钟原点, 用于原速同步
    }
    speed = max(float(getattr(args, "speed", 1.0)), 1e-3)
    # 运动学回放按显示帧率推进即可, 不必跟 500Hz sim_dt
    display_dt = 1.0 / 60.0

    def current_local():
        try:
            return ids.index(bank.idx)
        except ValueError:
            return 0

    def apply_pack(pack, t):
        wq = pack["wheel"](t) if pack["wheel"] is not None else None
        apply_frame(model, data, cfg, pack["base"](t), pack["quat"](t), pack["q"](t), wq)

    def reset_clock(t0=0.0):
        state["t_play"] = t0
        state["wall0"] = time.perf_counter() - t0 / speed
        state["need_reset"] = True

    def select_local(new_local):
        new_local %= len(ids)
        bank.idx = ids[new_local]
        reset_clock(0.0)
        state["next_local"] = new_local
        print(f"traj [{new_local + 1}/{len(ids)}] {bank.name()}")

    def switch_robot(new_robot):
        if new_robot == robot:
            return
        if not all_paths_by_robot.get(new_robot):
            print(f"[skip] {new_robot} 无轨迹")
            return
        state["action"] = "switch_robot"
        state["next_robot"] = new_robot
        state["next_local"] = 0
        print(f"robot -> {new_robot}")

    def on_key(keycode):
        if keycode == KEY_LEFT_BRACKET:
            select_local(current_local() - 1)
        elif keycode == KEY_RIGHT_BRACKET:
            select_local(current_local() + 1)
        elif keycode == KEY_COMMA:
            ri = ROBOTS.index(robot)
            for k in range(1, len(ROBOTS) + 1):
                cand = ROBOTS[(ri - k) % len(ROBOTS)]
                if all_paths_by_robot.get(cand):
                    switch_robot(cand)
                    break
        elif keycode == KEY_PERIOD:
            ri = ROBOTS.index(robot)
            for k in range(1, len(ROBOTS) + 1):
                cand = ROBOTS[(ri + k) % len(ROBOTS)]
                if all_paths_by_robot.get(cand):
                    switch_robot(cand)
                    break
        elif keycode == KEY_1:
            switch_robot("go2")
        elif keycode == KEY_2:
            switch_robot("a2")
        elif keycode == KEY_3:
            switch_robot("x30")
        elif keycode == KEY_4:
            switch_robot("as2w")
        elif keycode == KEY_R:
            reset_clock(0.0)
            print(f"replay {bank.name()}")

    pack = bank.load(bank.idx, cfg)
    apply_pack(pack, 0.0)

    print(f"\n=== robot={robot}  scene={cfg.mujoco_scene}")
    print(f"轨迹数={len(ids)}  当前: {bank.name()}")
    print("按键: [ ] 轨迹 | , . 机器人 | 1 go2  2 a2  3 x30  4 as2w | R 重播")

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.fixedcamid = -1
            viewer.cam.trackbodyid = -1
            viewer.cam.distance = CAM_DIST.get(robot, 3.0)
            viewer.cam.elevation = -18
            viewer.cam.azimuth = 135

        step = 0
        while viewer.is_running():
            if state["action"] == "switch_robot":
                viewer.close()
                break

            pack = bank.load(bank.idx, cfg)
            T = pack["T"]
            if state["need_reset"]:
                apply_pack(pack, 0.0)
                state["need_reset"] = False
                state["wall0"] = time.perf_counter() - state["t_play"] / speed

            # 墙钟对齐: t_play = speed * (now - wall0), 避免 sleep+渲染叠加导致越播越慢
            if args.realtime:
                state["t_play"] = (time.perf_counter() - state["wall0"]) * speed
            else:
                state["t_play"] += display_dt

            t = state["t_play"]
            if args.loop:
                if T > 1e-9 and t >= T:
                    # 循环时重锚定墙钟, 防止 t 无限增大
                    t = t % T
                    state["t_play"] = t
                    state["wall0"] = time.perf_counter() - t / speed
            else:
                t = min(t, T)
            apply_pack(pack, t)

            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.fixedcamid = -1
                viewer.cam.trackbodyid = -1
                viewer.cam.lookat[:] = data.qpos[:3]
                if step % 2 == 0:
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
            # 只睡到下一显示帧, 渲染超时则跳帧追赶 (不再额外拖慢)
            if args.realtime:
                next_wall = state["wall0"] + (t + display_dt) / speed
                delay = next_wall - time.perf_counter()
                if delay > 0.0005:
                    time.sleep(delay)
            step += 1

    if state["action"] == "switch_robot":
        return state["next_robot"], state["next_local"], "switch_robot"
    return robot, current_local(), "quit"


def main():
    parser = argparse.ArgumentParser(description="多机器人 TO 轨迹播放 ([ ] 轨迹, , . 机器人)")
    parser.add_argument("--dir", type=str, default="/home/zju/TO/trajectories")
    parser.add_argument("--traj", type=str, nargs="*", default=None, help="额外/指定轨迹")
    parser.add_argument("--robot", type=str, default=None, choices=list(ROBOTS),
                        help="起始机器人 (默认: 自动选有数据的第一个)")
    parser.add_argument("--model", type=str, default=None, help="覆盖场景 XML (一般不用)")
    parser.add_argument("--mode", choices=["kinematic", "dynamics"], default="kinematic")
    parser.add_argument("--realtime", type=int, default=1, help="1=按墙钟原速播放")
    parser.add_argument("--speed", type=float, default=1.0, help="播放倍速, 如 1.5 / 2")
    parser.add_argument("--loop", type=int, default=1)
    args = parser.parse_args()

    paths = discover_trajs(args.dir, args.traj, robot=None)
    if not paths:
        raise SystemExit(f"未找到轨迹文件: {args.dir}")

    by_robot = {r: [] for r in ROBOTS}
    for p in paths:
        by_robot[infer_robot(p)].append(p)

    print("数据集汇总:")
    for r in ROBOTS:
        print(f"  {r:5s}: {len(by_robot[r]):3d} 条")
    print(f"  合计 : {len(paths):3d} 条")

    bank = TrajBank(paths)

    # 起始机器人
    robot = args.robot
    if robot is None:
        for r in ROBOTS:
            if by_robot[r]:
                robot = r
                break
    if not by_robot.get(robot):
        raise SystemExit(f"机器人 {robot} 无可用轨迹")

    if args.model:
        args._model_robot = robot  # 仅覆盖启动时选中的机型场景

    local = 0
    while True:
        robot, local, action = play_session(bank, by_robot, robot, local, args)
        if action != "switch_robot":
            break


if __name__ == "__main__":
    main()
