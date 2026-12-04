"""生成 云深处 X30 + 宇树 AS2-W 轨迹

X30: trot + pace/bound/walk/hop → trajectories/x30/
AS2-W:
  - drive (轮式前进, 腿锁站立) → trajectories/as2w/
  - trot/pace/... 腿式 → trajectories/as2w/{gait}/
"""
import os
import argparse
import numpy as np
from to_go2.config import TOConfig, apply_robot_preset, apply_gait_preset
from to_go2.trajgen import TrajGenerator
from to_go2.kinematics import rot_to_quat

GAIT_SPEEDS = {
    "trot":  [0.3, 0.6, 1.0],
    "pace":  [0.3, 0.6],
    "bound": [0.3, 0.6],
    "walk":  [0.2, 0.4],
    "hop":   [0.3, 0.5],
}
DRIVE_SPEEDS = [0.4, 0.8, 1.2]


def make_cfg(robot, gait, pattern, v):
    cfg = TOConfig(pattern=pattern, v_cmd=v, gait=gait, robot=robot)
    apply_robot_preset(cfg, robot)
    apply_gait_preset(cfg, gait)
    if robot == "x30":
        cfg.swing_apex = max(cfg.swing_apex, 0.10)
        if gait == "hop":
            cfg.hop_apex = max(cfg.hop_apex, 0.10)
            cfg.swing_apex = 0.13
        elif gait == "bound":
            cfg.hop_apex = max(cfg.hop_apex, 0.055)
            cfg.pitch_amp = max(cfg.pitch_amp, 0.11)
    if robot == "as2w":
        cfg.swing_apex = max(cfg.swing_apex, 0.08)
        if gait == "hop":
            cfg.hop_apex = max(cfg.hop_apex, 0.08)
        elif gait == "bound":
            cfg.hop_apex = max(cfg.hop_apex, 0.05)
            cfg.pitch_amp = max(cfg.pitch_amp, 0.10)
    return cfg


def gen_legged(robot, root, gaits, pattern="forward"):
    for gait in gaits:
        out_dir = root if gait == "trot" else os.path.join(root, gait)
        os.makedirs(out_dir, exist_ok=True)
        for v in GAIT_SPEEDS.get(gait, [0.3, 0.6]):
            name = f"{robot}_{gait}_{pattern}_v{v:.1f}.txt"
            path = os.path.join(out_dir, name)
            print(f"\n=== {robot} {gait} v={v:.1f} -> {path} ===")
            cfg = make_cfg(robot, gait, pattern, v)
            tg = TrajGenerator(cfg)
            tg.generate(n_sway_iter=6)
            tg.save_txt(path)
            rl, ra = tg.resid
            print(f"  T={cfg.T_total:.2f}s resid_lin={rl.mean():.3f} resid_ang={ra.mean():.3f}")


def gen_as2w_drive(root, pattern="forward", duration=5.0):
    """轮式前进: 腿锁默认站立, 基座按速度包络平移 (供录制时积分轮角)"""
    os.makedirs(root, exist_ok=True)
    for v in DRIVE_SPEEDS:
        cfg = TOConfig(pattern=pattern, v_cmd=v, gait="trot", robot="as2w")
        apply_robot_preset(cfg, "as2w")
        # 构造伪轨迹时长
        cfg.N_cycles = max(1, int(round((duration - cfg.t_stand0 - cfg.t_stand1) / cfg.T_cycle)))
        dt = cfg.dt
        T = cfg.T_total
        ts = np.arange(0.0, T + 1e-9, dt)
        n = len(ts)
        q = np.tile(cfg.q_stand, 4)
        dq = np.zeros(12)
        quat = rot_to_quat(np.eye(3))
        base = np.zeros((n, 3))
        feet = np.zeros((n, 4, 3))
        contact = np.ones((n, 4))
        forces = np.zeros((n, 12))
        forces[:, 2::3] = cfg.mass * 9.81 / 4.0
        for k, t in enumerate(ts):
            xy = cfg.pos_nom(t)
            base[k] = [xy[0], xy[1], cfg.z_stand]
            for i, lg in enumerate(cfg.leg_order):
                pb = cfg.stand_foot_body(lg)
                feet[k, i] = base[k] + pb
                feet[k, i, 2] = cfg.foot_radius
        name = f"as2w_drive_{pattern}_v{v:.1f}.txt"
        path = os.path.join(root, name)
        lines = [
            "# Unitree AS2-W wheeled drive trajectory (legs locked stand)",
            f"# pattern={pattern} v_cmd={v:.2f} robot=as2w mode=drive",
            f"# dt={dt}",
            "# columns: t | base | quat_wxyz | q12 | dq12 | feet | contact | forces",
        ]
        for k, t in enumerate(ts):
            row = [t, *base[k], *quat, *q, *dq]
            for i in range(4):
                row += list(feet[k, i])
            row += list(contact[k])
            row += list(forces[k])
            lines.append(" ".join(f"{x:.6f}" for x in row))
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"saved drive {path}  T={T:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="*", default=["x30", "as2w"])
    ap.add_argument("--pattern", default="forward")
    args = ap.parse_args()

    if "x30" in args.robots:
        gen_legged("x30", "/home/zju/TO/trajectories/x30", list(GAIT_SPEEDS), args.pattern)
    if "as2w" in args.robots:
        root = "/home/zju/TO/trajectories/as2w"
        gen_as2w_drive(root, args.pattern)
        gen_legged("as2w", root, ["trot", "pace", "walk"], args.pattern)
    print("\ndone")


if __name__ == "__main__":
    main()
