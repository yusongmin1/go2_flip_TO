"""生成全部方向 × 速度档轨迹

- 一般动作: 0.3 / 0.6 / 1.0 m/s
- 横移 left/right: 0.3 / 0.5 / 0.6 m/s
均从 0 平滑加速; 结尾归位 go2 home 默认站立。
命名: go2_trot_{pattern}_v{v}.txt
"""
import os
import glob
import shutil
from to_go2.config import TOConfig
from to_go2.trajgen import TrajGenerator

PATTERNS = [
    "forward",
    "backward",
    "left",
    "right",
    "forward_left",
    "forward_right",
    "backward_left",
    "backward_right",
    "turn_left",
    "turn_right",
    "spin_left",
    "spin_right",
]

SPEEDS_DEFAULT = [0.3, 0.6, 1.0]
SPEEDS_LATERAL = [0.3, 0.5, 0.6]  # 仅横移
# 斜向 / 转弯: 只保留一档 0.6
SPEEDS_SINGLE = [0.6]
PATTERNS_V06_ONLY = {
    "forward_left", "forward_right",
    "backward_left", "backward_right",
    "turn_left", "turn_right",
}


def speeds_for(pattern):
    if pattern in PATTERNS_V06_ONLY:
        return SPEEDS_SINGLE
    if pattern in ("left", "right"):
        return SPEEDS_LATERAL
    return SPEEDS_DEFAULT


def fname(pattern, v):
    return f"go2_trot_{pattern}_v{v:.1f}.txt"


def main():
    out_dir = "/home/zju/TO/trajectories"
    os.makedirs(out_dir, exist_ok=True)

    # 删除将要被替换的横移旧档 (如 v1.0)
    for pattern in ("left", "right"):
        for p in glob.glob(os.path.join(out_dir, f"go2_trot_{pattern}_v*.txt")):
            os.remove(p)
            print(f"removed {os.path.basename(p)}")

    # 斜向/转弯只留 v0.6: 清掉其它速度档
    for pattern in PATTERNS_V06_ONLY:
        for p in glob.glob(os.path.join(out_dir, f"go2_trot_{pattern}_v*.txt")):
            if "_v0.6.txt" not in os.path.basename(p):
                os.remove(p)
                print(f"removed {os.path.basename(p)}")

    for pattern in PATTERNS:
        for v in speeds_for(pattern):
            name = fname(pattern, v)
            print(f"\n=== {pattern} v_cmd={v:.1f}m/s -> {name} ===")
            cfg = TOConfig(pattern=pattern, v_cmd=v)
            if pattern.startswith("turn"):
                cfg.N_cycles = 16
                cfg.turn_radius = 0.50
            elif pattern.startswith("spin"):
                cfg.N_cycles = 14
                # 高角速度步幅由 stroke_eff 上限约束, 步频与普通 trot 一致
            if v >= 1.0:
                cfg.swing_apex = 0.08
            # 直线前进/后退: 压低质心左右摆, 高速尤其明显
            if pattern in ("forward", "backward"):
                cfg.lat_sway_gain = 0.15 if v >= 1.0 else 0.35
            tg = TrajGenerator(cfg)
            tg.generate(n_sway_iter=6)
            path = os.path.join(out_dir, name)
            tg.save_txt(path)
            rl, ra = tg.resid
            q_end = tg.q[-1].reshape(4, 3)
            print(f"  T={cfg.T_total:.2f}s  v={cfg.v_cruise:.3f}m/s  "
                  f"q_end≈{q_end[0]}  resid_lin={rl.mean():.3f}")
            print(f"  saved {path}")

    legacy = os.path.join(out_dir, "go2_trot_to.txt")
    src = os.path.join(out_dir, fname("forward", 0.6))
    if os.path.exists(src):
        shutil.copy2(src, legacy)
        print(f"\nalso copied forward_v0.6 -> {legacy}")

    # 默认关节站立 2s
    stand_path = os.path.join(out_dir, "go2_stand_2s.txt")
    write_stand_2s(stand_path)
    print(f"saved {stand_path}")


def write_stand_2s(path, duration=2.0):
    import numpy as np
    from to_go2.kinematics import rot_to_quat
    cfg = TOConfig()
    dt = cfg.dt
    ts = np.arange(0.0, duration + 1e-9, dt)
    q = np.tile(cfg.q_stand, 4)
    dq = np.zeros(12)
    base = np.array([0.0, 0.0, cfg.z_stand])
    quat = rot_to_quat(np.eye(3))
    # base_z = foot_radius - FK_z => feet_world.z = foot_radius
    feet = np.array([base + cfg.stand_foot_body(lg) for lg in cfg.leg_order])
    for i in range(4):
        feet[i, 2] = cfg.foot_radius
    contact = np.ones(4)
    forces = np.zeros(12)
    forces[2::3] = cfg.mass * 9.81 / 4.0
    lines = [
        "# Unitree Go2 stand trajectory (default joint pose)",
        f"# pattern=stand duration={duration}s q_stand={cfg.q_stand.tolist()} z_stand={cfg.z_stand}",
        f"# dt={dt}",
        "# columns: t | base_x base_y base_z | quat_wxyz(4) | q12 | dq12 | foot_world(4x3) | contact(4) | force12",
    ]
    for t in ts:
        row = [t, *base, *quat, *q, *dq]
        for i in range(4):
            row += list(feet[i])
        row += list(contact)
        row += list(forces)
        lines.append(" ".join(f"{v:.6f}" for v in row))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
