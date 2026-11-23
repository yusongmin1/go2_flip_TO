"""生成全部方向轨迹数据集并保存到 trajectories/"""
import os
import shutil
from to_go2.config import TOConfig
from to_go2.trajgen import TrajGenerator

DATASETS = [
    ("forward", "go2_trot_forward.txt"),
    ("backward", "go2_trot_backward.txt"),
    ("left", "go2_trot_left.txt"),
    ("right", "go2_trot_right.txt"),
    ("forward_left", "go2_trot_forward_left.txt"),
    ("forward_right", "go2_trot_forward_right.txt"),
    ("backward_left", "go2_trot_backward_left.txt"),
    ("backward_right", "go2_trot_backward_right.txt"),
    ("turn_left", "go2_trot_turn_left.txt"),
    ("turn_right", "go2_trot_turn_right.txt"),
    ("spin_left", "go2_trot_spin_left.txt"),
    ("spin_right", "go2_trot_spin_right.txt"),
]


def main():
    out_dir = "/home/zju/TO/trajectories"
    os.makedirs(out_dir, exist_ok=True)
    for pattern, fname in DATASETS:
        print(f"\n=== generating {pattern} -> {fname} ===")
        cfg = TOConfig(pattern=pattern)
        if pattern.startswith("turn"):
            cfg.N_cycles = 16
            cfg.turn_radius = 0.50
        elif pattern.startswith("spin"):
            cfg.N_cycles = 14  # 原地转看得更明显
        tg = TrajGenerator(cfg)
        tg.generate(n_sway_iter=6)
        path = os.path.join(out_dir, fname)
        tg.save_txt(path)
        rl, ra = tg.resid
        yaw_end = cfg.yaw_nom(cfg.T_total)
        print(f"  T={cfg.T_total:.2f}s  yaw_end={np_deg(yaw_end):.1f}deg  "
              f"resid_lin={rl.mean():.3f}  resid_ang={ra.mean():.3f}")
        print(f"  saved {path}")

    legacy = os.path.join(out_dir, "go2_trot_to.txt")
    fwd = os.path.join(out_dir, "go2_trot_forward.txt")
    if os.path.exists(fwd):
        shutil.copy2(fwd, legacy)
        print(f"\nalso copied forward -> {legacy}")


def np_deg(rad):
    import numpy as np
    return float(np.degrees(rad))


if __name__ == "__main__":
    main()
