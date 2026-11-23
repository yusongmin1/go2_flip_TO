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


def speeds_for(pattern):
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
            if v >= 1.0:
                cfg.swing_apex = 0.08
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


if __name__ == "__main__":
    main()
