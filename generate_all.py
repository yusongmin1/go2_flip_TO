"""生成全部方向 × 三档速度轨迹, 文件名含速度档位

速度档: 0.3 / 0.6 / 1.0 (相对名义步幅), 均从 0 平滑加速到巡航再减速。
命名: go2_trot_{pattern}_v{scale}.txt  例如 go2_trot_forward_v0.6.txt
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

SPEEDS = [0.3, 0.6, 1.0]


def fname(pattern, speed):
    return f"go2_trot_{pattern}_v{speed:.1f}.txt"


def main():
    out_dir = "/home/zju/TO/trajectories"
    os.makedirs(out_dir, exist_ok=True)

    # 清掉旧的无速度档命名, 避免播放列表混入
    for old in glob.glob(os.path.join(out_dir, "go2_trot_*.txt")):
        base = os.path.basename(old)
        if "_v" not in base:
            os.remove(old)
            print(f"removed legacy {base}")

    for pattern in PATTERNS:
        for speed in SPEEDS:
            name = fname(pattern, speed)
            print(f"\n=== {pattern} v={speed:.1f} -> {name} ===")
            cfg = TOConfig(pattern=pattern, speed_scale=speed)
            if pattern.startswith("turn"):
                cfg.N_cycles = 16
                cfg.turn_radius = 0.50
            elif pattern.startswith("spin"):
                cfg.N_cycles = 14
            tg = TrajGenerator(cfg)
            tg.generate(n_sway_iter=6)
            path = os.path.join(out_dir, name)
            tg.save_txt(path)
            rl, ra = tg.resid
            print(f"  T={cfg.T_total:.2f}s  v_cruise={cfg.v_cruise:.3f}m/s  "
                  f"stroke_eff={cfg.stroke_eff:.3f}  "
                  f"resid_lin={rl.mean():.3f} resid_ang={ra.mean():.3f}")
            print(f"  saved {path}")

    # 兼容旧播放默认
    legacy = os.path.join(out_dir, "go2_trot_to.txt")
    src = os.path.join(out_dir, fname("forward", 1.0))
    if os.path.exists(src):
        shutil.copy2(src, legacy)
        print(f"\nalso copied forward_v1.0 -> {legacy}")


if __name__ == "__main__":
    main()
