"""生成 pace / bound / walk / hop 步态轨迹, 分目录存放

目录:
  trajectories/pace/
  trajectories/bound/
  trajectories/walk/
  trajectories/hop/

命名: go2_{gait}_{pattern}_v{v}.txt  (默认 pattern=forward)
"""
import os
import argparse
from to_go2.config import TOConfig, apply_gait_preset
from to_go2.trajgen import TrajGenerator

GAITS = ("pace", "bound", "walk", "hop")
ROOT = "/home/zju/TO/trajectories"

# 各步态推荐速度档
SPEEDS = {
    "pace":  [0.3, 0.6],
    "bound": [0.3, 0.6],
    "walk":  [0.2, 0.4],
    "hop":   [0.3, 0.5],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaits", nargs="*", default=list(GAITS))
    ap.add_argument("--pattern", default="forward")
    ap.add_argument("--root", default=ROOT)
    args = ap.parse_args()

    for gait in args.gaits:
        out_dir = os.path.join(args.root, gait)
        os.makedirs(out_dir, exist_ok=True)
        for v in SPEEDS.get(gait, [0.3, 0.6]):
            name = f"go2_{gait}_{args.pattern}_v{v:.1f}.txt"
            path = os.path.join(out_dir, name)
            print(f"\n=== {gait} {args.pattern} v={v:.1f} -> {path} ===")
            cfg = TOConfig(pattern=args.pattern, v_cmd=v, gait=gait)
            apply_gait_preset(cfg, gait)
            tg = TrajGenerator(cfg)
            tg.generate(n_sway_iter=6)
            tg.save_txt(path)
            rl, ra = tg.resid
            print(f"  T={cfg.T_total:.2f}s  phases={cfg.phase_offsets}  "
                  f"Tsw/Tst={cfg.T_swing:.2f}/{cfg.T_stance:.2f}  "
                  f"resid_lin={rl.mean():.3f}  resid_ang={ra.mean():.3f}")
    print("\ndone")


if __name__ == "__main__":
    main()
