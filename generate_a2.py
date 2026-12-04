"""生成 Unitree A2 的 trot + pace/bound/walk/hop 轨迹

目录:
  trajectories/a2/                 # trot 前进多速度
  trajectories/a2/{pace,bound,walk,hop}/

命名: a2_{gait}_{pattern}_v{v}.txt
"""
import os
import argparse
from to_go2.config import TOConfig, apply_robot_preset, apply_gait_preset
from to_go2.trajgen import TrajGenerator

ROOT = "/home/zju/TO/trajectories/a2"

GAIT_SPEEDS = {
    "trot":  [0.3, 0.6, 1.0],
    "pace":  [0.3, 0.6],
    "bound": [0.3, 0.6],
    "walk":  [0.2, 0.4],
    "hop":   [0.3, 0.5],
}


def make_cfg(gait, pattern, v):
    cfg = TOConfig(pattern=pattern, v_cmd=v, gait=gait, robot="a2")
    apply_robot_preset(cfg, "a2")
    apply_gait_preset(cfg, gait)
    # A2 更大: 抬脚略高; hop/bound 质心起伏也略加大
    if gait == "hop":
        cfg.swing_apex = max(cfg.swing_apex, 0.12)
        cfg.hop_apex = max(cfg.hop_apex, 0.10)
    elif gait == "bound":
        cfg.swing_apex = max(cfg.swing_apex, 0.09)
        cfg.hop_apex = max(cfg.hop_apex, 0.055)
        cfg.pitch_amp = max(cfg.pitch_amp, 0.11)
    elif gait in ("trot", "pace"):
        cfg.swing_apex = max(cfg.swing_apex, 0.09)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaits", nargs="*", default=list(GAIT_SPEEDS))
    ap.add_argument("--pattern", default="forward")
    ap.add_argument("--root", default=ROOT)
    args = ap.parse_args()

    for gait in args.gaits:
        out_dir = args.root if gait == "trot" else os.path.join(args.root, gait)
        os.makedirs(out_dir, exist_ok=True)
        for v in GAIT_SPEEDS.get(gait, [0.3, 0.6]):
            name = f"a2_{gait}_{args.pattern}_v{v:.1f}.txt"
            path = os.path.join(out_dir, name)
            print(f"\n=== A2 {gait} {args.pattern} v={v:.1f} -> {path} ===")
            cfg = make_cfg(gait, args.pattern, v)
            tg = TrajGenerator(cfg)
            tg.generate(n_sway_iter=6)
            tg.save_txt(path)
            rl, ra = tg.resid
            print(f"  T={cfg.T_total:.2f}s  z_stand={cfg.z_stand:.3f}  "
                  f"phases={cfg.phase_offsets}  "
                  f"resid_lin={rl.mean():.3f} resid_ang={ra.mean():.3f}")
    print("\ndone")


if __name__ == "__main__":
    main()
