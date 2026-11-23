"""绘制全部轨迹的关节速度图: 每条数据 2x2 四腿子图

用法: python3 plot_dq.py
输出: results/dq_plots/*_dq.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from to_go2.trajgen import load_txt
from play_mujoco import discover_trajs

LEGS = ["FL", "FR", "RL", "RR"]
JOINTS = ["hip", "thigh", "calf"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]


def main():
    out_dir = "/home/zju/TO/results/dq_plots"
    os.makedirs(out_dir, exist_ok=True)
    paths = discover_trajs("/home/zju/TO/trajectories")
    for path in paths:
        name = os.path.basename(path).replace(".txt", "")
        d = load_txt(path)
        t, dq = d["t"], d["dq"]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        fig.suptitle(f"{name}  joint velocity dq", fontsize=13)
        for i, leg in enumerate(LEGS):
            ax = axes[i // 2][i % 2]
            for j, jn in enumerate(JOINTS):
                ax.plot(t, dq[:, 3 * i + j], color=COLORS[j], lw=1.2, label=jn)
            ax.set_title(leg)
            ax.set_ylabel("dq [rad/s]")
            ax.grid(True, alpha=0.3)
            if i // 2 == 1:
                ax.set_xlabel("t [s]")
            if i == 0:
                ax.legend(loc="upper right", fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out = os.path.join(out_dir, f"{name}_dq.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
