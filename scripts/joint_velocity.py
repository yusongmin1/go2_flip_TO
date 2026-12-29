"""Export and plot the original 50 Hz sagittal plan without a controller rollout."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np

from motor import PLAN_HZ
from paths import PLOTS, result
from trajectory import LEGS, JOINTS, MOTIONS, expand_joints, load_plan

COLORS = ["#007D74", "#255CBA", "#B44F16"]
INK, MUTED, AIR = "#112F46", "#50697E", "#DFF3ED"
LIMITS = [25, 25, 25]


def read_motion(name):
    t, q, velocity, phase = load_plan(name)
    omega = expand_joints(velocity)
    peaks = np.abs(omega).argmax(axis=0)
    return t, expand_joints(q), omega, peaks, int(phase[1]), int(phase[2])


def export_csv(name, t, q, omega):
    names = [f"{leg}_{joint}" for leg in LEGS for joint in JOINTS]
    columns = ["time_s"] + [f"{key}_rad" for key in names] + [f"{key}_rad_s" for key in names]
    path = result(name, "_plan.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.column_stack((t, q, omega)), delimiter=",", header=",".join(columns),
               comments="", fmt="%.17g")


def plot_motion(name, t, omega, peaks, lift, land):
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    fontManager.addfont(font)
    plt.rcParams.update({"font.family": FontProperties(fname=font).get_name(),
                         "axes.unicode_minus": False, "path.simplify": False})
    fig, axes = plt.subplots(4, 3, figsize=(16, 10), sharex=True, sharey="col")
    fig.subplots_adjust(left=.101, right=.979, top=.797, bottom=.112, wspace=.16, hspace=.44)
    fig.text(.024, .937, f"Go2   /   {MOTIONS[name]}    12 个关节规划角速度", fontsize=24,
             color=INK, weight="bold", va="center")
    fig.text(.977, .94, "50 Hz 规划     ·     76 个节点     ·     rad/s", color=MUTED,
             fontsize=14, ha="right", va="center")
    fig.text(.024, .884, "小点为原始规划节点，大圆点标出最大绝对值。右上角显示该点的角速度与时刻。",
             color=MUTED, fontsize=12, va="center")
    fig.text(.977, .884, f"离地  {t[lift]:.3f} s      触地  {t[land]:.3f} s      浅绿色区间为腾空段  {round(1000*(t[land]-t[lift]))} ms",
             color=COLORS[0], fontsize=12, ha="right", va="center")
    for row, (leg, label) in enumerate(LEGS.items()):
        box = axes[row, 0].get_position()
        center = (box.y0 + box.y1) / 2
        fig.text(.024, center+.013, label, color=INK, weight="bold", fontsize=15, va="center")
        fig.text(.024, center-.017, leg, color=MUTED, fontsize=12, va="center")
        for col, (joint, title) in enumerate(JOINTS.items()):
            ax, color = axes[row, col], COLORS[col]
            j = row * 3 + col
            y, peak = omega[:, j], peaks[j]
            ax.set_title(f"{title}   {leg}_{joint}", loc="left", fontsize=12, color=color, weight="bold", pad=8)
            summary = "固定为 0" if col == 0 else f"{y[peak]:+.2f}   /   {t[peak]:.3f} s"
            ax.set_title(summary, loc="right", fontsize=11.5, color=INK, pad=8)
            ax.axvspan(t[lift], t[land], color=AIR, lw=0, zorder=0)
            for event in (lift, land):
                ax.axvline(t[event], lw=.9, color="#60AC9B", ls=(0, (3, 2)), zorder=1)
            ax.axhline(0, color="#92A8BA", lw=.85)
            ax.plot(t, y, color=color, lw=1.5, marker="." if col else None, ms=4.3)
            if col:
                ax.scatter(t[peak], y[peak], s=50, color=color, edgecolors="white", lw=1.1, zorder=5)
            limit = LIMITS[col]
            assert np.abs(y).max() <= limit
            ticks = [-20, -10, 0, 10, 20]
            ax.set(ylim=(-limit, limit), yticks=ticks, xticks=np.arange(0, t[-1]+.001, .25), xlim=(0, t[-1]))
            ax.tick_params(length=0, pad=5, labelsize=10, colors=MUTED, labelleft=True)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(color="#DFE8EF", lw=.65)
            if row == 3:
                ax.set_xlabel("规划时间 (s)", color=INK, fontsize=11, labelpad=6)
    fig.text(.024, .025, "矢状面规划中，左右腿对称，髋侧摆固定为零。时间从规划起点算起，节点间隔 20 ms，连线仅用于显示。",
             color=MUTED, fontsize=11)
    fig.savefig(PLOTS / f"{name}flip_joint_velocity.png", dpi=160)
    plt.close(fig)


def main():
    PLOTS.mkdir(exist_ok=True, parents=True)
    data = dict(legs=LEGS, joints=JOINTS, colors=COLORS, limits=LIMITS, hz=PLAN_HZ)
    for name in MOTIONS:
        t, q, omega, peaks, lift, land = read_motion(name)
        export_csv(name, t, q, omega)
        plot_motion(name, t, omega, peaks, lift, land)
        data[name] = dict(v=omega.T.tolist(), peaks=peaks.tolist(), lift=lift, land=land)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    html = template.replace("__MOTION_DATA__", json.dumps(data, separators=(",", ":")))
    (PLOTS / "joint_velocity.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
