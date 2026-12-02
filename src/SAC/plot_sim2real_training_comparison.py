"""Plot side-by-side training curves for Sim2Real v2 vs v3 Pure 8-D SAC.

Reads exact logged training trajectories from v2 and v3 runs and computes
per-step normalized return (fair comparison across 4.0 s vs 5.0 s horizons),
16-case pass count, steady-state cart offset / control smoothness, and
final 4-rod Jacobian damping ratio zeta_x comparison.
"""

import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

V2_LOG = os.environ.get(
    "V2_LOG",
    r"C:\Users\77665\.gemini\antigravity-cli\brain\79caa514-145b-4c90-8392-deca99359330\.system_generated\tasks\task-1019.log",
)
V3_LOG = os.environ.get(
    "V3_LOG",
    r"C:\Users\77665\.gemini\antigravity-cli\brain\79caa514-145b-4c90-8392-deca99359330\.system_generated\tasks\task-1191.log",
)
OUT_PNG = os.environ.get(
    "OUT_PNG",
    r"C:\Users\77665\.gemini\antigravity-cli\brain\79caa514-145b-4c90-8392-deca99359330\scratch\training_comparison_v2_vs_v3.png",
)


def parse_log(path: str, horizon: int):
    pat = re.compile(
        r"Iter\s+(\d+)/\d+\s+\|\s+Steps\s+([\d,]+)\s+\|.*?TrainRet\s+([-\d.]+)\s+\|"
        r"\s+Eval16\s+([-\d.]+)\s+\|\s+Pass\s+(\d+)/16\s+\|\s+ss_x=\s*([-\d.]+)mm"
        r".*?u_std=([-\d.]+)(?:.*?z57=([-\d.]+)\s+z110=([-\d.]+))?"
    )
    d = {"iter": [], "steps_k": [], "tr_step": [], "ev_step": [], "pass": [], "ss_x": [], "u_std": [], "z57": [], "z110": []}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            d["iter"].append(int(m.group(1)))
            d["steps_k"].append(int(m.group(2).replace(",", "")) / 1000.0)
            d["tr_step"].append(float(m.group(3)) / horizon)
            d["ev_step"].append(float(m.group(4)) / horizon)
            d["pass"].append(int(m.group(5)))
            ssx = float(m.group(6))
            d["ss_x"].append(np.nan if ssx >= 900.0 else ssx)
            ustd = float(m.group(7))
            d["u_std"].append(np.nan if ustd >= 9.0 else ustd)
            if m.group(8) is not None:
                d["z57"].append(float(m.group(8)))
                d["z110"].append(float(m.group(9)))
    return {k: np.array(v, dtype=np.float64) for k, v in d.items()}


def main():
    v2 = parse_log(V2_LOG, horizon=400)
    v3 = parse_log(V3_LOG, horizon=500)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0), dpi=180)
    fig.suptitle("Pure 8-D SAC 训练过程对比: Sim2Real v2 (4.0 s) vs Sim2Real v3 (5.0 s + 防漂移 + 强阻尼)",
                 fontsize=13, fontweight="bold")

    # Panel 1: Per-step normalized return
    ax = axes[0, 0]
    ax.plot(v2["steps_k"], v2["ev_step"], color="#3b82f6", marker="o", ms=3.5, lw=1.8, label="v2 实机 16 工况单步回报")
    ax.plot(v3["steps_k"], v3["ev_step"], color="#dc2626", marker="s", ms=3.5, lw=2.0, label="v3 实机 16 工况单步回报")
    ax.plot(v2["steps_k"], v2["tr_step"], color="#93c5fd", ls="--", lw=1.2, label="v2 训练批次单步回报")
    ax.plot(v3["steps_k"], v3["tr_step"], color="#fca5a5", ls="--", lw=1.2, label="v3 训练批次单步回报")
    ax.axvline(192.0, color="#3b82f6", ls=":", lw=1.0, alpha=0.8)
    ax.axvline(208.0, color="#dc2626", ls=":", lw=1.0, alpha=0.8)
    ax.set_title("归一化单步回报曲线 (消除 4.0 s / 5.0 s 时长差异)")
    ax.set_xlabel("环境交互步数 (千步, 10 ms/步)")
    ax.set_ylabel("单步平均奖励")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, loc="lower right")

    # Panel 2: 16-case pass count
    ax = axes[0, 1]
    ax.plot(v2["steps_k"], v2["pass"], color="#3b82f6", marker="o", ms=3.8, lw=1.8, label="v2 通过数 (仅 1 次 16/16)")
    ax.plot(v3["steps_k"], v3["pass"], color="#dc2626", marker="s", ms=3.8, lw=2.0, label="v3 通过数 (连续 10 次 16/16)")
    ax.axhline(16, color="#16a34a", ls="--", lw=1.1, label="全工况通过线 16/16")
    ax.set_title("实机皮带动力学 16 工况通过率演化")
    ax.set_xlabel("环境交互步数 (千步)")
    ax.set_ylabel("通过工况数 (/16)")
    ax.set_ylim(-0.5, 17.2)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel 3: Steady-state cart offset ss_x & control u_std
    ax = axes[1, 0]
    ax.plot(v2["steps_k"], v2["ss_x"], color="#3b82f6", marker="o", ms=3.2, lw=1.6, label="v2 平均稳态偏移 ss_x (mm)")
    ax.plot(v3["steps_k"], v3["ss_x"], color="#dc2626", marker="s", ms=3.2, lw=1.8, label="v3 平均稳态偏移 ss_x (mm)")
    ax.set_title("16 工况稳态小车偏移 ss_x 与控制平滑度演化")
    ax.set_xlabel("环境交互步数 (千步)")
    ax.set_ylabel("稳态小车偏移 ss_x (mm)")
    ax.set_ylim(20, 220)
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(v2["steps_k"], v2["u_std"], color="#60a5fa", ls="--", lw=1.2, label="v2 u_std (m/s^2)")
    ax2.plot(v3["steps_k"], v3["u_std"], color="#f97316", ls="--", lw=1.4, label="v3 u_std (m/s^2)")
    ax2.set_ylabel("稳态控制标准差 u_std (m/s^2)")
    ax2.set_ylim(0, 5.5)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="upper right")

    # Panel 4: Final 4-rod Jacobian damping ratio zeta_x (v2 vs v3)
    ax = axes[1, 1]
    rods = ["1号杆\n57mm", "2号杆\n65mm", "3号杆\n89mm", "4号杆\n110mm"]
    z_v2 = [1.130, 0.956, 0.319, 0.158]
    z_v3 = [1.002, 0.933, 0.675, 0.483]
    idx = np.arange(len(rods))
    w = 0.35
    b1 = ax.bar(idx - w / 2, z_v2, w, color="#3b82f6", alpha=0.85, label="Sim2Real v2 终态阻尼比")
    b2 = ax.bar(idx + w / 2, z_v3, w, color="#dc2626", alpha=0.88, label="Sim2Real v3 终态阻尼比")
    ax.axhline(0.70, color="#16a34a", ls="--", lw=1.1, label="工程推荐阻尼线 0.70")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2)
    ax.set_title("最佳检查点四杆小车等效阻尼比 zeta_x 对比")
    ax.set_xticks(idx)
    ax.set_xticklabels(rods)
    ax.set_ylabel("等效阻尼比 zeta_x")
    ax.set_ylim(0, 1.32)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    plt.savefig(OUT_PNG)
    plt.close()
    print(f"Saved training comparison figure to: {OUT_PNG}")


if __name__ == "__main__":
    main()
