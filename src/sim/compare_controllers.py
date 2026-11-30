"""Head-to-head comparison of Pure Base LQR, Pure From-Scratch SAC, and LQR-ResSAC.

Loads the exact committed checkpoints from both branches without re-training:
  - Pure Base LQR: AnalyticalLQRBase (frozen 5-state delay-augmented gain-scheduled LQR)
  - Pure SAC:      wt_sac_doc/sysid_sac_checkpoint.pt (7-D from-scratch actor + IBP-RLS)
  - LQR-ResSAC:    rl_pendulum_demo/sysid_sac_checkpoint.pt (10-D residual actor + Base LQR + IBP-RLS)

Generates:
  1. sac_vs_lqr_nominal.png  (10 ms, fc=0.25, gain=1.00 on Rod 1 & Rod 4)
  2. sac_vs_lqr_harsh.png    (20 ms, fc=0.40, gain=0.90 on Rod 1 & Rod 4)
  3. sac_vs_lqr_metrics.json (25-trial + nominal + harsh exact comparison metrics)
"""

import json
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SIM_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_SIM_DIR)
_ROOT_DIR = os.path.dirname(_SRC_DIR)
for _sub in ("sim", "LQR-ResSAC", "SAC", "gpu_infra"):
    _p = os.path.join(_SRC_DIR, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

SAC_CKPT = os.environ.get("SAC_CKPT", os.path.join(_ROOT_DIR, "checkpoints", "sac", "sysid_sac_checkpoint.pt"))
RES_CKPT = os.environ.get("RESSAC_CKPT", os.path.join(_ROOT_DIR, "checkpoints", "lqr_ressac", "sysid_sac_checkpoint.pt"))
OUT_DIR = os.environ.get("RL_OUT_DIR", os.path.join(_ROOT_DIR, "assets", "sac"))
os.makedirs(OUT_DIR, exist_ok=True)

from env_pendulum import InvertedPendulumEnv
from lqr_base import AnalyticalLQRBase
from sysid_analytical import IntegralRLSEstimator

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RODS = [
    ("1号杆", 0.057),
    ("2号杆", 0.065),
    ("3号杆", 0.089),
    ("4号杆", 0.110),
]


def load_mlp_weights(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["actor"]
    return {
        "W1": sd["fc1.weight"].cpu().numpy(),
        "b1": sd["fc1.bias"].cpu().numpy(),
        "W2": sd["fc2.weight"].cpu().numpy(),
        "b2": sd["fc2.bias"].cpu().numpy(),
        "W3": sd["mu.weight"].cpu().numpy(),
        "b3": sd["mu.bias"].cpu().numpy(),
        "scale": float(ckpt.get("res_max", ckpt.get("a_max", 15.0))),
    }


def mlp_act(w: dict, x: np.ndarray) -> float:
    h1 = np.tanh(w["W1"] @ x + w["b1"])
    h2 = np.tanh(w["W2"] @ h1 + w["b2"])
    return float(np.tanh((w["W3"] @ h2 + w["b3"])[0]) * w["scale"])


def rollout(mode: str, lqr_base: AnalyticalLQRBase, w_sac: dict, w_res: dict,
            L: float, init_theta: float, fc: float, delay_steps: int, act_gain: float, max_steps: int = 400):
    env = InvertedPendulumEnv(domain_rand=False, max_steps=max_steps)
    obs6, _, _ = env.reset(L=L, fc=fc, delay_steps=delay_steps, act_gain=act_gain,
                           init_theta=init_theta, x_ref=0.0)
    rls = IntegralRLSEstimator(dt=env.dt)
    rls.reset(th0=env.prev_thq, thd0=0.0, xd0=0.0)

    prev_xd_m, d_hat, x_int, prev_a = 0.0, 0.0, 0.0, 0.0
    u_base = lqr_base.act_numpy(env.prev_xq, 0.0, env.prev_thq, 0.0, 0.0, rls.beta)
    trace = {"t": [], "x": [], "theta": [], "u": []}
    failed = False

    for step in range(max_steps):
        invL_n = (rls.beta - (1.0 / 0.075)) / 8.0
        if mode == "base_lqr":
            a = u_base
        elif mode == "pure_sac":
            ain7 = np.concatenate([obs6, np.array([invL_n], dtype=np.float32)])
            a = float(np.clip(mlp_act(w_sac, ain7), -env.a_max, env.a_max))
        elif mode == "lqr_ressac":
            ain10 = np.concatenate([
                obs6,
                np.array([
                    invL_n, u_base / env.a_max,
                    float(np.clip(d_hat / 5.0, -2.0, 2.0)),
                    float(np.clip(x_int / 0.08, -2.0, 2.0)),
                ], dtype=np.float32),
            ])
            u_res = mlp_act(w_res, ain10)
            a = float(np.clip(u_base + u_res, -env.a_max, env.a_max))
        else:
            raise ValueError(mode)

        obs6, _, _, _, _, info = env.step(a)
        xd_m, xq, thq, thd_m = info["xd_meas"], info["x_meas"], info["th_meas"], info["thd_meas"]
        a_meas = (xd_m - prev_xd_m) / env.dt
        d_hat = 0.75 * d_hat + 0.25 * float(np.clip(a_meas - prev_a, -8.0, 8.0))
        prev_xd_m = xd_m
        prev_a = a
        x_int = float(np.clip(0.992 * x_int + xq * env.dt, -0.15, 0.15))
        rls.update(thq, thd_m, xd_m, u_cmd=a)
        u_base = lqr_base.act_numpy(xq, xd_m, thq, thd_m, prev_a, rls.beta)

        trace["t"].append((step + 1) * env.dt)
        trace["x"].append(info["x"])
        trace["theta"].append(info["theta"])
        trace["u"].append(a)
        if info["failed"]:
            failed = True
            break

    for k in trace:
        trace[k] = np.array(trace[k], dtype=np.float64)
    return trace, (not failed)


def metrics(tr: dict) -> dict:
    t, th, x, u = tr["t"], tr["theta"], tr["x"], tr["u"]
    bad = np.where(np.abs(th) > 0.02)[0]
    ts = float(t[bad[-1]] + 0.01) if len(bad) > 0 else 0.0
    n_tail = min(100, len(th))
    return {
        "ts": round(ts, 2),
        "max_x_mm": round(float(np.max(np.abs(x)) * 1000.0), 2),
        "ss_x_abs_mm": round(float(np.max(np.abs(x[-n_tail:])) * 1000.0), 2),
        "ss_th_rad": round(float(np.max(np.abs(th[-n_tail:]))), 4),
        "ss_u_std": round(float(np.std(u[-n_tail:])), 4),
    }


def plot_pair(traces: dict, title_tag: str, save_name: str):
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 7.6), dpi=160, sharex=True)
    styles = [
        ("base_lqr", "纯解析 Base LQR", "#6b7280", "--", 1.7),
        ("pure_sac", "纯从零 SAC (IBP-RLS)", "#2563eb", "-", 2.0),
        ("lqr_ressac", "LQR + Residual SAC", "#dc2626", "-", 1.9),
    ]
    for col, (rname, L) in enumerate([("1号杆", 0.057), ("4号杆", 0.110)]):
        for mkey, label, color, ls, lw in styles:
            tr = traces[mkey][rname]
            axes[0, col].plot(tr["t"], tr["theta"], color=color, linestyle=ls, linewidth=lw, label=label)
            axes[1, col].plot(tr["t"], tr["x"] * 1000.0, color=color, linestyle=ls, linewidth=lw, label=label)
            axes[2, col].plot(tr["t"], tr["u"], color=color, linestyle=ls, linewidth=lw, alpha=0.88, label=label)

        axes[0, col].axhline(0.0, color="k", linestyle=":", linewidth=0.9)
        axes[0, col].set_title(f"{rname} (L={int(L*1000)}mm) {title_tag}")
        axes[0, col].set_ylabel("摆角 theta (rad)")
        axes[0, col].grid(True, alpha=0.3)
        axes[0, col].legend(fontsize=8.5, loc="upper right")

        axes[1, col].axhline(0.0, color="k", linestyle=":", linewidth=0.9)
        axes[1, col].set_ylabel("小车位移 x (mm)")
        axes[1, col].grid(True, alpha=0.3)
        axes[1, col].legend(fontsize=8.5, loc="upper right")

        axes[2, col].axhline(0.0, color="k", linestyle=":", linewidth=0.9)
        axes[2, col].set_ylabel("控制加速度 u (m/s^2)")
        axes[2, col].set_xlabel("时间 (s)")
        axes[2, col].grid(True, alpha=0.3)
        axes[2, col].legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    out_p = os.path.join(OUT_DIR, save_name)
    plt.savefig(out_p)
    plt.close()
    print(f"Saved {out_p}")


def main():
    lqr_base = AnalyticalLQRBase(dt=0.01, a_max=15.0)
    w_sac = load_mlp_weights(SAC_CKPT)
    w_res = load_mlp_weights(RES_CKPT)

    summary = {"base_lqr": {}, "pure_sac": {}, "lqr_ressac": {}}
    nom_traces = {k: {} for k in summary}
    harsh_traces = {k: {} for k in summary}

    for mode in ["base_lqr", "pure_sac", "lqr_ressac"]:
        rng = np.random.default_rng(2026)
        for name, L in RODS:
            tr_n, ok_n = rollout(mode, lqr_base, w_sac, w_res, L, 0.18, 0.25, 1, 1.0)
            tr_h, ok_h = rollout(mode, lqr_base, w_sac, w_res, L, 0.18, 0.40, 2, 0.90)
            nom_traces[mode][name] = tr_n
            harsh_traces[mode][name] = tr_h

            succ, ts_l, ssx_l, ssth_l, maxx_l = 0, [], [], [], []
            for _ in range(25):
                th0 = float(rng.uniform(-0.20, 0.20))
                fc = float(rng.uniform(0.0, 0.45))
                dly = int(rng.integers(1, 3))
                gn = float(rng.uniform(0.88, 1.12))
                tr, ok = rollout(mode, lqr_base, w_sac, w_res, L, th0, fc, dly, gn)
                if ok:
                    succ += 1
                    m = metrics(tr)
                    ts_l.append(m["ts"])
                    ssx_l.append(m["ss_x_abs_mm"])
                    ssth_l.append(m["ss_th_rad"])
                    maxx_l.append(m["max_x_mm"])

            summary[mode][name] = {
                "sr_pct": round(100.0 * succ / 25.0, 1),
                "mean_ts_s": round(float(np.mean(ts_l)), 3) if ts_l else None,
                "mean_max_x_mm": round(float(np.mean(maxx_l)), 2) if maxx_l else None,
                "mean_ss_x_abs_mm": round(float(np.mean(ssx_l)), 2) if ssx_l else None,
                "mean_ss_th_rad": round(float(np.mean(ssth_l)), 4) if ssth_l else None,
                "nom_ok": ok_n,
                "nom_018": metrics(tr_n),
                "harsh_ok": ok_h,
                "harsh_018": metrics(tr_h),
            }

    with open(os.path.join(OUT_DIR, "sac_vs_lqr_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_pair(nom_traces, "标称工况三方对比 (10ms延迟+0.25摩擦)", "sac_vs_lqr_nominal.png")
    plot_pair(harsh_traces, "严苛工况三方对比 (20ms延迟+0.40摩擦+0.90增益)", "sac_vs_lqr_harsh.png")

    print("\n=== 3-Way Comparison: Base LQR vs Pure SAC vs LQR-ResSAC (Identical Trials) ===")
    for name, L in RODS:
        b, s, r = summary["base_lqr"][name], summary["pure_sac"][name], summary["lqr_ressac"][name]
        print(
            f"{name} ({int(L*1000)}mm) | SR: {b['sr_pct']}/{s['sr_pct']}/{r['sr_pct']}% | "
            f"Rand ss_x: {b['mean_ss_x_abs_mm']}/{s['mean_ss_x_abs_mm']}/{r['mean_ss_x_abs_mm']}mm | "
            f"Rand max_x: {b['mean_max_x_mm']}/{s['mean_max_x_mm']}/{r['mean_max_x_mm']}mm | "
            f"Nom ts: {b['nom_018']['ts']}/{s['nom_018']['ts']}/{r['nom_018']['ts']}s | "
            f"Harsh ok: {b['harsh_ok']}/{s['harsh_ok']}/{r['harsh_ok']} | "
            f"Harsh ss_x: {b['harsh_018']['ss_x_abs_mm']}/{s['harsh_018']['ss_x_abs_mm']}/{r['harsh_018']['ss_x_abs_mm']}mm"
        )


if __name__ == "__main__":
    main()
