"""LQR + Residual SAC (LQR-ResSAC) GPU Training, Ablation Evaluation, and Plotting.

Strict Zero-Cheat Residual RL Design:
  - Frozen analytical gain-scheduled delay-augmented LQR base (lqr_base.py)
  - Online IBP-RLS default rod-length estimator (sysid_analytical.py)
  - 10-D Residual SAC Actor initialized near zero (starts cleanly at Base LQR)
  - Direct head-to-head ablation: Pure Base LQR vs LQR + Residual SAC on identical
    nominal, harsh (20 ms + strong friction + gain error), and 25-trial tests
  - Max 10,000 iterations with automatic early stopping on plateau
  - All visual assets stored strictly inside assets/
"""

import json
import os
import sys
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_THIS_DIR)
_ROOT_DIR = os.path.dirname(_SRC_DIR)
for _sub in ("sim", "gpu_infra", "LQR-ResSAC"):
    _p = os.path.join(_SRC_DIR, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from env_pendulum import InvertedPendulumEnv
from lqr_base import AnalyticalLQRBase
from vec_env_ressac import VecResidualPendulumGPU
from ressac_agent import ResidualSacAgent, GpuReplayBuffer, ExcitedSysIdBuffer
from sysid_analytical import IntegralRLSEstimator

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.environ.get("RL_OUT_DIR", os.path.join(_ROOT_DIR, "checkpoints", "lqr_ressac"))
ASSETS_DIR = os.environ.get("RL_ASSETS_DIR", os.path.join(_ROOT_DIR, "assets"))
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

RODS = [
    ("1号杆", 0.057, "#1f77b4"),
    ("2号杆", 0.065, "#ff7f0e"),
    ("3号杆", 0.089, "#2ca02c"),
    ("4号杆", 0.110, "#d62728"),
]


def encode_invL_scalar(beta: float) -> float:
    return float((beta - (1.0 / 0.075)) / 8.0)


def step_reward_scalar(
    x: float, x_err: float, xd: float, th: float, thd: float, a: float, da: float, u_res: float, failed: bool
) -> float:
    rail_pen = 60.0 * (max(abs(x) - 0.14, 0.0) ** 2)
    cost = (
        16.0 * (th ** 2)
        + 0.30 * (thd ** 2)
        + 32.0 * (x_err ** 2)
        + 1.60 * (np.sqrt(x_err ** 2 + 1e-4) - 0.01)
        + 0.35 * (xd ** 2)
        + 0.003 * (a ** 2)
        + 0.020 * (da ** 2)
        + 0.002 * (u_res ** 2)
        + rail_pen
    )
    r = 2.0 - float(np.clip(cost, 0.0, 1.9))
    if failed:
        r -= 15.0
    return r


def run_episode_eval(
    agent: ResidualSacAgent | None,
    lqr_base: AnalyticalLQRBase,
    L: float,
    init_theta: float = 0.18,
    fc: float = 0.25,
    delay_steps: int = 1,
    act_gain: float = 1.0,
    x_ref: float = 0.0,
    max_steps: int = 400,
    residual_enabled: bool = True,
):
    """Run one deterministic episode for either Pure Base LQR or LQR + Residual SAC."""
    env = InvertedPendulumEnv(domain_rand=False, max_steps=max_steps)
    obs6, hist, _ = env.reset(
        L=L, fc=fc, delay_steps=delay_steps, act_gain=act_gain,
        init_theta=init_theta, x_ref=x_ref,
    )
    rls = IntegralRLSEstimator(dt=env.dt)
    rls.reset(th0=env.prev_thq, thd0=0.0, xd0=0.0)

    # Causal observer states matching VecResidualPendulumGPU
    prev_xd_m = 0.0
    d_hat = 0.0
    x_int = 0.0
    prev_a = 0.0
    u_base = lqr_base.act_numpy(env.prev_xq - x_ref, 0.0, env.prev_thq, 0.0, 0.0, rls.beta)

    nn_invL_latched = 0.0
    nn_fc_latched = 0.5
    nn_init = False

    trace = {
        "t": [], "x": [], "theta": [], "u": [], "u_base": [], "u_res": [],
        "L_rls": [], "L_nn": [],
    }
    ep_return = 0.0
    failed = False

    for step in range(max_steps):
        if residual_enabled and agent is not None:
            actor_in = np.concatenate([
                obs6,
                np.array([
                    encode_invL_scalar(rls.beta),
                    u_base / env.a_max,
                    float(np.clip(d_hat / 5.0, -2.0, 2.0)),
                    float(np.clip(x_int / 0.08, -2.0, 2.0)),
                ], dtype=np.float32),
            ])
            with torch.no_grad():
                u_res = float(agent.actor.act_deterministic(
                    torch.as_tensor(actor_in, device=agent.device).unsqueeze(0)
                ).item())
        else:
            u_res = 0.0

        a = float(np.clip(u_base + u_res, -env.a_max, env.a_max))
        da = a - prev_a

        obs6, hist, _, _, done, info = env.step(a)

        # Causal disturbance observer & leaky cart integral
        xd_m = info["xd_meas"]
        xq = info["x_meas"]
        thq = info["th_meas"]
        thd_m = info["thd_meas"]

        a_meas = (xd_m - prev_xd_m) / env.dt
        dist_raw = float(np.clip(a_meas - prev_a, -8.0, 8.0))
        d_hat = 0.75 * d_hat + 0.25 * dist_raw
        prev_xd_m = xd_m
        prev_a = a
        x_int = float(np.clip(0.992 * x_int + (xq - x_ref) * env.dt, -0.15, 0.15))

        L_rls = rls.update(thq, thd_m, xd_m, u_cmd=a)
        u_base_next = lqr_base.act_numpy(xq - x_ref, xd_m, thq, thd_m, prev_a, rls.beta)

        # Excitation-latched neural benchmark
        if agent is not None:
            phi_abs = 0.0
            if len(rls.int_buf) == rls.W and len(rls.thd_buf) == rls.W + 1:
                boundary = rls.xd_buf[-1] * np.cos(rls.th_buf[-1]) - rls.xd_buf[0] * np.cos(rls.th_buf[0])
                phi_abs = abs(0.75 * (sum(rls.int_buf) + boundary))
            if phi_abs >= rls.min_phi:
                with torch.no_grad():
                    z_nn = agent.sysid(torch.as_tensor(hist, device=agent.device).unsqueeze(0)).cpu().numpy()[0]
                if not nn_init:
                    nn_invL_latched, nn_fc_latched = float(z_nn[0]), float(z_nn[1])
                    nn_init = True
                else:
                    nn_invL_latched = 0.70 * nn_invL_latched + 0.30 * float(z_nn[0])
                    nn_fc_latched = 0.70 * nn_fc_latched + 0.30 * float(z_nn[1])
        L_nn = env.decode_L(nn_invL_latched)

        ep_return += step_reward_scalar(
            info["x"], info["x"] - x_ref, info["xd"], info["theta"], info["thetad"], a, da, u_res, info["failed"]
        )

        trace["t"].append((step + 1) * env.dt)
        trace["x"].append(info["x"])
        trace["theta"].append(info["theta"])
        trace["u"].append(a)
        trace["u_base"].append(u_base)
        trace["u_res"].append(u_res)
        trace["L_rls"].append(L_rls)
        trace["L_nn"].append(L_nn)

        u_base = u_base_next
        if info["failed"]:
            failed = True
            break

    for k in trace:
        trace[k] = np.array(trace[k], dtype=np.float64)
    return trace, (not failed), ep_return


def compute_metrics(trace: dict, L_true: float, ep_ret: float) -> dict:
    t = trace["t"]
    th = trace["theta"]
    x = trace["x"]
    u = trace["u"]
    u_res = trace["u_res"]
    bad = np.where(np.abs(th) > 0.02)[0]
    ts = float(t[bad[-1]] + 0.01) if len(bad) > 0 else 0.0
    ss_th_max = float(np.max(np.abs(th[-100:]))) if len(th) >= 100 else float(np.max(np.abs(th)))
    ss_x_mean = float(np.mean(x[-100:])) if len(x) >= 100 else float(np.mean(x))
    ss_x_abs = float(np.max(np.abs(x[-100:]))) if len(x) >= 100 else float(np.max(np.abs(x)))
    ss_u_std = float(np.std(u[-100:])) if len(u) >= 100 else float(np.std(u))
    res_rms = float(np.sqrt(np.mean(u_res ** 2)))
    return {
        "return": round(ep_ret, 2),
        "ts": round(ts, 3),
        "max_x_mm": round(float(np.max(np.abs(x)) * 1000.0), 2),
        "ss_x_mm": round(float(ss_x_mean * 1000.0), 2),
        "ss_x_abs_mm": round(float(ss_x_abs * 1000.0), 2),
        "ss_th_rad": round(ss_th_max, 4),
        "ss_u_std": round(ss_u_std, 4),
        "res_rms": round(res_rms, 4),
        "rls_err_mm": round(float(abs(trace["L_rls"][-1] - L_true) * 1000.0), 3),
        "nn_err_mm": round(float(abs(trace["L_nn"][-1] - L_true) * 1000.0), 3),
    }


def quick_eval(agent: ResidualSacAgent | None, lqr_base: AnalyticalLQRBase, residual_enabled: bool = True):
    """16-case symmetric deterministic benchmark: 4 rods x {nominal, harsh} x {+0.18, -0.18}."""
    rets, ssx_list, ssth_list = [], [], []
    passed = 0
    for _, L, _ in RODS:
        for (fc, dly, gn) in [(0.25, 1, 1.0), (0.40, 2, 0.90)]:
            for th0 in (0.18, -0.18):
                tr, ok, r = run_episode_eval(
                    agent, lqr_base, L=L, init_theta=th0, fc=fc, delay_steps=dly,
                    act_gain=gn, residual_enabled=residual_enabled,
                )
                rets.append(r)
                if ok:
                    passed += 1
                    m = compute_metrics(tr, L, r)
                    ssx_list.append(m["ss_x_abs_mm"])
                    ssth_list.append(m["ss_th_rad"])
    mean_ret = float(np.mean(rets))
    mean_ssx = float(np.mean(ssx_list)) if ssx_list else 999.0
    mean_ssth = float(np.mean(ssth_list)) if ssth_list else 9.9
    return mean_ret, passed, mean_ssx, mean_ssth


def evaluate_head_to_head(agent: ResidualSacAgent, lqr_base: AnalyticalLQRBase, n_trials: int = 25):
    """Direct apples-to-apples ablation: Pure Base LQR vs LQR + Residual SAC on identical scenarios."""
    summary = {"base_lqr": {}, "lqr_ressac": {}}
    traces_base_nom, traces_base_harsh = {}, {}
    traces_res_nom, traces_res_harsh = {}, {}

    for mode_key, res_flag, t_nom, t_harsh in [
        ("base_lqr", False, traces_base_nom, traces_base_harsh),
        ("lqr_ressac", True, traces_res_nom, traces_res_harsh),
    ]:
        rng = np.random.default_rng(2026)  # IDENTICAL random trials for both!
        for name, L, _ in RODS:
            tr_n, ok_n, r_n = run_episode_eval(agent, lqr_base, L=L, init_theta=0.18, fc=0.25, delay_steps=1, act_gain=1.0, residual_enabled=res_flag)
            m_n = compute_metrics(tr_n, L, r_n)
            t_nom[name] = tr_n

            tr_h, ok_h, r_h = run_episode_eval(agent, lqr_base, L=L, init_theta=0.18, fc=0.40, delay_steps=2, act_gain=0.90, residual_enabled=res_flag)
            m_h = compute_metrics(tr_h, L, r_h)
            t_harsh[name] = tr_h

            succ, ret_l, ts_l, ssx_l, ssth_l, rls_l, nn_l = 0, [], [], [], [], [], []
            for _ in range(n_trials):
                th0 = float(rng.uniform(-0.20, 0.20))
                fc = float(rng.uniform(0.05, 0.42))
                dly = int(rng.integers(1, 3))
                gn = float(rng.uniform(0.90, 1.10))
                tr, ok, r = run_episode_eval(agent, lqr_base, L=L, init_theta=th0, fc=fc, delay_steps=dly, act_gain=gn, residual_enabled=res_flag)
                ret_l.append(r)
                if ok:
                    succ += 1
                    mt = compute_metrics(tr, L, r)
                    ts_l.append(mt["ts"])
                    ssx_l.append(mt["ss_x_abs_mm"])
                    ssth_l.append(mt["ss_th_rad"])
                    rls_l.append(mt["rls_err_mm"])
                    nn_l.append(mt["nn_err_mm"])

            summary[mode_key][name] = {
                "L_mm": round(L * 1000.0, 1),
                "sr_pct": round(100.0 * succ / n_trials, 1),
                "mean_return": round(float(np.mean(ret_l)), 2),
                "mean_ts_s": round(float(np.mean(ts_l)) if ts_l else 4.0, 3),
                "mean_ss_x_abs_mm": round(float(np.mean(ssx_l)) if ssx_l else 999.0, 2),
                "mean_ss_th_rad": round(float(np.mean(ssth_l)) if ssth_l else 9.9, 4),
                "nom_018": m_n,
                "nom_ok": ok_n,
                "harsh_018": m_h,
                "harsh_ok": ok_h,
                "mean_rls_err_mm": round(float(np.mean(rls_l)) if rls_l else 999.0, 2),
                "mean_nn_err_mm": round(float(np.mean(nn_l)) if nn_l else 999.0, 2),
            }
    return summary, traces_base_nom, traces_base_harsh, traces_res_nom, traces_res_harsh


def plot_results(logs: dict, base_eval_ret: float, tb_nom, tb_harsh, tr_nom, tr_harsh):
    # 1. Training curve: Residual SAC return rising above Base LQR baseline + SysIdNet MSE
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5), dpi=160)
    ev_steps = np.array(logs["eval_steps"]) / 1000.0
    ev_rets = np.array(logs["eval_ret"])
    ep_steps = np.array(logs["env_steps"]) / 1000.0
    ep_rets = np.array(logs["mean_ep_return"])
    axes[0].axhline(base_eval_ret, color="#7f7f7f", ls="--", lw=1.8, label=f"纯解析 Base LQR 基准 ({base_eval_ret:.1f})")
    if len(ep_steps) > 0:
        axes[0].plot(ep_steps, ep_rets, color="#1f77b4", alpha=0.35, lw=1.2, label="训练批次随机回合回报")
    if len(ev_steps) > 0:
        axes[0].plot(ev_steps, ev_rets, color="#d62728", marker="o", ms=3.5, lw=2.0, label="LQR-ResSAC 十六工况对称评测回报")
    axes[0].set_title("LQR-ResSAC GPU 并行训练回报曲线 (vs 纯解析 Base LQR)")
    axes[0].set_xlabel("环境交互总步数 (千步, 10 ms/步)")
    axes[0].set_ylabel("回合累计奖励")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    u_steps = np.array(logs["sysid_steps"])
    axes[1].semilogy(u_steps, logs["sysid_total_mse"], color="#9467bd", alpha=0.45, lw=1.2, label="总加权 MSE (1/L + fc)")
    axes[1].semilogy(u_steps, logs["sysid_invL_mse"], color="#2ca02c", lw=2.0, label="激励门控 1/L 辨识 MSE")
    axes[1].set_title("持续激励门控神经网络辨识器 SysIdNet 收敛曲线")
    axes[1].set_xlabel("SysIdNet 梯度更新步数")
    axes[1].set_ylabel("MSE Loss (对数坐标)")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "training_curve.png"))
    plt.close()

    # 2. Multi-rod evaluation for LQR-ResSAC (+0.18 rad nominal)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.6), sharex=True, dpi=160)
    for name, L, color in RODS:
        tr = tr_nom[name]
        lbl = f"{name} (L={int(round(L*1000))}mm)"
        axes[0].plot(tr["t"], tr["theta"], color=color, lw=1.8, label=lbl)
        axes[1].plot(tr["t"], tr["x"], color=color, lw=1.8, label=lbl)
        axes[2].plot(tr["t"], tr["u"], color=color, lw=1.3, alpha=0.9, label=lbl)
    for ax in axes:
        ax.axhline(0.0, color="k", ls=":", lw=1.0)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("摆杆角度 theta (rad)")
    axes[0].set_title("LQR + Residual SAC 在 1~4 号摆杆上的闭环稳摆控制 (初始倾角 +0.18 rad)")
    axes[0].legend(ncol=2, loc="upper right")
    axes[1].set_ylabel("小车位移 x (m)")
    axes[2].set_ylabel("总控制加速度 u (m/s^2)")
    axes[2].set_xlabel("时间 (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "multi_rod_eval.png"))
    plt.close()

    # 3. Direct Head-to-Head Ablation: Pure Base LQR vs LQR + Residual SAC (Harsh 20ms + 0.40 Friction + 0.90 Gain)
    fig, axes = plt.subplots(3, 2, figsize=(12.4, 7.8), sharex=True, dpi=160)
    for col, (name, L) in enumerate([("1号杆", 0.057), ("4号杆", 0.110)]):
        b = tb_harsh[name]
        r = tr_harsh[name]
        axes[0, col].plot(b["t"], b["theta"], color="#7f7f7f", ls="--", lw=1.8, label="纯解析 Base LQR")
        axes[0, col].plot(r["t"], r["theta"], color="#1f77b4", lw=2.0, label="LQR + Residual SAC")
        axes[0, col].axhline(0.0, color="k", ls=":", lw=0.9)
        axes[0, col].set_title(f"{name} (L={int(round(L*1000))}mm) 严苛工况消融对比 (20ms延迟+0.40摩擦+0.90增益)")
        axes[0, col].set_ylabel("摆角 theta (rad)")
        axes[0, col].legend(loc="upper right", fontsize=8.8)

        axes[1, col].plot(b["t"], b["x"] * 1000.0, color="#7f7f7f", ls="--", lw=1.8, label="纯解析 Base LQR")
        axes[1, col].plot(r["t"], r["x"] * 1000.0, color="#d62728", lw=2.0, label="LQR + Residual SAC")
        axes[1, col].axhline(0.0, color="k", ls=":", lw=0.9)
        axes[1, col].set_ylabel("小车位移 x (mm)")
        axes[1, col].legend(loc="upper right", fontsize=8.8)

        axes[2, col].plot(r["t"], r["u_res"], color="#2ca02c", lw=1.7, label="SAC 残差补偿量 delta_u")
        axes[2, col].axhline(0.0, color="k", ls=":", lw=0.9)
        axes[2, col].set_ylabel("残差加速度 (m/s^2)")
        axes[2, col].set_xlabel("时间 (s)")
        axes[2, col].legend(loc="upper right", fontsize=8.8)
        for row in range(3):
            axes[row, col].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "ablation_lqr_vs_ressac.png"))
    plt.close()

    # 4. SysID Comparison: Default IBP-RLS vs Excitation-Latched SysIdNet
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.0), sharex=True, dpi=160)
    for idx, (name, L, _) in enumerate(RODS):
        ax = axes[idx // 2, idx % 2]
        tn, th = tr_nom[name], tr_harsh[name]
        L_mm = L * 1000.0
        ax.axhline(L_mm, color="k", ls="--", lw=1.4, label=f"真实 L={L_mm:.0f} mm")
        ax.plot(tn["t"], tn["L_rls"] * 1000.0, color="#1f77b4", lw=2.0, label="默认 IBP-RLS (标准10ms)")
        ax.plot(th["t"], th["L_rls"] * 1000.0, color="#17becf", ls="-.", lw=1.8, label="默认 IBP-RLS (严苛20ms+摩擦)")
        ax.plot(tn["t"], tn["L_nn"] * 1000.0, color="#ff7f0e", lw=1.7, label="改进 SysIdNet (标准10ms)")
        ax.plot(th["t"], th["L_nn"] * 1000.0, color="#d62728", ls=":", lw=1.7, label="改进 SysIdNet (严苛20ms)")
        ax.set_title(f"{name} 在线等效摆长辨识对比")
        ax.set_ylabel("估计摆长 L_hat (mm)")
        ax.set_ylim(45, 125)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8.2, loc="upper right")
        if idx >= 2:
            ax.set_xlabel("时间 (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "sysid_comparison.png"))
    plt.close()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"=== True LQR + Residual SAC (Mirror-Aug) on {device} ({gpu_name}) ===")

    num_envs = 64
    res_max = 2.5
    max_iters = 10000
    warmup_iters = 100
    critic_burnin_iters = 300
    sac_updates_per_iter = 10
    sysid_updates_per_iter = 2
    batch_size = 512
    eval_every = 250
    es_patience = 6
    es_min_iters = 2000
    es_min_delta = 2.0

    env = VecResidualPendulumGPU(num_envs=num_envs, res_max=res_max, device=device, seed=42)
    lqr_base = env.lqr_base
    print(f"Analytical LQR Cubic Polynomial Base Max Fit Error = {lqr_base.max_fit_err:.5f}")

    base_ret, base_pass, base_ssx, base_ssth = quick_eval(None, lqr_base, residual_enabled=False)
    print(
        f"[Frozen Base LQR Benchmark] 16-Case MeanRet={base_ret:6.2f} | Pass={base_pass}/16 | "
        f"Mean_ss_x_abs={base_ssx:5.1f}mm | Mean_ss_th={base_ssth:.4f}rad"
    )

    agent = ResidualSacAgent(actor_obs_dim=10, hist_dim=48, param_dim=4, res_max=res_max, actor_delay=2, device=device)
    buf = GpuReplayBuffer(capacity=800_000, actor_obs_dim=10, param_dim=4, device=torch.device(device))
    ex_buf = ExcitedSysIdBuffer(capacity=150_000, hist_dim=48, param_dim=2, device=torch.device(device))

    actor_obs = env.get_actor_obs(env.obs_hist[:, -1, :])
    true_param = env.get_true_param()
    ep_ret = torch.zeros((num_envs,), device=device)
    recent_rets = []

    logs = {
        "env_steps": [], "mean_ep_return": [],
        "eval_steps": [0], "eval_ret": [base_ret],
        "sysid_steps": [], "sysid_invL_mse": [], "sysid_total_mse": [],
    }
    sysid_grad_steps = 0
    best_path = os.path.join(OUT_DIR, "sysid_sac_checkpoint.pt")
    best_key = (-1, -1e9)
    best_ret = -1e9
    best_iter = 0
    no_improve = 0
    early_stopped = False
    final_iter = 0

    t_start = time.perf_counter()
    for it in range(1, max_iters + 1):
        final_iter = it
        if it > 4000:
            prog = (it - 4000) / max(1, (max_iters - 4000))
            lr_scale = 0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * prog))
            agent.set_lr_scale(float(lr_scale))

        with torch.no_grad():
            if it <= warmup_iters:
                # Broad uniform residual exploration so Critic sees full action range before Actor updates
                act_norm = torch.empty((num_envs, 1), device=device).uniform_(-0.7, 0.7)
            else:
                act_norm, _ = agent.actor.sample(actor_obs)

        res_phys = act_norm * agent.res_max
        next_actor_obs, flat_hist, step_param, rew, failed, done, abs_phi = env.step(res_phys)
        buf.add_batch_mirrored(actor_obs, true_param, act_norm, rew, next_actor_obs, failed)
        ex_buf.add_masked(flat_hist, step_param[:, :2], (abs_phi >= env.rls_min_phi) & (~failed))

        ep_ret += rew
        if done.any():
            done_idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
            recent_rets.extend(ep_ret[done_idx].detach().cpu().tolist())
            ep_ret[done_idx] = 0.0
            env.reset_idx(done_idx)

        actor_obs = env.get_actor_obs(env.obs_hist[:, -1, :])
        true_param = env.get_true_param()

        if it > warmup_iters and buf.size >= batch_size:
            if it <= critic_burnin_iters:
                for _ in range(sac_updates_per_iter):
                    agent.update_critic_only(buf, batch_size=batch_size)
            else:
                for _ in range(sac_updates_per_iter):
                    agent.update_sac(buf, batch_size=batch_size)
            if ex_buf.size >= 1024:
                for _ in range(sysid_updates_per_iter):
                    ls_tot_t, ls_invL_t = agent.update_sysid(ex_buf, batch_size=512)
                    sysid_grad_steps += 1
                if it % 25 == 0:
                    logs["sysid_steps"].append(sysid_grad_steps)
                    logs["sysid_invL_mse"].append(float(ls_invL_t.item()))
                    logs["sysid_total_mse"].append(float(ls_tot_t.item()))

        if it % 40 == 0 and recent_rets:
            logs["env_steps"].append(it * num_envs)
            logs["mean_ep_return"].append(float(np.mean(recent_rets[-128:])))

        if it % eval_every == 0 or it == max_iters:
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start
            env_steps = it * num_envs
            ev_ret, ev_pass, ev_ssx, ev_ssth = quick_eval(agent, lqr_base, residual_enabled=True)
            logs["eval_steps"].append(env_steps)
            logs["eval_ret"].append(ev_ret)
            tr_r = float(np.mean(recent_rets[-128:])) if recent_rets else 0.0
            invL_str = f"{logs['sysid_invL_mse'][-1]:.5f}" if logs["sysid_invL_mse"] else "n/a"

            cur_key = (ev_pass, ev_ret)
            tag = ""
            if cur_key > best_key:
                improved = (ev_pass > best_key[0]) or (ev_ret > best_ret + es_min_delta)
                best_key = cur_key
                best_ret = ev_ret
                best_iter = it
                agent.save(best_path)
                tag = " [BEST SAVED]"
                no_improve = 0 if improved else (no_improve + 1)
            else:
                no_improve += 1

            print(
                f"Iter {it:5d}/{max_iters} | Steps {env_steps:7,d} | {env_steps/elapsed:6,.0f} st/s | "
                f"TrainRet {tr_r:6.1f} | EvalRet {ev_ret:6.2f} (vs Base {ev_ret-base_ret:+6.2f}) | "
                f"Pass {ev_pass}/16 | ss_x={ev_ssx:4.1f}mm th={ev_ssth:.4f} | SysId {invL_str}{tag}",
                flush=True,
            )

            # Honest early stopping: must beat Base LQR meaningfully on all 16 symmetric cases and plateau
            if (
                it >= es_min_iters
                and best_key[0] == 16
                and best_ret > base_ret + 25.0
                and no_improve >= es_patience
            ):
                early_stopped = True
                print(
                    f">>> Early Stopping triggered at Iter {it} "
                    f"(Best Iter {best_iter}, EvalRet {best_ret:.2f} vs Base {base_ret:.2f}, patience={es_patience}).",
                    flush=True,
                )
                break

    if device == "cuda":
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t_start
    print(f"\nTraining finished at Iter {final_iter} in {total_time:.2f}s ({(final_iter * num_envs)/total_time:,.0f} env steps/s)")

    # Load best Residual Actor while keeping fully converged SysIdNet weights
    final_sysid_sd = {k: v.clone() for k, v in agent.sysid.state_dict().items()}
    agent.load(best_path)
    agent.sysid.load_state_dict(final_sysid_sd)
    agent.save(best_path)

    summary, tb_nom, tb_harsh, tr_nom, tr_harsh = evaluate_head_to_head(agent, lqr_base, n_trials=25)
    summary["_meta"] = {
        "branch": "lqr-ressac-exp-mirror-aug",
        "version": "v3_lqr_ressac_mirror_aug",
        "equivariant": False,
        "res_max": res_max,
        "device": gpu_name,
        "num_envs": num_envs,
        "max_iters": max_iters,
        "final_iter": final_iter,
        "best_iter": best_iter,
        "early_stopped": early_stopped,
        "total_env_steps": final_iter * num_envs,
        "train_seconds": round(total_time, 2),
        "env_steps_per_sec": round((final_iter * num_envs) / total_time, 1),
        "base_lqr_16case_return": round(base_ret, 2),
        "best_ressac_16case_return": round(best_ret, 2),
        "lqr_poly_max_fit_err": round(lqr_base.max_fit_err, 6),
        "final_sysid_invL_mse": round(logs["sysid_invL_mse"][-1], 6) if logs["sysid_invL_mse"] else None,
        "default_identifier": "IBP-RLS",
    }

    with open(os.path.join(OUT_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_results(logs, base_ret, tb_nom, tb_harsh, tr_nom, tr_harsh)

    print("\n=== Head-to-Head Summary: Pure Base LQR vs LQR + Residual SAC ===")
    for name, _, _ in RODS:
        sb = summary["base_lqr"][name]
        sr = summary["lqr_ressac"][name]
        print(
            f"{name} ({sr['L_mm']}mm) | SR: {sb['sr_pct']}%->{sr['sr_pct']}% | "
            f"25-Trial Ret: {sb['mean_return']}->{sr['mean_return']} | "
            f"ss_x_abs: {sb['mean_ss_x_abs_mm']}->{sr['mean_ss_x_abs_mm']}mm | "
            f"Nom018 ts: {sb['nom_018']['ts']}->{sr['nom_018']['ts']}s | "
            f"Harsh018 ss_x: {sb['harsh_018']['ss_x_abs_mm']}->{sr['harsh_018']['ss_x_abs_mm']}mm | "
            f"RLS/NN(harsh): {sr['harsh_018']['rls_err_mm']}/{sr['harsh_018']['nn_err_mm']}mm"
        )


if __name__ == "__main__":
    main()
