"""V2 GPU-Parallel IBP-RLS + SAC Training, Multi-Rod Evaluation, and Plotting.

Upgrades over V1:
  - 256-parallel CUDA vectorized environments + GPU ReplayBuffer (batch=1024)
  - Default analytical Integration-by-Parts RLS (IBP-RLS) feeding 7-D Actor
  - Inverse-L uniform sampling & precision centering/damping reward for Rod 1
  - Excitation-gated neural SysIdNet benchmark (trained & latched on |phi|>=0.025)
"""

import json
import math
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
for _sub in ("sim", "gpu_infra", "SAC"):
    _p = os.path.join(_SRC_DIR, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from env_pendulum import InvertedPendulumEnv
from vec_env_pure_sac import VecInvertedPendulumGPU
from sac_agent import RlsSacAgent, GpuReplayBuffer, ExcitedSysIdBuffer
from sysid_analytical import IntegralRLSEstimator

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.environ.get("RL_OUT_DIR", os.path.join(_ROOT_DIR, "checkpoints", "sac"))
ASSETS_DIR = os.environ.get("RL_ASSETS_DIR", os.path.join(_ROOT_DIR, "assets", "sac"))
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


def run_episode_eval(
    agent: RlsSacAgent,
    L: float,
    init_theta: float = 0.18,
    fc: float = 0.25,
    delay_steps: int = 1,
    act_gain: float = 1.0,
    x_ref: float = 0.0,
    max_steps: int = 400,
):
    """Run one deterministic evaluation episode driven by default IBP-RLS + Actor,
    while logging excitation-latched Neural SysIdNet in parallel for comparison."""
    env = InvertedPendulumEnv(domain_rand=False, max_steps=max_steps)
    obs6, hist, _ = env.reset(
        L=L, fc=fc, delay_steps=delay_steps, act_gain=act_gain,
        init_theta=init_theta, x_ref=x_ref,
    )
    rls = IntegralRLSEstimator(dt=env.dt)
    rls.reset(th0=env.prev_thq, thd0=0.0, xd0=0.0)

    # Excitation-latched neural benchmark state
    nn_invL_latched = 0.0  # corresponds to prior 75 mm
    nn_fc_latched = 0.5
    nn_initialized = False

    trace = {
        "t": [], "x": [], "theta": [], "u": [],
        "L_rls": [], "L_nn": [], "fc_nn": [],
    }
    failed = False
    for step in range(max_steps):
        invL_rls_norm = encode_invL_scalar(rls.beta)
        actor_in = np.concatenate([obs6, np.array([invL_rls_norm], dtype=np.float32)])
        with torch.no_grad():
            a_t = agent.actor.act_deterministic(
                torch.as_tensor(actor_in, device=agent.device).unsqueeze(0)
            )
            a = float(a_t.item())

        obs6, hist, _, _, done, info = env.step(a)
        L_rls = rls.update(info["th_meas"], info["thd_meas"], info["xd_meas"], u_cmd=a)

        # Compute exact IBP excitation |phi| to latch neural benchmark when settled
        phi_abs = 0.0
        if len(rls.int_buf) == rls.W and len(rls.thd_buf) == rls.W + 1:
            boundary = (
                rls.xd_buf[-1] * np.cos(rls.th_buf[-1])
                - rls.xd_buf[0] * np.cos(rls.th_buf[0])
            )
            phi_abs = abs(0.75 * (sum(rls.int_buf) + boundary))

        if phi_abs >= rls.min_phi:
            with torch.no_grad():
                z_nn = agent.sysid(
                    torch.as_tensor(hist, device=agent.device).unsqueeze(0)
                ).cpu().numpy()[0]
            if not nn_initialized:
                nn_invL_latched = float(z_nn[0])
                nn_fc_latched = float(z_nn[1])
                nn_initialized = True
            else:
                nn_invL_latched = 0.70 * nn_invL_latched + 0.30 * float(z_nn[0])
                nn_fc_latched = 0.70 * nn_fc_latched + 0.30 * float(z_nn[1])

        L_nn = env.decode_L(nn_invL_latched)
        fc_nn = env.decode_fc(nn_fc_latched)

        trace["t"].append((step + 1) * env.dt)
        trace["x"].append(info["x"])
        trace["theta"].append(info["theta"])
        trace["u"].append(a)
        trace["L_rls"].append(L_rls)
        trace["L_nn"].append(L_nn)
        trace["fc_nn"].append(fc_nn)

        if info["failed"]:
            failed = True
            break

    for k in trace:
        trace[k] = np.array(trace[k], dtype=np.float64)
    return trace, (not failed)


def compute_metrics(trace: dict, L_true: float) -> dict:
    t = trace["t"]
    th = trace["theta"]
    x = trace["x"]
    u = trace["u"]
    # Settling time: last instant |theta| > 0.02 rad
    bad = np.where(np.abs(th) > 0.02)[0]
    ts = float(t[bad[-1]] + 0.01) if len(bad) > 0 else 0.0
    # Steady-state window: last 1.0 s (100 steps)
    ss_th_max = float(np.max(np.abs(th[-100:]))) if len(th) >= 100 else float(np.max(np.abs(th)))
    ss_x_mean = float(np.mean(x[-100:])) if len(x) >= 100 else float(np.mean(x))
    ss_u_std = float(np.std(u[-100:])) if len(u) >= 100 else float(np.std(u))
    return {
        "ts": ts,
        "max_x_mm": float(np.max(np.abs(x)) * 1000.0),
        "ss_x_mm": float(ss_x_mean * 1000.0),
        "ss_th_rad": ss_th_max,
        "ss_u_std": ss_u_std,
        "rls_err_mm": float(abs(trace["L_rls"][-1] - L_true) * 1000.0),
        "nn_err_mm": float(abs(trace["L_nn"][-1] - L_true) * 1000.0),
    }


def evaluate_all_rods(agent: RlsSacAgent, n_trials: int = 25):
    """Evaluate 1~4 rods on 25 random initial angles in [-0.20, +0.20] rad + fixed +0.18 rad trace."""
    rng = np.random.default_rng(2026)
    summary = {}
    traces_nom = {}
    traces_harsh = {}

    for name, L, _ in RODS:
        # 1) Fixed +0.18 rad nominal test (10 ms delay, fc=0.25)
        tr_nom, ok_nom = run_episode_eval(agent, L=L, init_theta=0.18, fc=0.25, delay_steps=1)
        m_nom = compute_metrics(tr_nom, L)
        traces_nom[name] = tr_nom

        # 2) Harsh test (20 ms delay, fc=0.40, gain=0.92)
        tr_h, ok_h = run_episode_eval(agent, L=L, init_theta=0.18, fc=0.40, delay_steps=2, act_gain=0.92)
        m_h = compute_metrics(tr_h, L)
        traces_harsh[name] = tr_h

        # 3) 25-trial randomized evaluation in [-0.20, +0.20] rad
        succ, ts_list, ssx_list, ssth_list, rls_list, nn_list = 0, [], [], [], [], []
        for _ in range(n_trials):
            th0 = float(rng.uniform(-0.20, 0.20))
            fc = float(rng.uniform(0.05, 0.40))
            dly = int(rng.integers(1, 3))
            tr, ok = run_episode_eval(agent, L=L, init_theta=th0, fc=fc, delay_steps=dly)
            if ok:
                succ += 1
                mt = compute_metrics(tr, L)
                ts_list.append(mt["ts"])
                ssx_list.append(abs(mt["ss_x_mm"]))
                ssth_list.append(mt["ss_th_rad"])
                rls_list.append(mt["rls_err_mm"])
                nn_list.append(mt["nn_err_mm"])

        summary[name] = {
            "L_mm": round(L * 1000.0, 1),
            "sr_pct": round(100.0 * succ / n_trials, 1),
            "mean_ts_s": round(float(np.mean(ts_list)) if ts_list else 4.0, 3),
            "mean_abs_ss_x_mm": round(float(np.mean(ssx_list)) if ssx_list else 999.0, 2),
            "mean_ss_th_rad": round(float(np.mean(ssth_list)) if ssth_list else 9.9, 4),
            "nom_018": {k: round(v, 4) for k, v in m_nom.items()},
            "nom_ok": ok_nom,
            "harsh_018": {k: round(v, 4) for k, v in m_h.items()},
            "harsh_ok": ok_h,
            "mean_rls_err_mm": round(float(np.mean(rls_list)) if rls_list else 999.0, 2),
            "mean_nn_err_mm": round(float(np.mean(nn_list)) if nn_list else 999.0, 2),
        }
    return summary, traces_nom, traces_harsh


def quick_score(agent: RlsSacAgent) -> tuple[float, int, float, float, float, float]:
    """Deterministic 8-test score across all 4 rods at BOTH +0.18 and -0.18 rad."""
    score = 0.0
    passed = 0
    rod1_ripple = 9.9
    rod1_ssx = 999.0
    ts_vals = []
    ssx_vals = []
    for name, L, _ in RODS:
        w = 1.2 if name == "1号杆" else 1.0
        for init_th in (0.18, -0.18):
            tr, ok = run_episode_eval(agent, L=L, init_theta=init_th, fc=0.25, delay_steps=1)
            surv = len(tr["t"]) / 400.0
            score += 150.0 * surv
            if ok:
                passed += 1
                m = compute_metrics(tr, L)
                penalty = (
                    12.0 * m["ts"]
                    + 500.0 * m["ss_th_rad"]
                    + 0.8 * abs(m["ss_x_mm"])
                    + 25.0 * m["ss_u_std"]
                )
                score += 200.0 - w * penalty
                ts_vals.append(m["ts"])
                ssx_vals.append(abs(m["ss_x_mm"]))
                if name == "1号杆" and init_th > 0:
                    rod1_ripple = m["ss_th_rad"]
                    rod1_ssx = m["ss_x_mm"]
    mean_ts = float(np.mean(ts_vals)) if ts_vals else 4.0
    mean_abs_ssx = float(np.mean(ssx_vals)) if ssx_vals else 999.0
    return score, passed, rod1_ripple, rod1_ssx, mean_ts, mean_abs_ssx


def plot_results(logs: dict, traces_nom: dict, traces_harsh: dict):
    # 1. Training curve (Reward + Excitation-Gated SysIdNet MSE)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=160)
    steps = np.array(logs["env_steps"]) / 1000.0
    rets = np.array(logs["mean_ep_return"])
    axes[0].plot(steps, rets, color="#1f77b4", alpha=0.35, lw=1.2, label="批次完成回合均值")
    if len(rets) >= 7:
        win = 7
        sm = np.convolve(rets, np.ones(win) / win, mode="valid")
        axes[0].plot(steps[win - 1:], sm, color="#d62728", lw=2.2, label="平滑趋势")
    axes[0].set_title("GPU 64 并行纯从零 IBP-RLS + SAC 训练回报曲线")
    axes[0].set_xlabel("环境交互总步数 (千步, 10 ms/步)")
    axes[0].set_ylabel("回合累计奖励")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    u_steps = np.array(logs["sysid_steps"])
    mse_invL = np.array(logs["sysid_invL_mse"])
    mse_tot = np.array(logs["sysid_total_mse"])
    axes[1].semilogy(u_steps, mse_tot, color="#9467bd", alpha=0.45, lw=1.2, label="总加权 MSE (1/L + fc)")
    axes[1].semilogy(u_steps, mse_invL, color="#2ca02c", lw=2.0, label="激励门控 1/L 辨识 MSE")
    axes[1].set_title("改进型神经网络辨识器 SysIdNet 收敛曲线")
    axes[1].set_xlabel("SysIdNet 梯度更新步数")
    axes[1].set_ylabel("MSE Loss (对数坐标)")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "training_curve.png"))
    plt.close()

    # 2. Multi-rod evaluation (+0.18 rad)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.6), sharex=True, dpi=160)
    for name, L, color in RODS:
        tr = traces_nom[name]
        lbl = f"{name} (L={int(round(L*1000))}mm)"
        axes[0].plot(tr["t"], tr["theta"], color=color, lw=1.8, label=lbl)
        axes[1].plot(tr["t"], tr["x"], color=color, lw=1.8, label=lbl)
        axes[2].plot(tr["t"], tr["u"], color=color, lw=1.3, alpha=0.9, label=lbl)
    axes[0].axhline(0.0, color="k", ls=":", lw=1.0)
    axes[1].axhline(0.0, color="k", ls=":", lw=1.0)
    axes[2].axhline(0.0, color="k", ls=":", lw=1.0)
    axes[0].set_ylabel("摆杆角度 theta (rad)")
    axes[0].set_title("纯从零 IBP-RLS + SAC 策略在 1~4 号摆杆上的泛化稳摆控制 (初始倾角 +0.18 rad)")
    axes[0].legend(ncol=2, loc="upper right")
    axes[1].set_ylabel("小车位移 x (m)")
    axes[2].set_ylabel("控制加速度 u (m/s^2)")
    axes[2].set_xlabel("时间 (s)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "multi_rod_eval.png"))
    plt.close()

    # 3. SysID comparison: Default IBP-RLS vs Excitation-Latched SysIdNet (Nominal & Harsh)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.0), sharex=True, dpi=160)
    pairs = [("1号杆", 0.057), ("2号杆", 0.065), ("3号杆", 0.089), ("4号杆", 0.110)]
    for idx, (name, L) in enumerate(pairs):
        ax = axes[idx // 2, idx % 2]
        tr_n = traces_nom[name]
        tr_h = traces_harsh[name]
        L_mm = L * 1000.0
        ax.axhline(L_mm, color="k", ls="--", lw=1.4, label=f"真实 L={L_mm:.0f} mm")
        ax.plot(tr_n["t"], tr_n["L_rls"] * 1000.0, color="#1f77b4", lw=2.0, label="默认 IBP-RLS (标准10ms)")
        ax.plot(tr_h["t"], tr_h["L_rls"] * 1000.0, color="#17becf", ls="-.", lw=1.8, label="默认 IBP-RLS (严苛20ms+摩擦)")
        ax.plot(tr_n["t"], tr_n["L_nn"] * 1000.0, color="#ff7f0e", lw=1.7, label="改进 SysIdNet (标准10ms)")
        ax.plot(tr_h["t"], tr_h["L_nn"] * 1000.0, color="#d62728", ls=":", lw=1.7, label="改进 SysIdNet (严苛20ms)")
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
    print(f"=== Strict Pure From-Scratch GPU IBP-RLS + SAC on {device} ({gpu_name}) ===", flush=True)

    num_envs = 64
    total_iters = 10000       # Max 10,000 iters (640,000 env steps) with early stopping
    warmup_iters = 50         # 3,200 pure uniform random warmup steps (zero prior policy)
    sac_updates_per_iter = 16 # UTD = 0.25 -> large-batch (512) SAC updates
    sysid_updates_per_iter = 2
    batch_size = 512
    replay_capacity = 500_000
    eval_interval = 250
    early_stop_patience = 6   # 6 consecutive evals (1,500 iters) plateau after 8/8 pass
    early_stop_min_delta = 6.0

    env = VecInvertedPendulumGPU(num_envs=num_envs, device=device, seed=42)
    agent = RlsSacAgent(actor_obs_dim=7, hist_dim=48, param_dim=2, a_max=15.0, device=device)

    total_sac_updates = (total_iters - warmup_iters) * sac_updates_per_iter
    total_sysid_updates = (total_iters - warmup_iters) * sysid_updates_per_iter

    def make_flat_cosine_lambda(total_steps: int, flat_frac: float, min_ratio: float):
        flat_steps = int(total_steps * flat_frac)
        decay_steps = max(1, total_steps - flat_steps)
        def lr_lambda(step: int) -> float:
            if step <= flat_steps:
                return 1.0
            prog = min(1.0, (step - flat_steps) / decay_steps)
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
        return lr_lambda

    # Constant LR through first 5,000 iters so Rods 3 & 4 converge cleanly, then gentle cosine decay
    actor_sched = torch.optim.lr_scheduler.LambdaLR(
        agent.opt_actor, make_flat_cosine_lambda(total_sac_updates, flat_frac=0.50, min_ratio=0.25)
    )
    critic_sched = torch.optim.lr_scheduler.LambdaLR(
        agent.opt_critic, make_flat_cosine_lambda(total_sac_updates, flat_frac=0.50, min_ratio=0.25)
    )
    sysid_sched = torch.optim.lr_scheduler.LambdaLR(
        agent.opt_sysid, make_flat_cosine_lambda(total_sysid_updates, flat_frac=0.30, min_ratio=0.08)
    )

    buf = GpuReplayBuffer(capacity=replay_capacity, actor_obs_dim=7, param_dim=2, device=torch.device(device))
    ex_buf = ExcitedSysIdBuffer(capacity=200_000, hist_dim=48, param_dim=2, device=torch.device(device))

    actor_obs = env.get_actor_obs(env.obs_hist[:, -1, :])
    true_param = env.get_true_param()
    ep_ret = torch.zeros((num_envs,), device=device)
    recent_rets = []

    logs = {"env_steps": [], "mean_ep_return": [], "sysid_steps": [], "sysid_invL_mse": [], "sysid_total_mse": []}
    sysid_grad_steps = 0
    best_passed = -1
    best_score = -1e9
    best_iter = 0
    best_8of8_score = -1e9
    reached_8of8 = False
    no_improve_evals = 0
    early_stopped = False
    actual_iters = 0
    best_sysid_mse = 1e9
    best_sysid_sd = None
    best_path = os.path.join(OUT_DIR, "sysid_sac_checkpoint.pt")

    t_start = time.perf_counter()
    for it in range(1, total_iters + 1):
        actual_iters = it
        with torch.no_grad():
            if it <= warmup_iters:
                act_norm = torch.empty((num_envs, 1), device=device).uniform_(-0.8, 0.8)
            else:
                act_norm, _ = agent.actor.sample(actor_obs)

        act_phys = act_norm * agent.a_max
        next_actor_obs, flat_hist, step_param, rew, failed, done, abs_phi = env.step(act_phys)
        buf.add_batch(actor_obs, true_param, act_norm, rew, next_actor_obs, failed)
        ex_buf.add_masked(flat_hist, step_param, (abs_phi >= env.rls_min_phi) & (~failed))

        ep_ret += rew
        if done.any():
            done_idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
            recent_rets.extend(ep_ret[done_idx].detach().cpu().tolist())
            ep_ret[done_idx] = 0.0
            env.reset_idx(done_idx)

        actor_obs = env.get_actor_obs(env.obs_hist[:, -1, :])
        true_param = env.get_true_param()

        if it > warmup_iters and buf.size >= batch_size:
            for _ in range(sac_updates_per_iter):
                agent.update_sac(buf, batch_size=batch_size)
                actor_sched.step()
                critic_sched.step()
            if ex_buf.size >= 1024:
                for _ in range(sysid_updates_per_iter):
                    ls_tot_t, ls_invL_t = agent.update_sysid(ex_buf, batch_size=512)
                    sysid_sched.step()
                    sysid_grad_steps += 1
                if it % 25 == 0:
                    invL_val = float(ls_invL_t.item())
                    logs["sysid_steps"].append(sysid_grad_steps)
                    logs["sysid_invL_mse"].append(invL_val)
                    logs["sysid_total_mse"].append(float(ls_tot_t.item()))
                    if len(logs["sysid_invL_mse"]) >= 5:
                        sm_mse = float(np.mean(logs["sysid_invL_mse"][-5:]))
                        if sm_mse < best_sysid_mse:
                            best_sysid_mse = sm_mse
                            best_sysid_sd = {k: v.detach().cpu().clone() for k, v in agent.sysid.state_dict().items()}

        if it % 40 == 0 and recent_rets:
            mean_r = float(np.mean(recent_rets[-128:]))
            logs["env_steps"].append(it * num_envs)
            logs["mean_ep_return"].append(mean_r)

        if it % eval_interval == 0 or it == total_iters:
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start
            env_steps = it * num_envs
            sc, passed, r1_rip, r1_ssx, mean_ts, mean_abs_ssx = quick_score(agent)
            mean_r = float(np.mean(recent_rets[-128:])) if recent_rets else 0.0
            invL_str = f"{logs['sysid_invL_mse'][-1]:.5f}" if logs["sysid_invL_mse"] else "n/a"
            tag = ""
            if (passed > best_passed) or (passed == best_passed and sc > best_score):
                best_passed = passed
                best_score = sc
                best_iter = it
                agent.save(best_path)
                tag = " [BEST SAVED]"

            if passed == 8:
                reached_8of8 = True
                if sc > best_8of8_score + early_stop_min_delta:
                    best_8of8_score = sc
                    no_improve_evals = 0
                else:
                    no_improve_evals += 1
            elif reached_8of8:
                no_improve_evals += 1

            es_str = f" | ES {no_improve_evals}/{early_stop_patience}" if reached_8of8 else ""
            lr_a = agent.opt_actor.param_groups[0]["lr"]
            print(
                f"Iter {it:5d}/{total_iters} | Steps {env_steps:7,d} | {env_steps/elapsed:6,.0f} stp/s | "
                f"Ret {mean_r:6.1f} | Pass {passed}/8 | ts={mean_ts:.2f}s |x|={mean_abs_ssx:4.1f}mm | "
                f"R1 th={r1_rip:.4f} x={r1_ssx:+.1f}mm | MSE {invL_str} | lr {lr_a:.1e} | Sc {sc:7.1f}{es_str}{tag}",
                flush=True,
            )

            if reached_8of8 and no_improve_evals >= early_stop_patience:
                early_stopped = True
                print(
                    f"\n>>> Early stopping triggered at Iter {it} "
                    f"(8/8 passed, no score gain > {early_stop_min_delta:.1f} for {early_stop_patience} evals). "
                    f"Best iter: {best_iter} (Score {best_score:.1f}).",
                    flush=True,
                )
                break

    if device == "cuda":
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t_start
    total_env_steps = actual_iters * num_envs
    actual_sac_updates = max(0, actual_iters - warmup_iters) * sac_updates_per_iter
    print(f"\nTraining finished at Iter {actual_iters} in {total_time:.2f}s ({total_env_steps/total_time:,.0f} env steps/s)", flush=True)

    # Load best actor checkpoint and attach best converged SysIdNet weights
    final_sysid_sd = {k: v.detach().cpu().clone() for k, v in agent.sysid.state_dict().items()}
    final_sysid_sm = float(np.mean(logs["sysid_invL_mse"][-5:])) if len(logs["sysid_invL_mse"]) >= 5 else (
        logs["sysid_invL_mse"][-1] if logs["sysid_invL_mse"] else 1e9
    )
    agent.load(best_path)
    if best_sysid_sd is not None and best_sysid_mse <= final_sysid_sm:
        agent.sysid.load_state_dict({k: v.to(agent.device) for k, v in best_sysid_sd.items()})
    else:
        agent.sysid.load_state_dict({k: v.to(agent.device) for k, v in final_sysid_sd.items()})
    agent.save(best_path)

    summary, traces_nom, traces_harsh = evaluate_all_rods(agent, n_trials=25)
    peak_ret = round(float(max(logs["mean_ep_return"])), 2) if logs["mean_ep_return"] else None
    summary["_meta"] = {
        "device": gpu_name,
        "num_envs": num_envs,
        "max_iters": total_iters,
        "actual_iters": actual_iters,
        "early_stopped": early_stopped,
        "best_iter": best_iter,
        "best_passed_8": best_passed,
        "best_score": round(float(best_score), 2),
        "peak_mean_return": peak_ret,
        "total_env_steps": total_env_steps,
        "total_sac_updates": actual_sac_updates,
        "train_seconds": round(total_time, 2),
        "env_steps_per_sec": round(total_env_steps / total_time, 1),
        "final_sysid_invL_mse": round(logs["sysid_invL_mse"][-1], 6) if logs["sysid_invL_mse"] else None,
        "best_sysid_invL_mse": round(float(best_sysid_mse), 6) if best_sysid_sd is not None else None,
        "gamma": agent.gamma,
        "replay_capacity": replay_capacity,
        "default_identifier": "IBP-RLS",
    }

    with open(os.path.join(OUT_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_results(logs, traces_nom, traces_harsh)
    print("\n=== Final 4-Rod Summary (Best Checkpoint, Default IBP-RLS) ===", flush=True)
    for name, _, _ in RODS:
        s = summary[name]
        n0 = s["nom_018"]
        h0 = s["harsh_018"]
        print(
            f"{name} (L={s['L_mm']}mm): SR={s['sr_pct']}% | mean_ts={s['mean_ts_s']:.3f}s | "
            f"nom_ts={n0['ts']:.2f}s | ss_x={n0['ss_x_mm']:+.2f}mm | ss_th={n0['ss_th_rad']:.4f}rad | "
            f"ss_u_std={n0['ss_u_std']:.3f} | IBP-RLS_err(nom/harsh)={n0['rls_err_mm']:.2f}/{h0['rls_err_mm']:.2f}mm | "
            f"SysIdNet_err(nom/harsh)={n0['nn_err_mm']:.2f}/{h0['nn_err_mm']:.2f}mm",
            flush=True,
        )


if __name__ == "__main__":
    main()
