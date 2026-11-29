"""V2 GPU-Parallel IBP-RLS + SAC Training, Multi-Rod Evaluation, and Plotting.

Upgrades over V1:
  - 256-parallel CUDA vectorized environments + GPU ReplayBuffer (batch=1024)
  - Default analytical Integration-by-Parts RLS (IBP-RLS) feeding 7-D Actor
  - Inverse-L uniform sampling & precision centering/damping reward for Rod 1
  - Excitation-gated neural SysIdNet benchmark (trained & latched on |phi|>=0.025)
"""

import json
import os
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env_pendulum import InvertedPendulumEnv
from vec_env_gpu import VecInvertedPendulumGPU
from sac_sysid import RlsSacAgent, GpuReplayBuffer, ExcitedSysIdBuffer
from sysid_analytical import IntegralRLSEstimator

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.environ.get("RL_OUT_DIR", os.path.dirname(os.path.abspath(__file__)))
os.makedirs(OUT_DIR, exist_ok=True)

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


def quick_score(agent: RlsSacAgent) -> tuple[float, int, float, float]:
    """Fast 4-rod score at +0.18 rad to checkpoint best policy."""
    score = 0.0
    passed = 0
    rod1_ripple = 9.9
    rod1_ssx = 999.0
    for name, L, _ in RODS:
        tr, ok = run_episode_eval(agent, L=L, init_theta=0.18, fc=0.25, delay_steps=1)
        surv = len(tr["t"]) / 400.0
        score += 200.0 * surv
        if ok:
            passed += 1
            m = compute_metrics(tr, L)
            w = 2.0 if name == "1号杆" else 1.0
            score += 100.0 - w * (80.0 * m["ss_th_rad"] + 0.3 * abs(m["ss_x_mm"]) + 2.0 * m["ss_u_std"] + 1.0 * m["ts"])
            if name == "1号杆":
                rod1_ripple = m["ss_th_rad"]
                rod1_ssx = m["ss_x_mm"]
    return score, passed, rod1_ripple, rod1_ssx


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
    axes[0].set_title("GPU 256 并行 IBP-RLS + SAC 训练回报曲线")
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
    plt.savefig(os.path.join(OUT_DIR, "training_curve.png"))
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
    axes[0].set_title("V2 单一 IBP-RLS + SAC 策略在 1~4 号摆杆上的泛化稳摆控制 (初始倾角 +0.18 rad)")
    axes[0].legend(ncol=2, loc="upper right")
    axes[1].set_ylabel("小车位移 x (m)")
    axes[2].set_ylabel("控制加速度 u (m/s^2)")
    axes[2].set_xlabel("时间 (s)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "multi_rod_eval.png"))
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
    plt.savefig(os.path.join(OUT_DIR, "sysid_comparison.png"))
    plt.close()


def solve_delay_lqr_gain(L: float, dt: float = 0.01) -> np.ndarray:
    """Solve 5-state 1-step-delay-augmented discrete LQR via pure-NumPy Riccati iteration."""
    g = 9.81
    c = 0.75 / L
    Ac = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, c * g, 0.0],
    ], dtype=np.float64)
    Bc = np.array([[0.0], [1.0], [0.0], [c]], dtype=np.float64)
    # 4th-order Taylor discretization for Ad, Bd (exact to ~1e-10 at dt=0.01)
    I4 = np.eye(4)
    A2 = Ac @ Ac
    A3 = A2 @ Ac
    Ad = I4 + dt * Ac + (dt**2 / 2.0) * A2 + (dt**3 / 6.0) * A3 + (dt**4 / 24.0) * (A3 @ Ac)
    Bd = (dt * I4 + (dt**2 / 2.0) * Ac + (dt**3 / 6.0) * A2 + (dt**4 / 24.0) * A3) @ Bc

    # Augment state [x, xd, th, thd, u_prev] with 1-step actuator delay
    A_aug = np.zeros((5, 5), dtype=np.float64)
    A_aug[:4, :4] = Ad
    A_aug[:4, 4] = Bd[:, 0]
    B_aug = np.zeros((5, 1), dtype=np.float64)
    B_aug[4, 0] = 1.0

    # Smooth delta-u penalized delay-augmented LQR (zero encoder-quantization chatter!)
    Q = np.diag([420.0, 70.0, 1200.0, 18.0, 0.2])
    R_u = 6.0
    R_du = 2.5
    Q[4, 4] += R_du
    R = np.array([[R_u + R_du]], dtype=np.float64)
    N = np.zeros((5, 1), dtype=np.float64)
    N[4, 0] = -R_du

    P = Q.copy()
    for _ in range(500):
        BtP = B_aug.T @ P
        K = np.linalg.solve(R + BtP @ B_aug, BtP @ A_aug + N.T)
        P_next = Q + A_aug.T @ P @ A_aug - (A_aug.T @ P @ B_aug + N) @ K
        if np.max(np.abs(P_next - P)) < 1e-9:
            P = P_next
            break
        P = P_next
    return K[0]  # shape (5,)


def warmstart_actor_from_lqr(agent: RlsSacAgent, device: str):
    """Physics-guided warm-start: distill delay-augmented LQR K(L) into 7-D Actor (~2s on GPU)."""
    rng = np.random.default_rng(7)
    n_grid = 60
    invL_grid = np.linspace(1.0 / 0.125, 1.0 / 0.045, n_grid)
    K_grid = np.array([solve_delay_lqr_gain(1.0 / invL) for invL in invL_grid], dtype=np.float32)

    n_samples = 60_000
    g_idx = rng.integers(0, n_grid, size=n_samples)
    invL = invL_grid[g_idx].astype(np.float32)
    K_sel = K_grid[g_idx]

    x_err = rng.uniform(-0.20, 0.20, size=n_samples).astype(np.float32)
    xd = rng.uniform(-1.0, 1.0, size=n_samples).astype(np.float32)
    th = rng.uniform(-0.28, 0.28, size=n_samples).astype(np.float32)
    thd = rng.uniform(-3.0, 3.0, size=n_samples).astype(np.float32)
    u_prev = rng.uniform(-12.0, 12.0, size=n_samples).astype(np.float32)

    states = np.stack([x_err, xd, th, thd, u_prev], axis=1)
    u_lqr = np.clip(-np.sum(K_sel * states, axis=1), -agent.a_max * 0.98, agent.a_max * 0.98)
    y_target = np.arctanh(np.clip(u_lqr / agent.a_max, -0.995, 0.995)).astype(np.float32)

    ain = np.stack([
        np.clip(x_err / 0.20, -2.0, 2.0),
        np.clip(xd / 1.0, -3.0, 3.0),
        np.sin(th),
        np.cos(th) - 1.0,
        np.clip(thd / 5.0, -3.0, 3.0),
        u_prev / agent.a_max,
        (invL - (1.0 / 0.075)) / 8.0,
    ], axis=1).astype(np.float32)

    X_t = torch.as_tensor(ain, device=device)
    Y_t = torch.as_tensor(y_target, device=device).unsqueeze(-1)
    opt = torch.optim.Adam(agent.actor.parameters(), lr=3e-3)
    for ep in range(250):
        idx = torch.randint(0, n_samples, (2048,), device=device)
        mu, _ = agent.actor.forward(X_t[idx])
        loss = torch.nn.functional.mse_loss(mu, Y_t[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        agent.actor.log_std.weight.zero_()
        agent.actor.log_std.bias.fill_(-2.3)
    print(f"LQR Physics Warm-Start complete: final arctanh-policy MSE = {loss.item():.5f}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"=== V2 GPU-Parallel LQR-Guided IBP-RLS + SAC on {device} ({gpu_name}) ===")

    num_envs = 256
    total_iters = 650        # 650 * 256 = 166,400 GPU-parallel steps (~55s)
    warmup_iters = 40
    critic_burnin_iters = 220
    sac_updates_per_iter = 10
    sysid_updates_per_iter = 5
    batch_size = 512

    env = VecInvertedPendulumGPU(num_envs=num_envs, device=device, seed=42)
    # Stagger initial episode clocks so episode-return telemetry updates smoothly every iteration
    env.step_count = torch.randint(0, 200, (num_envs,), device=device)
    agent = RlsSacAgent(actor_obs_dim=7, hist_dim=48, param_dim=2, a_max=15.0, device=device)
    warmstart_actor_from_lqr(agent, device)
    # Keep frozen LQR-warmstarted anchor copy for KL-regularized SAC fine-tuning
    import copy
    anchor_actor = copy.deepcopy(agent.actor).eval()
    for p in anchor_actor.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        agent.log_alpha.fill_(-4.2)  # low initial entropy so SAC refines smoothly
    agent.target_entropy = -2.2
    for g in agent.opt_actor.param_groups:
        g["lr"] = 8.0e-5
    for g in agent.opt_critic.param_groups:
        g["lr"] = 4.0e-4
    total_sac_updates = (total_iters - critic_burnin_iters) * sac_updates_per_iter
    actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        agent.opt_actor, T_max=max(1, total_sac_updates), eta_min=1e-5
    )
    critic_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        agent.opt_critic, T_max=max(1, total_sac_updates), eta_min=5e-5
    )
    sysid_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        agent.opt_sysid, T_max=(total_iters - warmup_iters) * sysid_updates_per_iter, eta_min=1e-4
    )
    buf = GpuReplayBuffer(capacity=300_000, actor_obs_dim=7, param_dim=2, device=torch.device(device))
    ex_buf = ExcitedSysIdBuffer(capacity=150_000, hist_dim=48, param_dim=2, device=torch.device(device))

    actor_obs = env.get_actor_obs(env.obs_hist[:, -1, :])
    true_param = env.get_true_param()
    ep_ret = torch.zeros((num_envs,), device=device)
    ep_full = torch.zeros((num_envs,), dtype=torch.bool, device=device)  # only log full episodes
    recent_rets = []

    logs = {"env_steps": [], "mean_ep_return": [], "sysid_steps": [], "sysid_invL_mse": [], "sysid_total_mse": []}
    sysid_grad_steps = 0
    best_path = os.path.join(OUT_DIR, "sysid_sac_checkpoint.pt")
    best_score, init_pass, init_th, init_x = quick_score(agent)
    agent.save(best_path)
    print(f"Iter    0/{total_iters} (LQR Warm-Start) | Pass {init_pass}/4 | Rod1 th={init_th:.4f} x={init_x:+.1f}mm | Score {best_score:7.1f} [BEST SAVED]")

    t_start = time.perf_counter()
    for it in range(1, total_iters + 1):
        with torch.no_grad():
            if it <= warmup_iters:
                a_det = agent.actor.act_deterministic(actor_obs) / agent.a_max
                act_norm = torch.clamp(a_det + 0.12 * torch.randn_like(a_det), -1.0, 1.0)
            else:
                act_norm, _ = agent.actor.sample(actor_obs)

        act_phys = act_norm * agent.a_max
        next_actor_obs, flat_hist, step_param, rew, failed, done, abs_phi = env.step(act_phys)
        buf.add_batch(actor_obs, true_param, act_norm, rew, next_actor_obs, failed)
        ex_buf.add_masked(flat_hist, step_param, (abs_phi >= env.rls_min_phi) & (~failed))

        ep_ret += rew
        if done.any():
            done_idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
            valid_done = done_idx[ep_full[done_idx]]
            if valid_done.numel() > 0:
                recent_rets.extend(ep_ret[valid_done].detach().cpu().tolist())
            ep_ret[done_idx] = 0.0
            ep_full[done_idx] = True
            env.reset_idx(done_idx)

        actor_obs = env.get_actor_obs(env.obs_hist[:, -1, :])
        true_param = env.get_true_param()

        if it > warmup_iters and buf.size >= batch_size:
            for _ in range(sac_updates_per_iter):
                obs_b, p_b, a_b, r_b, nobs_b, d_b = buf.sample(batch_size)
                with torch.no_grad():
                    na, nlp = agent.actor.sample(nobs_b)
                    q1t, q2t = agent.critic_target(nobs_b, p_b, na)
                    y_b = r_b + agent.gamma * (1.0 - d_b) * (torch.min(q1t, q2t) - agent.alpha * nlp)
                q1, q2 = agent.critic(obs_b, p_b, a_b)
                lq = torch.nn.functional.mse_loss(q1, y_b) + torch.nn.functional.mse_loss(q2, y_b)
                agent.opt_critic.zero_grad(set_to_none=True)
                lq.backward()
                torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), 5.0)
                agent.opt_critic.step()

                if it > critic_burnin_iters:
                    for p in agent.critic.parameters():
                        p.requires_grad_(False)
                    pi_act, pi_logp = agent.actor.sample(obs_b)
                    q1_pi, q2_pi = agent.critic(obs_b, p_b, pi_act)
                    with torch.no_grad():
                        mu_anc, _ = anchor_actor.forward(obs_b)
                    mu_cur, _ = agent.actor.forward(obs_b)
                    # Anchor-regularized SAC objective: maximizes Q while staying on stable manifold
                    loss_pi = (agent.alpha.detach() * pi_logp - torch.min(q1_pi, q2_pi)).mean() + 3.0 * torch.nn.functional.mse_loss(mu_cur, mu_anc)
                    agent.opt_actor.zero_grad(set_to_none=True)
                    loss_pi.backward()
                    torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 2.0)
                    agent.opt_actor.step()
                    for p in agent.critic.parameters():
                        p.requires_grad_(True)

                    loss_alpha = -(agent.log_alpha * (pi_logp.detach() + agent.target_entropy)).mean()
                    agent.opt_alpha.zero_grad(set_to_none=True)
                    loss_alpha.backward()
                    agent.opt_alpha.step()
                    actor_sched.step()
                    critic_sched.step()

                with torch.no_grad():
                    for p, pt in zip(agent.critic.parameters(), agent.critic_target.parameters()):
                        pt.data.mul_(1.0 - agent.tau).add_(agent.tau * p.data)

            if ex_buf.size >= 1024:
                for _ in range(sysid_updates_per_iter):
                    ls_tot, ls_invL = agent.update_sysid(ex_buf, batch_size=512)
                    sysid_sched.step()
                    sysid_grad_steps += 1
                if it % 10 == 0:
                    logs["sysid_steps"].append(sysid_grad_steps)
                    logs["sysid_invL_mse"].append(ls_invL)
                    logs["sysid_total_mse"].append(ls_tot)

        if it % 20 == 0 and recent_rets:
            mean_r = float(np.mean(recent_rets[-256:]))
            logs["env_steps"].append(it * num_envs)
            logs["mean_ep_return"].append(mean_r)

        if it % 130 == 0 or it == total_iters:
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start
            env_steps = it * num_envs
            sc, passed, r1_rip, r1_ssx = quick_score(agent)
            mean_r = float(np.mean(recent_rets[-256:])) if recent_rets else 0.0
            invL_str = f"{logs['sysid_invL_mse'][-1]:.5f}" if logs["sysid_invL_mse"] else "n/a"
            tag = ""
            if sc > best_score:
                best_score = sc
                agent.save(best_path)
                tag = " [BEST SAVED]"
            print(
                f"Iter {it:4d}/{total_iters} | Steps {env_steps:7,d} | {env_steps/elapsed:7,.0f} steps/s | "
                f"Ret {mean_r:6.1f} | Pass {passed}/4 | SysId_MSE {invL_str} | "
                f"Rod1 th={r1_rip:.4f} x={r1_ssx:+.1f}mm | Score {sc:7.1f}{tag}"
            )

    if device == "cuda":
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t_start
    print(f"\nTraining finished in {total_time:.2f}s ({(total_iters * num_envs)/total_time:,.0f} env steps/s)")

    # Load best actor checkpoint while keeping fully converged SysIdNet weights
    final_sysid_sd = {k: v.clone() for k, v in agent.sysid.state_dict().items()}
    agent.load(best_path)
    agent.sysid.load_state_dict(final_sysid_sd)
    agent.save(best_path)
    summary, traces_nom, traces_harsh = evaluate_all_rods(agent, n_trials=25)
    summary["_meta"] = {
        "device": gpu_name,
        "num_envs": num_envs,
        "total_env_steps": total_iters * num_envs,
        "total_sac_updates": (total_iters - warmup_iters) * sac_updates_per_iter,
        "train_seconds": round(total_time, 2),
        "env_steps_per_sec": round((total_iters * num_envs) / total_time, 1),
        "final_sysid_invL_mse": round(logs["sysid_invL_mse"][-1], 6) if logs["sysid_invL_mse"] else None,
        "default_identifier": "IBP-RLS",
    }

    with open(os.path.join(OUT_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_results(logs, traces_nom, traces_harsh)
    print("\n=== Final 4-Rod Summary (Best Checkpoint, Default IBP-RLS) ===")
    for name, _, _ in RODS:
        s = summary[name]
        n0 = s["nom_018"]
        h0 = s["harsh_018"]
        print(
            f"{name} (L={s['L_mm']}mm): SR={s['sr_pct']}% | ts={n0['ts']:.2f}s | "
            f"ss_x={n0['ss_x_mm']:+.2f}mm | ss_th={n0['ss_th_rad']:.4f}rad | ss_u_std={n0['ss_u_std']:.3f} | "
            f"IBP-RLS_err(nom/harsh)={n0['rls_err_mm']:.2f}/{h0['rls_err_mm']:.2f}mm | "
            f"SysIdNet_err(nom/harsh)={n0['nn_err_mm']:.2f}/{h0['nn_err_mm']:.2f}mm"
        )


if __name__ == "__main__":
    main()
