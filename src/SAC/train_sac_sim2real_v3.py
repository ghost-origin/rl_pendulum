"""Sim2Real v3 Pure From-Scratch 8-D SAC Training & Evaluation.

Root-cause upgrades over v2:
  1. Drift-immune IBP-RLS (min_phi=0.075, 1.5s catch lock, beta in [7.5, 22.0])
  2. Eliminates long-rod 0.45 Hz cart oscillation via 5.0 s horizon + 1.00*xd^2 damping
  3. Calmer short-rod catch via wider thd0 [-1.2, 1.2] + 0.18*da^2 smoothness
  4. Real-time Jacobian cart damping ratio monitor (z57 / z110) during training
  5. Strict zero-overwrite outputs: checkpoints/sac_sim2real_v3 & assets/sac_sim2real_v3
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

from vec_env_pure_sac_sim2real_v3 import VecSim2RealV3PendulumGPU
from sac_agent import RlsSacAgent, GpuReplayBuffer, ExcitedSysIdBuffer

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.environ.get("RL_OUT_DIR", os.path.join(_ROOT_DIR, "checkpoints", "sac_sim2real_v3"))
ASSETS_DIR = os.environ.get("RL_ASSETS_DIR", os.path.join(_ROOT_DIR, "assets", "sac_sim2real_v3"))
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

RODS = [
    ("1号杆", 0.057, "#1f77b4"),
    ("2号杆", 0.065, "#ff7f0e"),
    ("3号杆", 0.089, "#2ca02c"),
    ("4号杆", 0.110, "#d62728"),
]

A_MAX = 10.0
INVL_CENTER = 1.0 / 0.075
INVL_SCALE = 8.0


def encode_invL_v3(beta: float) -> float:
    return float(np.clip((beta - INVL_CENTER) / INVL_SCALE, -0.75, 1.15))


def save_v3_checkpoint(agent: RlsSacAgent, path: str):
    torch.save(
        {
            "version": "v3_sim2real_8d_pure_sac",
            "actor_in_dim": 8,
            "param_dim": 8,
            "a_max": agent.a_max,
            "rls_min_phi": 0.075,
            "rls_lock_steps": 150,
            "rls_beta_min": 7.5,
            "rls_beta_max": 22.0,
            "invL_clip": [-0.75, 1.15],
            "actor": agent.actor.state_dict(),
            "sysid": agent.sysid.state_dict(),
            "critic": agent.critic.state_dict(),
            "log_alpha": agent.log_alpha.detach().cpu(),
        },
        path,
    )


def compute_zeta_x(agent: RlsSacAgent, L_m: float) -> float:
    """Compute exact local linearized cart damping ratio zeta_x = K_xd / (2*sqrt(|K_x|))."""
    invL_n = encode_invL_v3(1.0 / L_m)
    with torch.enable_grad():
        x0 = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, invL_n, 0.0]], device=agent.device, requires_grad=True)
        h1 = torch.tanh(agent.actor.fc1(x0))
        h2 = torch.tanh(agent.actor.fc2(h1))
        u = (torch.tanh(agent.actor.mu(h2)) * agent.a_max).sum()
        g = torch.autograd.grad(u, x0)[0][0].detach().cpu().numpy()
    k_x = float(g[0] / 0.20)
    k_xd = float(g[1] / 1.0)
    return float(k_xd / (2.0 * math.sqrt(max(abs(k_x), 1e-6)) + 1e-9))


def _deriv_v3_np(s, u_app, L, fc, bx, gain, u_dz, k_rod, b_th, u_bias):
    xd, th, thd = s[1], s[2], s[3]
    u_dz_out = math.copysign(max(abs(u_app) - u_dz, 0.0), u_app) if abs(u_app) > u_dz else 0.0
    stribeck = fc * (1.0 + 0.25 * math.exp(-((xd / 0.03) ** 2))) * math.tanh(xd / 0.02)
    u_eff = float(np.clip(gain * u_dz_out, -15.0, 15.0)) - stribeck - bx * xd + u_bias
    c = (0.75 * k_rod) / L
    thdd = c * (9.81 * math.sin(th) + u_eff * math.cos(th)) - b_th * thd
    return np.array([xd, u_eff, thd, thdd], dtype=np.float64)


def run_sim2real_v3_eval(
    agent: RlsSacAgent,
    L: float,
    init_theta: float = 0.18,
    init_thd: float = 0.0,
    fc: float = 0.25,
    bx: float = 1.0,
    delay_steps: int = 2,
    alpha_a: float = 0.70,
    act_gain: float = 1.20,
    u_dz: float = 0.15,
    k_rod: float = 1.0,
    b_th: float = 0.01,
    u_bias: float = 0.05,
    max_steps: int = 500,
):
    """Single-env real-bench v3 evaluator matching VecSim2RealV3PendulumGPU identically."""
    dt = 0.01
    h = dt / 5.0
    qx = 0.09424776 / 4000.0
    qth = 2.0 * np.pi / 4000.0
    W = 6

    s = np.array([0.0, 0.0, init_theta, init_thd], dtype=np.float64)
    prev_xq = round(s[0] / qx) * qx
    prev_thq = round(s[2] / qth) * qth
    xd_m = 0.0
    thd_m = init_thd
    prev_a = 0.0
    prev_a2 = 0.0
    u_act = 0.0
    u_hist = [0.0, 0.0, 0.0]

    beta = INVL_CENTER
    P = 200.0
    th_buf = [prev_thq] * (W + 1)
    thd_buf = [init_thd] * (W + 1)
    xd_buf = [0.0] * (W + 1)
    int_buf = [0.0] * W
    rls_fill = 0

    trace = {"t": [], "x": [], "theta": [], "u": [], "L_rls": []}
    ep_ret = 0.0
    failed = False

    for step in range(max_steps):
        actor_in = np.array([
            np.clip(prev_xq / 0.20, -2.0, 2.0),
            np.clip(xd_m / 1.0, -3.0, 3.0),
            math.sin(prev_thq),
            math.cos(prev_thq) - 1.0,
            np.clip(thd_m / 5.0, -3.0, 3.0),
            prev_a / A_MAX,
            encode_invL_v3(beta),
            prev_a2 / A_MAX,
        ], dtype=np.float32)

        with torch.no_grad():
            a_raw = float(agent.actor.act_deterministic(
                torch.as_tensor(actor_in, device=agent.device).unsqueeze(0)
            ).item())

        a = float(np.clip(a_raw, -A_MAX, A_MAX))
        da = a - prev_a
        prev_a2 = prev_a
        prev_a = a

        u_del = u_hist[2] if delay_steps == 1 else (u_hist[1] if delay_steps == 2 else u_hist[0])
        u_hist = [u_hist[1], u_hist[2], a]
        u_act = (1.0 - alpha_a) * u_act + alpha_a * u_del

        for _ in range(5):
            k1 = _deriv_v3_np(s, u_act, L, fc, bx, act_gain, u_dz, k_rod, b_th, u_bias)
            k2 = _deriv_v3_np(s + 0.5 * h * k1, u_act, L, fc, bx, act_gain, u_dz, k_rod, b_th, u_bias)
            k3 = _deriv_v3_np(s + 0.5 * h * k2, u_act, L, fc, bx, act_gain, u_dz, k_rod, b_th, u_bias)
            k4 = _deriv_v3_np(s + h * k3, u_act, L, fc, bx, act_gain, u_dz, k_rod, b_th, u_bias)
            s = s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        xq = round(s[0] / qx) * qx
        thq = round(s[2] / qth) * qth
        xd_m = (xq - prev_xq) / dt
        thd_m = (thq - prev_thq) / dt
        prev_xq, prev_thq = xq, thq

        f0 = 9.81 * math.sin(th_buf[-1]) + xd_buf[-1] * thd_buf[-1] * math.sin(th_buf[-1])
        f1 = 9.81 * math.sin(thq) + xd_m * thd_m * math.sin(thq)
        step_int = 0.5 * (f0 + f1) * dt
        th_buf = th_buf[1:] + [thq]
        thd_buf = thd_buf[1:] + [thd_m]
        xd_buf = xd_buf[1:] + [xd_m]
        int_buf = int_buf[1:] + [step_int]
        rls_fill += 1

        if rls_fill >= W:
            boundary = xd_m * math.cos(thq) - xd_buf[0] * math.cos(th_buf[0])
            phi = 0.75 * (sum(int_buf) + boundary)
            y = thd_m - thd_buf[0]
            in_catch = ((step + 1) <= 150) and (abs(phi) >= 0.075)
            strong_d = (abs(phi) >= 0.14) and (abs(thd_m) >= 0.35)
            if in_catch or strong_d:
                denom = 0.985 + (phi * phi) * P
                K_g = (P * phi) / denom
                beta = float(np.clip(beta + K_g * (y - phi * beta), 7.5, 22.0))
                P = float(np.clip((1.0 - K_g * phi) * P / 0.985, 1e-4, 500.0))

        rail_pen = 60.0 * (max(abs(s[0]) - 0.10, 0.0) ** 2)
        cost = (
            10.0 * (s[2] ** 2) + 0.30 * (s[3] ** 2) + 10.0 * (s[0] ** 2)
            + 1.00 * (s[1] ** 2) + 0.010 * (a ** 2) + 0.18 * (da ** 2) + rail_pen
        )
        r = 1.5 - float(np.clip(cost, 0.0, 1.4))
        is_fail = (abs(s[2]) > 0.45) or (abs(s[0]) > 0.22)
        if is_fail:
            r -= 15.0
        ep_ret += r

        trace["t"].append((step + 1) * dt)
        trace["x"].append(s[0])
        trace["theta"].append(s[2])
        trace["u"].append(a)
        trace["L_rls"].append(1.0 / beta)

        if is_fail:
            failed = True
            break

    for k in trace:
        trace[k] = np.array(trace[k], dtype=np.float64)
    return trace, (not failed), ep_ret


def quick_eval(agent: RlsSacAgent):
    """16-case 5.0 s real-bench eval: 4 rods x {real_nom, real_harsh} x {+0.18, -0.18}."""
    rets, ssx_l, ssth_l, ustd_l = [], [], [], []
    passed = 0
    cases = [
        (0.25, 1.0, 2, 0.70, 1.20, 0.15, 1.00, 0.01, 0.05),
        (0.40, 1.5, 3, 0.58, 1.30, 0.25, 0.95, 0.02, 0.12),
    ]
    for _, L, _ in RODS:
        for (fc, bx, dly, aa, gn, udz, krod, bth, ubias) in cases:
            for th0 in (0.18, -0.18):
                tr, ok, r = run_sim2real_v3_eval(
                    agent, L=L, init_theta=th0, fc=fc, bx=bx, delay_steps=dly,
                    alpha_a=aa, act_gain=gn, u_dz=udz, k_rod=krod, b_th=bth, u_bias=ubias,
                )
                rets.append(r)
                if ok:
                    passed += 1
                    n_tail = min(150, len(tr["x"]))
                    ssx_l.append(float(np.max(np.abs(tr["x"][-n_tail:])) * 1000.0))
                    ssth_l.append(float(np.max(np.abs(tr["theta"][-n_tail:]))))
                    ustd_l.append(float(np.std(tr["u"][-n_tail:])))
    z57 = compute_zeta_x(agent, 0.057)
    z110 = compute_zeta_x(agent, 0.110)
    return (
        float(np.mean(rets)),
        passed,
        float(np.mean(ssx_l)) if ssx_l else 999.0,
        float(np.mean(ssth_l)) if ssth_l else 9.9,
        float(np.mean(ustd_l)) if ustd_l else 9.9,
        z57,
        z110,
    )


def plot_training_and_eval(logs: dict, agent: RlsSacAgent):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160)
    steps_k = np.array(logs["env_steps"]) / 1000.0
    axes[0].plot(steps_k, logs["mean_ep_return"], color="#93c5fd", linewidth=1.3, label="训练批次随机回合回报")
    axes[0].plot(np.array(logs["eval_steps"]) / 1000.0, logs["eval_ret"], color="#dc2626", marker="o", markersize=3.5, linewidth=2.0, label="实机皮带 5.0 s 16 工况回报")
    axes[0].set_title("Sim2Real v3 纯从零 8-D SAC 训练回报曲线")
    axes[0].set_xlabel("环境交互步数 (千步, 10 ms/步)")
    axes[0].set_ylabel("回合累计奖励")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    eval_k = np.array(logs["eval_steps"]) / 1000.0
    axes[1].plot(eval_k, logs["z57"], color="#1f77b4", marker="s", markersize=3.2, linewidth=1.8, label="1号杆 (57mm) 阻尼比 zeta_x")
    axes[1].plot(eval_k, logs["z110"], color="#d62728", marker="^", markersize=3.2, linewidth=1.8, label="4号杆 (110mm) 阻尼比 zeta_x")
    axes[1].axhline(0.7, color="#16a34a", ls="--", lw=1.1, label="目标阻尼比 >= 0.70")
    axes[1].set_title("长短杆小车等效阻尼比演化曲线")
    axes[1].set_xlabel("环境交互步数 (千步)")
    axes[1].set_ylabel("阻尼比 zeta_x")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "training_curve_sim2real_v3.png"))
    plt.close()

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.2), dpi=160, sharex=True)
    for name, L, col in RODS:
        tr, _, _ = run_sim2real_v3_eval(
            agent, L=L, init_theta=0.18, fc=0.25, bx=1.0, delay_steps=2,
            alpha_a=0.70, act_gain=1.20, u_dz=0.15, k_rod=1.0, b_th=0.01, u_bias=0.05,
        )
        axes[0].plot(tr["t"], tr["theta"], color=col, linewidth=1.8, label=f"{name} (L={int(L*1000)}mm)")
        axes[1].plot(tr["t"], tr["x"] * 1000.0, color=col, linewidth=1.8)
        axes[2].plot(tr["t"], tr["u"], color=col, linewidth=1.5)
    axes[0].axhline(0, color="k", ls=":", lw=0.9)
    axes[0].set_ylabel("摆角 theta (rad)")
    axes[0].set_title("Sim2Real v3 纯从零 8-D SAC 四杆 5.0 s 闭环控制 (防漂移 IBP-RLS + 长杆强阻尼)")
    axes[0].legend(ncol=2, fontsize=8.5)
    axes[0].grid(True, alpha=0.3)
    axes[1].axhline(0, color="k", ls=":", lw=0.9)
    axes[1].set_ylabel("小车位移 x (mm)")
    axes[1].grid(True, alpha=0.3)
    axes[2].axhline(0, color="k", ls=":", lw=0.9)
    axes[2].set_ylabel("控制加速度 u (m/s^2)")
    axes[2].set_xlabel("时间 (s)")
    axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "multi_rod_eval_sim2real_v3.png"))
    plt.close()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"=== Sim2Real v3 Pure From-Scratch 8-D SAC on {device} ({gpu_name}) ===", flush=True)

    num_envs = 64
    max_iters = 9000
    warmup_iters = 60
    sac_updates_per_iter = 14
    sysid_updates_per_iter = 2
    batch_size = 512
    eval_every = 250
    es_min_iters = 4500
    es_patience = 8
    es_min_delta = 3.0

    env = VecSim2RealV3PendulumGPU(num_envs=num_envs, max_steps=500, a_max=A_MAX, device=device, seed=2027)
    agent = RlsSacAgent(actor_obs_dim=8, hist_dim=48, param_dim=8, a_max=A_MAX, device=device)
    buf = GpuReplayBuffer(
        capacity=800_000, actor_obs_dim=8, param_dim=8,
        device=torch.device(device), param_sym_mask=env.param_sym_mask,
    )
    ex_buf = ExcitedSysIdBuffer(capacity=200_000, hist_dim=48, param_dim=8, device=torch.device(device))

    actor_obs = env.get_actor_obs(env.obs_hist[:, -1, :])
    true_param = env.get_true_param()
    ep_ret = torch.zeros((num_envs,), device=device)
    recent_rets = []
    logs = {"env_steps": [], "mean_ep_return": [], "eval_steps": [], "eval_ret": [], "z57": [], "z110": []}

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
        if it > 3500:
            prog = (it - 3500) / float(max_iters - 3500)
            scale = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g in agent.opt_actor.param_groups:
                g["lr"] = 3e-4 * scale
            for g in agent.opt_critic.param_groups:
                g["lr"] = 5e-4 * scale

        with torch.no_grad():
            if it <= warmup_iters:
                act_norm = torch.empty((num_envs, 1), device=device).uniform_(-1.0, 1.0)
            else:
                act_norm, _ = agent.actor.sample(actor_obs)

        next_actor_obs, flat_hist, step_param, rew, failed, done, abs_phi = env.step(act_norm * A_MAX)
        buf.add_batch_mirrored(actor_obs, true_param, act_norm, rew, next_actor_obs, failed)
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
            if ex_buf.size >= 1024:
                for _ in range(sysid_updates_per_iter):
                    agent.update_sysid(ex_buf, batch_size=512)

        if it % 40 == 0 and recent_rets:
            logs["env_steps"].append(it * num_envs)
            logs["mean_ep_return"].append(float(np.mean(recent_rets[-128:])))

        if it % eval_every == 0 or it == max_iters:
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start
            env_steps = it * num_envs
            ev_ret, ev_pass, ev_ssx, ev_ssth, ev_ustd, z57, z110 = quick_eval(agent)
            logs["eval_steps"].append(env_steps)
            logs["eval_ret"].append(ev_ret)
            logs["z57"].append(z57)
            logs["z110"].append(z110)
            tr_r = float(np.mean(recent_rets[-128:])) if recent_rets else 0.0

            cur_key = (ev_pass, ev_ret)
            tag = ""
            if cur_key > best_key:
                improved = (ev_pass > best_key[0]) or (ev_ret > best_ret + es_min_delta)
                best_key = cur_key
                best_ret = ev_ret
                best_iter = it
                save_v3_checkpoint(agent, best_path)
                tag = " [BEST SAVED]"
                no_improve = 0 if improved else (no_improve + 1)
            else:
                no_improve += 1

            print(
                f"Iter {it:5d}/{max_iters} | Steps {env_steps:7,d} | {env_steps/elapsed:6,.0f} st/s | "
                f"TrainRet {tr_r:6.1f} | Eval16 {ev_ret:6.2f} | Pass {ev_pass:2d}/16 | "
                f"ss_x={ev_ssx:5.1f}mm u_std={ev_ustd:.3f} z57={z57:.2f} z110={z110:.2f}{tag}",
                flush=True,
            )

            if it >= es_min_iters and best_key[0] == 16 and no_improve >= es_patience:
                early_stopped = True
                print(f">>> Early Stopping at Iter {it} (Best Iter {best_iter}, Eval16 {best_ret:.2f})", flush=True)
                break

    total_time = time.perf_counter() - t_start
    agent.load(best_path)

    summary = {"rods": {}, "_meta": {
        "branch": "sac-sim2real-v3", "actor_in_dim": 8, "param_dim": 8, "a_max": A_MAX,
        "max_steps": 500, "rls_min_phi": 0.075, "rls_lock_steps": 150,
        "final_iter": final_iter, "best_iter": best_iter, "early_stopped": early_stopped,
        "best_eval16_ret": round(best_ret, 2), "best_eval16_pass": best_key[0],
        "zeta_57": round(compute_zeta_x(agent, 0.057), 3),
        "zeta_110": round(compute_zeta_x(agent, 0.110), 3),
        "train_seconds": round(total_time, 2), "device": gpu_name,
    }}
    rng = np.random.default_rng(2027)
    print("\n=== Sim2Real v3 Pure 8-D SAC Final Evaluation (5.0 s Horizon) ===", flush=True)
    for name, L, _ in RODS:
        succ, ssx_l, maxx_l, ustd_l, early_u_l = 0, [], [], [], []
        for _ in range(25):
            th0 = float(rng.uniform(-0.20, 0.20))
            thd0 = float(rng.uniform(-1.0, 1.0))
            fc = float(rng.uniform(0.0, 0.45))
            bx = float(rng.uniform(0.0, 2.5))
            dly = int(rng.choice([1, 2, 3], p=[0.15, 0.55, 0.30]))
            aa = float(rng.uniform(0.50, 0.90))
            gn = float(rng.uniform(0.85, 1.35))
            udz = float(rng.uniform(0.0, 0.35))
            krod = float(rng.uniform(0.92, 1.08))
            bth = float(rng.uniform(0.0, 0.035))
            ubias = float(rng.uniform(-0.22, 0.22))
            tr, ok, _ = run_sim2real_v3_eval(agent, L, th0, thd0, fc, bx, dly, aa, gn, udz, krod, bth, ubias)
            if ok:
                succ += 1
                n_tail = min(150, len(tr["x"]))
                ssx_l.append(float(np.max(np.abs(tr["x"][-n_tail:])) * 1000.0))
                maxx_l.append(float(np.max(np.abs(tr["x"])) * 1000.0))
                ustd_l.append(float(np.std(tr["u"][-n_tail:])))
                early_u_l.append(float(np.std(tr["u"][:50])))
        tr_n, ok_n, _ = run_sim2real_v3_eval(agent, L, 0.18, 0.0, 0.25, 1.0, 2, 0.70, 1.20, 0.15, 1.00, 0.01, 0.05)
        tr_h, ok_h, _ = run_sim2real_v3_eval(agent, L, 0.18, 0.0, 0.40, 1.5, 3, 0.58, 1.30, 0.25, 0.95, 0.02, 0.12)
        summary["rods"][name] = {
            "L_mm": round(L * 1000.0, 1),
            "sr_pct": round(100.0 * succ / 25.0, 1),
            "zeta_x": round(compute_zeta_x(agent, L), 3),
            "mean_max_x_mm": round(float(np.mean(maxx_l)), 2) if maxx_l else None,
            "mean_ss_x_abs_mm": round(float(np.mean(ssx_l)), 2) if ssx_l else None,
            "mean_early_u_std": round(float(np.mean(early_u_l)), 3) if early_u_l else None,
            "mean_ss_u_std": round(float(np.mean(ustd_l)), 3) if ustd_l else None,
            "real_nom_ok": ok_n,
            "real_harsh_ok": ok_h,
            "real_nom_u_max": round(float(np.max(np.abs(tr_n["u"]))), 2),
        }
        r = summary["rods"][name]
        print(
            f"{name} ({r['L_mm']}mm) | SR={r['sr_pct']}% | zeta_x={r['zeta_x']:.3f} | "
            f"ss_x={r['mean_ss_x_abs_mm']}mm | early_u={r['mean_early_u_std']} ss_u={r['mean_ss_u_std']} | "
            f"nom={r['real_nom_ok']} harsh={r['real_harsh_ok']}",
            flush=True,
        )

    with open(os.path.join(OUT_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    plot_training_and_eval(logs, agent)


if __name__ == "__main__":
    main()
