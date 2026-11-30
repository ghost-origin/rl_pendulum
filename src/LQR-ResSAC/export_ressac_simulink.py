"""Export LQR + Residual SAC (LQR-ResSAC) into standalone Simulink MATLAB Function.

Generates:
  1. rl_policy_weights.npz      (NumPy weights + 5x4 LQR polynomial coefficients)
  2. rl_controller_simulink.m   (Zero-toolbox MATLAB Function embedding IBP-RLS +
                                 Gain-Scheduled Base LQR + Causal Observer + 10-D Residual Actor)
and verifies numerical equivalence against PyTorch + NumPy (< 1e-5 max diff).
"""

import os
import sys
import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_THIS_DIR)
_ROOT_DIR = os.path.dirname(_SRC_DIR)
for _sub in ("LQR-ResSAC", "gpu_infra"):
    _p = os.path.join(_SRC_DIR, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lqr_base import AnalyticalLQRBase
from ressac_agent import ResidualSacAgent

CKPT_DIR = os.environ.get("RL_CKPT_DIR", os.path.join(_ROOT_DIR, "checkpoints", "lqr_ressac"))
OUT_DIR = os.environ.get("RL_OUT_DIR", os.path.join(_ROOT_DIR, "src", "simulink", "Pendulum_LQR_ResSAC"))
NPZ_DIR = os.environ.get("RL_NPZ_DIR", CKPT_DIR)


def mat_to_matlab_str(arr: np.ndarray) -> str:
    arr = np.atleast_2d(arr)
    rows = [" ".join(f"{v:.7g}" for v in row) for row in arr]
    return "[" + "; ...\n    ".join(rows) + "]"


def vec_to_matlab_str(arr: np.ndarray) -> str:
    return "[" + "; ".join(f"{v:.7g}" for v in np.ravel(arr)) + "]"


def main():
    ckpt_path = os.path.join(CKPT_DIR, "sysid_sac_checkpoint.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a_max = 15.0
    res_max = float(ckpt.get("res_max", 2.5))
    invL_center = 1.0 / 0.075
    invL_scale = 8.0

    lqr_base = AnalyticalLQRBase(dt=0.01, a_max=a_max)
    agent = ResidualSacAgent(actor_obs_dim=10, hist_dim=48, param_dim=4, res_max=res_max, device="cpu")
    agent.load(ckpt_path)
    agent.actor.eval()

    sd_a = ckpt["actor"]
    weights = {
        "a_W1": sd_a["fc1.weight"].cpu().numpy(),
        "a_b1": sd_a["fc1.bias"].cpu().numpy(),
        "a_W2": sd_a["fc2.weight"].cpu().numpy(),
        "a_b2": sd_a["fc2.bias"].cpu().numpy(),
        "a_W3": sd_a["mu.weight"].cpu().numpy(),
        "a_b3": sd_a["mu.bias"].cpu().numpy(),
        "lqr_C": lqr_base.coeffs.astype(np.float32),
        "a_max": np.array(a_max, dtype=np.float32),
        "res_max": np.array(res_max, dtype=np.float32),
        "invL_center": np.array(invL_center, dtype=np.float32),
        "invL_scale": np.array(invL_scale, dtype=np.float32),
    }
    os.makedirs(NPZ_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(os.path.join(NPZ_DIR, "rl_policy_weights.npz"), **weights)

    # Verify pure-matrix 10-D Residual Actor + Analytical Base LQR match PyTorch to < 1e-5
    rng = np.random.default_rng(0)
    max_actor_err = 0.0
    max_total_err = 0.0
    for _ in range(50):
        ain = rng.standard_normal(10).astype(np.float32)
        with torch.no_grad():
            res_pt = float(agent.actor.act_deterministic(torch.as_tensor(ain).unsqueeze(0)).item())
        ah1 = np.tanh(weights["a_W1"] @ ain + weights["a_b1"])
        ah2 = np.tanh(weights["a_W2"] @ ah1 + weights["a_b2"])
        res_np = float(np.tanh((weights["a_W3"] @ ah2 + weights["a_b3"])[0]) * res_max)
        max_actor_err = max(max_actor_err, abs(res_pt - res_np))

        # Also verify Base LQR cubic polynomial matrix multiplication matches AnalyticalLQRBase
        x_err, xd, th, thd, u_prev = rng.uniform(-0.15, 0.15), rng.uniform(-0.5, 0.5), rng.uniform(-0.2, 0.2), rng.uniform(-1.0, 1.0), rng.uniform(-8.0, 8.0)
        beta = float(rng.uniform(8.5, 20.0))
        u_base_ref = lqr_base.act_numpy(x_err, xd, th, thd, u_prev, beta)
        bn = float(np.clip((beta - invL_center) / invL_scale, -0.8, 1.4))
        K_mat = weights["lqr_C"] @ np.array([1.0, bn, bn * bn, bn * bn * bn], dtype=np.float64)
        u_base_np = float(np.clip(-(K_mat @ np.array([x_err, xd, th, thd, u_prev], dtype=np.float64)), -a_max, a_max))
        u_tot_ref = float(np.clip(u_base_ref + res_pt, -a_max, a_max))
        u_tot_np = float(np.clip(u_base_np + res_np, -a_max, a_max))
        max_total_err = max(max_total_err, abs(u_tot_ref - u_tot_np))

    print(f"LQR-ResSAC PyTorch vs Pure-Matrix 10-D Actor Max Error = {max_actor_err:.3e}")
    print(f"LQR-ResSAC Full Control Law (Base LQR + Residual) Max Error = {max_total_err:.3e}")
    assert max_actor_err < 1e-5, f"Actor export mismatch: {max_actor_err}"
    assert max_total_err < 1e-5, f"Total export mismatch: {max_total_err}"

    lines = [
        "function [acc, L_hat, u_base, u_res] = rl_controller_lqr_ressac(x, xd, theta, thetad, x_ref)",
        "% Zero-dependency Simulink MATLAB Function for LQR + Residual SAC (LQR-ResSAC)",
        "% Pipeline: IBP-RLS -> Gain-Scheduled Delay-LQR Base -> Causal d_hat/x_int -> 10-D Residual Actor",
        "% Inputs : x (m), xd (m/s), theta (rad, upright=0), thetad (rad/s), x_ref (m)",
        "% Outputs: acc (m/s^2 total), L_hat (m), u_base (m/s^2 LQR base), u_res (m/s^2 SAC residual)",
        "% Sample time: 0.01 s (10 ms), drop directly into Pendulum.slx Exp6/Exp14.",
        "",
        "persistent th_buf thd_buf xd_buf int_buf rls_fill beta P prev_a prev_a2 prev_xd d_hat x_int",
        "dt = 0.01; g = 9.81; W = 6; lam = 0.985; min_phi = 0.025;",
        f"a_max = {a_max:.7g};",
        f"res_max = {res_max:.7g};",
        f"invL_center = {invL_center:.8g};",
        f"invL_scale = {invL_scale:.8g};",
        "",
        "if isempty(prev_a)",
        "    prev_a = 0.0;",
        "    prev_a2 = 0.0;",
        "    prev_xd = xd;",
        "    d_hat = 0.0;",
        "    x_int = 0.0;",
        "    beta = invL_center;",
        "    P = 200.0;",
        "    rls_fill = 0;",
        "    th_buf = repmat(theta, 1, W + 1);",
        "    thd_buf = repmat(thetad, 1, W + 1);",
        "    xd_buf = repmat(xd, 1, W + 1);",
        "    int_buf = zeros(1, W);",
        "else",
        "    % 1. Causal disturbance observer (compares measured a_meas against 1-step-delayed prev_a2) & leaky cart integral",
        "    a_meas = (xd - prev_xd) / dt;",
        "    dist_raw = min(max(a_meas - prev_a2, -8.0), 8.0);",
        "    d_hat = 0.75 * d_hat + 0.25 * dist_raw;",
        "    prev_xd = xd;",
        "    x_int = min(max(0.992 * x_int + (x - x_ref) * dt, -0.15), 0.15);",
        "",
        "    % 2. Integration-by-Parts RLS (delay-free, friction-free 1/L estimator)",
        "    th_prev = th_buf(end); thd_prev = thd_buf(end); xd_prev = xd_buf(end);",
        "    f0 = g * sin(th_prev) + xd_prev * thd_prev * sin(th_prev);",
        "    f1 = g * sin(theta) + xd * thetad * sin(theta);",
        "    step_int = 0.5 * (f0 + f1) * dt;",
        "    th_buf = [th_buf(2:end), theta];",
        "    thd_buf = [thd_buf(2:end), thetad];",
        "    xd_buf = [xd_buf(2:end), xd];",
        "    int_buf = [int_buf(2:end), step_int];",
        "    rls_fill = rls_fill + 1;",
        "    if rls_fill >= W",
        "        boundary = xd * cos(theta) - xd_buf(1) * cos(th_buf(1));",
        "        phi = 0.75 * (sum(int_buf) + boundary);",
        "        y = thetad - thd_buf(1);",
        "        if abs(phi) >= min_phi",
        "            denom = lam + (phi * phi) * P;",
        "            K_gain = (P * phi) / denom;",
        "            beta = min(max(beta + K_gain * (y - phi * beta), 5.0), 28.0);",
        "            P = min(max((1.0 - K_gain * phi) * P / lam, 1e-4), 500.0);",
        "        end",
        "    end",
        "end",
        "",
        "L_hat = 1.0 / beta;",
        "invL_norm = (beta - invL_center) / invL_scale;",
        "",
        "% 3. Analytical Gain-Scheduled 5-State Delay-Augmented LQR Base (cubic poly fit)",
        f"lqr_C = {mat_to_matlab_str(weights['lqr_C'])};",
        "bn = min(max(invL_norm, -0.8), 1.4);",
        "K_lqr = lqr_C * [1.0; bn; bn * bn; bn * bn * bn];",
        "s_aug = [x - x_ref; xd; theta; thetad; prev_a];",
        "u_base = min(max(-(K_lqr' * s_aug), -a_max), a_max);",
        "",
        "% 4. Compact Single-Pass 10-D Residual SAC Actor (10 -> 64 -> 64 -> 1)",
        "ain = [",
        "    min(max((x - x_ref) / 0.20, -2.0), 2.0);",
        "    min(max(xd / 1.0, -3.0), 3.0);",
        "    sin(theta);",
        "    cos(theta) - 1.0;",
        "    min(max(thetad / 5.0, -3.0), 3.0);",
        "    prev_a / a_max;",
        "    invL_norm;",
        "    u_base / a_max;",
        "    min(max(d_hat / 5.0, -2.0), 2.0);",
        "    min(max(x_int / 0.08, -2.0), 2.0)",
        "];",
        f"a_W1 = {mat_to_matlab_str(weights['a_W1'])};",
        f"a_b1 = {vec_to_matlab_str(weights['a_b1'])};",
        f"a_W2 = {mat_to_matlab_str(weights['a_W2'])};",
        f"a_b2 = {vec_to_matlab_str(weights['a_b2'])};",
        f"a_W3 = {mat_to_matlab_str(weights['a_W3'])};",
        f"a_b3 = {vec_to_matlab_str(weights['a_b3'])};",
        "",
        "ah1 = tanh(a_W1 * ain + a_b1);",
        "ah2 = tanh(a_W2 * ah1 + a_b2);",
        "u_res = tanh(a_W3 * ah2 + a_b3) * res_max;",
        "acc = min(max(u_base + u_res, -a_max), a_max);",
        "prev_a2 = prev_a;",
        "prev_a = acc;",
        "end",
    ]

    m_path = os.path.join(OUT_DIR, "rl_controller_lqr_ressac.m")
    with open(m_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Exported LQR-ResSAC Simulink MATLAB Function to: {m_path} ({os.path.getsize(m_path)} bytes)")


if __name__ == "__main__":
    main()
