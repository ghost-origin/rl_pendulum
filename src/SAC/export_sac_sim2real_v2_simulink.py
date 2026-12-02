"""Export Sim2Real v2 Pure From-Scratch 8-D SAC into standalone Simulink MATLAB Function.

Includes all real-hardware Sim2Real v2 protections:
  1. Protection-zone reset (|theta| > 0.25 rad): resets IBP-RLS, prev_a, and prev_a2
     so hand-lifting torque NEVER corrupts L_hat, with immediate 0-tick takeover on entry.
  2. Clipped invL_norm in [-0.8, 1.4] preventing out-of-distribution rod-length inputs.
  3. Delay-aware 8-D Actor [obs6, invL_norm, prev_a2 / a_max] with a_max = 10.0 m/s^2
     and NO artificial double-LPF lag (preserving short-rod phase margin).

Outputs strictly to checkpoints/sac_sim2real_v2/ and src/simulink/Pendulum_PureSAC_Sim2Real_v2/
(zero overwrite of legacy Pure SAC, Sim2Real v1, or LQR-ResSAC artifacts).
"""

import os
import sys
import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_THIS_DIR)
_ROOT_DIR = os.path.dirname(_SRC_DIR)
for _sub in ("SAC", "gpu_infra"):
    _p = os.path.join(_SRC_DIR, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sac_agent import RlsSacAgent

CKPT_DIR = os.environ.get("RL_CKPT_DIR", os.path.join(_ROOT_DIR, "checkpoints", "sac_sim2real_v2"))
OUT_DIR = os.environ.get("RL_OUT_DIR", os.path.join(_ROOT_DIR, "src", "simulink", "Pendulum_PureSAC_Sim2Real_v2"))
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
    a_max = float(ckpt.get("a_max", 10.0))
    actor_in_dim = int(ckpt.get("actor_in_dim", 8))
    param_dim = int(ckpt.get("param_dim", 8))
    assert actor_in_dim == 8, f"Expected 8-D actor checkpoint, got {actor_in_dim}"

    invL_center = 1.0 / 0.075
    invL_scale = 8.0

    agent = RlsSacAgent(actor_obs_dim=8, hist_dim=48, param_dim=param_dim, a_max=a_max, device="cpu")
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
        "a_max": np.array(a_max, dtype=np.float32),
        "invL_center": np.array(invL_center, dtype=np.float32),
        "invL_scale": np.array(invL_scale, dtype=np.float32),
    }
    os.makedirs(NPZ_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(os.path.join(NPZ_DIR, "rl_policy_weights.npz"), **weights)

    rng = np.random.default_rng(0)
    max_err = 0.0
    for _ in range(50):
        ain = rng.standard_normal(8).astype(np.float32)
        with torch.no_grad():
            a_pt = float(agent.actor.act_deterministic(torch.as_tensor(ain).unsqueeze(0)).item())
        ah1 = np.tanh(weights["a_W1"] @ ain + weights["a_b1"])
        ah2 = np.tanh(weights["a_W2"] @ ah1 + weights["a_b2"])
        a_np = float(np.tanh((weights["a_W3"] @ ah2 + weights["a_b3"])[0]) * a_max)
        max_err = max(max_err, abs(a_pt - a_np))

    print(f"Sim2Real v2 Pure SAC PyTorch vs Pure-Matrix 8-D Actor Max Error = {max_err:.3e}")
    assert max_err < 1e-5, f"Export mismatch: {max_err}"

    lines = [
        "function [acc, L_hat] = rl_controller_pure_sac_sim2real_v2(x, xd, theta, thetad, x_ref)",
        "% Zero-dependency Simulink MATLAB Function for Sim2Real v2 Pure 8-D SAC Control",
        "% Trained with belt deadzone, Stribeck friction, tension bias, rod stiffness & 20~30ms delay.",
        "% Includes |theta|>0.25 protection-zone IBP-RLS reset and zero artificial double-LPF lag.",
        "",
        "persistent th_buf thd_buf xd_buf int_buf rls_fill beta P prev_a prev_a2 is_active",
        "dt = 0.01; g = 9.81; W = 6; lam = 0.985; min_phi = 0.025;",
        f"a_max = {a_max:.7g};",
        f"invL_center = {invL_center:.8g};",
        f"invL_scale = {invL_scale:.8g};",
        "",
        "if isempty(is_active)",
        "    prev_a = 0.0;",
        "    prev_a2 = 0.0;",
        "    beta = invL_center;",
        "    P = 200.0;",
        "    rls_fill = 0;",
        "    is_active = false;",
        "    th_buf = repmat(theta, 1, W + 1);",
        "    thd_buf = repmat(thetad, 1, W + 1);",
        "    xd_buf = repmat(xd, 1, W + 1);",
        "    int_buf = zeros(1, W);",
        "end",
        "",
        "% Protection-zone reset: hand-lifting torque (|theta|>0.25) NEVER corrupts IBP-RLS!",
        "if abs(theta) > 0.25",
        "    prev_a = 0.0;",
        "    prev_a2 = 0.0;",
        "    beta = invL_center;",
        "    P = 200.0;",
        "    rls_fill = 0;",
        "    is_active = false;",
        "    th_buf = repmat(theta, 1, W + 1);",
        "    thd_buf = repmat(thetad, 1, W + 1);",
        "    xd_buf = repmat(xd, 1, W + 1);",
        "    int_buf = zeros(1, W);",
        "    acc = 0.0;",
        "    L_hat = 1.0 / beta;",
        "    return;",
        "end",
        "",
        "if ~is_active",
        "    % Immediate clean entry into |theta| <= 0.25 without wasting a 10ms tick",
        "    is_active = true;",
        "    prev_a = 0.0;",
        "    prev_a2 = 0.0;",
        "    th_buf = repmat(theta, 1, W + 1);",
        "    thd_buf = repmat(thetad, 1, W + 1);",
        "    xd_buf = repmat(xd, 1, W + 1);",
        "    int_buf = zeros(1, W);",
        "    rls_fill = 0;",
        "else",
        "    % Update IBP-RLS on unfiltered physical kinematics",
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
        "invL_norm = min(max((beta - invL_center) / invL_scale, -0.8), 1.4);",
        "",
        "% Delay-aware 8-D Actor input [obs6; clipped invL_norm; prev_a2/a_max]",
        "ain = [",
        "    min(max((x - x_ref) / 0.20, -2.0), 2.0);",
        "    min(max(xd / 1.0, -3.0), 3.0);",
        "    sin(theta);",
        "    cos(theta) - 1.0;",
        "    min(max(thetad / 5.0, -3.0), 3.0);",
        "    prev_a / a_max;",
        "    invL_norm;",
        "    prev_a2 / a_max",
        "];",
        "",
        "% --- Compact 8-D Sim2Real v2 Pure SAC Actor weights (8 -> 64 -> 64 -> 1) ---",
        f"a_W1 = {mat_to_matlab_str(weights['a_W1'])};",
        f"a_b1 = {vec_to_matlab_str(weights['a_b1'])};",
        f"a_W2 = {mat_to_matlab_str(weights['a_W2'])};",
        f"a_b2 = {vec_to_matlab_str(weights['a_b2'])};",
        f"a_W3 = {mat_to_matlab_str(weights['a_W3'])};",
        f"a_b3 = {vec_to_matlab_str(weights['a_b3'])};",
        "",
        "ah1 = tanh(a_W1 * ain + a_b1);",
        "ah2 = tanh(a_W2 * ah1 + a_b2);",
        "raw_out = tanh(a_W3 * ah2 + a_b3) * a_max;",
        "acc = raw_out(1);",
        "prev_a2 = prev_a;",
        "prev_a = acc;",
        "end",
    ]

    m_path = os.path.join(OUT_DIR, "rl_controller_pure_sac_sim2real_v2.m")
    with open(m_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Exported Sim2Real v2 Pure SAC Simulink MATLAB Function to: {m_path} ({os.path.getsize(m_path)} bytes)")


if __name__ == "__main__":
    main()
