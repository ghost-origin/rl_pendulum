"""GPU-Vectorized Nonlinear Inverted Pendulum Environment for LQR + Residual SAC.

Runs N (default 64) parallel pendulums on CUDA with:
  - Frozen analytical delay-augmented gain-scheduled LQR base driven by IBP-RLS
  - Residual action interface: u_total = clip(u_base + u_res, -a_max, +a_max)
  - Causal disturbance observer d_hat and leaky integral cart error x_int
  - Geometric log-uniform rod length sampling in [0.050, 0.120] m (equal Rods 1~4)
  - 1-2 step UDP delay, Coulomb friction [0, 0.45], gain [0.88, 1.12], 4000-ppr encoder
"""

import os
import sys
import torch

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("LQR-ResSAC", "sim", "gpu_infra"):
    _p = os.path.join(_SRC_DIR, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lqr_base import AnalyticalLQRBase


class VecResidualPendulumGPU:
    def __init__(
        self,
        num_envs: int = 64,
        dt: float = 0.01,
        max_steps: int = 400,
        history_len: int = 8,
        rls_window: int = 6,
        a_max: float = 15.0,
        res_max: float = 2.5,
        device: str = "cuda",
        seed: int = 42,
    ):
        self.N = num_envs
        self.g = 9.81
        self.dt = dt
        self.substeps = 5
        self.sub_dt = dt / self.substeps
        self.max_steps = max_steps
        self.H = history_len
        self.W = rls_window
        self.a_max = a_max
        self.res_max = res_max
        self.device = torch.device(device)

        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        self.q_x = 0.09424776 / 4000.0
        self.q_th = 2.0 * 3.141592653589793 / 4000.0

        self.invL_center = 1.0 / 0.075
        self.invL_scale = 8.0
        self.rls_lam = 0.985
        self.rls_min_phi = 0.025

        self.obs_dim = 6
        self.actor_obs_dim = 10  # [obs6, invL_rls, u_base/15, d_hat/5, x_int/0.08]
        self.hist_dim = self.obs_dim * self.H
        self.param_dim = 4       # [invL_true, fc/0.5, (gain-1)/0.1, delay-1.5]

        self.lqr_base = AnalyticalLQRBase(dt=dt, a_max=a_max)

        # Persistent GPU tensors
        self.state = torch.zeros((self.N, 4), device=self.device)
        self.L = torch.full((self.N,), 0.065, device=self.device)
        self.fc = torch.zeros((self.N,), device=self.device)
        self.act_gain = torch.ones((self.N,), device=self.device)
        self.delay_steps = torch.ones((self.N,), dtype=torch.long, device=self.device)
        self.x_ref = torch.zeros((self.N,), device=self.device)
        self.step_count = torch.zeros((self.N,), dtype=torch.long, device=self.device)
        self.prev_action = torch.zeros((self.N,), device=self.device)
        self.u_hist = torch.zeros((self.N, 2), device=self.device)
        self.prev_xq = torch.zeros((self.N,), device=self.device)
        self.prev_thq = torch.zeros((self.N,), device=self.device)
        self.prev_xd_m = torch.zeros((self.N,), device=self.device)

        # Causal disturbance observer, leaky position integral, and base LQR cmd
        self.d_hat = torch.zeros((self.N,), device=self.device)
        self.x_int = torch.zeros((self.N,), device=self.device)
        self.u_base = torch.zeros((self.N,), device=self.device)

        self.obs_hist = torch.zeros((self.N, self.H, self.obs_dim), device=self.device)

        # Vectorized IBP-RLS state buffers
        self.rls_beta = torch.full((self.N,), self.invL_center, device=self.device)
        self.rls_P = torch.full((self.N,), 200.0, device=self.device)
        self.rls_th = torch.zeros((self.N, self.W + 1), device=self.device)
        self.rls_thd = torch.zeros((self.N, self.W + 1), device=self.device)
        self.rls_xd = torch.zeros((self.N, self.W + 1), device=self.device)
        self.rls_int = torch.zeros((self.N, self.W), device=self.device)
        self.rls_fill = torch.zeros((self.N,), dtype=torch.long, device=self.device)

        self.reset_all()

    def encode_invL(self, invL: torch.Tensor) -> torch.Tensor:
        return (invL - self.invL_center) / self.invL_scale

    def _make_obs6(self, xq, xd_m, thq, thd_m):
        return torch.stack(
            [
                torch.clamp((xq - self.x_ref) / 0.20, -2.0, 2.0),
                torch.clamp(xd_m / 1.0, -3.0, 3.0),
                torch.sin(thq),
                torch.cos(thq) - 1.0,
                torch.clamp(thd_m / 5.0, -3.0, 3.0),
                self.prev_action / self.a_max,
            ],
            dim=-1,
        )

    def get_actor_obs(self, obs6: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                obs6,
                self.encode_invL(self.rls_beta).unsqueeze(-1),
                (self.u_base / self.a_max).unsqueeze(-1),
                torch.clamp(self.d_hat / 5.0, -2.0, 2.0).unsqueeze(-1),
                torch.clamp(self.x_int / 0.08, -2.0, 2.0).unsqueeze(-1),
            ],
            dim=-1,
        )

    def get_true_param(self) -> torch.Tensor:
        return torch.stack(
            [
                self.encode_invL(1.0 / self.L),
                self.fc / 0.5,
                (self.act_gain - 1.0) / 0.1,
                self.delay_steps.float() - 1.5,
            ],
            dim=-1,
        )

    def get_flat_hist(self) -> torch.Tensor:
        return self.obs_hist.reshape(self.N, self.hist_dim)

    def reset_all(self):
        self.reset_idx(torch.arange(self.N, device=self.device))

    def reset_idx(self, idx: torch.Tensor):
        m = idx.numel()
        if m == 0:
            return
        # Geometric log-uniform L in [0.050, 0.120] m -> ~25% equal coverage across Rods 1~4
        log_L = torch.empty(m, device=self.device).uniform_(-2.9957323, -2.1202635)
        self.L[idx] = torch.exp(log_L)
        self.fc[idx] = torch.empty(m, device=self.device).uniform_(0.0, 0.45)
        self.act_gain[idx] = torch.empty(m, device=self.device).uniform_(0.88, 1.12)
        self.delay_steps[idx] = torch.randint(1, 3, (m,), device=self.device)

        th0 = torch.empty(m, device=self.device).uniform_(-0.20, 0.20)
        thd0 = torch.empty(m, device=self.device).uniform_(-0.25, 0.25)
        x0 = torch.empty(m, device=self.device).uniform_(-0.04, 0.04)
        xd0 = torch.empty(m, device=self.device).uniform_(-0.08, 0.08)
        self.state[idx] = torch.stack([x0, xd0, th0, thd0], dim=-1)

        ref_mask = torch.rand(m, device=self.device) < 0.30
        self.x_ref[idx] = torch.where(
            ref_mask,
            torch.empty(m, device=self.device).uniform_(-0.05, 0.05),
            torch.zeros(m, device=self.device),
        )

        self.step_count[idx] = 0
        self.prev_action[idx] = 0.0
        self.u_hist[idx] = 0.0
        self.d_hat[idx] = 0.0
        self.x_int[idx] = 0.0

        xq = torch.round(x0 / self.q_x) * self.q_x
        thq = torch.round(th0 / self.q_th) * self.q_th
        self.prev_xq[idx] = xq
        self.prev_thq[idx] = thq
        self.prev_xd_m[idx] = xd0

        self.rls_beta[idx] = self.invL_center
        self.rls_P[idx] = 200.0
        self.rls_th[idx] = thq.unsqueeze(-1).expand(m, self.W + 1)
        self.rls_thd[idx] = thd0.unsqueeze(-1).expand(m, self.W + 1)
        self.rls_xd[idx] = xd0.unsqueeze(-1).expand(m, self.W + 1)
        self.rls_int[idx] = 0.0
        self.rls_fill[idx] = 0

        self.u_base[idx] = self.lqr_base.act_torch(
            xq - self.x_ref[idx], xd0, thq, thd0,
            torch.zeros(m, device=self.device), self.rls_beta[idx]
        )

        obs0 = torch.stack(
            [
                torch.clamp((xq - self.x_ref[idx]) / 0.20, -2.0, 2.0),
                torch.clamp(xd0 / 1.0, -3.0, 3.0),
                torch.sin(thq),
                torch.cos(thq) - 1.0,
                torch.clamp(thd0 / 5.0, -3.0, 3.0),
                torch.zeros(m, device=self.device),
            ],
            dim=-1,
        )
        self.obs_hist[idx] = obs0.unsqueeze(1).expand(m, self.H, self.obs_dim).clone()

    def _deriv(self, s: torch.Tensor, u_applied: torch.Tensor) -> torch.Tensor:
        xd = s[:, 1]
        th = s[:, 2]
        thd = s[:, 3]
        u_eff = torch.clamp(self.act_gain * u_applied, -self.a_max, self.a_max) - self.fc * torch.tanh(xd / 0.02)
        c = 0.75 / self.L
        thdd = c * (self.g * torch.sin(th) + u_eff * torch.cos(th))
        return torch.stack([xd, u_eff, thd, thdd], dim=-1)

    @torch.no_grad()
    def step(self, res_action: torch.Tensor):
        """Apply u_total = clip(u_base + u_res, -a_max, +a_max) and advance 10 ms."""
        u_res = torch.clamp(res_action.squeeze(-1), -self.res_max, self.res_max)
        a = torch.clamp(self.u_base + u_res, -self.a_max, self.a_max)
        da = a - self.prev_action

        u_applied = torch.where(self.delay_steps == 1, self.u_hist[:, 1], self.u_hist[:, 0])
        self.u_hist[:, 0] = self.u_hist[:, 1]
        self.u_hist[:, 1] = a

        s = self.state
        h = self.sub_dt
        for _ in range(self.substeps):
            k1 = self._deriv(s, u_applied)
            k2 = self._deriv(s + 0.5 * h * k1, u_applied)
            k3 = self._deriv(s + 0.5 * h * k2, u_applied)
            k4 = self._deriv(s + h * k3, u_applied)
            s = s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.state = s
        self.step_count += 1

        # Quantized encoder measurement & backward-diff velocities
        xq = torch.round(s[:, 0] / self.q_x) * self.q_x
        thq = torch.round(s[:, 2] / self.q_th) * self.q_th
        xd_m = (xq - self.prev_xq) / self.dt
        thd_m = (thq - self.prev_thq) / self.dt
        self.prev_xq = xq
        self.prev_thq = thq

        # Causal disturbance observer: compares measured x_dd vs u_{t-1} (before overwriting prev_action)
        a_meas = (xd_m - self.prev_xd_m) / self.dt
        dist_raw = torch.clamp(a_meas - self.prev_action, -8.0, 8.0)
        self.d_hat = 0.75 * self.d_hat + 0.25 * dist_raw
        self.prev_xd_m = xd_m
        self.prev_action = a

        # Leaky cart position integral for zero steady-state Coulomb friction offset
        self.x_int = torch.clamp(0.992 * self.x_int + (xq - self.x_ref) * self.dt, -0.15, 0.15)

        # Update vectorized GPU IBP-RLS
        th_prev = self.rls_th[:, -1]
        thd_prev = self.rls_thd[:, -1]
        xd_prev = self.rls_xd[:, -1]
        f0 = self.g * torch.sin(th_prev) + xd_prev * thd_prev * torch.sin(th_prev)
        f1 = self.g * torch.sin(thq) + xd_m * thd_m * torch.sin(thq)
        step_int = 0.5 * (f0 + f1) * self.dt

        self.rls_th = torch.roll(self.rls_th, shifts=-1, dims=1)
        self.rls_thd = torch.roll(self.rls_thd, shifts=-1, dims=1)
        self.rls_xd = torch.roll(self.rls_xd, shifts=-1, dims=1)
        self.rls_int = torch.roll(self.rls_int, shifts=-1, dims=1)
        self.rls_th[:, -1] = thq
        self.rls_thd[:, -1] = thd_m
        self.rls_xd[:, -1] = xd_m
        self.rls_int[:, -1] = step_int
        self.rls_fill += 1

        boundary = xd_m * torch.cos(thq) - self.rls_xd[:, 0] * torch.cos(self.rls_th[:, 0])
        phi = 0.75 * (self.rls_int.sum(dim=1) + boundary)
        y = thd_m - self.rls_thd[:, 0]
        active = (self.rls_fill >= self.W) & (torch.abs(phi) >= self.rls_min_phi)

        denom = self.rls_lam + (phi * phi) * self.rls_P
        K_gain = (self.rls_P * phi) / denom
        new_beta = torch.clamp(self.rls_beta + K_gain * (y - phi * self.rls_beta), 5.0, 28.0)
        new_P = torch.clamp((1.0 - K_gain * phi) * self.rls_P / self.rls_lam, 1e-4, 500.0)
        self.rls_beta = torch.where(active, new_beta, self.rls_beta)
        self.rls_P = torch.where(active, new_P, self.rls_P)

        # Compute next step's analytical base LQR command from updated state & IBP-RLS
        self.u_base = self.lqr_base.act_torch(
            xq - self.x_ref, xd_m, thq, thd_m, self.prev_action, self.rls_beta
        )

        obs6 = self._make_obs6(xq, xd_m, thq, thd_m)
        self.obs_hist = torch.roll(self.obs_hist, shifts=-1, dims=1)
        self.obs_hist[:, -1, :] = obs6
        actor_obs = self.get_actor_obs(obs6)
        flat_hist = self.get_flat_hist()
        true_param = self.get_true_param()

        # Reward directly targeting Base LQR's real physical bottlenecks:
        # Coulomb friction cart deadband, 20 ms delay ripple, rail margin, and smoothness
        x_err = s[:, 0] - self.x_ref
        xd = s[:, 1]
        th = s[:, 2]
        thd = s[:, 3]
        rail_pen = 60.0 * (torch.relu(torch.abs(s[:, 0]) - 0.14) ** 2)
        cost = (
            16.0 * (th ** 2)
            + 0.30 * (thd ** 2)
            + 32.0 * (x_err ** 2)
            + 1.60 * (torch.sqrt(x_err ** 2 + 1e-4) - 0.01)
            + 0.35 * (xd ** 2)
            + 0.003 * (a ** 2)
            + 0.020 * (da ** 2)
            + 0.002 * (u_res ** 2)
            + rail_pen
        )
        reward = 2.0 - torch.clamp(cost, 0.0, 1.9)

        failed = (torch.abs(th) > 0.45) | (torch.abs(s[:, 0]) > 0.22)
        truncated = self.step_count >= self.max_steps
        done = failed | truncated
        reward = torch.where(failed, reward - 15.0, reward)

        return actor_obs, flat_hist, true_param, reward, failed, done, torch.abs(phi)
