"""Sim2Real v3 GPU-Vectorized Pendulum Environment for Pure From-Scratch 8-D SAC.

Targeted upgrades over v2 based on real-hardware Jacobian & multi-rod diagnostics:
  1. Drift-immune IBP-RLS:
     - Higher excitation gate rls_min_phi = 0.075 (3x v2) rejecting weak-excitation friction noise
     - 1.5 s initial catch update window + strong-disturbance unlock (|phi|>=0.14 & |thd|>=0.35)
     - Physical beta bounds tightened to [7.5, 22.0] (L_hat in [45.5, 133.3] mm; zero drift to 200 mm)
     - Mild per-episode estimator-bias randomization (+/-0.08 in invL_norm) for Actor robustness
  2. Eliminating long-rod 0.45 Hz slow cart oscillation (zeta_x -> >= 0.7 across Rods 1~4):
     - Longer 5.0 s horizon (max_steps = 500) exposing 2+ full cycles of slow cart sway
     - 3.1x stronger cart velocity damping weight (1.00 * xd^2) + centered rail barrier at |x| > 0.10 m
  3. Calmer short-rod initial catch (reducing early 0~0.5 s jitter):
     - Wider hand-release initial angular velocity thd0 in [-1.2, +1.2] rad/s
     - Stronger jerk/action smoothness penalty (0.18 * da^2 + 0.010 * a^2) without artificial LPF lag
"""

import torch


class VecSim2RealV3PendulumGPU:
    def __init__(
        self,
        num_envs: int = 64,
        dt: float = 0.01,
        max_steps: int = 500,
        history_len: int = 8,
        rls_window: int = 6,
        a_max: float = 10.0,
        device: str = "cuda",
        seed: int = 2027,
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
        self.device = torch.device(device)

        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        self.q_x = 0.09424776 / 4000.0
        self.q_th = 2.0 * 3.141592653589793 / 4000.0

        self.invL_center = 1.0 / 0.075
        self.invL_scale = 8.0
        self.rls_lam = 0.985
        self.rls_min_phi = 0.075
        self.rls_lock_steps = 150
        self.rls_beta_min = 7.5
        self.rls_beta_max = 22.0

        self.obs_dim = 6
        self.actor_obs_dim = 8
        self.hist_dim = self.obs_dim * self.H
        self.param_dim = 8
        self.param_sym_mask = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0)

        self.state = torch.zeros((self.N, 4), device=self.device)
        self.L = torch.full((self.N,), 0.065, device=self.device)
        self.k_rod = torch.ones((self.N,), device=self.device)
        self.b_th = torch.zeros((self.N,), device=self.device)
        self.fc = torch.zeros((self.N,), device=self.device)
        self.bx = torch.zeros((self.N,), device=self.device)
        self.act_gain = torch.ones((self.N,), device=self.device)
        self.alpha_a = torch.full((self.N,), 0.70, device=self.device)
        self.u_dz = torch.zeros((self.N,), device=self.device)
        self.u_bias = torch.zeros((self.N,), device=self.device)
        self.rls_obs_bias = torch.zeros((self.N,), device=self.device)
        self.delay_steps = torch.full((self.N,), 2, dtype=torch.long, device=self.device)
        self.x_ref = torch.zeros((self.N,), device=self.device)
        self.step_count = torch.zeros((self.N,), dtype=torch.long, device=self.device)

        self.prev_action = torch.zeros((self.N,), device=self.device)
        self.prev_action2 = torch.zeros((self.N,), device=self.device)
        self.u_act = torch.zeros((self.N,), device=self.device)
        self.u_hist = torch.zeros((self.N, 3), device=self.device)
        self.prev_xq = torch.zeros((self.N,), device=self.device)
        self.prev_thq = torch.zeros((self.N,), device=self.device)
        self.obs_hist = torch.zeros((self.N, self.H, self.obs_dim), device=self.device)

        self.rls_beta = torch.full((self.N,), self.invL_center, device=self.device)
        self.rls_P = torch.full((self.N,), 200.0, device=self.device)
        self.rls_th = torch.zeros((self.N, self.W + 1), device=self.device)
        self.rls_thd = torch.zeros((self.N, self.W + 1), device=self.device)
        self.rls_xd = torch.zeros((self.N, self.W + 1), device=self.device)
        self.rls_int = torch.zeros((self.N, self.W), device=self.device)
        self.rls_fill = torch.zeros((self.N,), dtype=torch.long, device=self.device)

        self.reset_all()

    def encode_invL(self, invL: torch.Tensor) -> torch.Tensor:
        raw = (invL - self.invL_center) / self.invL_scale + self.rls_obs_bias
        return torch.clamp(raw, -0.75, 1.15)

    def _make_obs6(self, xq, xd_in, thq, thd_in):
        return torch.stack(
            [
                torch.clamp((xq - self.x_ref) / 0.20, -2.0, 2.0),
                torch.clamp(xd_in / 1.0, -3.0, 3.0),
                torch.sin(thq),
                torch.cos(thq) - 1.0,
                torch.clamp(thd_in / 5.0, -3.0, 3.0),
                self.prev_action / self.a_max,
            ],
            dim=-1,
        )

    def get_actor_obs(self, obs6: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                obs6,
                self.encode_invL(self.rls_beta).unsqueeze(-1),
                (self.prev_action2 / self.a_max).unsqueeze(-1),
            ],
            dim=-1,
        )

    def get_true_param(self) -> torch.Tensor:
        return torch.stack(
            [
                (1.0 / self.L - self.invL_center) / self.invL_scale,
                self.fc / 0.5,
                (self.act_gain - 1.0) / 0.2,
                self.delay_steps.float() - 2.0,
                (self.alpha_a - 0.70) / 0.2,
                self.u_dz / 0.35,
                (self.k_rod - 1.0) / 0.08,
                self.u_bias / 0.25,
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
        log_L = torch.empty(m, device=self.device).uniform_(-2.9957323, -2.1202635)
        self.L[idx] = torch.exp(log_L)
        self.k_rod[idx] = torch.empty(m, device=self.device).uniform_(0.92, 1.08)
        self.b_th[idx] = torch.empty(m, device=self.device).uniform_(0.0, 0.035)
        self.fc[idx] = torch.empty(m, device=self.device).uniform_(0.0, 0.45)
        self.bx[idx] = torch.empty(m, device=self.device).uniform_(0.0, 2.5)
        self.act_gain[idx] = torch.empty(m, device=self.device).uniform_(0.85, 1.35)
        self.alpha_a[idx] = torch.empty(m, device=self.device).uniform_(0.50, 0.90)
        self.u_dz[idx] = torch.empty(m, device=self.device).uniform_(0.0, 0.35)
        self.u_bias[idx] = torch.empty(m, device=self.device).uniform_(-0.22, 0.22)
        self.rls_obs_bias[idx] = torch.empty(m, device=self.device).uniform_(-0.08, 0.08)

        u_dly = torch.rand(m, device=self.device)
        self.delay_steps[idx] = torch.where(u_dly < 0.15, 1, torch.where(u_dly < 0.70, 2, 3)).long()

        th0 = torch.empty(m, device=self.device).uniform_(-0.22, 0.22)
        thd0 = torch.empty(m, device=self.device).uniform_(-1.2, 1.2)
        x0 = torch.empty(m, device=self.device).uniform_(-0.06, 0.06)
        xd0 = torch.empty(m, device=self.device).uniform_(-0.18, 0.18)
        self.state[idx] = torch.stack([x0, xd0, th0, thd0], dim=-1)

        ref_mask = torch.rand(m, device=self.device) < 0.25
        self.x_ref[idx] = torch.where(
            ref_mask,
            torch.empty(m, device=self.device).uniform_(-0.04, 0.04),
            torch.zeros(m, device=self.device),
        )
        self.step_count[idx] = 0
        self.prev_action[idx] = 0.0
        self.prev_action2[idx] = 0.0
        self.u_act[idx] = 0.0
        self.u_hist[idx] = 0.0

        xq = torch.round(x0 / self.q_x) * self.q_x
        thq = torch.round(th0 / self.q_th) * self.q_th
        self.prev_xq[idx] = xq
        self.prev_thq[idx] = thq

        self.rls_beta[idx] = self.invL_center
        self.rls_P[idx] = 200.0
        self.rls_th[idx] = thq.unsqueeze(-1).expand(m, self.W + 1)
        self.rls_thd[idx] = thd0.unsqueeze(-1).expand(m, self.W + 1)
        self.rls_xd[idx] = xd0.unsqueeze(-1).expand(m, self.W + 1)
        self.rls_int[idx] = 0.0
        self.rls_fill[idx] = 0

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
        u_dz_out = torch.sign(u_applied) * torch.relu(torch.abs(u_applied) - self.u_dz)
        stribeck = self.fc * (1.0 + 0.25 * torch.exp(-((xd / 0.03) ** 2))) * torch.tanh(xd / 0.02)
        u_eff = (
            torch.clamp(self.act_gain * u_dz_out, -15.0, 15.0)
            - stribeck
            - self.bx * xd
            + self.u_bias
        )
        c = (0.75 * self.k_rod) / self.L
        thdd = c * (self.g * torch.sin(th) + u_eff * torch.cos(th)) - self.b_th * thd
        return torch.stack([xd, u_eff, thd, thdd], dim=-1)

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        a = torch.clamp(action.squeeze(-1), -self.a_max, self.a_max)
        da = a - self.prev_action
        self.prev_action2 = self.prev_action
        self.prev_action = a

        u_del = torch.where(
            self.delay_steps == 1,
            self.u_hist[:, 2],
            torch.where(self.delay_steps == 2, self.u_hist[:, 1], self.u_hist[:, 0]),
        )
        self.u_hist[:, 0] = self.u_hist[:, 1]
        self.u_hist[:, 1] = self.u_hist[:, 2]
        self.u_hist[:, 2] = a
        self.u_act = (1.0 - self.alpha_a) * self.u_act + self.alpha_a * u_del

        s = self.state
        h = self.sub_dt
        for _ in range(self.substeps):
            k1 = self._deriv(s, self.u_act)
            k2 = self._deriv(s + 0.5 * h * k1, self.u_act)
            k3 = self._deriv(s + 0.5 * h * k2, self.u_act)
            k4 = self._deriv(s + h * k3, self.u_act)
            s = s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.state = s
        self.step_count += 1

        xq = torch.round(s[:, 0] / self.q_x) * self.q_x
        thq = torch.round(s[:, 2] / self.q_th) * self.q_th
        xd_m = (xq - self.prev_xq) / self.dt
        thd_m = (thq - self.prev_thq) / self.dt
        self.prev_xq = xq
        self.prev_thq = thq

        # Drift-immune IBP-RLS: 1.5 s strong-excitation catch window + high-SNR disturbance unlock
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
        abs_phi = torch.abs(phi)

        in_catch_win = (self.step_count <= self.rls_lock_steps) & (abs_phi >= self.rls_min_phi)
        strong_disturb = (abs_phi >= 0.14) & (torch.abs(thd_m) >= 0.35)
        active = (self.rls_fill >= self.W) & (in_catch_win | strong_disturb)

        denom = self.rls_lam + (phi * phi) * self.rls_P
        K_gain = (self.rls_P * phi) / denom
        new_beta = torch.clamp(self.rls_beta + K_gain * (y - phi * self.rls_beta), self.rls_beta_min, self.rls_beta_max)
        new_P = torch.clamp((1.0 - K_gain * phi) * self.rls_P / self.rls_lam, 1e-4, 500.0)
        self.rls_beta = torch.where(active, new_beta, self.rls_beta)
        self.rls_P = torch.where(active, new_P, self.rls_P)

        xd_obs = xd_m + 0.015 * torch.randn_like(xd_m)
        thd_obs = thd_m + (0.04 + 0.025 * torch.abs(da)) * torch.randn_like(thd_m)

        obs6 = self._make_obs6(xq, xd_obs, thq, thd_obs)
        self.obs_hist = torch.roll(self.obs_hist, shifts=-1, dims=1)
        self.obs_hist[:, -1, :] = obs6
        actor_obs = self.get_actor_obs(obs6)
        flat_hist = self.get_flat_hist()
        true_param = self.get_true_param()

        # v3 Reward: 3.1x cart velocity damping + tighter 100mm rail centering + calmer catch
        x_err = s[:, 0] - self.x_ref
        xd = s[:, 1]
        th = s[:, 2]
        thd = s[:, 3]
        rail_pen = 60.0 * torch.relu(torch.abs(s[:, 0]) - 0.10).pow(2)
        cost = (
            10.0 * (th ** 2)
            + 0.30 * (thd ** 2)
            + 10.0 * (x_err ** 2)
            + 1.00 * (xd ** 2)
            + 0.010 * (a ** 2)
            + 0.18 * (da ** 2)
            + rail_pen
        )
        reward = 1.5 - torch.clamp(cost, 0.0, 1.4)

        failed = (torch.abs(th) > 0.45) | (torch.abs(s[:, 0]) > 0.22)
        truncated = self.step_count >= self.max_steps
        done = failed | truncated
        reward = torch.where(failed, reward - 15.0, reward)

        return actor_obs, flat_hist, true_param, reward, failed, done, abs_phi
