"""Real-Hardware-Calibrated GPU-Vectorized Pendulum Environment for Sim2Real Pure SAC.

Calibrated directly from real-bench hardware identification (ControlLog_LQR_ResSAC.mat):
  - Effective actuator latency: 1~3 steps (weighted toward 20~30 ms real latency)
  - 1st-order servo inertia lag: u_act = (1 - alpha_a) * u_act + alpha_a * u_delayed, alpha_a in [0.45, 0.85]
  - Actuator gain domain: [0.85, 1.35] (covering measured real k_gain ~ 1.15~1.35)
  - Coulomb friction [0, 0.45] m/s^2 + viscous damping [0, 2.5] 1/s
  - Hand-lift entry angular velocity [-1.0, +1.0] rad/s
  - Smooth bandwidth-safe control: a_max = 10.0 m/s^2, action LPF (0.45/0.55), velocity LPF (0.55/0.45)
  - Strict pure from-scratch RL: ZERO LQR/PD/teacher prior
"""

import torch


class VecSim2RealPendulumGPU:
    def __init__(
        self,
        num_envs: int = 64,
        dt: float = 0.01,
        max_steps: int = 400,
        history_len: int = 8,
        rls_window: int = 6,
        a_max: float = 10.0,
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
        self.device = torch.device(device)

        # Shared LPF coefficients (MUST match rl_controller_pure_sac_sim2real.m!)
        self.act_lpf_prev = 0.45
        self.vel_lpf_prev = 0.55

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
        self.actor_obs_dim = 7   # [obs6 (with filtered xd, thd), clipped invL_rls_norm]
        self.hist_dim = self.obs_dim * self.H
        self.param_dim = 5       # [invL_true, fc/0.5, (gain-1)/0.2, delay-2.0, (alpha_a-0.65)/0.2]

        # Persistent CUDA tensors
        self.state = torch.zeros((self.N, 4), device=self.device)
        self.L = torch.full((self.N,), 0.065, device=self.device)
        self.fc = torch.zeros((self.N,), device=self.device)
        self.bx = torch.zeros((self.N,), device=self.device)
        self.act_gain = torch.ones((self.N,), device=self.device)
        self.alpha_a = torch.full((self.N,), 0.70, device=self.device)
        self.delay_steps = torch.full((self.N,), 2, dtype=torch.long, device=self.device)
        self.x_ref = torch.zeros((self.N,), device=self.device)
        self.step_count = torch.zeros((self.N,), dtype=torch.long, device=self.device)

        self.prev_action = torch.zeros((self.N,), device=self.device)
        self.u_act = torch.zeros((self.N,), device=self.device)
        self.u_hist = torch.zeros((self.N, 3), device=self.device)  # supports 1, 2, 3-step delay
        self.prev_xq = torch.zeros((self.N,), device=self.device)
        self.prev_thq = torch.zeros((self.N,), device=self.device)
        self.xd_f = torch.zeros((self.N,), device=self.device)
        self.thd_f = torch.zeros((self.N,), device=self.device)

        self.obs_hist = torch.zeros((self.N, self.H, self.obs_dim), device=self.device)

        # Vectorized GPU IBP-RLS state buffers
        self.rls_beta = torch.full((self.N,), self.invL_center, device=self.device)
        self.rls_P = torch.full((self.N,), 200.0, device=self.device)
        self.rls_th = torch.zeros((self.N, self.W + 1), device=self.device)
        self.rls_thd = torch.zeros((self.N, self.W + 1), device=self.device)
        self.rls_xd = torch.zeros((self.N, self.W + 1), device=self.device)
        self.rls_int = torch.zeros((self.N, self.W), device=self.device)
        self.rls_fill = torch.zeros((self.N,), dtype=torch.long, device=self.device)

        self.reset_all()

    def encode_invL(self, invL: torch.Tensor) -> torch.Tensor:
        return torch.clamp((invL - self.invL_center) / self.invL_scale, -0.8, 1.4)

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
        return torch.cat([obs6, self.encode_invL(self.rls_beta).unsqueeze(-1)], dim=-1)

    def get_true_param(self) -> torch.Tensor:
        return torch.stack(
            [
                (1.0 / self.L - self.invL_center) / self.invL_scale,
                self.fc / 0.5,
                (self.act_gain - 1.0) / 0.2,
                self.delay_steps.float() - 2.0,
                (self.alpha_a - 0.65) / 0.2,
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
        # Log-uniform L in [0.050, 0.120] m -> equal coverage across Rods 1~4
        log_L = torch.empty(m, device=self.device).uniform_(-2.9957323, -2.1202635)
        self.L[idx] = torch.exp(log_L)
        self.fc[idx] = torch.empty(m, device=self.device).uniform_(0.0, 0.45)
        self.bx[idx] = torch.empty(m, device=self.device).uniform_(0.0, 2.5)
        self.act_gain[idx] = torch.empty(m, device=self.device).uniform_(0.85, 1.35)
        self.alpha_a[idx] = torch.empty(m, device=self.device).uniform_(0.45, 0.85)

        # Delay distribution matching real bench: 15% 1-step, 55% 2-step, 30% 3-step
        u_dly = torch.rand(m, device=self.device)
        dly = torch.where(u_dly < 0.15, 1, torch.where(u_dly < 0.70, 2, 3))
        self.delay_steps[idx] = dly.long()

        # Wider hand-lift entry states
        th0 = torch.empty(m, device=self.device).uniform_(-0.22, 0.22)
        thd0 = torch.empty(m, device=self.device).uniform_(-1.0, 1.0)
        x0 = torch.empty(m, device=self.device).uniform_(-0.06, 0.06)
        xd0 = torch.empty(m, device=self.device).uniform_(-0.15, 0.15)
        self.state[idx] = torch.stack([x0, xd0, th0, thd0], dim=-1)

        ref_mask = torch.rand(m, device=self.device) < 0.25
        self.x_ref[idx] = torch.where(
            ref_mask,
            torch.empty(m, device=self.device).uniform_(-0.04, 0.04),
            torch.zeros(m, device=self.device),
        )

        self.step_count[idx] = 0
        self.prev_action[idx] = 0.0
        self.u_act[idx] = 0.0
        self.u_hist[idx] = 0.0

        xq = torch.round(x0 / self.q_x) * self.q_x
        thq = torch.round(th0 / self.q_th) * self.q_th
        self.prev_xq[idx] = xq
        self.prev_thq[idx] = thq
        self.xd_f[idx] = xd0
        self.thd_f[idx] = thd0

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
        u_eff = (
            torch.clamp(self.act_gain * u_applied, -15.0, 15.0)
            - self.fc * torch.tanh(xd / 0.02)
            - self.bx * xd
        )
        c = 0.75 / self.L
        thdd = c * (self.g * torch.sin(th) + u_eff * torch.cos(th))
        return torch.stack([xd, u_eff, thd, thdd], dim=-1)

    @torch.no_grad()
    def step(self, action_raw: torch.Tensor):
        """Apply smoothed action with real actuator delay + 1st-order inertia lag."""
        a_raw = torch.clamp(action_raw.squeeze(-1), -self.a_max, self.a_max)
        # Bandwidth-safe action LPF matching Simulink export
        a = self.act_lpf_prev * self.prev_action + (1.0 - self.act_lpf_prev) * a_raw
        da = a - self.prev_action
        self.prev_action = a

        # Select delayed command: delay=1 -> u_hist[:,2], delay=2 -> u_hist[:,1], delay=3 -> u_hist[:,0]
        u_del = torch.where(
            self.delay_steps == 1,
            self.u_hist[:, 2],
            torch.where(self.delay_steps == 2, self.u_hist[:, 1], self.u_hist[:, 0]),
        )
        self.u_hist[:, 0] = self.u_hist[:, 1]
        self.u_hist[:, 1] = self.u_hist[:, 2]
        self.u_hist[:, 2] = a

        # 1st-order servo inertia lag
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

        # Quantized encoder measurement & backward-diff velocities
        xq = torch.round(s[:, 0] / self.q_x) * self.q_x
        thq = torch.round(s[:, 2] / self.q_th) * self.q_th
        xd_m = (xq - self.prev_xq) / self.dt
        thd_m = (thq - self.prev_thq) / self.dt
        self.prev_xq = xq
        self.prev_thq = thq

        # Update IBP-RLS on unfiltered physical kinematics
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

        # Low-pass filtered velocities + mild sensor jitter for robust Actor obs
        self.xd_f = self.vel_lpf_prev * self.xd_f + (1.0 - self.vel_lpf_prev) * xd_m
        self.thd_f = self.vel_lpf_prev * self.thd_f + (1.0 - self.vel_lpf_prev) * thd_m
        xd_obs = self.xd_f + 0.015 * torch.randn_like(self.xd_f)
        thd_obs = self.thd_f + 0.06 * torch.randn_like(self.thd_f)

        obs6 = self._make_obs6(xq, xd_obs, thq, thd_obs)
        self.obs_hist = torch.roll(self.obs_hist, shifts=-1, dims=1)
        self.obs_hist[:, -1, :] = obs6
        actor_obs = self.get_actor_obs(obs6)
        flat_hist = self.get_flat_hist()
        true_param = self.get_true_param()

        # Sim2Real smoothness-focused reward: high da^2 penalty eliminates bang-bang limit cycles
        x_err = s[:, 0] - self.x_ref
        xd = s[:, 1]
        th = s[:, 2]
        thd = s[:, 3]
        rail_pen = 80.0 * torch.relu(torch.abs(s[:, 0]) - 0.14).pow(2)
        cost = (
            10.0 * (th ** 2)
            + 0.25 * (thd ** 2)
            + 8.0 * (x_err ** 2)
            + 0.32 * (xd ** 2)
            + 0.008 * (a ** 2)
            + 0.18 * (da ** 2)
            + rail_pen
        )
        reward = 1.5 - torch.clamp(cost, 0.0, 1.4)

        failed = (torch.abs(th) > 0.45) | (torch.abs(s[:, 0]) > 0.22)
        truncated = self.step_count >= self.max_steps
        done = failed | truncated
        reward = torch.where(failed, reward - 15.0, reward)

        return actor_obs, flat_hist, true_param, reward, failed, done, torch.abs(phi)
