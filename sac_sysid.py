"""GPU-Native LQR + Residual SAC (LQR-ResSAC) Agent with Asymmetric Critic
and Symmetric Mirror Replay Augmentation.

Architecture:
  1. Frozen Physics Base: Analytical gain-scheduled delay-augmented LQR driven
     by online IBP-RLS (defined in lqr_base.py).
  2. Standard Single-Pass Residual Actor (10 -> 64 -> 64 -> 1, tanh): learns
     bounded nonlinear compensation u_res in [-res_max, +res_max] from pure
     near-zero random init using [obs6, invL_rls, u_base/15, d_hat/5, x_int/0.08],
     trained with exact physical reflection augmentation (x, xd, th, thd, u) -> (-x, -xd, -th, -thd, -u).
  3. Asymmetric LayerNorm Twin Critics (15 -> 160 -> 160 -> 1): receive
     [actor_obs(10), true_params(4: invL, fc, gain_err, delay), y_res(1)].
  4. Excitation-Gated Neural Benchmark SysIdNet (48 -> 128 -> 64 -> 2, SiLU).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Reflection symmetry mask on 10-D actor_obs:
# [x_err, xd, sin(th), cos(th)-1, thd, prev_a, invL_rls, u_base, d_hat, x_int]
# Odd dims flip sign (-1); even dims (cos(th)-1, invL_rls) stay invariant (+1).
SYM_MASK_10D = (-1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0)


class GpuReplayBuffer:
    def __init__(self, capacity: int, actor_obs_dim: int, param_dim: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        self.obs = torch.zeros((capacity, actor_obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((capacity, actor_obs_dim), dtype=torch.float32, device=device)
        self.params = torch.zeros((capacity, param_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((capacity, 1), dtype=torch.float32, device=device)
        self.rew = torch.zeros((capacity, 1), dtype=torch.float32, device=device)
        self.done = torch.zeros((capacity, 1), dtype=torch.float32, device=device)
        self.sym_mask = torch.tensor(SYM_MASK_10D, dtype=torch.float32, device=device).view(1, actor_obs_dim)

    @torch.no_grad()
    def add_batch(self, obs, params, act, rew, next_obs, failed):
        n = obs.shape[0]
        end = self.ptr + n
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.obs[sl] = obs
            self.params[sl] = params
            self.act[sl] = act.view(n, 1)
            self.rew[sl] = rew.view(n, 1)
            self.next_obs[sl] = next_obs
            self.done[sl] = failed.float().view(n, 1)
        else:
            k1 = self.capacity - self.ptr
            k2 = n - k1
            self.obs[self.ptr:] = obs[:k1]
            self.params[self.ptr:] = params[:k1]
            self.act[self.ptr:] = act[:k1].view(k1, 1)
            self.rew[self.ptr:] = rew[:k1].view(k1, 1)
            self.next_obs[self.ptr:] = next_obs[:k1]
            self.done[self.ptr:] = failed[:k1].float().view(k1, 1)
            self.obs[:k2] = obs[k1:]
            self.params[:k2] = params[k1:]
            self.act[:k2] = act[k1:].view(k2, 1)
            self.rew[:k2] = rew[k1:].view(k2, 1)
            self.next_obs[:k2] = next_obs[k1:]
            self.done[:k2] = failed[k1:].float().view(k2, 1)
        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    @torch.no_grad()
    def add_batch_mirrored(self, obs, params, act, rew, next_obs, failed):
        """Push both original and physically mirrored transitions into replay buffer."""
        self.add_batch(obs, params, act, rew, next_obs, failed)
        self.add_batch(obs * self.sym_mask, params, -act, rew, next_obs * self.sym_mask, failed)

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.obs[idx],
            self.params[idx],
            self.act[idx],
            self.rew[idx],
            self.next_obs[idx],
            self.done[idx],
        )


class ExcitedSysIdBuffer:
    def __init__(self, capacity: int, hist_dim: int, param_dim: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        self.hist = torch.zeros((capacity, hist_dim), dtype=torch.float32, device=device)
        self.params = torch.zeros((capacity, param_dim), dtype=torch.float32, device=device)

    @torch.no_grad()
    def add_masked(self, flat_hist: torch.Tensor, params2: torch.Tensor, mask: torch.Tensor):
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        n = idx.numel()
        if n == 0:
            return
        h_sel = flat_hist[idx]
        p_sel = params2[idx]
        if n >= self.capacity:
            self.hist[:] = h_sel[-self.capacity:]
            self.params[:] = p_sel[-self.capacity:]
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.hist[self.ptr:end] = h_sel
            self.params[self.ptr:end] = p_sel
        else:
            k1 = self.capacity - self.ptr
            k2 = n - k1
            self.hist[self.ptr:] = h_sel[:k1]
            self.params[self.ptr:] = p_sel[:k1]
            self.hist[:k2] = h_sel[k1:]
            self.params[:k2] = p_sel[k1:]
        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.hist[idx], self.params[idx]


class SysIdNet(nn.Module):
    def __init__(self, hist_dim: int = 48, param_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hist_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, param_dim),
        )

    def forward(self, hist: torch.Tensor) -> torch.Tensor:
        return self.net(hist)


class ResidualGaussianActor(nn.Module):
    """Near-zero initialized single-pass residual policy outputting delta_u in [-res_max, +res_max]."""

    def __init__(self, in_dim: int = 10, res_max: float = 2.5):
        super().__init__()
        self.res_max = res_max
        self.fc1 = nn.Linear(in_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.mu = nn.Linear(64, 1)
        self.log_std = nn.Linear(64, 1)
        # Standard Residual RL init: near-zero initial residual -> starts cleanly at Base LQR
        nn.init.uniform_(self.mu.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.mu.bias)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, -2.0)

    def forward(self, x: torch.Tensor):
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, -0.3)
        return mu, log_std

    def sample(self, x: torch.Tensor):
        """Return normalized residual y in [-1, 1] and exact squashed log-prob."""
        mu, log_std = self.forward(x)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        y = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1.0 - y.pow(2) + 1e-6)
        return y, log_prob.sum(dim=-1, keepdim=True)

    @torch.no_grad()
    def act_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        """Return physical residual acceleration delta_u in [-res_max, +res_max]."""
        mu, _ = self.forward(x)
        return torch.tanh(mu) * self.res_max


class TwinCritic(nn.Module):
    """LayerNorm-stabilized asymmetric twin critics conditioned on [obs(10), true_params(4), y_res(1)]."""

    def __init__(self, actor_obs_dim: int = 10, param_dim: int = 4):
        super().__init__()
        in_dim = actor_obs_dim + param_dim + 1
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, 160), nn.LayerNorm(160), nn.ReLU(),
            nn.Linear(160, 160), nn.LayerNorm(160), nn.ReLU(),
            nn.Linear(160, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, 160), nn.LayerNorm(160), nn.ReLU(),
            nn.Linear(160, 160), nn.LayerNorm(160), nn.ReLU(),
            nn.Linear(160, 1),
        )

    def forward(self, obs: torch.Tensor, params: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, params, act], dim=-1)
        return self.q1(x), self.q2(x)


class ResidualSacAgent:
    def __init__(
        self,
        actor_obs_dim: int = 10,
        hist_dim: int = 48,
        param_dim: int = 4,
        res_max: float = 2.5,
        actor_delay: int = 2,
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self.gamma = 0.992
        self.tau = 0.005
        self.res_max = res_max
        self.target_entropy = -1.2
        self.actor_delay = actor_delay
        self._sac_update_step = 0
        self._last_loss_pi = torch.zeros((), device=self.device)

        self.actor = ResidualGaussianActor(actor_obs_dim, res_max).to(self.device)
        self.critic = TwinCritic(actor_obs_dim, param_dim).to(self.device)
        self.critic_target = TwinCritic(actor_obs_dim, param_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.sysid = SysIdNet(hist_dim, 2).to(self.device)

        self._base_lr_actor = 1.5e-4
        self._base_lr_critic = 4.0e-4
        self._base_lr_alpha = 2.0e-4
        self._base_lr_sysid = 1.2e-3

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=self._base_lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=self._base_lr_critic)
        self.opt_sysid = torch.optim.AdamW(self.sysid.parameters(), lr=self._base_lr_sysid, weight_decay=1e-4)
        self.log_alpha = torch.tensor([-3.5], device=self.device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=self._base_lr_alpha)

        self._critic_params = list(self.critic.parameters())
        self._target_params = list(self.critic_target.parameters())
        self._actor_params = list(self.actor.parameters())
        self._sysid_params = list(self.sysid.parameters())

    def set_lr_scale(self, scale: float):
        for opt, base_lr in (
            (self.opt_actor, self._base_lr_actor),
            (self.opt_critic, self._base_lr_critic),
            (self.opt_alpha, self._base_lr_alpha),
            (self.opt_sysid, self._base_lr_sysid),
        ):
            for pg in opt.param_groups:
                pg["lr"] = base_lr * scale

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().clamp(1e-4, 0.15)

    def update_critic_only(self, buf: GpuReplayBuffer, batch_size: int = 512):
        obs, params, act, rew, next_obs, done = buf.sample(batch_size)
        with torch.no_grad():
            next_act, next_logp = self.actor.sample(next_obs)
            q1_t, q2_t = self.critic_target(next_obs, params, next_act)
            q_next = torch.min(q1_t, q2_t) - self.alpha * next_logp
            y = rew + self.gamma * (1.0 - done) * q_next
        q1, q2 = self.critic(obs, params, act)
        loss_q = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad(set_to_none=True)
        loss_q.backward()
        torch.nn.utils.clip_grad_norm_(self._critic_params, 10.0)
        self.opt_critic.step()
        with torch.no_grad():
            torch._foreach_lerp_(self._target_params, self._critic_params, self.tau)
        return loss_q.detach()

    def update_sac(self, buf: GpuReplayBuffer, batch_size: int = 512):
        obs, params, act, rew, next_obs, done = buf.sample(batch_size)
        self._sac_update_step += 1

        with torch.no_grad():
            next_act, next_logp = self.actor.sample(next_obs)
            q1_t, q2_t = self.critic_target(next_obs, params, next_act)
            q_next = torch.min(q1_t, q2_t) - self.alpha * next_logp
            y = rew + self.gamma * (1.0 - done) * q_next

        q1, q2 = self.critic(obs, params, act)
        loss_q = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad(set_to_none=True)
        loss_q.backward()
        torch.nn.utils.clip_grad_norm_(self._critic_params, 10.0)
        self.opt_critic.step()

        if self._sac_update_step % self.actor_delay == 0:
            for p in self._critic_params:
                p.requires_grad_(False)
            pi_act, pi_logp = self.actor.sample(obs)
            q1_pi, q2_pi = self.critic(obs, params, pi_act)
            loss_pi = (self.alpha.detach() * pi_logp - torch.min(q1_pi, q2_pi)).mean()
            self.opt_actor.zero_grad(set_to_none=True)
            loss_pi.backward()
            torch.nn.utils.clip_grad_norm_(self._actor_params, 5.0)
            self.opt_actor.step()
            for p in self._critic_params:
                p.requires_grad_(True)

            loss_alpha = -(self.log_alpha * (pi_logp.detach() + self.target_entropy)).mean()
            self.opt_alpha.zero_grad(set_to_none=True)
            loss_alpha.backward()
            self.opt_alpha.step()
            self._last_loss_pi = loss_pi.detach()

        with torch.no_grad():
            torch._foreach_lerp_(self._target_params, self._critic_params, self.tau)

        return loss_q.detach(), self._last_loss_pi, self.alpha.detach()

    def update_sysid(self, ex_buf: ExcitedSysIdBuffer, batch_size: int = 512):
        hist, params = ex_buf.sample(batch_size)
        pred = self.sysid(hist)
        loss_invL = F.mse_loss(pred[:, 0], params[:, 0])
        loss_fc = F.mse_loss(pred[:, 1], params[:, 1])
        loss = loss_invL + 0.5 * loss_fc
        self.opt_sysid.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self._sysid_params, 10.0)
        self.opt_sysid.step()
        return loss.detach(), loss_invL.detach()

    def save(self, path: str):
        torch.save(
            {
                "version": "v3_lqr_ressac_mirror_aug",
                "equivariant": False,
                "actor_in_dim": 10,
                "res_max": self.res_max,
                "actor": self.actor.state_dict(),
                "sysid": self.sysid.state_dict(),
                "critic": self.critic.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
            },
            path,
        )

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.sysid.load_state_dict(ckpt["sysid"])
        if "critic" in ckpt:
            self.critic.load_state_dict(ckpt["critic"])
            self.critic_target.load_state_dict(ckpt["critic"])
