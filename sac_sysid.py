"""GPU-Native RLS-SAC with Asymmetric Critic and Excitation-Gated SysIdNet Benchmark.

V2 Architecture (default analytical IBP-RLS feeding Actor):
  1. Default Identifier: Integration-by-Parts RLS (IBP-RLS), producing normalized
     invL_rls_norm in real time with zero actuator-delay / friction bias.
  2. Actor (7 -> 64 -> 64 -> 1, tanh): takes [obs6, invL_rls_norm] and outputs
     smooth continuous cart acceleration a in [-a_max, +a_max].
  3. Asymmetric Twin Critics Q1, Q2 (10 -> 256 -> 256 -> 1): condition on
     [actor_obs(7), true_params(2), action(1)] for low-variance value learning.
  4. Neural Benchmark SysIdNet (48 -> 128 -> 64 -> 2, SiLU): trained exclusively
     on persistently excited transitions (|phi| >= 0.025) stored in a dedicated
     GPU ring buffer, preventing zero-excitation steady-state MSE collapse.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GpuReplayBuffer:
    """Zero-copy CUDA ring buffer supporting batched 256-env insertions."""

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
    """Dedicated CUDA buffer storing only persistently excited history windows."""

    def __init__(self, capacity: int, hist_dim: int, param_dim: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        self.hist = torch.zeros((capacity, hist_dim), dtype=torch.float32, device=device)
        self.params = torch.zeros((capacity, param_dim), dtype=torch.float32, device=device)

    @torch.no_grad()
    def add_masked(self, flat_hist: torch.Tensor, params: torch.Tensor, mask: torch.Tensor):
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        n = idx.numel()
        if n == 0:
            return
        h_sel = flat_hist[idx]
        p_sel = params[idx]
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
    """Excitation-gated neural parameter identifier (comparison benchmark)."""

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


class GaussianActor(nn.Module):
    """Compact tanh-MLP squashed Gaussian actor for 10 ms Simulink deployment."""

    def __init__(self, in_dim: int = 7, a_max: float = 15.0):
        super().__init__()
        self.a_max = a_max
        self.fc1 = nn.Linear(in_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.mu = nn.Linear(64, 1)
        self.log_std = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor):
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 1.5)
        return mu, log_std

    def sample(self, x: torch.Tensor):
        """Return normalized action y in [-1, 1] and exact squashed log-prob."""
        mu, log_std = self.forward(x)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        y = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1.0 - y.pow(2) + 1e-6)
        return y, log_prob.sum(dim=-1, keepdim=True)

    @torch.no_grad()
    def act_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        """Return physical acceleration a in [-a_max, +a_max]."""
        mu, _ = self.forward(x)
        return torch.tanh(mu) * self.a_max


class TwinCritic(nn.Module):
    """LayerNorm-stabilized asymmetric twin critics using [actor_obs(7), true_params(2), action(1)]."""

    def __init__(self, actor_obs_dim: int = 7, param_dim: int = 2):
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


class RlsSacAgent:
    def __init__(
        self,
        actor_obs_dim: int = 7,
        hist_dim: int = 48,
        param_dim: int = 2,
        a_max: float = 15.0,
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self.gamma = 0.992
        self.tau = 0.005
        self.a_max = a_max
        self.target_entropy = -1.0

        self.actor = GaussianActor(actor_obs_dim, a_max).to(self.device)
        self.critic = TwinCritic(actor_obs_dim, param_dim).to(self.device)
        self.critic_target = TwinCritic(actor_obs_dim, param_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.sysid = SysIdNet(hist_dim, param_dim).to(self.device)

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=5e-4)
        self.opt_sysid = torch.optim.AdamW(self.sysid.parameters(), lr=1.2e-3, weight_decay=1e-4)
        self.log_alpha = torch.tensor([-1.5], device=self.device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=3e-4)

        self._critic_params = list(self.critic.parameters())
        self._target_params = list(self.critic_target.parameters())

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().clamp(1e-4, 1.0)

    def update_sac(self, buf: GpuReplayBuffer, batch_size: int = 512):
        """Zero-CPU-sync GPU SAC update (returns detached GPU tensors)."""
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

        for p in self._critic_params:
            p.requires_grad_(False)
        pi_act, pi_logp = self.actor.sample(obs)
        q1_pi, q2_pi = self.critic(obs, params, pi_act)
        loss_pi = (self.alpha.detach() * pi_logp - torch.min(q1_pi, q2_pi)).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.opt_actor.step()
        for p in self._critic_params:
            p.requires_grad_(True)

        loss_alpha = -(self.log_alpha * (pi_logp.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        loss_alpha.backward()
        self.opt_alpha.step()

        with torch.no_grad():
            torch._foreach_lerp_(self._target_params, self._critic_params, self.tau)

        return loss_q.detach(), loss_pi.detach(), self.alpha.detach()

    def update_sysid(self, ex_buf: ExcitedSysIdBuffer, batch_size: int = 512):
        hist, params = ex_buf.sample(batch_size)
        pred = self.sysid(hist)
        loss_invL = F.mse_loss(pred[:, 0], params[:, 0])
        loss_fc = F.mse_loss(pred[:, 1], params[:, 1])
        loss = loss_invL + 0.5 * loss_fc
        self.opt_sysid.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_sysid.step()
        return loss.detach(), loss_invL.detach()

    def save(self, path: str):
        torch.save(
            {
                "version": "v2_ibp_rls_sac",
                "actor_in_dim": 7,
                "a_max": self.a_max,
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
