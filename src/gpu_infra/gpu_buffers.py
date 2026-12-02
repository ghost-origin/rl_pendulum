"""CUDA-Resident Replay Buffers for High-Throughput GPU Reinforcement Learning.

Contains:
  - GpuReplayBuffer: Zero-CPU-copy circular replay buffer supporting both standard
    batches (7-D Pure SAC) and Z2 reflection-mirrored batches (10-D LQR-ResSAC).
  - ExcitedSysIdBuffer: Persistent-excitation-gated buffer collecting only high-excitation
    windows (|phi| >= min_phi) for drift-free SysIdNet supervised training.
"""

import torch

SYM_MASK_7D = (-1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0)
SYM_MASK_8D = (-1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0)
SYM_MASK_10D = (-1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0)


class GpuReplayBuffer:
    def __init__(
        self,
        capacity: int,
        actor_obs_dim: int,
        param_dim: int,
        device: torch.device,
        param_sym_mask: tuple | None = None,
    ):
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

        if actor_obs_dim == 10:
            mask = SYM_MASK_10D
        elif actor_obs_dim == 8:
            mask = SYM_MASK_8D
        elif actor_obs_dim == 7:
            mask = SYM_MASK_7D
        else:
            mask = tuple([1.0] * actor_obs_dim)
        self.sym_mask = torch.tensor(mask, dtype=torch.float32, device=device).view(1, actor_obs_dim)
        p_mask = param_sym_mask if param_sym_mask is not None else tuple([1.0] * param_dim)
        self.param_sym_mask = torch.tensor(p_mask, dtype=torch.float32, device=device).view(1, param_dim)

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
        """Push both original and Z2 reflection-mirrored transitions into replay buffer."""
        self.add_batch(obs, params, act, rew, next_obs, failed)
        self.add_batch(
            obs * self.sym_mask,
            params * self.param_sym_mask,
            -act,
            rew,
            next_obs * self.sym_mask,
            failed,
        )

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
