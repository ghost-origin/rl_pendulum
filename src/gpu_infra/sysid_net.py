"""Excitation-Gated Neural System Identifier (SysIdNet) Benchmark Module.

Maps an 8-step flattened observation-action window (48-D) to [invL_norm, fc_norm]
using LayerNorm + SiLU blocks. Trained exclusively on ExcitedSysIdBuffer samples
(|phi| >= 0.025) as a data-driven comparison benchmark against analytical IBP-RLS.
"""

import torch
import torch.nn as nn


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
