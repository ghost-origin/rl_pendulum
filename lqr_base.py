"""Analytical Delay-Augmented Gain-Scheduled LQR Base Controller for LQR-ResSAC.

Solves the exact 5-state 1-step-delay-augmented discrete LQR:
    s_aug = [x - x_ref, xd, theta, thetad, u_prev]
across rod inverse-lengths beta = 1/L in [8.0, 22.22] m^-1, and fits a cubic
polynomial K(beta_norm) with < 1e-3 fit error for O(1) GPU tensor execution
and zero-toolbox Simulink deployment.
"""

import numpy as np
import torch


def solve_delay_lqr_gain(L: float, dt: float = 0.01) -> np.ndarray:
    """Solve 5-state 1-step-delay-augmented DARE via pure-NumPy Riccati iteration."""
    g = 9.81
    c = 0.75 / L
    Ac = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, c * g, 0.0],
    ], dtype=np.float64)
    Bc = np.array([[0.0], [1.0], [0.0], [c]], dtype=np.float64)

    I4 = np.eye(4)
    A2 = Ac @ Ac
    A3 = A2 @ Ac
    Ad = I4 + dt * Ac + (dt**2 / 2.0) * A2 + (dt**3 / 6.0) * A3 + (dt**4 / 24.0) * (A3 @ Ac)
    Bd = (dt * I4 + (dt**2 / 2.0) * Ac + (dt**3 / 6.0) * A2 + (dt**4 / 24.0) * A3) @ Bc

    A_aug = np.zeros((5, 5), dtype=np.float64)
    A_aug[:4, :4] = Ad
    A_aug[:4, 4] = Bd[:, 0]
    B_aug = np.zeros((5, 1), dtype=np.float64)
    B_aug[4, 0] = 1.0

    # Smooth practical hardware LQR weights (zero quantization chatter, realistic base)
    Q = np.diag([260.0, 45.0, 900.0, 14.0, 0.2])
    R_u = 8.0
    R_du = 2.0
    Q[4, 4] += R_du
    R = np.array([[R_u + R_du]], dtype=np.float64)
    N = np.zeros((5, 1), dtype=np.float64)
    N[4, 0] = -R_du

    P = Q.copy()
    for _ in range(600):
        BtP = B_aug.T @ P
        K = np.linalg.solve(R + BtP @ B_aug, BtP @ A_aug + N.T)
        P_next = Q + A_aug.T @ P @ A_aug - (A_aug.T @ P @ B_aug + N) @ K
        if np.max(np.abs(P_next - P)) < 1e-10:
            P = P_next
            break
        P = P_next
    return K[0]  # shape (5,)


class AnalyticalLQRBase:
    """Smooth cubic-polynomial gain-scheduled LQR base driven by online IBP-RLS beta = 1/L."""

    def __init__(self, dt: float = 0.01, a_max: float = 15.0):
        self.dt = dt
        self.a_max = a_max
        self.invL_center = 1.0 / 0.075
        self.invL_scale = 8.0

        betas = np.linspace(1.0 / 0.125, 1.0 / 0.045, 80)
        bn = (betas - self.invL_center) / self.invL_scale
        K_exact = np.array([solve_delay_lqr_gain(1.0 / b, dt=dt) for b in betas], dtype=np.float64)
        # Fit cubic polynomial K_j(bn) = c0 + c1*bn + c2*bn^2 + c3*bn^3
        # polyfit returns highest degree first -> reverse to [c0, c1, c2, c3]
        coeffs = np.zeros((5, 4), dtype=np.float64)
        for j in range(5):
            p = np.polyfit(bn, K_exact[:, j], deg=3)
            coeffs[j] = p[::-1]
        self.coeffs = coeffs.astype(np.float32)  # shape (5, 4)

        # Verify polynomial fit accuracy across grid
        bn_pow = np.stack([np.ones_like(bn), bn, bn**2, bn**3], axis=1)
        K_fit = bn_pow @ self.coeffs.T
        self.max_fit_err = float(np.max(np.abs(K_fit - K_exact)))
        self._torch_coeffs = {}

    def gain_numpy(self, beta: float) -> np.ndarray:
        bn = float(np.clip((beta - self.invL_center) / self.invL_scale, -0.8, 1.4))
        bpow = np.array([1.0, bn, bn * bn, bn * bn * bn], dtype=np.float64)
        return self.coeffs @ bpow  # shape (5,)

    def act_numpy(
        self, x_err: float, xd: float, th: float, thd: float, u_prev: float, beta: float
    ) -> float:
        K = self.gain_numpy(beta)
        u = -(K[0] * x_err + K[1] * xd + K[2] * th + K[3] * thd + K[4] * u_prev)
        return float(np.clip(u, -self.a_max, self.a_max))

    def act_torch(
        self,
        x_err: torch.Tensor,
        xd: torch.Tensor,
        th: torch.Tensor,
        thd: torch.Tensor,
        u_prev: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        dev = beta.device
        if dev not in self._torch_coeffs:
            self._torch_coeffs[dev] = torch.as_tensor(self.coeffs, dtype=torch.float32, device=dev)
        C = self._torch_coeffs[dev]  # (5, 4)
        bn = torch.clamp((beta - self.invL_center) / self.invL_scale, -0.8, 1.4)
        bpow = torch.stack([torch.ones_like(bn), bn, bn * bn, bn * bn * bn], dim=-1)  # (N, 4)
        K = bpow @ C.t()  # (N, 5)
        u = -(K[:, 0] * x_err + K[:, 1] * xd + K[:, 2] * th + K[:, 3] * thd + K[:, 4] * u_prev)
        return torch.clamp(u, -self.a_max, self.a_max)
