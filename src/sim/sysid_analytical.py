"""Delay-free, friction-free Analytical Online Parameter Identification:
Integration-by-Parts Integral-Form RLS (IBP-RLS).

Physical nonlinear upright pendulum equation:
    theta_dd = (3 / (4*L)) * (g * sin(theta) + x_dd * cos(theta))

Key insight: instead of using commanded acceleration u_cmd (which suffers from
unknown UDP delay, Coulomb friction, and actuator gain errors), we use the
measured cart velocity x_dot and eliminate BOTH second-order derivatives
(theta_dd and x_dd) via integration by parts over window [t_{k-W}, t_k]:

    int(x_dd * cos(theta)) dt = [x_dot * cos(theta)]_{k-W}^{k}
                                + int(x_dot * theta_dot * sin(theta)) dt

Therefore:
    y_k   = theta_dot(k) - theta_dot(k - W)
    phi_k = (3/4) * ( int(g*sin(theta)) dt
                      + (x_dot(k)*cos(theta(k)) - x_dot(k-W)*cos(theta(k-W)))
                      + int(x_dot * theta_dot * sin(theta)) dt )
    y_k   = phi_k * beta,   where beta = 1 / L.

This regression is completely invariant to unknown actuator delay, Coulomb
friction, and motor gain scaling! Recursive Least Squares with forgetting
factor lambda and persistent-excitation dead-zone locks beta cleanly once
the pendulum stabilizes.
"""

from collections import deque
import numpy as np


class IntegralRLSEstimator:
    def __init__(
        self,
        dt: float = 0.01,
        window_steps: int = 6,
        lam: float = 0.985,
        init_L: float = 0.075,
        init_P: float = 200.0,
        min_phi: float = 0.025,
    ):
        self.g = 9.81
        self.dt = dt
        self.W = window_steps
        self.lam = lam
        self.init_beta = 1.0 / init_L
        self.init_P = init_P
        self.min_phi = min_phi
        self.reset()

    def reset(self, th0: float = 0.0, thd0: float = 0.0, xd0: float = 0.0):
        self.beta = float(self.init_beta)
        self.P = float(self.init_P)
        self.th_buf = deque([float(th0)], maxlen=self.W + 1)
        self.thd_buf = deque([float(thd0)], maxlen=self.W + 1)
        self.xd_buf = deque([float(xd0)], maxlen=self.W + 1)
        self.int_buf = deque(maxlen=self.W)

    def update(self, theta: float, thetad: float, xd: float, u_cmd: float = 0.0) -> float:
        """Feed post-step measured (theta, thetad, xd) and return estimated L_hat (m)."""
        th_prev = self.th_buf[-1]
        thd_prev = self.thd_buf[-1]
        xd_prev = self.xd_buf[-1]

        th_cur = float(theta)
        thd_cur = float(thetad)
        xd_cur = float(xd)

        # Trapezoidal rule for g*sin(theta) + x_dot * theta_dot * sin(theta)
        f0 = self.g * np.sin(th_prev) + xd_prev * thd_prev * np.sin(th_prev)
        f1 = self.g * np.sin(th_cur) + xd_cur * thd_cur * np.sin(th_cur)
        self.int_buf.append(0.5 * (f0 + f1) * self.dt)

        self.th_buf.append(th_cur)
        self.thd_buf.append(thd_cur)
        self.xd_buf.append(xd_cur)

        if len(self.int_buf) == self.W and len(self.thd_buf) == self.W + 1:
            boundary = xd_cur * np.cos(th_cur) - self.xd_buf[0] * np.cos(self.th_buf[0])
            phi = 0.75 * (sum(self.int_buf) + boundary)
            y = thd_cur - self.thd_buf[0]

            if abs(phi) >= self.min_phi:
                denom = self.lam + (phi * phi) * self.P
                K_gain = (self.P * phi) / denom
                err = y - phi * self.beta
                self.beta = float(np.clip(self.beta + K_gain * err, 5.0, 28.0))
                self.P = float(np.clip((1.0 - K_gain * phi) * self.P / self.lam, 1e-4, 500.0))

        return float(1.0 / np.clip(self.beta, 5.0, 28.0))
