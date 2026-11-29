"""Hardware-faithful nonlinear inverted pendulum environment for SAC + SysID.

Matches the lab kit dynamics (PendulumModel.m & Pendulum.slx):
  x_dd     = u_eff
  theta_dd = (3*g)/(4*L) * sin(theta) + 3/(4*L) * u_eff * cos(theta)
with 10 ms control step, 1-2 step UDP/drive delay, 4000-pulse encoder
quantization, Coulomb friction, and multi-rod domain randomization.
"""

from collections import deque
import numpy as np


class InvertedPendulumEnv:
    def __init__(
        self,
        dt: float = 0.01,
        max_steps: int = 400,
        history_len: int = 8,
        a_max: float = 15.0,
        domain_rand: bool = True,
        seed: int = 42,
    ):
        self.g = 9.81
        self.dt = dt
        self.substeps = 5
        self.sub_dt = dt / self.substeps
        self.max_steps = max_steps
        self.history_len = history_len
        self.a_max = a_max
        self.domain_rand = domain_rand
        self.rng = np.random.default_rng(seed)

        # Hardware encoder resolutions from Pendulum.slx / GZ-SL-PendulumDlg.cpp
        self.q_x = 0.09424776 / 4000.0
        self.q_th = 2.0 * np.pi / 4000.0

        # Physical parameter bounds for domain randomization (covers rods 1~4: 0.057~0.110 m)
        self.L_range = (0.048, 0.125)
        self.fc_range = (0.0, 0.45)
        self.gain_range = (0.90, 1.10)

        # Normalization constants for SysID target [invL_norm, fc_norm]
        self.invL_center = 1.0 / 0.075  # ~13.33 m^-1
        self.invL_scale = 8.0           # maps [8, 21] roughly into [-0.7, +1.0]
        self.fc_scale = 0.5

        self.obs_dim = 6
        self.hist_dim = self.obs_dim * self.history_len
        self.param_dim = 2
        self.act_dim = 1

        self.reset()

    def encode_params(self, L: float, fc: float) -> np.ndarray:
        invL_norm = ((1.0 / L) - self.invL_center) / self.invL_scale
        fc_norm = fc / self.fc_scale
        return np.array([invL_norm, fc_norm], dtype=np.float32)

    def decode_L(self, invL_norm: float) -> float:
        invL = invL_norm * self.invL_scale + self.invL_center
        return float(1.0 / np.clip(invL, 4.0, 30.0))

    def decode_fc(self, fc_norm: float) -> float:
        return float(np.clip(fc_norm * self.fc_scale, 0.0, 1.0))

    def _make_obs(self, x_meas: float, xd_meas: float, th_meas: float, thd_meas: float) -> np.ndarray:
        return np.array(
            [
                np.clip((x_meas - self.x_ref) / 0.20, -2.0, 2.0),
                np.clip(xd_meas / 1.0, -3.0, 3.0),
                np.sin(th_meas),
                np.cos(th_meas) - 1.0,
                np.clip(thd_meas / 5.0, -3.0, 3.0),
                self.prev_action / self.a_max,
            ],
            dtype=np.float32,
        )

    def _quantize_measure(self):
        xq = np.round(self.state[0] / self.q_x) * self.q_x
        thq = np.round(self.state[2] / self.q_th) * self.q_th
        return xq, thq

    def reset(
        self,
        L: float | None = None,
        fc: float | None = None,
        delay_steps: int | None = None,
        act_gain: float | None = None,
        init_theta: float | None = None,
        x_ref: float | None = None,
    ):
        if self.domain_rand:
            self.L = float(L if L is not None else self.rng.uniform(*self.L_range))
            self.fc = float(fc if fc is not None else self.rng.uniform(*self.fc_range))
            self.delay_steps = int(delay_steps if delay_steps is not None else self.rng.integers(1, 3))
            self.act_gain = float(act_gain if act_gain is not None else self.rng.uniform(*self.gain_range))
            th0 = float(init_theta if init_theta is not None else self.rng.uniform(-0.20, 0.20))
            thd0 = float(self.rng.uniform(-0.25, 0.25)) if init_theta is None else 0.0
            x0 = float(self.rng.uniform(-0.03, 0.03)) if init_theta is None else 0.0
            xd0 = float(self.rng.uniform(-0.08, 0.08)) if init_theta is None else 0.0
            if x_ref is not None:
                self.x_ref = float(x_ref)
            else:
                self.x_ref = float(self.rng.uniform(-0.05, 0.05)) if self.rng.random() < 0.35 else 0.0
        else:
            self.L = float(L if L is not None else 0.065)
            self.fc = float(fc if fc is not None else 0.25)
            self.delay_steps = int(delay_steps if delay_steps is not None else 1)
            self.act_gain = float(act_gain if act_gain is not None else 1.0)
            th0 = float(init_theta if init_theta is not None else 0.15)
            thd0, x0, xd0 = 0.0, 0.0, 0.0
            self.x_ref = float(x_ref if x_ref is not None else 0.0)

        self.state = np.array([x0, xd0, th0, thd0], dtype=np.float64)
        self.step_count = 0
        self.prev_action = 0.0
        self.action_queue = deque([0.0] * self.delay_steps, maxlen=self.delay_steps)

        xq, thq = self._quantize_measure()
        self.prev_xq = xq
        self.prev_thq = thq

        obs0 = self._make_obs(xq, xd0, thq, thd0)
        self.hist_buf = deque([obs0.copy() for _ in range(self.history_len)], maxlen=self.history_len)
        self.true_params = self.encode_params(self.L, self.fc)
        return obs0, self._get_hist(), self.true_params.copy()

    def _get_hist(self) -> np.ndarray:
        return np.concatenate(list(self.hist_buf), axis=0).astype(np.float32)

    def _deriv(self, s: np.ndarray, u_cmd: float) -> np.ndarray:
        x, xd, th, thd = s
        u_eff = np.clip(self.act_gain * u_cmd, -self.a_max, self.a_max) - self.fc * np.tanh(xd / 0.02)
        c = 3.0 / (4.0 * self.L)
        xdd = u_eff
        thdd = c * (self.g * np.sin(th) + u_eff * np.cos(th))
        return np.array([xd, xdd, thd, thdd], dtype=np.float64)

    def step(self, action: float):
        a = float(np.clip(action, -self.a_max, self.a_max))
        da = a - self.prev_action

        if self.delay_steps > 0:
            u_applied = self.action_queue[0]
            self.action_queue.append(a)
        else:
            u_applied = a

        # RK4 integration over one 10 ms control period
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
        self.prev_action = a

        # Quantized encoder reading + backward difference velocity (same as Pendulum.slx)
        xq, thq = self._quantize_measure()
        xd_meas = (xq - self.prev_xq) / self.dt
        thd_meas = (thq - self.prev_thq) / self.dt
        self.prev_xq = xq
        self.prev_thq = thq

        obs = self._make_obs(xq, xd_meas, thq, thd_meas)
        self.hist_buf.append(obs.copy())

        x, xd, th, thd = self.state
        cost = (
            6.0 * (th ** 2)
            + 0.12 * (thd ** 2)
            + 4.0 * ((x - self.x_ref) ** 2)
            + 0.15 * (xd ** 2)
            + 0.004 * (a ** 2)
            + 0.03 * (da ** 2)
        )
        reward = float(1.0 - cost)

        failed = (abs(th) > 0.45) or (abs(x) > 0.22)
        truncated = self.step_count >= self.max_steps
        done = failed or truncated
        if failed:
            reward -= 5.0

        info = {
            "x": x,
            "xd": xd,
            "theta": th,
            "thetad": thd,
            "x_meas": xq,
            "xd_meas": xd_meas,
            "th_meas": thq,
            "thd_meas": thd_meas,
            "failed": failed,
            "L": self.L,
            "fc": self.fc,
        }
        return obs, self._get_hist(), self.true_params.copy(), reward, done, info
