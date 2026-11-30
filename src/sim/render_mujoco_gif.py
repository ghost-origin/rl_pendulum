"""Render LQR + Residual SAC (LQR-ResSAC) closed-loop control in MuJoCo 3D and export GIFs.

Uses Frozen Analytical Gain-Scheduled LQR Base + 10-D Residual SAC Actor + online IBP-RLS,
while simultaneously displaying excitation-latched Neural SysIdNet on the HUD.
All generated GIFs and preview PNGs are saved strictly inside assets/.
"""

import os
import sys
import numpy as np
import torch
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

_SIM_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_SIM_DIR)
_ROOT_DIR = os.path.dirname(_SRC_DIR)
for _sub in ("sim", "LQR-ResSAC", "SAC", "gpu_infra"):
    _p = os.path.join(_SRC_DIR, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from env_pendulum import InvertedPendulumEnv
from lqr_base import AnalyticalLQRBase
from ressac_agent import ResidualSacAgent
from sysid_analytical import IntegralRLSEstimator

OUT_DIR = os.environ.get("RL_OUT_DIR", _ROOT_DIR)
CKPT_DIR = os.environ.get("RL_CKPT_DIR", os.path.join(_ROOT_DIR, "checkpoints", "lqr_ressac"))
ASSETS_DIR = os.path.join(OUT_DIR, "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)


def build_mjcf(rod_com_L: float) -> str:
    total_len = 2.0 * rod_com_L
    half_len = rod_com_L
    return f"""
<mujoco model="linear_inverted_pendulum">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4"/>
  <visual>
    <global offwidth="640" offheight="360"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.7 0.7 0.7" specular="0.3 0.3 0.3"/>
    <rgba haze="0.12 0.16 0.22 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.93 0.96 0.99" rgb2="0.76 0.84 0.92" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.88 0.90 0.93" rgb2="0.82 0.85 0.89" width="256" height="256"/>
    <material name="floor_mat" texture="grid" texrepeat="6 6" reflectance="0.15"/>
    <material name="base_blue" rgba="0.12 0.32 0.62 1" specular="0.4" shininess="0.5"/>
    <material name="rail_steel" rgba="0.72 0.75 0.79 1" specular="0.8" shininess="0.8"/>
    <material name="cart_dark" rgba="0.18 0.22 0.28 1" specular="0.5" shininess="0.4"/>
    <material name="rod_red" rgba="0.86 0.18 0.16 1" specular="0.6" shininess="0.6"/>
    <material name="pivot_gold" rgba="0.85 0.68 0.20 1" specular="0.7" shininess="0.7"/>
  </asset>
  <worldbody>
    <light pos="0 -0.8 1.2" dir="0 0.6 -0.8" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 -0.05" material="floor_mat"/>
    <geom name="base" type="box" size="0.26 0.055 0.025" pos="0 0 -0.025" material="base_blue"/>
    <geom name="end_left" type="box" size="0.015 0.045 0.035" pos="-0.245 0 0.025" material="base_blue"/>
    <geom name="end_right" type="box" size="0.015 0.045 0.035" pos="0.245 0 0.025" material="base_blue"/>
    <geom name="rail_top" type="capsule" fromto="-0.235 0 0.042 0.235 0 0.042" size="0.005" material="rail_steel"/>
    <geom name="rail_bot" type="capsule" fromto="-0.235 0 0.016 0.235 0 0.016" size="0.005" material="rail_steel"/>
    <geom name="center_mark" type="box" size="0.002 0.056 0.003" pos="0 0 0.001" rgba="0.95 0.85 0.1 1"/>
    <body name="cart" pos="0 0 0.032">
      <joint name="slider" type="slide" axis="1 0 0" range="-0.21 0.21"/>
      <geom name="cart_box" type="box" size="0.028 0.026 0.022" material="cart_dark"/>
      <geom name="encoder_hub" type="cylinder" pos="0 -0.028 0.004" euler="90 0 0" size="0.012 0.007" material="pivot_gold"/>
      <body name="pole" pos="0 -0.038 0.004">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom name="rod_geom" type="capsule" fromto="0 0 0 0 0 {total_len:.4f}" size="0.0045" material="rod_red"/>
        <geom name="rod_tip" type="sphere" pos="0 0 {total_len:.4f}" size="0.0065" material="pivot_gold"/>
        <geom name="com_marker" type="sphere" pos="0 0 {half_len:.4f}" size="0.0052" rgba="1 0.92 0.2 1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def get_font(size: int):
    for path in [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_episode_frames(
    agent: ResidualSacAgent,
    lqr_base: AnalyticalLQRBase,
    rod_label: str,
    L_true: float,
    init_theta: float = 0.18,
    duration_s: float = 3.0,
    fps: int = 25,
    fc: float = 0.25,
    delay_steps: int = 1,
):
    xml_str = build_mjcf(L_true)
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=360, width=640)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.11]
    cam.distance = 0.62
    cam.elevation = -14.0
    cam.azimuth = 90.0

    x_ref = 0.0
    env = InvertedPendulumEnv(domain_rand=False, max_steps=int(duration_s / 0.01) + 5, seed=99)
    obs6, hist, _ = env.reset(
        L=L_true, fc=fc, delay_steps=delay_steps, act_gain=1.0,
        init_theta=init_theta, x_ref=x_ref,
    )
    rls = IntegralRLSEstimator(dt=env.dt)
    rls.reset(th0=env.prev_thq, thd0=0.0, xd0=0.0)

    prev_xd_m = 0.0
    d_hat = 0.0
    x_int = 0.0
    prev_a = 0.0
    u_base = lqr_base.act_numpy(env.prev_xq - x_ref, 0.0, env.prev_thq, 0.0, 0.0, rls.beta)

    font_title = get_font(15)
    font_body = get_font(12)

    n_steps = int(duration_s / env.dt)
    render_stride = max(1, int(round(1.0 / (fps * env.dt))))
    frames = []
    L_rls = 0.075
    nn_invL = 0.0
    nn_init = False

    for k in range(n_steps):
        invL_rls_norm = (rls.beta - (1.0 / 0.075)) / 8.0
        actor_in = np.concatenate([
            obs6,
            np.array([
                invL_rls_norm,
                u_base / env.a_max,
                float(np.clip(d_hat / 5.0, -2.0, 2.0)),
                float(np.clip(x_int / 0.08, -2.0, 2.0)),
            ], dtype=np.float32),
        ])
        with torch.no_grad():
            u_res = float(agent.actor.act_deterministic(torch.as_tensor(actor_in).unsqueeze(0)).item())
        a = float(np.clip(u_base + u_res, -env.a_max, env.a_max))
        L_nn = env.decode_L(nn_invL)

        if k % render_stride == 0:
            data.qpos[0] = env.state[0]
            data.qpos[1] = -env.state[2]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()

            img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(img, "RGBA")
            draw.rectangle([10, 10, 445, 118], fill=(15, 23, 42, 205), outline=(96, 165, 250, 220), width=1)
            draw.text((20, 16), f"LQR-ResSAC (IBP-RLS) | {rod_label}", fill=(248, 250, 252), font=font_title)
            draw.text(
                (20, 42),
                f"t = {k*env.dt:4.2f} s   theta = {env.state[2]:+6.3f} rad   x = {env.state[0]:+6.3f} m",
                fill=(226, 232, 240),
                font=font_body,
            )
            draw.text(
                (20, 64),
                f"u = {a:+5.2f} (LQR {u_base:+5.2f} + ResSAC {u_res:+5.2f}) m/s^2",
                fill=(147, 197, 253),
                font=font_body,
            )
            draw.text(
                (20, 88),
                f"真实 L={L_true*1000:.0f}mm | 默认RLS={L_rls*1000:4.1f}mm | NN对比={L_nn*1000:4.1f}mm",
                fill=(134, 239, 172),
                font=font_body,
            )
            frames.append(np.array(img))

        obs6, hist, _, _, _, info = env.step(a)
        xd_m = info["xd_meas"]
        xq = info["x_meas"]
        thq = info["th_meas"]
        thd_m = info["thd_meas"]

        a_meas = (xd_m - prev_xd_m) / env.dt
        dist_raw = float(np.clip(a_meas - prev_a, -8.0, 8.0))
        d_hat = 0.75 * d_hat + 0.25 * dist_raw
        prev_xd_m = xd_m
        prev_a = a
        x_int = float(np.clip(0.992 * x_int + (xq - x_ref) * env.dt, -0.15, 0.15))

        L_rls = rls.update(thq, thd_m, xd_m, u_cmd=a)
        u_base = lqr_base.act_numpy(xq - x_ref, xd_m, thq, thd_m, prev_a, rls.beta)

        phi_abs = 0.0
        if len(rls.int_buf) == rls.W and len(rls.thd_buf) == rls.W + 1:
            boundary = rls.xd_buf[-1] * np.cos(rls.th_buf[-1]) - rls.xd_buf[0] * np.cos(rls.th_buf[0])
            phi_abs = abs(0.75 * (sum(rls.int_buf) + boundary))
        if phi_abs >= rls.min_phi:
            with torch.no_grad():
                z_nn = agent.sysid(torch.as_tensor(hist).unsqueeze(0)).numpy()[0]
            nn_invL = float(z_nn[0]) if not nn_init else (0.70 * nn_invL + 0.30 * float(z_nn[0]))
            nn_init = True

        if info["failed"]:
            break

    renderer.close()
    return frames


def main():
    ckpt_path = os.path.join(CKPT_DIR, "sysid_sac_checkpoint.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    res_max = float(ckpt.get("res_max", 2.5))

    lqr_base = AnalyticalLQRBase(dt=0.01, a_max=15.0)
    agent = ResidualSacAgent(actor_obs_dim=10, hist_dim=48, param_dim=4, res_max=res_max, device="cpu")
    agent.load(ckpt_path)
    agent.actor.eval()
    agent.sysid.eval()

    f_rod1 = render_episode_frames(agent, lqr_base, "1号短杆 (L=57mm)", L_true=0.057, init_theta=0.18, duration_s=3.0, fps=25)
    gif_rod1 = os.path.join(ASSETS_DIR, "rod1_mujoco_control.gif")
    imageio.mimsave(gif_rod1, f_rod1, fps=25, loop=0)
    print(f"Saved {gif_rod1} ({len(f_rod1)} frames, {os.path.getsize(gif_rod1)//1024} KB)")

    f_rod2 = render_episode_frames(agent, lqr_base, "2号杆 (L=65mm)", L_true=0.065, init_theta=0.18, duration_s=3.0, fps=25)
    gif_rod2 = os.path.join(ASSETS_DIR, "rod2_mujoco_control.gif")
    imageio.mimsave(gif_rod2, f_rod2, fps=25, loop=0)
    preview_path = os.path.join(ASSETS_DIR, "mujoco_preview_rod2.png")
    Image.fromarray(f_rod2[6]).save(preview_path)
    print(f"Saved {gif_rod2} ({len(f_rod2)} frames, {os.path.getsize(gif_rod2)//1024} KB)")

    f_rod4 = render_episode_frames(agent, lqr_base, "4号长杆 (L=110mm)", L_true=0.110, init_theta=-0.18, duration_s=2.6, fps=25)
    all_frames = f_rod1[:65] + f_rod2[:65] + f_rod4
    gif_multi = os.path.join(ASSETS_DIR, "multi_rod_mujoco_demo.gif")
    imageio.mimsave(gif_multi, all_frames, fps=25, loop=0)
    print(f"Saved {gif_multi} ({len(all_frames)} frames, {os.path.getsize(gif_multi)//1024} KB)")


if __name__ == "__main__":
    main()
