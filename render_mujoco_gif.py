"""Render V2 closed-loop IBP-RLS + SAC pendulum control in MuJoCo 3D and export GIFs.

Uses default Integration-by-Parts RLS (IBP-RLS) feeding the 7-D Actor, while
simultaneously displaying excitation-latched Neural SysIdNet on the HUD.
"""

import os
import numpy as np
import torch
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

from env_pendulum import InvertedPendulumEnv
from sac_sysid import RlsSacAgent
from sysid_analytical import IntegralRLSEstimator

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get("RL_OUT_DIR", SCRIPT_DIR)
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
    agent: RlsSacAgent,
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

    env = InvertedPendulumEnv(domain_rand=False, max_steps=int(duration_s / 0.01) + 5, seed=99)
    obs6, hist, _ = env.reset(
        L=L_true, fc=fc, delay_steps=delay_steps, act_gain=1.0,
        init_theta=init_theta, x_ref=0.0,
    )
    rls = IntegralRLSEstimator(dt=env.dt)
    rls.reset(th0=env.prev_thq, thd0=0.0, xd0=0.0)

    font_title = get_font(16)
    font_body = get_font(13)

    n_steps = int(duration_s / env.dt)
    render_stride = max(1, int(round(1.0 / (fps * env.dt))))
    frames = []
    L_rls = 0.075
    nn_invL = 0.0
    nn_init = False

    for k in range(n_steps):
        invL_rls_norm = (rls.beta - (1.0 / 0.075)) / 8.0
        actor_in = np.concatenate([obs6, np.array([invL_rls_norm], dtype=np.float32)])
        with torch.no_grad():
            a = float(agent.actor.act_deterministic(torch.as_tensor(actor_in).unsqueeze(0)).item())
        L_nn = env.decode_L(nn_invL)

        if k % render_stride == 0:
            data.qpos[0] = env.state[0]
            data.qpos[1] = -env.state[2]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()

            img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(img, "RGBA")
            draw.rectangle([10, 10, 395, 118], fill=(15, 23, 42, 200), outline=(96, 165, 250, 220), width=1)
            draw.text((20, 16), f"V2 IBP-RLS + SAC | {rod_label}", fill=(248, 250, 252), font=font_title)
            draw.text(
                (20, 42),
                f"t = {k*env.dt:4.2f} s   theta = {env.state[2]:+6.3f} rad   x = {env.state[0]:+6.3f} m",
                fill=(226, 232, 240),
                font=font_body,
            )
            draw.text(
                (20, 64),
                f"控制加速度 u = {a:+6.2f} m/s^2   初角 {init_theta:+.2f} rad",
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
        L_rls = rls.update(info["th_meas"], info["thd_meas"], info["xd_meas"], u_cmd=a)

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
    ckpt_path = os.path.join(OUT_DIR, "sysid_sac_checkpoint.pt")
    agent = RlsSacAgent(actor_obs_dim=7, hist_dim=48, param_dim=2, a_max=15.0, device="cpu")
    agent.load(ckpt_path)
    agent.actor.eval()
    agent.sysid.eval()

    # 1. Rod 1 (shortest rod L=57mm) dedicated showcase GIF
    f_rod1 = render_episode_frames(agent, "1号短杆 (L=57mm)", L_true=0.057, init_theta=0.18, duration_s=3.0, fps=25)
    gif_rod1 = os.path.join(ASSETS_DIR, "rod1_mujoco_control.gif")
    imageio.mimsave(gif_rod1, f_rod1, fps=25, loop=0)
    print(f"Saved {gif_rod1} ({len(f_rod1)} frames, {os.path.getsize(gif_rod1)//1024} KB)")

    # 2. Rod 2 (L=65mm) primary showcase GIF + preview PNG
    f_rod2 = render_episode_frames(agent, "2号杆 (L=65mm)", L_true=0.065, init_theta=0.18, duration_s=3.0, fps=25)
    gif_rod2 = os.path.join(ASSETS_DIR, "rod2_mujoco_control.gif")
    imageio.mimsave(gif_rod2, f_rod2, fps=25, loop=0)
    Image.fromarray(f_rod2[6]).save(os.path.join(ASSETS_DIR, "mujoco_preview_rod2.png"))
    print(f"Saved {gif_rod2} ({len(f_rod2)} frames, {os.path.getsize(gif_rod2)//1024} KB)")

    # 3. Multi-rod generalization GIF: Rod 1 (57mm) -> Rod 2 (65mm) -> Rod 4 (110mm)
    f_rod4 = render_episode_frames(agent, "4号长杆 (L=110mm)", L_true=0.110, init_theta=-0.18, duration_s=2.6, fps=25)
    all_frames = f_rod1[:65] + f_rod2[:65] + f_rod4
    gif_multi = os.path.join(ASSETS_DIR, "multi_rod_mujoco_demo.gif")
    imageio.mimsave(gif_multi, all_frames, fps=25, loop=0)
    print(f"Saved {gif_multi} ({len(all_frames)} frames, {os.path.getsize(gif_multi)//1024} KB)")


if __name__ == "__main__":
    main()
