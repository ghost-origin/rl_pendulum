# src/sim 仿真、解析辨识与可视化评测模块

## 1. 功能介绍

本目录承载整个项目最底层的单环境物理仿真、在线解析参数辨识、MuJoCo 3D 动图渲染以及三方控制器公平评测脚本，不包含 GPU 训练优化器，便于独立核对物理模型、编码器量化与控制效果。

- [env_pendulum.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/sim/env_pendulum.py)：硬件贴合的单倒立摆 10 ms 仿真环境，内置 5 子步 RK4 积分、1 至 2 步通信延迟队列、库仑摩擦、电机增益失配与 4000 脉冲编码器量化。
- [sysid_analytical.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/sim/sysid_analytical.py)：默认在线解析辨识器 `IntegralRLSEstimator`，通过分部积分消除加速度指令与二阶导数，实现延迟与摩擦无关的亚毫米级 $1/L$ 估计及零激励死区锁存。
- [render_mujoco_gif.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/sim/render_mujoco_gif.py)：使用动态 MJCF 建模在 MuJoCo 中渲染 1 号、2 号与 4 号摆杆闭环控制动画，输出 GIF 与预览图至 `assets/`。
- [compare_controllers.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/sim/compare_controllers.py)：在完全相同的随机种子、标称工况与严苛 20 ms 强摩擦工况下，对比纯解析 Base LQR、纯从零 SAC 与 LQR-ResSAC 并生成对照图与 JSON 指标。

## 2. 模块框图

```mermaid
flowchart LR
    ENV["env_pendulum.py / 10 ms RK4 + 延迟 + 库仑摩擦 + 编码器量化"] --> RLS["sysid_analytical.py / 6 步分部积分 IBP-RLS"]
    RLS --> CMP["compare_controllers.py / 三方同工况头对头评测"]
    RLS --> MUJ["render_mujoco_gif.py / MuJoCo 3D 离屏渲染"]
    ENV --> CMP
    ENV --> MUJ
    CMP --> OUT1["assets/sac/sac_vs_lqr_*.png"]
    MUJ --> OUT2["assets/*_mujoco_control.gif"]
```

## 3. 主函数与入口说明

| 文件 | 主函数或核心类 | 作用与调用方式 |
| --- | --- | --- |
| `env_pendulum.py` | `InvertedPendulumEnv` | 被训练评估与渲染脚本复用，核心方法为 `reset()` 与 `step(action)` |
| `sysid_analytical.py` | `IntegralRLSEstimator` | 实时在线更新杆长估计，核心方法为 `reset()` 与 `update(th, thd, xd)` |
| `render_mujoco_gif.py` | `main()` | 直接执行 `python src/sim/render_mujoco_gif.py`，读取 `checkpoints/lqr_ressac` 渲染三组 GIF |
| `compare_controllers.py` | `main()` | 直接执行 `python src/sim/compare_controllers.py`，输出三方对照图与指标 |

## 4. 代码学习顺序

1. 先阅读 `env_pendulum.py` 中的 `_deriv` 与 `step`，明确状态符号约定、延迟队列顺序与量化差分公式。
2. 再阅读 `sysid_analytical.py` 中的 `update`，对照实验报告中的分部积分公式理解为何 `phi` 不含 $u_{\text{cmd}}$ 且具备延迟不变性。
3. 接着阅读 `compare_controllers.py` 中的 `rollout`，对比纯 Base LQR、7 维纯 SAC 与 10 维 LQR-ResSAC 的单步推理差异。
4. 最后阅读 `render_mujoco_gif.py` 中的 `build_mjcf` 与 `render_episode_frames`，了解如何将真实仿真状态同步到 MuJoCo 3D 视图与仪表板。
