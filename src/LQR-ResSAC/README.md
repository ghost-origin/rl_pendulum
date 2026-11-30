# src/LQR-ResSAC 解析 LQR 基底加残差 SAC 控制模块

## 1. 功能介绍

本目录实现项目的推荐实机部署架构：冻结解析增益调度时滞增广 LQR 底座，再叠加近零初始化的单次前向 10 维残差 SAC 策略，结合 GPU 镜像回放增强，在保留线性控制稳定裕度的同时彻底消除库仑摩擦死区与 20 ms 延迟振荡。

- [lqr_base.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/LQR-ResSAC/lqr_base.py)：针对含 1 步延迟的 5 维增广状态在 80 个杆长网格点上迭代求解离散黎卡提方程，拟合 `5x4` 三次多项式解析增益调度器 `AnalyticalLQRBase`，支持 NumPy 单步与 CUDA 批量 $O(1)$ 推理。
- [ressac_agent.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/LQR-ResSAC/ressac_agent.py)：实现近零初始化 10 维残差策略 `ResidualGaussianActor`、`LayerNorm` 非对称双 Critic 与 `ResidualSacAgent`，内置 Critic 预拟合 `update_critic_only`、延迟 Actor 更新与梯度裁剪。
- [train_ressac.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/LQR-ResSAC/train_ressac.py)：镜像回放增强训练与头对头消融主程序，包含 100 轮均匀残差热身、300 轮 Critic 预拟合、16 组对称早停验证以及纯 Base LQR 与 LQR-ResSAC 同工况对比作图。
- [export_ressac_simulink.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/LQR-ResSAC/export_ressac_simulink.py)：将 `IBP-RLS`、`5x4` LQR 多项式、含 1 步延迟对齐 `prev_a2` 的因果扰动观测器、泄放积分与 10 维残差 Actor 一并打包为 `rl_controller_lqr_ressac.m`，最大数值误差 `2.384e-07`。

## 2. 模块框图

```mermaid
flowchart LR
    RLS["IBP-RLS 在线杆长估计"] --> LQR["lqr_base.py / 5x4 三次多项式增益调度 u_base"]
    RLS --> ACT["ressac_agent.py / 10-64-64-1 残差 Actor delta_u"]
    OBS["因果特征 / 扰动观测 d_hat + 泄放积分 x_int"] --> ACT
    LQR --> ACT
    LQR --> SUM["u_total = clip(u_base + delta_u, -15, 15)"]
    ACT --> SUM
    SUM --> ENV["gpu_infra/vec_env_ressac.py / 64 并行仿真"]
    ENV -.-> MIR["gpu_buffers.py / 原样本 + Z2 镜像样本入池"]
    MIR -.-> CRIT["LayerNorm 非对称双 Critic / actor_delay = 2"]
    CRIT -.-> ACT
    ACT --> EXP["export_ressac_simulink.py / 误差 2.384e-07"]
    EXP --> SLX["src/simulink/Pendulum_LQR_ResSAC/rl_controller_lqr_ressac.m"]
```

## 3. 主函数与入口说明

| 文件 | 主函数或核心类 | 运行命令与主要输出 |
| --- | --- | --- |
| `lqr_base.py` | `solve_delay_lqr_gain`, `AnalyticalLQRBase` | 提供纯 NumPy 与 CUDA 批量冻结底座控制律 `act_numpy` 与 `act_torch` |
| `ressac_agent.py` | `ResidualGaussianActor`, `ResidualSacAgent` | 残差策略与双 Critic 更新逻辑，核心方法为 `update_critic_only` 与 `update_sac` |
| `train_ressac.py` | `main()` | `python src/LQR-ResSAC/train_ressac.py`，输出检查点、`metrics_summary.json` 及 4 张消融图 |
| `export_ressac_simulink.py` | `main()` | `python src/LQR-ResSAC/export_ressac_simulink.py`，导出 `.npz` 与 `rl_controller_lqr_ressac.m` |

## 4. 代码学习顺序

1. 先阅读 `lqr_base.py`，理解 5 维时滞增广状态矩阵构造、黎卡提迭代求解与 `5x4` 多项式拟合方法。
2. 再阅读 `ressac_agent.py`，重点观察输出层近零初始化为何能让第 0 轮安全落于 Base LQR，以及 `actor_delay = 2` 如何避免早期 Critic 外推震荡。
3. 接着阅读 `train_ressac.py` 中的 `run_episode_eval`、`evaluate_head_to_head` 与 `main`，学习镜像回放增强 `add_batch_mirrored`、300 轮 Critic 预拟合及与 Base LQR 的严格同工况消融方式。
4. 最后阅读 `export_ressac_simulink.py`，核对 `prev_a2` 时滞对齐细节与四路输出 `[acc, L_hat, u_base, u_res]` 的完整导出逻辑。
