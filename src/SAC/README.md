# src/SAC 严格纯从零 Soft Actor-Critic 控制模块

## 1. 功能介绍

本目录实现完全不依赖 LQR、PD 或专家教师引导的严格纯从零 SAC 控制器，用来验证无模型强化学习结合在线分部积分辨识 `IBP-RLS` 后，在 1 至 4 号摆杆跨度近两倍条件下的端到端镇定与泛化能力。

- [sac_agent.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/SAC/sac_agent.py)：定义 7 维紧凑 `GaussianActor`、LayerNorm 稳定非对称双评论家 `TwinCritic` 与 `RlsSacAgent`，内置自动熵温度调节、梯度裁剪与 `torch._foreach_lerp_` 软更新。
- [train_sac.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/SAC/train_sac.py)：纯从零 GPU 并行训练主脚本，执行 50 轮随机热身、最高 10,000 轮迭代与 8 组双侧对称评测平台期早停，自动保存最佳检查点至 `checkpoints/sac/` 并输出曲线图至 `assets/sac/`。
- [export_sac_simulink.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/SAC/export_sac_simulink.py)：将训练好的 7 维 Actor 与 `IBP-RLS` 打包为零工具箱 MATLAB Function `rl_controller_pure_sac.m`，并校验与 PyTorch 前向推理最大误差小于 `1e-5`。

## 2. 模块框图

```mermaid
flowchart LR
    ENV["gpu_infra/vec_env_pure_sac.py / 64 并行采样"] --> BUF["gpu_infra/gpu_buffers.py / 50 万显存回放池"]
    BUF --> CRIT["sac_agent.py: TwinCritic / 10-256-256-1 LayerNorm"]
    CRIT --> ACT["sac_agent.py: GaussianActor / 7-64-64-1 tanh"]
    ACT --> ENV
    ACT --> CKPT["checkpoints/sac/sysid_sac_checkpoint.pt"]
    CKPT --> EXP["export_sac_simulink.py / 误差 3.815e-06"]
    EXP --> SLX["src/simulink/Pendulum_PureSAC/rl_controller_pure_sac.m"]
```

## 3. 主函数与入口说明

| 文件 | 主函数或核心类 | 运行命令与主要输出 |
| --- | --- | --- |
| `sac_agent.py` | `GaussianActor`, `TwinCritic`, `RlsSacAgent` | 算法定义模块，核心方法为 `update_sac`、`update_sysid`、`save` 与 `load` |
| `train_sac.py` | `main()` | `python src/SAC/train_sac.py`，输出检查点、`metrics_summary.json` 及 3 张评测图 |
| `export_sac_simulink.py` | `main()` | `python src/SAC/export_sac_simulink.py`，导出 `.npz` 与 `rl_controller_pure_sac.m` |

## 4. 代码学习顺序

1. 先阅读 `sac_agent.py` 中的 `GaussianActor.sample`，理解重参数化采样、双曲正切压缩与雅可比对数概率修正项。
2. 再阅读 `sac_agent.py` 中的 `RlsSacAgent.update_sac`，掌握非对称双 Critic 的目标值构造、延迟软更新与熵温度 `alpha` 自适应律。
3. 接着阅读 `train_sac.py` 中的 `quick_eval` 与 `main`，了解 50 轮随机热身、8 组双侧验证打分与早停收敛判定。
4. 最后阅读 `export_sac_simulink.py`，理解如何将 PyTorch 权重无损转为纯矩阵运算 MATLAB 代码并执行数值一致性断言。
