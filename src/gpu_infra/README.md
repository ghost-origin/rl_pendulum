# src/gpu_infra CUDA 并行训练与显存推理基础设施

## 1. 功能介绍

本目录提供高吞吐全显存 CUDA 训练基础设施，将并行倒立摆仿真、在线 IBP-RLS 辨识、经验回放池与神经网络系统辨识器全部驻留于 GPU 显存中，避免训练循环内频繁的 CPU 与 GPU 数据拷贝。

- [gpu_buffers.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/gpu_infra/gpu_buffers.py)：实现零拷贝环形经验回放池 `GpuReplayBuffer` 与持续激励门控缓冲池 `ExcitedSysIdBuffer`，支持 7 维与 10 维观测的标准写入及 $Z_2$ 平面反射镜像增强写入 `add_batch_mirrored`。
- [sysid_net.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/gpu_infra/sysid_net.py)：实现 `48 -> 128 -> 64 -> 2` 加 `LayerNorm + SiLU` 结构的神经网络辨识对比基准 `SysIdNet`。
- [vec_env_pure_sac.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/gpu_infra/vec_env_pure_sac.py)：面向纯从零 SAC 的 64 并行 GPU 环境 `VecInvertedPendulumGPU`，内置防自杀正底薪二次型奖励、导轨软护栏与批量 GPU IBP-RLS。
- [vec_env_ressac.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/gpu_infra/vec_env_ressac.py)：面向 LQR-ResSAC 的 64 并行 GPU 环境 `VecResidualPendulumGPU`，集成冻结解析 LQR 基底批量推理、因果扰动观测器 `d_hat` 与带泄放小车积分 `x_int`。

## 2. 模块框图

```mermaid
flowchart TB
    subgraph VEC["GPU 64 并行向量化环境"]
        V1["vec_env_pure_sac.py / 7 维观测 + 软护栏奖励"]
        V2["vec_env_ressac.py / 10 维观测 + Base LQR + d_hat + x_int"]
    end

    subgraph MEM["CUDA 显存数据总线"]
        RB["gpu_buffers.py: GpuReplayBuffer / 支持 add_batch 与 add_batch_mirrored"]
        EB["gpu_buffers.py: ExcitedSysIdBuffer / 按 |phi| >= 0.025 过滤高激励帧"]
    end

    SN["sysid_net.py: SysIdNet / 48-128-64-2 LayerNorm + SiLU"]

    V1 --> RB
    V2 --> RB
    V1 --> EB
    V2 --> EB
    EB --> SN
```

## 3. 主函数与入口说明

本目录为底层库模块，不设独立训练主函数，由 `src/SAC/train_sac.py` 与 `src/LQR-ResSAC/train_ressac.py` 直接导入调用：

| 文件 | 核心导出类 | 关键接口 |
| --- | --- | --- |
| `gpu_buffers.py` | `GpuReplayBuffer`, `ExcitedSysIdBuffer` | `add_batch`, `add_batch_mirrored`, `add_masked`, `sample` |
| `sysid_net.py` | `SysIdNet` | `forward(flat_hist)` 输出归一化 `[invL, fc]` |
| `vec_env_pure_sac.py` | `VecInvertedPendulumGPU` | `reset_idx`, `step(action)`, `get_actor_obs`, `get_true_param` |
| `vec_env_ressac.py` | `VecResidualPendulumGPU` | `reset_idx`, `step(res_action)`, `get_actor_obs`, `get_true_param` |

## 4. 代码学习顺序

1. 先阅读 `gpu_buffers.py`，理解显存环形指针覆盖逻辑、镜像掩码 `SYM_MASK_10D` 如何保持偶特征不变而翻转奇特征，以及 `ExcitedSysIdBuffer` 如何过滤稳态零激励样本。
2. 再阅读 `sysid_net.py`，确认 8 步 48 维历史窗口到物理参数的映射结构。
3. 接着对照 `src/sim/env_pendulum.py` 阅读 `vec_env_pure_sac.py`，学习如何把单杆 RK4 与 IBP-RLS 改写为无 Python 循环的 CUDA 批量张量运算。
4. 最后阅读 `vec_env_ressac.py`，重点关注残差叠加接口 `u_total = clip(u_base + u_res)` 以及因果扰动观测 `d_hat` 与泄放积分 `x_int` 的递推时序。
