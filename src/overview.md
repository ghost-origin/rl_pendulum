# 工作区总览 Overview

本工作区围绕前海格致便携型直线一级倒立摆 1 至 4 号摆杆开展**在线参数辨识、纯从零 SAC 强化学习、LQR 残差强化学习与 Simulink 硬件在环迁移**全流程开发。项目所有源码按功能解耦归档于 `src/` 目录，训练权重与评测结果集中存放于 `checkpoints/`，图表与 MuJoCo 动图统一存放于 `assets/`。

## 1. 目录结构与功能划分

```text
rl_pendulum_demo/
├── RL_倒立摆控制与参数辨识实验报告.md          # LQR-ResSAC 主实验报告与双分支横向总评
├── RL_纯SAC倒立摆控制与参数辨识实验报告.md      # 纯从零 SAC 独立实验报告与三方对照
├── assets/                                    # 全部 PNG 图表与 MuJoCo 3D 动图
│   └── sac/                                   # 纯 SAC 专属图表、动图与 LQR 三方对比图
├── checkpoints/                               # 冻结检查点、指标 JSON 与 NumPy 权重归档
│   ├── sac/
│   └── lqr_ressac/
├── data/                                      # 控制运行采集数据，按算法独立分目录存储
│   ├── SAC/                                   # 纯 SAC 实机日志与离线自检 .mat / .csv 数据
│   └── LQR-ResSAC/                            # LQR-ResSAC 实机日志、残差分解与离线自检数据
└── src/
    ├── overview.md                            # 本文档：工作区总体架构与学习导航
    ├── sim/                                   # 单杆仿真、分部积分 IBP-RLS、MuJoCo 渲染与三方对比
    ├── gpu_infra/                             # CUDA 并行仿真环境、GPU 回放池与激励门控 SysIdNet
    ├── SAC/                                   # 严格纯从零 7 维 SAC 算法、训练与 Simulink 导出
    ├── LQR-ResSAC/                            # 解析时滞增广 LQR 基底、镜像增强残差 SAC、训练与导出
    └── simulink/                              # 迁移自官方 Matlab2017a 控制程序的两套 .slx 工程
```

## 2. 系统总体架构框图

```mermaid
flowchart LR
    subgraph SIM["src/sim 单杆仿真与辨识基础"]
        ENV["env_pendulum.py / 10 ms RK4 非线性动力学"]
        RLS["sysid_analytical.py / 分部积分 IBP-RLS"]
        MUJ["render_mujoco_gif.py + compare_controllers.py"]
    end

    subgraph GPU["src/gpu_infra GPU 并行训练底座"]
        VSAC["vec_env_pure_sac.py / 64 并行纯 SAC 环境"]
        VRES["vec_env_ressac.py / 64 并行残差环境"]
        BUF["gpu_buffers.py + sysid_net.py / 显存回放池与辨识网络"]
    end

    subgraph PURE["src/SAC 纯从零强化学习"]
        SA["sac_agent.py + train_sac.py"]
        SE["export_sac_simulink.py"]
    end

    subgraph RES["src/LQR-ResSAC 物理基底加残差强化学习"]
        LB["lqr_base.py / 5x4 三次多项式时滞 LQR"]
        RA["ressac_agent.py + train_ressac.py"]
        RE["export_ressac_simulink.py"]
    end

    subgraph SLX["src/simulink 硬件在环 Simulink 迁移"]
        S1["Pendulum_PureSAC.slx / 纯 SAC 硬件控制模型"]
        S2["Pendulum_LQR_ResSAC.slx / 残差 SAC 硬件控制模型"]
    end

    SIM --> GPU
    GPU --> PURE
    GPU --> RES
    LB --> VRES
    SA --> SE --> S1
    RA --> RE --> S2
    SA --> MUJ
    RA --> MUJ
```

## 3. 推荐全局代码学习顺序

按从底层物理建模到上层控制迁移的顺序阅读，各子目录内均附有详细 `README.md` 导航：

1. 先读 [sim/README.md](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/sim/README.md)，掌握倒立摆非线性方程、编码器量化差分与无偏分部积分 `IBP-RLS`。
2. 再读 [gpu_infra/README.md](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/gpu_infra/README.md)，理解 64 并行张量步进、显存环形回放池、$Z_2$ 镜像增强与持续激励门控 `SysIdNet`。
3. 接着读 [SAC/README.md](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/SAC/README.md)，学习严格纯从零 7 维 SAC 的网络结构、软护栏奖励与早停训练流程。
4. 随后读 [LQR-ResSAC/README.md](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/LQR-ResSAC/README.md)，理解冻结解析时滞 LQR 基底、因果扰动观测与镜像增强残差学习如何大幅压低库仑摩擦稳态静差。
5. 最后读 [simulink/README.md](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/README.md)，了解如何从官方 Matlab2017a 控制程序迁移硬件接口并在实机或仿真中验证两套 `.slx` 控制器。

## 4. 常用运行命令速查

所有命令均在 `rl_pendulum_demo` 目录下使用 `E:\anaconda\envs\pytorch2.4.0\python.exe` 执行：

- 运行纯从零 SAC 完整训练：`python src/SAC/train_sac.py`
- 运行 LQR-ResSAC 完整训练：`python src/LQR-ResSAC/train_ressac.py`
- 导出两套零工具箱 MATLAB Function：`python src/SAC/export_sac_simulink.py` 与 `python src/LQR-ResSAC/export_ressac_simulink.py`
- 渲染 MuJoCo 3D 控制动图：`python src/sim/render_mujoco_gif.py`
- 生成纯解析 LQR、纯 SAC 与 LQR-ResSAC 三方对比图：`python src/sim/compare_controllers.py`
