# src/simulink 硬件在环 Simulink 控制程序迁移模块

## 1. 功能介绍

本目录参考实验室 64 位 Matlab2017a 官方控制程序 `GZ-SL-Pendulum-M2017/Pendulum.slx`，提取并原样迁移了真实硬件接口子系统、10 ms 离散差分求导模块、0.25 rad 安全急停保护及硬件驱动 MEX/DLL 文件，形成两套开箱即用的独立 Simulink 硬件控制工程，同时导出 R2025a 原生版与 R2017a 兼容版 `.slx`，并配套 MATLAB 离线闭环自检脚本：

- `Pendulum_PureSAC/`：纯从零 SAC 硬件在环控制工程，包含原生模型 [Pendulum_PureSAC.slx](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_PureSAC/Pendulum_PureSAC.slx)、R2017a 兼容模型 [Pendulum_PureSAC_R2017a.slx](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_PureSAC/Pendulum_PureSAC_R2017a.slx)、零工具箱控制源码 [rl_controller_pure_sac.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_PureSAC/rl_controller_pure_sac.m) 以及配套 `GZNetMotion.dll` 和 `MEX` 驱动。
- `Pendulum_LQR_ResSAC/`：LQR 加残差 SAC 硬件在环控制工程，包含原生模型 [Pendulum_LQR_ResSAC.slx](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_LQR_ResSAC/Pendulum_LQR_ResSAC.slx)、R2017a 兼容模型 [Pendulum_LQR_ResSAC_R2017a.slx](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_LQR_ResSAC/Pendulum_LQR_ResSAC_R2017a.slx)、零工具箱控制源码 [rl_controller_lqr_ressac.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_LQR_ResSAC/rl_controller_lqr_ressac.m) 以及配套硬件驱动，可同步监测总控制量、LQR 基底与残差分量。
- [build_simulink_models.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/build_simulink_models.m)：一键自动化迁移构建脚本，直接从官方 `Pendulum.slx` 复制 `被控对象` 与 `求导` 子系统，嵌入最新 MATLAB Function 并同步生成 R2017a 兼容版本。
- [verify_simulink_controllers.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/verify_simulink_controllers.m)：无需连接实机的 MATLAB 离线闭环自检脚本，在四根摆杆上直接调用两份导出 `.m` 控制器验证 10 ms 闭环稳摆与辨识精度。

## 2. 模块框图

```mermaid
flowchart LR
    HW["官方迁移子系统: 被控对象 / ReadTwoChannelPulse + 竖直零点 + 0.25 rad 保护 + SetMotorAcc"] --> POS["小车位移 x (m)"]
    HW --> ANG["摆杆角度 theta (rad)"]
    POS --> DX["10 ms 离散求导 / DiscreteZeroPole"]
    ANG --> DTH["10 ms 离散求导 / DiscreteZeroPole"]
    REF["期望位置 x_ref = 0.0"] --> CTRL["嵌入式 MATLAB Function / 纯 SAC 或 LQR-ResSAC"]
    POS --> CTRL
    DX --> CTRL
    ANG --> CTRL
    DTH --> CTRL
    CTRL -->|"acc (m/s^2)"| HW
    CTRL -->|"L_hat / u_base / u_res"| MON["Scope 示波器 + Display 实时监控"]
    CTRL -->|"10 ms 全状态记录"| LOG["To File 自动落盘至 data/SAC 或 data/LQR-ResSAC"]
```

## 3. 数据自动落盘规则

两套 `.slx` 模型均内置 `PreLoadFcn` 与 `InitFcn` 自动目录校验，并包含两路 `To File` 记录器，运行控制时自动写入对应子目录，详见 [data/README.md](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/data/README.md)：

- **纯 SAC 模型**写入 `rl_pendulum_demo/data/SAC/`：原始脉冲 `ExperimentalData_PureSAC.mat` 与全状态物理量 `ControlLog_PureSAC.mat`。
- **LQR-ResSAC 模型**写入 `rl_pendulum_demo/data/LQR-ResSAC/`：原始脉冲 `ExperimentalData_LQR_ResSAC.mat` 与含底座残差分解的全状态 `ControlLog_LQR_ResSAC.mat`。
- 离线自检脚本 `verify_simulink_controllers.m` 同样将四杆 `.mat` 与 `.csv` 轨迹分别存入 `data/SAC/` 与 `data/LQR-ResSAC/`。

## 4. 主函数与入口说明

| 文件 | 入口函数或模型 | 使用方式 |
| --- | --- | --- |
| `Pendulum_PureSAC/Pendulum_PureSAC.slx` | Simulink 顶层模型 | 在 MATLAB 中进入 `Pendulum_PureSAC` 目录打开并运行实时控制 |
| `Pendulum_LQR_ResSAC/Pendulum_LQR_ResSAC.slx` | Simulink 顶层模型 | 在 MATLAB 中进入 `Pendulum_LQR_ResSAC` 目录打开并运行实时控制 |
| `build_simulink_models.m` | 脚本入口 | 重新训练权重后在 MATLAB 执行即可一键重建两套 `.slx` |
| `verify_simulink_controllers.m` | 脚本入口 | 离线验证两套 MATLAB Function 控制器在 1 至 4 号杆上的闭环性能 |

## 5. 代码学习顺序

1. 先核对 `rl_controller_pure_sac.m` 与 `rl_controller_lqr_ressac.m` 的接口签名、持久变量 `persistent` 初始化及 10 ms 离散更新节拍。
2. 再阅读 `build_simulink_models.m`，理解官方 `Pendulum.slx` 中实验 6 的符号约定为何与本项目完全一致，以及 `被控对象` 与 `求导` 模块是如何无损迁移的。
3. 接着运行 `verify_simulink_controllers.m`，离线确认 MATLAB 执行环境下的稳摆曲线与 IBP-RLS 误差指标。
4. 上机实测时先将 `Pendulum_LQR_ResSAC` 或 `Pendulum_PureSAC` 设为 MATLAB 当前工作目录，确认 `GZNetMotion.dll` 与 `.mexw64` 驱动位于同目录后启动，再人工将摆杆扶入 `0.25 rad` 保护区接管控制。
