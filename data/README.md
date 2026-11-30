# data 实验与控制采集数据目录

本目录用于集中保存 Simulink 硬件在环实时控制及 MATLAB 离线闭环自检采集的数据，按控制架构严格分拆为两个独立子目录，避免不同控制律数据互相覆盖：

```text
data/
├── README.md
├── SAC/                                     # 纯从零 SAC 控制采集数据
│   ├── ExperimentalData_PureSAC.mat         # 实机运行生成：官方兼容原始脉冲矩阵 response
│   ├── ControlLog_PureSAC.mat               # 实机运行生成：物理状态与辨识矩阵 sac_log
│   ├── offline_verify_pure_sac.mat          # MATLAB 离线四杆自检完整轨迹结构体
│   └── offline_pure_sac_rod*_nom.csv        # 离线四杆 CSV 轨迹，便于 Excel 或 Python 绘图
└── LQR-ResSAC/                              # 解析 LQR 加残差 SAC 控制采集数据
    ├── ExperimentalData_LQR_ResSAC.mat      # 实机运行生成：官方兼容原始脉冲矩阵 response
    ├── ControlLog_LQR_ResSAC.mat            # 实机运行生成：物理状态与残差分解矩阵 ressac_log
    ├── offline_verify_lqr_ressac.mat        # MATLAB 离线四杆标称与严苛轨迹结构体
    └── offline_lqr_ressac_rod*_*.csv        # 离线四杆标称与严苛 CSV 轨迹
```

## 数据矩阵字段说明

1. **官方兼容原始脉冲日志 `ExperimentalData_*.mat`**：变量名 `response`，与实验台自带脚本 `绘制实验数据曲线代码.txt` 完全兼容，行序为 `[time; cart_pulse; rod_pulse]`。
2. **纯从零 SAC 全状态控制日志 `ControlLog_PureSAC.mat`**：变量名 `sac_log`，每列对应一个 10 ms 控制步，行序依次为 `[t; x; xd; theta; thetad; acc; L_hat]`，单位分别为 `s, m, m/s, rad, rad/s, m/s^2, m`。
3. **LQR-ResSAC 全状态与残差分解日志 `ControlLog_LQR_ResSAC.mat`**：变量名 `ressac_log`，每列对应一个 10 ms 控制步，行序依次为 `[t; x; xd; theta; thetad; acc; L_hat; u_base; u_res]`，便于直接绘制底座控制量与 SAC 残差补偿量对比曲线。
