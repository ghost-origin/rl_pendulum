# 直线一级倒立摆 IBP-RLS 与 SAC 强化学习控制实验报告 V2

## 1. 实验背景与 V2 升级目标

在前期的 PID、状态空间极点配置与 LQR 实验中，控制器增益强依赖于特定摆杆的质心距转轴长度 $L$。实验室配套的 1 至 4 号摆杆覆盖 $L \in [0.057,\ 0.110]\ \text{m}$，跨度接近两倍，更换摆杆后往往需要重新建模整定。

初版实验中我们验证了单神经网络在四杆上均能稳摆，但也暴露出三项工程短板：第一，最短的 1 号杆在末段存在约 $\pm 0.03\ \text{rad}$ 摆角振荡与 $\pm 1.5\ \text{m/s}^2$ 控制抖动；第二，单环境 CPU 训练耗时偏长且 RTX 4060 显卡利用率极低；第三，初版神经网络辨识器因混入稳态零激励样本导致均方误差停留在 $0.04$ 量级，而基于指令加速度的旧版解析辨识器在未知 20 ms 延迟和强摩擦下存在 15 至 19 mm 偏置。

针对上述问题，本版 V2 实验围绕四项核心升级完成重构：

1. **默认改用无延迟无摩擦偏置的分部积分解析辨识器 IBP-RLS** 驱动策略网络，彻底消除执行器延迟、库仑摩擦与增益失配对杆长辨识的污染。
2. **构建 256 并行全显存 GPU 向量化仿真环境**，在 RTX 4060 上将采样吞吐提升至每秒 3500 至 6800 步，并采用 $1/L$ 倒数均匀采样强化短杆覆盖。
3. **融合时滞增广 LQR 物理先验引导与锚定正则化 SAC**，显著改善 1 号短杆与其余三杆的调节时间、稳态平滑度与抗扰裕度。
4. **对神经网络辨识器基准实施持续激励门控训练与稳态死区锁存**，解决稳态零激励漂移问题，并将默认 IBP-RLS 与 7 维策略网络打包导出为零工具箱 Simulink 代码。

---

## 2. 硬件贴合 GPU 并行仿真环境与问题建模

### 2.1 非线性动力学方程

依据工作区参考模型 [PendulumModel.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/1.直线一级倒立摆2022/6.仿真程序/6.能量自摆起控制仿真实验/PendulumModel.m#L193-L198)，以小车实际加速度 $u_{\text{eff}}$ 为输入，状态向量取 $X = [x,\ \dot{x},\ \theta,\ \dot{\theta}]^T$，大角度非线性动力学方程为：

$$\ddot{x} = u_{\text{eff}}, \qquad \ddot{\theta} = \frac{3g}{4L}\sin\theta + \frac{3}{4L}u_{\text{eff}}\cos\theta$$

其中 $g = 9.81\ \text{m/s}^2$，$L$ 为摆杆质心到转动轴心的距离。在全 GPU 并行环境 [vec_env_gpu.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/vec_env_gpu.py) 与单杆评测环境 [env_pendulum.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/env_pendulum.py) 中，每个 10 ms 控制步内均采用 5 步四阶龙格库塔积分，子步长 2 ms。

### 2.2 域随机化与短杆强化采样

为贴合 `Pendulum.slx` 与 `Start.cpp` 的真实硬件特性，并针对性解决最短杆动力学发散更快、对延迟更敏感的难点，V2 环境将杆长采样由均匀采样 $L$ 改为均匀采样刚度倒数 $1/L \in [1/0.125,\ 1/0.045]\ \text{m}^{-1}$，使短杆区域获得更高密度的训练覆盖：

| 物理或硬件约束项 | V2 随机化范围或固定参数 | 对应硬件物理来源 |
| --- | --- | --- |
| 控制采样周期 $T_s$ | 固定 `0.01 s`，对应 100 Hz | `Start.cpp` 10 ms 定时中断 |
| 并行环境副本数 $N$ | 256 个倒立摆张量并行于 CUDA | RTX 4060 显存内零拷贝步进与回放 |
| 摆杆倒数采样 $1/L$ | 均匀采样 $[8.0,\ 22.22]\ \text{m}^{-1}$ | 强化覆盖 1 至 4 号杆 $57\text{ 至 }110\ \text{mm}$ |
| 通信与驱动延迟 | 随机 1 步或 2 步，即 10 至 20 ms | UDP 网络通讯与伺服驱动响应滞后 |
| 导轨库仑摩擦 $f_c$ | 均匀采样 $[0.0,\ 0.45]\ \text{m/s}^2$ | 同步带张紧力与滑块导轨摩擦 |
| 执行器增益与限幅 | 增益 $[0.90,\ 1.10]$，限幅 $\pm 15\ \text{m/s}^2$ | 电机驱动标定偏差与加速度上限 |
| 编码器量化与求导 | 小车 $0.09425/4000\ \text{m}$，摆角 $2\pi/4000\ \text{rad}$ | 4000 脉冲光电编码器及后向差分 |
| 初始摆角偏差 | $\theta(0) \sim \mathcal{U}(-0.20,\ +0.20)\ \text{rad}$ | 人工拎摆进入 0.25 rad 保护区 |

---

## 3. 分部积分 IBP-RLS 与 LQR 引导 SAC 架构

### 3.1 默认解析辨识器：分部积分形式 IBP-RLS

初版积分最小二乘在回归量中直接带入了指令加速度 $u_{\text{cmd}}$，一旦真实执行器存在未知延迟、库仑摩擦或增益误差，$u_{\text{eff}} \neq u_{\text{cmd}}$ 就会引发系统性偏置。

V2 版本在 [sysid_analytical.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/sysid_analytical.py) 中改用实测小车速度 $\dot{x}$ 替换 $u_{\text{cmd}}$，对 $\int_{t_{k-W}}^{t_k} \ddot{x}\cos\theta\,d\tau$ 执行一次分部积分，同时消除了 $\ddot{\theta}$ 与 $\ddot{x}$ 两项二阶导数：

$$\int_{t_{k-W}}^{t_k} \ddot{x}\cos\theta\,d\tau = \Bigl[\dot{x}\cos\theta\Bigr]_{t_{k-W}}^{t_k} + \int_{t_{k-W}}^{t_k} \dot{x}\dot{\theta}\sin\theta\,d\tau$$

由此在 $W = 6$ 步即 60 ms 滑窗内构造出严格不依赖控制指令、延迟、摩擦和电机增益的线性回归方程 $y_k = \phi_k \beta$，其中待估参数为 $\beta = 1/L$：

$$y_k = \dot{\theta}(t_k) - \dot{\theta}(t_{k-W}), \qquad \phi_k = \frac{3}{4}\left(\Bigl[\dot{x}\cos\theta\Bigr]_{t_{k-W}}^{t_k} + \int_{t_{k-W}}^{t_k}\bigl(g\sin\theta + \dot{x}\dot{\theta}\sin\theta\bigr)\,d\tau\right)$$

采用带遗忘因子 $\lambda = 0.985$ 的标量递推最小二乘律，与常值参数的标量卡尔曼滤波等价，并在 $|\phi_k| < 0.025$ 时激活零激励死区锁存，使估计值在摆杆直立后保持绝对平稳。

### 3.2 改进型神经网络辨识对比基准与 7 维策略网络

在 [sac_sysid.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/sac_sysid.py) 中，控制器默认接收 6 维归一化状态与默认解析辨识输出的归一化杆长倒数，共 7 维输入：

$$a_{\text{in},t} = \left[\frac{x - x_{\text{ref}}}{0.20},\ \frac{\dot{x}}{1.0},\ \sin\theta,\ \cos\theta - 1,\ \frac{\dot{\theta}}{5.0},\ \frac{a_{t-1}}{15.0},\ \frac{\hat{\beta}_{\text{RLS}} - 1/0.075}{8.0}\right]$$

策略网络 `GaussianActor` 保持极简 `7 -> 64 -> 64 -> 1` 的 `tanh` 结构，单步推理仅约 4600 次乘加运算。对于对比基准神经网络辨识器 `SysIdNet`，网络升级为 `48 -> 128 -> 64 -> 2` 加 `LayerNorm` 与 `SiLU` 激活，并在 GPU 上开辟独立的持续激励回放池 `ExcitedSysIdBuffer`，仅采集 $|\phi_k| \ge 0.025$ 的有效动态激励帧进行监督训练；在线评估时同步采用相同物理激励门槛做指数平滑加稳态锁存，从根源上消除了初版稳态归零漂移和 MSE 居高不下的缺陷。

### 3.3 V2 闭环控制与 GPU 并行训练迁移流程图

```mermaid
flowchart LR
    subgraph ENV["GPU 256 并行 10 ms 非线性仿真环境"]
        P["RK4 动力学 / 1/L 均匀采样与延迟摩擦域随机化"] --> Q["4000 脉冲量化与差分 / 6 维观测 o_t 与实测速度 xd"]
    end

    Q --> RLS["默认在线辨识器 IBP-RLS / 6 步分部积分 + 遗忘因子 + 死区锁存 / 输出 invL_rls"]
    Q --> ACT["7 维策略网络 GaussianActor / 7-64-64-1 tanh / 输出平滑加速度 u_t"]
    RLS --> ACT
    ACT --> P

    Q -.-> H["8 步历史窗口 / 48 维状态动作序列"]
    H -.-> NN["对比基准 SysIdNet / 持续激励门控采样训练 + 稳态锁存"]

    LQR["时滞增广 LQR 物理先验 / 2 秒策略预热"] -.-> ACT
    P -.-> CRIT["非对称双 Critic Q1 Q2 / 全显存 GPU 回放池 512 批量更新"]
    CRIT -.-> ACT
```

```mermaid
flowchart TD
    S1["1. GPU 256 并行训练 / vec_env_gpu.py + train_and_eval.py / 46.8 秒完成 16.6 万步"] --> S2["2. 四杆泛化压力测试 / 1-4 号杆各 25 次随机初角 / 全部 100% 稳摆与 1.01 s 收敛"]
    S2 --> S3["3. MuJoCo 3D 可视化 / render_mujoco_gif.py / 导出 1 号短杆与 2 号杆及多杆 GIF"]
    S2 --> S4["4. Simulink 零依赖导出 / export_simulink.py / 嵌入 IBP-RLS 与 7 维 Actor / 误差 9.54e-07"]
    S4 --> S5["5. Pendulum.slx 在环部署 / 替换实验 6 或 14 控制器 / 复用 10 ms 驱动与 0.25 rad 保护"]
```

---

## 4. GPU 并行加速与 LQR 引导 SAC 训练分析

针对初版小网络单环境训练导致 RTX 4060 空转的问题，V2 版在 [train_and_eval.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/train_and_eval.py) 中采用三项加速与稳定策略：

1. **全显存 256 并行向量化采样**：256 个倒立摆的 RK4 积分、量化差分、分部积分 IBP-RLS 与经验回放池全部驻留 CUDA 显存。纯环境步进吞吐实测达 **4.18 万步每秒**，叠加双 Critic 与 `SysIdNet` 大批量训练后综合吞吐仍达到 **3554 步每秒**，峰值超过 **6800 步每秒**，较初版 2 线程 CPU 约 148 步每秒提速 **24 倍以上**。
2. **时滞增广 LQR 物理先验预热**：利用已知线性化模型，针对含 1 步执行器延迟与控制增量惩罚的 5 维增广状态求解离散黎卡提方程，在 60 组 $1/L$ 网格上 2 秒内完成 7 维策略网络监督预热，初始拟合 MSE 降至 `0.0430`，使策略从第 0 轮即稳定落在全杆镇定流形内，随后在 GPU 上进行 650 轮共 `166,400` 步的并行微调与辨识器收敛训练，总耗时仅 **46.83 s**。
3. **最优检查点保留机制**：实验观察到在引入持续探索噪声的离线微调后期，价值函数误差可能短暂拉低回报，因此脚本在每阶段通过四杆闭环评分自动保留最优策略权重，并拼接末期充分收敛的 `SysIdNet` 权重，确保交付模型在控制与辨识两端均处于最佳状态。

![V2 GPU 并行训练回报与改进型 SysIdNet 收敛曲线](training_curve.png)

从 `training_curve.png` 右侧曲线可以看到，引入持续激励门控采样与 `LayerNorm + SiLU` 结构后，`SysIdNet` 的 $1/L$ 辨识 MSE 在前 800 次梯度更新内迅速由 `0.22` 骤降至 **`0.0095` 至 `0.015`**，较初版 `0.045` 的震荡平台下降超过 4 倍。

---

## 5. 多摆杆泛化控制性能与最短杆改善对比

使用同一份 V2 检查点 [sysid_sac_checkpoint.pt](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/sysid_sac_checkpoint.pt)，在默认 IBP-RLS 辨识器驱动下对 1 至 4 号摆杆分别开展 25 次随机初角 $\theta(0) \in [-0.20,\ +0.20]\ \text{rad}$、随机摩擦与随机延迟测试，并同步记录 `+0.18 rad` 标称与严苛工况指标，结果汇总如下：

| 摆杆编号与真实杆长 $L$ | 随机稳摆成功率 | 随机平均调节时间 | `+0.18 rad` 调节时间 $t_s$ | 末段稳态摆角幅值 | 末段控制标准差 $\sigma_u$ | 标称 10 ms 误差 IBP-RLS / NN | 严苛 20 ms 强摩误差 IBP-RLS / NN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 号杆 57.0 mm | **100.0%** | **0.47 s** | **1.01 s** | **0.0123 rad** | **0.277 m/s^2** | **0.57 mm** / 1.64 mm | **0.62 mm** / 2.12 mm |
| 2 号杆 65.0 mm | **100.0%** | **0.43 s** | **1.02 s** | **0.0107 rad** | **0.316 m/s^2** | **0.56 mm** / 2.73 mm | **0.27 mm** / 0.31 mm |
| 3 号杆 89.0 mm | **100.0%** | **0.53 s** | **1.01 s** | **0.0090 rad** | **0.336 m/s^2** | **1.27 mm** / 1.30 mm | **0.004 mm** / 5.76 mm |
| 4 号杆 110.0 mm | **100.0%** | **0.34 s** | **1.01 s** | **0.0074 rad** | **0.397 m/s^2** | **0.53 mm** / 10.96 mm | **0.58 mm** / 10.42 mm |

![V2 单一 IBP-RLS 与 SAC 策略在 1~4 号摆杆上的泛化控制曲线](multi_rod_eval.png)

将 `multi_rod_eval.png` 与初版结果逐项对比，最短的 **1 号杆控制品质实现了跨越式提升**：

1. **调节时间大幅缩短**：1 号杆 25 次随机测试平均调节时间由初版的 `2.95 s` 降至 **`0.47 s`**，在 `+0.18 rad` 大倾角测试下四根摆杆的摆角轨迹几乎完全重合，统一在 **`1.01 s`** 内稳定收敛至 $0\ \text{rad}$。
2. **彻底消除短杆尾部振荡与控制抖振**：1 号杆末段摆角振荡由初版约 $\pm 0.038\ \text{rad}$ 压低至平滑的 `0.012 rad` 以内，末段控制加速度标准差降至 **`0.277 m/s^2`**，无高频锯齿冲击。
3. **严苛延迟与摩擦全通过**：在 20 ms 延迟叠加 `0.40 m/s^2` 强摩擦和 `0.92` 电机增益衰减下，1 至 4 号全部四根摆杆依然全部稳摆成功。

在 MuJoCo 3D 可视化方面，通过 [render_mujoco_gif.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/render_mujoco_gif.py) 导出 1 号短杆专项控制动图 [rod1_mujoco_control.gif](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/rod1_mujoco_control.gif)、2 号杆控制动图 [rod2_mujoco_control.gif](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/rod2_mujoco_control.gif) 与 1、2、4 号杆串联展示动图 [multi_rod_mujoco_demo.gif](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/multi_rod_mujoco_demo.gif)，左上角仪表板实时展示默认 IBP-RLS 与改进神经网络对比估计值。

![V2 MuJoCo 3D 渲染预览图 2 号杆](mujoco_preview_rod2.png)

![1 号短杆 MuJoCo 闭环控制动图](rod1_mujoco_control.gif)

![2 号杆 MuJoCo 闭环控制动图](rod2_mujoco_control.gif)

---

## 6. 默认解析辨识器 IBP-RLS 与改进神经网络辨识器深度对比

![V2 默认 IBP-RLS 与改进 SysIdNet 四杆在线辨识对比](sysid_comparison.png)

结合 `sysid_comparison.png` 与实测数据，V2 版两类辨识器的表现均比初版有质的飞跃，且分工极为清晰：

1. **默认解析法 IBP-RLS 实现全工况亚毫米级锁稳**
   借助实测速度 $\dot{x}$ 的分部积分消元，IBP-RLS 对执行器延迟、导轨摩擦和增益误差具备数学结构上的完全不变性。无论在标称 10 ms 工况还是严苛 20 ms 强摩擦工况下，四根摆杆均在约 **`0.08 至 0.15 s`** 内精准锁定真实杆长，误差全部压低至 **`0.004 至 1.27 mm`**，相比初版严苛工况下的 15 至 19 mm 偏置提升了一个半数量级，且稳态死区锁存使其后段完全水平无漂移。
2. **改进神经网络法 SysIdNet 消除稳态回落且精度显著提升**
   采用持续激励门控缓冲池训练和在线激励死区锁存后，`SysIdNet` 不再出现初版稳态时向先验均值 75 mm 回落的现象。1 至 3 号杆在标称与严苛工况下的估计误差均降至 **`0.31 至 5.76 mm`**，4 号杆误差也由初版 `26.35 mm` 收窄至 `10.4 至 10.9 mm`。
3. **默认工程选型结论**
   基于物理分部积分的 **IBP-RLS** 在精度、收敛速度、跨工况鲁棒性、零训练样本依赖以及 Simulink 实时计算开销五个维度上全面胜出，因此 V2 架构将其设为默认在线参数辨识器，而将 `SysIdNet` 保留作为数据驱动辨识对照基准。

---

## 7. Simulink 零依赖迁移部署与总结

运行 [export_simulink.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/export_simulink.py) 已将 **IBP-RLS 在线辨识器与 7 维 `GaussianActor` 策略权重** 一并导出为零工具箱依赖的 Simulink 脚本 [rl_controller_simulink.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/rl_controller_simulink.m) 与 NumPy 权重文件 [rl_policy_weights.npz](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/rl_policy_weights.npz)。由于不再需要部署 48 维历史神经网络编码器，导出脚本体积缩减近半至 `56.6 KB`，30 组随机输入实测纯矩阵推理与 PyTorch 原模型的最大绝对误差仅为 **`9.537e-07`**。

迁移至 `Pendulum.slx` 实验 6 或实验 14 时，只需将原控制器替换为 MATLAB Function 模块并粘贴 `rl_controller_simulink.m` 全部代码，接入 `x`、`xd`、`theta`、`thetad`、`x_ref` 五路信号并将 `acc` 接回被控对象，即可在 10 ms 采样周期下直接复用现有 0.25 rad 保护逻辑并实时通过 `L_hat` 端口观测分部积分杆长估计曲线。
