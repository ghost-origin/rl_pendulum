# 直线一级倒立摆纯从零 IBP-RLS 与 SAC 控制实验报告

## 1. 实验背景与分支架构说明

在前期的 PID、状态空间极点配置与 LQR 实验中，控制器增益均强依赖于摆杆质心距转轴长度 $L$。实验室配套的 1 至 4 号摆杆覆盖 $L \in [0.057,\ 0.110]\ \text{m}$，跨度接近两倍。本实验旨在前海格致便携型直线一级倒立摆平台上，探索**默认解析在线参数辨识加 Soft Actor-Critic 深度强化学习**，实现单一轻量神经网络自适应多根摆杆。

为保证实验实证严谨透明，本目录已建立独立 Git 仓库并按技术路线严格分轨管理：

1. **`sac` 分支**：即本报告对应的主线版本，采用 **100% 纯随机权重初始化、零 LQR 预热、零 PD 教师引导** 的严格从零强化学习实现，彻底杜绝先验策略蒸馏混入纯强化学习结论。
2. **`LQR-ResSAC` 分支**：归档保存了时滞增广 LQR 物理引导预热基线，供后续开展“已知物理基底加小幅 SAC 残差补偿”研究直接迁移使用。

本版在 V1 基础上沉淀并整合了六项经实证验证有效的升级：默认改用分部积分解析辨识器 **IBP-RLS**、全显存 GPU 向量化并行环境、几何对数均匀杆长采样、持续激励门控版 `SysIdNet`、归一化标准 SAC 动作空间与 LayerNorm 稳定双评论家，以及全部图片和动图统一收归 `assets/` 目录管理。

---

## 2. 硬件贴合 GPU 并行仿真环境与奖励设计

### 2.1 非线性动力学方程

依据参考模型 [PendulumModel.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/1.直线一级倒立摆2022/6.仿真程序/6.能量自摆起控制仿真实验/PendulumModel.m#L193-L198)，以小车实际加速度 $u_{\text{eff}}$ 为输入，状态向量取 $X = [x,\ \dot{x},\ \theta,\ \dot{\theta}]^T$，大角度非线性动力学方程为：

$$\ddot{x} = u_{\text{eff}}, \qquad \ddot{\theta} = \frac{3g}{4L}\sin\theta + \frac{3}{4L}u_{\text{eff}}\cos\theta$$

在全 GPU 并行环境 [vec_env_gpu.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/vec_env_gpu.py) 与单杆评测环境 [env_pendulum.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/env_pendulum.py) 中，每个 10 ms 控制步内执行 5 步四阶龙格库塔积分，子步长 2 ms。

### 2.2 域随机化与均衡对数杆长采样

| 物理或硬件约束项 | 训练随机化范围或固定参数 | 对应硬件物理来源 |
| --- | --- | --- |
| 控制采样周期 $T_s$ | 固定 `0.01 s`，对应 100 Hz | `Start.cpp` 10 ms 定时中断 |
| 并行环境副本数 $N$ | 64 个倒立摆张量并行于 CUDA | RTX 4060 显存零拷贝步进与回放 |
| 摆杆长度 $L$ 采样 | 几何对数均匀采样 $[0.050,\ 0.120]\ \text{m}$ | 1 至 4 号杆各自获得约 25% 均衡覆盖 |
| 通信与驱动延迟 | 随机 1 步或 2 步，对应 10 至 20 ms | UDP 网络通讯与伺服驱动滞后 |
| 导轨库仑摩擦 $f_c$ | 均匀采样 $[0.0,\ 0.45]\ \text{m/s}^2$ | 同步带张紧力与滑块导轨摩擦 |
| 执行器增益与限幅 | 增益 $[0.90,\ 1.10]$，限幅 $\pm 15\ \text{m/s}^2$ | 电机驱动器标定偏差与加速度上限 |
| 编码器量化与求导 | 小车 $0.09425/4000\ \text{m}$，摆角 $2\pi/4000\ \text{rad}$ | 4000 脉冲光电编码器及后向差分 |
| 初始摆角偏差 | $\theta(0) \sim \mathcal{U}(-0.20,\ +0.20)\ \text{rad}$ | 人工拎摆进入 0.25 rad 保护区 |

### 2.3 防自杀正底薪二次型奖励函数与软限位护栏

结合多轮奖励探索结论，单步奖励保持正存活底薪以杜绝抢救瞬态负回报引起的早倒自杀偏置，维持摆角对位移约 `1.54 : 1` 主导比例以避免倒立摆右半平面零点诱发耦合极限环，并较初版显著加大双速度阻尼抑制最短 1 号杆尾部抖动。为帮助 3、4 号长杆在大初角下提前主动刹车，在 $|x_t| > 0.14\ \text{m}$ 区域引入光滑导轨软护栏惩罚，该项在中心区 $|x_t| \le 0.14\ \text{m}$ 内恒为零，不影响稳态居中精度：

$$c_t = 10.0\,\theta_t^2 + 0.22\,\dot{\theta}_t^2 + 6.5\,(x_t - x_{\text{ref}})^2 + 0.28\,\dot{x}_t^2 + 0.004\,a_t^2 + 0.025\,(a_t - a_{t-1})^2 + 80.0\,\max\bigl(|x_t| - 0.14,\ 0\bigr)^2$$

$$r_t = 1.5 - \operatorname{clip}(c_t,\ 0.0,\ 1.4)$$

当 $|\theta_t| > 0.45\ \text{rad}$ 或 $|x_t| > 0.22\ \text{m}$ 时判定失稳终止并追加 `-15.0` 惩罚。

---

## 3. 默认解析辨识器 IBP-RLS 与纯从零 SAC 架构

### 3.1 默认解析法：无延迟无摩擦偏置的分部积分 IBP-RLS

在 [sysid_analytical.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/sysid_analytical.py) 中，以实测小车速度 $\dot{x}$ 替代指令加速度 $u_{\text{cmd}}$，对 $\int_{t_{k-W}}^{t_k} \ddot{x}\cos\theta\,d\tau$ 执行一次分部积分，同时消去 $\ddot{\theta}$ 与 $\ddot{x}$ 两项二阶导数：

$$\int_{t_{k-W}}^{t_k} \ddot{x}\cos\theta\,d\tau = \Bigl[\dot{x}\cos\theta\Bigr]_{t_{k-W}}^{t_k} + \int_{t_{k-W}}^{t_k} \dot{x}\dot{\theta}\sin\theta\,d\tau$$

由此在 $W = 6$ 步即 60 ms 滑窗内构造出与延迟、库仑摩擦及电机增益完全无关的线性回归方程 $y_k = \phi_k \beta$，其中 $\beta = 1/L$：

$$y_k = \dot{\theta}(t_k) - \dot{\theta}(t_{k-W}), \qquad \phi_k = \frac{3}{4}\left(\Bigl[\dot{x}\cos\theta\Bigr]_{t_{k-W}}^{t_k} + \int_{t_{k-W}}^{t_k}\bigl(g\sin\theta + \dot{x}\dot{\theta}\sin\theta\bigr)\,d\tau\right)$$

采用遗忘因子 $\lambda = 0.985$ 的递推最小二乘律，并在 $|\phi_k| < 0.025$ 时激活零激励死区锁存，使稳态参数估计保持水平无漂移。

### 3.2 严格纯从零 SAC 与持续激励门控 SysIdNet

在 [sac_sysid.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/sac_sysid.py) 中，策略网络 `GaussianActor` 保持极简 `7 -> 64 -> 64 -> 1` 的 `tanh` 结构，输入 6 维归一化状态与默认 `IBP-RLS` 提供的归一化杆长倒数；非对称双价值网络 `TwinCritic` 引入 `LayerNorm` 提升高更新比下的训练稳定性，并在 GPU 内采用 `torch._foreach_lerp_` 与零同步更新降低 CUDA 调度开销。对比基准神经网络辨识器 `SysIdNet` 升级为 `48 -> 128 -> 64 -> 2` 加 `LayerNorm + SiLU`，通过独立激励回放池 `ExcitedSysIdBuffer` 仅采集 $|\phi_k| \ge 0.025$ 的有效动态激励帧进行监督训练，在线评估同步启用激励死区锁存。

### 3.3 纯从零闭环架构与工程迁移流程图

```mermaid
flowchart LR
    subgraph ENV["GPU 64 并行 10 ms 非线性仿真环境"]
        P["RK4 动力学 / 对数均匀杆长与延迟摩擦域随机化"] --> Q["4000 脉冲量化与差分 / 6 维观测 o_t 与实测速度 xd"]
    end

    Q --> RLS["默认在线辨识器 IBP-RLS / 6 步分部积分 + 遗忘因子 + 死区锁存 / 输出 invL_rls"]
    Q --> ACT["7 维纯随机初始化 Actor / 7-64-64-1 tanh / 输出连续加速度 u_t"]
    RLS --> ACT
    ACT --> P

    Q -.-> H["8 步历史窗口 / 48 维状态动作序列"]
    H -.-> NN["对比基准 SysIdNet / 持续激励门控训练 + 稳态死区锁存"]

    P -.-> CRIT["LayerNorm 非对称双 Critic / 全显存 GPU 回放池 512 批量更新"]
    CRIT -.-> ACT
```

```mermaid
flowchart TD
    S1["1. 纯从零 GPU 并行训练 / train_and_eval.py / 64 并行 48 万步早停收敛"] --> S2["2. 四杆随机压力测试 / 1-4 号杆各 25 次测试 / 全四杆 100% 稳摆与双辨识核验"]
    S2 --> S3["3. MuJoCo 3D 可视化 / render_mujoco_gif.py / 统一输出至 assets 目录"]
    S2 --> S4["4. Simulink 零依赖导出 / export_simulink.py / 误差 3.81e-06 嵌入 IBP-RLS 与 Actor"]
    S4 --> S5["5. Pendulum.slx 在环部署 / 替换实验 6 或 14 控制器 / 复用 10 ms 驱动与 0.25 rad 保护"]
```

---

## 4. RTX 4060 并行训练过程与早停收敛分析

在 [train_and_eval.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/train_and_eval.py) 中，策略训练完全从随机权重初始化起步，64 个并行环境在前 50 轮执行纯均匀随机热身，随后每轮采样 64 步并执行 16 次批大小为 512 的 SAC 更新与 2 次 `SysIdNet` 更新。为兼顾长杆远视野刹车规划与长程训练稳定性，将折扣因子提升至 $\gamma = 0.992$ 对应 1.25 s 有效视野，GPU 回放池扩容至 50 万条，对 Critic 与 Actor 施加范数上限 10.0 的梯度裁剪，学习率在前 5000 轮维持恒定以充分覆盖 3、4 号长杆，后半程采用平缓余弦退火。训练上限设为 10,000 轮，每 250 轮在全部 4 根摆杆的 `+0.18 rad` 与 `-0.18 rad` 共 8 组确定性工况上打分并执行平台期早停。

实测在第 **6,000 轮** 首次以 **`8/8` 全通过** 刷新最高综合分 **`2200.09`**，此后连续 6 次评测未见超过 `6.0` 分的进一步提升，于第 **7,500 轮** 干净触发早停，累计交互 **`480,000` 步** 与 **`119,200` 次** 大批量 SAC 更新，RTX 4060 耗时 **945.93 s**，综合吞吐 **507.4 步每秒**。

![纯从零 GPU 并行 SAC 训练回报与改进 SysIdNet 收敛曲线](assets/training_curve.png)

从 `assets/training_curve.png` 可以清晰看到：

1. **纯从零 SAC 全程无崩溃单调攀升**：在零 LQR 预热与零 PD 教师样本的前提下，回合累计奖励从接近 0 稳健爬升至峰值 **496.17**，较此前 2,000 轮短程运行的 `356.1` 大幅跃升，且全程未出现价值过估计回落。
2. **改进神经网络辨识器 `SysIdNet` 进一步收紧**：`1/L` 监督 MSE 从初期约 `0.14` 迅速收敛，最优滑动平均 MSE 降至 **`0.00576`**，末期稳定在 **`0.00622`**，训练结束自动装配最优 `Actor` 权重与最优 `SysIdNet` 权重。

---

## 5. 四杆全通过实测指标与泛化控制分析

使用第 6,000 轮最优纯从零检查点 [sysid_sac_checkpoint.pt](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/sysid_sac_checkpoint.pt)，在默认 IBP-RLS 驱动下对 1 至 4 号摆杆各执行 25 次随机初角 $\theta(0) \in [-0.20,\ +0.20]\ \text{rad}$、随机摩擦与延迟压力测试，同时测试标称 10 ms 与严苛 20 ms 强摩擦工况，实测数据汇总如下：

| 摆杆编号与真实杆长 $L$ | 随机稳摆成功率 | 随机平均收敛时间 | `+0.18 rad` 收敛时间 / 最大位移 | `+0.18 rad` 稳态小车偏移 | `+0.18 rad` 末段摆角幅值 | 末段控制标准差 $\sigma_u$ | 标称 10 ms 误差 IBP-RLS / NN | 严苛 20 ms 强摩误差 IBP-RLS / NN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 号杆 57.0 mm | **100.0%** | **2.05 s** | 3.00 s / 88.23 mm | **-13.27 mm** | **0.0197 rad** | **0.330 m/s^2** | 0.84 mm / **0.59 mm** | **0.08 mm** / 0.75 mm |
| 2 号杆 65.0 mm | **100.0%** | **1.26 s** | **0.90 s** / 98.32 mm | -53.63 mm | **0.0117 rad** | **0.241 m/s^2** | **0.51 mm** / 1.58 mm | **0.30 mm** / 3.72 mm |
| 3 号杆 89.0 mm | **100.0%** | **0.96 s** | 1.52 s / **78.46 mm** | +23.89 mm | **0.0050 rad** | **0.285 m/s^2** | **0.09 mm** / 4.76 mm | **0.20 mm** / 5.68 mm |
| 4 号杆 110.0 mm | **100.0%** | **1.12 s** | 3.00 s / 98.66 mm | +33.11 mm | **0.0197 rad** | **0.329 m/s^2** | **0.21 mm** / 3.58 mm | **0.15 mm** / 10.12 mm |

![纯从零 IBP-RLS 与 SAC 策略在 1~4 号摆杆上的泛化控制曲线](assets/multi_rod_eval.png)

结合 `assets/multi_rod_eval.png` 与 `metrics_summary.json` 可得出三项清晰实证结论：

1. **纯从零 SAC 首次实现 1 至 4 号全杆 100.0% 稳摆通杀**
   全部 100 次随机压力测试实现 **100/100 满贯**，3 号杆与 4 号杆的随机成功率由短程 2,000 轮时的 `52%` 与 `60%` 彻底跃升至 **`100.0%`**，且 4 根摆杆在 `+0.18 rad`、`-0.18 rad` 标称测试以及 20 ms 延迟叠加 `0.40 m/s^2` 强摩擦、0.92 增益失配的严苛测试中全部无失稳通过。
2. **远视野折扣与导轨软护栏彻底消除长杆触边**
   在 `+0.18 rad` 极限大初角下，策略在初始 `0.05 s` 迅速输出约 `-9 m/s^2` 强力抢救，随即在 `0.10 至 0.25 s` 果断反向刹车，将 1 至 4 号杆的最大小车行程全部压缩至 **`78.46 至 98.66 mm`**，不到导轨限位 `220 mm` 的一半。末段摆角幅值均压低至 **`0.0050 至 0.0197 rad`**，末段控制标准差维持在 **`0.241 至 0.330 m/s^2`**，无高频锯齿抖动。
3. **纯从零路线的客观特征与工程权衡**
   纯从零 SAC 在完全无物理先验的前提下成功学会了跨两倍杆长的统一非线性稳摆与刹车策略，但仍需要约 48 万步交互、耗时 15.8 分钟才稳定进入 `8/8` 平台期，且在 20 ms 强摩擦工况下 2、4 号杆存在约 `115 至 120 mm` 的稳态位置偏置。这与 `LQR-ResSAC` 分支“物理基底先验加残差快速微调”形成了清晰的工程对照。

通过 [render_mujoco_gif.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/render_mujoco_gif.py) 已将全部 MuJoCo 3D 控制动图统一输出至 `assets/` 目录，包含 1 号短杆专项动图 [rod1_mujoco_control.gif](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/assets/rod1_mujoco_control.gif)、2 号杆动图 [rod2_mujoco_control.gif](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/assets/rod2_mujoco_control.gif) 与覆盖 1、2、4 号杆的多杆演示动图 [multi_rod_mujoco_demo.gif](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/assets/multi_rod_mujoco_demo.gif)。

![MuJoCo 3D 渲染预览图 2 号杆](assets/mujoco_preview_rod2.png)

![1 号短杆纯从零 SAC MuJoCo 闭环控制动图](assets/rod1_mujoco_control.gif)

![2 号杆纯从零 SAC MuJoCo 闭环控制动图](assets/rod2_mujoco_control.gif)

---

## 6. 默认解析法 IBP-RLS 与改进神经网络法 SysIdNet 对比

![默认 IBP-RLS 与改进 SysIdNet 四杆在线辨识对比](assets/sysid_comparison.png)

从 `assets/sysid_comparison.png` 与实测误差可以看到，伴随控制瞬态激励更加干脆充分，在线参数辨识精度进一步跃升：

1. **默认解析法 IBP-RLS 在全四杆、全工况下全部进入亚毫米级**
   在标准 10 ms 工况下，1 至 4 号杆的 IBP-RLS 辨识误差全面压低至 **`0.09 至 0.84 mm`**；在 20 ms 延迟叠加 `0.40 m/s^2` 强摩擦和 `0.92` 增益失配的严苛工况下，四杆误差更是低至 **`0.08 至 0.30 mm`**，且约 `0.08 s` 即锁定真实杆长，稳态全程零漂移。
2. **持续激励门控版 `SysIdNet` 稳定无回落**
   经过激励门控采样与稳态锁存改造，1 至 4 号杆标称误差分别为 **`0.59、1.58、4.76、3.58 mm`**，严苛工况下为 `0.75 至 10.12 mm`，全工况下彻底消除稳态向 75 mm 先验均值漂移的缺陷。
3. **默认架构选型依据**
   `IBP-RLS` 无需任何训练数据、零神经网络参数开销，且在标称与严苛延迟强摩擦工况下均保持 **亚毫米级** 绝对精度，因此作为控制器默认在线参数辨识器写入 Simulink 实时代码，同时保留 `SysIdNet` 作为数据驱动辨识对照基准。

---

## 7. Simulink 零依赖导出与版本总结

运行 [export_simulink.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/export_simulink.py) 已将默认 **IBP-RLS 与 7 维纯从零 SAC 策略权重** 导出为零工具箱依赖的 Simulink 脚本 [rl_controller_simulink.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/rl_controller_simulink.m) 及 NumPy 权重 [rl_policy_weights.npz](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/rl_policy_weights.npz)。30 组随机输入校验表明，纯矩阵前向推理与 PyTorch 原模型的最大绝对误差仅为 **`3.815e-06`**，脚本体积仅 `55.0 KB`，可直接粘贴进 `Pendulum.slx` 实验 6 或实验 14 的 MATLAB Function 模块在 10 ms 周期下运行。

如后续需要对比“纯从零强化学习”与“物理模型先验加残差强化学习”，只需执行 `git checkout LQR-ResSAC` 即可切回已归档的 LQR 残差基线分支继续对比研究。
