# 直线一级倒立摆纯从零 IBP-RLS 与 SAC 控制实验报告

## 1. 实验背景与严格纯从零定位

在前期的 PID、状态空间极点配置与 LQR 实验中，控制器反馈增益强依赖于摆杆质心距转轴长度 $L$。实验室配套的 1 至 4 号摆杆覆盖 $L \in [0.057,\ 0.110]\ \text{m}$，跨度接近两倍。本实验旨在前海格致便携型直线一级倒立摆平台上，严格验证**默认分部积分在线参数辨识加纯从零 Soft Actor-Critic 深度强化学习**能否在完全不依赖 LQR、PD 或专家教师先验的前提下，用单一轻量神经网络实现四根摆杆的跨长度自适应稳摆。

仓库采用独立 Git 分支对两条技术路线进行严格隔离并归档实证资产：

1. **`sac` 分支**，提交哈希 `de489da`，对应本报告所述全部训练与权重。策略网络采用 **100% 纯随机初始化、零 LQR 预热、零 PD 教师样本、零残差底座**，彻底杜绝先验策略蒸馏混入纯强化学习结论。
2. **`LQR-ResSAC` 分支**，提交哈希 `9b9e235`，对应 [RL_倒立摆控制与参数辨识实验报告.md](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/RL_倒立摆控制与参数辨识实验报告.md)，将冻结解析增益调度 LQR 与残差 SAC 结合，用于与纯解析 LQR 及本报告的纯从零 SAC 开展客观三方对照。

---

## 2. 硬件贴合 GPU 并行仿真环境与奖励函数

### 2.1 非线性动力学与域随机化配置

依据参考模型 [PendulumModel.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/1.直线一级倒立摆2022/6.仿真程序/6.能量自摆起控制仿真实验/PendulumModel.m#L193-L198)，以小车有效加速度 $u_{\text{eff}}$ 为输入，状态向量取 $X = [x,\ \dot{x},\ \theta,\ \dot{\theta}]^T$，大角度非线性动力学方程为：

$$\ddot{x} = u_{\text{eff}}, \qquad \ddot{\theta} = \frac{3g}{4L}\sin\theta + \frac{3}{4L}u_{\text{eff}}\cos\theta$$

在 CUDA 并行环境与单杆评测环境 [env_pendulum.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/sim/env_pendulum.py) 中，每个 10 ms 控制步内执行 5 步四阶龙格库塔积分，子步长 2 ms，域随机化范围贴合真实硬件：

| 物理或硬件约束项 | 训练随机化范围或固定参数 | 对应硬件物理来源 |
| --- | --- | --- |
| 控制采样周期 $T_s$ | 固定 `0.01 s`，对应 100 Hz | `Start.cpp` 10 ms 定时中断 |
| 并行环境副本数 $N$ | 64 个倒立摆张量并行于 CUDA | RTX 4060 显存零拷贝步进与回放 |
| 摆杆长度 $L$ 采样 | 几何对数均匀采样 $[0.050,\ 0.120]\ \text{m}$ | 1 至 4 号杆各自获得约 25% 均衡覆盖 |
| 通信与驱动延迟 | 随机 1 步或 2 步，对应 10 至 20 ms | UDP 通信与伺服驱动响应滞后 |
| 导轨库仑摩擦 $f_c$ | 均匀采样 $[0.0,\ 0.45]\ \text{m/s}^2$ | 同步带张紧力与滑块导轨摩擦 |
| 执行器增益与限幅 | 增益 $[0.90,\ 1.10]$，限幅 $\pm 15\ \text{m/s}^2$ | 电机驱动器标定偏差与加速度上限 |
| 编码器量化与差分 | 小车 $0.09425/4000\ \text{m}$，摆角 $2\pi/4000\ \text{rad}$ | 4000 脉冲光电编码器及后向差分 |
| 初始摆角偏差 | $\theta(0) \sim \mathcal{U}(-0.20,\ +0.20)\ \text{rad}$ | 人工拎摆进入 0.25 rad 保护区 |

### 2.2 防自杀正底薪奖励与软限位护栏

为避免早期探索中瞬态负回报诱发早倒自杀偏置，单步奖励保留正存活底薪，维持摆角对位移约 `1.54 : 1` 的主导权重比例以防倒立摆右半平面零点诱发耦合极限环，并在 $|x_t| > 0.14\ \text{m}$ 区域引入光滑导轨软护栏帮助 3、4 号长杆在大初角下提前主动刹车：

$$c_t = 10.0\,\theta_t^2 + 0.22\,\dot{\theta}_t^2 + 6.5\,(x_t - x_{\text{ref}})^2 + 0.28\,\dot{x}_t^2 + 0.004\,a_t^2 + 0.025\,(a_t - a_{t-1})^2 + 80.0\,\max\bigl(|x_t| - 0.14,\ 0\bigr)^2$$

$$r_t = 1.5 - \operatorname{clip}(c_t,\ 0.0,\ 1.4)$$

当 $|\theta_t| > 0.45\ \text{rad}$ 或 $|x_t| > 0.22\ \text{m}$ 时判定失稳终止并追加 `-15.0` 终止惩罚。

---

## 3. 默认解析辨识器 IBP-RLS 与 7 维纯从零 SAC 架构

### 3.1 无延迟无摩擦偏置的分部积分 IBP-RLS

在 [sysid_analytical.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/sim/sysid_analytical.py) 中，以实测小车速度 $\dot{x}$ 替代指令加速度 $u_{\text{cmd}}$，对 $\int_{t_{k-W}}^{t_k} \ddot{x}\cos\theta\,d\tau$ 执行一次分部积分，同时消去二阶导数 $\ddot{\theta}$ 与 $\ddot{x}$：

$$\int_{t_{k-W}}^{t_k} \ddot{x}\cos\theta\,d\tau = \Bigl[\dot{x}\cos\theta\Bigr]_{t_{k-W}}^{t_k} + \int_{t_{k-W}}^{t_k} \dot{x}\dot{\theta}\sin\theta\,d\tau$$

由此在 $W = 6$ 步即 60 ms 滑窗内构造严格不依赖执行器延迟、摩擦与增益误差的线性回归方程 $y_k = \phi_k \beta$，待估参数为 $\beta = 1/L$：

$$y_k = \dot{\theta}(t_k) - \dot{\theta}(t_{k-W}), \qquad \phi_k = \frac{3}{4}\left(\Bigl[\dot{x}\cos\theta\Bigr]_{t_{k-W}}^{t_k} + \int_{t_{k-W}}^{t_k}\bigl(g\sin\theta + \dot{x}\dot{\theta}\sin\theta\bigr)\,d\tau\right)$$

算法采用遗忘因子 $\lambda = 0.985$ 的递推最小二乘律，并在 $|\phi_k| < 0.025$ 时激活零激励死区锁存，使辨识结果在摆杆直立后保持绝对水平无漂移。

### 3.2 纯从零 7 维 Actor、LayerNorm 双 Critic 与激励门控 SysIdNet

策略网络 `GaussianActor` 采用紧凑的 `7 -> 64 -> 64 -> 1` 全连接 `tanh` 结构，输入 6 维归一化传感器观测与默认 `IBP-RLS` 输出的归一化杆长倒数：

$$a_{\text{in},t} = \left[\frac{x - x_{\text{ref}}}{0.20},\ \frac{\dot{x}}{1.0},\ \sin\theta,\ \cos\theta - 1,\ \frac{\dot{\theta}}{5.0},\ \frac{a_{t-1}}{15.0},\ \frac{\hat{\beta}_{\text{RLS}} - 1/0.075}{8.0}\right]$$

非对称双价值网络 `TwinCritic` 引入 `LayerNorm` 提升高更新比下的训练稳定性，并在显存内通过 `torch._foreach_lerp_` 与零 CPU 同步更新加速收敛。对比基准神经网络辨识器 `SysIdNet` 采用 `48 -> 128 -> 64 -> 2` 加 `LayerNorm + SiLU`，利用独立持续激励回放池 `ExcitedSysIdBuffer` 仅采集 $|\phi_k| \ge 0.025$ 的动态帧做监督训练，在线评估同步启用死区锁存。

```mermaid
flowchart LR
    subgraph ENV["GPU 64 并行 10 ms 非线性仿真环境"]
        P["RK4 动力学 / 对数均匀杆长 + 延迟 + 摩擦域随机化"] --> Q["4000 脉冲编码器量化与差分 / 6 维观测与实测速度 xd"]
    end

    Q --> RLS["默认在线辨识器 IBP-RLS / 6 步分部积分 + 死区锁存 / 输出 invL_rls"]
    Q --> ACT["7 维纯随机初始化 Actor / 7-64-64-1 tanh / 输出连续加速度 u_t"]
    RLS --> ACT
    ACT --> P

    Q -.-> H["8 步历史窗口 / 48 维观测动作序列"]
    H -.-> NN["对比基准 SysIdNet / 持续激励门控采样 + 稳态死区锁存"]

    P -.-> CRIT["LayerNorm 非对称双 Critic / 50 万显存 GPU 回放池"]
    CRIT -.-> ACT
```

---

## 4. RTX 4060 纯从零训练曲线与早停收敛分析

在 `sac` 分支中，策略网络完全从随机权重起步，64 个并行环境在前 50 轮执行纯均匀随机热身，随后每轮采样 64 步并执行 16 次批大小为 512 的 SAC 更新与 2 次 `SysIdNet` 更新。折扣因子取 $\gamma = 0.992$ 对应 1.25 s 规划视野，GPU 回放池容量为 50 万条，对 Critic 与 Actor 施加范数上限 10.0 的梯度裁剪，学习率在前 5000 轮保持恒定随后平缓余弦退火。训练上限设为 10,000 轮，每 250 轮在全部 4 根摆杆的 `+0.18 rad` 与 `-0.18 rad` 共 8 组确定性工况上打分并执行平台期早停。

实测在第 **6,000 轮** 以 **`8/8` 全通过** 刷新最高综合分 **`2200.09`**，此后连续 6 次评测未见超过 `6.0` 分的新高，于第 **7,500 轮** 自动早停。全程累计交互 **`480,000` 步** 与 **`119,200` 次** 梯度更新，RTX 4060 总耗时 **945.93 s**，吞吐 **507.4 步每秒**。

![纯从零 GPU 并行 SAC 训练回报与改进 SysIdNet 收敛曲线](assets/sac/training_curve.png)

从 `assets/sac/training_curve.png` 可以清晰观察到两项核心结果：

1. **纯从零 SAC 全程无崩溃单调攀升**：在零 LQR 预热与零 PD 教师引导的前提下，回合累计回报从 0 稳步跃升至峰值 **496.17**，全程未发生价值发散或策略塌缩。
2. **激励门控 `SysIdNet` 辨识损失持续下探**：`1/L` 监督 MSE 由初期约 `0.14` 快速收敛，最优滑动平均 MSE 降至 **`0.00576`**，末期稳定在 **`0.00622`**。

---

## 5. 四杆泛化稳摆实测指标与 MuJoCo 3D 可视化

使用 `sac` 分支第 6,000 轮最优纯从零检查点，在默认 `IBP-RLS` 驱动下对 1 至 4 号摆杆分别执行 25 次随机初角 $\theta(0) \in [-0.20,\ +0.20]\ \text{rad}$、随机摩擦与延迟压力测试，并测试标称 10 ms 与严苛 20 ms 延迟叠加 `0.40` 摩擦、`0.92` 增益工况，结果汇总如下：

| 摆杆编号与真实杆长 $L$ | 随机稳摆成功率 | 随机平均收敛时间 | `+0.18 rad` 收敛时间 / 最大位移 | `+0.18 rad` 稳态小车偏移 | `+0.18 rad` 末段摆角幅值 | 末段控制标准差 $\sigma_u$ | 标称 10 ms 误差 IBP-RLS / NN | 严苛 20 ms 强摩误差 IBP-RLS / NN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 号杆 57.0 mm | **100.0%** | `2.05 s` | `3.00 s` / `88.23 mm` | `-13.27 mm` | `0.0197 rad` | `0.330 m/s^2` | `0.84` / `0.59 mm` | **`0.08`** / `0.75 mm` |
| 2 号杆 65.0 mm | **100.0%** | `1.26 s` | `0.90 s` / `98.32 mm` | `-53.63 mm` | `0.0117 rad` | `0.241 m/s^2` | `0.51` / `1.58 mm` | **`0.30`** / `3.72 mm` |
| 3 号杆 89.0 mm | **100.0%** | `0.96 s` | `1.52 s` / `78.46 mm` | `+23.89 mm` | `0.0050 rad` | `0.285 m/s^2` | `0.09` / `4.76 mm` | **`0.20`** / `5.68 mm` |
| 4 号杆 110.0 mm | **100.0%** | `1.12 s` | `3.00 s` / `98.66 mm` | `+33.11 mm` | `0.0197 rad` | `0.329 m/s^2` | `0.21` / `3.58 mm` | **`0.15`** / `10.12 mm` |

![纯从零 IBP-RLS 与 SAC 策略在 1~4 号摆杆上的泛化控制曲线](assets/sac/multi_rod_eval.png)

从 `assets/sac/multi_rod_eval.png` 可见，纯从零 SAC 在 100 次随机压力测试中实现 100/100 全部稳摆通过。在 `+0.18 rad` 大初始倾角下，策略在初始 `0.05 s` 果断输出约 `-9 m/s^2` 加速抢救，随后在 `0.10 至 0.25 s` 反向刹车，将四根摆杆的最大小车位移全部限制在 `78.46 至 98.66 mm` 以内，不到 `220 mm` 导轨限位的一半，末段摆角稳定在 `0.0050 至 0.0197 rad` 区间。

MuJoCo 3D 可视化资产统一归档于 `assets/sac/` 目录，包含 1 号短杆动图 [rod1_mujoco_control.gif](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/assets/sac/rod1_mujoco_control.gif)、2 号杆动图 [rod2_mujoco_control.gif](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/assets/sac/rod2_mujoco_control.gif) 与 1、2、4 号杆串联演示动图 [multi_rod_mujoco_demo.gif](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/assets/sac/multi_rod_mujoco_demo.gif)。

![纯从零 SAC MuJoCo 3D 渲染预览图 2 号杆](assets/sac/mujoco_preview_rod2.png)

---

## 6. 与纯解析 Base LQR 及 LQR-ResSAC 的同工况三方控制对比

为客观检验纯从零 SAC 相对于经典线性最优控制与残差强化学习的真实优势与短板，我们在完全相同的随机种子、标称工况及严苛边界工况下，直接调用 `sac` 分支权重、`LQR-ResSAC` 分支权重与解析增益调度 Base LQR 开展三方头对头对比，其中随机测试采用统一的增益范围 `[0.88, 1.12]`，严苛测试统一采用 `20 ms` 延迟叠加 `0.40 m/s^2` 摩擦与 `0.90` 增益衰减：

| 摆杆与杆长 | 25 组随机成功率 Base / 纯 SAC / ResSAC | 随机最大位移 `max_x` Base / 纯 SAC / ResSAC | 随机稳态偏移 `ss_x_abs` Base / 纯 SAC / ResSAC | 标称 `+0.18` 调节时间 $t_s$ Base / 纯 SAC / ResSAC | 严苛 20 ms 稳态偏移 `ss_x_abs` Base / 纯 SAC / ResSAC | 严苛 20 ms 通过情况 Base / 纯 SAC / ResSAC |
| --- | --- | --- | --- | --- | --- | --- |
| 1 号杆 57 mm | `100%` / `100%` / `100%` | `79.4` / **`63.4`** / `26.6 mm` | `62.7` / **`42.6`** / `9.8 mm` | `3.64` / **`3.02`** / `0.67 s` | `124.1` / **`50.2`** / `14.5 mm` | 通过 / 通过 / 通过 |
| 2 号杆 65 mm | `100%` / `100%` / `100%` | `84.7` / `85.9` / `30.6 mm` | `62.0` / `72.1` / `8.2 mm` | `3.62` / **`0.91`** / `0.66 s` | `120.9` / `129.2` / `16.1 mm` | 通过 / 通过 / 通过 |
| 3 号杆 89 mm | `100%` / `100%` / `100%` | `101.1` / **`69.5`** / `39.7 mm` | `70.9` / **`40.4`** / `9.9 mm` | `1.30` / `1.54` / `0.68 s` | `113.4` / **`39.6`** / `22.3 mm` | 通过 / 通过 / 通过 |
| 4 号杆 110 mm | `100%` / `96%` / `100%` | `94.1` / **`73.2`** / `43.1 mm` | `57.3` / `56.5` / `13.3 mm` | `1.28` / `2.97` / `0.69 s` | `110.1` / 越界 / `25.1 mm` | 通过 / 触边 / 通过 |

![标称 10 ms 工况下纯解析 Base LQR、纯从零 SAC 与 LQR-ResSAC 三方控制曲线对比](assets/sac/sac_vs_lqr_nominal.png)

![严苛 20 ms 强摩擦工况下纯解析 Base LQR、纯从零 SAC 与 LQR-ResSAC 三方控制曲线对比](assets/sac/sac_vs_lqr_harsh.png)

结合两张对照图与实测数据，纯从零 SAC 与 LQR 体系的对比呈现非常清晰的物理规律：

1. **纯从零 SAC 在标称工况与多数随机工况下显著压低小车超调**：由 `assets/sac/sac_vs_lqr_nominal.png` 可见，在 1 号短杆与 4 号长杆标称测试中，纯从零 SAC 的最大小车行程分别为 `88.2 mm` 与 `98.7 mm`，明显优于纯解析 Base LQR 的 `115.4 mm` 与 `144.9 mm`；在 1 号杆与 3 号杆的随机及严苛测试中，纯从零 SAC 的稳态偏移也分别比 Base LQR 降低了 `32%` 至 `65%`，证明无模型强化学习自发学会了超越线性状态反馈的非线性制动与抗摩擦能力。
2. **纯从零 SAC 的瞬态冲击与极限分布外边界短板**：纯从零 SAC 在 `0 至 0.25 s` 抢救阶段存在约 `±10 至 12 m/s^2` 的剧烈切换脉冲，稳态仍伴随幅值约 `±25 至 50 mm` 的低频缓振；当严苛测试将执行器增益进一步压低至 `0.90` 恰好踩到其训练边界角点时，4 号长杆在 `1.64 s` 虽已扶正摆角但小车滑触 `-220 mm` 限位，而在其自身 `0.92` 增益严苛测试中四杆均顺利通过。
3. **三者互补关系清晰明确**：纯解析 Base LQR 拥有最稳健的理论稳定域与平滑瞬态，但易受库仑摩擦拖累产生 `62 至 124 mm` 稳态死区；纯从零 SAC 无需任何动力学线性化先验即可压低小车摆幅，但训练耗时 `945.9 s` 且角点泛化余量较小；`LQR-ResSAC` 将两者优势融合，以 `220.3 s` 训练实现全工况 `100%` 稳摆、`0.66 至 0.79 s` 极速收敛与 `8 至 25 mm` 极小稳态偏移。

---

## 7. 默认解析 IBP-RLS 与激励门控 SysIdNet 辨识对比

![纯从零 SAC 闭环下默认 IBP-RLS 与改进 SysIdNet 四杆在线辨识对比](assets/sac/sysid_comparison.png)

在纯从零 SAC 更加干脆的瞬态激励作用下，`IBP-RLS` 的辨识精度表现极为出色。标准 10 ms 工况下 1 至 4 号杆最终杆长误差仅为 `0.09 至 0.84 mm`，严苛 20 ms 强摩擦工况下更低至 `0.08 至 0.30 mm`，约 `0.08 s` 即精准锁稳且末段全程零漂移。对比基准 `SysIdNet` 在持续激励门控训练与稳态锁存加持下同样消除了向 75 mm 均值漂移的缺陷，标称误差为 `0.59 至 4.76 mm`，验证了物理结构不变性辨识器作为默认在线模块的不可替代性。

---

## 8. 零工具箱 Simulink 导出与分支切换说明

在 `sac` 分支中，通过 `export_simulink.py` 已将默认 `IBP-RLS` 与 7 维纯从零 SAC 策略网络导出为零依赖 MATLAB Function，30 组随机输入校验与 PyTorch 前向推理的最大绝对误差仅 **`3.815e-06`**，脚本体积 `55.0 KB`，可直接嵌入 `Pendulum.slx` 的 10 ms 控制器模块。如需运行纯从零 SAC 训练、Simulink 脚本或查看原始权重，执行 `git checkout sac` 即可无缝切换；当前 `LQR-ResSAC` 分支已将本报告与 [RL_倒立摆控制与参数辨识实验报告.md](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/RL_倒立摆控制与参数辨识实验报告.md) 及各自资产目录并列保存，便于直接对照审阅。
