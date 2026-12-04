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

当 $|\theta_t| > 0.45\ \text{rad}$ 或 $|x_t| > 0.22\ \text{m}$ 时判定失稳终止并追加 `-15.0` 终止惩罚。各组成项的物理作用与设计依据逐项说明如下：

| 组成项       | 权重与表达式                                     | 物理作用与设计依据                                                                        |
| --------- | ------------------------------------------ | -------------------------------------------------------------------------------- |
| 摆角偏差惩罚    | $10.0\,\theta_t^2$                         | 纯从零学习的首要目标，权重高于小车位移以保证倒立摆优先竖直而不因强行回中倾倒                                           |
| 摆杆角速度阻尼   | $0.22\,\dot{\theta}_t^2$                   | 抑制最短 1 号杆因转动惯量小导致的尾部高频振荡，平滑收摆过程                                                  |
| 小车位移惩罚    | $6.5\,(x_t - x_{\text{ref}})^2$            | 引导小车在稳摆后逐步回归中心，同时将摆角与位移权重维持在约 `1.54 : 1`，避免右半平面零点诱发低频耦合极限环                       |
| 小车速度阻尼    | $0.28\,\dot{x}_t^2$                        | 吸收小车动能，减少大初角抢救后的来回超调与滑行距离                                                        |
| 控制能量正则    | $0.004\,a_t^2$                             | 约束输出加速度幅值，避免策略在无必要时频繁贴近 $\pm 15\ \text{m/s}^2$ 饱和边界                              |
| 加速度变化率平滑项 | $0.025\,(a_t - a_{t-1})^2$                 | 抑制相邻 10 ms 采样步的控制量跳变，减轻编码器量化差分噪声带来的执行器抖动                                         |
| 导轨软护栏惩罚   | $80.0\,\max(\|x_t\| - 0.14,\ 0)^2$         | 在 $\|x_t\| \le 0.14\ \text{m}$ 中心区内恒为零，超出 `140 mm` 后迅速增大惩罚，促使 3、4 号长杆在大倾角下提前主动刹车 |
| 正存活底薪与截断  | $1.5 - \operatorname{clip}(c_t,\ 0,\ 1.4)$ | 保证每个存活步奖励恒满足 $r_t \ge +0.1$，消除训练初期抢救阶段负分诱发的早倒自杀偏置                                |
| 越界终止惩罚    | 失稳时追加 `-15.0`                              | 在倒杆或撞击导轨限位时给出明确大负惩罚，配合 $\gamma = 0.992$ 远视野折扣提升全杆稳摆成功率                           |
|           |                                            |                                                                                  |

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


---

## 9. 实物 Sim2Real 鸿沟诊断、皮带动力学建模与 `Sim2Real v2` 实机闭环验证

### 9.1 旧版纯 SAC 实机失稳机理诊断

将上述原始 7 维纯 SAC 模型迁移至前海格致直线倒立摆实物平台 [Pendulum_PureSAC_R2017a.slx](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_PureSAC/Pendulum_PureSAC_R2017a.slx) 进行实测时，摆杆在手扶松开后仅维持 `0.69 s` 即进入约 8 Hz 的 `±14.84 m/s^2` 剧烈极限环振荡并触发 `|theta| > 0.25 rad` 保护停机，数据归档于 [ControlLog_PureSAC.mat](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/data/SAC/ControlLog_PureSAC.mat)。

联合分析 `LQR-ResSAC` 实机稳态日志与旧版纯 SAC 失败日志，定位出三项核心 Sim2Real 失配：

1. **手扶抬杆外力污染在线 `IBP-RLS`**：松手前摆角处于 `|theta| > 0.25 rad` 保护区，手部施加的外部支撑力矩破坏了自由倒立摆运动方程，使旧版 `IBP-RLS` 将等效杆长错误拉偏至 `169.68 mm`，导致纯 SAC 在接管瞬间读入分布外杆长特征。
2. **实物同步带与伺服环节总相位滞后超出原训练域**：对实机闭环段执行离散辨识表明，真实伺服驱动与同步带系统等效为 `2 步即 20 ms` 纯时滞叠加一阶伺服惯性 `alpha = 0.70` 且执行器等效增益达 `1.15 至 1.35`，该模型对实测加速度的拟合优度 $R^2$ 达 `0.8855`，而旧版纯 SAC 仅在 `10 ms` 延迟与 `[0.90, 1.10]` 增益下训练。
3. **无动作平滑约束与同步带非线性缺失**：旧版纯 SAC 允许 `±15 m/s^2` 近似双值切换，在实物同步带换向死区、Stribeck 静动摩擦和杆件挠性微振耦合下迅速激发高频极限环。

### 9.2 `Sim2Real v2` 物理降阶建模与 8 维延迟感知纯 SAC 设计

在不覆写任何旧版权重、数据与 Simulink 工程的前提下，在独立分支 `sac-sim2real-v2` 中构建了面向真实同步带平台的降0阶物理环境 [vec_env_pure_sac_sim2real_v2.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/gpu_infra/vec_env_pure_sac_sim2real_v2.py) 与纯从零训练脚本 [train_sac_sim2real_v2.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/SAC/train_sac_sim2real_v2.py)：

1. **同步带传动与杆件柔度降阶域随机化**：综合覆盖 1 至 3 步离散延迟、伺服一阶惯性 `alpha_a in [0.50, 0.90]`、同步带换向死区 `u_dz in [0.0, 0.35] m/s^2`、Stribeck 静摩擦峰值 `fc in [0.0, 0.45] m/s^2`、粘性阻尼 `bx in [0.0, 2.5] 1/s`、皮带张紧与导轨倾斜偏置 `u_bias in [-0.22, +0.22] m/s^2`、执行器增益 `[0.85, 1.35]`、杆件柔度系数 `k_rod in [0.92, 1.08]`、铰链阻尼 `b_th in [0.0, 0.035] 1/s` 以及随加加速度耦合的微振动观测噪声。
2. **去除人为双低通滤波并扩展为 8 维延迟感知 Actor**：第一轮过渡实验表明，在 20 至 30 ms 真实时滞外再人为串联速度与动作双重低通滤波会叠加约 20 ms 额外相位滞后，压缩短杆相位裕度并使训练停滞于 `4/16`。因此 v2 彻底移除人为双低通，改由奖励项 `0.12 * da^2` 与 `a_max = 10.0 m/s^2` 自然塑形平滑输出，并在 Actor 观测中显式拼接两拍历史动作构成 8 维向量 `[obs6, clipped_invL_rls, prev_a2 / a_max]`，同时在 `GpuReplayBuffer` 中按 `SYM_MASK_8D` 与 `param_sym_mask` 实施 $Z_2$ 镜像增强。
3. **保护区冷启动清零与零延迟接管**：导出脚本 [export_sac_sim2real_v2_simulink.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/SAC/export_sac_sim2real_v2_simulink.py) 生成 [rl_controller_pure_sac_sim2real_v2.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_PureSAC_Sim2Real_v2/rl_controller_pure_sac_sim2real_v2.m)，PyTorch 与纯矩阵前向最大误差为 `1.907e-06`。当 `|theta| > 0.25 rad` 时强制锁定 `acc = 0` 并持续复位 `IBP-RLS` 与历史动作，确保松手入区瞬间以干净的 `75.00 mm` 初值零延迟接管。

![Sim2Real v2 纯从零 8-D SAC 训练回报与辨识收敛曲线](assets/sac_sim2real_v2/training_curve_sim2real_v2.png)

![Sim2Real v2 纯从零 8-D SAC 在同步带死区与延迟下的四杆仿真曲线](assets/sac_sim2real_v2/multi_rod_eval_sim2real_v2.png)

### 9.3 MATLAB 离线校验与前海格致实物闭环结果

在 RTX 4060 上训练至第 `3,000` 轮即达成实机皮带动力学 16 工况全通过 `16/16`，最佳评估回报 `410.61`，并于第 `4,500` 轮自动早停。通过 [build_sac_sim2real_v2_model.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/build_sac_sim2real_v2_model.m) 构建独立硬件工程 [Pendulum_PureSAC_Sim2Real_v2_R2017a.slx](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_PureSAC_Sim2Real_v2/Pendulum_PureSAC_Sim2Real_v2_R2017a.slx)，并在 [verify_sac_sim2real_v2.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/verify_sac_sim2real_v2.m) 中完成四杆标称手扶接入与 30 ms 严苛工况全部 `8/8` 离线闭环校验，接管瞬间 `L_hat` 严格锁定 `75.00 mm`，四杆终态辨识分别为 `57.07`、`65.00`、`88.49` 与 `109.57 mm`。

随后直接将 `Pendulum_PureSAC_Sim2Real_v2_R2017a.slx` 部署到前海格致直线倒立摆实物平台实测，纯从零 8-D SAC 在无任何 LQR、PD 或线性先验条件下成功实现实物闭环稳摆，数据自动归档于 [ControlLog_PureSAC_Sim2Real_v2.mat](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/data/SAC_Sim2Real_v2/ControlLog_PureSAC_Sim2Real_v2.mat)，并由 [plot_hardware_experiments.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/plot_hardware_experiments.m) 统一汇总如下：

| 实物测试版本 | 连续稳摆时长 | 稳态摆角 RMS / 峰值 | 小车位移均值与标准差 / 峰值 | 稳态控制标准差 $\sigma_u$ / 峰值 | 接管瞬间辨识 $L_{\text{take}}$ | 实物表现总结 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| 旧版纯 SAC | `0.69 s` | `0.1021 rad` / `0.2356 rad` | `-92.1 ± 45.6 mm` / `169.0 mm` | `11.789` / `14.84 m/s^2` | `169.68 mm` | 8 Hz 满幅极限环抖振后触发保护停机 |
| **`Pure SAC Sim2Real v2`** | **`8.91 s`** | **`0.0599 rad` / `0.2498 rad`** | **`17.5 ± 94.0 mm` / `149.8 mm`** | **`1.725` / `9.26 m/s^2`** | **`75.00 mm`** | **无先验平滑稳摆，控制抖振降低 6.8 倍，可抗中间扰动恢复** |

![Pure SAC Sim2Real v2 前海格致实物闭环稳摆曲线](assets/sac_sim2real_v2/real_hardware_pure_sac_v2.png)

![旧版纯 SAC 与 Pure SAC Sim2Real v2 实机闭环头对头对比](assets/sac_sim2real_v2/real_hardware_sac_v1_vs_v2.png)

由实机曲线可以观察到三点关键结论：

1. **彻底消除 8 Hz 极限环并实现实物零先验稳摆**：`Pure SAC Sim2Real v2` 将实物稳态控制标准差从旧版的 `11.789 m/s^2` 压低至 `1.725 m/s^2`，峰值加速度由 `14.84` 降至 `9.26 m/s^2`，并在实物测试中承受中途小幅扰动后仍平滑恢复竖直平衡。
2. **保护区清零机制完全生效**：接管瞬间 `L_hat` 严格保持 `75.00 mm`，未再出现手扶外力拉偏至 `169.7 mm` 的现象；在后段超平滑控制期间，由于控制激励较弱叠加实物同步带摩擦，`IBP-RLS` 出现向长杆方向的缓漂，但得益于输入限幅 `invL_norm in [-0.8, 1.4]`，8-D 策略依然维持稳定闭环。
3. **小车慢漂与后续改进方向**：实测末段小车在 `t = 8.1 s` 附近因缓慢低频偏移触及 `-150 mm` 侧向边界导致停机，这与离线仿真中长杆低频回中阻尼偏弱的现象高度一致。后续如需进一步延长纯 SAC 实机连续稳摆时长，可在新分支中适度增大位移与速度回中权重，并提高 `IBP-RLS` 激励门限 `min_phi` 以抑制弱激励下的慢漂。


---

## 10. `Sim2Real v3` 防漂移强阻尼改进与多杆实物测试总结

### 10.1 针对 v2 实测长杆慢摆与弱激励漂移的精准迭代

基于 v2 实机数据与平衡点局部 Jacobian 分析，v2 长杆持续左右慢摆的根源在于两项叠加问题：一是长杆区域小车速度阻尼偏弱，4 号杆等效阻尼比仅 `0.158`；二是弱激励下 `IBP-RLS` 受摩擦噪声衰减偏置影响向 `175~200 mm` 慢漂。为此在独立分支 `sac-sim2real-v3` 中完成三项针对性改进并同步为 Simulink 工程加入兼容 R2017a 的 `StopFcn` 按时间戳自动归档回调：

1. **防漂移 `IBP-RLS` 锁存**：将激励门限 `min_phi` 由 `0.025` 提至 `0.075`，仅在接管前 `1.5 s` 强激励窗口及大幅扰动时更新，并将物理杆长辨识区间收紧为 `45.5~133.3 mm`，同时在训练观测中注入 `±0.08` 辨识偏置增强策略鲁棒性。
2. **补足长杆小车阻尼**：将单回合时长拉长至 `5.0 s`，将小车速度阻尼权重 `xd^2` 提高 3.1 倍至 `1.00`，并把早停下限推迟至余弦退火段。v3 训练在 `128k` 步率先达成实机皮带 16 工况全通过并连续 10 次稳定保持 `16/16`，3 号与 4 号长杆等效阻尼比分别提升至 `0.675` 与 `0.483`。

![Sim2Real v2 与 v3 纯从零 8-D SAC 训练过程与阻尼比四宫格对比](assets/sac_sim2real_v3/training_comparison_v2_vs_v3.png)

### 10.2 前海格致实物多杆实测结果与 1 号最短杆边界诊断

使用 [Pendulum_PureSAC_Sim2Real_v3_R2017a.slx](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_PureSAC_Sim2Real_v3/Pendulum_PureSAC_Sim2Real_v3_R2017a.slx) 在更换灵敏度正常的实验箱后，连续采集并自动归档了 17 组实机日志于 [runs](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/data/SAC_Sim2Real_v3/runs)，由 [plot_v3_multi_rod_hardware.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/plot_v3_multi_rod_hardware.m) 汇总代表工况如下：

| 摆杆工况与归档时间戳 | 连续稳摆时长 | 稳态摆角 RMS | 小车位移 `mean ± std` | 初期 / 稳态控制 `u_std` | 锁存杆长 `L_end` | 实机表现 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| 4 号长杆稳态 `163111` | **`23.68 s`** | **`0.44°`** | `-56.6 ± 9.9 mm` | `1.01 / 0.22 m/s^2` | `126.7 mm` | 极柔顺稳摆，摆角精度优于 `LQR-ResSAC` |
| 4 号长杆抗扰动 `163338` | **`26.10 s`** | **`1.41°`** | `-101.0 ± 27.6 mm` | `1.58 / 0.49 m/s^2` | `127.6 mm` | 承受多次人为拨动后均平滑恢复平衡 |
| 3 号中长杆 `162547` | **`32.65 s`** | **`1.00°`** | `-18.1 ± 15.0 mm` | `3.40 / 1.67 m/s^2` | `89.1 mm` | 长时间零漂移稳摆，辨识精准锁定 |
| 2 号短杆 `163012` | **`26.25 s`** | **`2.17°`** | `-17.9 ± 16.5 mm` | `5.99 / 2.07 m/s^2` | `55.6 mm` | 前 4 s 经 `10.86 Hz` 激烈调整后衰减收敛 |
| 1 号最短杆 `163149` | `0.64 s` | `8.00°` | 急速发散 | `5.44 / 4.25 m/s^2` | `47.8 mm` | 实测等效杆长 `44.9 mm` 跌出 `50 mm` 训练下限，触发 `12.5 Hz` 共振 |

![Pure SAC Sim2Real v3 前海格致实物多杆稳摆、抗扰动与 1 号杆诊断总览](assets/sac_sim2real_v3/real_hardware_v3_multi_rod.png)

实机多杆测试全面验证了 `Sim2Real v3` 的改进成效：2 号、3 号与 4 号杆全部实现 `23.7~32.7 s` 无漂移连续稳摆，4 号长杆稳态摆角低至 `0.44°` 且具备可靠的人为抗扰动恢复能力，防漂移 `IBP-RLS` 彻底消除了 v2 中杆长向 `200 mm` 缓漂的问题。同时实测也精准揭示了 1 号最短杆尚未稳住的物理原因：其真实等效杆长为 `44.9~46.6 mm` 且新箱子执行器增益达 `1.23~1.36`，跌出 v3 的 `50 mm` 训练下限并在 `12.5 Hz` 处触发相位反转共振，为后续若需扩展短杆域至 `38 mm` 与 `1.50` 增益提供了明确的量化依据。
