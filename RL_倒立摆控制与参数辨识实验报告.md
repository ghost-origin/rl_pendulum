# 直线一级倒立摆 IBP-RLS 与 LQR-ResSAC 残差强化学习控制实验报告

## 1. 实验背景与双分支严格解耦设计

在前期的 PID、状态空间极点配置与 LQR 实验中，线性控制律增益强依赖于摆杆质心距转轴长度 $L$。实验室配套的 1 至 4 号摆杆覆盖 $L \in [0.057,\ 0.110]\ \text{m}$，跨度接近两倍，更换摆杆后需要重新建模整定，且线性反馈在强库仑摩擦与 20 ms 通信延迟下容易出现显著的小车稳态死区偏移与摆角波动。

早期探索版本曾尝试先用时滞增广 LQR 对策略网络做监督预热，再使用 SAC 做强化学习微调。复盘验证表明，当后续微调未能超越初始预热权重时，自动回退保存第 0 轮检查点实质上等同于神经网络拟合 LQR，不能客观体现强化学习的真实增益。为确保实验严谨与零作弊，本仓库通过 Git 将两条技术路线彻底解耦并独立完整训练：

1. **`sac` 分支**，严格执行从零开始的纯随机初始化端到端 SAC 控制，训练全过程不引入任何 LQR、PD 或专家教师先验，仅由在线分部积分辨识器 IBP-RLS 提供实时杆长估计。该分支在 7500 轮触发早停，实现 1 至 4 号全部摆杆 100.0% 稳摆，完整训练曲线与三方控制对照详见独立报告 [RL_纯SAC倒立摆控制与参数辨识实验报告.md](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/RL_纯SAC倒立摆控制与参数辨识实验报告.md)。
2. **`LQR-ResSAC` 分支**，构建真正意义上的物理基底加残差强化学习架构。控制器将解析时滞增广增益调度 LQR 冻结为底座 $u_{\text{base}}$，再由近零初始化的残差 SAC 策略从零学习有界非线性补偿量 $\Delta u_\pi$，最终执行 $u_{\text{total}} = \mathrm{clip}(u_{\text{base}} + \Delta u_\pi,\ -15,\ +15)$。所有实验均在相同随机种子、相同严苛工况下与纯解析 Base LQR 做头对头消融，以客观检验残差策略是否带来实质性能跃升。

---

## 2. 硬件贴合 GPU 并行非线性仿真环境与在线辨识

### 2.1 大角度非线性动力学与硬件域随机化

依据工作区参考模型 [PendulumModel.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/1.直线一级倒立摆2022/6.仿真程序/6.能量自摆起控制仿真实验/PendulumModel.m#L193-L198)，取状态向量 $X = [x,\ \dot{x},\ \theta,\ \dot{\theta}]^T$，小车有效加速度记为 $u_{\text{eff}}$，则直线一级倒立摆的大角度非线性动力学方程为：

$$\ddot{x} = u_{\text{eff}}, \qquad \ddot{\theta} = \frac{3g}{4L}\sin\theta + \frac{3}{4L}u_{\text{eff}}\cos\theta$$

其中 $g = 9.81\ \text{m/s}^2$。实际加速度同时受执行器增益误差、限幅与导轨库仑摩擦影响：

$$u_{\text{eff}} = \mathrm{clip}(k_{\text{gain}} u_{\text{applied}},\ -15,\ +15) - f_c \tanh\left(\frac{\dot{x}}{0.02}\right)$$

在全显存 CUDA 并行环境 [vec_env_ressac.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/gpu_infra/vec_env_ressac.py) 与单杆评测环境 [env_pendulum.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/sim/env_pendulum.py) 中，每个 10 ms 控制步内均采用 5 步四阶龙格库塔积分，子步长 2 ms，域随机化范围严格贴合实验台硬件特性：

| 物理或硬件约束项 | 仿真配置与随机化范围 | 对应真实硬件来源 |
| --- | --- | --- |
| 控制采样周期 $T_s$ | 固定 `0.01 s`，对应 100 Hz | `Start.cpp` 10 ms 定时中断 |
| 并行仿真副本数 $N$ | 64 个倒立摆张量并行于 CUDA | RTX 4060 显存内零拷贝步进与回放 |
| 摆杆长度采样 $L$ | 对数均匀采样 $[0.050,\ 0.120]\ \text{m}$ | 均衡覆盖 1 至 4 号摆杆 57 至 110 mm |
| 通信与驱动延迟 | 随机 1 步或 2 步，即 10 至 20 ms | UDP 通信与伺服驱动响应滞后 |
| 导轨库仑摩擦 $f_c$ | 均匀采样 $[0.0,\ 0.45]\ \text{m/s}^2$ | 同步带张紧力与滑块导轨干摩擦 |
| 执行器增益与限幅 | 增益 $[0.88,\ 1.12]$，限幅 $\pm 15\ \text{m/s}^2$ | 驱动标定偏差与加速度保护上限 |
| 编码器量化与差分 | 小车 $0.09425/4000\ \text{m}$，摆角 $2\pi/4000\ \text{rad}$ | 4000 脉冲光电编码器与后向差分 |
| 初始摆角与导轨保护 | $\theta(0) \sim \mathcal{U}(-0.20,\ +0.20)\ \text{rad}$，越界阈值 $0.45\ \text{rad}$ 或 $0.22\ \text{m}$ | 人工拎摆与安全行程限制 |

### 2.2 默认无偏解析辨识器 IBP-RLS

在未知执行器延迟、强库仑摩擦和增益偏差下，若回归量直接带入控制指令 $u_{\text{cmd}}$，则 $u_{\text{eff}} \neq u_{\text{cmd}}$ 会造成 15 至 19 mm 的系统性杆长偏置。[sysid_analytical.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/sim/sysid_analytical.py) 改用实测小车速度 $\dot{x}$ 对 $\int_{t_{k-W}}^{t_k} \ddot{x}\cos\theta\,d\tau$ 执行一次分部积分，同时消去二阶导数 $\ddot{\theta}$ 与 $\ddot{x}$：

$$\int_{t_{k-W}}^{t_k} \ddot{x}\cos\theta\,d\tau = \Bigl[\dot{x}\cos\theta\Bigr]_{t_{k-W}}^{t_k} + \int_{t_{k-W}}^{t_k} \dot{x}\dot{\theta}\sin\theta\,d\tau$$

由此在 $W = 6$ 步滑窗内构造严格不依赖控制指令、延迟和摩擦的线性回归方程 $y_k = \phi_k \beta$，待估参数为 $\beta = 1/L$：

$$y_k = \dot{\theta}(t_k) - \dot{\theta}(t_{k-W}), \qquad \phi_k = \frac{3}{4}\left(\Bigl[\dot{x}\cos\theta\Bigr]_{t_{k-W}}^{t_k} + \int_{t_{k-W}}^{t_k}\bigl(g\sin\theta + \dot{x}\dot{\theta}\sin\theta\bigr)\,d\tau\right)$$

算法采用遗忘因子 $\lambda = 0.985$ 的标量递推最小二乘律，并在 $|\phi_k| < 0.025$ 时激活零激励死区锁存，使辨识结果在摆杆直立后保持绝对水平无漂移。同时保留持续激励门控训练的神经网络辨识器 `SysIdNet` 作为纯数据驱动对比基准。

---

## 3. LQR-ResSAC 物理基底加残差强化学习架构

### 3.1 冻结解析时滞增广 LQR 基底

在 [lqr_base.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/LQR-ResSAC/lqr_base.py) 中，以含 1 步通信延迟的 5 维增广状态 $s_{\text{aug}} = [x - x_{\text{ref}},\ \dot{x},\ \theta,\ \dot{\theta},\ u_{t-1}]^T$ 构造精确离散模型，取工程平滑权重 $Q = \mathrm{diag}(260,\ 45,\ 900,\ 14,\ 0.2)$、控制代价 $R_u = 8.0$ 与增量平滑代价 $R_{\Delta u} = 2.0$，在 $\beta = 1/L \in [8.0,\ 22.22]\ \text{m}^{-1}$ 的 80 个网格点上用纯 NumPy 迭代求解离散代数黎卡提方程，再对 5 个反馈增益分别拟合关于归一化杆长倒数 $\tilde{\beta}$ 的三次多项式：

$$K_j(\tilde{\beta}) = c_{j0} + c_{j1}\tilde{\beta} + c_{j2}\tilde{\beta}^2 + c_{j3}\tilde{\beta}^3, \qquad j = 1,\dots,5$$

多项式在全杆长区间内的最大拟合误差仅 `0.04284`，支持 $O(1)$ 复杂度 CUDA 批量计算与零工具箱 Simulink 实时查算。该解析基底在整个 SAC 训练期间保持完全冻结，任何时刻均可通过置零 $\Delta u_\pi \equiv 0$ 还原纯解析 Base LQR 基准。

### 3.2 因果扰动观测、位置积分与 10 维残差 Actor

纯状态反馈 LQR 的固有短板在于缺乏非线性库仑摩擦补偿与积分消除静差能力。当导轨存在 $f_c = 0.40\ \text{m/s}^2$ 库仑摩擦时，小车容易停滞于约 62 至 124 mm 的死区位置。为此，[vec_env_ressac.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/gpu_infra/vec_env_ressac.py) 仅利用真实传感器可测信号构造两项因果状态：

1. **因果扰动观测器 $\hat{d}_t$**：利用实测加速度 $a_{\text{meas},t} = (\dot{x}_{m,t} - \dot{x}_{m,t-1}) / T_s$ 与 1 步延迟对应指令 $u_{t-2}$ 的差值做指数平滑滤波，实时感知库仑摩擦、增益失配与额外延迟扰动。
2. **带泄放小车位置积分 $x_{\text{int},t}$**：按 $x_{\text{int},t} = \mathrm{clip}(0.992\,x_{\text{int},t-1} + (x_{q,t} - x_{\text{ref}})T_s,\ -0.15,\ 0.15)$ 递推，为残差策略提供突破静摩擦死区所需的缓慢积分驱动信号。

在 [ressac_agent.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/LQR-ResSAC/ressac_agent.py) 中，残差策略网络 `ResidualGaussianActor` 采用紧凑的单次前向 `10 -> 64 -> 64 -> 1` 全连接 `tanh` 结构，输入 10 维完全因果向量：

$$a_{\text{in},t} = \left[\frac{x - x_{\text{ref}}}{0.20},\ \frac{\dot{x}}{1.0},\ \sin\theta,\ \cos\theta - 1,\ \frac{\dot{\theta}}{5.0},\ \frac{u_{t-1}}{15.0},\ \tilde{\beta}_{\text{RLS}},\ \frac{u_{\text{base},t}}{15.0},\ \frac{\hat{d}_t}{5.0},\ \frac{x_{\text{int},t}}{0.08}\right]$$

输出层权重在 $[-10^{-3},\ 10^{-3}]$ 极小范围初始化，偏置置零，初始策略即精确落在纯解析 Base LQR 附近，残差幅值物理限定在 $\Delta u_\pi \in [-2.5,\ +2.5]\ \text{m/s}^2$。该幅值达到最大库仑摩擦的 5.5 倍，足以彻底克服摩擦死区并补偿 20 ms 延迟相位滞后，同时不会破坏底座 LQR 的核心镇定裕度。非对称双 Critic 采用 `LayerNorm` 稳定的 `15 -> 160 -> 160 -> 1` 结构，训练时额外输入 4 维真实物理参数以加速价值函数收敛，部署时彻底移除。

```mermaid
flowchart LR
    subgraph ENV["GPU 64 并行 10 ms 非线性仿真环境"]
        P["RK4 动力学 / 对数均匀杆长 + 延迟 + 库仑摩擦 + 增益偏差"] --> Q["4000 脉冲编码器量化与差分"]
    end

    Q --> RLS["默认辨识器 IBP-RLS / 6 步分部积分 + 死区锁存"]
    Q --> OBS["因果特征构造 / 扰动观测 d_hat + 泄放积分 x_int"]
    RLS --> LQR["冻结解析 Base LQR / 5x4 三次多项式增益调度"]
    Q --> LQR

    Q --> ACT["10 维残差策略 Actor / 10-64-64-1 tanh / 输出 delta_u"]
    RLS --> ACT
    OBS --> ACT
    LQR --> ACT

    LQR --> SUM["总控制合成 u = clip(u_base + delta_u, -15, 15)"]
    ACT --> SUM
    SUM --> P

    P -.-> BUF["GPU 镜像增强回放池 / 写入原样本与 Z2 镜像样本"]
    BUF -.-> CRIT["非对称 LayerNorm 双 Critic / 延迟 Actor 更新"]
    CRIT -.-> ACT
```

### 3.3 残差强化学习奖励函数逐项设计

在 [vec_env_ressac.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/gpu_infra/vec_env_ressac.py) 与 [train_ressac.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/LQR-ResSAC/train_ressac.py) 中，单步代价函数 $c_t$ 与奖励函数 $r_t$ 严格一致，直指纯解析 Base LQR 在库仑摩擦静差、20 ms 时滞抖动与导轨行程上的真实瓶颈：

$$c_t = 16.0\,\theta_t^2 + 0.30\,\dot{\theta}_t^2 + 32.0\,(x_t - x_{\text{ref}})^2 + 1.60\left(\sqrt{(x_t - x_{\text{ref}})^2 + 10^{-4}} - 0.01\right) + 0.35\,\dot{x}_t^2 + 0.003\,a_t^2 + 0.020\,\Delta a_t^2 + 0.002\,u_{\text{res},t}^2 + 60.0\,\max\bigl(|x_t| - 0.14,\ 0\bigr)^2$$

$$r_t = 2.0 - \operatorname{clip}(c_t,\ 0.0,\ 1.9)$$

当 $|\theta_t| > 0.45\ \text{rad}$ 或 $|x_t| > 0.22\ \text{m}$ 时判定失稳终止，并在当前步奖励基础上额外扣除 `15.0`。各组成项的物理含义与调参依据逐项说明如下：

| 组成项 | 权重与表达式 | 物理作用与设计依据 |
| --- | --- | --- |
| 摆角偏差惩罚 | $16.0\,\theta_t^2$ | 核心镇定主项，直接约束摆杆快速扶正并压低 20 ms 延迟引起的稳态摆角波纹 |
| 摆杆角速度阻尼 | $0.30\,\dot{\theta}_t^2$ | 抑制摆杆过冲与高频摇摆，提升 1 号短杆在强干扰下的相位裕度 |
| 小车位移二次项 | $32.0\,(x_t - x_{\text{ref}})^2$ | 因冻结 LQR 已提供核心稳摆兜底，可大幅提高位移二次权重，强力压缩小车最大行程与偏移 |
| 小车位移 Huber 项 | $1.60\bigl(\sqrt{e_x^2 + 10^{-4}} - 0.01\bigr)$ | 在小误差区近似 $L_1$ 线性梯度，克服二次项在几十毫米处梯度过弱的缺陷，是击破 `0.40 m/s^2` 库仑摩擦死区的关键项 |
| 小车速度阻尼 | $0.35\,\dot{x}_t^2$ | 抑制小车往返拉锯，配合位置项形成过阻尼平滑回中轨迹 |
| 总控制能量正则 | $0.003\,a_t^2$ | 温和限制总加速度幅值，避免不必要的电机电流消耗与执行器饱和 |
| 加速度变化率平滑项 | $0.020\,(a_t - a_{t-1})^2$ | 惩罚相邻 10 ms 步间的控制跳变，滤除 4000 脉冲编码器差分量化噪声导致的锯齿抖振 |
| 残差轻度正则项 | $0.002\,u_{\text{res},t}^2$ | 仅施加极轻的二次惩罚，既防止稳态无意义的残差漂移，又保证补偿 `0.45 m/s^2` 摩擦的代价低至 `0.0004/步`，不压制有效非线性前馈 |
| 导轨软护栏惩罚 | $60.0\,\max(\|x_t\| - 0.14,\ 0)^2$ | 在中心安全区 $\|x_t\| \le 0.14\ \text{m}$ 内恒为零，超出 `140 mm` 后梯度陡增，迫使策略在触及 `220 mm` 硬限位前主动制动 |
| 正存活底薪与截断 | $2.0 - \operatorname{clip}(c_t,\ 0,\ 1.9)$ | 保证任意未失稳步的奖励恒满足 $r_t \ge +0.1$，彻底杜绝抢救瞬态出现大负分而诱发智能体故意早倒逃避扣分的自杀偏置 |
| 越界终止惩罚 | 失稳时追加 `-15.0` | 在导轨撞边或倒杆时施加明确的大负反馈，强化极限工况下的生存边界意识 |

---

## 4. 迭代探索、故障诊断与对称镜像增强机理

在 [train_ressac.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/LQR-ResSAC/train_ressac.py) 的多轮独立完整重训中，我们严格遵循出错先提交存档、另开探索分支重训而不做后训练修补的工程规范，完整记录了从首轮失稳到最终突破的演化路径：

| 迭代版本与分支提交 | 核心策略配置 | 最佳轮次与早停轮次 | 16 组对称评测回报 | 稳态偏移均值 `ss_x_abs` | 稳态摆角均值 `ss_th` | 四杆随机成功率 |
| --- | --- | --- | --- | --- | --- | --- |
| 纯解析 Base LQR 基准 | 冻结增益调度 LQR，残差恒为零 | 零训练基准 | `631.99` | `91.5 mm` | `0.0316 rad` | `100.0%` |
| Run 1 存档 `fe48fb7` | `res_max=4.5`，单侧 `+0.18 rad` 评测，无镜像增强 | `3000 / 10000` | 单侧偏差 | `83.6 至 148.5 mm` | `0.0379 rad` | 仅 `56% 至 92%` |
| 探索分支 A `404623f` | `res_max=2.5`，$Z_2$ 奇对称双前向 Actor，延迟更新，16 组对称评测 | `1500 / 3000` 早停 | `713.48`，净增 `+81.49` | `64.4 mm` | `0.0159 rad` | 全部 `100.0%` |
| 探索分支 B `eb602e6` | `res_max=2.5`，**单次前向 Actor 加 GPU 镜像回放增强**，延迟更新，16 组对称评测 | `1750 / 3250` 早停 | **`749.63`**，净增 **`+117.64`** | **`15.1 mm`** | **`0.0070 rad`** | 全部 **`100.0%`** |

三组对照揭示了两项关键控制与强化学习机理：

1. **首轮失败根因**：Run 1 中 `res_max = 4.5 m/s^2` 过大且热身探索过窄，解冻 Actor 后触发 Critic 分布外外推崩溃；同时早期验证集仅测 `+0.18 rad` 单侧，放任 Actor 形成稳态直流偏置，由于 LQR 位置反馈增益 $K_x \approx 5.7$，仅 $0.8\ \text{m/s}^2$ 直流偏置便将平衡点拉偏 140 mm，导致负角度随机测试大面积越界失败。
2. **镜像回放增强反超结构奇对称的原因**：探索分支 A 虽通过 $\mu(s) = \frac{1}{2}(f(s) - f(Ms))$ 强约束 Actor 零点无偏，但双 Critic 仍基于非镜像数据拟合；探索分支 B 在入池时同步写入原样本 $(s, p, a, r, s')$ 与平面反射镜像样本 $(Ms, p, -a, r, Ms')$，其中 $M$ 仅翻转 8 个奇对称特征并保持 $\cos\theta - 1$ 与 $\tilde{\beta}_{\text{RLS}}$ 不变，相当于让 Actor 与双 Critic 同时获得两倍严格 $Z_2$ 对称数据。最终分支 B 仅用 `220.33 s` 即在 `3250` 轮早停，16 组对称回报达 `749.63`，稳态偏移进一步压低至 `15.1 mm`，同时推理只需单次前向，更利于 Simulink 实时部署，因此直接快进合并为 `LQR-ResSAC` 最终版本。

![LQR-ResSAC GPU 并行训练回报与 SysIdNet 收敛曲线](assets/training_curve.png)

从 `assets/training_curve.png` 可以看到，评测回报在完成热身与 Critic 预拟合后迅速突破 Base LQR 基准线并跃升至 `749.63`，右侧激励门控 `SysIdNet` 的 $1/L$ 辨识 MSE 稳步收敛至 `0.007165`。

---

## 5. 纯解析 Base LQR 与 LQR-ResSAC 头对头消融对比

使用最终合并检查点 [sysid_sac_checkpoint.pt](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/checkpoints/lqr_ressac/sysid_sac_checkpoint.pt)，在完全相同的 25 组随机测试种子、标称 10 ms 工况与严苛 20 ms 延迟叠加 `0.40 m/s^2` 库仑摩擦及 `0.90` 增益工况下，对纯解析 Base LQR 与 `LQR-ResSAC` 进行头对头评测，完整数据来自 [metrics_summary.json](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/checkpoints/lqr_ressac/metrics_summary.json)：

| 摆杆与真实杆长 | 25 组随机成功率 | 25 组随机回报 Base / ResSAC | 25 组稳态偏移 `ss_x_abs` Base / ResSAC | 标称 `+0.18 rad` 调节时间 $t_s$ Base / ResSAC | 严苛 20 ms 调节时间 $t_s$ Base / ResSAC | 严苛 20 ms 稳态偏移 `ss_x_abs` Base / ResSAC | 严苛 20 ms 末段摆角 `ss_th` Base / ResSAC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 号杆 57.0 mm | `100%` / **`100%`** | `727.20` / **`774.05`** | `64.77` / **`9.82 mm`** | `3.64` / **`0.67 s`** | `4.01` / **`0.78 s`** | `124.05` / **`14.72 mm`** | `0.0484` / **`0.0114 rad`** |
| 2 号杆 65.0 mm | `100%` / **`100%`** | `721.74` / **`774.79`** | `64.40` / **`7.83 mm`** | `3.62` / **`0.66 s`** | `4.01` / **`0.79 s`** | `120.90` / **`16.36 mm`** | `0.0470` / **`0.0106 rad`** |
| 3 号杆 89.0 mm | `100%` / **`100%`** | `702.49` / **`774.03`** | `71.16` / **`9.34 mm`** | `1.30` / **`0.68 s`** | `3.96` / **`0.75 s`** | `113.35` / **`22.14 mm`** | `0.0395` / **`0.0065 rad`** |
| 4 号杆 110.0 mm | `100%` / **`100%`** | `714.61` / **`771.73`** | `59.14` / **`13.29 mm`** | `1.28` / **`0.69 s`** | `3.95` / **`0.76 s`** | `110.09` / **`24.57 mm`** | `0.0365` / **`0.0065 rad`** |

![纯解析 Base LQR 与 LQR-ResSAC 在严苛 20 ms 强摩擦工况下的头对头消融对比](assets/ablation_lqr_vs_ressac.png)

结合 `assets/ablation_lqr_vs_ressac.png` 与定量指标，`LQR-ResSAC` 相比纯解析 Base LQR 实现了全指标碾压级增益：

1. **彻底击破库仑摩擦死区**：在 25 组随机测试中，1 至 4 号杆稳态小车偏移由 Base LQR 的 `59.1 至 71.2 mm` 骤降至 **`7.83 至 13.29 mm`**，降幅达 **77.5% 至 87.8%**；在严苛 20 ms 延迟叠加 `0.40` 强摩擦工况下，稳态偏移由 `110.1 至 124.1 mm` 压低至 **`14.72 至 24.57 mm`**，小车最大行程同步缩减近一半。
2. **动态响应提速 5 倍以上且控制更平顺**：标称工况调节时间统一收敛至 **`0.66 至 0.69 s`**，严苛工况由 Base LQR 始终未能完全收敛的 `3.95 至 4.01 s` 缩短至 **`0.75 至 0.79 s`**，严苛末段摆角幅值下降 76% 至 84%，同时严苛工况末段控制标准差 $\sigma_u$ 由 `0.545 至 0.591` 反而降至 **`0.412 至 0.496 m/s^2`**。
3. **残差物理意义清晰可解释**：从消融图底行绿色曲线 $\Delta u_\pi(t)$ 可以清晰看到，残差网络自发学出了两阶段非线性补偿机制。初始 0 至 0.15 s 输出约 `-2.4 m/s^2` 相位超前脉冲以抵消 20 ms 延迟与 0.90 增益衰减；中后段小车往返归零期间，残差随运动方向在 `+0.4` 与 `-0.4 m/s^2` 间精准换向，等效于自适应库仑摩擦前馈与积分补偿。

![LQR-ResSAC 在 1~4 号摆杆上的标称闭环控制曲线](assets/multi_rod_eval.png)

在 MuJoCo 3D 渲染方面，通过 [render_mujoco_gif.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/sim/render_mujoco_gif.py) 在 `assets/` 目录下统一生成了 1 号短杆控制动图 [rod1_mujoco_control.gif](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/assets/rod1_mujoco_control.gif)、2 号杆动图 [rod2_mujoco_control.gif](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/assets/rod2_mujoco_control.gif) 与 1、2、4 号杆串联展示动图 [multi_rod_mujoco_demo.gif](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/assets/multi_rod_mujoco_demo.gif)，仪表板实时显示总控制量、LQR 基底与 ResSAC 残差分解以及双路杆长估计值。

![LQR-ResSAC MuJoCo 3D 渲染预览图 2 号杆](assets/mujoco_preview_rod2.png)

---

## 6. 默认解析 IBP-RLS 与激励门控 SysIdNet 在线辨识对比

![默认 IBP-RLS 与激励门控 SysIdNet 四杆在线杆长辨识对比](assets/sysid_comparison.png)

由 `assets/sysid_comparison.png` 与实测数据可见，在 `LQR-ResSAC` 闭环控制激励下，默认解析辨识器 IBP-RLS 在严苛 20 ms 强摩擦工况下的 1 至 4 号杆最终杆长误差仅为 **`0.748`、`0.210`、`0.316` 与 `0.763 mm`**，全部在 0.15 s 内完成锁定并在后段保持零漂移。作为纯黑箱对比基准的激励门控 `SysIdNet` 在标称工况误差为 `0.062 至 3.126 mm`，严苛工况为 `3.266 至 7.730 mm`，同样彻底消除了稳态漂移。两者的分工十分明确：默认 IBP-RLS 凭借物理结构不变性实现亚毫米级辨识并稳定驱动 LQR 基底与残差策略，而 `SysIdNet` 验证了持续激励门控对数据驱动系统辨识的关键作用。

---

## 7. 双分支横向总评与零工具箱 Simulink 部署验证

### 7.1 `sac` 纯强化学习分支与 `LQR-ResSAC` 残差分支客观对比

两条独立 Git 分支在相同硬件物理约束与同一块 RTX 4060 显卡上各自从零训练至自动早停，形成清晰的工程权衡对照：

| 对比维度 | `sac` 分支 `de489da`，纯从零开始端到端 SAC | `LQR-ResSAC` 分支 `eb602e6`，解析 Base LQR 加残差 SAC |
| --- | --- | --- |
| 是否含控制先验 | 零 LQR、零 PD、零教师，100% 随机初始化 | 冻结解析时滞增广 LQR 基底，残差策略零先验从零学习 |
| 训练收敛速度与耗时 | `7500` 轮早停，最佳 `6000` 轮，耗时 `945.93 s` | `3250` 轮早停，最佳 `1750` 轮，耗时 `220.33 s`，快 **4.3 倍** |
| 四杆随机成功率与严苛通过率 | 全部 `100.0%`，严苛 `4/4` 全通过 | 全部 `100.0%`，严苛 `4/4` 与对称 `16/16` 全通过 |
| 标称调节时间 $t_s$ 范围 | `0.90 至 3.00 s` | **`0.66 至 0.69 s`** |
| 严苛 20 ms 稳态偏移 `ss_x` | `3.04 至 119.96 mm` | **`14.72 至 24.57 mm`**，跨杆一致性显著更高 |
| 严苛 20 ms 调节时间 $t_s$ | `2.08 至 4.01 s` | **`0.75 至 0.79 s`** |
| 默认 IBP-RLS 严苛辨识误差 | `0.08 至 0.30 mm` | `0.21 至 0.76 mm`，均达亚毫米级 |
| 适用工程定位 | 验证无模型强化学习纯端到端镇定与泛化能力极限 | **推荐实机部署方案**，兼具物理稳定保底、极快训练与高精度抗摩擦回中 |

### 7.2 零工具箱 Simulink 代码导出与数值一致性验证

运行 [export_ressac_simulink.py](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/LQR-ResSAC/export_ressac_simulink.py) 将 IBP-RLS、5x4 三次多项式 Base LQR、含 1 步时滞对齐 `prev_a2` 的因果扰动观测器、泄放积分器与 10 维单次前向残差 Actor 完整打包为独立 MATLAB 函数 [rl_controller_lqr_ressac.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_LQR_ResSAC/rl_controller_lqr_ressac.m) 及权重归档 [rl_policy_weights.npz](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/checkpoints/lqr_ressac/rl_policy_weights.npz)。

实测 50 组随机状态与随机杆长验证结果如下：
- 10 维残差 Actor 纯矩阵推理与 PyTorch 前向最大误差：**`2.384e-07`**；
- 含 Base LQR 多项式增益调度与残差合成的完整控制律最大误差：**`2.384e-07`**，远优于 $10^{-5}$ 工程精度要求；
- 导出函数体积仅 `59,140` 字节，不依赖任何 Deep Learning Toolbox 或 Control System Toolbox，可直接嵌入 `Pendulum.slx` 的 10 ms 离散控制器模块，并同步输出 `[acc, L_hat, u_base, u_res]` 四路信号便于示波器在线监控底座与残差贡献。


---

## 8. 前海格致实物闭环验证与 `Pure SAC Sim2Real v2` 同台实测对比

### 8.1 `LQR-ResSAC` 实物 32.08 s 持续稳摆与控制量分解

将 [Pendulum_LQR_ResSAC_R2017a.slx](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_LQR_ResSAC/Pendulum_LQR_ResSAC_R2017a.slx) 直接部署到前海格致便携型直线一级倒立摆实物平台，采样与控制周期由官方 `Start.mexw64` 多媒体硬件定时器严格锁定 `10 ms`，完整九通道日志保存于 [ControlLog_LQR_ResSAC.mat](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/data/LQR-ResSAC/ControlLog_LQR_ResSAC.mat)，并通过 [plot_hardware_experiments.m](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/plot_hardware_experiments.m) 完成真实时间轴重建与指标提取：

- **连续稳摆时长**：手扶松开后一次性连续稳摆 **`32.08 s`**，全程无跌落，直至人工手动停止仿真。
- **摆角与小车回中精度**：稳态段摆角均方根仅 **`0.0172 rad`**，折合 **`0.98°`**，最大摆角幅值 **`0.0817 rad`**；小车位移紧紧锁定在 **`20.3 ± 10.2 mm`**，全局最大行程 **`103.1 mm`**，不到导轨限位的一半。
- **在线 `IBP-RLS` 杆长辨识**：手扶入区初期受外力瞬态影响，接管后在约 `1.0 s` 内快速收敛并全程稳定于中位值 **`74.63 mm`**，验证了实机环境下物理结构辨识器的鲁棒锁定能力。
- **基底与残差协同机制**：稳态段 `LQR` 基底控制量 `u_base` 的 RMS 为 **`1.502 m/s^2`**，残差策略 `u_res` 的 RMS 为 **`0.974 m/s^2`**，幅值严格受限于 `±2.49 m/s^2`，占总稳态控制幅值贡献的 **`39.3%`**，在实机同步带摩擦与 20 ms 延迟条件下持续提供相位超前与抗死区补偿。

![LQR-ResSAC 前海格致实物 32.08 s 闭环稳摆与控制量分解曲线](assets/real_hardware_lqr_ressac.png)

### 8.2 实物同台三方案定量对比

在同一台前海格致倒立摆硬件上，依次实测了旧版纯 SAC、[Pendulum_PureSAC_Sim2Real_v2_R2017a.slx](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/src/simulink/Pendulum_PureSAC_Sim2Real_v2/Pendulum_PureSAC_Sim2Real_v2_R2017a.slx) 与 `LQR-ResSAC`，汇总实机数据 [hardware_metrics_summary.csv](file:///C:/Users/77665/Desktop/learning_notes/source_material/自动控制综合实验2/rl_pendulum_demo/data/hardware_metrics_summary.csv) 如下：

| 实机控制方案 | 连续稳摆时长 | 稳态摆角 RMS / 峰值 | 小车稳态位移 / 峰值 | 稳态控制标准差 $\sigma_u$ / 峰值 | 接管瞬间 $L_{\text{take}}$ | 实机工程评价 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| 旧版纯 SAC | `0.69 s` | `0.1021 rad` / `0.2356 rad` | `-92.1 ± 45.6 mm` / `169.0 mm` | `11.789` / `14.84 m/s^2` | `169.68 mm` | 未建同步带与延迟模型，8 Hz 极限环跌落 |
| `Pure SAC Sim2Real v2` | `8.91 s` | `0.0599 rad` / `0.2498 rad` | `17.5 ± 94.0 mm` / `149.8 mm` | **`1.725`** / **`9.26 m/s^2`** | **`75.00 mm`** | 零先验成功实机稳摆，控制输出最柔顺，末段慢漂触及侧限 |
| **`LQR-ResSAC`** | **`32.08 s`** | **`0.0172 rad`** / **`0.0817 rad`** | **`20.3 ± 10.2 mm`** / **`103.1 mm`** | `2.358` / `15.00 m/s^2` | `200.00 mm` | **综合实机最优，摆角稳态误差低于 1°，小车紧锁中心无漂移** |

![LQR-ResSAC 与 Pure SAC Sim2Real v2 前海格致实物同台对比曲线](assets/real_hardware_lqr_ressac_vs_pure_sac_v2.png)

综合实机同台对比可见：经过同步带死区、Stribeck 摩擦、杆件柔度与 20 至 30 ms 时滞降阶建模后，纯从零 8 维 SAC 已成功突破 Sim2Real 鸿沟并在真实倒立摆上实现比 `LQR-ResSAC` 更柔顺的 `1.725 m/s^2` 低抖振控制；而 `LQR-ResSAC` 凭借解析基底提供的全局相位保底与残差摩擦补偿，在实机摆角精度、回中紧凑度与长时间无漂移稳摆方面仍然保持显著工程优势，两者共同验证了物理机理建模与强化学习结合的完整闭环价值。
