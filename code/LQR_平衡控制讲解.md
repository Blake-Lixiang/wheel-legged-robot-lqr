# 轮腿机器人 LQR 平衡控制：从公式到代码

> 对应文献：夏浩《双足轮腿机器人高动态跳跃越障控制研究》
> - 3.4 节：双轮二阶倒立摆建模
> - 4.4.1 节：基于 LQR 的运动控制器（式 4.16–4.26）
>
> 对应代码：`code/lqr_balance.py`
> 对应模型：`code/assets/robot.xml`

---

## 0. 先定位：LQR 在控制框架里到底管什么

轮腿机器人的控制通常是分层的：

```
用户指令  →  规划层  →  控制器层  →  电机
                         ├─ 平衡环（LQR，输出轮子力矩）
                         ├─ 腿长/腿角环（PD 或 VMC，输出髋/膝力矩）
                         ├─ 转向环（左右轮差速）
                         └─ 状态估计（IMU + 编码器 + 卡尔曼滤波）
```

**LQR 不是“让机器人站住”的全部**。它只负责“根据当前姿态和位置，算出轮子应该出多大力矩”。腿的髋/膝由内环 PD（或论文里的 VMC）保持；转向由左右轮差速完成。

本文先实现最小可运行版：

- **平衡环**：4 状态 LQR，输出左右轮总力矩；
- **腿姿态环**：髋/膝 PD + 重力前馈，保持腿长和腿角；
- **不做**：转向、腿长主动调节、跳跃。

先把这一路跑通，再扩展到论文的 8 状态/3 输入。

---

## 1. 选状态：为什么是 `[θ, θ̇, p, ṗ]`

我们先把机器人看成一个**轮式倒立摆**：

```
        trunk（机体）
          │
          │ 腿（这里先当成刚性杆）
          │
        ○ ○  两个轮子
```

状态取：

\[
x = \begin{bmatrix}
\theta \\ \dot\theta \\ p \\ \dot p
\end{bmatrix}
\]

| 符号 | 含义 | 单位 | 正方向 |
|---|---|---|---|
| \(\theta\) | 机体俯仰角 | rad | 前倾为正（车头向下） |
| \(\dot\theta\) | 俯仰角速度 | rad/s | 与 \(\theta\) 同向 |
| \(p\) | 轮轴水平位置 | m | 前进为正 |
| \(\dot p\) | 轮轴水平速度 | m/s | 前进为正 |

控制量：

\[
u = \tau_w
\]

\(\tau_w\) 是**左右两个轮子的总力矩**，每个轮子分 \(\tau_w/2\)。

> 为什么不用关节角做状态？
> 因为平衡环只关心“整车倒立摆”的俯仰和前后运动；髋/膝由内环 PD 管住。等你要做腿长主动调节、跳跃时，再把腿长 \(L\) 加进状态，或者像论文一样对 \(K(L)\) 做调度。

### 符号约定（很重要）

在 `robot.xml` 里：

- 俯仰轴是 **y 轴**；
- 正的轮力矩 \(\tau_w>0\) 会让轮子产生向 \(+x\) 的驱动力，同时给机体一个 \(-y\) 的反作用力矩，也就是**把机体往后推（\(\theta\) 减小）**；
- 所以“前倾（\(\theta>0\)）时，要加正轮力矩把轮子赶到身体下面”，这是 LQR 增益符号的物理来源。

---

## 2. 建模：轮式倒立摆的动力学

### 2.1 参数

| 符号 | 含义 |
|---|---|
| \(m_b\) | 除轮子外的机体质量（trunk + 大腿 + 小腿） |
| \(m_w\) | 两个轮子的总质量 |
| \(l\) | 机体质心到轮轴的高度 |
| \(I_b\) | 机体（不含轮子）绕轮轴 y 轴的转动惯量（已含平行轴项） |
| \(I_w\) | 两个轮子绕各自 y 轴的转动惯量之和 |
| \(r\) | 轮半径 |
| \(g\) | 重力加速度 |

在 `knee=0.5 rad` 时，代码从 MuJoCo 自动算出：

```
m_b   = 8.064 kg
m_w   = 2.586 kg
l     = 0.2841 m
I_b   = 1.2870 kg·m²
I_w   = 0.006336 kg·m²
r     = 0.07 m
```

### 2.2 拉格朗日方程

取广义坐标 \(p,\theta\)。机体质心位置：

\[
x_c = p + l\sin\theta,\qquad z_c = r + l\cos\theta
\]

动能和势能：

\[
T = \frac12\left(m_b+m_w+\frac{I_w}{r^2}\right)\dot p^2
  + m_b l\,\dot p\dot\theta\cos\theta
  + \frac12 I_b\dot\theta^2
\]

\[
V = m_b g l\cos\theta
\]

对 \(p,\theta\) 做拉格朗日方程，并在 \(\theta=0,\dot\theta=0\) 附近线性化，得到：

\[
M_{\text{eff}}\,\ddot p + m_b l\,\ddot\theta = \frac{\tau_w}{r}
\]

\[
I_b\,\ddot\theta + m_b l\,\ddot p - m_b g l\,\theta = 0
\]

其中

\[
M_{\text{eff}} = m_b+m_w+\frac{I_w}{r^2}
\]

### 2.3 解出 \(\ddot\theta,\ddot p\)

记

\[
D = I_b - \frac{(m_b l)^2}{M_{\text{eff}}}
\]

则

\[
\ddot\theta = \frac{m_b g l}{D}\theta
             - \frac{m_b l}{M_{\text{eff}} r D}\tau_w
\]

\[
\ddot p = -\frac{m_b^2 g l^2}{M_{\text{eff}} D}\theta
          + \frac{1}{M_{\text{eff}} r}
            \left(1+\frac{(m_b l)^2}{M_{\text{eff}} D}\right)\tau_w
\]

写成状态空间：

\[
\dot x = A x + B u
\]

\[
A =
\begin{bmatrix}
0 & 1 & 0 & 0\\
\dfrac{m_b g l}{D} & 0 & 0 & 0\\
0 & 0 & 0 & 1\\
-\dfrac{m_b^2 g l^2}{M_{\text{eff}} D} & 0 & 0 & 0
\end{bmatrix},
\quad
B =
\begin{bmatrix}
0\\
-\dfrac{m_b l}{M_{\text{eff}} r D}\\
0\\
\dfrac{1}{M_{\text{eff}} r}\left(1+\dfrac{(m_b l)^2}{M_{\text{eff}} D}\right)
\end{bmatrix}
\]

代入你的模型（`knee=0.5`）：

```
A = [[ 0,      1,  0,  0],
     [26.5278, 0,  0,  0],
     [ 0,      0,  0,  1],
     [-5.0896, 0,  0,  0]]

B = [[ 0     ],
     [-3.2346],
     [ 0     ],
     [ 1.8167]]
```

开环特征值：

```
0, 0, ±5.1505
```

`+5.1505` 就是那个不稳定的倒立摆极点；LQR 的任务就是把它压到左半平面。

---

## 3. LQR：从代价函数到 K

### 3.1 连续形式

\[
J = \int_0^\infty \left(x^T Q x + u^T R u\right)dt
\]

约束：

\[
\dot x = A x + B u
\]

最优控制：

\[
u = -K(x-x_{\text{ref}})
\]

其中 \(P\) 是代数 Riccati 方程的解：

\[
A^T P + P A - P B R^{-1}B^T P + Q = 0
\]

\[
K = R^{-1}B^T P
\]

### 3.2 代码用的是离散形式

控制器实际以 \(dt=0.002\) s（500 Hz）运行，所以代码里先离散化：

\[
A_d = I + A\,dt,\qquad B_d = B\,dt
\]

然后迭代求解离散 Riccati 方程：

\[
P_{k+1} = A_d^T P_k A_d
        - A_d^T P_k B_d
          \left(R+B_d^T P_k B_d\right)^{-1}
          B_d^T P_k A_d
        + Q
\]

收敛后：

\[
K = \left(R+B_d^T P B_d\right)^{-1}B_d^T P A_d
\]

这段就是 `solve_discrete_lqr()`，只用 NumPy，不需要 scipy。

### 3.3 本次参数下的 K

取

\[
Q=\operatorname{diag}(100,1,100,10),\qquad R=1
\]

得到：

```
K = [-49.8287, -11.0296, -9.8198, -9.6525]
```

控制量：

\[
\tau_w = -K(x-x_{\text{ref}})
\]

闭环极点：

```
-6.86 ± 1.69j
-2.21 ± 1.17j
```

都在左半平面，所以闭环稳定。

> 注意：\(K\) 的数值和你的质量、腿长、轮半径强相关。换了 URDF/腿长，要重新算 \(A,B,K\)。论文也是这么做的：在腿长 0.10–0.40 m 内每隔 0.01 m 算一次 \(K\)，再用三次多项式拟合 \(K(L)\)（式 4.26）。

---

## 4. 代码逐段讲解

文件：`code/lqr_balance.py`

### 4.1 读模型、摆站立姿态

`Robot.set_standing_pose()`：

- 大腿 = 小腿 = 0.2 m；
- 取髋角 \(q_{\text{hip}}=-k/2\)、膝角 \(q_{\text{knee}}=k\)，这样轮心正好在髋关节正下方；
- 腿的竖直长度：

\[
L=2\times 0.2\cos(k/2)
\]

- trunk 高度：

\[
z_0 = r + L + 0.06
\]

其中 0.06 m 是 trunk 原点到 hip 关节的偏移。

### 4.2 从 MuJoCo 自动算物理参数

`compute_parameters()` 不手填质量，而是直接读模型：

- `m.body_subtreemass[trunk]` 得到总质量；
- `m.body_mass[wheel]` 得到轮子质量；
- `d.subtree_com[trunk]` 得到整机质心；
- 对 trunk/大腿/小腿的 `body_inertia` 做平行轴定理，得到 \(I_b\)；
- 轮子按圆柱算 \(I_w=\frac12 m r^2\)。

这样你换 URDF/XML 后，参数会自动更新。

### 4.3 建 A、B，解 K

```python
params = compute_parameters(robot, knee)
A, B = params["A"], params["B"]
Ad, Bd = discretize(A, B, dt)
K, P, it = solve_discrete_lqr(Ad, Bd, Q, R)
```

### 4.4 状态测量

`Robot.get_state()`：

```python
R = d.xmat[trunk].reshape(3, 3)
theta = asin(-R[2, 0])      # 平面运动下的俯仰角
theta_dot = d.qvel[4]       # 自由关节 y 角速度
p = 0.5 * (wheel_L_x + wheel_R_x)
p_dot = 0.5 * (wheel_L_vx + wheel_R_vx)
```

几个容易踩的坑：

- `mj_objectVelocity()` 返回顺序是 **`[角速度(3), 线速度(3)]`**，线速度取 `[3:6]`；
- 自由关节的 `qvel[3:6]` 是角速度，平面运动下 `qvel[4]` 就是俯仰角速度；
- 如果你以后做三维，`theta` 和 `theta_dot` 要做坐标变换，不能直接这样取。

### 4.5 腿 PD + LQR 轮力矩

```python
# 腿：PD + 重力前馈
tau_hip  = kp_h * (hip_ref  - q_hip)  - kd_h * qd_hip  + ff_hip
tau_knee = kp_k * (knee_ref - q_knee) - kd_k * qd_knee + ff_knee

# 平衡：LQR
tau_w = -K @ (x - x_ref)

# 左右轮平均分
d.ctrl[:] = [tau_hip_L, tau_knee_L, tau_w/2,
             tau_hip_R, tau_knee_R, tau_w/2]
```

`ff_hip/ff_knee` 是平衡点处的 `qfrc_bias`，相当于重力前馈，能明显减小腿的静差。

### 4.6 仿真循环

每个控制周期：

1. 读状态 \(x\)；
2. 算 \(\tau_w=-K(x-x_{\text{ref}})\)；
3. 算腿 PD；
4. 限幅、写 `d.ctrl`；
5. 可选加推力 \(F\)；
6. `mj_step()`；
7. 记录。

代码里轮子总力矩限幅 ±20 Nm，每个轮子 ±10 Nm；髋 ±25 Nm，膝 ±6 Nm，和 XML 的 `ctrlrange` 一致。

---

## 5. 怎么运行、看什么

### 5.1 基本运行

```bash
# 无 viewer，跑 8 s
python code/lqr_balance.py --duration 8

# 打开 viewer（当前 --duration 默认 0，会一直运行到关闭窗口）
python code/lqr_balance.py --viewer
```

运行结束后默认只保存：

- `code/lqr_balance_log.csv`：原始日志；
- `code/lqr_balance_meta.json`：theta_trim、knee、Q/R 等元数据。

**默认不生成图像。** 想看图时单独运行：

```bash
python code/plot_lqr_log.py
```

也可以让仿真结束时顺便画图：

```bash
python code/lqr_balance.py --duration 8 --plot
```

`plot_lqr_log.py` 的常用参数：

```bash
# 默认同时生成完整五联图和四状态 actual/target 对比图
python code/plot_lqr_log.py

# 只画四状态 actual/target 对比图
python code/plot_lqr_log.py --mode ref

# 只画完整五联图（含轮力矩）
python code/plot_lqr_log.py --mode default

python code/plot_lqr_log.py --show
python code/plot_lqr_log.py --out code/my_result.png
python code/plot_lqr_log.py --theta-trim -0.03
```

两张图的内容：

- `lqr_balance_result.png`：完整五联图
  1. 俯仰角 actual vs target
  2. 俯仰角速度 actual vs target
  3. 位置 x actual vs target
  4. 速度 v actual vs target
  5. 轮力矩
- `lqr_balance_ref.png`：四状态 actual/target 对比（不含轮力矩）

目标值默认是：

- 俯仰角：`theta_trim`
- 俯仰角速度：0
- 位置：0
- 速度：0

如果以后有非零目标，可以传：

```bash
python code/plot_lqr_log.py --theta-dot-ref 0.05 --p-ref 0.2 --v-ref 0.1
```

图里的灰色虚线是扰动时刻，默认从 `lqr_balance_meta.json` 读取 `push_start`；也可以手动指定：

```bash
python code/plot_lqr_log.py --push-start 3.0
```

默认场景：

- 初始俯仰 0.06 rad（约 3.4°）；
- 3.0 s 时在 trunk 上施加 30 N、持续 0.1 s 的水平推力；
- 仿真 8 s。

预期结果（本次实测）：

```
max |pitch| = 7.87 deg
max |x|     = 0.230 m
max |tau_w| = 5.43 Nm
final pitch = -1.69 deg
final x     = -0.003 m
```

曲线含义：

- 0–1 s：初始倾斜被拉回；
- 3–4 s：推力让机器人前后晃一下，LQR 把它拉回；
- 4–8 s：俯仰回到平衡点，位置回到 0 附近，轮力矩衰减到 0。

### 5.2 自动标定俯仰平衡点

```bash
python code/lqr_balance.py --auto-trim
```

因为质心略在轮轴前方，机器人静止时会有一个很小的前倾/后倾平衡角（本例约 \(-0.03\) rad）。`--auto-trim` 会先以 `theta_ref=0` 跑 3 s，读出稳定后的俯仰角，再把它作为正式仿真的 `theta_ref`。换腿长/换模型时建议加上。

### 5.3 换腿长

```bash
python code/lqr_balance.py --knee 0.7 --auto-trim
```

腿长变了，质量分布、\(l\)、\(I_b\)、\(A,B,K\) 都会变，所以代码每次都会重新算。这正是论文要对 \(K(L)\) 做调度的原因。

### 5.4 在 MuJoCo 里实时看机器人动起来

最直观的方式是打开 MuJoCo viewer：

```bash
python code/lqr_balance.py --viewer
```

窗口里的操作：

- 鼠标左键拖动：旋转视角
- 鼠标右键拖动：平移
- 滚轮：缩放
- 镜头默认跟随 trunk，机器人前后移动时不会跑出画面
- **按键盘 ← / →：给机器人一个 50 N、0.10 s 的水平推力**
- **或在左侧 Perturb 面板勾选后，用鼠标拖拽 trunk 施加外力**

常用组合：

```bash
# 慢放，方便看俯仰和轮子怎么动
python code/lqr_balance.py --viewer --speed 0.5

# 仿真结束后保持窗口，方便看最终姿态
python code/lqr_balance.py --viewer --hold

# 看初始 0.1 rad 倾斜 + 50N 推力下的恢复过程
python code/lqr_balance.py --viewer --pitch0 0.1 --push 50 --duration 10

# 一直运行，直到你关闭 viewer 窗口（适合手动按 ←/→ 推）
python code/lqr_balance.py --viewer --duration 0 --push 0
```

如果报：

```
ModuleNotFoundError: No module named 'glfw'
```

说明你的 Python 环境缺 MuJoCo viewer 的窗口依赖，执行：

```bash
python -m pip install glfw
```

当前工作区的 `code/.deps` 里已经放了一份 glfw，脚本会自动把它加入模块搜索路径；如果你删掉这个目录，就按上面的命令在 `(mujoco)` 环境里安装。

`--viewer` 只影响可视化，不影响控制器；不加 `--viewer` 时仍然是 headless 仿真，会正常保存 CSV 和元数据；需要图时再运行 `plot_lqr_log.py`。

### 5.5 想默认一直运行，不想每次写 `--duration 0`

可以。把 `lqr_balance.py` 里这一行的默认值改掉：

```python
# 改前
parser.add_argument("--duration", type=float, default=8.0, ...)

# 改后
parser.add_argument("--duration", type=float, default=0.0, ...)
```

然后运行：

```bash
python code/lqr_balance.py --viewer
```

它就会一直运行，直到你关闭 viewer 窗口。

注意：

- **必须带 `--viewer`**。如果 `duration<=0` 又没有 viewer，脚本会报错，因为无限 headless 仿真会一直算下去。
- 如果 viewer 打开失败、自动退回 headless，脚本会打印警告并临时改回 8 s，避免卡死。
- 跌倒检测仍然有效：`|pitch| > 1.2 rad` 或 trunk 高度 < 0.15 m 时会提前停止；想让它跌倒后也继续跑，需要改这一段阈值。

### 5.6 暂停、继续、重置、Reload

`launch_passive` 模式下，viewer 不自己步进物理，物理是由 Python 控制循环推动的。所以：

| 操作 | 是否支持 | 说明 |
|---|---|---|
| 暂停 / 继续 | 支持 | 按 `P`；viewer 自带的按钮在 passive 下禁用 |
| 重置到初始姿态 | 支持 | 按 `O` |
| 单步 | 暂未实现 | 需要的话可以加一个 `S` 键 |
| Reload（重新加载 XML） | 不支持 | 会换掉 viewer 内部的 model/data，和 Python 循环不同步 |

暂停的实现方式是读取 viewer 的 `sim.run` 标志：

```python
if viewer is not None and viewer_paused(viewer):
    viewer.sync()
    time.sleep(0.02)
    continue
```

`P` 会切换 viewer 的 `sim.run` 标志，控制循环读它来决定是否暂停。  
注意：viewer 自带的 `Pause/Run` 按钮在 passive 模式下是灰的、点不了；请用 `P`。

重置 `O` 做的是：

- 把 qpos 重新摆到站立姿态；
- qvel 清零；
- 清空日志和仿真时间；
- 不清空 Q/R，也不重新读 XML。

如果你改了 Q/R 或 XML，请直接重启脚本；`Reload` 按钮不要用。

### 5.7 MuJoCo 自带的 Simulation 面板为什么点不了

你截图里的 `Pause / Run / Reset / Reload` 是 MuJoCo viewer 自带的 Simulation 面板。

在 `launch_passive` 模式下，这个面板会被 **C++ 层直接禁用**：

- viewer 只负责渲染；
- 物理步进由我们的 Python 循环调用 `mj_step`；
- 面板按钮控制的是 viewer 自己的物理线程，而 passive 模式没有这个线程。

所以这些按钮不是“坏了”，而是设计上就不接我们的控制循环。Python 这边也没有开关能把它们点亮。

### 替代方案：独立按钮面板

运行：

```bash
python code/lqr_balance.py --viewer
```

会额外打开一个 Tkinter 小窗口，里面有可点击的：

- `Pause / Resume`
- `Reset`
- `Push ←`
- `Push →`
- `Quit`

状态栏会显示 `RUNNING` 或 `PAUSED`。

键盘仍然可用：

- `P`：暂停/继续
- `O`：重置
- `←` / `→`：推力
- 关闭 viewer：退出

### 为什么 Reload 仍然不行

`Reload` 会在 viewer 内部重新加载 XML，可能换掉 model/data；而 Python 控制循环还拿着旧的 `robot.model` / `robot.data`，两边会不同步。

所以：

- 重置机器人状态：用 `Reset` 或 `O`；
- 改 XML、改 Q/R、改控制参数：停止脚本，重新运行。

如果你一定要用 MuJoCo 自带的 `Pause / Run / Reset / Reload` 按钮，需要改成非 passive 的 `mujoco.viewer.launch`，让 viewer 自己跑物理，再把 LQR 控制器放到另一个线程里。这样按钮能用，但控制时序和线程同步会复杂很多，不适合这个教学版本。

### 5.8 加大扰动

```bash
python code/lqr_balance.py --pitch0 0.10 --push 50
```

如果推力太大，轮子力矩会饱和，机器人可能跌倒；这时候要加大 \(R\)（让控制更温和）或检查执行器限幅。

---

## 6. Q/R 怎么调

### 6.1 物理意义

- \(Q=\operatorname{diag}(q_\theta,q_{\dot\theta},q_p,q_{\dot p})\)：越大的项，越希望对应状态快速回到 0；
- \(R\)：越大，越“舍不得”用力矩，响应变慢但更省力、更不容易饱和。

论文式 (4.25) 的取值可以作为“量级参考”：

\[
Q \approx \operatorname{diag}(1000,100,1200,200,6500,20,200,10),
\qquad
R = \operatorname{diag}(6,6,6)
\]

（论文的 Q 基本是对角阵，但 Q34 位置有一个很小的 1；可以忽略，也可以保留。）
注意它的状态是 8 维、输入是 3 维，和我们的 4 状态模型不是同一套量纲，**不要直接照抄**。

### 6.2 本次的起点

```
Q = diag(100, 1, 100, 10)
R = 1
```

含义：

- 俯仰误差 0.1 rad 的代价 ≈ 1；
- 位置误差 0.1 m 的代价 ≈ 1；
- 力矩 1 Nm 的代价 = 1。

### 6.3 现象 → 调整

| 现象 | 调整 |
|---|---|
| 俯仰来回振荡 | 增大 \(R\)，或减小 \(q_\theta\) |
| 恢复太慢、要倒了才出力 | 减小 \(R\)，或增大 \(q_\theta\) |
| 位置漂移大 | 增大 \(q_p\)，或加位置积分 |
| 轮子力矩经常饱和 | 增大 \(R\) |
| 腿抖动/异响 | 降低腿 PD 增益，或增大轮子 \(R\) |
| 静止时有一个固定倾角 | 标定 `theta_trim`，或加俯仰积分 |

> 不要直接抄论文式 (4.25) 的 Q/R。论文的状态量是 8 维、输入是 3 维，单位和我们的 4 状态模型不同；照抄数值通常不会得到同样的响应。

### 6.4 直接用命令行改 Q/R

`lqr_balance.py` 已经支持 `--q` 和 `--r`：

```powershell
python code/lqr_balance.py --duration 8 --q 500 20 100 10 --r 1
```

四个 Q 依次是：

```text
Q_TH  Q_THD  Q_P  Q_VD
俯仰  俯仰角速度  位置  速度
```

想同时出图：

```powershell
python code/lqr_balance.py --duration 8 --q 500 20 100 10 --r 1 --plot
```

想永久改默认值，就改 `lqr_balance.py` 里这两行：

```python
parser.add_argument("--q", type=float, nargs=4,
                    default=[100.0, 1.0, 100.0, 10.0], ...)
parser.add_argument("--r", type=float, default=1.0, ...)
```

### 6.5 批量对比：`tune_qr.py`

新增了：

```text
code/tune_qr.py
```

运行：

```powershell
python code/tune_qr.py --duration 8
```

它会：

- 依次跑 `CANDIDATES` 里的多组 Q/R；
- 保存每组日志到 `code/qr_runs/<name>.csv`；
- 保存指标汇总 `code/qr_runs/summary.csv`；
- 生成对比图 `code/qr_runs/compare.png`，包含 5 个面板：
  1. 俯仰角（目标 `theta_trim`）
  2. 俯仰角速度（目标 0）
  3. 位置 x（目标 0）
  4. 速度 v（目标 0）
  5. 轮力矩
  图中灰色虚线标出扰动时刻（默认 3 s）。

想改候选，直接编辑 `tune_qr.py` 顶部：

```python
CANDIDATES = [
    ("default",      (100.0,  1.0, 100.0, 10.0), 1.0),
    ("pitch_stiff",  (300.0, 10.0, 100.0, 10.0), 1.0),
    ...
]
```

### 6.6 本轮对比结果

场景：`knee=0.5`、初始俯仰 0.06 rad、3 s 推 30 N、8 s。

| 方案 | Q = [θ, θ̇, p, ṗ] | R | max偏差 | RMS | 调节时间 | max x | max τ |
|---|---|---:|---:|---:|---:|---:|---:|
| default | 100,1,100,10 | 1.0 | 6.15° | 1.90° | 5.49 s | 0.23 m | 5.43 Nm |
| pitch_stiff | 300,10,100,10 | 1.0 | 5.44° | 1.75° | 5.51 s | 0.23 m | 5.42 Nm |
| pitch_damped | 100,20,100,10 | 1.0 | 5.43° | 1.80° | 5.65 s | 0.23 m | 5.34 Nm |
| pos_strong | 100,1,500,30 | 1.0 | 6.94° | 1.94° | 5.15 s | 0.20 m | 6.77 Nm |
| gentle | 100,1,100,10 | 3.0 | 5.82° | 1.96° | 5.86 s | 0.27 m | 4.86 Nm |
| aggressive | 300,10,300,30 | 0.5 | 6.10° | 1.76° | 5.15 s | 0.19 m | 8.49 Nm |
| balanced | 300,10,300,30 | 1.0 | 6.10° | 1.80° | 5.27 s | 0.21 m | 6.54 Nm |
| balanced_soft | 300,20,200,20 | 1.5 | 5.67° | 1.79° | 5.50 s | 0.22 m | 5.49 Nm |
| **pitch_focus** | **500,20,100,10** | **1.0** | **5.16°** | **1.65°** | **4.37 s** | 0.23 m | **5.45 Nm** |

结论：

- **最推荐先试**：`Q=(500,20,100,10), R=1`  
  俯仰偏差、RMS、调节时间都最好，轮力矩和默认几乎一样。
- 更在意位置：`Q=(300,20,200,20), R=1.5`  
  位置峰值略小，力矩也不高，但俯仰比 `pitch_focus` 稍差。
- 更在意省力矩：`Q=(100,1,100,10), R=3`  
  力矩最低，但位置漂移更大、恢复更慢。
- 不建议在这个模型上把 `R` 降到 0.5 以下：  
  `aggressive` 的力矩已经到 8.49 Nm，再大扰动容易饱和。

### 6.7 为什么提升看起来不大

4 状态 LQR 只控制轮子，腿是由 PD 保持的。  
Q/R 能改善“轮子怎么出力”，但改不了：

- 腿 PD 的柔性/静差；
- 髋/膝执行器限幅；
- 轮地接触和打滑；
- 4 状态模型对真实 8 状态系统的近似误差。

想继续提升，优先考虑：

1. 调腿 PD 的 `kp/kd`；
2. 把髋力矩 \(T_P\) 加进 LQR（论文的 3 输入版本）；
3. 按腿长做 \(K(L)\) 调度；
4. 加位置积分或速度外环。

---

## 7. 从 4 状态扩展到论文的 8 状态 / 3 输入

论文的模型是“双轮二阶倒立摆”：

- 广义坐标：左右轮位移 \(x_L,x_R\)、虚拟摆杆角 \(\theta\)、机体俯仰 \(\varphi\)、偏航 \(\psi\)；
- 控制输入：髋关节力矩 \(T_P\)、左轮力矩 \(T_L\)、右轮力矩 \(T_R\)；
- 状态（8 维，式 4.16 的准确顺序）：

\[
x = [\theta,\ \dot\theta,\ x_b,\ \dot x_b,\ \varphi,\ \dot\varphi,\ \psi,\ \dot\psi]^T
\]

- 输入（3 维）：

\[
u = [T_L,\ T_R,\ T_P]^T
\]

  其中 \(T_L,T_R\) 是左右轮力矩，\(T_P\) 是髋关节力矩。
- LQR 增益 \(K\) 是 \(3\times 8\)；
- 论文在腿长 0.10–0.40 m 内离线算 \(K\)，再用三次多项式拟合 \(K(L)\)（式 4.26）。

我们现在的 4 状态模型是它的**特例**：

- 腿被 PD 固定住，虚拟摆杆角 \(\theta\) 和机体俯仰 \(\varphi\) 近似相同；
- 我们的 \(p\) 是轮轴位移，论文的 \(x_b\) 是机体位移；小角度下二者近似相等；
- 只控制左右轮的平均力矩，所以输入从 3 维降到 1 维；
- 不做偏航/转向。

### 7.1 扩展步骤

1. **加机体俯仰 \(\varphi\) 和髋力矩 \(T_P\)**  
   髋力矩直接作用在 trunk 和腿之间，可以独立控制机体俯仰。状态从 4 维变 6 维，输入从 1 维变 2 维（\(T_P\) + 平均轮力矩）。

2. **加左右轮和偏航 \(\psi\)**  
   左右轮力矩分开，差速产生偏航；状态再加 2 维（\(\psi,\dot\psi\)），输入加 1 维（差速力矩）。

3. **加腿长 \(L\)**  
   腿长变化会改变 \(m_b,l,I_b\)，所以 \(A,B,K\) 都变。工程上两种做法：
   - 在线按当前腿长重算 \(K\)（计算量大）；
   - 离线算一系列 \(K(L)\)，拟合多项式/查表（论文采用）。

4. **状态估计**  
   论文 4.4.2 用线性卡尔曼滤波融合轮式里程计和 IMU 加速度，估计位置/速度；否则 \(p,\dot p\) 只能靠轮子编码器，打滑时会漂。

### 7.2 不想手推 8 状态方程怎么办

可以用 MuJoCo 做数值线性化：

- 在平衡点 `mj_forward`；
- 用 `mujoco.mjd_transitionFD()` 或自己写有限差分，求 \(\partial f/\partial x\)、\(\partial f/\partial u\)；
- 取你关心的状态/输入子矩阵，得到 \(A,B\)；
- 剩下的 LQR 流程完全一样：离散化 → DARE → \(K\) → \(u=-K(x-x_{\text{ref}})\)。

这也是工程上常用的“模型辨识 + 数值线性化”路线。注意 `mjd_transitionFD` 给的是全状态（`nv` 维）的离散转移矩阵，取子矩阵时要想清楚状态顺序和坐标变换。

---

### 7.3 当前实现：K(knee)/ff(knee) 表 + 高度控制

现在 `lqr_balance.py` 已经支持可选的腿长/高度控制：

```bash
python code/lqr_balance.py --height-control --viewer --knee 0.9
```

启动时会：

1. 在 `knee=0.4~1.2` 上预计算：
   - \(K(knee)\)
   - \(ff_{hip}(knee)\)
   - \(ff_{knee}(knee)\)
   - \(theta_{trim}(knee)\)
2. 运行时按当前 `knee_cmd` 插值；
3. 用 `knee_cmd` 作为腿 PD 的目标；
4. 用插值得到的 K 计算轮力矩；
5. 俯仰目标也用 `theta_trim(knee)`，减小不同腿长下的静态位置偏移。

viewer 里：

- `+`：升高 1 cm（腿伸长，`knee` 减小）；
- `-`：降低 1 cm（腿缩短，`knee` 增大）；
- 腿长变化有斜坡限制，默认 `0.25 rad/s`，避免轮子卸载。

相关参数：

```bash
--height-control        启用高度控制
--knee-min 0.4          最小 knee 角
--knee-max 1.2          最大 knee 角
--height-rate 0.25      腿长变化速率 (rad/s)
--height-step 0.01      每次按键改变的高度 (m)
```

### theta_trim(knee) 标定

默认会优先读取：

```text
code/theta_trim_table.json
```

如果没有这个文件，`KneeSchedule` 会用几何近似：

\[
\theta_{trim}(k) \approx -\arctan\left(\frac{x_{com}(k)}{l(k)}\right)
\]

几何近似会低估腿 PD 的静态变形，所以建议跑一次标定：

```bash
python code/calibrate_trim.py --duration 5
```

它会在每个 knee 下让机器人稳定 5 s，记录最终俯仰角，生成：

```text
code/theta_trim_table.json
```

之后运行：

```bash
python code/lqr_balance.py --height-control --viewer --knee 0.9
```

`KneeSchedule` 会自动加载标定表，并在运行时插值。

标定前后对比（knee=0.9）：

| 方案 | 最终 x |
|---|---:|
| 固定 theta_trim=-0.03 | +0.080 m |
| theta_trim(knee) 标定 | -0.001 m |

所以标定后：

- **稳态位置偏移基本消失**；
- 升降过程中仍会有短暂前后移动，这是调重心不可避免的；
- 最终会回到 x≈0。

注意：

- 默认 `knee=0.5` 已经接近直腿，向上只有约 1 cm；升降实验建议从 `--knee 0.9` 开始；
- 现在高度环是 PD，不是论文的 VMC；先跑通，再考虑替换；
- CSV 末尾新增 `knee_cmd`、`height`、`theta_ref` 三列，方便画高度和俯仰目标曲线。

### 7.4 论文的做法

论文 4.4.1 节：

- 在 \(L=0.10\sim0.40\) m 内，每隔 0.01 m 算一次 \(K\)；
- 用三次多项式拟合 \(K(L)\)（式 4.26）；
- 腿长用 VMC 控制。

我们现在是：

- 用 `knee` 网格 + 线性插值；
- 腿长用 PD + 重力前馈。

先把这一版跑稳，再把插值换成三次多项式、PD 换成 VMC，就逐步接近论文了。

### 7.5 速度外环：↑/↓ 前进后退

现在支持一个简化的速度外环：

```bash
python code/lqr_balance.py --speed-control --viewer --knee 0.9
```

viewer 里：

- `↑`：前进速度 +0.1 m/s；
- `↓`：后退速度 -0.1 m/s；
- `X`：停车；
- `+` / `-`：高度（需同时加 `--height-control`）；
- `←/→`：转向预留（暂未实现）；
- `P/O`：暂停/重置。

速度环的结构：

```text
↑/↓ → v_target
        ↓ 加速度限制 a_max
      v_ref（规划速度）
        ↓
p_ref += v_ref * dt
        ↓
x_ref = [theta_trim, 0, p_ref, v_ref]
        ↓
LQR: tau_w = -K(x - x_ref) + tau_ff
```

`v_target` 是用户目标速度，`v_ref` 是经过加速度限制后的规划速度。  
每个控制周期最多改变：

\[
\Delta v = a_{max}\,dt
\]

所以速度指令不会瞬间跳变，轮力矩会更平顺。

其中 `tau_ff` 是速度 PI 前馈：

\[
e_v = v_{ref}-v
\]

\[
\tau_{ff} = k_i \int e_v\,dt
\]

参数：

```bash
--speed-control        启用速度外环
--v-step 0.1           每次 ↑/↓ 改变的速度 (m/s)
--v-max 0.5            速度上限 (m/s)
--v-ki 2.0             速度积分增益 (Nm/m)
--v-accel 0.5          速度规划加速度上限 (m/s^2)
--v-ref 0.0            初始目标速度
```

比如更平顺的起步：

```bash
python code/lqr_balance.py `
    --speed-control `
    --v-accel 0.2 `
    --v-step 0.05 `
    --viewer --knee 0.9
```

注意：

- 前进方向定义为 **-x**（图中红色箭头方向）；
- 日志和图像已经统一成“前进为正”，所以画图时位置/速度为正表示在前进；
- ↑/↓ 改的是**速度指令**，不是直接给轮子加力；
- `p_ref` 会按 `v_ref` 积分，所以是“沿轨迹行驶”，不是只改速度目标；
- 起步瞬间可能先轻微后仰/后移，这是轮式倒立摆的非最小相位特性，属正常现象；
- 当前是“加速度限制”的梯形速度规划，加速度仍然会在起止点跳变；如果要限制 jerk，下一步再做 S 曲线；
- 目前没有转向/偏航环，左右轮仍拿相同力矩；
- 想同时调高度，加 `--height-control`，用 `+ / -` 控制。

### 7.6 转向还没有

当前没有：

- 偏航角/偏航角速度反馈；
- 左右轮差动力矩；
- 转向指令。

所以机器人只能直行/后退，不能主动转弯。

转向需要：

\[
\tau_L = \tau_{common}/2 + \tau_{diff}
\]

\[
\tau_R = \tau_{common}/2 - \tau_{diff}
\]

以及一个偏航 PD/LQR 控制器。

## 8. 常见坑清单

1. **符号反了**  
   先做一个小实验：给正轮力矩，看 \(\theta\) 是增大还是减小。如果和模型相反，\(B\) 或 \(K\) 的符号要改。

2. **角速度取错**  
   `mj_objectVelocity` 是 `[角速度, 线速度]`；自由关节 `qvel[3:6]` 是角速度。不要混。

3. **左右轮力矩分错**  
   代码里的 \(u\) 是“总力矩”，每个轮子写 `u/2`。如果你每个轮子都写 `u`，实际力矩会翻倍。

4. **忘了限幅**  
   LQR 假设 \(u\) 无约束；实际电机有 `ctrlrange`。代码里手动 `clip`，否则仿真会给出不真实的巨大力矩。

5. **腿 PD 太软**  
   腿一软，4 状态模型就不准，表现为“俯仰能回正但位置一直漂”。可以增大髋/膝 PD，或把腿长也纳入 LQR。

6. **静态倾角**  
   质心不在轮轴正上方时，机器人会带一个小角度平衡。用 `--auto-trim` 或 IMU 零偏标定，不要误以为控制器坏了。

7. **换腿长不换 K**  
   腿长从 0.4 m 变到 0.3 m，\(A,B\) 变化很大。要么重算 \(K\)，要么按 \(L\) 调度。

8. **采样时间**  
   代码按 `dt=0.002` 离散化。如果你把 MuJoCo `timestep` 改成 0.005，要重新算 `Ad,Bd,K`，否则可能不稳定。

9. **接触/打滑**  
   模型假设轮子不滑。地面摩擦不够、轮子打滑时，位置环会漂；这时需要状态估计/里程计修正。

10. **直接抄论文 Q/R**  
    论文是 8 状态/3 输入，且状态量纲不同；照抄数值没有意义。

---

## 9. 这个程序是不是“动作写死”的？

不是。

LQR 每个控制周期都在做同一件事：

```python
x = robot.get_state()
tau_w = -K @ (x - x_ref)
```

轮子力矩是**根据当前状态实时算出来的**，不是提前录好的一条关节轨迹。你把初始倾斜改大、推它一下、换 Q/R，机器人运动都会变。

程序里真正“写死”的只有测试场景：

- 初始俯仰角 `--pitch0`；
- 3 s 时施加的 30 N 推力 `--push`；
- 目标状态 `x_ref`。

这些都可以通过命令行改：

```bash
# 不施加脚本推力，只靠初始倾斜
python code/lqr_balance.py --viewer --push 0

# 改成 5 s 时推 60 N，持续 0.2 s
python code/lqr_balance.py --viewer --push 60 --push-start 5 --push-duration 0.2
```

如果你想在运行中自己推它：

1. **方向键**：viewer 窗口获得焦点时，按 ← / →，每次给 50 N、0.10 s 的推力；
2. **鼠标 Perturb**：在 viewer 左侧 `Perturb` 面板勾选，选中 `trunk`，用鼠标拖拽施加外力。

代码里脚本推力用的是 `qfrc_applied`，不是 `xfrc_applied`，所以不会把 viewer 的 Perturb 外力每步清零。

---

## 10. 建议的练习顺序

1. 先跑默认脚本，看懂四条曲线；
2. 改 `--pitch0`、`--push`，看抗扰能力；
3. 改 `--q`、`--r`，记录 \(K\) 和响应变化；
4. 改 `--knee`，观察 \(K\) 随腿长变化（这就是论文要做 \(K(L)\) 的原因）；
5. 把状态改成 `[θ, θ̇, v]`（去掉位置），实现“只稳速度、不保位置”的 3 状态 LQR，对比漂移；
6. 给位置加一个积分项，消除静态位置误差；
7. 最后再上论文的 8 状态/3 输入：加髋力矩、左右轮差速、偏航。

---

## 附：本文用到的关键代码位置

| 功能 | 函数 |
|---|---|
| 读模型、关节/body id | `Robot.__init__` |
| 摆站立姿态 | `Robot.set_standing_pose` |
| 状态测量 | `Robot.get_state` |
| 自动算 \(m_b,l,I_b,I_w\) 和 \(A,B\) | `compute_parameters` |
| 离散化 | `discretize` |
| 解离散 Riccati | `solve_discrete_lqr` |
| 腿 PD + 重力前馈 | `leg_pd_torques` |
| 仿真主循环 | `run` |
| 画图/存 CSV | `plot_log` / `main` |
