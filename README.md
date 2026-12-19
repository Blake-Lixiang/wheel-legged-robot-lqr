# 双轮足机器人运动控制

基于 MuJoCo 的双轮足/轮腿机器人 LQR 平衡、腿长控制与速度控制实验。

当前模型：`code/assets/robot.xml`（MuJoCo MJCF 格式，不是 URDF）。

## 当前功能

- 4 状态 LQR 平衡/定点控制  
  状态：`[theta, theta_dot, p, p_dot]`
- 腿长/高度控制  
  按腿长预计算 `K(knee)`、`ff(knee)`、`theta_trim(knee)`
- `theta_trim(knee)` 静态平衡角标定
- 速度外环  
  加速度限制 + 速度 PI 前馈 + LQR 跟踪移动参考
- Q/R 批量对比与指标汇总
- 结果图与实际值/目标值对比图
- MuJoCo viewer 键盘控制

## 文件说明

```text
code/
  assets/robot.xml          MuJoCo 机器人模型
  lqr_balance.py            主程序：平衡 + 高度 + 速度控制
  calibrate_trim.py          标定 theta_trim(knee)
  tune_qr.py                 Q/R 批量对比
  plot_lqr_log.py            从 CSV 生成结果图
  theta_trim_table.json      theta_trim 标定表
  LQR_平衡控制讲解.md         原理与代码讲解
```

## 安装依赖

```powershell
python -m pip install mujoco numpy matplotlib glfw
```

`glfw` 只在打开 MuJoCo viewer 时需要；本项目不上传本地 `.deps` 目录。

## 运行

平衡 + 高度 + 速度：

```powershell
python code/lqr_balance.py --speed-control --height-control --viewer --knee 0.9
```

速度/高度参数：

```powershell
python code/lqr_balance.py `
    --speed-control `
    --height-control `
    --viewer `
    --knee 0.9 `
    --v-accel 0.5 `
    --v-step 0.1 `
    --v-max 0.5
```

第一次使用高度控制前，建议先跑一次标定：

```powershell
python code/calibrate_trim.py --duration 5
```

## 键盘

| 按键 | 功能 |
|---|---|
| `↑` / `↓` | 前进 / 后退速度 |
| `+` / `-` | 升高 / 降低腿长 |
| `X` | 停车 |
| `←` / `→` | 转向预留（暂未实现） |
| `P` | 暂停 / 继续 |
| `O` | 重置 |

## 生成图像

```powershell
python code/plot_lqr_log.py --mode both
```

生成：

- `code/lqr_balance_result.png`：俯仰、俯仰角速度、位置、速度、力矩
- `code/lqr_balance_ref.png`：状态实际值/目标值对比

![结果图](code/lqr_balance_result.png)

![实际/目标对比](code/lqr_balance_ref.png)

## Q/R 对比

```powershell
python code/tune_qr.py --duration 8
```

输出到 `code/qr_runs/`（该目录默认不提交）：

- `summary.csv`
- `compare.png`
- 每组候选的日志和图

## 说明

- `robot.xml` 是 MuJoCo MJCF，不是 URDF。
- 前进方向定义为 **-x**（viewer 中红色箭头方向），日志和图像已统一为“前进为正”。
- 轮式倒立摆存在非最小相位特性：起步时速度会先反向，再向前；这是正常现象。
- 当前只控制轮子共同力矩，没有转向/偏航环。
- 下一步计划：6 状态 LQR + 髋力矩，用于减小起步时轮子先后退的问题。
