# -*- coding: utf-8 -*-
"""
双轮足机器人 LQR 平衡控制最小示例（MuJoCo + NumPy）

状态:  x = [theta, theta_dot, p, p_dot]
       theta     机体俯仰角 (rad, 前倾为正)
       theta_dot 俯仰角速度 (rad/s)
       p         轮轴水平位置 (m)
       p_dot     轮轴水平速度 (m/s)

输入:  u = tau_w  左右两个驱动轮的总力矩 (Nm)，每个轮子分 tau_w/2

控制结构:
       外环/平衡环: LQR 计算轮子总力矩
       内环/腿姿态:  hip/knee 用 PD + 重力前馈保持腿长和腿角

运行:
       python code/lqr_balance.py --duration 8            # headless，固定 8 s
       python code/lqr_balance.py --viewer                 # MuJoCo 实时可视化，默认一直运行
       python code/lqr_balance.py --viewer --speed 0.5     # 慢放
       python code/lqr_balance.py --viewer --hold          # 结束后保持窗口
       python code/lqr_balance.py --height-control --viewer --knee 0.9
       python code/lqr_balance.py --speed-control --viewer --knee 0.9
       python code/lqr_balance.py --speed-control --height-control --viewer --knee 0.9
       # viewer：↑/↓ 前进/后退；X 停车；+/- 升降；←/→ 转向预留；P/O 暂停/重置
       python code/lqr_balance.py --pitch0 0.08 --push 40
       python code/lqr_balance.py --knee 0.7 --q 100 1 100 10 --r 1

依赖: mujoco, numpy；画图额外需要 matplotlib；--viewer 额外需要 glfw
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

# matplotlib 默认把缓存写到用户目录，沙箱/受限环境可能没有写权限；
# 这里改到临时目录，避免第一次运行时报 font cache 权限错误。
_MPL_DIR = Path(tempfile.gettempdir()) / "mplconfig_wheel_leg"
_MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))

# 可选：如果 glfw 是用 pip --target code/.deps 装的（没有管理员权限时），
# 把它加入模块搜索路径，这样 --viewer 仍然能直接运行。
_DEPS = Path(__file__).resolve().parent / ".deps"
if _DEPS.is_dir() and str(_DEPS) not in sys.path:
    sys.path.insert(0, str(_DEPS))

import numpy as np
import mujoco


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
# 用户定义：前进方向为 -x（红色箭头方向）。
# 控制器内部仍用 +x 状态；速度指令、日志、图像统一换算成“前进为正”。
FORWARD_SIGN = -1.0


def jid(model: mujoco.MjModel, name: str) -> int:
    """按名字取 joint id。"""
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if i < 0:
        raise ValueError(f"找不到 joint: {name}")
    return i


def bid(model: mujoco.MjModel, name: str) -> int:
    """按名字取 body id。"""
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if i < 0:
        raise ValueError(f"找不到 body: {name}")
    return i


def gid(model: mujoco.MjModel, name: str) -> int:
    """按名字取 geom id。"""
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if i < 0:
        raise ValueError(f"找不到 geom: {name}")
    return i


# ---------------------------------------------------------------------------
# 姿态 / 状态
# ---------------------------------------------------------------------------
class Robot:
    """把模型里常用 id、关节地址集中起来，避免循环里反复查名字。"""

    def __init__(self, xml_path: str | Path):
        # 用 from_xml_string 读，避免 MuJoCo C++ 层在 Windows 下打开含中文的绝对路径失败。
        xml_text = Path(xml_path).read_text(encoding="utf-8")
        self.model = mujoco.MjModel.from_xml_string(xml_text)
        self.data = mujoco.MjData(self.model)

        self.trunk = bid(self.model, "trunk")
        root_joint = jid(self.model, "root")
        self.root_qpos = int(self.model.jnt_qposadr[root_joint])
        self.root_dof = int(self.model.jnt_dofadr[root_joint])
        self.wheel_body = {
            "L": bid(self.model, "wheel_L"),
            "R": bid(self.model, "wheel_R"),
        }
        self.wheel_geom = {
            "L": gid(self.model, "wheel_L_geom"),
            "R": gid(self.model, "wheel_R_geom"),
        }
        self.joint = {
            name: jid(self.model, name)
            for name in ("hip_L", "knee_L", "wheel_L", "hip_R", "knee_R", "wheel_R")
        }
        self.qadr = {k: int(self.model.jnt_qposadr[v]) for k, v in self.joint.items()}
        self.dadr = {k: int(self.model.jnt_dofadr[v]) for k, v in self.joint.items()}

        # 轮半径取几何体半径
        self.r_wheel = float(self.model.geom_size[self.wheel_geom["L"], 0])

    # ------------------------------------------------------------------
    def set_standing_pose(self, knee: float, pitch: float = 0.0) -> None:
        """
        摆一个“膝盖弯曲、轮子正好在髋正下方”的站立姿态。

        大腿=小腿=0.2m，髋角 q_hip=-knee/2、膝角 q_knee=knee 时，
        轮心正好在髋关节正下方，腿的竖直长度为 2*0.2*cos(knee/2)。
        """
        if not (0.05 <= knee <= 2.60):
            raise ValueError("knee 需在 [0.05, 2.60] rad 内（robot.xml 的膝关节范围）")

        m, d = self.model, self.data
        d.qpos[:] = 0.0

        thigh = 0.2
        hip_offset = 0.06  # trunk 原点到 hip 关节的 z 偏移
        leg_len = 2.0 * thigh * np.cos(0.5 * knee)
        z0 = self.r_wheel + leg_len + hip_offset

        rq = self.root_qpos
        d.qpos[rq:rq + 3] = [0.0, 0.0, z0]
        d.qpos[rq + 3:rq + 7] = [np.cos(0.5 * pitch), 0.0, np.sin(0.5 * pitch), 0.0]

        for side in ("L", "R"):
            d.qpos[self.qadr[f"hip_{side}"]] = -0.5 * knee
            d.qpos[self.qadr[f"knee_{side}"]] = knee
            d.qpos[self.qadr[f"wheel_{side}"]] = 0.0

        mujoco.mj_forward(m, d)

        # 让轮轴 x=0（俯仰后轮子会稍微前后移动，这里平移 trunk 抵消）
        x_axle = 0.5 * (d.xpos[self.wheel_body["L"], 0] + d.xpos[self.wheel_body["R"], 0])
        d.qpos[self.root_qpos] -= x_axle
        mujoco.mj_forward(m, d)

    # ------------------------------------------------------------------
    def get_state(self) -> np.ndarray:
        """
        返回 x = [theta, theta_dot, p, p_dot]。

        说明:
        - 平面运动下，trunk 旋转矩阵的 R[2,0] = -sin(theta)；
        - 自由关节 qvel[3:6] 是角速度，其中 y 分量就是俯仰角速度；
        - p 用左右轮轴世界坐标的平均值，p_dot 用轮体线速度的平均值。
        """
        m, d = self.model, self.data

        R = d.xmat[self.trunk].reshape(3, 3)
        theta = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
        theta_dot = float(d.qvel[self.root_dof + 4])  # free joint 的 y 角速度

        p = 0.5 * (
            d.xpos[self.wheel_body["L"], 0] + d.xpos[self.wheel_body["R"], 0]
        )

        vel_l = np.zeros(6)
        vel_r = np.zeros(6)
        mujoco.mj_objectVelocity(
            m, d, mujoco.mjtObj.mjOBJ_BODY, self.wheel_body["L"], vel_l, 0
        )
        mujoco.mj_objectVelocity(
            m, d, mujoco.mjtObj.mjOBJ_BODY, self.wheel_body["R"], vel_r, 0
        )
        # mj_objectVelocity 的返回顺序是 [角速度(3), 线速度(3)]
        p_dot = 0.5 * (vel_l[3] + vel_r[3])

        return np.array([theta, theta_dot, p, p_dot], dtype=float)


# ---------------------------------------------------------------------------
# 物理参数 + 线性模型
# ---------------------------------------------------------------------------
def compute_parameters(robot: Robot, knee: float) -> dict:
    """
    从 MuJoCo 模型自动提取轮式倒立摆参数，避免手填质量/惯量。

    模型:
        (m_b + m_w + I_w/r^2) * p_ddot + m_b*l*theta_ddot = tau/r
        I_b*theta_ddot + m_b*l*p_ddot - m_b*g*l*theta = 0

    其中:
        m_b  除轮子外的机体质量 (trunk + 大腿 + 小腿)
        m_w  两个轮子的质量
        l    机体质心到轮轴的高度
        I_b  机体(不含轮子)绕轮轴 y 轴的转动惯量
        I_w  两个轮子绕各自 y 轴的转动惯量之和
    """
    m, d = robot.model, robot.data
    robot.set_standing_pose(knee=knee, pitch=0.0)

    wheel_mass = float(m.body_mass[robot.wheel_body["L"]])
    m_w = 2.0 * wheel_mass
    m_total = float(m.body_subtreemass[robot.trunk])
    m_b = m_total - m_w

    axle_x = 0.5 * (
        d.xpos[robot.wheel_body["L"], 0] + d.xpos[robot.wheel_body["R"], 0]
    )
    axle_z = 0.5 * (
        d.xpos[robot.wheel_body["L"], 2] + d.xpos[robot.wheel_body["R"], 2]
    )
    com = d.subtree_com[robot.trunk]
    l = float(com[2] - axle_z)

    # 只统计 trunk + 大腿 + 小腿，不含轮子
    body_ids = [
        robot.trunk,
        bid(m, "hip_L"),
        bid(m, "knee_L"),
        bid(m, "hip_R"),
        bid(m, "knee_R"),
    ]
    I_b = 0.0
    for b in body_ids:
        x, _, z = d.xipos[b]
        I_b += float(m.body_inertia[b][1]) + float(m.body_mass[b]) * (
            (x - axle_x) ** 2 + (z - axle_z) ** 2
        )

    # 轮子是圆柱，绕自身 y 轴的转动惯量 = 1/2 m r^2
    I_w = 2.0 * 0.5 * wheel_mass * robot.r_wheel**2

    r = robot.r_wheel
    g = 9.81
    M_eff = m_b + m_w + I_w / r**2
    D = I_b - (m_b * l) ** 2 / M_eff

    # 线性化 A, B:  x_dot = A x + B u,  x=[theta, theta_dot, p, p_dot]
    A = np.zeros((4, 4))
    B = np.zeros((4, 1))
    A[0, 1] = 1.0
    A[2, 3] = 1.0
    A[1, 0] = m_b * g * l / D
    A[3, 0] = -(m_b**2) * g * l**2 / (M_eff * D)
    B[1, 0] = -m_b * l / (M_eff * r * D)
    B[3, 0] = (1.0 / (M_eff * r)) * (1.0 + (m_b * l) ** 2 / (M_eff * D))

    return {
        "m_b": m_b,
        "m_w": m_w,
        "m_total": m_total,
        "l": l,
        "I_b": I_b,
        "I_w": I_w,
        "r": r,
        "M_eff": M_eff,
        "D": D,
        "A": A,
        "B": B,
        "com_x": float(com[0] - axle_x),
        "axle_z": float(axle_z),
    }


def discretize(A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """
    一阶离散化: Ad = I + A*dt, Bd = B*dt。
    500Hz 下足够；若 dt 更大，请改用矩阵指数/cont2discrete。
    """
    Ad = np.eye(A.shape[0]) + A * dt
    Bd = B * dt
    return Ad, Bd


def solve_discrete_lqr(
    Ad: np.ndarray,
    Bd: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    max_iter: int = 300_000,
    tol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    迭代求解离散代数 Riccati 方程 (DARE)，不依赖 scipy。

        P_{k+1} = Ad^T P_k Ad
                  - Ad^T P_k Bd (R + Bd^T P_k Bd)^-1 Bd^T P_k Ad
                  + Q
        K = (R + Bd^T P Bd)^-1 Bd^T P Ad
    """
    P = Q.copy()
    it = 0
    for it in range(max_iter):
        S = R + Bd.T @ P @ Bd
        P_next = (
            Ad.T @ P @ Ad
            - Ad.T @ P @ Bd @ np.linalg.solve(S, Bd.T @ P @ Ad)
            + Q
        )
        if np.max(np.abs(P_next - P)) < tol:
            P = P_next
            break
        P = P_next
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return K, P, it


# ---------------------------------------------------------------------------
# 腿 PD + 仿真
# ---------------------------------------------------------------------------
class KneeSchedule:
    """预计算 K(knee)、ff_hip(knee)、ff_knee(knee)、theta_trim(knee)。

    theta_trim(knee) 优先从 theta_trim_table.json 读取；没有标定文件时
    使用几何近似 -atan2(com_x, l)。

    注意：compute_parameters() 会重置机器人姿态，所以这个表必须在正式仿真
    之前构建；构建完成后要重新 set_standing_pose()。
    """

    def __init__(self, robot: Robot, q_diag, r_scalar: float,
                 knee_min: float, knee_max: float, n: int = 17,
                 theta_trim_table_path: str | Path | None = None):
        self.knee_min = float(knee_min)
        self.knee_max = float(knee_max)
        self.knee_grid = np.linspace(self.knee_min, self.knee_max, n)

        Q = np.diag(np.asarray(q_diag, dtype=float))
        R = np.array([[float(r_scalar)]])
        dt = float(robot.model.opt.timestep)

        K_list = []
        ff_hip_list = []
        ff_knee_list = []
        leg_list = []
        theta_geom_list = []

        for k in self.knee_grid:
            params = compute_parameters(robot, float(k))
            Ad, Bd = discretize(params["A"], params["B"], dt)
            Kk, _, _ = solve_discrete_lqr(Ad, Bd, Q, R)

            K_list.append(Kk[0])
            ff_hip_list.append(float(robot.data.qfrc_bias[robot.dadr["hip_L"]]))
            ff_knee_list.append(float(robot.data.qfrc_bias[robot.dadr["knee_L"]]))
            leg_list.append(float(2.0 * 0.2 * np.cos(k / 2.0)))
            theta_geom_list.append(
                float(-np.arctan2(params["com_x"], params["l"]))
            )

        self.K = np.asarray(K_list)                 # (N, 4)
        self.ff_hip = np.asarray(ff_hip_list)
        self.ff_knee = np.asarray(ff_knee_list)
        self.leg = np.asarray(leg_list)

        self.theta_trim = np.asarray(theta_geom_list)
        self.trim_source = "geometric"

        if theta_trim_table_path is None:
            theta_trim_table_path = Path(__file__).resolve().parent / "theta_trim_table.json"
        cal_path = Path(theta_trim_table_path)
        if cal_path.exists():
            try:
                data = json.loads(cal_path.read_text(encoding="utf-8"))
                cal_k = np.asarray(data["knee"], dtype=float)
                cal_t = np.asarray(data["theta_trim"], dtype=float)
                self.theta_trim = np.interp(self.knee_grid, cal_k, cal_t)
                self.trim_source = f"calibrated: {cal_path.name}"
            except Exception as e:
                print(f"[警告] 读取 theta_trim 标定表失败: {e}")

    def at(self, knee: float):
        """返回当前 knee 对应的 K, ff_hip, ff_knee。"""
        k = float(np.clip(knee, self.knee_min, self.knee_max))
        K = np.array([
            np.interp(k, self.knee_grid, self.K[:, j])
            for j in range(4)
        ]).reshape(1, 4)
        ff_hip = float(np.interp(k, self.knee_grid, self.ff_hip))
        ff_knee = float(np.interp(k, self.knee_grid, self.ff_knee))
        return K, ff_hip, ff_knee

    def theta_trim_at(self, knee: float) -> float:
        k = float(np.clip(knee, self.knee_min, self.knee_max))
        return float(np.interp(k, self.knee_grid, self.theta_trim))

    def summary(self) -> str:
        i0, i1 = 0, len(self.knee_grid) - 1
        return (
            f"knee={self.knee_grid[i0]:.2f}..{self.knee_grid[i1]:.2f} rad, "
            f"L={self.leg[i0]:.3f}..{self.leg[i1]:.3f} m, "
            f"theta_trim={np.degrees(self.theta_trim[i0]):.2f}.."
            f"{np.degrees(self.theta_trim[i1]):.2f} deg ({self.trim_source}), "
            f"K(min)={np.array2string(self.K[i0], precision=2, suppress_small=True)}, "
            f"K(max)={np.array2string(self.K[i1], precision=2, suppress_small=True)}"
        )


class HeightControl:
    """目标腿长/膝角控制，带斜坡限制。

    上键：升高，腿伸长，knee 减小。
    下键：降低，腿缩短，knee 增大。
    """

    def __init__(self, knee0: float, knee_min: float, knee_max: float,
                 rate: float = 0.25, step: float = 0.01):
        self.lock = threading.Lock()
        self.knee_min = float(knee_min)
        self.knee_max = float(knee_max)
        self.rate = float(rate)       # rad/s
        self.step = float(step)       # m / 每次按键

        self.knee_target = float(np.clip(knee0, self.knee_min, self.knee_max))
        self.knee_cmd = self.knee_target

    def nudge_height(self, delta_m: float) -> None:
        """delta_m > 0 升高；delta_m < 0 降低。"""
        with self.lock:
            L = 0.4 * np.cos(self.knee_target / 2.0)
            L_min = 0.4 * np.cos(self.knee_max / 2.0)
            L_max = 0.4 * np.cos(self.knee_min / 2.0)
            L = float(np.clip(L + delta_m, L_min, L_max))
            self.knee_target = float(
                2.0 * np.arccos(np.clip(L / 0.4, -1.0, 1.0))
            )

    def update(self, dt: float) -> float:
        with self.lock:
            target = self.knee_target
            cmd = self.knee_cmd

        if cmd < target:
            cmd = min(target, cmd + self.rate * dt)
        else:
            cmd = max(target, cmd - self.rate * dt)

        self.knee_cmd = cmd
        return cmd

    def reset(self, knee0: float) -> None:
        with self.lock:
            self.knee_target = float(np.clip(knee0, self.knee_min, self.knee_max))
            self.knee_cmd = self.knee_target

    def height(self) -> float:
        """trunk 高度估计：轮半径 0.07 + hip 偏置 0.06 + 腿长。"""
        return 0.13 + 0.4 * np.cos(self.knee_cmd / 2.0)


class SpeedControl:
    """速度外环：加速度限制的速度规划 + PI 前馈。

    v_target：用户目标速度（物理坐标，前进为负）
    v_ref   ：加速度限制后的规划速度
    p_ref   ：∫v_ref dt
    速度 PI 只负责补稳态误差，主跟踪由 LQR 完成。
    """

    def __init__(self, v_max: float = 0.5, step: float = 0.1,
                 ki: float = 2.0, a_max: float = 0.5,
                 tau_ff_max: float = 5.0,
                 v_target0: float = 0.0, v_ref0: float = 0.0):
        self.lock = threading.Lock()
        self.v_max = float(v_max)
        self.step = float(step)
        self.ki = float(ki)
        self.a_max = float(a_max)
        self.tau_ff_max = float(tau_ff_max)

        self.v_target = float(np.clip(v_target0, -self.v_max, self.v_max))
        self.v_ref = float(np.clip(v_ref0, -self.v_max, self.v_max))
        self.p_ref = 0.0
        self.v_int = 0.0

    def nudge(self, delta: float) -> float:
        with self.lock:
            self.v_target = float(np.clip(
                self.v_target + delta, -self.v_max, self.v_max
            ))
            if abs(self.v_target) < 1e-9:
                self.v_int = 0.0
            return self.v_target

    def stop(self) -> None:
        """目标速度置 0，由加速度限制平滑减速。"""
        with self.lock:
            self.v_target = 0.0
            self.v_int = 0.0

    def reset(self, p_now: float = 0.0, v_target0: float = 0.0,
              v_ref0: float = 0.0) -> None:
        with self.lock:
            self.v_target = float(np.clip(v_target0, -self.v_max, self.v_max))
            self.v_ref = float(np.clip(v_ref0, -self.v_max, self.v_max))
            self.p_ref = float(p_now)
            self.v_int = 0.0

    def update(self, dt: float, p_now: float, v_now: float):
        with self.lock:
            target = self.v_target
            v_ref = self.v_ref

        # 加速度限制：每个周期最多改变 a_max*dt
        dv = self.a_max * dt
        if v_ref < target:
            v_ref = min(target, v_ref + dv)
        else:
            v_ref = max(target, v_ref - dv)

        with self.lock:
            self.v_ref = v_ref
            self.p_ref += v_ref * dt

        v_err = v_ref - v_now
        if abs(self.ki) < 1e-9:
            self.v_int = 0.0
            tau_ff = 0.0
        else:
            self.v_int += v_err * dt
            int_limit = self.tau_ff_max / abs(self.ki)
            self.v_int = float(np.clip(self.v_int, -int_limit, int_limit))
            tau_ff = float(np.clip(
                self.ki * self.v_int, -self.tau_ff_max, self.tau_ff_max
            ))

        return self.p_ref, self.v_ref, self.v_target, v_err, tau_ff


def leg_pd_torques(
    robot: Robot,
    knee: float,
    ff_hip: float,
    ff_knee: float,
    kp_hip: float = 200.0,
    kd_hip: float = 12.0,
    kp_knee: float = 200.0,
    kd_knee: float = 10.0,
) -> tuple[float, float, float, float]:
    """
    髋/膝 PD + 重力前馈。

    注意: 这里保持的是“关节相对 trunk 的角度”，所以整条腿会随 trunk 一起俯仰，
          等价于把 robot 当成一个刚体倒立摆。平衡由轮子力矩完成。
    """
    d = robot.data
    hip_ref = -0.5 * knee
    knee_ref = knee

    tau_hip_l = (
        kp_hip * (hip_ref - d.qpos[robot.qadr["hip_L"]])
        - kd_hip * d.qvel[robot.dadr["hip_L"]]
        + ff_hip
    )
    tau_knee_l = (
        kp_knee * (knee_ref - d.qpos[robot.qadr["knee_L"]])
        - kd_knee * d.qvel[robot.dadr["knee_L"]]
        + ff_knee
    )
    tau_hip_r = (
        kp_hip * (hip_ref - d.qpos[robot.qadr["hip_R"]])
        - kd_hip * d.qvel[robot.dadr["hip_R"]]
        + ff_hip
    )
    tau_knee_r = (
        kp_knee * (knee_ref - d.qpos[robot.qadr["knee_R"]])
        - kd_knee * d.qvel[robot.dadr["knee_R"]]
        + ff_knee
    )
    return tau_hip_l, tau_knee_l, tau_hip_r, tau_knee_r


class KeyboardPush:
    """线程安全的“按键推力”状态。

    viewer 的键盘回调在另一个线程里触发；控制循环每个仿真步读取并消耗。
    """

    def __init__(self, dt: float):
        self.lock = threading.Lock()
        self.force = 0.0
        self.steps = 0
        self.dt = dt
        self.reset_requested = False
        self.quit_requested = False

    def trigger(self, force: float, duration: float = 0.15) -> None:
        with self.lock:
            self.force = float(force)
            self.steps = max(1, int(duration / self.dt))

    def apply(self, data: mujoco.MjData, root_dof: int) -> None:
        with self.lock:
            if self.steps > 0:
                data.qfrc_applied[root_dof] += self.force
                self.steps -= 1

    def request_reset(self) -> None:
        with self.lock:
            self.reset_requested = True

    def consume_reset(self) -> bool:
        with self.lock:
            requested = self.reset_requested
            self.reset_requested = False
            return requested

    def clear_push(self) -> None:
        with self.lock:
            self.steps = 0
            self.force = 0.0

    def request_quit(self) -> None:
        with self.lock:
            self.quit_requested = True

    def consume_quit(self) -> bool:
        with self.lock:
            requested = self.quit_requested
            self.quit_requested = False
            return requested


def viewer_paused(viewer) -> bool:
    """读取 viewer 自带的暂停/运行标志。

    passive viewer 不自己步进物理，但 UI 的暂停按钮仍会改 sim.run；
    我们读它来暂停自己的控制循环。
    """
    try:
        sim = viewer._sim()
        return sim is not None and not bool(sim.run)
    except Exception:
        return False


def toggle_viewer_run(viewer) -> bool | None:
    """切换 viewer 的 run/pause 标志；返回切换后的状态，失败返回 None。"""
    try:
        sim = viewer._sim()
        if sim is None:
            return None
        sim.run = 0 if sim.run else 1
        return bool(sim.run)
    except Exception:
        return None


def start_control_panel(viewer, key_push: "KeyboardPush", height_ctrl=None) -> None:
    """打开一个独立的 Tkinter 控制面板。

    MuJoCo 的 Simulation 面板在 launch_passive 下是禁用的，所以这里做一个
    独立窗口，提供可点击的 Pause/Resume、Reset、Push、Height。
    """
    import tkinter as tk

    def panel_loop() -> None:
        root = tk.Tk()
        root.title("LQR Control")
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        root.geometry("240x390" if height_ctrl is not None else "240x310")

        status = tk.StringVar(value="RUNNING")

        def refresh_status() -> None:
            try:
                state = "PAUSED" if viewer_paused(viewer) else "RUNNING"
                if height_ctrl is not None:
                    state += f"  H={height_ctrl.height():.3f} m"
                status.set(state)
            except Exception:
                status.set("?")
            root.after(200, refresh_status)

        def toggle_pause() -> None:
            toggle_viewer_run(viewer)

        tk.Label(root, text="LQR Balance", font=("Segoe UI", 13, "bold")).pack(pady=(8, 4))
        tk.Button(root, text="Pause / Resume   (P)", command=toggle_pause,
                  height=2).pack(fill="x", padx=10, pady=3)
        tk.Button(root, text="Reset   (O)", command=key_push.request_reset,
                  height=2).pack(fill="x", padx=10, pady=3)
        tk.Button(root, text="Push  ←", command=lambda: key_push.trigger(-50.0, 0.10),
                  height=2).pack(fill="x", padx=10, pady=3)
        tk.Button(root, text="Push  →", command=lambda: key_push.trigger(+50.0, 0.10),
                  height=2).pack(fill="x", padx=10, pady=3)

        if height_ctrl is not None:
            step_cm = height_ctrl.step * 100.0
            tk.Button(root, text=f"Height + {step_cm:g} cm  (+)",
                      command=lambda: height_ctrl.nudge_height(+height_ctrl.step),
                      height=1).pack(fill="x", padx=10, pady=2)
            tk.Button(root, text=f"Height - {step_cm:g} cm  (-)",
                      command=lambda: height_ctrl.nudge_height(-height_ctrl.step),
                      height=1).pack(fill="x", padx=10, pady=2)

        tk.Button(root, text="Quit", command=key_push.request_quit,
                  height=1).pack(fill="x", padx=10, pady=(6, 3))
        tk.Label(root, text="状态", font=("Segoe UI", 9)).pack(pady=(2, 0))
        tk.Label(root, textvariable=status, font=("Consolas", 11, "bold")).pack()

        refresh_status()
        root.mainloop()

    threading.Thread(target=panel_loop, daemon=True).start()
    extra = " / Height +/-" if height_ctrl is not None else ""
    print(f"[panel] 独立控制面板已打开：Pause / Reset / Push ← / Push →{extra}")


def run(
    robot: Robot,
    K: np.ndarray,
    knee: float,
    theta_trim: float,
    pitch0: float,
    duration: float,
    push: float,
    push_start: float,
    push_duration: float,
    kp_hip: float = 200.0,
    kd_hip: float = 12.0,
    kp_knee: float = 200.0,
    kd_knee: float = 10.0,
    viewer=None,
    speed: float = 1.0,
    viewer_every: int = 8,
    key_push: KeyboardPush | None = None,
    knee_schedule: KneeSchedule | None = None,
    height_ctrl: HeightControl | None = None,
    speed_ctrl: SpeedControl | None = None,
) -> np.ndarray:
    """跑一次平衡仿真，返回日志。

    viewer 不为 None 时，按真实时间播放并同步 MuJoCo 窗口。
    viewer_every: 每多少个仿真步刷新一次窗口（500Hz/8 ≈ 62.5Hz）。
    speed: 播放速度倍率，1.0 为实时。
    """
    m, d = robot.model, robot.data
    dt = float(m.opt.timestep)

    knee_cmd = height_ctrl.knee_cmd if height_ctrl is not None else knee

    # 固定 knee 的 fallback 重力前馈
    robot.set_standing_pose(knee=knee_cmd, pitch=0.0)
    ff_hip0 = float(d.qfrc_bias[robot.dadr["hip_L"]])
    ff_knee0 = float(d.qfrc_bias[robot.dadr["knee_L"]])

    if knee_schedule is not None:
        K_use, ff_hip, ff_knee = knee_schedule.at(knee_cmd)
    else:
        K_use, ff_hip, ff_knee = K, ff_hip0, ff_knee0

    # 初始状态：给定初始俯仰角
    robot.set_standing_pose(knee=knee_cmd, pitch=pitch0)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    theta_ref_cmd = (
        knee_schedule.theta_trim_at(knee_cmd)
        if knee_schedule is not None else theta_trim
    )
    x_ref = np.array([theta_ref_cmd, 0.0, 0.0, 0.0])
    p_ref = 0.0
    v_ref = 0.0
    v_target = 0.0
    tau_ff = 0.0
    if speed_ctrl is not None:
        speed_ctrl.reset(
            p_now=0.0,
            v_target0=speed_ctrl.v_target,
            v_ref0=0.0,
        )
    log: list[list[float]] = []
    fell = False

    # duration > 0: 固定时长；duration <= 0: 一直跑，直到 viewer 被关闭
    n_steps = int(duration / dt) if duration > 0 else 10**9
    viewer_closed = False
    step = 0
    next_tick = time.perf_counter()

    while step < n_steps:
        # ---- 退出：面板 Quit 按钮 ----
        if key_push is not None and key_push.consume_quit():
            print("[quit] 收到退出请求，停止仿真。")
            break

        # ---- 重置：O 键 ----
        if key_push is not None and key_push.consume_reset():
            if height_ctrl is not None:
                height_ctrl.reset(knee)
                knee_cmd = height_ctrl.knee_cmd
            else:
                knee_cmd = knee
            if knee_schedule is not None:
                K_use, ff_hip, ff_knee = knee_schedule.at(knee_cmd)
                theta_ref_cmd = knee_schedule.theta_trim_at(knee_cmd)
                x_ref[0] = theta_ref_cmd
            if speed_ctrl is not None:
                speed_ctrl.reset(p_now=0.0, v_target0=0.0, v_ref0=0.0)
            p_ref = 0.0
            v_ref = 0.0
            v_target = 0.0
            tau_ff = 0.0
            x_ref[2] = 0.0
            x_ref[3] = 0.0
            robot.set_standing_pose(knee=knee_cmd, pitch=pitch0)
            d.qvel[:] = 0.0
            d.qfrc_applied[:] = 0.0
            mujoco.mj_forward(m, d)
            key_push.clear_push()
            log.clear()
            step = 0
            next_tick = time.perf_counter()
            if viewer is not None:
                viewer.sync()
            print("[reset] 已回到初始姿态")
            continue

        # ---- 暂停：viewer 自带暂停按钮 / P 键 ----
        if viewer is not None and viewer_paused(viewer):
            viewer.sync()
            if not viewer.is_running():
                print("[INFO] viewer 窗口已关闭，停止仿真。")
                viewer_closed = True
                break
            next_tick = time.perf_counter()
            time.sleep(0.02)
            continue

        t = step * dt

        # 1) 更新目标腿长/膝角
        if height_ctrl is not None:
            knee_cmd = height_ctrl.update(dt)
            if knee_schedule is not None:
                K_use, ff_hip, ff_knee = knee_schedule.at(knee_cmd)
                theta_ref_cmd = knee_schedule.theta_trim_at(knee_cmd)
                x_ref[0] = theta_ref_cmd

        # 2) 读状态
        x = robot.get_state()

        # 2.5) 速度外环：更新 p_ref / v_ref / PI 前馈
        if speed_ctrl is not None:
            p_ref, v_ref, v_target, v_err, tau_ff = speed_ctrl.update(
                dt, x[2], x[3]
            )
            x_ref[2] = p_ref
            x_ref[3] = v_ref
        else:
            tau_ff = 0.0

        # 3) LQR 计算轮子总力矩
        tau_w = -float((K_use @ (x - x_ref))[0]) + tau_ff
        tau_w = float(np.clip(tau_w, -20.0, 20.0))  # 总力矩限幅；每个轮子 tau_w/2

        # 3) 腿 PD
        tau_hl, tau_kl, tau_hr, tau_kr = leg_pd_torques(
            robot, knee_cmd, ff_hip, ff_knee, kp_hip, kd_hip, kp_knee, kd_knee
        )
        tau_hl = float(np.clip(tau_hl, -25.0, 25.0))
        tau_hr = float(np.clip(tau_hr, -25.0, 25.0))
        tau_kl = float(np.clip(tau_kl, -6.0, 6.0))
        tau_kr = float(np.clip(tau_kr, -6.0, 6.0))

        # 4) 写入执行器
        d.ctrl[:] = [tau_hl, tau_kl, 0.5 * tau_w, tau_hr, tau_kr, 0.5 * tau_w]

        # 5) 外部推力
        # 用 qfrc_applied 而不是 xfrc_applied，避免每步把 viewer 的 Perturb 外力清零。
        d.qfrc_applied[robot.root_dof] = 0.0
        if push != 0.0 and push_start <= t < push_start + push_duration:
            d.qfrc_applied[robot.root_dof] = push  # 自由关节 x 方向
        if key_push is not None:
            key_push.apply(d, robot.root_dof)

        # 6) 步进
        mujoco.mj_step(m, d)

        # 6.5) viewer 同步 + 实时节奏
        if viewer is not None:
            if step % viewer_every == 0 or step == n_steps - 1:
                viewer.sync()
                if not viewer.is_running():
                    print("[INFO] viewer 窗口已关闭，停止仿真。")
                    viewer_closed = True
                    break
            next_tick += dt / max(speed, 1e-6)
            now = time.perf_counter()
            if next_tick > now:
                time.sleep(next_tick - now)
            else:
                # 渲染跟不上时，不要累积欠账
                next_tick = now

        # 7) 记录
        if step % 5 == 0:
            theta, theta_dot, p, p_dot = x
            # 日志统一为“前进为正”：物理 +x 乘 FORWARD_SIGN
            log.append(
                [
                    t,
                    theta,
                    theta_dot,
                    FORWARD_SIGN * p,
                    FORWARD_SIGN * p_dot,
                    tau_w,
                    d.qpos[robot.root_qpos + 2],
                    d.qpos[robot.qadr["hip_L"]],
                    d.qpos[robot.qadr["knee_L"]],
                    d.qpos[robot.qadr["hip_R"]],
                    d.qpos[robot.qadr["knee_R"]],
                    knee_cmd,
                    height_ctrl.height() if height_ctrl is not None
                    else (0.13 + 0.4 * np.cos(knee / 2.0)),
                    theta_ref_cmd,
                    FORWARD_SIGN * v_ref,
                    FORWARD_SIGN * p_ref,
                    tau_ff,
                    FORWARD_SIGN * v_target,
                ]
            )

        # 简单跌倒检测
        if abs(x[0]) > 1.2 or d.qpos[robot.root_qpos + 2] < 0.15:
            fell = True
            print(f"[警告] t={t:.2f}s 机器人可能已经跌倒: theta={x[0]:.3f}, z={d.qpos[robot.root_qpos + 2]:.3f}")
            break

        step += 1

    log = np.array(log)
    if not fell and not viewer_closed:
        print("[OK] 仿真结束，机器人保持平衡。")
    return log


# ---------------------------------------------------------------------------
def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="双轮足机器人 LQR 平衡控制示例")
    parser.add_argument("--xml", type=str, default=str(here / "assets" / "robot.xml"))
    parser.add_argument("--knee", type=float, default=0.5, help="站立膝关节角 (rad)")
    parser.add_argument("--height-control", action="store_true",
                        help="启用腿长/高度控制（预计算 K(knee)/ff(knee)，+/- 调高度）")
    parser.add_argument("--knee-min", type=float, default=0.4,
                        help="腿长控制的最小 knee 角 (rad)")
    parser.add_argument("--knee-max", type=float, default=1.2,
                        help="腿长控制的最大 knee 角 (rad)")
    parser.add_argument("--height-rate", type=float, default=0.25,
                        help="腿长变化速率 (rad/s)")
    parser.add_argument("--height-step", type=float, default=0.01,
                        help="每次按 +/- 改变的高度 (m)")
    parser.add_argument("--pitch0", type=float, default=0.06, help="初始俯仰角 (rad)")
    parser.add_argument("--theta-trim", type=float, default=-0.03,
                        help="俯仰平衡点/IMU零偏 (rad)；换模型后重新标定")
    parser.add_argument("--auto-trim", action="store_true",
                        help="先跑 3s 自动标定俯仰平衡点，再正式仿真")
    # 当前默认 0.0：配合 --viewer 表示一直运行；headless 请显式给 --duration 8。
    parser.add_argument("--duration", type=float, default=0.0,
                        help="仿真时长 (s)；0 表示一直运行到关闭 viewer（仅 --viewer）")
    parser.add_argument("--push", type=float, default=0.0,
                        help="t=push_start 时施加的水平推力 (N)，默认 0（不自动推）")
    parser.add_argument("--push-start", type=float, default=3.0)
    parser.add_argument("--push-duration", type=float, default=0.1)
    parser.add_argument("--q", type=float, nargs=4, default=[100.0, 1.0, 500.0, 30.0],
                        metavar=("Q_TH", "Q_THD", "Q_P", "Q_VD"),
                        help="Q 对角: 俯仰/俯仰角速度/位置/速度")
    parser.add_argument("--r", type=float, default=1.0, help="R 标量")
    parser.add_argument("--speed-control", action="store_true",
                        help="启用速度外环（↑/↓ 前进/后退，X 停车）")
    parser.add_argument("--v-step", type=float, default=0.1,
                        help="每次按 ↑/↓ 改变的速度 (m/s)")
    parser.add_argument("--v-max", type=float, default=0.5,
                        help="速度指令上限 (m/s)")
    parser.add_argument("--v-ki", type=float, default=2.0,
                        help="速度 PI 积分增益 (Nm/m)")
    parser.add_argument("--v-accel", type=float, default=0.5,
                        help="速度规划加速度上限 (m/s^2)")
    parser.add_argument("--v-ref", type=float, default=0.0,
                        help="初始目标速度 (m/s)，正=前进；会按 --v-accel 平滑加速")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="运行结束后同时生成结果图（默认只保存 CSV）",
    )
    parser.add_argument("--viewer", action="store_true",
                        help="打开 MuJoCo 实时可视化窗口（需要 glfw）")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="viewer 播放速度倍率，1.0=实时，0.5=慢放，2.0=快放")
    parser.add_argument("--hold", action="store_true",
                        help="仿真结束后保持 viewer 窗口，直到你手动关闭")
    args = parser.parse_args()

    if args.duration <= 0 and not args.viewer:
        parser.error("--duration <= 0 只在 --viewer 模式下表示一直运行；headless 请给正数")

    if args.height_control or args.speed_control:
        if not (0.05 <= args.knee_min < args.knee_max <= 2.60):
            parser.error("需要 0.05 <= knee_min < knee_max <= 2.60")
        if not (args.knee_min <= args.knee <= args.knee_max):
            parser.error("--knee 必须在 [knee_min, knee_max] 内")

    robot = Robot(args.xml)
    m = robot.model
    dt = float(m.opt.timestep)

    print("=" * 70)
    print("模型:", args.xml)
    print(f"nq={m.nq}, nv={m.nv}, nu={m.nu}, dt={dt}")
    print("=" * 70)

    # 1) 物理参数
    params = compute_parameters(robot, args.knee)
    print("\n[1] 轮式倒立摆参数 (由 MuJoCo 模型自动计算)")
    for k in ("m_b", "m_w", "m_total", "l", "I_b", "I_w", "r", "M_eff", "D", "com_x"):
        print(f"    {k:8s} = {params[k]: .6f}")

    # 2) A, B
    A, B = params["A"], params["B"]
    print("\n[2] 连续线性模型 x_dot = A x + B u")
    print("A =\n", np.array2string(A, precision=4, suppress_small=True))
    print("B =\n", np.array2string(B, precision=4, suppress_small=True))
    print("开环特征值:", np.linalg.eigvals(A))

    # 3) 离散化 + LQR
    Ad, Bd = discretize(A, B, dt)
    Q = np.diag(np.asarray(args.q, dtype=float))
    R = np.array([[float(args.r)]])
    K, P, it = solve_discrete_lqr(Ad, Bd, Q, R)
    print(f"\n[3] LQR: Q=diag({args.q}), R={args.r}")
    print(f"    Riccati 迭代 {it} 次收敛")
    print("    K =", np.array2string(K, precision=4, suppress_small=True))
    print("    闭环特征值 (连续近似):",
          np.linalg.eigvals(A - B @ K))
    print("    闭环离散特征值 |lambda|max =",
          np.max(np.abs(np.linalg.eigvals(Ad - Bd @ K))))

    # 4) 可选：自动标定俯仰平衡点
    theta_trim = args.theta_trim
    if args.auto_trim:
        print("\n[4] 自动标定俯仰平衡点（先以 theta_ref=0 稳定 3s）...")
        log_trim = run(
            robot, K, args.knee, 0.0, 0.0, 3.0, 0.0,
            args.push_start, args.push_duration,
        )
        if len(log_trim):
            theta_trim = float(log_trim[-1, 1])
        print(f"    自动 trim = {theta_trim:.4f} rad ({np.degrees(theta_trim):.2f} deg)")

    # 4b) 可选：预计算 K(knee)/ff(knee) 表
    knee_schedule = None
    height_ctrl = None
    if args.height_control or args.speed_control:
        print("\n[4b] 预计算 K(knee)/ff(knee)/theta_trim(knee) 表 ...")
        knee_schedule = KneeSchedule(
            robot, args.q, args.r, args.knee_min, args.knee_max
        )
        if args.height_control:
            height_ctrl = HeightControl(
                args.knee, args.knee_min, args.knee_max,
                args.height_rate, args.height_step,
            )
        # 建表会重置 data，重新摆回初始姿态
        robot.set_standing_pose(args.knee, pitch=args.pitch0)
        mujoco.mj_forward(m, robot.data)
        print(f"    {knee_schedule.summary()}")
        if height_ctrl is not None:
            print(f"    初始高度约 {height_ctrl.height():.3f} m")
            if args.knee < 0.7:
                print("[提示] 当前 knee 接近直腿，向上空间很小；建议用 --knee 0.9 做升降实验。")

    speed_ctrl = None
    if args.speed_control:
        speed_ctrl = SpeedControl(
            v_max=args.v_max, step=args.v_step, ki=args.v_ki,
            a_max=args.v_accel,
            v_target0=FORWARD_SIGN * args.v_ref,
            v_ref0=0.0,
        )
        print(f"\n[4c] 速度外环已启用：v_max={args.v_max} m/s, "
              f"step={args.v_step} m/s, ki={args.v_ki}, "
              f"a_max={args.v_accel} m/s^2")

    # 5) 正式仿真
    viewer = None
    key_push = None
    if args.viewer:
        try:
            import mujoco.viewer as mj_viewer  # 延迟导入：没有 glfw 时也能用 headless 模式
            import glfw

            key_push = KeyboardPush(dt)

            def key_callback(keycode):
                # ↑ / ↓：前进 / 后退速度
                if keycode == glfw.KEY_UP:
                    if speed_ctrl is not None:
                        v = speed_ctrl.nudge(-args.v_step)
                        print(f"[key] ↑ 前进 v_cmd={-v:+.2f} m/s")
                    else:
                        print("[key] ↑ 需要 --speed-control")
                elif keycode == glfw.KEY_DOWN:
                    if speed_ctrl is not None:
                        v = speed_ctrl.nudge(+args.v_step)
                        print(f"[key] ↓ 后退 v_cmd={-v:+.2f} m/s")
                    else:
                        print("[key] ↓ 需要 --speed-control")

                # + / -：升高 / 降低腿长
                elif keycode in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
                    if height_ctrl is not None:
                        height_ctrl.nudge_height(+args.height_step)
                        print(f"[key] + 升高 {args.height_step * 100:g} cm")
                    else:
                        print("[key] + 需要 --height-control")
                elif keycode in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
                    if height_ctrl is not None:
                        height_ctrl.nudge_height(-args.height_step)
                        print(f"[key] - 降低 {args.height_step * 100:g} cm")
                    else:
                        print("[key] - 需要 --height-control")

                # ← / →：预留给转向，暂未实现
                elif keycode == glfw.KEY_LEFT:
                    print("[key] ← 转向预留，暂未实现")
                elif keycode == glfw.KEY_RIGHT:
                    print("[key] → 转向预留，暂未实现")

                # W / S 已取消，避免和 MuJoCo 快捷键冲突
                elif keycode in (glfw.KEY_W, glfw.KEY_S):
                    print("[key] W/S 已取消，请用 ↑/↓ 控制前进/后退")

                elif keycode == glfw.KEY_P:
                    running = toggle_viewer_run(viewer)
                    if running is None:
                        print("[key] P：无法读取 viewer 的 run 标志")
                    else:
                        print("[key] 继续" if running else "[key] 暂停")
                elif keycode == glfw.KEY_O:
                    key_push.request_reset()
                    print("[key] O：重置到初始姿态")
                elif keycode == glfw.KEY_X:
                    if speed_ctrl is not None:
                        speed_ctrl.stop()
                        print("[key] X 停车")
                    else:
                        print("[key] X 需要 --speed-control")

            # 先摆好初始姿态，viewer 打开时就能看到正确的站姿
            robot.set_standing_pose(args.knee, pitch=args.pitch0)
            mujoco.mj_forward(m, robot.data)

            viewer = mj_viewer.launch_passive(
                m, robot.data, key_callback=key_callback
            )
            # 镜头跟随 trunk，侧前方视角，方便看俯仰
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = robot.trunk
            viewer.cam.distance = 1.8
            viewer.cam.elevation = -12.0
            viewer.cam.azimuth = 90.0
            print("[viewer] 窗口已打开：鼠标左键旋转，右键平移，滚轮缩放。")
            print("[viewer] 交互控制：")
            print("         - P：暂停/继续；O：重置到初始姿态")
            if speed_ctrl is not None:
                print("         - ↑ / ↓：前进 / 后退速度 "
                      f"(每步 {args.v_step:g} m/s)；X：停车")
            else:
                print("         - ↑ / ↓：速度控制（需要 --speed-control）")
            if height_ctrl is not None:
                print("         - + / -：升高 / 降低腿长（每次 "
                      f"{args.height_step * 100:g} cm）")
            else:
                print("         - + / -：高度控制（需要 --height-control）")
            print("         - ← / →：转向预留（暂未实现）")
            print("         - W / S 已取消，避免和 MuJoCo 快捷键冲突")
            print("         - 或在左侧 Perturb 面板勾选后，用鼠标拖拽 trunk 施加外力")
            print("         - 注意：不要点 Reload；passive 模式下它会换掉模型/数据，和 Python 循环不同步")
        except Exception as e:
            print("[警告] 打开 viewer 失败:", e)
            print("       如果你的环境没有 glfw，请先执行: pip install glfw")
            print("       本次将自动退回 headless 仿真。")
            viewer = None
            key_push = None

    # duration<=0 只在 viewer 下有意义；如果 viewer 没打开，避免无限 headless 仿真
    if viewer is None and args.duration <= 0:
        print("[警告] viewer 未打开，duration<=0 无法无限运行；本次改为 8 s。")
        args.duration = 8.0

    step_no = 5 if args.auto_trim else 4
    if args.duration <= 0:
        print(f"\n[{step_no}] 开始仿真（无限模式：关闭 viewer 窗口结束）...")
    else:
        print(f"\n[{step_no}] 开始仿真（{args.duration:g} s）...")
    try:
        log = run(
            robot, K, args.knee, theta_trim, args.pitch0,
            args.duration, args.push, args.push_start, args.push_duration,
            viewer=viewer, speed=args.speed, key_push=key_push,
            knee_schedule=knee_schedule, height_ctrl=height_ctrl,
            speed_ctrl=speed_ctrl,
        )
    finally:
        if viewer is not None:
            if args.hold and viewer.is_running():
                print("[viewer] 仿真结束，窗口保持打开；关闭窗口即可退出。")
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.02)
            viewer.close()

    if len(log):
        print(f"\n[{step_no + 1}] 统计")
        print(f"    max |pitch| = {np.degrees(np.max(np.abs(log[:, 1]))):.2f} deg")
        print(f"    max |x|     = {np.max(np.abs(log[:, 3])):.3f} m")
        print(f"    max |tau_w| = {np.max(np.abs(log[:, 5])):.2f} Nm")
        print(f"    final pitch = {np.degrees(log[-1, 1]):.2f} deg")
        print(f"    final x     = {log[-1, 3]:.3f} m")
        if log.shape[1] > 12:
            print(f"    final knee  = {log[-1, 11]:.3f} rad")
            print(f"    final height= {log[-1, 12]:.3f} m")
        if log.shape[1] > 16:
            print(f"    final v_ref = {log[-1, 14]:+.3f} m/s")
            print(f"    final p_ref = {log[-1, 15]:+.3f} m")
        if log.shape[1] > 17:
            print(f"    final v_target = {log[-1, 17]:+.3f} m/s")

        # 日志总是保存；默认不画图，只有 --plot 才生成 PNG
        out_csv = here / "lqr_balance_log.csv"
        header = ("t,theta,theta_dot,p,p_dot,tau_w,z,hip_L,knee_L,hip_R,knee_R,"
                  "knee_cmd,height,theta_ref,v_ref,p_ref,tau_ff,v_target")
        np.savetxt(out_csv, log, delimiter=",", header=header, comments="")
        print(f"[OK] 日志已保存: {out_csv}")

        # 保存元数据，供 plot_lqr_log.py 读取 theta_trim
        meta_path = here / "lqr_balance_meta.json"
        meta = {
            "theta_trim": float(theta_trim),
            "knee": float(args.knee),
            "q": [float(x) for x in args.q],
            "r": float(args.r),
            "duration": float(args.duration),
            "pitch0": float(args.pitch0),
            "push": float(args.push),
            "push_start": float(args.push_start),
            "push_duration": float(args.push_duration),
            "height_control": bool(args.height_control),
            "knee_min": float(args.knee_min),
            "knee_max": float(args.knee_max),
            "height_rate": float(args.height_rate),
            "height_step": float(args.height_step),
            "speed_control": bool(args.speed_control),
            "v_step": float(args.v_step),
            "v_max": float(args.v_max),
            "v_ki": float(args.v_ki),
            "v_accel": float(args.v_accel),
            "v_ref": float(args.v_ref),
        }
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[OK] 元数据已保存: {meta_path}")

        if args.plot:
            from plot_lqr_log import plot_log

            out_png = here / "lqr_balance_result.png"
            plot_log(
                log, theta_trim, out_png,
                push_start=args.push_start if args.push != 0.0 else None,
            )


if __name__ == "__main__":
    main()
