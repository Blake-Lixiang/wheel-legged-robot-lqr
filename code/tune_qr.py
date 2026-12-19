# -*- coding: utf-8 -*-
"""
Q/R 调参对比脚本。

它会用同一组初始条件/推力，依次跑多组 Q/R，保存：
  - qr_runs/<name>.csv        每组原始日志
  - qr_runs/summary.csv       指标汇总
  - qr_runs/compare.png       俯仰/俯仰角速度/位置/速度/轮力矩对比图
  - qr_runs/<name>.png        每组单独曲线（--save-plots）

用法:
    python code/tune_qr.py
    python code/tune_qr.py --duration 10 --pitch0 0.08 --push 40
    python code/tune_qr.py --save-plots

要改候选 Q/R，直接编辑下面的 CANDIDATES。
"""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path

_MPL_DIR = Path(tempfile.gettempdir()) / "mplconfig_wheel_leg"
_MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lqr_balance import Robot, compute_parameters, discretize, solve_discrete_lqr, run
from plot_lqr_log import plot_log


# ============================================================
# 候选 Q/R：按你关心的方向改这里
# Q = [q_theta, q_theta_dot, q_p, q_v]
# R = 轮子力矩权重（标量）
# ============================================================
CANDIDATES = [
    ("default",      (100.0,  1.0, 100.0, 10.0), 1.0),
    ("pitch_stiff",  (300.0, 10.0, 100.0, 10.0), 1.0),
    ("pitch_damped", (100.0, 20.0, 100.0, 10.0), 1.0),
    ("pos_strong",   (100.0,  1.0, 500.0, 30.0), 1.0),
    ("gentle",       (100.0,  1.0, 100.0, 10.0), 3.0),
    ("aggressive",   (300.0, 10.0, 300.0, 30.0), 0.5),
    ("balanced",     (300.0, 10.0, 300.0, 30.0), 1.0),
    ("balanced_soft",(300.0, 20.0, 200.0, 20.0), 1.5),
    ("pitch_focus",  (500.0, 20.0, 100.0, 10.0), 1.0),
]


def metrics(log: np.ndarray, theta_trim: float) -> dict:
    t = log[:, 0]
    theta = log[:, 1]
    theta_dot = log[:, 2]
    p = log[:, 3]
    v = log[:, 4]
    tau = log[:, 5]

    err = np.abs(theta - theta_trim)
    bad = np.where(err > 0.02)[0]  # 1.15 deg
    settle_time = float(t[bad[-1]]) if len(bad) else 0.0

    return {
        "max_pitch_dev_deg": float(np.degrees(np.max(err))),
        "rms_pitch_deg": float(np.degrees(np.sqrt(np.mean(err**2)))),
        "final_pitch_dev_deg": float(np.degrees(abs(theta[-1] - theta_trim))),
        "settle_time_s": settle_time,
        "max_pitch_rate_deg_s": float(np.degrees(np.max(np.abs(theta_dot)))),
        "rms_pitch_rate_deg_s": float(np.degrees(np.sqrt(np.mean(theta_dot**2)))),
        "max_x_m": float(np.max(np.abs(p))),
        "final_x_abs_m": float(abs(p[-1])),
        "max_v_m_s": float(np.max(np.abs(v))),
        "rms_v_m_s": float(np.sqrt(np.mean(v**2))),
        "final_v_abs_m_s": float(abs(v[-1])),
        "max_tau_nm": float(np.max(np.abs(tau))),
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Q/R 调参对比")
    parser.add_argument("--knee", type=float, default=0.5)
    parser.add_argument("--pitch0", type=float, default=0.06)
    parser.add_argument("--theta-trim", type=float, default=-0.03)
    parser.add_argument("--theta-dot-ref", type=float, default=0.0,
                        help="俯仰角速度目标 (rad/s)")
    parser.add_argument("--p-ref", type=float, default=0.0,
                        help="位置目标 (m)")
    parser.add_argument("--v-ref", type=float, default=0.0,
                        help="速度目标 (m/s)")
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--push", type=float, default=30.0)
    parser.add_argument("--push-start", type=float, default=3.0)
    parser.add_argument("--push-duration", type=float, default=0.1)
    parser.add_argument("--out-dir", type=str, default=str(here / "qr_runs"))
    parser.add_argument("--save-plots", action="store_true",
                        help="为每组候选额外保存单独 PNG")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    robot = Robot(str(here / "assets" / "robot.xml"))
    params = compute_parameters(robot, args.knee)
    Ad, Bd = discretize(params["A"], params["B"], robot.model.opt.timestep)

    rows = []
    logs = []

    print("=" * 100)
    print("Q/R 调参对比")
    print(f"场景: knee={args.knee}, pitch0={args.pitch0}, duration={args.duration}s, "
          f"push={args.push}N @ {args.push_start}s")
    print("=" * 100)

    for name, q_diag, r_scalar in CANDIDATES:
        Q = np.diag(np.asarray(q_diag, dtype=float))
        R = np.array([[float(r_scalar)]])
        K, _, _ = solve_discrete_lqr(Ad, Bd, Q, R)

        log = run(
            robot, K, args.knee, args.theta_trim, args.pitch0,
            args.duration, args.push, args.push_start, args.push_duration,
        )
        if len(log) == 0:
            print(f"[跳过] {name}: 没有日志")
            continue

        m = metrics(log, args.theta_trim)
        row = {
            "name": name,
            "q_theta": q_diag[0],
            "q_theta_dot": q_diag[1],
            "q_p": q_diag[2],
            "q_v": q_diag[3],
            "r": r_scalar,
            "K0": float(K[0, 0]),
            "K1": float(K[0, 1]),
            "K2": float(K[0, 2]),
            "K3": float(K[0, 3]),
            **m,
        }
        rows.append(row)
        logs.append((name, log))

        np.savetxt(
            out_dir / f"{name}.csv", log, delimiter=",",
            header="t,theta,theta_dot,p,p_dot,tau_w,z,hip_L,knee_L,hip_R,knee_R,knee_cmd,height,theta_ref,v_ref,p_ref,tau_ff,v_target",
            comments="",
        )
        if args.save_plots:
            plot_log(log, args.theta_trim, out_dir / f"{name}.png")

        print(
            f"{name:<14} "
            f"K=[{K[0,0]:7.2f},{K[0,1]:7.2f},{K[0,2]:7.2f},{K[0,3]:7.2f}]  "
            f"maxdev={m['max_pitch_dev_deg']:5.2f}deg  "
            f"rms={m['rms_pitch_deg']:5.2f}deg  "
            f"settle={m['settle_time_s']:4.2f}s  "
            f"maxx={m['max_x_m']:5.2f}m  "
            f"finalx={m['final_x_abs_m']:5.3f}m  "
            f"vmax={m['max_v_m_s']:5.2f}m/s  "
            f"vend={m['final_v_abs_m_s']:5.3f}m/s  "
            f"maxtau={m['max_tau_nm']:5.2f}Nm"
        )

    if not rows:
        raise SystemExit("没有成功运行的候选")

    # summary.csv（utf-8-sig 方便 Excel 打开）
    summary_path = out_dir / "summary.csv"
    fieldnames = list(rows[0].keys())
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[OK] 指标汇总: {summary_path}")

    # 对比图：俯仰、俯仰角速度、位置、速度、轮力矩
    fig, axs = plt.subplots(5, 1, figsize=(11, 14), sharex=True)
    for name, log in logs:
        t = log[:, 0]
        axs[0].plot(t, np.degrees(log[:, 1]), lw=1.2, label=name)
        axs[1].plot(t, np.degrees(log[:, 2]), lw=1.2, label=name)
        axs[2].plot(t, log[:, 3], lw=1.2, label=name)
        axs[3].plot(t, log[:, 4], lw=1.2, label=name)
        axs[4].plot(t, log[:, 5], lw=1.2, label=name)

    # 目标线
    axs[0].axhline(np.degrees(args.theta_trim), color="k", ls="--", lw=1.2, label="target")
    axs[1].axhline(np.degrees(args.theta_dot_ref), color="k", ls="--", lw=1.2)
    axs[2].axhline(args.p_ref, color="k", ls="--", lw=1.2)
    axs[3].axhline(args.v_ref, color="k", ls="--", lw=1.2)

    # 扰动时刻
    for ax in axs:
        ax.axvline(args.push_start, color="gray", ls=":", lw=1.0, alpha=0.8)

    axs[0].set_ylabel("pitch (deg)")
    axs[0].legend(ncol=3, fontsize=7)
    axs[1].set_ylabel("pitch rate (deg/s)")
    axs[2].set_ylabel("position x (m)")
    axs[3].set_ylabel("velocity v (m/s)")
    axs[4].set_ylabel("wheel torque (Nm)")
    axs[4].set_xlabel("time (s)")

    for ax in axs:
        ax.grid(True, alpha=0.3)

    fig.suptitle("Q/R comparison: pitch, pitch rate, position, velocity, torque")
    fig.tight_layout()
    compare_path = out_dir / "compare.png"
    fig.savefig(compare_path, dpi=150)
    plt.close(fig)
    print(f"[OK] 对比图: {compare_path}")


if __name__ == "__main__":
    main()
