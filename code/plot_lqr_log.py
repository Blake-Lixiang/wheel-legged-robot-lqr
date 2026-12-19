# -*- coding: utf-8 -*-
"""
从 lqr_balance.py 保存的 CSV 生成结果图。

用法:
    python code/plot_lqr_log.py                  # 默认五联图 + 四状态实际/目标图
    python code/plot_lqr_log.py --mode ref       # 只画四状态实际/目标图
    python code/plot_lqr_log.py --mode default   # 只画完整五联图（含轮力矩）
    python code/plot_lqr_log.py --show
    python code/plot_lqr_log.py --csv code/lqr_balance_log.csv --out code/result.png
    python code/plot_lqr_log.py --theta-trim -0.03
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

# 和主程序用同一个 matplotlib 缓存目录，避免权限问题
_MPL_DIR = Path(tempfile.gettempdir()) / "mplconfig_wheel_leg"
_MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))

import matplotlib

# 默认只保存 PNG；加 --show 才开窗口
if "--show" in sys.argv:
    try:
        matplotlib.use("TkAgg")
    except Exception:
        matplotlib.use("Agg")
else:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def load_log(csv_path: Path) -> np.ndarray:
    """读取 lqr_balance.py 保存的 CSV（第一行是表头）。"""
    log = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if log.ndim != 2 or log.shape[1] < 6:
        raise ValueError(
            f"CSV 格式不对: shape={log.shape}，至少需要 6 列 "
            "(t,theta,theta_dot,p,p_dot,tau_w)"
        )
    return log


def read_meta(csv_path: Path) -> dict:
    """读取同目录的 lqr_balance_meta.json。"""
    meta_path = csv_path.parent / "lqr_balance_meta.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def plot_log(
    log: np.ndarray,
    theta_trim: float,
    out_png: Path,
    *,
    theta_dot_ref: float = 0.0,
    p_ref: float = 0.0,
    v_ref: float = 0.0,
    push_start: float | None = None,
    show: bool = False,
    dpi: int = 150,
) -> None:
    t = log[:, 0]
    theta = log[:, 1]
    theta_dot = log[:, 2]
    p = log[:, 3]
    v = log[:, 4]
    tau = log[:, 5]

    fig, axs = plt.subplots(5, 1, figsize=(10, 13), sharex=True)

    theta_target = (
        log[:, 13] if log.shape[1] > 13
        else np.full_like(t, theta_trim)
    )
    axs[0].plot(t, np.degrees(theta), lw=1.5, label="actual")
    axs[0].plot(
        t, np.degrees(theta_target), color="tab:red", ls="--", lw=1.2,
        label="target",
    )
    axs[0].set_ylabel("pitch (deg)")
    axs[0].legend(loc="best")
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(t, np.degrees(theta_dot), lw=1.5, label="actual")
    axs[1].axhline(
        np.degrees(theta_dot_ref), color="tab:red", ls="--", lw=1.2,
        label=f"target = {np.degrees(theta_dot_ref):.2f} deg/s",
    )
    axs[1].set_ylabel("pitch rate (deg/s)")
    axs[1].legend(loc="best")
    axs[1].grid(True, alpha=0.3)

    p_target = (
        log[:, 15] if log.shape[1] > 15
        else np.full_like(t, p_ref)
    )
    axs[2].plot(t, p, lw=1.5, label="actual")
    axs[2].plot(
        t, p_target, color="tab:red", ls="--", lw=1.2, label="target"
    )
    axs[2].set_ylabel("position (m, forward +)")
    axs[2].legend(loc="best")
    axs[2].grid(True, alpha=0.3)

    v_planned = (
        log[:, 14] if log.shape[1] > 14
        else np.full_like(t, v_ref)
    )
    axs[3].plot(t, v, lw=1.5, label="actual")
    axs[3].plot(
        t, v_planned, color="tab:red", ls="--", lw=1.2,
        label="v_ref (ramped)",
    )
    if log.shape[1] > 17:
        axs[3].plot(
            t, log[:, 17], color="gray", ls=":", lw=1.2,
            label="v_target",
        )
    axs[3].set_ylabel("velocity (m/s, forward +)")
    axs[3].legend(loc="best")
    axs[3].grid(True, alpha=0.3)

    axs[4].plot(t, tau, lw=1.5, color="tab:orange")
    axs[4].set_ylabel("wheel torque (Nm)")
    axs[4].set_xlabel("time (s)")
    axs[4].grid(True, alpha=0.3)

    if push_start is not None:
        for ax in axs:
            ax.axvline(push_start, color="gray", ls=":", lw=1.0, alpha=0.8)

    fig.suptitle("LQR balance: actual vs target")
    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi)
    print(f"[OK] 结果图已保存: {out_png}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_ref_log(
    log: np.ndarray,
    theta_ref: float,
    theta_dot_ref: float,
    p_ref: float,
    v_ref: float,
    out_png: Path,
    *,
    push_start: float | None = None,
    show: bool = False,
    dpi: int = 150,
) -> None:
    """画 实际值 vs 目标值：俯仰角、俯仰角速度、位置、速度。"""
    t = log[:, 0]
    theta = log[:, 1]
    theta_dot = log[:, 2]
    p = log[:, 3]
    v = log[:, 4]

    fig, axs = plt.subplots(4, 1, figsize=(10, 10), sharex=True)

    theta_target = (
        log[:, 13] if log.shape[1] > 13
        else np.full_like(t, theta_ref)
    )
    axs[0].plot(t, np.degrees(theta), lw=1.5, label="actual")
    axs[0].plot(
        t, np.degrees(theta_target), color="tab:red", ls="--", lw=1.2,
        label="target",
    )
    axs[0].set_ylabel("pitch (deg)")
    axs[0].legend(loc="best")
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(t, np.degrees(theta_dot), lw=1.5, label="actual")
    axs[1].axhline(
        np.degrees(theta_dot_ref), color="tab:red", ls="--", lw=1.2,
        label=f"target = {np.degrees(theta_dot_ref):.2f} deg/s",
    )
    axs[1].set_ylabel("pitch rate (deg/s)")
    axs[1].legend(loc="best")
    axs[1].grid(True, alpha=0.3)

    p_target = (
        log[:, 15] if log.shape[1] > 15
        else np.full_like(t, p_ref)
    )
    axs[2].plot(t, p, lw=1.5, label="actual")
    axs[2].plot(
        t, p_target, color="tab:red", ls="--", lw=1.2, label="target"
    )
    axs[2].set_ylabel("position (m, forward +)")
    axs[2].legend(loc="best")
    axs[2].grid(True, alpha=0.3)

    v_planned = (
        log[:, 14] if log.shape[1] > 14
        else np.full_like(t, v_ref)
    )
    axs[3].plot(t, v, lw=1.5, label="actual")
    axs[3].plot(
        t, v_planned, color="tab:red", ls="--", lw=1.2,
        label="v_ref (ramped)",
    )
    if log.shape[1] > 17:
        axs[3].plot(
            t, log[:, 17], color="gray", ls=":", lw=1.2,
            label="v_target",
        )
    axs[3].set_ylabel("velocity (m/s, forward +)")
    axs[3].set_xlabel("time (s)")
    axs[3].legend(loc="best")
    axs[3].grid(True, alpha=0.3)

    if push_start is not None:
        for ax in axs:
            ax.axvline(push_start, color="gray", ls=":", lw=1.0, alpha=0.8)

    fig.suptitle("Actual vs target: pitch, pitch rate, position, velocity")
    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi)
    print(f"[OK] 实际/目标对比图已保存: {out_png}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    here = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(description="从 LQR 仿真 CSV 生成结果图")
    parser.add_argument(
        "--csv",
        type=str,
        default=str(here / "lqr_balance_log.csv"),
        help="输入 CSV 路径",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(here / "lqr_balance_result.png"),
        help="完整五联图的输出 PNG 路径",
    )
    parser.add_argument(
        "--out-ref",
        type=str,
        default=str(here / "lqr_balance_ref.png"),
        help="四状态实际/目标对比图的输出 PNG 路径",
    )
    parser.add_argument(
        "--mode",
        choices=("default", "ref", "both"),
        default="both",
        help="画哪种图：default=完整五联图，ref=四状态实际/目标，both=两张都画",
    )
    parser.add_argument(
        "--theta-dot-ref",
        type=float,
        default=0.0,
        help="俯仰角速度目标值 (rad/s)，当前控制器为 0",
    )
    parser.add_argument(
        "--p-ref",
        type=float,
        default=0.0,
        help="位置目标值 (m)，当前控制器为 0",
    )
    parser.add_argument(
        "--v-ref",
        type=float,
        default=0.0,
        help="轮轴速度目标值 (m/s)，当前控制器为 0",
    )
    parser.add_argument(
        "--theta-trim",
        type=float,
        default=None,
        help="俯仰目标角 (rad)；不填则读 lqr_balance_meta.json，再不行用 -0.03",
    )
    parser.add_argument(
        "--push-start",
        type=float,
        default=None,
        help="扰动时刻 (s)，用于画灰色竖线；不填则读 meta 文件",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="显示图像窗口（默认只保存 PNG）",
    )
    parser.add_argument("--dpi", type=int, default=150, help="输出分辨率")
    args = parser.parse_args()

    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.exists():
        raise SystemExit(f"找不到 CSV: {csv_path}")

    log = load_log(csv_path)
    meta = read_meta(csv_path)

    theta_trim = args.theta_trim
    if theta_trim is None:
        if "theta_trim" in meta:
            theta_trim = float(meta["theta_trim"])
        else:
            theta_trim = -0.03
            print("[提示] 没找到 theta_trim，使用默认 -0.03；可用 --theta-trim 指定")

    push_start = args.push_start
    if push_start is None and float(meta.get("push", 0.0)) != 0.0:
        if "push_start" in meta:
            push_start = float(meta["push_start"])

    out_png = Path(args.out).expanduser().resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_ref = Path(args.out_ref).expanduser().resolve()
    out_ref.parent.mkdir(parents=True, exist_ok=True)

    if args.mode in ("default", "both"):
        plot_log(
            log, theta_trim, out_png,
            theta_dot_ref=args.theta_dot_ref,
            p_ref=args.p_ref,
            v_ref=args.v_ref,
            push_start=push_start,
            show=False,
            dpi=args.dpi,
        )

    if args.mode in ("ref", "both"):
        plot_ref_log(
            log, theta_trim, args.theta_dot_ref, args.p_ref, args.v_ref,
            out_ref, push_start=push_start, show=args.show, dpi=args.dpi,
        )


if __name__ == "__main__":
    main()
