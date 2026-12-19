# -*- coding: utf-8 -*-
"""
标定 theta_trim(knee)：每个 knee 下让机器人稳定几秒，记录最终俯仰角。

生成 code/theta_trim_table.json，lqr_balance.py 的 KneeSchedule 会自动读取。

用法:
    python code/calibrate_trim.py
    python code/calibrate_trim.py --duration 5 --n 17
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lqr_balance import (
    Robot,
    compute_parameters,
    discretize,
    solve_discrete_lqr,
    run,
)


def main() -> None:
    here = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(description="标定 theta_trim(knee)")
    parser.add_argument("--knee-min", type=float, default=0.4)
    parser.add_argument("--knee-max", type=float, default=1.2)
    parser.add_argument("--n", type=int, default=17)
    parser.add_argument("--q", type=float, nargs=4,
                        default=[100.0, 1.0, 500.0, 30.0],
                        metavar=("Q_TH", "Q_THD", "Q_P", "Q_VD"))
    parser.add_argument("--r", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=5.0,
                        help="每个 knee 的稳定时间 (s)")
    parser.add_argument("--out", type=str,
                        default=str(here / "theta_trim_table.json"))
    args = parser.parse_args()

    robot = Robot(str(here / "assets" / "robot.xml"))
    dt = float(robot.model.opt.timestep)
    Q = np.diag(np.asarray(args.q, dtype=float))
    R = np.array([[float(args.r)]])

    knee_grid = np.linspace(args.knee_min, args.knee_max, args.n)
    trims = []
    final_x = []
    max_pitch = []

    print("=" * 78)
    print("theta_trim(knee) 标定")
    print(f"knee: {args.knee_min:.2f} .. {args.knee_max:.2f} rad, n={args.n}")
    print(f"每个 knee 稳定 {args.duration:g} s，Q={args.q}, R={args.r}")
    print("=" * 78)

    for k in knee_grid:
        params = compute_parameters(robot, float(k))
        Ad, Bd = discretize(params["A"], params["B"], dt)
        K, _, _ = solve_discrete_lqr(Ad, Bd, Q, R)

        # 用 theta_ref=0 起步；最终俯仰角与 trim 基本无关，记录的就是静态平衡角
        log = run(
            robot, K, float(k), 0.0, 0.0,
            args.duration, 0.0, 3.0, 0.1,
        )

        if len(log) == 0:
            print(f"knee={k:.3f}  [跳过] 没有日志")
            trims.append(np.nan)
            final_x.append(np.nan)
            max_pitch.append(np.nan)
            continue

        trim = float(log[-1, 1])
        fx = float(log[-1, 3])
        mp = float(np.max(np.abs(log[:, 1])))
        trims.append(trim)
        final_x.append(fx)
        max_pitch.append(mp)

        print(
            f"knee={k:.3f}  theta_trim={trim:+.4f} rad "
            f"({np.degrees(trim):+.2f} deg)  final_x={fx:+.3f} m  "
            f"max_pitch={np.degrees(mp):.2f} deg"
        )

    # 去掉 NaN（如果有跌倒/跳过的点），并保证 knee 单调
    trims_arr = np.asarray(trims, dtype=float)
    valid = np.isfinite(trims_arr)
    knee_valid = knee_grid[valid]
    trims_valid = trims_arr[valid]

    out_path = Path(args.out)
    out_path.write_text(
        json.dumps(
            {
                "knee": knee_valid.tolist(),
                "theta_trim": trims_valid.tolist(),
                "final_x": np.asarray(final_x, dtype=float)[valid].tolist(),
                "q": [float(x) for x in args.q],
                "r": float(args.r),
                "duration": float(args.duration),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[OK] 标定表已保存: {out_path}")
    print("现在运行 lqr_balance.py --height-control ... 会自动读取并插值。")


if __name__ == "__main__":
    main()
