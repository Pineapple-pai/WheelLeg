#!/usr/bin/env python3
"""用多个静态姿态的最小二乘拟合关节零位 b。

模型约定 ``q_model = s * J + b``，其中 ``q_model`` 是杆相对车体的实测角。
把每个姿态的 ``J`` 和换算好的模型角 ``beta``（从 +y 前向量起、逆时针为正，
单位度）喂进来，脚本拟合斜率 ``s`` 与截距 ``b``。

斜率必须接近 ±1——这是对读数可信度的硬检验：link4/link2 都是主动杆，
与闭链无关，J 转多少度杆就转多少度。斜率明显偏离 ±1 说明读数或换算有问题。

数据用 ``--data`` 传，每项 ``J:beta``，逗号分隔（用 ``--data=`` 等号形式可避免
负数被当成选项）::

    python3 scripts/fit_joint_zero.py --joint link4 --data=0.613:-42,0.854:-56,0.613:-42

    python3 scripts/fit_joint_zero.py --joint link2 --data=-1.095:-140,-1.095:-140,-0.694:-125
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

# 零位图像角：q=0 时杆指向的方向（度，从 +y 前向量起逆时针为正）
BETA0 = {
    "link4": -22.58,   # C 点 (0, +0.087263, -0.036268)
    "link2": -157.42,  # A/B 点 (0, -0.087263, -0.036268) / (0, -0.193919, -0.080595)
}


def parse_data(text: str) -> tuple[np.ndarray, np.ndarray]:
    J_rad: list[float] = []
    beta: list[float] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 2:
            raise ValueError(f"数据项应为 J:beta，收到 {item!r}")
        J_rad.append(float(parts[0]))
        beta.append(float(parts[1]))
    if len(J_rad) < 2:
        raise ValueError("至少需要两个姿态")
    return np.array(J_rad), np.array(beta)


def main() -> int:
    ap = argparse.ArgumentParser(description="多姿态最小二乘拟合关节零位 b")
    ap.add_argument("--joint", choices=sorted(BETA0), required=True)
    ap.add_argument("--data", required=True, help="多个 J:beta（弧度:度），逗号分隔")
    ap.add_argument("--beta0", type=float, default=None, help="零位模型角(度)，默认按关节从模型取")
    args = ap.parse_args()

    try:
        J, beta = parse_data(args.data)
    except ValueError as exc:
        print(f"数据解析失败: {exc}", file=sys.stderr)
        return 2

    beta0 = BETA0[args.joint] if args.beta0 is None else args.beta0
    q = beta - beta0  # 模型角(度)

    J_deg = J * 180.0 / math.pi
    A = np.vstack([J_deg, np.ones_like(J_deg)]).T
    (s, b_deg), *_ = np.linalg.lstsq(A, q, rcond=None)
    resid = q - (s * J_deg + b_deg)

    print(f"关节 {args.joint}  零位 beta0 = {beta0:+.2f} deg")
    print(f"{'点':>3} {'J(rad)':>9} {'J(deg)':>9} {'beta(deg)':>10} {'q(deg)':>9} {'残差':>8}")
    for i in range(J.size):
        print(
            f"{i + 1:>3} {J[i]:>9.4f} {J_deg[i]:>9.2f} {beta[i]:>10.2f} "
            f"{q[i]:>9.2f} {resid[i]:>8.2f}"
        )

    print()
    print(f"拟合斜率 s = {s:+.4f}   （理论必须接近 ±1）")
    print(f"拟合截距 b = {b_deg:+.2f} deg = {math.radians(b_deg):+.4f} rad")
    if J.size > 2:
        print(f"残差 RMS  = {float(np.sqrt(np.mean(resid ** 2))):.2f} deg")
    print()
    if abs(abs(s) - 1.0) > 0.05:
        print(f"⚠ 斜率偏离 ±1 达 {abs(abs(s) - 1.0):.3f}，读数或换算不可信，不要采用该 b")
    else:
        s_rounded = 1.0 if s > 0 else -1.0
        print(
            f"斜率可信。建议写入：s = {s_rounded:+.0f}, "
            f"b = {math.radians(b_deg):+.4f} rad ({b_deg:+.2f} deg)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
