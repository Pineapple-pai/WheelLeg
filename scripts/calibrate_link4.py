#!/usr/bin/env python3
"""反解 link4 的零位偏置 b，判据是「轮心相对髋轴的水平前后偏」。

不需要事先知道方向约定，也不需要相信当前 b：只要在某个静止姿态下
量出「轮轴螺栓中心」相对「髋轴螺栓中心」的前后偏 ``dx``（向前为正，mm），
再读出该姿态的线协议 J4 与模型 q_link2，就能反推::

    q_link4_real = 模型四连杆里前后偏等于 dx 的那个角
    b4 = q_link4_real - s * J4

同理可用来验证 link2：把 --link 换成 link2 时对应 J2 列的读数。

用法::

    # 轮心正对髋（铅垂线对齐，dx=0）
    python3 scripts/calibrate_link4.py --q2 -0.126 --j4-wire -0.516 --dx-mm 0

    # 目视/尺量：轮心在髋前 20 mm
    python3 scripts/calibrate_link4.py --q2 -0.126 --j4-wire -0.516 --dx-mm 20

    # 确认无误后写回 joint_map.py 的 J2/J3
    python3 scripts/calibrate_link4.py --q2 -0.126 --j4-wire -0.516 --dx-mm 20 --write

``--q2`` 用日志里 q 的第一列（模型角），``--j4-wire`` 用 ``[hold]`` 行里 wire 的
第二项（链路原始角）。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
XML = ROOT / "models" / "uz05_20261104" / "uz05_rl.xml"
JOINT_MAP_PY = ROOT / "scripts" / "joint_map.py"

ACT = [
    "left_J_chassis_link2",
    "left_J_chassis_link4",
    "right_J_chassis_link2",
    "right_J_chassis_link4",
]


def _load_model():
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    jid = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j): j
        for j in range(model.njnt)
    }
    wheel = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_right_wheel")
    hip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_leg_mount")
    return mujoco, model, data, jid, wheel, hip


def _offset(mujoco, model, data, jid, wheel, hip, q2: float, q4: float) -> float:
    """返回轮心相对髋轴的水平前后偏（+x 为前），四连杆用 equality 约束闭合。"""
    mujoco.mj_resetData(model, data)
    q = [q2, q4, q2, q4]
    for _ in range(2000):
        for name, value in zip(ACT, q):
            data.qpos[model.jnt_qposadr[jid[name]]] = value
        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        data.qpos[2] = 0.60
        data.qpos[3] = 1.0
        data.qpos[4:7] = 0.0
        data.qvel[:] = 0.0
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return float(data.xpos[wheel][0] - data.xpos[hip][0])


def solve_q4_for_dx(q2: float, dx_m: float) -> tuple[float, float]:
    """在给定 q_link2 下，求使前后偏等于 dx_m 的 q_link4。约 20 次二分，每次 2000 步。"""
    mujoco, model, data, jid, wheel, hip = _load_model()
    f = lambda q4: _offset(mujoco, model, data, jid, wheel, hip, q2, q4) - dx_m
    lo, hi = -0.9, 0.9
    if f(lo) > 0.0 or f(hi) < 0.0:
        raise SystemExit(f"dx={dx_m*1000:.1f} mm 在 q_link2={q2:+.3f} 下不可达（区间外的四连杆姿态）")
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    q4 = 0.5 * (lo + hi)
    return q4, f(q4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--q2", type=float, required=True, help="该姿态的 q_link2（模型角；日志 q 的第一列）")
    ap.add_argument("--j4-wire", type=float, required=True, help="该姿态的 J4 线协议读数（[hold] 行 wire 的第二项）")
    ap.add_argument("--dx-mm", type=float, default=0.0, help="轮心相对髋的前后偏，向前为正，单位 mm（对齐=0）")
    ap.add_argument("--s", type=float, default=1.0, choices=[1.0, -1.0], help="link4 的符号（默认 +1）")
    ap.add_argument("--cur-b", type=float, default=0.472, help="joint_map.py 里现用的 b（默认 0.472）")
    ap.add_argument("--write", action="store_true", help="把新 b 写回 scripts/joint_map.py 的 J2/J3")
    args = ap.parse_args()

    q4_real, resid = solve_q4_for_dx(args.q2, args.dx_mm / 1000.0)
    b_new = q4_real - args.s * args.j4_wire
    delta = b_new - args.cur_b

    print(f"姿态：q_link2 = {args.q2:+.3f}，J4 = {args.j4_wire:+.3f}，dx = {args.dx_mm:+.1f} mm，s = {args.s:+.0f}")
    print(f"模型解出真实 q_link4 = {q4_real:+.4f} rad（闭合残差 {resid*1000:+.2f} mm）")
    print(f"反推零点偏置 b4 = {b_new:+.4f} rad（现用 {args.cur_b:+.4f}，差 {delta:+.4f} rad）")

    if abs(delta) < 0.05:
        print("结论：偏差 < 0.05 rad（约 5 mm），零位没问题，不需要改。")
    else:
        cm = abs(delta) / 0.09
        speed = abs(delta) / 0.10 * 3.7
        print(f"结论：q_link4 读数偏了约 {cm:.1f} cm 的等效腿长，会被策略读成约 {speed:.1f} rad/s 的轮速偏置。")
        print(f"      建议把 joint_map.py 里 J2/J3 的 b 改为 {b_new:+.4f}。")

    if args.write:
        if abs(delta) < 0.05:
            print("偏差太小，--write 未执行。")
            return 0
        text = JOINT_MAP_PY.read_text(encoding="utf-8")
        for key, name in (("J2", "left_J_chassis_link4"), ("J3", "right_J_chassis_link4")):
            pattern = re.compile(r'("%s": \("%s",\s*[+-]?[0-9.]+,\s*)([+-]?[0-9.]+)(\))' % (key, name))
            text, n = pattern.subn(lambda m: f"{m.group(1)}{b_new:+.4f}{m.group(3)}", text)
            if n != 1:
                print(f"警告：{key} 的 b 没有唯一匹配（命中 {n} 次），未写入。")
                return 1
        JOINT_MAP_PY.write_text(text, encoding="utf-8")
        print(f"已写回 {JOINT_MAP_PY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
