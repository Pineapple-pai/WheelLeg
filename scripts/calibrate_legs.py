#!/usr/bin/env python3
"""用两个可以直接量出来的几何量，反解 link2 / link4 两个零位偏置。

b 的错误来源：``scripts/joint_map.py`` 里 ``b=+0.472`` 是按「车高 27 cm 时
q_model=0、视为腿伸直」标出来的，但模型里 q=0 对应底盘离地 0.293 m，
27 cm 时腿其实已经弯了约 0.023 m。所以这套 b 天生差了 2~4 cm 的腿型。

这里换成不依赖任何「假设姿态」的判据，只量两个长度：

1. ``--d-mm``  髋轴螺栓中心到轮轴螺栓中心的直线距离（卷尺/卡尺直接量）；
2. ``--dx-mm`` 轮轴中心相对髋轴中心的前后偏（铅垂线，向前为正）。

模型里这两个量都是 ``(q_link2, q_link4)`` 的确定函数，两个方程解两个未知数::

    D(q2, q4)  = d_mm / 1000
    dx(q2, q4) = dx_mm / 1000

解出 ``(q2*, q4*)`` 后按 ``q = s*J + b`` 反推：``b2 = q2* - s0*J0``、``b4 = q4* - s2*J2``。

用法::

    python3 scripts/calibrate_legs.py --d-mm 265 --dx-mm 0 --j0 -0.516 --j2 -0.516
    python3 scripts/calibrate_legs.py --d-mm 265 --dx-mm 0 --j0 -0.516 --j2 -0.516 --write

``--j0`` 是线协议里 link2（左后电机）的读数，``--j2`` 是 link4（左前电机）的读数，
都取 ``[hold]`` 行 ``wire=`` 的前两项。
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

WHEEL_R = 0.055      # 轮碰撞圆柱半径（models/uz05_20261104/uz05_rl.xml 的 left_wheel_collision size）
PLATE_DROP = 0.0184  # 底盘下板相对 chassis 原点的下沉量，用于把「下板离地」换成 chassis 原点离地

ACT = [
    "left_J_chassis_link2",
    "left_J_chassis_link4",
    "right_J_chassis_link2",
    "right_J_chassis_link4",
]
STEPS = 400  # 四连杆已充分闭合（300 步与 1200 步结果一致）


class LegFK:
    """四连杆正向几何：给定 (q_link2, q_link4)，返回轮心相对髋轴的 (dx, D)。"""

    def __init__(self) -> None:
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        jid = {
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j): j
            for j in range(self.model.njnt)
        }
        self.qadr = [self.model.jnt_qposadr[jid[n]] for n in ACT]
        self.wheel = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_right_wheel")
        self.hip = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_leg_mount")
        self.base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")

    def __call__(self, q2: float, q4: float) -> dict[str, float]:
        mj, m, d = self.mj, self.model, self.data
        mj.mj_resetData(m, d)
        q = [q2, q4, q2, q4]
        for _ in range(STEPS):
            for adr, v in zip(self.qadr, q):
                d.qpos[adr] = v
            d.qpos[0] = 0.0
            d.qpos[1] = 0.0
            d.qpos[2] = 0.60
            d.qpos[3] = 1.0
            d.qpos[4:7] = 0.0
            d.qvel[:] = 0.0
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        w = d.xpos[self.wheel].copy()
        h = d.xpos[self.hip].copy()
        rel_z = float(w[2] - d.xpos[self.base][2])
        return {
            "dx": float(w[0] - h[0]),
            "d": float(np.linalg.norm(w - h)),
            "plate": -rel_z + WHEEL_R - PLATE_DROP,
            "rel_z": rel_z,
        }


def solve(fk: LegFK, targets: dict[str, float], seed: tuple[float, float]) -> tuple[float, float, float]:
    """粗网格 + 逐轮细化，最小化所有给定约束的平方残差。返回 (q2, q4, 残差 mm)。"""

    def cost(q2: float, q4: float) -> tuple[float, float]:
        f = fk(q2, q4)
        return sum((f[k] - v) ** 2 for k, v in targets.items()), f

    best = (seed[0], seed[1], float("inf"))
    g2 = np.linspace(seed[0] - 0.35, seed[0] + 0.35, 25)
    g4 = np.linspace(seed[1] - 0.35, seed[1] + 0.35, 25)
    for q2 in g2:
        for q4 in g4:
            c, _ = cost(q2, q4)
            if c < best[2]:
                best = (float(q2), float(q4), c)
    step = 0.7 / 24
    for _ in range(5):
        step /= 4.0
        improved = True
        while improved:
            improved = False
            for d2, d4 in ((step, 0), (-step, 0), (0, step), (0, -step)):
                q2, q4 = best[0] + d2, best[1] + d4
                c, _ = cost(q2, q4)
                if c < best[2]:
                    best = (q2, q4, c)
                    improved = True
    _, f = cost(best[0], best[1])
    resid = np.sqrt(sum((f[k] - v) ** 2 for k, v in targets.items())) * 1000.0
    return best[0], best[1], resid


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dx-mm", type=float, required=True, help="轮心相对髋的前后偏，向前为正（mm）")
    ap.add_argument("--d-mm", type=float, default=None, help="可选：髋轴到轮轴的直线距离（mm）")
    ap.add_argument("--plate-mm", type=float, default=None, help="可选：底盘下板离地高度（mm）")
    ap.add_argument("--j0", type=float, required=True, help="该姿态的 J0 线协议读数（link2 / 左后电机）")
    ap.add_argument("--j2", type=float, required=True, help="该姿态的 J2 线协议读数（link4 / 左前电机）")
    ap.add_argument("--s0", type=float, default=1.0, choices=[1.0, -1.0], help="link2 符号（默认 +1）")
    ap.add_argument("--s2", type=float, default=1.0, choices=[1.0, -1.0], help="link4 符号（默认 +1）")
    ap.add_argument("--cur-b2", type=float, default=0.405, help="joint_map.py 里 J0/J1 现用的 b")
    ap.add_argument("--cur-b4", type=float, default=0.472, help="joint_map.py 里 J2/J3 现用的 b")
    ap.add_argument("--seed-q2", type=float, default=-0.126, help="搜索起点 q_link2（用日志里的模型值）")
    ap.add_argument("--seed-q4", type=float, default=-0.044, help="搜索起点 q_link4（用日志里的模型值）")
    ap.add_argument("--write", action="store_true", help="写回 scripts/joint_map.py 的 J0..J3")
    args = ap.parse_args()

    fk = LegFK()
    targets = {"dx": args.dx_mm / 1000.0}
    if args.d_mm is not None:
        targets["d"] = args.d_mm / 1000.0
    if args.plate_mm is not None:
        targets["plate"] = args.plate_mm / 1000.0
    q2, q4, resid = solve(fk, targets, (args.seed_q2, args.seed_q4))
    f = fk(q2, q4)

    b2 = q2 - args.s0 * args.j0
    b4 = q4 - args.s2 * args.j2

    given = [f"dx = {args.dx_mm:+.1f} mm"]
    if args.d_mm is not None:
        given.append(f"D = {args.d_mm:.1f} mm")
    if args.plate_mm is not None:
        given.append(f"下板离地 = {args.plate_mm:.1f} mm")
    print("实测：" + "，".join(given))
    print(f"读数：J0(link2) = {args.j0:+.3f}，J2(link4) = {args.j2:+.3f}")
    print(f"模型解：q_link2 = {q2:+.4f}，q_link4 = {q4:+.4f}")
    print(f"        反算 dx = {f['dx']*1000:+.1f} mm，D = {f['d']*1000:.1f} mm，下板离地 = {f['plate']*1000:.1f} mm（残差 {resid:.1f} mm）")
    print(f"反解零位：b2(link2) = {b2:+.4f}（现用 {args.cur_b2:+.4f}，差 {b2-args.cur_b2:+.4f}）")
    print(f"          b4(link4) = {b4:+.4f}（现用 {args.cur_b4:+.4f}，差 {b4-args.cur_b4:+.4f}）")

    if resid > 15.0:
        print("警告：残差偏大，说明实测的两个量自相矛盾（量错、或读数不在同一姿态）。先别写回。")
        return 2

    if args.write:
        text = JOINT_MAP_PY.read_text(encoding="utf-8")
        for keys, name, value in (
            (("J0", "J1"), "left_J_chassis_link2", b2),
            (("J0", "J1"), "right_J_chassis_link2", b2),
            (("J2", "J3"), "left_J_chassis_link4", b4),
            (("J2", "J3"), "right_J_chassis_link4", b4),
        ):
            for key in keys:
                pattern = re.compile(r'("%s": \("%s",\s*[+-]?[0-9.]+,\s*)([+-]?[0-9.]+)(\))' % (key, name))
                text, n = pattern.subn(lambda m: f"{m.group(1)}{value:+.4f}{m.group(3)}", text)
                if n != 1:
                    print(f"警告：{key} 的 b 没有唯一匹配（命中 {n} 次），未写入。")
                    return 1
        JOINT_MAP_PY.write_text(text, encoding="utf-8")
        print(f"已写回 {JOINT_MAP_PY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
