#!/usr/bin/env python3
"""关节零位 b 标定：由静态姿态的实测杆角与固件上报 q 反解 b。

约定 q_model = wrap(s*q_wire + b)，其中 s = ±1。
s 不预先假设：同一关节在两个不同静态姿态下各有一次观测，
只有正确的 s 能让两次观测解出同一个 b，因此由自洽性自动判定。

用法:
    python3 scripts/calibrate_joint_zero.py [csv路径]

默认读 docs/joint_zero_calibration.csv。q_model_*_rad 留空的姿态会被跳过。
纯标准库实现，不依赖 numpy/mujoco。
"""

from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "docs" / "joint_zero_calibration.csv"

# 判据阈值（rad）：两姿态解出的 b 之差超过它，说明 s 选错或杆角填错
SELFCONSIST_DIFF = 0.05
REJECT_DIFF = 0.30

COLUMNS = ("side", "joint", "J", "q_A_rad", "q_B_rad", "q_model_A_rad", "q_model_B_rad", "note")


def wrap(x: float) -> float:
    """把角度折到 (-pi, pi]。"""
    y = math.fmod(x + math.pi, 2.0 * math.pi)
    if y <= 0.0:
        y += 2.0 * math.pi
    return y - math.pi


def _parse(text: str) -> float | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            fields = next(csv.reader([line]))
            if fields[0].strip().lower() == "side":  # 表头
                continue
            if len(fields) < len(COLUMNS):
                fields += [""] * (len(COLUMNS) - len(fields))
            rows.append(dict(zip(COLUMNS, (f.strip() for f in fields))))
    return rows


def solve(row: dict) -> dict | None:
    """对一行求 s、b 与自洽性；数据不足返回 None。"""
    q_a = _parse(row["q_A_rad"])
    q_b = _parse(row["q_B_rad"])
    m_a = _parse(row["q_model_A_rad"])
    m_b = _parse(row["q_model_B_rad"])

    # 单姿态时 s 无法由自洽性判定；若 note 里写了 s=+1 / s=-1 就按它算，否则跳过该行。
    # （2026-11-15：left/link4 的 s=+1 已由目视确认，link2 由两杆 b 一致判定，均写在 note 里。）
    match = re.search(r"s\s*=\s*([+-]1)", row.get("note", ""))
    s_fixed = int(match.group(1)) if match else None

    if m_a is not None and m_b is None:
        if s_fixed is None:
            return None
        return {"poses": 1, "s": s_fixed, "b": wrap(m_a - s_fixed * q_a), "diff": None, "candidates": {}}
    if m_b is not None and m_a is None:
        if s_fixed is None:
            return None
        return {"poses": 1, "s": s_fixed, "b": wrap(m_b - s_fixed * q_b), "diff": None, "candidates": {}}
    if m_a is None or m_b is None or q_a is None or q_b is None:
        return None

    candidates: dict[int, tuple[float, float, float]] = {}
    for s in (-1, 1):
        b_a = wrap(m_a - s * q_a)
        b_b = wrap(m_b - s * q_b)
        candidates[s] = (b_a, b_b, abs(wrap(b_b - b_a)))

    s_best = min(candidates, key=lambda k: candidates[k][2])
    b_a, b_b, diff = candidates[s_best]
    return {
        "poses": 2,
        "s": s_best,
        "b": wrap(0.5 * (b_a + b_b)),
        "diff": diff,
        "candidates": candidates,
    }


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else DEFAULT_CSV
    if not path.exists():
        print(f"找不到标定表: {path}")
        return 2

    rows = load_rows(path)
    print(f"标定表: {path}")
    print(f"判据: 两姿态 |Δb| < {SELFCONSIST_DIFF:.3f} rad 视为自洽\n")

    results: list[tuple[dict, dict]] = []
    missing: list[dict] = []
    for row in rows:
        solved = solve(row)
        if solved is None:
            missing.append(row)
            continue
        results.append((row, solved))

    if missing:
        print("待填（q_model 至少缺一个姿态，或整行留空）:")
        for row in missing:
            print(f"  - {row['side']:<6} {row['joint']:<6} {row['J']:<3}")
        print()

    if not results:
        print("没有可计算的行。请先在 q_model_*_rad 两列填入实测杆角。")
        return 1

    header = f"{'side':<6}{'joint':<7}{'J':<4}{'s':>3}{'b[rad]':>10}{'b[deg]':>10}{'|Δb|':>9}{'状态':>8}"
    print(header)
    print("-" * len(header))
    flags: list[str] = []
    for row, solved in results:
        diff_txt = "-" if solved["diff"] is None else f"{solved['diff']:.4f}"
        if solved["poses"] == 1:
            state = "单姿态"
        elif solved["diff"] < SELFCONSIST_DIFF:
            state = "OK"
        elif solved["diff"] < REJECT_DIFF:
            state = "偏差偏大"
        else:
            state = "不自洽"
            flags.append(f"{row['side']}/{row['joint']}: s=±1 都不自洽，检查杆角是否填错或姿态是否真的不同")
        print(
            f"{row['side']:<6}{row['joint']:<7}{row['J']:<4}{solved['s']:+3d}"
            f"{solved['b']:+10.4f}{math.degrees(solved['b']):+10.2f}{diff_txt:>9}{state:>8}"
        )

    # 输出可直接粘贴到配置/文档的条目
    print("\n建议写入:")
    for row, solved in results:
        sign = "-" if solved["s"] == -1 else "+"
        op = "+" if solved["b"] >= 0 else "-"
        expr = f"wrap({sign}{row['J']} {op} {abs(solved['b']):.5f})"
        print(f"  {row['side']:<5} {row['joint']:<6} q_model = {expr}")

    # 左右是否镜像：同一 joint 的两侧 b 之差
    print("\n左右对照（同一 joint，两侧 b 之差）:")
    by_joint: dict[str, dict[str, tuple[float, float]]] = {}
    for row, solved in results:
        by_joint.setdefault(row["joint"], {})[row["side"]] = (solved["b"], solved["s"])
    for joint, sides in by_joint.items():
        if "left" in sides and "right" in sides:
            b_l, s_l = sides["left"]
            b_r, s_r = sides["right"]
            d = wrap(b_l - b_r)
            print(f"  {joint:<6} b_left={b_l:+.4f} b_right={b_r:+.4f} 差={d:+.4f} rad"
                  f"  s: {s_l:+d}/{s_r:+d}  {'同号' if s_l == s_r else '异号(需复核)'}")
        else:
            print(f"  {joint:<6} 只填了 {', '.join(sides) or '无'}")

    if flags:
        print("\n警告:")
        for item in flags:
            print(f"  - {item}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
