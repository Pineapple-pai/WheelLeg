"""从一段速度阶跃数据估计测速环节的等效一阶时间常数 τ。

用法：
    python scripts/measure_speed_bandwidth.py step.csv --t0 1.0
    python scripts/measure_speed_bandwidth.py step.csv --t0 1.0 --t-col 0 --v-col 1

CSV 两列（时间 s、速度 m/s），首行可有表头。数据可以来自实机日志、动捕或
仿真导出；本脚本假设测速环节近似一阶线性环节，报告：
    τ      阶跃响应拟合的一阶时间常数
    tr     对应的 10%→90% 上升时间（= 2.197·τ）
    建议    eval_new_model_training.py 的 --speed-lpf-tau-s 取值

若实测曲线明显不是一阶（超调、死区、融合器切换），拟合误差会偏大，此时
直接用「tr / 2.2」作为保守建议值，并在评估时同时报告 tr。
"""
import argparse
import csv
import sys

import numpy as np


def load_series(path: str, t_col: int, v_col: int) -> tuple[np.ndarray, np.ndarray]:
    times, values = [], []
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if len(row) <= max(t_col, v_col):
                continue
            try:
                times.append(float(row[t_col]))
                values.append(float(row[v_col]))
            except ValueError:
                continue  # 表头或注释行
    if len(times) < 20:
        raise SystemExit(f"{path} 中有效数据不足（{len(times)} 点），至少需要 20 点")
    t = np.asarray(times, dtype=float)
    v = np.asarray(values, dtype=float)
    order = np.argsort(t)
    return t[order], v[order]


def fit_tau(t: np.ndarray, v: np.ndarray, t0: float) -> tuple[float, float, float, float]:
    """在 [t0, t0+3 s] 内拟合 v = v0 + (vf-v0)(1-exp(-(t-t0)/τ))。"""
    span_mask = (t >= t0) & (t <= t0 + 3.0)
    if span_mask.sum() < 20:
        raise SystemExit("阶跃后 3 s 内数据不足；检查 --t0 或采样率")
    tt = t[span_mask] - t0
    vv = v[span_mask]
    pre = (t >= t0 - 0.5) & (t < t0)
    head = v[pre]
    v0 = float(head.mean()) if head.size else float(vv[0])
    tail_len = max(3, int(vv.size * 0.1))
    vf = float(vv[-tail_len:].mean())
    if abs(vf - v0) < 1e-9:
        raise SystemExit("阶跃前后速度差接近 0，无法拟合")
    taus = np.exp(np.linspace(np.log(0.002), np.log(2.0), 600))
    errors = [
        float(np.sum((vv - (v0 + (vf - v0) * (1.0 - np.exp(-tt / tau)))) ** 2))
        for tau in taus
    ]
    tau = float(taus[int(np.argmin(errors))])
    rmse = float(np.sqrt(min(errors) / vv.size))
    return tau, rmse, v0, vf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="两列 CSV：时间(s)、速度(m/s)")
    parser.add_argument("--t0", type=float, required=True, help="阶跃开始时刻（s）")
    parser.add_argument("--t-col", type=int, default=0)
    parser.add_argument("--v-col", type=int, default=1)
    args = parser.parse_args()

    t, v = load_series(args.csv, args.t_col, args.v_col)
    tau, rmse, v0, vf = fit_tau(t, v, args.t0)
    rise = 2.197 * tau
    print(f"阶跃：{v0:+.4f} → {vf:+.4f} m/s（幅值 {abs(vf - v0):.4f}）")
    print(f"拟合 τ = {tau * 1000:.1f} ms，残差 RMSE = {rmse * 1000:.2f} mm/s")
    print(f"10%→90% 上升时间 ≈ {rise * 1000:.0f} ms")
    print(f"建议 --speed-lpf-tau-s {tau:.2f}（保守可用 {rise / 2.2:.2f}）")
    if rmse > 0.02 * abs(vf - v0):
        print(
            "警告：残差超过阶跃幅值的 2%，曲线不像一阶环节；"
            "请检查超调/死区，或直接用上升时间估算。",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
