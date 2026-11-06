"""录制一段速度阶跃（0 → 0.5 m/s）并估计测速环节的等效带宽。

设备端（实机采集器）每个采样周期输出一行，二选一：

    CSV :  t_ms, vx_meas_m_s [, vx_ref_m_s]
    JSON :  {"t_ms": 1234, "vx": 0.31, "ref": 0.5}

用法：

    # 串口实时录制（需要 pyserial；没有就改用 --stdin 从管道读）
    python scripts/record_speed_step.py --port /dev/ttyACM0 --baud 921600 \
        --output step.csv --duration 5

    # 从 stdin 读（例如 nc、ssh 或测试台进程的 stdout）
    python scripts/record_speed_step.py --stdin --output step.csv

    # 无需硬件，先验证流程
    python scripts/record_speed_step.py --simulate --output /tmp/step.csv

录完后自动调用 measure_speed_bandwidth.fit_tau，打印 τ、上升时间与建议的
--speed-lpf-tau-s。请让机器人**触地**做阶跃：架起来只能测轮速环，测不到机身
速度与 IMU 融合（见 docs/joint_tracking.md「速度测量带宽」）。
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_speed_bandwidth import fit_tau  # noqa: E402


def parse_line(line: str) -> tuple[float, float, float] | None:
    text = line.strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None
        value = payload.get("vx", payload.get("vx_meas_m_s"))
        if value is None:
            return None
        ref = payload.get("ref", payload.get("vx_ref_m_s", float("nan")))
        return float(payload.get("t_ms")) / 1000.0, float(value), float(ref)
    parts = [p.strip() for p in text.split(",")]
    if len(parts) < 2:
        return None
    try:
        t = float(parts[0]) / 1000.0  # CSV 第一列固定为毫秒时间戳
        v = float(parts[1])
        ref = float(parts[2]) if len(parts) > 2 and parts[2] else float("nan")
    except ValueError:
        return None
    return t, v, ref


def record(lines, output: Path, duration: float | None) -> int:
    rows = []
    start = time.monotonic()
    for line in lines:
        parsed = parse_line(line)
        if parsed is None:
            continue
        rows.append(parsed)
        if duration is not None and time.monotonic() - start >= duration:
            break
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t_s", "vx_meas_m_s", "vx_ref_m_s"])
        writer.writerows(rows)
    return len(rows)


def simulate(output: Path, tau: float = 0.12, duration: float = 4.0) -> int:
    """生成一组合成阶跃，用于在没有硬件时跑通整条流程。"""
    rng = np.random.default_rng(1)
    t = np.arange(0.0, duration, 0.004)
    v = np.where(t < 1.0, 0.0, 1.0 - np.exp(-(t - 1.0) / tau)) * 0.5
    v = v + rng.normal(0.0, 0.003, v.size)
    rows = [
        (float(ti), float(vi), 0.5 if ti >= 1.0 else 0.0)
        for ti, vi in zip(t, v)
    ]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t_s", "vx_meas_m_s", "vx_ref_m_s"])
        writer.writerows(rows)
    return len(rows)


def fit_file(path: Path, t0: float | None) -> None:
    raw = np.loadtxt(path, delimiter=",", skiprows=1)
    t, v = raw[:, 0], raw[:, 1]
    if t0 is None:
        # 自动检测：先用 10% 上升点粗定位，再在 ±0.15 s 内网格搜索残差最小的 t0
        head = v[: max(3, v.size // 10)].mean()
        final = v[-max(3, v.size // 10):].mean()
        above = np.flatnonzero(v >= head + 0.1 * (final - head))
        guess = float(t[above[0]]) if above.size else float(t[0])
        best = None
        for offset in np.arange(-0.15, 0.051, 0.002):
            try:
                fitted = fit_tau(t, v, guess + float(offset))
            except SystemExit:
                continue
            if best is None or fitted[1] < best[1]:
                best = fitted + (guess + float(offset),)
        if best is None:
            raise SystemExit("自动检测阶跃时刻失败，请显式给 --t0")
        _, rmse, v0, vf, t0 = best
        tau = best[0]
        print(f"未给 --t0，自动检测阶跃时刻 {t0:.3f} s（残差 {rmse * 1000:.2f} mm/s）")
    else:
        tau, rmse, v0, vf = fit_tau(t, v, t0)
    rise = 2.197 * tau
    print(f"阶跃：{v0:+.4f} → {vf:+.4f} m/s（幅值 {abs(vf - v0):.4f}）")
    print(f"拟合 τ = {tau * 1000:.1f} ms，残差 RMSE = {rmse * 1000:.2f} mm/s")
    print(f"10%→90% 上升时间 ≈ {rise * 1000:.0f} ms")
    print(f"建议 --speed-lpf-tau-s {tau:.2f}（保守可用 {rise / 2.2:.2f}）")
    if rmse > 0.02 * abs(vf - v0):
        print("警告：残差超过阶跃幅值的 2%，曲线不像一阶环节。", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--port", help="串口设备，如 /dev/ttyACM0")
    source.add_argument("--stdin", action="store_true", help="从标准输入读")
    source.add_argument("--simulate", action="store_true", help="生成合成阶跃（无硬件自测）")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=6.0, help="录制时长（秒）")
    parser.add_argument("--t0", type=float, default=None, help="阶跃时刻；缺省自动检测")
    parser.add_argument("--no-fit", action="store_true", help="只录制，不拟合")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.simulate:
        count = simulate(args.output)
        print(f"已生成合成阶跃：{args.output}（{count} 点）")
    elif args.stdin:
        count = record(sys.stdin, args.output, args.duration)
        print(f"已录制：{args.output}（{count} 点）")
    else:
        try:
            import serial  # type: ignore
        except ImportError:
            raise SystemExit("缺少 pyserial：pip install pyserial，或改用 --stdin")
        with serial.Serial(args.port, args.baud, timeout=1.0) as device:
            count = record((device.readline().decode("utf-8", "replace") for _ in iter(int, 1)), args.output, args.duration)
        print(f"已录制：{args.output}（{count} 点）")
    if not args.no_fit:
        fit_file(args.output, args.t0)


if __name__ == "__main__":
    main()
