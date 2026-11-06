"""从实机阶跃/正弦数据估计执行器（或控制环）的纯延迟 T 与一阶时间常数 τ。

用法：
    python scripts/measure_actuator_delay.py step.csv
    python scripts/measure_actuator_delay.py step.csv --control-dt 0.008
    python scripts/measure_actuator_delay.py sine.csv --freq 2.0

CSV 三列（时间 s、指令、实际响应；首行可有表头）：
    t_s,target,actual
    t_s,target,actual,current   # 第 4 列忽略，便于直接喂 CAN 日志

两种口径：
    step  阶跃响应。用 10%/63%/90% 交点反解一阶参数：
              t10 = T + 0.105·τ
              t63 = T + τ
              τ = (t63 − t10) / 0.895，T = t10 − 0.105·τ
          再输出 T / 控制周期 = 折算控制步数。
    sine  单频正弦（--freq 指定）。相位差给纯延迟，增益给一阶 τ：
              T = −φ / (2πf)，τ = sqrt(1/g² − 1) / (2πf)

时间轴必须来自同一时钟（控制器发送时间戳），否则 T 会偏小/偏大。指令与实际
之间的通信、电调、电流环延迟都在 T 里；轮子机械惯性主要落在 τ 里。
"""
import argparse
import csv

import numpy as np


def load_series(path, t_col=0, u_col=1, y_col=2):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if len(row) <= max(t_col, u_col, y_col):
                continue
            try:
                rows.append((float(row[t_col]), float(row[u_col]), float(row[y_col])))
            except ValueError:
                continue  # 表头或坏行
    if len(rows) < 20:
        raise SystemExit(f"{path} 有效数据不足（{len(rows)} 行）")
    data = np.asarray(rows, dtype=np.float64)
    return data[:, 0], data[:, 1], data[:, 2]


def smooth(values, window=1):
    if window <= 1 or values.size < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def crossing_time(t, values, level, start_index=0):
    """线性插值找 values 首次达到 level 的时刻。"""
    for index in range(max(1, start_index), values.size):
        prev, cur = values[index - 1], values[index]
        if (prev - level) * (cur - level) <= 0 and cur != prev:
            fraction = (level - prev) / (cur - prev)
            return float(t[index - 1] + fraction * (t[index] - t[index - 1]))
    return None


def fit_step(t, u, y, control_dt):
    u_s, y_s = smooth(u), smooth(y)
    head = float(u_s[: max(3, u_s.size // 10)].mean())
    tail = float(u_s[-max(3, u_s.size // 10):].mean())
    step = tail - head
    if abs(step) < 1e-9:
        raise SystemExit("指令阶跃幅值接近 0，无法估计延迟")
    t_start = crossing_time(t, u_s, head + 0.1 * step)
    if t_start is None:
        raise SystemExit("未找到指令阶跃")
    t10 = crossing_time(t, y_s, head + 0.10 * step, np.searchsorted(t, t_start))
    t63 = crossing_time(t, y_s, head + 0.63 * step, np.searchsorted(t, t_start))
    t90 = crossing_time(t, y_s, head + 0.90 * step, np.searchsorted(t, t_start))
    if t10 is None or t63 is None:
        raise SystemExit("实际响应没有跨过 10%/63%，检查数据或阶跃幅值")
    tau = (t63 - t10) / 0.895
    # 用 t63 反解 T 比用 t10 稳（63% 处斜率最大、噪声影响最小）
    delay = t63 - tau - t_start
    rise = (t90 - t10) if t90 is not None else 2.197 * tau

    # 模型残差：y(t) = head + step·(1−exp(−(t−t_start−T)/τ))
    model = head + step * (1.0 - np.exp(-np.maximum(t - t_start - delay, 0.0) / tau))
    mask = t >= t_start
    rmse = float(np.sqrt(np.mean((y[mask] - model[mask]) ** 2)))

    print(f"指令阶跃：{head:+.4g} → {tail:+.4g}（幅值 {step:+.4g}）")
    print(f"纯延迟 T = {delay * 1000:+.1f} ms（≈ {delay / control_dt:+.2f} 个控制步 @ {control_dt * 1000:.0f} ms）")
    print(f"一阶时间常数 τ = {tau * 1000:.1f} ms")
    print(f"10%→90% 上升时间 ≈ {rise * 1000:.0f} ms")
    print(f"模型残差 RMSE = {rmse:.4g}（{rmse / abs(step) * 100:.1f}% 阶跃幅值）")
    if delay < -control_dt / 2:
        print("警告：估计出的 T 明显为负，时间轴可能不同源（指令时刻早于/晚于实际被记录）。")
    if rmse > 0.05 * abs(step):
        print("警告：残差超过阶跃幅值 5%，响应不像「纯延迟 + 一阶」，可能有超调或非线性。")
    return delay, tau


def fit_sine(t, u, y, freq):
    window = np.hanning(t.size)
    u_fft = np.fft.rfft((u - u.mean()) * window)
    y_fft = np.fft.rfft((y - y.mean()) * window)
    freqs = np.fft.rfftfreq(t.size, d=float(np.median(np.diff(t))))
    index = int(np.argmin(np.abs(freqs - freq)))
    actual_freq = float(freqs[index])
    if actual_freq <= 0 or abs(actual_freq - freq) > freq * 0.3:
        raise SystemExit(f"数据里没有 {freq:g} Hz 分量（最近 {actual_freq:g} Hz），检查采样率或 --freq")
    ratio = y_fft[index] / u_fft[index]
    phase = float(np.angle(ratio))
    gain = float(abs(ratio))
    tau = float(np.sqrt(max(gain ** -2 - 1.0, 0.0)) / (2.0 * np.pi * freq))
    # 相位里同时含纯延迟与一阶极点，先扣掉 -atan(ωτ) 再解延迟
    delay = (-phase - np.arctan(2.0 * np.pi * freq * tau)) / (2.0 * np.pi * freq)
    print(f"频率 {freq:g} Hz：相位滞后 {-np.degrees(phase):.1f}°，增益 {gain:.3f}")
    print(f"纯延迟 T = {delay * 1000:+.1f} ms")
    print(f"一阶时间常数 τ = {tau * 1000:.1f} ms")
    return delay, tau


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", help="三列 CSV：时间(s)、指令、实际响应")
    parser.add_argument("--mode", choices=("step", "sine"), default="step")
    parser.add_argument("--freq", type=float, default=None, help="sine 模式的测试频率（Hz）")
    parser.add_argument("--control-dt", type=float, default=0.008, help="控制周期（s），默认 8 ms")
    parser.add_argument("--t-col", type=int, default=0)
    parser.add_argument("--target-col", type=int, default=1)
    parser.add_argument("--actual-col", type=int, default=2)
    args = parser.parse_args()

    t, u, y = load_series(args.csv, args.t_col, args.target_col, args.actual_col)
    if np.any(np.diff(t) <= 0):
        raise SystemExit("时间列必须严格递增")
    if args.mode == "sine":
        if args.freq is None:
            raise SystemExit("sine 模式需要 --freq")
        fit_sine(t, u, y, args.freq)
    else:
        fit_step(t, u, y, args.control_dt)


if __name__ == "__main__":
    main()
