#!/usr/bin/env python3
"""受控执行器辨识采集脚本（实验 D1/D2）。

仅在台架固定、轮子离地且明确授权后运行。
异常或结束时强制补发 10 帧 enable=0、目标归零的下行帧。
"""
from __future__ import annotations

import argparse
import csv
import math
import struct
import time
from pathlib import Path

import serial

from joint_hold import (
    HEADER,
    TAIL,
    TX_FRAME_SIZE,
    UP_FORMAT,
    build_rx_frame,
    crc16,
    to_frame_order,
)
from joint_map import model_to_wire, wire_to_model


def quat_to_euler_deg(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float, float]:
    roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


class LoggingUpReader:
    def __init__(self) -> None:
        self.buf = bytearray()
        self.bad_crc = 0
        self.q = None

    def feed(self, chunk: bytes, host_t: float) -> list[dict]:
        out: list[dict] = []
        if not chunk:
            return out
        self.buf += chunk
        while True:
            idx = self.buf.find(HEADER)
            if idx < 0:
                if len(self.buf) > 1:
                    del self.buf[:-1]
                return out
            if idx:
                del self.buf[:idx]
            if len(self.buf) < TX_FRAME_SIZE:
                return out
            frame = bytes(self.buf[:TX_FRAME_SIZE])
            if frame[-2:] != TAIL or crc16(frame[:90]) != struct.unpack_from("<H", frame, 90)[0]:
                self.bad_crc += 1
                del self.buf[:1]
                continue
            v = UP_FORMAT.unpack(frame)
            self.q = tuple(v[2:6])
            qx, qy, qz, qw = v[15], -v[16], v[17], v[18]
            roll_deg, pitch_deg, yaw_deg = quat_to_euler_deg(qx, qy, qz, qw)
            out.append({
                "host_monotonic": host_t,
                "rx_seq": v[1],
                "q0": v[2],
                "q1": v[3],
                "q2": v[4],
                "q3": v[5],
                "qd0": v[6],
                "qd1": v[7],
                "qd2": v[8],
                "qd3": v[9],
                "wheel_left": v[10],
                "wheel_right": v[11],
                "gyro_x": v[12],
                "gyro_y": -v[13],
                "gyro_z": v[14],
                "qx": qx,
                "qy": qy,
                "qz": qz,
                "qw": qw,
                "roll_deg": roll_deg,
                "pitch_deg": pitch_deg,
                "yaw_deg": yaw_deg,
                "forward_velocity": v[19],
                "diag_seq": v[22],
                "diag_en": v[21],
                "diag_kp": v[24],
                "diag_hold": v[23],
            })
            del self.buf[:TX_FRAME_SIZE]


def wait_uplink(ser: serial.Serial, reader: LoggingUpReader, timeout: float = 5.0) -> list[dict]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        chunk = ser.read(512)
        rows = reader.feed(chunk, time.monotonic())
        if reader.q is not None and rows:
            return rows
    raise RuntimeError("等待上行帧超时，未收到有效 94 B 遥测帧")


def wheel_step_schedule(t: float, amp: float) -> tuple[float, float]:
    if t < 0.5:
        return 0.0, 0.0
    if t < 2.0:
        return amp, amp
    if t < 3.0:
        return 0.0, 0.0
    if t < 4.5:
        return -amp, -amp
    return 0.0, 0.0


def joint_step_schedule(t: float, amp: float, joint_name: str, q_model0: dict[str, float]) -> dict[str, float]:
    want = dict(q_model0)
    if 0.5 <= t < 2.0:
        want[joint_name] = q_model0[joint_name] + amp
    elif 3.0 <= t < 4.5:
        want[joint_name] = q_model0[joint_name] - amp
    return want


def ground_lift_schedule(t: float, amp: float, q_model0: dict[str, float]) -> dict[str, float]:
    """E1: 从低趴初始角平滑抬升 (link2/link4 均向站立方向减小 amp)，保持后再回落。"""
    if t < 0.5:
        blend = 0.0
    elif t < 1.5:
        blend = 0.5 - 0.5 * math.cos(math.pi * (t - 0.5) / 1.0)
    elif t < 2.5:
        blend = 1.0
    elif t < 3.5:
        blend = 0.5 + 0.5 * math.cos(math.pi * (t - 2.5) / 1.0)
    else:
        blend = 0.0
    return {k: v - amp * blend for k, v in q_model0.items()}


def ground_wheel_schedule(t: float, amp: float) -> tuple[float, float]:
    """E2: 地面短时小幅轮速阶跃（0.5s +amp, 0.5s -amp）。"""
    if 0.5 <= t < 1.0:
        return amp, amp
    if 2.0 <= t < 2.5:
        return -amp, -amp
    return 0.0, 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="执行器受控阶跃辨识采集")
    ap.add_argument("--port", required=True)
    ap.add_argument("--test", choices=["wheel-step", "joint-step", "ground-lift", "ground-wheel"], required=True)
    ap.add_argument("--amp", type=float, default=3.0, help="wheel-step/ground-wheel: rad/s; joint-step/ground-lift: rad")
    ap.add_argument("--joint", default="left_J_chassis_link4", help="joint-step 目标模型关节")
    ap.add_argument("--mid", action="store_true", help="先用 2s 余弦过渡到 q_model=0 中间姿态再做阶跃")
    ap.add_argument("--hz", type=float, default=200.0)
    ap.add_argument("--log", required=True)
    args = ap.parse_args()

    out_path = Path(args.log)
    if out_path.exists():
        raise SystemExit(f"拒绝覆盖已有日志: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ser = serial.Serial(args.port, 115200, timeout=0.01, exclusive=True)
    try:
        ser.dtr = False
        ser.rts = False
    except (AttributeError, OSError):
        pass

    reader = LoggingUpReader()
    wait_uplink(ser, reader)
    q0_wire = list(reader.q)
    q0_model = wire_to_model(*q0_wire)
    base_model = {k: 0.0 for k in q0_model} if args.mid else dict(q0_model)
    ramp_s = 2.0 if args.mid else 0.0

    period = 1.0 / args.hz
    if args.test in ("ground-lift", "ground-wheel"):
        duration = 4.0
    else:
        duration = ramp_s + 5.5
    seq = 0
    t0 = time.monotonic()
    next_tx = t0
    logged: list[dict] = []

    try:
        while True:
            now = time.monotonic()
            t = now - t0
            if t >= duration:
                break

            if t < ramp_s:
                alpha = t / ramp_s
                blend = 0.5 - 0.5 * math.cos(math.pi * alpha)
                want = {k: q0_model[k] + (base_model[k] - q0_model[k]) * blend for k in q0_model}
                wt = model_to_wire(**want)
                j_cmd = [wt["J0"], wt["J1"], wt["J2"], wt["J3"]]
                w_cmd = (0.0, 0.0)
            elif args.test == "wheel-step":
                w_cmd = wheel_step_schedule(t - ramp_s, args.amp)
                wt = model_to_wire(**base_model)
                j_cmd = [wt["J0"], wt["J1"], wt["J2"], wt["J3"]]
            elif args.test == "ground-lift":
                w_cmd = (0.0, 0.0)
                want = ground_lift_schedule(t, args.amp, q0_model)
                wt = model_to_wire(**want)
                j_cmd = [wt["J0"], wt["J1"], wt["J2"], wt["J3"]]
            elif args.test == "ground-wheel":
                w_cmd = ground_wheel_schedule(t, args.amp)
                wt = model_to_wire(**q0_model)
                j_cmd = [wt["J0"], wt["J1"], wt["J2"], wt["J3"]]
            else:
                w_cmd = (0.0, 0.0)
                want = joint_step_schedule(t - ramp_s, args.amp, args.joint, base_model)
                wt = model_to_wire(**want)
                j_cmd = [wt["J0"], wt["J1"], wt["J2"], wt["J3"]]

            if now >= next_tx:
                ser.write(build_rx_frame(seq, True, to_frame_order(*j_cmd), w_cmd))
                seq += 1
                next_tx += period

            chunk = ser.read(1024)
            rx_t = time.monotonic()
            for r in reader.feed(chunk, rx_t):
                r.update({
                    "t_s": r["host_monotonic"] - t0,
                    "cmd_enable": 1,
                    "cmd_j0": j_cmd[0],
                    "cmd_j1": j_cmd[1],
                    "cmd_j2": j_cmd[2],
                    "cmd_j3": j_cmd[3],
                    "cmd_w_left": w_cmd[0],
                    "cmd_w_right": w_cmd[1],
                })
                logged.append(r)
            time.sleep(0.001)
    finally:
        for _ in range(10):
            ser.write(build_rx_frame(seq, False, to_frame_order(*q0_wire), (0.0, 0.0)))
            seq += 1
            time.sleep(0.01)
        ser.close()

    if not logged:
        raise RuntimeError("未采到任何日志帧")

    fieldnames = list(logged[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(logged)

    print(f"已保存 {len(logged)} 帧到 {out_path} (bad_crc={reader.bad_crc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
