#!/usr/bin/env python3
"""台架单关节保持：通过 USB CDC 下发 33 字节下行帧，让四个髋关节缓慢走到目标角。

配合固件 `-DWHEELLEG_JOINT_HOLD=ON` 使用。安全约定：Ctrl+C 或异常退出时补发 5 帧
control_enable=0，固件随即回退到 0xFD 失能帧。

用法：
    python3 scripts/joint_hold.py --port /dev/ttyACM1 --ramp 0            # 只变硬，不动
    python3 scripts/joint_hold.py --port /dev/ttyACM1 --q-link4 0.5 --ramp 5
    python3 scripts/joint_hold.py --port /dev/ttyACM1 --q-link4-r 0.5 --ramp 5
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import time

import serial

from joint_map import model_to_wire, wire_to_model

HEADER = b"\xA8\xE6"
TAIL = b"\xC3\xF7"
RX_FRAME_SIZE = 33
RX_CRC_OFFSET = 29
TX_FRAME_SIZE = 94
UP_FORMAT = struct.Struct("<2sH18fBB3fH2s")


def crc16(data: bytes) -> int:
    """反射多项式 0x8408，初值 0xFFFF，无 xorout，与 real_pc_bridge.py 一致。"""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc & 0xFFFF


def to_frame_order(j0: float, j1: float, j2: float, j3: float):
    """固件 target 数组顺序：左前、右前、左后、右后 = J1、J0、J3、J2。"""
    return (j1, j0, j3, j2)


def build_rx_frame(seq: int, enable: bool, joint_targets, wheel_targets=(0.0, 0.0)):
    body = HEADER + struct.pack("<H", seq & 0xFFFF) + bytes([1 if enable else 0])
    body += struct.pack("<4f", *joint_targets)
    body += struct.pack("<2f", *wheel_targets)  # 左/右轮目标角速度 rad/s
    assert len(body) == RX_CRC_OFFSET, f"下行帧头段长度 {len(body)} != {RX_CRC_OFFSET}"
    return body + struct.pack("<H", crc16(body)) + TAIL


class UpReader:
    """按 94 字节切上行帧，保留最近一帧的关节角与诊断字段。"""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.q = None
        self.leg_vel = (0.0, 0.0, 0.0, 0.0)
        self.gyro = (0.0, 0.0, 0.0)
        self.quat = (0.0, 0.0, 0.0, 1.0)
        self.forward_velocity = 0.0
        self.diag = (float("nan"), float("nan"), float("nan"))
        self.wheel = (0.0, 0.0)
        self.frames = 0
        self.bad_crc = 0

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self.buf += chunk
        while True:
            idx = self.buf.find(HEADER)
            if idx < 0:
                # 保留末字节，防止 header 被切开
                del self.buf[:-1]
                return
            if idx:
                del self.buf[:idx]
            if len(self.buf) < TX_FRAME_SIZE:
                return
            frame = bytes(self.buf[:TX_FRAME_SIZE])
            if frame[-2:] != TAIL or crc16(frame[:90]) != struct.unpack_from("<H", frame, 90)[0]:
                self.bad_crc += 1
                del self.buf[:1]
                continue
            values = UP_FORMAT.unpack(frame)
            self.q = tuple(values[2:6])
            # BoardTX 布局：leg_velocity[4] 顺序与 leg_position 相同（J0,J1,J2,J3）
            self.leg_vel = tuple(values[6:10])
            self.wheel = (values[10], values[11])
            # 统一到 body_sensor_zminus90_v2（与 real_pc_bridge.py / align_observation.py 一致）：
            # 线协议已交换 HI12 的 X/Y，再叠加绕 Z -90° 安装旋转，化简为 (wire_x, -wire_y, wire_z)
            self.gyro = (values[12], -values[13], values[14])
            # 四元数同理：q_body = (wire_qx, -wire_qy, wire_qz, wire_qw)
            self.quat = (values[15], -values[16], values[17], values[18])
            self.forward_velocity = values[19]
            self.diag = (values[22], values[23], values[24], values[21])
            self.frames += 1
            del self.buf[:TX_FRAME_SIZE]


def wait_for_uplink(ser, reader: UpReader, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    total = 0
    while time.monotonic() < deadline:
        chunk = ser.read(256)
        total += len(chunk)
        reader.feed(chunk)
        if reader.q is not None:
            return True
    if total == 0:
        print(f"没读到任何字节（{timeout:.0f}s）。检查端口、板子供电、以及是否被别的进程占用。")
    else:
        print(f"读到 {total} 字节但没有一帧通过校验（坏帧 {reader.bad_crc}）。检查波特率/协议版本。")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="台架单关节保持")
    parser.add_argument("--port", required=True, help="串口，例如 /dev/ttyACM1")
    parser.add_argument("--q-link4", type=float, default=None, help="目标左腿 link4 模型角（rad），默认不动")
    parser.add_argument("--q-link2", type=float, default=None, help="目标左腿 link2 模型角（rad），默认不动")
    parser.add_argument("--q-link4-r", type=float, default=None, help="目标右腿 link4 模型角（rad），默认不动")
    parser.add_argument("--q-link2-r", type=float, default=None, help="目标右腿 link2 模型角（rad），默认不动")
    parser.add_argument("--wheel", type=float, default=0.0, help="两轮目标角速度 rad/s（正=前进），默认 0")
    parser.add_argument("--ramp", type=float, default=3.0, help="从当前角渐变到目标的时长（秒）")
    parser.add_argument("--hold", type=float, default=1e9, help="保持时长（秒），默认一直保持")
    parser.add_argument("--hz", type=float, default=50.0, help="下发频率")
    parser.add_argument("--baud", type=int, default=115200, help="USB CDC 不受此参数限速")
    args = parser.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.05, exclusive=True)
    except serial.SerialException as exc:
        print(f"打不开 {args.port}: {exc}")
        print("提示：/dev/ttyACM0 常是 J-Link 的 VCOM（VID 1366），板子 CDC 是 VID 0483 PID 5740。")
        return 1
    try:
        ser.dtr = False
        ser.rts = False
    except (AttributeError, OSError):
        pass

    reader = UpReader()
    if not wait_for_uplink(ser, reader):
        ser.close()
        return 1

    start = list(reader.q)
    cur_model = wire_to_model(*start)
    want = dict(cur_model)
    if args.q_link4 is not None:
        want["left_J_chassis_link4"] = args.q_link4
    if args.q_link2 is not None:
        want["left_J_chassis_link2"] = args.q_link2
    if args.q_link4_r is not None:
        want["right_J_chassis_link4"] = args.q_link4_r
    if args.q_link2_r is not None:
        want["right_J_chassis_link2"] = args.q_link2_r
    wire_target = model_to_wire(**want)
    target = [wire_target["J0"], wire_target["J1"], wire_target["J2"], wire_target["J3"]]

    print(f"当前 J = {['%.4f' % v for v in start]}")
    print(f"目标 J = {['%.4f' % v for v in target]}")
    print(f"ramp {args.ramp:.1f}s，之后保持；Ctrl+C 退出（会发失能帧）")

    period = 1.0 / max(args.hz, 1.0)
    seq = 0
    t0 = time.monotonic()
    last_print = 0.0
    try:
        while True:
            elapsed = time.monotonic() - t0
            alpha = 1.0 if args.ramp <= 0 else min(1.0, elapsed / args.ramp)
            blend = 0.5 - 0.5 * math.cos(math.pi * alpha)  # 余弦过渡，避免起停冲击
            cmd = [s + (t - s) * blend for s, t in zip(start, target)]
            ser.write(build_rx_frame(seq, True, to_frame_order(*cmd), (args.wheel, args.wheel)))
            seq += 1

            reader.feed(ser.read(256))
            now = time.monotonic()
            if now - last_print > 0.5 and reader.q is not None:
                model = wire_to_model(*reader.q)
                kp_dbg = reader.diag[2] if math.isfinite(reader.diag[2]) else -1.0
                hold_dbg = int(reader.diag[3]) if len(reader.diag) > 3 and math.isfinite(reader.diag[3]) else -1
                seq_dbg = int(reader.diag[0]) if math.isfinite(reader.diag[0]) else -1
                en_dbg = int(reader.diag[1]) if math.isfinite(reader.diag[1]) else -1
                wh = reader.wheel
                print("  L4=%+.3f L2=%+.3f R4=%+.3f R2=%+.3f  seq=%5d en=%d KP=%.2f hold=%d  "
                      "轮(%+.2f,%+.2f) 目标%+.2f  (J %s)"
                      % (model["left_J_chassis_link4"], model["left_J_chassis_link2"],
                         model["right_J_chassis_link4"], model["right_J_chassis_link2"],
                         seq_dbg, en_dbg, kp_dbg, hold_dbg,
                         wh[0], wh[1], args.wheel,
                         " ".join("%+.3f" % v for v in reader.q)))
                last_print = now

            if elapsed > args.ramp + args.hold:
                break
            time.sleep(period)
    except KeyboardInterrupt:
        print("\n中断，发失能帧")
    finally:
        try:
            for _ in range(5):
                ser.write(build_rx_frame(seq, False, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0)))
                time.sleep(0.01)
        except Exception:
            pass
        ser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
