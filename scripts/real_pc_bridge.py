"""DJI A 型板纯接收终端：沿用 RL_mcu 的 A8 E6 / 94 B 上行协议。

不包含 write/send、策略推理或电机控制路径。--receive-only 保留为显式用法。
"""
from __future__ import annotations
import argparse
import csv
import math
import statistics
import shutil
import unicodedata
from collections import deque
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

HEADER = b"\xA8\xE6"
TAIL = b"\xC3\xF7"
UP_FORMAT = struct.Struct("<2sH18fBB3fH2s")
FRAME_SIZE = UP_FORMAT.size
assert FRAME_SIZE == 94


def crc16(data: bytes) -> int:
    """与同事 BoardCommunication 一致：反射 0x8408，初值 FFFF，无 xorout。"""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x8408 if crc & 1 else 0)
    return crc


@dataclass(frozen=True)
class UpState:
    seq: int
    q: tuple[float, ...]
    qd: tuple[float, ...]
    wheel: tuple[float, ...]  # rad/s，保持同事顺序和方向
    gyro: tuple[float, ...]   # rad/s
    quaternion: tuple[float, ...]  # x,y,z,w
    vx: float
    status: int
    remote_status: int
    remote_command: tuple[float, ...]  # vx,yaw_rate,height，仅遥测

    @classmethod
    def unpack(cls, packet: bytes) -> UpState | None:
        if len(packet) != FRAME_SIZE or packet[:2] != HEADER or packet[-2:] != TAIL:
            return None
        if crc16(packet[:90]) != struct.unpack_from("<H", packet, 90)[0]:
            return None
        v = UP_FORMAT.unpack(packet)
        return cls(v[1], v[2:6], v[6:10], v[10:12], v[12:15], v[15:19],
                   v[19], v[20], v[21], v[22:25])


class StreamParser:
    def __init__(self):
        self.buffer = bytearray()
        self.bad_frames = 0
        self.resync_bytes = 0

    def feed(self, data: bytes) -> list[UpState]:
        self.buffer.extend(data)
        out = []
        while True:
            start = self.buffer.find(HEADER)
            if start < 0:
                discard = max(0, len(self.buffer) - int(self.buffer.endswith(HEADER[:1])))
                self.resync_bytes += discard
                del self.buffer[:discard]
                return out
            self.resync_bytes += start
            del self.buffer[:start]
            if len(self.buffer) < FRAME_SIZE:
                return out
            state = UpState.unpack(bytes(self.buffer[:FRAME_SIZE]))
            if state is None:
                self.bad_frames += 1
                del self.buffer[0]
                continue
            out.append(state)
            del self.buffer[:FRAME_SIZE]


@dataclass(frozen=True)
class Attitude:
    norm: float
    roll: float
    pitch: float
    yaw: float
    gravity: tuple[float, float, float]

    @property
    def unit_ok(self) -> bool:
        return abs(self.norm - 1.0) <= 0.05


def quaternion_attitude(q: tuple[float, ...]) -> Attitude | None:
    """xyzw，假定四元数将局部坐标旋转到参考系；Euler 采用 ZYX。

    仅解释收到的遥测四元数，不替换固件轴变换，也不认定已完成本车安装标定。
    """
    if len(q) != 4 or not all(math.isfinite(v) for v in q):
        return None
    norm = math.hypot(*q)
    if not math.isfinite(norm) or norm < 1e-6:
        return None
    x, y, z, w = (v / norm for v in q)
    roll = math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w*y - z*x))))
    yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    gravity = (-2*(x*z - w*y), -2*(y*z + w*x), -(1 - 2*(x*x + y*y)))
    return Attitude(norm, *map(math.degrees, (roll, pitch, yaw)), gravity)


def body_vector(v: tuple[float, ...]) -> tuple[float, float, float]:
    """仅适用于当前 BoardA 遥测：先撤销固件 X/Y 交换，再绕 Z 旋转 -90°。

    原始 HI12 -> 车体的安装旋转为 (Y,-X,Z)，det=+1。
    线协议已交换 X/Y，因此线数据到车体的结果为 (X,-Y,Z)。
    不能将这个结果单独理解成物理安装反射。
    """
    return v[0], -v[1], v[2]


def body_attitude(q: tuple[float, ...]) -> Attitude | None:
    """撤销固件对四元数向量部的非正规 X/Y 交换，再使用正规安装旋转。

    q_sensor=(wire_y,wire_x,wire_z,wire_w)，安装旋转为绕 Z -90°；
    同时重表达参考系：R_body=C R_sensor C^T。
    化简为 q_body=(wire_x,-wire_y,wire_z,wire_w)。
    对旧 v1 转换等价于先取逆再重表达；原始 HI12 四元数无需取逆。
    保留 IMU 航向参考和安装偏差，不自动水平归零。
    """
    if len(q) != 4:
        return None
    return quaternion_attitude((*body_vector(q[:3]), q[3]))


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = (len(ordered) - 1) * fraction
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


class ReceptionChecks:
    """到达时间是 PC 读到完整帧的时间；同次 read 的帧共享时间，不伪造板端时刻。"""
    def __init__(self, start: float, nominal_period: float = 0.010, window: float = 3.0):
        self.start, self.nominal_period, self.window = start, nominal_period, window
        self.count = self.gaps = self.duplicates = self.resets = self.nonfinite = 0
        self.batched_frames = 0
        self.last_time = self.last_state = None
        self.receptions = deque(maxlen=4096)
        self.joints = deque(maxlen=11)
        self.positions = deque(maxlen=4096)
        self.errors = deque(maxlen=4096)
        self.fd = (math.nan,) * 4
        self.fd_error = (math.nan,) * 4

    def observe(self, state: UpState, arrived: float, batch_frames: int) -> dict:
        interval = math.nan if self.last_time is None else (arrived - self.last_time)*1000
        delta = None if self.last_state is None else (state.seq - self.last_state.seq) & 0xFFFF
        if delta == 0:
            self.duplicates += 1
        elif delta is not None:
            if delta < 0x8000:
                self.gaps += delta - 1
            else:
                self.resets += 1
        self.count += 1
        self.batched_frames += int(batch_frames > 1)
        raw = (*state.q, *state.qd, *state.wheel, *state.gyro, *state.quaternion,
               state.vx, *state.remote_command)
        self.nonfinite += int(not all(math.isfinite(v) for v in raw))
        self.receptions.append((arrived, interval, state))
        fresh_joint = bool(state.status & 8) and all(math.isfinite(v) for v in (*state.q, *state.qd))
        continuous = delta == 1 and self.last_state is not None and bool(self.last_state.status & 8)
        self.fd = (math.nan,) * 4
        self.fd_error = (math.nan,) * 4
        if delta != 0:
            if not fresh_joint or not continuous or not self.joints:
                self.joints.clear()
                self.positions.clear()
                self.errors.clear()
            if fresh_joint:
                if self.joints:
                    previous = self.joints[-1][0]
                    unwrapped = tuple(previous[i] + math.atan2(math.sin(state.q[i]-self.last_state.q[i]),
                                                               math.cos(state.q[i]-self.last_state.q[i]))
                                      for i in range(4))
                else:
                    unwrapped = state.q
                self.joints.append((unwrapped, state.qd))
                self.positions.append((arrived, unwrapped))
                if len(self.joints) == 11:
                    history = list(self.joints)
                    dt = 10 * self.nominal_period
                    self.fd = tuple((history[-1][0][i]-history[0][0][i])/dt for i in range(4))
                    average_qd = tuple(sum((history[j-1][1][i]+history[j][1][i])*0.5
                                           for j in range(1, 11))/10 for i in range(4))
                    self.fd_error = tuple(self.fd[i]-average_qd[i] for i in range(4))
                    self.errors.append((arrived, self.fd_error))
        self.last_time, self.last_state = arrived, state
        attitude = body_attitude(state.quaternion)
        return {"rx_interval_ms": interval, "seq_delta": delta,
                "nominal_seq_dt_ms": (delta*self.nominal_period*1000 if delta is not None and 0<delta<0x8000 else math.nan),
                "attitude": attitude, "joint_fd": self.fd, "joint_fd_error": self.fd_error}

    def summary(self, now: float) -> dict:
        cutoff = now - self.window
        for queue in (self.receptions, self.positions, self.errors):
            while queue and queue[0][0] < cutoff:
                queue.popleft()
        intervals = [r[1] for r in self.receptions if math.isfinite(r[1])]
        duration = min(self.window, max(now - self.start, 1e-9))
        span = lambda values: max(values)-min(values) if values else math.nan
        qspan = tuple(span([r[1][i] for r in self.positions]) for i in range(4))
        rms = tuple(math.sqrt(sum(r[1][i]**2 for r in self.errors)/len(self.errors))
                    if self.errors else math.nan for i in range(4))
        wheel_span = tuple(span([r[2].wheel[i] for r in self.receptions
                                 if r[2].status & 4 and math.isfinite(r[2].wheel[i])]) for i in range(2))
        gyro_span = tuple(span([r[2].gyro[i] for r in self.receptions
                                if r[2].status & 2 and math.isfinite(r[2].gyro[i])]) for i in range(3))
        return {"rate": len(self.receptions)/duration,
                "mean": statistics.fmean(intervals) if intervals else math.nan,
                "std": statistics.pstdev(intervals) if intervals else math.nan,
                "p50": percentile(intervals, 0.5), "p95": percentile(intervals, 0.95),
                "max": max(intervals) if intervals else math.nan,
                "qspan": qspan, "rms": rms, "wheel_span": wheel_span, "gyro_span": gyro_span}


def port_identity(port: str) -> tuple[str, str] | None:
    device = Path("/sys/class/tty") / Path(port).resolve().name / "device"
    if not device.exists():
        return None
    for parent in device.resolve().parents:
        if (parent / "idVendor").exists():
            return ((parent / "idVendor").read_text().strip().lower(),
                    (parent / "idProduct").read_text().strip().lower())
    return None


def format_display(state: UpState, count: int, age_ms: float, gaps: int, bad: int,
                   checks: ReceptionChecks | None = None, now: float | None = None, details: bool = False) -> str:
    online = lambda bit: "在线" if state.status & (1 << bit) else "离线"
    number = lambda v, width=8, digits=3: f"{v:+{width}.{digits}f}" if math.isfinite(v) else "--".rjust(width)
    fmt = lambda values: " ".join(number(v) for v in values)
    stats = checks.summary(now) if checks is not None and now is not None else None
    # ASCII column headings avoid ambiguous CJK terminal-cell alignment.
    row = lambda label, values: f"  {label:<12}" + "".join(number(v, 12) for v in values)
    rule = "  " + "─" * 58
    pose = body_attitude(state.quaternion)
    pose_ok = pose is not None and pose.unit_ok and state.status & 2 and age_ms <= 100
    lines = ["  WHEELLEG  /  纯接收 · PC下行 0 B", rule,
             f"  IMU {online(1)}    关节 {online(3)}    车轮 {online(2)}    遥控 {online(4)}",
             f"  seq {state.seq:<6}   age={age_ms:.0f} ms    丢帧 {gaps}    坏帧 {bad}"]
    if stats is not None:
        lines += [f"  {stats['rate']:.1f} Hz    PC间隔 {stats['mean']:.2f} ± {stats['std']:.2f} ms    p95 {stats['p95']:.2f} ms"]
    lines += ["", "  关节",
              f"  {'':12}{'q (rad)':>12}{'q (deg)':>12}{'qd (rad/s)':>12}"]
    for j in range(4):
        lines.append(row(f"J{j}", (state.q[j], math.degrees(state.q[j]), state.qd[j])))
    lines += ["", "  底盘", f"  {'':12}{'Left':>12}{'Right':>12}{'vx (m/s)':>12}",
              row("wheel rad/s", (*state.wheel, state.vx)),
              "", "  姿态 / IMU", f"  {'':12}{'Roll / X':>12}{'Pitch / Y':>12}{'Yaw / Z':>12}",
              row("angle deg", (pose.roll, pose.pitch, pose.yaw) if pose_ok else (math.nan,)*3),
              row("gyro rad/s", body_vector(state.gyro)), rule]
    notes = []
    if not pose_ok:
        notes.append("姿态不可用")
    if age_ms > 100:
        notes.append("数据陈旧：历史反馈")
    if state.status & 0x20:
        notes.append("安全发送拦截")
    if state.status & 0x40:
        notes.append("历史收发异常(0x40)")
    if checks is not None and checks.nonfinite:
        notes.append("含NaN/Inf")
    if not state.status & 1:
        notes.append("vx无效")
    if details:
        lines += ["", "  诊断 / 固件 J0..J3", f"  {'':12}{'J0':>12}{'J1':>12}{'J2':>12}{'J3':>12}"]
        if checks is not None and stats is not None:
            lines += [row("fd rad/s", checks.fd if age_ms <= 100 else (math.nan,)*4),
                      row("RMS rad/s", stats['rms']), row("span rad", stats['qspan']),
                      f"  p50={stats['p50']:.2f}  max={stats['max']:.2f} ms  batch={checks.batched_frames} dup={checks.duplicates} reset={checks.resets}"]
        lines += [row("gravity xyz", pose.gravity if pose_ok else (math.nan,)*3),
                  f"  |q|={pose.norm if pose else math.nan:.5f}   status=0x{state.status:02X}   差分按100Hz",
                  row("RC vx/yaw/h", state.remote_command)]
    lines += ["  " + (" / ".join(notes) if notes else "车体轴：前/左/上 · PC间隔非延迟"),
              f"  RC={state.remote_status}  遥控仅采集 · 完整诊断加 --details · Ctrl+C 退出"]
    return "\n".join(lines)


def monitor(args) -> int:
    import serial
    identity = port_identity(args.port)
    if identity and identity[0] == "1366":
        print(f"[拒绝] {args.port} 是 J-Link 的端口，不是开发板 USB CDC；未打开。", flush=True)
        return 2
    link = serial.Serial(port=None, baudrate=args.baud, timeout=0.05, exclusive=True)
    link.dtr = False
    link.rts = False
    link.port = args.port
    parser = StreamParser()
    byte_count = batch_id = 0
    latest = last_rx = None
    start = last_print = time.monotonic()
    checks = ReceptionChecks(start)
    log_file = None
    screen_active = False
    interactive = sys.stdout.isatty()
    try:
        if args.log:
            target = Path(args.log).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            log_file = target.open("x", newline="", encoding="utf-8")
            writer = csv.writer(log_file)
            writer.writerow(["host_time", "seq", *[f"q{i}" for i in range(4)],
                             *[f"qd{i}" for i in range(4)], "wheel_left", "wheel_right",
                             "gyro_x", "gyro_y", "gyro_z", "quat_x", "quat_y", "quat_z", "quat_w",
                             "base_vx", "status", "remote_status", "remote_vx", "remote_yaw", "remote_height",
                             "host_monotonic", "rx_batch", "batch_frames", "rx_interval_ms", "seq_delta", "nominal_seq_dt_ms",
                             "quat_norm", "roll_deg", "pitch_deg", "yaw_deg", "gravity_x", "gravity_y", "gravity_z",
                             "body_gyro_x", "body_gyro_y", "body_gyro_z", "attitude_frame",
                             *[f"joint_fd{i}" for i in range(4)], *[f"joint_fd_error{i}" for i in range(4)]])
        link.open()
        if interactive:
            sys.stdout.write("\x1b[?1049h\x1b[?25l")
            sys.stdout.flush()
            screen_active = True
        print(f"[纯接收] {args.port}，A8 E6 / 94 B；下行 0 B。Ctrl+C 退出。", flush=True)
        while args.duration <= 0 or time.monotonic() - start < args.duration:
            data = link.read(max(1, min(link.in_waiting, 4096)))
            # Timestamp read completion once; multiple frames in this read share arrival time.
            arrived, wall_time = time.monotonic(), time.time()
            byte_count += len(data)
            if data:
                batch_id += 1
            states = parser.feed(data)
            for state in states:
                sample = checks.observe(state, arrived, len(states))
                latest, last_rx = state, arrived
                if log_file is not None:
                    attitude = sample["attitude"]
                    pose_ok = attitude is not None and attitude.unit_ok and bool(state.status & 2)
                    angles = (attitude.roll, attitude.pitch, attitude.yaw) if pose_ok else (math.nan,)*3
                    gravity = attitude.gravity if pose_ok else (math.nan,)*3
                    writer.writerow([wall_time, state.seq, *state.q, *state.qd, *state.wheel,
                                     *state.gyro, *state.quaternion, state.vx, state.status,
                                     state.remote_status, *state.remote_command,
                                     arrived, batch_id, len(states), sample["rx_interval_ms"], sample["seq_delta"],
                                     sample["nominal_seq_dt_ms"], attitude.norm if attitude else math.nan,
                                     *angles, *gravity, *body_vector(state.gyro), "body_sensor_zminus90_v2", *sample["joint_fd"], *sample["joint_fd_error"]])
            now = time.monotonic()
            if now - last_print >= 1.0 / args.display_hz:
                if latest is None:
                    block = f"[等待] {byte_count} B，有效帧 0，坏帧 {parser.bad_frames}"
                else:
                    block = format_display(latest, checks.count, (now-last_rx)*1000, checks.gaps, parser.bad_frames, checks, now, details=args.details)
                if interactive:
                    columns, rows = shutil.get_terminal_size((100, 32))
                    # Count terminal cells (Chinese uses two); preserve complete lines on small terminals.
                    compact = []
                    for line in block.splitlines():
                        cells, clipped = 0, ""
                        for char in line:
                            width = 2 if unicodedata.east_asian_width(char) in "WF" else 1
                            if cells + width > columns - 1:
                                break
                            clipped += char
                            cells += width
                        compact.append(clipped)
                    if len(compact) > rows - 1:
                        compact = compact[:max(0, rows - 2)] + ["窗口过矮：请增大终端高度；CSV仍完整记录。"]
                    block = "\n".join(compact)
                    # Absolute cursor anchoring is independent of wrapped startup text and resizing.
                    sys.stdout.write("\x1b[H\x1b[J" + block)
                    sys.stdout.flush()
                else:
                    print(block + "\n", flush=True)
                last_print = now
    except KeyboardInterrupt:
        pass
    except FileExistsError:
        print(f"[日志未创建] {args.log} 已存在；请使用新的文件名。未覆盖日志，未打开采集串口。", flush=True)
        return 2
    except (serial.SerialException, OSError) as exc:
        print(f"[接收失败] {exc}", flush=True)
        return 2
    finally:
        if screen_active:
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
        link.close()
        if log_file is not None:
            log_file.close()
    elapsed = max(time.monotonic() - start, 1e-9)
    print(f"[结束] {byte_count} B，{checks.count} 帧，{checks.count/elapsed:.1f} Hz，gap={checks.gaps} "
          f"duplicate={checks.duplicates} restart_or_reorder={checks.resets} bad={parser.bad_frames}；下行发送 0 B。", flush=True)
    result = checks.summary(time.monotonic())
    print(f"[统计] 最近{checks.window:g}s PC接收间隔(ms) mean={result['mean']:.3f} std={result['std']:.3f} "
          f"p50={result['p50']:.3f} p95={result['p95']:.3f} max={result['max']:.3f}；"
          f"同批帧={checks.batched_frames}，不能据此认定端到端延迟。", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--baud", type=int, default=115200, help="UART8=115200；USB CDC 不受此参数限速")
    p.add_argument("--receive-only", action="store_true", help="兼容参数；程序始终为纯接收")
    p.add_argument("--duration", type=float, default=0, help="秒，0=直到 Ctrl+C")
    p.add_argument("--log", default="", help="可选新CSV路径；已有文件拒绝覆盖，每个有效帧保存一行")
    p.add_argument("--display-hz", type=float, default=2.0, help="终端刷新频率，默认2Hz；不影响接收和CSV")
    p.add_argument("--details", action="store_true", help="显示差分、跨度、完整间隔和遥控命令诊断")
    p.add_argument("--metrics", action="store_true", help="兼容参数；实时显示始终开启")
    args = p.parse_args()
    if not 0.2 <= args.display_hz <= 10:
        p.error("--display-hz 必须在0.2到10之间")
    return monitor(args)


if __name__ == "__main__":
    sys.exit(main())
