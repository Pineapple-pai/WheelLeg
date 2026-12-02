#!/usr/bin/env python3
"""在实机上跑训练好的 PPO 策略：numpy 前向 + 串口下行。

观测维度、块顺序、缩放、动作尺度、观测 clip 全部读
``checkpoints/*/checkpoint_contract.json``（经 ``scripts/deploy_contract.py``），
换 checkpoint 不用改代码。实机上拿不到的量按下表处理（都是显式占位）：

===================  ==============================================
块                   实机来源
===================  ==============================================
gravity              上行 imu_quaternion 把世界重力转到机体系
base_ang_vel         上行 imu_gyro（已是机体系 rad/s）
heading_error_sincos yaw 积分减起始 yaw
base_lin_vel         上行轮速×半径当 vx，vy/vz=0（--vx-source 可切 VMC）
base_height_rel      命令高度（固件不测机身高度）
base_pos_rel         vx 积分（vy 恒 0）
terrain_preview      平地，恒 0
leg_joint_pos/vel    上行关节角/角速度经 joint_map 换成模型角
wheel_joint_vel      上行 wheel_velocity 取负（实车正=前进，MuJoCo -Y 轮轴正=后退）
command              命令行参数
previous_action      上一拍自己算的动作
coordination_reference  静止/匀速时 raw=[0,0,1,0,0,0]（与训练侧零参考一致）
时序输入              按契约缓存最近 N 帧；策略刚启动时重复首帧填满
===================  ==============================================

动作 6 维：前 2 维轮速目标（×契约 wheel 尺度），后 4 维关节圆周绝对角目标
（×π，提升到离当前角最近的一圈）——与 ``scripts/uz05/actuators.py`` 相同。
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deploy_contract import ContractError, assemble, decode_action, load_spec  # noqa: E402
from export_policy_numpy import numpy_actor  # noqa: E402
from joint_hold import UpReader, build_rx_frame, to_frame_order  # noqa: E402
from joint_map import model_to_wire, wire_to_model, wire_velocity_to_model  # noqa: E402

# scripts/uz05/model.py:16-21 的 HIP_JOINTS 顺序：观测与动作都按它排。
HIP_MODEL = (
    "left_J_chassis_link2",
    "left_J_chassis_link4",
    "right_J_chassis_link2",
    "right_J_chassis_link4",
)

# 288.4 mm 是仿真可达的上限（腿完全伸展），**不是**站姿。训练指令里
# `base_height_range` 多数阶段固定在 0.27（部分阶段 0.24~0.30、0.22~0.32），
# 所以零命令站立时策略把机身维持在 base_height_rel ≈ 0.27 m，这才是要填的名义高度。
# 台架实测佐证几何无误：底盘下板离地最高 270 mm，对下板位于 chassis 原点下方约
# 18.4 mm，即上限 270+18.4 = 288.4 mm，与仿真上界完全吻合。
HEIGHT_NOMINAL = 0.27
JOINT_LIMIT = 2.6  # 与固件 kHoldLimitRad 一致
WHEEL_RADIUS = 0.060  # m，用于 --vx-source wheel；与 MJCF 默认模型 uz05_20261107_radius060
# 的 left/right_wheel_collision size 0.060 及 align_observation.py 的 WHEEL_RADIUS_M 一致
# （16 rad/s 对应 0.96 m/s）。几何统一按模型，不单独实测。

DEFAULT_POLICY = "checkpoints/phased_motion_refine_20261115_113143_165813"


def wrap(x):
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_matrix(x, y, z, w):
    """四元数 (x,y,z,w) -> 3x3 旋转矩阵，机体到世界。"""
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-9:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class Estimator:
    """机体系量的一阶积分。全部是最笨的版本，先让策略能跑起来。"""

    def __init__(self, dt: float) -> None:
        self.dt = dt
        self.yaw0 = None
        self.pos = np.zeros(2)
        self.last_vx = 0.0
        self.accel = 0.0

    def update(self, quat, vx_body: float, yaw: float) -> None:
        if self.yaw0 is None:
            self.yaw0 = yaw
        self.accel = (vx_body - self.last_vx) / self.dt
        self.last_vx = vx_body
        # 用里程计式的平面投影，不用加速度二次积分（噪声会平方放大）
        rel = yaw - self.yaw0
        self.pos[0] += vx_body * math.cos(rel) * self.dt
        self.pos[1] += vx_body * math.sin(rel) * self.dt


def yaw_from_quat(x, y, z, w) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def load_fk_height_table(path):
    """加载「关节角 → 轮子贴地时机身高度」查找表（mujoco FK 离线生成）。"""
    data = np.load(path)
    return data["q2"], data["q4"], data["H"]


def fk_height(q2, q4, grid_q2, grid_q4, table) -> float:
    """双线性插值：给定 link2/link4 角，返回轮子贴地时的机身离地高度。"""
    a = float(np.interp(q2, grid_q2, np.arange(len(grid_q2))))
    b = float(np.interp(q4, grid_q4, np.arange(len(grid_q4))))
    a0 = int(np.clip(math.floor(a), 0, len(grid_q2) - 2))
    b0 = int(np.clip(math.floor(b), 0, len(grid_q4) - 2))
    a1, b1 = a0 + 1, b0 + 1
    wa, wb = a - a0, b - b0
    return float(
        (1.0 - wa) * (1.0 - wb) * table[a0, b0]
        + wa * (1.0 - wb) * table[a1, b0]
        + (1.0 - wa) * wb * table[a0, b1]
        + wa * wb * table[a1, b1]
    )


def build_blocks(q_model, qd_model, wheel, gyro, quat, vx_body, est, command, prev_action,
                 height_rel=None):
    """返回契约块的**未缩放** raw 值；缩放与拼接由 deploy_contract.assemble 做。"""
    rot = quat_to_matrix(*quat)
    gravity_body = rot.T @ np.array([0.0, 0.0, -1.0])

    yaw = yaw_from_quat(*quat)
    heading_err = wrap(yaw - (est.yaw0 if est.yaw0 is not None else yaw))

    return {
        "gravity": gravity_body,
        "base_ang_vel": np.asarray(gyro, dtype=np.float64),
        "heading_error_sincos": np.array([math.sin(heading_err), math.cos(heading_err)]),
        "base_lin_vel": np.array([vx_body, 0.0, 0.0]),
        "base_height_rel": np.array(
        [float(command[3]) if height_rel is None else float(height_rel)]
    ),
        "base_pos_rel": np.asarray(est.pos, dtype=np.float64),
        "terrain_preview": np.zeros(3),
        "leg_joint_pos": np.asarray(q_model, dtype=np.float64),
        "leg_joint_vel": np.asarray(qd_model, dtype=np.float64),
        "wheel_joint_vel": np.asarray(wheel, dtype=np.float64),
        "command": np.asarray(command, dtype=np.float64),
        "previous_action": np.asarray(prev_action, dtype=np.float64),
        # 训练侧 coordination_reference[4] 是参考俯仰角 _coordination_pitch_ref（静止时为 0），
        # 不是实测机身 pitch；若填实测 pitch 会让策略误以为倾斜角就是目标角而削弱平衡响应
        "coordination_reference": np.array(
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        ),
    }


def build_obs(spec, *args, history=None, **kwargs):
    """拼完整观测（块 raw 值 -> 缩放 -> 拼接 -> clip）。"""
    frame = assemble(spec, build_blocks(*args, **kwargs))
    if spec.actor_history_frames == 1:
        return frame
    if history is None:
        return np.tile(frame, spec.actor_history_frames)
    history.append(frame)
    while len(history) < spec.actor_history_frames:
        history.appendleft(frame.copy())
    return np.concatenate(tuple(history)).astype(np.float32, copy=False)


def main() -> int:
    ap = argparse.ArgumentParser(description="实机策略部署（numpy 推理）")
    ap.add_argument("--port", default="/dev/ttyACM1")
    ap.add_argument(
        "--policy",
        default=DEFAULT_POLICY,
        help="策略目录 / checkpoint.zip / policy_numpy.npz；缺 npz 时自动用训练环境导出",
    )
    ap.add_argument(
        "--export-python",
        default=None,
        help="自动导出 numpy 权重时用的解释器命令（默认 conda run -n wheelleg-train python）",
    )
    ap.add_argument(
        "--re-export",
        action="store_true",
        help="强制从 zip 重新导出 numpy 权重（默认复用目录里已有的 npz）",
    )
    ap.add_argument("--hz", type=float, default=50.0, help="推理与下发频率")
    ap.add_argument("--vx", type=float, default=0.0, help="命令 vx (m/s)")
    ap.add_argument("--yaw-rate", type=float, default=0.0, help="命令 yaw rate (rad/s)")
    ap.add_argument("--height", type=float, default=HEIGHT_NOMINAL, help="命令高度 (m)")
    ap.add_argument(
        "--height-mode",
        choices=["command", "fk"],
        default="command",
        help=(
            "base_height_rel 来源：command=命令值（原行为）；"
            "fk=用关节角查 FK 表估机身实际高度（对齐训练侧实测口径）"
        ),
    )
    ap.add_argument(
        "--fk-table",
        default=str(
            Path(__file__).resolve().parent.parent
            / "models"
            / "uz05_20261107_radius060"
            / "fk_height_table.npz"
        ),
        help="FK 高度查找表路径",
    )
    ap.add_argument("--seconds", type=float, default=10.0, help="运行时长")
    ap.add_argument(
        "--settle",
        type=float,
        default=1.5,
        help="预热秒数：先把目标锁在当前角让腿停稳，再开始推理",
    )
    ap.add_argument(
        "--prelift",
        type=float,
        default=0.0,
        help="预撑起秒数：在 settle 后、policy 前将腿平滑伸展到 --prelift-q（轮速 0），让底盘脱离垫块",
    )
    ap.add_argument(
        "--prelift-q",
        type=str,
        default="-0.15,-0.015",
        help="--prelift 的目标模型角 q_link2,q_link4 (rad)，默认 -0.15,-0.015 对应轮底高 ~0.273 m，"
        "对齐仿真零命令稳定站姿 0.275 m（实测 q=(-0.148,-0.015,-0.120,+0.005)）。"
        "旧值 -0.17,0.17 把 link4 摆成 +0.17，与训练站姿符号相反、腿矮 3 cm，"
        "策略一接管就会把腿型当错的去纠，表现为关节前后蹬、轮速目标 4 Hz 满量程翻转",
    )
    ap.add_argument(
        "--prelift-tol",
        type=float,
        default=0.18,
        help="prelift 判定关节到位的位置误差阈值 (rad)；默认 0.18（含 KP=100 下的重力静差），插值完成后需 max|q-target|<=该值且 |qd|<=0.2 rad/s 才切 policy",
    )
    ap.add_argument(
        "--prelift-timeout",
        type=float,
        default=0.0,
        help="prelift 插值完成后的最长额外等待秒数，0 表示必须等到位才切 policy（默认 0）",
    )
    ap.add_argument(
        "--prelift-hold",
        action="store_true",
        help="prelift 到位后不切 policy，一直保持 --prelift-q 的姿态，"
        "并每 0.5 s 打印实测模型角/线协议角/位置误差。用于不接策略时核对实物站姿高度",
    )
    ap.add_argument(
        "--max-dq",
        type=float,
        default=0.05,
        help="每拍允许的目标变化上限 (rad)，防止策略一拍跳太大",
    )
    ap.add_argument("--dry-run", action="store_true", help="不开串口，只打印第一拍观测")
    ap.add_argument(
        "--vx-source",
        choices=("wheel", "vmc"),
        default="wheel",
        help="base_lin_vel 的来源：wheel=轮速×半径（着地时可靠），vmc=固件 VMC 融合估计（腿悬空时会失真）",
    )
    ap.add_argument(
        "--vx-tau",
        type=float,
        default=0.10,
        help="--vx-source wheel 时对 vx 做一阶低通的时间常数 (s)",
    )
    ap.add_argument(
        "--max-dw",
        type=float,
        default=1.0,
        help="每拍允许的轮速目标变化上限 (rad/s)，50 Hz 下 1.0 约等于 50 rad/s²",
    )
    ap.add_argument(
        "--max-wheel",
        type=float,
        default=None,
        help="轮速目标绝对值上限 (rad/s)；默认等于契约里 wheel 动作的满量程",
    )
    ap.add_argument(
        "--freeze-vx",
        action="store_true",
        help="台架用：把观测里的 base_lin_vel 强制为 0（VMC 在腿悬空时估的 vx 是假的）",
    )
    ap.add_argument(
        "--no-wheel",
        action="store_true",
        help="把轮速目标压成 0，只让策略动腿（台架首跑用）",
    )
    ap.add_argument(
        "--freeze-wheel-obs",
        action="store_true",
        help="台架用：把观测里的 wheel_joint_vel 也钉成 0（轮子空转的抖动不该进策略）",
    )
    ap.add_argument(
        "--probe",
        action="store_true",
        help="只读不发指令：目标=当前角、轮速 0，用来核对观测拼装是否合理",
    )
    ap.add_argument(
        "--no-tx",
        action="store_true",
        help="完全不下发任何帧（连 probe 的目标都不发），只读上行验证帧率与观测",
    )
    ap.add_argument(
        "--watchdog",
        type=float,
        default=0.30,
        help="上行中断多少秒后停机并退出；0 关闭（默认 0.30 比原 0.5 更早止损）",
    )
    ap.add_argument(
        "--joint-lpf-hz",
        type=float,
        default=10.0,
        help="关节目标一阶低通截止频率 Hz（对齐仿真 joint_target_lpf_hz=10.0；0 关闭）",
    )
    ap.add_argument(
        "--wheel-lpf-hz",
        type=float,
        default=12.0,
        help="轮速目标一阶低通截止频率 Hz（对齐仿真 wheel_target_lpf_hz=12.0；0 关闭）",
    )
    ap.add_argument(
        "--csv",
        default="",
        help="把每拍观测/动作/目标写进 CSV（可选，便于和仿真观测逐项对比）",
    )
    args = ap.parse_args()

    fk_table = None
    if args.height_mode == "fk":
        fk_path = Path(args.fk_table)
        if not fk_path.exists():
            print(f"找不到 FK 高度表: {fk_path}", file=sys.stderr)
            return 2
        fk_table = load_fk_height_table(fk_path)

    try:
        spec = load_spec(args.policy, args.export_python, args.re_export)
    except (ContractError, FileNotFoundError) as exc:
        print(f"加载策略失败：{exc}", file=sys.stderr)
        return 2

    print(spec.summary())
    wheel_limit = float(args.max_wheel) if args.max_wheel else spec.wheel_scale
    missing = spec.missing_blocks()
    if missing:
        print(f"策略要求的块部署侧没有：{missing}", file=sys.stderr)
        return 2

    command = np.array([args.vx, 0.0, args.yaw_rate, args.height, 0.0])
    print(
        f"命令: vx={command[0]:+.3f} m/s yaw_rate={command[2]:+.3f} rad/s "
        f"height={command[3]:.3f} m（模型可达上限约 0.288 m）"
    )
    est = Estimator(1.0 / args.hz)

    if args.dry_run:
        q0 = np.array([0.1, -0.15, 0.1, -0.15])
        height_rel = None
        if args.height_mode == "fk" and fk_table is not None:
            grid_q2, grid_q4, fk_H = fk_table
            height_rel = 0.5 * (
                fk_height(q0[0], q0[1], grid_q2, grid_q4, fk_H)
                + fk_height(q0[2], q0[3], grid_q2, grid_q4, fk_H)
            )
        obs = build_obs(
            spec,
            q0,
            np.zeros(4),
            (0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
            0.0,
            est,
            command,
            np.zeros(spec.action_dim),
            height_rel=height_rel,
        )
        print("obs", obs.shape, "action", np.round(numpy_actor(spec.weights, obs[None, :])[0], 4))
        action = numpy_actor(spec.weights, obs[None, :])[0]
        wheel, q_t = decode_action(spec, action, q0)
        print("wheel", np.round(wheel, 3), "q_target", np.round(q_t, 4))
        for block in spec.blocks:
            seg = obs[block.start:block.start + block.width]
            print(f"  [{block.start:2d}:{block.start + block.width:2d}] {block.name:22s} "
                  + " ".join("%+.3f" % v for v in seg))
        return 0

    import serial

        # 阻塞超时要跟节拍匹配：hz=125 时周期只有 8 ms，5 ms 的空读能吃掉半拍。
    _read_timeout = max(0.001, min(0.005, 0.5 / args.hz))
    ser = serial.Serial(args.port, 115200, timeout=_read_timeout, exclusive=True)
    ser.dtr = False
    ser.rts = False
    reader = UpReader()

    deadline = time.monotonic() + 3.0
    while reader.q is None and time.monotonic() < deadline:
        reader.feed(ser.read(256))
    if reader.q is None:
        print("没有收到有效上行帧", file=sys.stderr)
        ser.close()
        return 3

    prev_action = np.zeros(spec.action_dim)
    prev_target = None
    period = 1.0 / args.hz
    # max_dq/max_dw 的单位是"每拍"，hz 变了等效斜率就变了：
    # 同一 0.03 rad/拍 在 50 Hz 是 1.5 rad/s，在 125 Hz 是 3.75 rad/s。
    if args.no_tx:
        print("--no-tx：不下发任何帧，固件收不到 control_enable=1，电机不会被驱动")
    print(f"节拍 {args.hz:g} Hz（{period * 1000:.1f} ms/拍）｜")
    print(f"限幅 {args.max_dq:g} rad/拍 = {args.max_dq * args.hz:.2f} rad/s ｜"
          f"{args.max_dw:g} rad/s/拍 = {args.max_dw * args.hz:.1f} rad/s^2")
    seq = 0
    next_tick = time.monotonic()
    t0 = time.monotonic()
    last_good = time.monotonic()
    vx_lp = 0.0  # --vx-source wheel 的低通状态
    prev_wheel = np.zeros(2)
    q2_lift, q4_lift = (float(x) for x in args.prelift_q.split(","))
    prelift_target = np.clip(
        np.array([q2_lift, q4_lift, q2_lift, q4_lift], dtype=np.float64),
        -JOINT_LIMIT,
        JOINT_LIMIT,
    )
    prelift_start = None
    prelift_done = False
    hold_last_print = -1.0
    policy_started = False
    actor_history = deque(maxlen=spec.actor_history_frames)

    csv_file = None
    csv_writer = None
    if args.csv:
        csv_file = open(args.csv, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            ["t"] + [f"obs[{i}]" for i in range(spec.dim)]
            + [f"act[{i}]" for i in range(spec.action_dim)]
            + ["wheel_l", "wheel_r", "q0", "q1", "q2", "q3", "frames", "bad_crc"]
        )

    try:
        prev_frames = reader.frames
        while time.monotonic() - t0 < args.seconds:
            # 先把 sleep 期间到达的新上行帧喂进 reader，避免用上一拍末的 8 ms 旧状态做推理
            n_wait = ser.in_waiting
            if n_wait > 0:
                reader.feed(ser.read(n_wait))
            now = time.monotonic()
            if reader.frames != prev_frames:
                prev_frames = reader.frames
                last_good = now

            model = wire_to_model(*reader.q)
            q_model = np.array([model[n] for n in HIP_MODEL])
            # leg_velocity[4] 与 leg_position 同序（J0,J1,J2,J3），符号已一致
            qd_dict = wire_velocity_to_model(*reader.leg_vel)
            qd_model = np.array([qd_dict[n] for n in HIP_MODEL])

            if args.freeze_vx:
                vx_body = 0.0
            elif args.vx_source == "wheel":
                # 实车线协议正轮速=前进(+X)，取均值乘半径即为车体 vx
                vx_raw = float(np.mean(reader.wheel)) * WHEEL_RADIUS
                alpha = (1.0 / args.hz) / (args.vx_tau + 1.0 / args.hz)
                vx_lp += (vx_raw - vx_lp) * alpha
                vx_body = vx_lp
            else:
                vx_body = reader.forward_velocity

            elapsed = time.monotonic() - t0
            settling = elapsed < args.settle
            if (not settling) and (args.prelift > 0.0) and (not prelift_done):
                if elapsed >= args.settle + args.prelift:
                    max_err = float(np.max(np.abs(q_model - prelift_target)))
                    max_qd = float(np.max(np.abs(qd_model)))
                    timed_out = (args.prelift_timeout > 0.0) and (
                        elapsed >= args.settle + args.prelift + args.prelift_timeout
                    )
                    if (max_err <= args.prelift_tol and max_qd <= 0.2) or timed_out:
                        prelift_done = True
                        reason = "超时切换" if timed_out and max_err > args.prelift_tol else "到位切换"
                        tail = (
                            "，--prelift-hold 生效：保持姿态不切 policy"
                            if args.prelift_hold else ""
                        )
                        print(
                            f"[prelift] {reason} policy (t={elapsed:.2f}s, "
                            f"max|q-tgt|={max_err:.3f} rad, max|qd|={max_qd:.2f} rad/s)"
                            f"{tail}"
                        )
            prelifting = (not settling) and (args.prelift > 0.0) and (
                (not prelift_done) or args.prelift_hold
            )
            in_policy = (not args.probe) and (not settling) and (not prelifting)
            if in_policy and not policy_started:
                policy_started = True
                est.pos[:] = 0.0
                est.yaw0 = None
                est.last_vx = vx_body
                prev_action = np.zeros(spec.action_dim)
                actor_history.clear()

            # MuJoCo 轮轴为 -Y，正轮速代表后退(-X)，故线协议轮速进模型观测前需取负；
            # 台架轮子空转时用 --freeze-wheel-obs 把观测轮速钉成 0（只改观测，不改下行目标）
            wheel_obs = np.zeros(2) if args.freeze_wheel_obs else -np.asarray(reader.wheel, dtype=np.float64)
            # base_height_rel：训练侧是实测机身高度（env.py:735 base_pos[2]-support_height），
            # 部署侧默认填命令值会掩盖实际站高偏差；--height-mode fk 用关节角查 FK 表估计。
            height_rel = None
            if args.height_mode == "fk" and fk_table is not None:
                grid_q2, grid_q4, fk_H = fk_table
                fk_val = 0.5 * (
                    fk_height(q_model[0], q_model[1], grid_q2, grid_q4, fk_H)
                    + fk_height(q_model[2], q_model[3], grid_q2, grid_q4, fk_H)
                )
                # FK 表描述的是「轮子贴地」时所需的机身高度，低趴时约 0.144 m
                # （mujoco PD 保持下落定后 base≈0.154 m，底盘离地 19 mm），
                # 与训练侧 base_pos[2]-support_height 同一口径，直接使用。
                height_rel = fk_val
            obs = build_obs(
                spec,
                q_model,
                qd_model,
                wheel_obs,
                reader.gyro,
                reader.quat,
                vx_body,
                est,
                command,
                prev_action,
                height_rel=height_rel,
                history=actor_history,
            )
            action = numpy_actor(spec.weights, obs[None, :])[0]

            if args.probe or settling:
                # 预热期：目标锁在当前角，让腿在重力下沉到稳态、qd 归零，
                # 否则第一拍就是 qd≈-5 rad/s，策略会立刻输出饱和的补偿动作
                wheel_target = np.zeros(2)
                q_target = q_model.copy()
                prev_action = np.zeros(spec.action_dim)
            elif prelifting:
                # 预撑起期：平滑伸腿至 --prelift-q（轮速 0），让底盘先脱离垫块再进策略
                if prelift_start is None:
                    prelift_start = q_model.copy()
                alpha_lift = min(1.0, (elapsed - args.settle) / args.prelift)
                blend = 0.5 - 0.5 * math.cos(math.pi * alpha_lift)
                q_target = prelift_start + (prelift_target - prelift_start) * blend
                q_target = np.clip(q_target, -JOINT_LIMIT, JOINT_LIMIT)
                wheel_target = np.zeros(2)
                prev_action = np.zeros(spec.action_dim)
                if args.prelift_hold and prelift_done and elapsed - hold_last_print >= 0.5:
                    hold_last_print = elapsed
                    wire = np.asarray(reader.q, dtype=np.float64)
                    print(
                        f"[hold] t={elapsed:.2f}s q_model={np.round(q_model, 3).tolist()} "
                        f"err={np.round(q_model - prelift_target, 3).tolist()} "
                        f"wire={np.round(wire, 3).tolist()} "
                        f"qd_max={float(np.max(np.abs(qd_model))):.2f} rad/s"
                    )
            else:
                prev_action = action
                wheel_target, q_target = decode_action(spec, action, q_model)
                # 对齐训练环境 uz05/actuators.py 的执行器侧一阶低通（10 Hz 关节 / 12 Hz 轮速）
                if args.joint_lpf_hz > 0.0:
                    alpha_q = 1.0 - math.exp(-2.0 * math.pi * args.joint_lpf_hz * period)
                    q_base_lp = q_model if prev_target is None else prev_target
                    q_target = q_base_lp + alpha_q * (q_target - q_base_lp)
                if args.wheel_lpf_hz > 0.0:
                    alpha_w = 1.0 - math.exp(-2.0 * math.pi * args.wheel_lpf_hz * period)
                    wheel_target = prev_wheel + alpha_w * (wheel_target - prev_wheel)
                # 每拍限幅，避免"策略要 0.6 rad 阶跃 -> KP 猛拉 -> qd 爆表 -> 策略更猛"
                base = q_model if prev_target is None else prev_target
                q_target = base + np.clip(q_target - base, -args.max_dq, args.max_dq)
                if args.no_wheel:
                    wheel_target = np.zeros(2)
                # 轮速也要限变化率：策略一拍可以把目标从 +4 甩到 -7，
                # 车会被甩一下再反向，形成 vx 的正反馈振荡
                wheel_target = prev_wheel + np.clip(
                    wheel_target - prev_wheel, -args.max_dw, args.max_dw
                )
                wheel_target = np.clip(wheel_target, -wheel_limit, wheel_limit)
                prev_wheel = wheel_target.copy()
                q_target = np.clip(q_target, -JOINT_LIMIT, JOINT_LIMIT)

            prev_target = q_target.copy()

            jt = model_to_wire(
                left_J_chassis_link2=q_target[0],
                left_J_chassis_link4=q_target[1],
                right_J_chassis_link2=q_target[2],
                right_J_chassis_link4=q_target[3],
            )
            frame = build_rx_frame(
                seq,
                True,
                to_frame_order(jt["J0"], jt["J1"], jt["J2"], jt["J3"]),
                # MuJoCo -Y 轮轴正=后退，实车线协议正=前进，下发前取负
                (-float(wheel_target[0]), -float(wheel_target[1])),
            )
            if not args.no_tx:
                ser.write(frame)
            seq += 1

            est.update(reader.quat, vx_body, yaw_from_quat(*reader.quat))
            q_now = q_model

            if csv_writer is not None:
                csv_writer.writerow(
                    [f"{now - t0:.4f}"]
                    + [f"{v:.6f}" for v in obs]
                    + [f"{v:.6f}" for v in action]
                    + [f"{wheel_target[0]:.4f}", f"{wheel_target[1]:.4f}"]
                    + [f"{v:.5f}" for v in q_target]
                    + [reader.frames, reader.bad_crc]
                )

            if seq % max(1, int(args.hz / 5)) == 0:
                tag = (
                    "probe" if args.probe
                    else "settle" if settling
                    else "hold" if (prelifting and prelift_done)
                    else "prelift" if prelifting
                    else "policy"
                )
                print(
                    "seq=%5d %s grav=(%+.2f,%+.2f,%+.2f) vx=%+.3f "
                    "q=%s qd=%s wheel=(%+.2f,%+.2f) | a=%s | q_tgt=%s | w_tgt=%+.2f/%+.2f"
                    % (
                        seq,
                        tag,
                        obs[0], obs[1], obs[2],
                        vx_body,
                        " ".join("%+.3f" % v for v in q_now),
                        " ".join("%+.2f" % v for v in qd_model),
                        reader.wheel[0], reader.wheel[1],
                        " ".join("%+.2f" % v for v in action),
                        " ".join("%+.3f" % v for v in q_target),
                        wheel_target[0], wheel_target[1],
                    )
                )

            if args.watchdog > 0.0 and now - last_good > args.watchdog:
                print(f"上行中断超过 {args.watchdog:.2f} s，发失能帧退出", file=sys.stderr)
                break

            next_tick += period
            sleep = next_tick - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
    except KeyboardInterrupt:
        print("\n中断")
    finally:
        try:
            for _ in range(0 if args.no_tx else 5):
                ser.write(build_rx_frame(seq, False, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0)))
                seq += 1
                time.sleep(0.01)
        except Exception:
            pass
        ser.close()
        if csv_file is not None:
            csv_file.close()
            print(f"CSV 已写入 {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
