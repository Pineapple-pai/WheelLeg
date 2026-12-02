#!/usr/bin/env python3
"""把实车日志对齐到 actor 的 38 维观测，并标注每一块的来源与可信度。

实车日志（``fast_samples.csv``）只有 IMU 角速度、6 个电机的编码器位置/速度/
力矩和主机时间，没有绝对姿态、命令和上一帧动作。这个脚本做三件事：

1. 按 8 ms（125 Hz，策略控制周期）重采样；
2. 尽可能组出 38 维 actor 观测，并把每一块标成
   ``measured``（日志直接给）、``derived``（由日志推算）或 ``missing``（日志没有）；
3. 输出 ``obs.npz`` 与一张逐块统计表，供和仿真同命令 rollout 对比。

注意：``missing`` 的块填 0 只是为了凑齐维度，**不能直接喂策略做验收**。
影子模式里要补齐 command 与 previous_action，并用实车 IMU 提供绝对姿态，
才能把 ``gravity`` / ``base_height_rel`` 从 ``derived`` 提升到 ``measured``。

BoardA 的 real_pc_bridge CSV 自动识别：从原始四元数/gyro 重算 v2，使用因果保持；
输出缺失值为 NaN 的 raw/scaled/obs、逐维 valid、ready 和来源元数据，不运行策略。
基础 38 维仅指当前源码布局；checkpoint 的阶段扩展、滤波和 VecNormalize 必须另行匹配。

用法::

    python scripts/align_observation.py --csv /home/p/文档/fast_samples.csv \\
        --out /tmp/obs_align

    # 可选列（有就自动用）：command_vx,command_vy,command_yaw_rate,
    # command_height,command_jump,previous_action_0..5
"""

from __future__ import annotations

import argparse
import csv
import json
import hashlib
import math
from pathlib import Path

import numpy as np

from uz05.spec import ACTOR_OBS_BLOCKS, OBS_SCALE

# 实车日志的电机列 → actor 观测里的关节顺序（与训练模型一致）。
JOINT_PREFIXES = ("joint_left_ahead", "joint_left_back", "joint_right_ahead", "joint_right_back")
WHEEL_PREFIXES = ("wheel_left", "wheel_right")

# 机身运动学常数（与 models/uz05_20261107_radius060 一致）。
WHEEL_RADIUS_M = 0.060
WHEEL_SEPARATION_M = 0.32


def load_hardware_csv(path: Path) -> dict[str, np.ndarray]:
    """读实车 CSV：23 列编码器/IMU 日志，可带 command/previous_action 扩展列。"""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} 没有数据行")
    if "t_ms" not in fieldnames and not {"host_monotonic", "seq"}.issubset(fieldnames):
        raise ValueError(f"{path} 缺少 t_ms 列；现有列：{fieldnames}")

    columns: dict[str, np.ndarray] = {}
    for name in fieldnames:
        values: list[float] = []
        for row in rows:
            text = (row.get(name) or "").strip()
            if not text:
                values.append(float("nan"))
            else:
                try:
                    values.append(float(text))
                except ValueError:
                    values.append(float("nan"))
        columns[name] = np.asarray(values, dtype=np.float64)
    return columns


def resample_to_control(
    columns: dict[str, np.ndarray], dt: float
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """按 t_ms 线性插值到固定控制网格；时间轴从 0 开始（相对时间）。"""
    raw_t = columns["t_ms"] / 1000.0
    raw_t = raw_t - raw_t[0]
    order = np.argsort(raw_t, kind="stable")
    raw_t = raw_t[order]
    keep = np.concatenate(([True], np.diff(raw_t) > 0))
    raw_t = raw_t[keep]
    if raw_t.size < 2:
        raise ValueError("时间轴不足两个点")

    duration = float(raw_t[-1] - raw_t[0])
    grid = np.arange(0.0, duration + 1e-9, dt)
    out: dict[str, np.ndarray] = {}
    for name, values in columns.items():
        if name == "t_ms":
            continue
        values = values[order][keep]
        finite = np.isfinite(values)
        if finite.sum() < 2:
            out[name] = np.full(grid.shape, np.nan)
            continue
        out[name] = np.interp(grid, raw_t[finite], values[finite])
    return grid, out


def _integrate_attitude(
    roll_rate: np.ndarray, pitch_rate: np.ndarray, yaw_rate: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """小角积分角速度得到 roll/pitch/yaw；初始水平、航向 0。"""
    steps = np.stack([roll_rate, pitch_rate, yaw_rate], axis=1) * dt
    return tuple(np.cumsum(steps, axis=0).T)  # type: ignore[return-value]


def _gravity_body(roll: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    """重力在机体系的投影，与 env.py 的 ``rot.inv().apply([0,0,-1])`` 同构。"""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    return np.stack([sp, -sr * cp, -cr * cp], axis=1)


def _column(columns: dict[str, np.ndarray], *names: str) -> np.ndarray | None:
    for name in names:
        if name in columns:
            return columns[name]
    return None


def build_actor_blocks(
    dt: float, columns: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """组出 ACTOR_OBS_BLOCKS 的原始（未归一化）块，并记录 provenance。"""
    roll_rate = _column(columns, "roll_rate")
    pitch_rate = _column(columns, "pitch_rate")
    yaw_rate = _column(columns, "yaw_rate")
    if roll_rate is None or pitch_rate is None or yaw_rate is None:
        raise ValueError("实车日志缺少 roll_rate / pitch_rate / yaw_rate")
    roll_rate = np.nan_to_num(roll_rate)
    pitch_rate = np.nan_to_num(pitch_rate)
    yaw_rate = np.nan_to_num(yaw_rate)

    roll, pitch, yaw = _integrate_attitude(roll_rate, pitch_rate, yaw_rate, dt)

    joint_pos = []
    joint_vel = []
    for prefix in JOINT_PREFIXES:
        pos = _column(columns, f"{prefix}_pos")
        vel = _column(columns, f"{prefix}_speed")
        if pos is None or vel is None:
            raise ValueError(f"实车日志缺少 {prefix}_pos / {prefix}_speed")
        joint_pos.append(np.nan_to_num(pos))
        joint_vel.append(np.nan_to_num(vel))
    joint_pos_arr = np.stack(joint_pos, axis=1)
    joint_vel_arr = np.stack(joint_vel, axis=1)

    wheel_vel = []
    for prefix in WHEEL_PREFIXES:
        vel = _column(columns, f"{prefix}_speed")
        if vel is None:
            raise ValueError(f"实车日志缺少 {prefix}_speed")
        wheel_vel.append(np.nan_to_num(vel))
    wheel_vel_arr = np.stack(wheel_vel, axis=1)

    # 轮速里程计代理：轮面速度的平均值。不含打滑与腿部运动，tyre→body 有偏差。
    vx_proxy = WHEEL_RADIUS_M * (wheel_vel_arr[:, 0] + wheel_vel_arr[:, 1]) / 2.0
    base_lin_vel = np.stack(
        [vx_proxy, np.zeros_like(vx_proxy), np.zeros_like(vx_proxy)], axis=1
    )

    command = np.zeros((len(roll), 5), dtype=np.float64)
    command_provenance = "missing"
    cmd_cols = [
        _column(columns, "command_vx"),
        _column(columns, "command_vy"),
        _column(columns, "command_yaw_rate"),
        _column(columns, "command_height"),
        _column(columns, "command_jump"),
    ]
    if any(col is not None for col in cmd_cols):
        for index, col in enumerate(cmd_cols):
            if col is not None:
                command[:, index] = np.nan_to_num(col)
        command_provenance = "measured"

    previous_action = np.zeros((len(roll), 6), dtype=np.float64)
    action_cols = [_column(columns, f"previous_action_{i}") for i in range(6)]
    action_provenance = "missing"
    if all(col is not None for col in action_cols):
        for index, col in enumerate(action_cols):
            previous_action[:, index] = np.nan_to_num(col)  # type: ignore[index]
        action_provenance = "measured"

    zeros = np.zeros(len(roll), dtype=np.float64)
    blocks = {
        "gravity": _gravity_body(roll, pitch),
        "base_ang_vel": np.stack([roll_rate, pitch_rate, yaw_rate], axis=1),
        "heading_error_sincos": np.stack([np.sin(-yaw), np.cos(-yaw)], axis=1),
        "base_lin_vel": base_lin_vel,
        "base_height_rel": zeros.reshape(-1, 1),
        "base_pos_rel": np.stack(
            [
                np.cumsum(vx_proxy) * dt - np.cumsum(vx_proxy)[0] * dt,
                zeros,
            ],
            axis=1,
        ),
        "terrain_preview": np.zeros((len(roll), 3), dtype=np.float64),
        "leg_joint_pos": np.arctan2(np.sin(joint_pos_arr), np.cos(joint_pos_arr)),
        "leg_joint_vel": joint_vel_arr,
        "wheel_joint_vel": wheel_vel_arr,
        "command": command,
        "previous_action": previous_action,
    }
    provenance = {
        "gravity": "derived",
        "base_ang_vel": "measured",
        "heading_error_sincos": "derived",
        "base_lin_vel": "derived",
        "base_height_rel": "missing",
        "base_pos_rel": "derived",
        "terrain_preview": "missing",
        "leg_joint_pos": "measured",
        "leg_joint_vel": "measured",
        "wheel_joint_vel": "measured",
        "command": command_provenance,
        "previous_action": action_provenance,
    }
    return blocks, provenance


def _scale_for(name: str) -> np.ndarray:
    value = OBS_SCALE[name]
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.float64)
    return np.asarray([float(value)], dtype=np.float64)


def assemble(blocks: dict[str, np.ndarray]) -> np.ndarray:
    """按 ACTOR_OBS_BLOCKS 顺序拼接并应用 OBS_SCALE（与训练一致）。"""
    parts = []
    for name, width in ACTOR_OBS_BLOCKS:
        part = np.asarray(blocks[name], dtype=np.float64)
        if part.shape[1] != width:
            raise ValueError(f"{name} 宽度 {part.shape[1]} != {width}")
        scale = _scale_for(name)
        parts.append(part * scale)
    return np.concatenate(parts, axis=1)


def provenance_table(obs: np.ndarray, provenance: dict[str, str]) -> str:
    lines = ["block\twidth\tprovenance\tmean\tstd\tfinite"]
    offset = 0
    for name, width in ACTOR_OBS_BLOCKS:
        chunk = obs[:, offset : offset + width]
        offset += width
        finite = np.isfinite(chunk).mean()
        lines.append(
            f"{name}\t{width}\t{provenance[name]}\t"
            f"{np.nanmean(chunk):+.4f}\t{np.nanstd(chunk):.4f}\t{finite:.2f}"
        )
    return "\n".join(lines)


def board_a_observations(columns: dict[str, np.ndarray], dt: float = 0.008,
                         max_age: float = 0.030, clip: float = 100.0) -> dict:
    """Offline diagnostic actor frame; NaN/mask forbid treating unknowns as zero sensors.

    Uses causal last-sample hold from PC arrival times, never interpolates rotations,
    sequence numbers or flags. No policy, serial port, noise or action path exists here.
    """
    from real_pc_bridge import body_attitude, body_vector
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(max_age) or max_age <= 0:
        raise ValueError("dt/max_age must be positive and finite")
    if not math.isfinite(clip) or clip <= 0:
        raise ValueError("clip must be positive and finite")
    required = ("host_monotonic", "seq", "status", "quat_x", "quat_y", "quat_z", "quat_w",
                "gyro_x", "gyro_y", "gyro_z", "base_vx", "q0", "q1", "q2", "q3",
                "qd0", "qd1", "qd2", "qd3", "wheel_left", "wheel_right")
    if any(name not in columns for name in required):
        raise ValueError("BoardA CSV lacks required raw fields")
    t = np.asarray(columns["host_monotonic"], dtype=float)
    if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError("BoardA requires at least two monotonic finite arrival times")
    t = t - t[0]
    if not np.isfinite(columns["seq"]).all() or not np.isfinite(columns["status"]).all():
        raise ValueError("nonfinite sequence/status")
    seq = columns["seq"].astype(np.int64)
    status = columns["status"].astype(np.int64)
    delta = np.diff(seq) % 65536
    segments = np.r_[0, np.cumsum(delta != 1)]
    grid = np.arange(0., t[-1] + 1e-9, dt)
    source = np.searchsorted(t, grid, side="right") - 1
    age = grid - t[source]
    arrival_ok = age <= max_age
    imu_ok = (status & 2) != 0
    q = np.column_stack([columns[n] for n in ("quat_x", "quat_y", "quat_z", "quat_w")])
    poses = [body_attitude(tuple(v)) for v in q]
    imu_ok &= np.array([v is not None and v.unit_ok for v in poses])
    gravity = np.array([v.gravity if v is not None else (np.nan,)*3 for v in poses])
    yaw = np.array([math.radians(v.yaw) if v is not None else np.nan for v in poses])
    gyro = np.array([body_vector(tuple(v)) for v in np.column_stack(
        [columns[n] for n in ("gyro_x", "gyro_y", "gyro_z")])])
    # Diagnostic zero-command reference: first valid heading of each contiguous segment.
    heading = np.full((len(t), 2), np.nan)
    for segment in np.unique(segments):
        ids = np.flatnonzero((segments == segment) & imu_ok)
        if ids.size:
            error = yaw[ids] - yaw[ids[0]]  # same sign as env._heading_error
            heading[ids] = np.c_[np.sin(error), np.cos(error)]
    blocks = {name: np.full((len(grid), width), np.nan) for name, width in ACTOR_OBS_BLOCKS}
    for name, values in (("gravity", gravity), ("base_ang_vel", gyro),
                         ("heading_error_sincos", heading)):
        values = values[source].copy()
        values[~(arrival_ok & imu_ok[source])] = np.nan
        blocks[name] = values
    vx = columns["base_vx"][source].copy()
    vx[~(arrival_ok & ((status[source] & 1) != 0))] = np.nan
    blocks["base_lin_vel"][:, 0] = vx
    # No assumed lateral/vertical velocity, height, terrain, motor-to-model mapping,
    # command or previous policy action. Raw telemetry is retained separately below.
    provenance = {name: "missing" for name, _ in ACTOR_OBS_BLOCKS}
    provenance.update(gravity="IMU v2 derived", base_ang_vel="IMU v2 measured",
                      heading_error_sincos="derived segment-start reference; zero-command diagnostic",
                      base_lin_vel="partial: vx estimate only; magnitude uncalibrated",
                      leg_joint_pos="unmapped: motor/model joint order and zero contract pending",
                      leg_joint_vel="unmapped: motor/model joint contract pending",
                      wheel_joint_vel="unmapped: model wheel-axis signs pending")
    raw = np.concatenate([blocks[name] for name, _ in ACTOR_OBS_BLOCKS], axis=1)
    scaled = assemble(blocks)
    actor = np.clip(scaled, -clip, clip).astype(np.float32)
    valid = np.isfinite(actor)
    return dict(t_s=grid, source_index=source, arrival_age_s=age,
                segment_id=segments[source], raw=raw, scaled=scaled, obs=actor, valid=valid,
                ready=np.all(valid, axis=1), provenance=provenance,
                wire_q=np.column_stack([columns[f"q{i}"] for i in range(4)])[source],
                wire_qd=np.column_stack([columns[f"qd{i}"] for i in range(4)])[source],
                wire_wheel=np.c_[columns["wheel_left"], columns["wheel_right"]][source])


def bind_checkpoint(result: dict, metadata: dict, checkpoint: Path) -> None:
    """Bind diagnostics to a local candidate contract; never load a policy/network."""
    import pickle
    import zipfile
    prefix = checkpoint.expanduser()
    if prefix.is_dir():
        prefix = prefix / "checkpoint"
    if prefix.suffix == ".zip":
        prefix = prefix.with_suffix("")
    paths = {name: Path(str(prefix)+suffix) for name, suffix in
             (("weights", ".zip"), ("contract", "_contract.json"),
              ("vecnormalize", "_vecnormalize.pkl"))}
    contract = json.loads(paths["contract"].read_text())
    if not math.isclose(metadata["dt"], contract["actuator_config"]["control_dt_s"]):
        raise ValueError("checkpoint control period differs from offline dt")
    if not math.isclose(metadata["clip"], contract["environment_config"]["observation_noise"]["clip_observations"]):
        raise ValueError("checkpoint encoder clipping differs from offline clipping")
    blocks = contract["actor_blocks"]
    base_layout = metadata["layout"]
    if len(blocks) < len(base_layout):
        raise ValueError("checkpoint actor layout is shorter than base interface")
    for base, target in zip(base_layout, blocks):
        if (base["name"] != target["name"] or base["stop"]-base["start"] != target["width"]
                or not np.array_equal(np.asarray(base["scale"]), np.asarray(target["scale"]))):
            raise ValueError("checkpoint base actor layout/scales differ")
    dim = sum(b["width"] for b in blocks)
    if dim != contract["actor_observation_shape"]:
        raise ValueError("checkpoint actor shape mismatch")
    with zipfile.ZipFile(paths["weights"]) as archive:
        stored = json.loads(archive.read("data"))
    if stored["observation_space"]["_shape"] != [contract["observation_shape"]]:
        raise ValueError("checkpoint weights/contract observation shape mismatch")
    # Trusted local training artifact. No env attachment or normalization update.
    with paths["vecnormalize"].open("rb") as stream:
        normalizer = vars(pickle.load(stream))
    if normalizer.get("norm_obs") is not False:
        raise ValueError("observation normalization enabled: dedicated RMS alignment required")
    extra = dim-result["obs"].shape[1]
    for name in ("raw", "scaled", "obs"):
        result[name] = np.c_[result[name], np.full((len(result[name]), extra), np.nan)].astype(result[name].dtype)
    result["valid"] = np.isfinite(result["obs"])
    result["ready"] = result["valid"].all(axis=1)
    offset = base_layout[-1]["stop"]
    for block in blocks[len(base_layout):]:
        base_layout.append(dict(name=block["name"], start=offset, stop=offset+block["width"],
                                scale=block["scale"], provenance="missing: stage reference state machine"))
        offset += block["width"]
    metadata.update(interface=contract["contract_version"], stage=contract["stage"],
                    actor_dim=dim, full_training_obs_dim=contract["observation_shape"],
                    observation_reference=contract["observation_reference"],
                    heading_diagnostic_only=True,
                    checkpoint={name: dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                                for name, path in paths.items()},
                    vecnormalize=dict(norm_obs=False, norm_reward=normalizer.get("norm_reward"),
                                      observation_transform="identity; no RMS statistics applied"),
                    stage_config=contract["stage_config"],
                    reference_warning="actual heading/reference state machine not reconstructed",
                    preprocessing="OBS_SCALE + encoder clip only; checkpoint norm_obs=False; no noise/filter/inference")
    for block in base_layout:
        result_provenance = block["provenance"]
        metadata.setdefault("block_provenance", {})[block["name"]] = result_provenance


def export_board_a(args, columns) -> int:
    result = board_a_observations(columns, args.dt, args.max_age, args.clip)
    provenance = result.pop("provenance")
    layout, offset = [], 0
    for name, width in ACTOR_OBS_BLOCKS:
        layout.append(dict(name=name, start=offset, stop=offset+width, scale=OBS_SCALE[name],
                           provenance=provenance[name]))
        offset += width
    metadata = dict(source=str(args.csv.resolve()), source_sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest(),
                    interface="current source ACTOR_OBS_BLOCKS; checkpoint not selected",
                    code_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                 for name in ("align_observation.py", "real_pc_bridge.py", "uz05/spec.py", "uz05/observations.py")},
                    conversion="body_sensor_zminus90_v2", dt=args.dt, max_age=args.max_age,
                    clip=args.clip, resampling="causal hold by PC arrival; not sensor timestamps",
                    stage="zero-command segment-start heading diagnostic only",
                    preprocessing="OBS_SCALE then clip; no injected noise, lowpass, VecNormalize or inference",
                    layout=layout, policy_ready=False)
    if args.checkpoint:
        bind_checkpoint(result, metadata, args.checkpoint)
        provenance.update(metadata["block_provenance"])
        offset = result["obs"].shape[1]
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "obs.npz", **result,
                        provenance=np.asarray(json.dumps(provenance, ensure_ascii=False)),
                        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)))
    lines = ["block\tindices\tsource\tvalid_fraction"]
    for block in layout:
        fraction = result["valid"][:, block["start"]:block["stop"]].mean()
        lines.append(f"{block['name']}\t{block['start']}:{block['stop']}\t{block['provenance']}\t{fraction:.3f}")
    table = "\n".join(lines)
    (args.out / "provenance.tsv").write_text(table + "\n")
    print(f"BoardA rows={len(result['obs'])} actor_dim={offset} dt={args.dt:g}s")
    print(table)
    print(f"complete frames={result['ready'].sum()} ; policy_ready=False ; no inference or transmission")
    print("NaN denotes missing/unverified data. Raw motor telemetry is saved as wire_q/wire_qd/wire_wheel.")
    print(f"Saved {args.out / 'obs.npz'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="实车日志 → 38 维 actor 观测")
    parser.add_argument("--csv", type=Path, required=True, help="实车日志 CSV")
    parser.add_argument("--dt", type=float, default=0.008, help="控制周期，默认 8 ms")
    parser.add_argument("--out", type=Path, default=Path("/tmp/obs_align"))
    parser.add_argument("--checkpoint", type=Path, help="BoardA待定候选前缀，核对契约并扩展诊断布局；不推理")
    parser.add_argument("--max-age", type=float, default=0.030, help="BoardA PC到达样本最大保持秒数")
    parser.add_argument("--clip", type=float, default=100., help="BoardA基础接口裁剪；不包含VecNormalize")
    args = parser.parse_args(argv)

    columns = load_hardware_csv(args.csv)
    if "host_monotonic" in columns and "seq" in columns:
        return export_board_a(args, columns)
    grid, resampled = resample_to_control(columns, args.dt)
    blocks, provenance = build_actor_blocks(args.dt, resampled)
    obs = assemble(blocks)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "obs.npz",
        t_s=grid,
        obs=obs,
        provenance=np.asarray(json.dumps(provenance, ensure_ascii=False)),
    )
    table = provenance_table(obs, provenance)
    (args.out / "provenance.tsv").write_text(table + "\n")
    print(f"rows={obs.shape[0]} dt={args.dt:.3f}s dim={obs.shape[1]}")
    print(table)
    missing = [name for name, tag in provenance.items() if tag == "missing"]
    if missing:
        print(f"missing: {', '.join(missing)}（填 0 仅凑维度，不能用于策略验收）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
