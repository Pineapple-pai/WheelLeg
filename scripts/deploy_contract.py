#!/usr/bin/env python3
"""契约驱动的部署编排：观测怎么拼、动作怎么解释，全部读 checkpoint 契约。

``real_deploy.py`` 负责“从串口拿数、按节拍发指令”，本模块负责“数怎么排成
观测、动作怎么变成目标”。两边用同一份 ``checkpoint_contract.json``，
换 checkpoint 不需要改代码，也不会再出现硬编码 44 维错位的风险。

契约来源的优先级：

1. 同目录的 ``policy_numpy.json``（导出时已把 ``actor_blocks`` 抄进去）；
2. ``policy_numpy.json`` 里 ``contract`` 字段指向的 ``checkpoint_contract.json``；
3. zip 同目录的 ``checkpoint_contract.json``。

典型用法::

    from deploy_contract import load_spec, assemble, decode_action

    spec = load_spec("checkpoints/joint_standup160_s0_20261116_131318")
    obs = assemble(spec, blocks)          # blocks: {块名: 未缩放的 raw 值}
    wheel_target, q_target = decode_action(spec, action, q_model)
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# 导出 numpy 权重需要 torch；系统 python 通常没有，训练环境里有。
DEFAULT_EXPORT_PYTHONS = (
    (os.environ.get("DEPLOY_EXPORT_PYTHON") or "").strip(),
    "conda run -n wheelleg-train python",
)

# 部署侧只能提供这些块；契约里出现别的块说明这份策略不是给实机准备的。
DEPLOYABLE_BLOCKS = frozenset({
    "gravity",
    "base_ang_vel",
    "heading_error_sincos",
    "base_lin_vel",
    "base_height_rel",
    "base_pos_rel",
    "terrain_preview",
    "leg_joint_pos",
    "leg_joint_vel",
    "wheel_joint_vel",
    "command",
    "previous_action",
    "coordination_reference",
})


class ContractError(RuntimeError):
    """契约缺失或自相矛盾时抛出，调用方应直接停机上电检查。"""


@dataclass(frozen=True)
class Block:
    name: str
    start: int
    width: int
    scale: np.ndarray  # float64[width]


@dataclass(frozen=True)
class PolicySpec:
    weights: dict
    meta: dict
    contract: dict
    blocks: tuple[Block, ...]
    dim: int
    action_dim: int
    action_blocks: tuple[dict, ...]
    clip: float
    source: Path
    frame_dim: int
    actor_history_frames: int

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(b.name for b in self.blocks)

    def missing_blocks(self) -> tuple[str, ...]:
        return tuple(n for n in self.names if n not in DEPLOYABLE_BLOCKS)

    def offsets(self) -> dict[str, slice]:
        return {b.name: slice(b.start, b.start + b.width) for b in self.blocks}

    def action_scale(self, name: str) -> float | None:
        """某动作块的目标尺度（wheel_velocity_left_right 等）。"""
        for item in self.action_blocks:
            if item.get("name") == name:
                return float(item.get("scale", 1.0))
        return None

    @property
    def wheel_scale(self) -> float:
        scale = self.action_scale("wheel_velocity_left_right")
        if scale is None:
            raise ContractError("契约没有 wheel_velocity_left_right 动作块")
        return scale

    @property
    def joint_scale(self) -> float:
        scale = self.action_scale("joint_circular_position")
        if scale is None:
            raise ContractError("契约没有 joint_circular_position 动作块")
        return scale

    def summary(self) -> str:
        layers = [
            str(int(self.weights[f"w{i}"].shape[0]))
            for i in range(int(np.asarray(self.weights["num_layers"]).reshape(-1)[0]))
        ]
        stages = " -> ".join(layers)
        return (
            f"{self.source.name}: obs {self.dim} ("
            + " + ".join(f"{b.name}:{b.width}" for b in self.blocks)
            + f") -> {stages} -> act {self.action_dim}, clip {self.clip:g}"
        )


# --------------------------------------------------------------------------- #
# 路径解析与自动导出
# --------------------------------------------------------------------------- #

def _as_zip(path: Path) -> Path:
    """把路径解析成唯一的 checkpoint zip。

    目录里优先 ``checkpoint.zip``（训练脚本收尾时写的最终权重）；
    没有它时，只有一个 zip 就直接用，有多个则要求显式指定。
    """
    p = path.expanduser()
    if p.is_dir():
        direct = p / "checkpoint.zip"
        if direct.is_file():
            return direct
        zips = sorted(p.glob("*.zip"))
        if len(zips) == 1:
            return zips[0]
        if not zips:
            raise FileNotFoundError(f"目录里没有 checkpoint zip: {p}")
        raise FileNotFoundError(
            f"目录 {p} 里有多个 checkpoint，请显式指定其中一个：\n  "
            + "\n  ".join(str(z) for z in zips)
        )
    if p.suffix != ".zip":
        p = p.with_suffix(".zip")
    if not p.is_file():
        raise FileNotFoundError(f"找不到 checkpoint: {p}")
    return p


def _export_out(zip_path: Path) -> Path:
    """导出目标名：标准的 ``checkpoint.zip`` 用约定名，其余带上前缀避免互相覆盖。"""
    if zip_path.stem == "checkpoint":
        return zip_path.with_name("policy_numpy.npz")
    return zip_path.with_name(f"{zip_path.stem}_policy_numpy.npz")


def _run_export(zip_path: Path, python_cmd: str | None) -> Path:
    """调用 export_policy_numpy.py 生成 npz；按顺序尝试可用的解释器。"""
    out_path = _export_out(zip_path)
    candidates = [python_cmd] if python_cmd else list(DEFAULT_EXPORT_PYTHONS)
    errors: list[str] = []
    for candidate in candidates:
        if not candidate:
            continue
        cmd = shlex.split(candidate) + [
            str(HERE / "export_policy_numpy.py"),
            "--checkpoint",
            str(zip_path),
            "--out",
            str(out_path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{candidate}: {exc}")
            continue
        if proc.returncode == 0 and out_path.is_file():
            return out_path
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        errors.append(f"{candidate}: {tail[-1] if tail else 'exit %d' % proc.returncode}")
    raise ContractError(
        "无法把 checkpoint 导出成 numpy 权重。先手动执行：\n"
        f"  conda run --no-capture-output -n wheelleg-train python "
        f"{HERE / 'export_policy_numpy.py'} --checkpoint {zip_path} --out {out_path}\n"
        "尝试记录：\n  " + "\n  ".join(errors)
    )


def _locate_weights(
    path: str | Path,
    export_python: str | None,
    force_export: bool = False,
) -> tuple[Path, Path]:
    """返回 (npz, meta.json)；必要时自动导出。

    目录里的 ``policy_numpy.npz`` 是“已导出的最终策略”，优先直接用；
    只有它缺失、或被 ``force_export`` 要求时，才从 zip 重新导出。
    """
    raw = Path(str(path)).expanduser()
    if raw.suffix == ".npz":
        if not raw.is_file():
            raise FileNotFoundError(f"找不到权重文件: {raw}")
        meta = raw.with_suffix(".json")
        if not meta.is_file():
            raise FileNotFoundError(f"权重缺少同名元数据: {meta}")
        return raw, meta
    if raw.suffix not in ("", ".zip"):
        raise FileNotFoundError(f"不认识的策略路径: {raw}")

    if raw.is_dir() and not force_export:
        npz = raw / "policy_numpy.npz"
        meta = raw / "policy_numpy.json"
        if npz.is_file() and meta.is_file():
            return npz, meta

    zip_path = _as_zip(raw)
    npz = _export_out(zip_path)
    meta = npz.with_suffix(".json")
    if npz.is_file() and meta.is_file() and not force_export:
        if zip_path.stat().st_mtime <= npz.stat().st_mtime:
            return npz, meta
        print(f"[deploy] {zip_path.name} 比 {npz.name} 新，重新导出", file=sys.stderr)
    npz = _run_export(zip_path, export_python)
    return npz, npz.with_suffix(".json")


# --------------------------------------------------------------------------- #
# 契约解析
# --------------------------------------------------------------------------- #

def _scalar_or_vector(value, width: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(width, float(arr[0]), dtype=np.float64)
    if arr.size != width:
        raise ContractError(f"缩放维度 {arr.size} 与块宽 {width} 不一致")
    return arr


def _block_defs(meta: dict, contract: dict, weights: dict) -> tuple[tuple[Block, ...], float, tuple[dict, ...], int, int]:
    blocks = meta.get("actor_blocks") or contract.get("actor_blocks")
    if not blocks:
        raise ContractError("元数据与契约里都没有 actor_blocks")

    # 逐维缩放表优先，块里的标量 scale 兜底
    scale_table = contract.get("observation_scale") or meta.get("observation_scale") or {}

    out: list[Block] = []
    cursor = 0
    for item in blocks:
        name = str(item["name"])
        width = int(item["width"])
        if name in scale_table:
            scale = _scalar_or_vector(scale_table[name], width)
        else:
            scale = _scalar_or_vector(item.get("scale", 1.0), width)
        out.append(Block(name=name, start=cursor, width=width, scale=scale))
        cursor += width

    actor_dim = int(meta.get("actor_dim", contract.get("actor_observation_shape", cursor)))
    frame_dim = int(meta.get("actor_frame_shape", contract.get("actor_frame_shape", cursor)))
    if cursor != frame_dim:
        raise ContractError(f"actor_blocks 合计 {cursor} 维，与 actor_frame_shape {frame_dim} 不一致")
    history_frames = int(meta.get("actor_history_frames", contract.get("actor_history_frames", 1)))
    if history_frames < 1 or frame_dim * history_frames != actor_dim:
        raise ContractError(f"actor history contract mismatch: {frame_dim} x {history_frames} != {actor_dim}")
    if weights.get("w0") is not None and int(weights["w0"].shape[1]) != actor_dim:
        raise ContractError(
            f"权重输入维度 {weights['w0'].shape[1]} 与契约 actor_dim {actor_dim} 不一致"
        )

    clip_raw = (
        contract.get("environment_config", {})
        .get("observation_noise", {})
        .get("clip_observations", 0.0)
    )
    clip = float(clip_raw or 0.0)
    action_blocks = tuple(contract.get("action_blocks") or ())
    return tuple(out), clip, action_blocks, frame_dim, history_frames


def load_spec(
    path: str | Path,
    export_python: str | None = None,
    force_export: bool = False,
) -> PolicySpec:
    npz_path, meta_path = _locate_weights(path, export_python, force_export)
    weights = dict(np.load(npz_path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    contract: dict = {}
    contract_path = meta.get("contract")
    candidates = []
    if contract_path:
        candidates.append(Path(contract_path))
        candidates.append(npz_path.parent / Path(contract_path).name)
    candidates.append(npz_path.parent / "checkpoint_contract.json")
    for candidate in candidates:
        if candidate.is_file():
            contract = json.loads(candidate.read_text(encoding="utf-8"))
            break
    if not contract:
        raise ContractError(f"找不到与 {npz_path} 配套的 checkpoint_contract.json")

    blocks, clip, action_blocks, frame_dim, history_frames = _block_defs(meta, contract, weights)
    action_dim = int(meta.get("action_dim", contract.get("action_shape", 0)))
    return PolicySpec(
        weights=weights,
        meta=meta,
        contract=contract,
        blocks=blocks,
        dim=int(meta.get("actor_dim", sum(b.width for b in blocks))),
        action_dim=action_dim,
        action_blocks=action_blocks,
        clip=clip,
        source=npz_path,
        frame_dim=frame_dim,
        actor_history_frames=history_frames,
    )


# --------------------------------------------------------------------------- #
# 观测 / 动作
# --------------------------------------------------------------------------- #

def assemble(spec: PolicySpec, values: dict[str, np.ndarray]) -> np.ndarray:
    """按契约顺序把未缩放的块拼成 actor 观测。

    ``values`` 的键必须覆盖所有块；缺块直接报错，绝不静默填 0，
    因为静默填 0 会让策略在“观测是假的”情况下照常输出动作。
    """
    missing = [b.name for b in spec.blocks if b.name not in values]
    if missing:
        raise ContractError(
            "部署侧缺少契约要求的观测块: " + ", ".join(missing)
            + "\n可用块: " + ", ".join(sorted(values))
        )

    obs = np.zeros(spec.frame_dim, dtype=np.float64)
    for block in spec.blocks:
        raw = np.asarray(values[block.name], dtype=np.float64).reshape(-1)
        if raw.size != block.width:
            raise ContractError(
                f"块 {block.name} 宽度 {raw.size} 与契约 {block.width} 不一致"
            )
        if not np.all(np.isfinite(raw)):
            raise ContractError(f"块 {block.name} 含 NaN/Inf，拒绝推理")
        obs[block.start:block.start + block.width] = raw * block.scale

    if spec.clip > 0.0:
        np.clip(obs, -spec.clip, spec.clip, out=obs)
    return obs.astype(np.float32)


def decode_action(spec: PolicySpec, action: np.ndarray, q_model: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """动作 -> (轮速目标 rad/s, 关节目标模型角)。

    与 ``scripts/uz05/actuators.py`` 的联合模式一致：轮速先 clip 到 ±1 再乘
    速度尺度；关节是圆周绝对位置，提升到离当前角最近的一圈。
    """
    act = np.asarray(action, dtype=np.float64).reshape(-1)
    if act.size != spec.action_dim:
        raise ContractError(f"动作维度 {act.size} 与契约 {spec.action_dim} 不一致")

    wheel_scale = spec.wheel_scale
    joint_scale = spec.joint_scale

    wheel = np.clip(act[:2], -1.0, 1.0) * wheel_scale
    angle = act[2:6] * joint_scale
    q = np.asarray(q_model, dtype=np.float64).reshape(-1)
    if q.size != 4:
        raise ContractError(f"关节状态应为 4 维，实际 {q.size}")
    delta = np.arctan2(np.sin(angle - q), np.cos(angle - q))
    return wheel, q + delta
