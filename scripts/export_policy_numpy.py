"""把训练好的 PPO actor 导出成 numpy 权重，供上位机（笔记本）部署使用。

只导出 actor：critic 与 privileged 观测在实机上不存在。确定性推理就是

    latent = tanh(policy_net(obs38))
    action = tanh(action_net(latent))

几点前提，都在导出时写进 json，部署端照着填：

* 观测**不做归一化**。训练时 ``VecNormalize(norm_obs=False)``，只归一化奖励；
  38 维观测的缩放已经由 ``ObservationEncoder`` 按 ``OBS_SCALE`` 做完，
  部署端按 ``ACTOR_OBS_BLOCKS`` 的顺序和单位拼好即可。
* 动作是 6 维：前 2 维 **轮关节速度目标**（× ``wheel_velocity_scale_rad_s``），
  后 4 维 **关节圆周绝对位置目标**（× π），必须像
  ``scripts/uz05/actuators.py:130-133`` 那样提升到离当前角度最近的一圈。
* 关节顺序固定为 ``left_J1, left_J2, right_J1, right_J2``
  （``scripts/uz05/model.py:16-21`` 的 ``HIP_JOINTS``）。

用法::

    conda run --no-capture-output -n wheelleg-train python scripts/export_policy_numpy.py \
        --checkpoint checkpoints/phased_motion_refine_20261115_113143_165813/checkpoint \
        --out checkpoints/phased_motion_refine_20261115_113143_165813/policy_numpy.npz

导出后会跑一次自检：随机观测下 numpy 前向与 torch 前向的 tanh 动作误差必须
小于 ``--tolerance``，否则脚本以非零码退出。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# checkpoint 里 pickle 了 uz05.* 的类，不把 scripts/ 放进 sys.path 会反序列化失败。
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

# 与训练侧保持一致的常量，导出时再核对一次，避免文档和代码分叉。
JOINT_ACTION_SCALE = float(np.pi)
HIP_JOINT_ORDER = (
    "left_J_chassis_link2",
    "left_J_chassis_link4",
    "right_J_chassis_link2",
    "right_J_chassis_link4",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True,
                        help="checkpoint 目录、.zip，或去掉后缀的前缀")
    parser.add_argument("--out", default="",
                        help="输出 .npz 路径；默认放在 checkpoint 同目录")
    parser.add_argument("--tolerance", type=float, default=1e-4,
                        help="numpy 与 torch 前向的允许误差")
    parser.add_argument("--samples", type=int, default=64,
                        help="自检用的随机观测条数")
    return parser.parse_args()


def checkpoint_zip(path: str) -> Path:
    """接受目录 / .zip / 无后缀前缀三种写法，统一成 .zip。"""
    p = Path(path).expanduser()
    if p.is_dir():
        p = p / "checkpoint"
    if p.suffix != ".zip":
        p = p.with_suffix(".zip") if p.suffix else p.with_suffix(".zip")
    if not p.is_file():
        raise FileNotFoundError(f"找不到 checkpoint: {p}")
    return p


def load_model(zip_path: Path):
    from stable_baselines3 import PPO

    return PPO.load(str(zip_path), device="cpu")


def detect_activation(model) -> tuple[str, float]:
    """从 policy_net 里认出隐层激活；部署端必须用同一个。"""
    import torch.nn as nn

    for module in model.policy.mlp_extractor.policy_net:
        if isinstance(module, nn.ELU):
            return "elu", float(module.alpha)
        if isinstance(module, nn.ReLU):
            return "relu", 0.0
        if isinstance(module, nn.Tanh):
            return "tanh", 0.0
        if isinstance(module, nn.LeakyReLU):
            return "leaky_relu", float(module.negative_slope)
    raise ValueError("actor 网络里没有可识别的激活函数")


def extract_actor(model) -> dict[str, np.ndarray]:
    """按顺序取出 actor 的所有 Linear 层（policy_net + action_net）。"""
    import torch

    policy = model.policy
    layers: list[torch.nn.Linear] = [
        module for module in policy.mlp_extractor.policy_net
        if isinstance(module, torch.nn.Linear)
    ]
    layers.append(policy.action_net)
    name, alpha = detect_activation(model)
    out: dict[str, np.ndarray] = {
        "actor_dim": np.array([int(policy.mlp_extractor.actor_dim)], dtype=np.int32),
        "num_layers": np.array([len(layers)], dtype=np.int32),
        "activation_id": np.array([{"elu": 0, "relu": 1, "tanh": 2, "leaky_relu": 3}[name]],
                                  dtype=np.int32),
        "activation_alpha": np.array([alpha], dtype=np.float32),
        "log_std": policy.log_std.detach().cpu().numpy().astype(np.float32),
    }
    for index, layer in enumerate(layers):
        out[f"w{index}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        out[f"b{index}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    return out


def activate(x: np.ndarray, activation_id: int, alpha: float) -> np.ndarray:
    """与训练侧一致的隐层激活（部署固件照抄这个 switch 即可）。"""
    if activation_id == 0:      # ELU
        return np.where(x > 0.0, x, alpha * np.expm1(np.minimum(x, 0.0)))
    if activation_id == 1:      # ReLU
        return np.maximum(x, 0.0)
    if activation_id == 2:      # Tanh
        return np.tanh(x)
    if activation_id == 3:      # LeakyReLU
        return np.where(x > 0.0, x, alpha * x)
    raise ValueError(f"未知 activation_id={activation_id}")


def numpy_actor(weights: dict[str, np.ndarray], obs: np.ndarray) -> np.ndarray:
    """确定性推理：隐层激活 → 末层 tanh 压缩到 ±1，返回 (N, 6)。"""
    x = np.asarray(obs, dtype=np.float32)
    count = int(weights["num_layers"][0])
    activation_id = int(weights["activation_id"][0])
    alpha = float(weights["activation_alpha"][0])
    for index in range(count):
        x = x @ weights[f"w{index}"].T + weights[f"b{index}"]
        if index < count - 1:
            x = activate(x, activation_id, alpha)
    return np.tanh(x)


def torch_action(model, obs: np.ndarray):
    import torch

    with torch.no_grad():
        tensor = torch.as_tensor(obs, dtype=torch.float32)
        latent = model.policy.mlp_extractor.forward_actor(tensor)
        mean = model.policy.action_net(latent)
        return torch.tanh(mean).cpu().numpy()


def stage_meta(zip_path: Path) -> dict:
    """从 checkpoint_contract.json 里摘部署需要的字段，缺失就留空。"""
    contract_path = zip_path.with_name("checkpoint_contract.json")
    meta: dict = {"contract": str(contract_path) if contract_path.is_file() else ""}
    if not contract_path.is_file():
        return meta
    contract = json.loads(contract_path.read_text())
    stage = contract.get("stage", {})
    for key in ("name", "control_dt", "wheel_velocity_scale_rad_s",
                "vx_range", "yaw_range", "base_height_range", "episode_steps"):
        if key in stage:
            meta[key] = stage[key]
    for key in ("actor_blocks", "actor_observation_shape", "actor_frame_shape",
                "actor_history_frames", "observation_shape"):
        if key in contract:
            meta[key] = contract[key]
    return meta


def main() -> int:
    args = parse_args()
    zip_path = checkpoint_zip(args.checkpoint)
    out_path = Path(args.out).expanduser() if args.out else zip_path.with_name("policy_numpy.npz")

    model = load_model(zip_path)
    weights = extract_actor(model)
    np.savez_compressed(out_path, **weights)

    # 自检：随机观测下 numpy 与 torch 的 tanh 动作必须一致。
    actor_dim = int(weights["actor_dim"][0])
    rng = np.random.default_rng(7)
    obs = rng.normal(0.0, 0.5, size=(args.samples, actor_dim)).astype(np.float32)
    got = numpy_actor(weights, obs)
    ref = torch_action(model, obs)
    error = float(np.max(np.abs(got - ref)))
    ok = error <= args.tolerance

    meta = stage_meta(zip_path)
    meta.update({
        "checkpoint": str(zip_path),
        "npz": str(out_path),
        "actor_dim": actor_dim,
        "action_dim": int(weights["w%d" % (int(weights["num_layers"][0]) - 1)].shape[0]),
        "joint_action_scale_rad": JOINT_ACTION_SCALE,
        "hip_joint_order": list(HIP_JOINT_ORDER),
        "activation": {0: "elu", 1: "relu", 2: "tanh", 3: "leaky_relu"}[
            int(weights["activation_id"][0])],
        "activation_alpha": float(weights["activation_alpha"][0]),
        "inference": "tanh(action_net(act(policy_net(obs))))",
        "selfcheck_max_abs_error": error,
    })
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")

    print(f"exported: {out_path} ({out_path.stat().st_size/1024:.1f} KiB)")
    print(f"meta:     {meta_path}")
    print(f"actor:    {actor_dim} -> " + " -> ".join(
        str(int(weights[f'w{i}'].shape[0])) for i in range(int(weights["num_layers"][0]))
    ))
    print(f"selfcheck max|numpy-torch| = {error:.2e} (tolerance {args.tolerance:.0e})")
    if not ok:
        print("FAILED: numpy 前向与 torch 不一致，检查激活函数/层顺序")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
