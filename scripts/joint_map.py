"""固件遥测关节角 (J) 与 MuJoCo 关节角之间的映射。

约定 q_model = wrap(s * J + b)，s 取 ±1，b 是逐电机的残余零位偏移（弧度）。

2026-11-18 实机标定（logs/hardware_identification_20261118/）：
- 物理位置：左后 J0、右后 J1、左前 J2、右前 J3；
- 基于 uz05_20261107_radius060/uz05_rl.xml，结合中等高度 (D=285 mm)、中低高度 (D=225 mm)
  联合反解，并用低趴姿态 (dx=+105 mm, D=115 mm) 与前推测试独立验证：
  J2/J3 -> link2 (s=-1.0), J0/J1 -> link4 (s=-1.0)。
"""

from __future__ import annotations

import math

JOINT_MAP = {
    "J0": ("left_J_chassis_link4", -1.0, +0.3456),
    "J1": ("right_J_chassis_link4", -1.0, +0.3449),
    "J2": ("left_J_chassis_link2", -1.0, -0.3550),
    "J3": ("right_J_chassis_link2", -1.0, -0.3550),
}

MOUNT_NOTE = {
    "J0": "左后电机 -> 模型 link4",
    "J1": "右后电机 -> 模型 link4",
    "J2": "左前电机 -> 模型 link2",
    "J3": "右前电机 -> 模型 link2",
}


def wrap(x: float) -> float:
    """折到 [-pi, pi)。"""
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def wire_to_model(J0: float, J1: float, J2: float, J3: float) -> dict[str, float]:
    """把一帧遥测的四个关节角映射成模型关节角（弧度）。"""
    wire = {"J0": J0, "J1": J1, "J2": J2, "J3": J3}
    return {
        name: wrap(s * wire[tag] + b)
        for tag, (name, s, b) in JOINT_MAP.items()
    }


def model_to_wire(**model: float) -> dict[str, float]:
    """反向映射：模型关节角 -> 应当下发的 J 值。kwargs 用模型关节名。"""
    out = {}
    for tag, (name, s, b) in JOINT_MAP.items():
        if name not in model:
            raise KeyError(f"缺少模型关节 {name}")
        out[tag] = wrap(s * (model[name] - b))  # s=±1 时 s 的逆等于自身
    return out


def wire_velocity_to_model(J0: float, J1: float, J2: float, J3: float) -> dict[str, float]:
    """角速度用同一 s、不加 b。"""
    v = {"J0": J0, "J1": J1, "J2": J2, "J3": J3}
    return {name: s * v[tag] for tag, (name, s, _b) in JOINT_MAP.items()}


def _selftest() -> None:
    q = wire_to_model(0.712, 0.787, -0.997, -0.913)
    print("wire_to_model:", {k: round(v, 4) for k, v in q.items()})
    back = model_to_wire(**q)
    print("round-trip   :", {k: round(v, 4) for k, v in back.items()})
    assert abs(back["J0"] - 0.712) < 1e-9
    assert abs(back["J2"] + 0.997) < 1e-9
    # 零位姿态自检：q 接近 0 时四条腿应当接近模型的默认构型
    print("zero check   :", {k: round(v, 4) for k, v in wire_to_model(0.857, 0.857, -0.871, -0.871).items()})


if __name__ == "__main__":
    _selftest()
