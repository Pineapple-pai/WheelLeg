"""执行器模型：关节位置-速度-PD，轮子速度→电调→电流→力矩。

两条链路都与实机接口一一对应：

* 关节  DM-J8009P：上位机给「位置 + 速度」指令，驱动器内部跑 PD 输出力矩。
* 轮子  M3508 + C620：上位机给「转速」指令，电调内部跑速度环并把输出折算成
  期望电流；电流经电机转矩常数变成力矩。

参数集中在 :mod:`uz05.spec`，后续用电调/电机实测数据替换即可，不需要改这里。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .spec import (
    ACTION_SPEC,
    JOINT_TRACKING_ACTION_SPEC,
    JointActuatorParams,
    RobotParams,
    WheelEscParams,
)

# 动作缩放只有一个来源：spec.ACTION_SPEC。
# （历史上这里硬编码 hip_scale = 0.50、而 spec 写 0.35，实际生效的是 0.50，
#   于是"文档说对齐官方 0.35、代码其实没对齐"——现在改成直接读 spec。）
ACTION_SCALE: dict[str, float] = {name: scale for name, _, scale in ACTION_SPEC}
POS_ACTION_SCALE = ACTION_SCALE["hip_position_offset"]   # 官方 pos_action_scale = 0.35
WHEEL_COMMON_SCALE = ACTION_SCALE["wheel_common"]        # 官方 vel_action_scale = 8.0
WHEEL_DIFF_SCALE = ACTION_SCALE["wheel_differential"]


@dataclass
class JointPDController:
    """位置 + 速度 + PD 的关节驱动器。"""

    params: JointActuatorParams = field(default_factory=JointActuatorParams)

    def torque(self, q_target: np.ndarray, qd_target: np.ndarray,
               q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        demand = self.params.kp * (q_target - q) + self.params.kd * (qd_target - qd)
        return np.clip(demand, -self.params.torque_limit, self.params.torque_limit)


@dataclass
class WheelEscController:
    """速度指令 → 电调速度环 → 期望电流（安培）。"""

    params: WheelEscParams = field(default_factory=WheelEscParams)
    conditional_integration: bool = False
    integral: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.integral = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        self.integral[:] = 0.0

    def current(self, target: np.ndarray, actual: np.ndarray, dt: float) -> np.ndarray:
        """返回两轮的期望电流（A，限幅后）。"""
        target = np.clip(target, -self.params.velocity_limit, self.params.velocity_limit)
        error = np.clip(target - actual, -self.params.speed_error_limit,
                        self.params.speed_error_limit)
        proposal = np.clip(
            self.integral + error * dt, -self.params.integral_limit_a,
            self.params.integral_limit_a,
        )
        if self.conditional_integration and self.params.speed_ki_a_per_rad_s2:
            # Freeze only integration that drives an already saturated output
            # farther outward. Opposite errors must still unwind stored current.
            proposed_demand = (self.params.speed_kp_a_per_rad_s * error
                + self.params.speed_ki_a_per_rad_s2 * proposal)
            limit = self.params.current_limit_a
            allowed = ((np.abs(proposed_demand) <= limit)
                | ((proposed_demand > limit) & (error < 0.))
                | ((proposed_demand < -limit) & (error > 0.)))
            proposal = np.where(allowed, proposal, self.integral)
        self.integral = proposal
        demand = self.params.speed_kp_a_per_rad_s * error
        if self.params.speed_ki_a_per_rad_s2:
            demand = demand + self.params.speed_ki_a_per_rad_s2 * self.integral
        return np.clip(demand, -self.params.current_limit_a, self.params.current_limit_a)

    def torque_from_current(self, current: np.ndarray) -> np.ndarray:
        """电流 → 关节侧力矩（Nm）。"""
        torque = (current * self.params.torque_per_amp_joint * self.params.efficiency)
        return np.clip(torque, -self.params.joint_torque_limit,
                       self.params.joint_torque_limit)

    def motor_command(self, joint_torque: np.ndarray) -> np.ndarray:
        """关节侧力矩 → MuJoCo motor 的 ctrl（= 力矩 / 减速比）。"""
        return joint_torque / self.params.gear_ratio


@dataclass
class ActuatorBank:
    """把策略动作翻译成 MuJoCo 的 ``data.ctrl``。"""

    robot: RobotParams = field(default_factory=RobotParams)
    joint: JointPDController = field(default_factory=JointPDController)
    wheel: WheelEscController = field(default_factory=WheelEscController)

    continuous_position: bool = False
    wheel_velocity_scale_rad_s: float = JOINT_TRACKING_ACTION_SPEC[0][2]
    joint_target_lpf_hz: float = 0.0
    joint_target_slew_rad_s: float = 0.0

    # 最近一步的诊断量
    diagnostics: dict = field(default_factory=dict, init=False)

    def reset(self) -> None:
        self.wheel.reset()
        self._wheel_target_filtered = None
        self._joint_target_filtered = None
        self.diagnostics = {}

    # ------------------------------------------------------------------
    @staticmethod
    def decode_wheel_basis(action_common: float, action_differential: float,
                           common_limit: float, differential_limit: float) -> np.ndarray:
        """归一化 [common, differential] → 左右轮速目标（rad/s）。"""
        common = float(np.clip(action_common, -1.0, 1.0)) * common_limit
        differential = float(np.clip(action_differential, -1.0, 1.0)) * differential_limit
        return np.array([common + differential, common - differential], dtype=np.float64)

    def compute(
        self,
        action: np.ndarray,
        *,
        state: dict,
        dt: float,
    ) -> dict:
        """返回 ``{"leg_ctrl": (4,), "wheel_ctrl": (2,), ...}`` 诊断字典。

        联合模式下关节指令是周期绝对位置；旧模式使用固定零位加位置偏置。
        两种模式均保留电机位置执行环，策略不输出力矩。
        """
        if self.continuous_position:
            # Absolute circular position targets, lifted to the nearest turn.
            # Crossing +pi/-pi keeps the target continuous; no nominal pose clamp.
            angle = np.asarray(action[2:6], dtype=np.float64) * JOINT_TRACKING_ACTION_SPEC[1][2]
            q = np.asarray(state["joint_pos"], dtype=np.float64)
            delta = np.arctan2(np.sin(angle - q), np.cos(angle - q))
            q_target = q + delta
        else:
            q_target = (
                state["nominal_joint_pos"]
                + np.asarray(action[2:6], dtype=np.float64) * POS_ACTION_SCALE
            )
        q_target_raw = q_target.copy()
        if self.joint_target_lpf_hz > 0. or self.joint_target_slew_rad_s > 0.:
            alpha = (1.-np.exp(-2.*np.pi*self.joint_target_lpf_hz*dt)
                     if self.joint_target_lpf_hz > 0. else 1.)
            prev = getattr(self, '_joint_target_filtered', None)
            if prev is None:
                prev = np.asarray(state['joint_pos'],dtype=float).copy()
            # Filter on the circle, optionally clamp slew rate, then lift to nearest turn.
            delta = np.arctan2(np.sin(q_target_raw-prev),np.cos(q_target_raw-prev))
            step = alpha*delta
            if self.joint_target_slew_rad_s > 0.:
                max_step = self.joint_target_slew_rad_s*dt
                step = np.clip(step, -max_step, max_step)
            filtered = prev + step
            self._joint_target_filtered = filtered.copy()
            q = np.asarray(state['joint_pos'],dtype=float)
            q_target = q + np.arctan2(np.sin(filtered-q),np.cos(filtered-q))
        qd_target = np.zeros(4, dtype=np.float64)
        leg_torque_demand = (self.joint.params.kp * (q_target - state["joint_pos"])
                             + self.joint.params.kd * (qd_target - state["joint_vel"]))
        leg_torque = np.clip(leg_torque_demand, -self.joint.params.torque_limit,
                             self.joint.params.torque_limit)

        wheel_target = (
            np.clip(np.asarray(action[:2], dtype=np.float64), -1.0, 1.0) * self.wheel_velocity_scale_rad_s
            if self.continuous_position else self.decode_wheel_basis(
                action[0], action[1], WHEEL_COMMON_SCALE, WHEEL_DIFF_SCALE,
            )
        )
        # 注意：**不**在零指令时屏蔽策略的轮速目标。
        # 姿态与位置都必须由策略自己学，屏蔽会让策略失去唯一的控制手段。
        # 执行器侧低通：策略输出的是电流/轮速目标，真实电机驱动器与轮惯量
        # 不可能 125 Hz 无条件跟随；对目标做一阶滤波不引入观测滞后。
        lpf_hz = float(getattr(self.wheel.params, "target_lpf_hz", 0.0) or 0.0)
        wheel_target_raw = wheel_target
        if lpf_hz > 0.0:
            alpha = 1.0 - np.exp(-2.0 * np.pi * lpf_hz * dt)
            prev = getattr(self, "_wheel_target_filtered", None)
            if prev is None:
                prev = np.zeros(2, dtype=np.float64)
            wheel_target = prev + alpha * (wheel_target - prev)
            self._wheel_target_filtered = wheel_target
        esc_current = self.wheel.current(wheel_target, state["wheel_vel"], dt)

        total_current = np.clip(
            esc_current,
            -self.wheel.params.current_limit_a, self.wheel.params.current_limit_a,
        )
        wheel_torque = self.wheel.torque_from_current(total_current)

        self.diagnostics = {
            "wheel_target_left": float(wheel_target[0]),
            "wheel_target_right": float(wheel_target[1]),
            "wheel_target_raw_left": float(wheel_target_raw[0]),
            "wheel_target_raw_right": float(wheel_target_raw[1]),
            "wheel_current_left": float(total_current[0]),
            "wheel_current_right": float(total_current[1]),
            "wheel_torque_left": float(wheel_torque[0]),
            "wheel_torque_right": float(wheel_torque[1]),
            "joint_target": q_target.copy(),
            "joint_target_raw": q_target_raw.copy(),
            "leg_torque_abs_mean": float(np.abs(leg_torque).mean()),
        }
        return {
            "joint_target": q_target.copy(),
            "joint_target_raw": q_target_raw.copy(),
            "wheel_target_raw": wheel_target_raw.copy(),
            "leg_torque_demand": leg_torque_demand,
            "leg_ctrl": leg_torque,
            "wheel_ctrl": self.wheel.motor_command(wheel_torque),
            "leg_torque": leg_torque,
            "wheel_torque": wheel_torque,
            "wheel_current": total_current,
            "wheel_integral_current": (self.wheel.params.speed_ki_a_per_rad_s2
                                       * self.wheel.integral.copy()),
            "wheel_target": wheel_target,
        }

    def wheel_target_hold(self, state: dict) -> np.ndarray:
        """零指令下把轮速目标设为 0（由电调速度环主动刹车）。"""
        return np.zeros(2, dtype=np.float64)
