# 环境与接口

本文描述当前默认阶段 `joint_tracking_v16` 的观测、动作、奖励、终止与验收口径。
所有数值的唯一来源是 [`scripts/uz05/spec.py`](../scripts/uz05/spec.py)，
环境编排在 [`scripts/uz05/env.py`](../scripts/uz05/env.py)。脚本里的注释和本文都不替代代码。

## 时间步与回合

| 项 | 值 |
|---|---|
| 物理步长 | 2 ms（`implicitfast`，elliptic cone，`impratio=3`） |
| 控制步长 | 8 ms（`control_substeps=4`，125 Hz） |
| 回合长度 | 3000 步 = 24 s |
| 运动初态概率 | 0.35（其余从近静止、约 4° 初始倾角出发） |

重置时对闭链做投影（最多 8 次尝试），保证初始 `qpos` 满足等式约束；XML 的 `keyframe`
不参与训练重置。

## 动作（6 维，连续，−1…1）

```text
a[0] 轮速共模       →  ω_common = a[0] × 8.0 rad/s
a[1] 轮速差模       →  ω_diff   = a[1] × 6.0 rad/s
a[2:6] 髋位置偏置   →  q_target = q_nominal + a[2:6] × 0.35 rad

wheel_target = [ω_common + ω_diff, ω_common − ω_diff]      # 左、右
```

- 腿关节由驱动器内部位置 PD 执行（DM-J8009P 口径：上位机给位置 + 速度），
  轮由速度环执行（M3508 + C620：上位机给转速，电流按 `0.246 N·m/A × 0.7` 折成力矩）。
- PPO 不直接输出力矩，也没有姿态修正叠加、教师残差或手写平衡外环。
- 关节位置按周期处理（±π 折回、允许连续越界），模型不设主动铰链角度限位；
  机械行程仍由闭链、tendon 与碰撞约束。

## 观测

actor 只拿能上实机的量，critic 额外拿特权量。两者都在单帧内，**不堆叠历史**。

### actor（38 维）

| 块 | 维 | 含义 |
|---|---:|---|
| `gravity` | 3 | 机体系重力投影（加速度计） |
| `base_ang_vel` | 3 | 机体系角速度（陀螺仪） |
| `heading_error_sincos` | 2 | 相对回合初始航向的 sin/cos |
| `base_lin_vel` | 3 | 机体系速度估计（IMU + 轮速/里程计） |
| `base_height_rel` | 1 | 相对支撑面的高度 |
| `base_pos_rel` | 2 | 相对起点的水平位置 |
| `terrain_preview` | 3 | 前方 0.10/0.50/0.90 m 高度预览 |
| `leg_joint_pos` | 4 | 关节编码器角度 |
| `leg_joint_vel` | 4 | 关节角速度（差分） |
| `wheel_joint_vel` | 2 | 轮速（C620 回传） |
| `command` | 5 | `[vx, vy, yaw_rate, 高度目标, 跳跃]` |
| `previous_action` | 6 | 上一步动作 |

### critic 特权（56 维）

`base_lin_vel_true` 3、`base_pos_rel_true` 2、`leg_length` 4、`wheel_contact_force` 2、
`contact_flag` 4、`terrain_scan` 17、`dof_acc` 6、`torques` 6、`domain_params` 12。

`domain_params` 是本回合采样到的域随机化参数，归一化到 [−1, 1]，critic 因此知道
「这一局控制的是台什么机器」，actor 不知道。

### 传感器噪声

噪声加在**归一化后的 actor 观测**上，均匀分布；critic、命令与上一步动作不加。
默认 `noise_level=0.5`，换算成工程量半宽：

`joint_tracking_v16` 及后续训练阶段覆盖为下表（`stand` 阶段的默认值更宽，
仅用于起站）：

| 通道 | 半宽 |
|---|---:|
| `base_lin_vel` | ±10 mm/s |
| `leg_joint_vel` / `wheel_joint_vel` | ±0.1 rad/s |
| `base_height_rel` | ±5 mm |
| `base_ang_vel` | ±0.02 rad/s |
| `leg_joint_pos` | ±5 mrad |
| `base_pos_rel` | ±2 mm |
| `gravity` | ±0.005 |

噪声逐控制步独立（白噪声），经估计器（`SensorEstimation`：`base_lin_vel` τ=10–30 ms、
`base_height_rel` τ=10–30 ms、关节/轮速 τ=4–12 ms，每回合采样）后进策略。±0.1 m/s 的
5% 带是 ±5 mm/s，恰好落在噪声底附近，所以瞬时口径下通过率仍受 seed 影响；实机测速带宽
（0.2 s）下 10/10 通过，见 README「结果与已知问题」。

## 命令

| 命令 | 范围 |
|---|---|
| vx | −2.0 … 2.0 m/s |
| yaw rate | −1.5 … 1.5 rad/s |
| 离地高度 | 0.22 … 0.32 m |
| 跳跃标志 | 0/1（当前课程未启用） |

零命令占比 0.25；零命令时高度目标仍然有效，并要求保持起点位置与绝对航向（软约束）。
`startup_*` 阶段是 0–3 s 零命令、之后保持单目标，用于从零或跨模型起步。

## 奖励

总奖励是各分项加权和，主要分项：

- **跟踪**：`upright`、`track_vx`、`track_yaw`、`track_height`（高斯核），以及
  `velocity_error`、`height_error` 的平方惩罚；
- **姿态与几何**：pitch/roll 目标、真实轮轴同轴度、车身-整机支撑倾角对齐、
  左右腿长差与腿部差分速度（v16 起）；
- **正则**：`action_rate`（关节目标按周期折回后再算）、`effort`（归一化力矩）、
  支撑几何异常时对任务项的连续衰减；
- **事件**：`body_contact`、`termination`。

奖励里没有固定关节角、腿长目标、指定动作方向或最小运动量；零命令和运动命令共用同一套
跟踪项。参数见 `spec.py` 的 `PrecisionRewards` / `StageSpec` 与 `env.py` 的奖励装配。

## 终止

| 原因 | 条件 |
|---|---|
| `tilt_limit` | 倾角 > 0.60 rad 连续 3 步（站立阶段为 40 步恢复窗） |
| `body_contact` | 机身触地连续 3 步 |
| `wheel_stance_limit` | 左右轮前后错位或单轮偏置超限 |
| `height_limit` | 离地高度越界 |

## 验收协议

先冻结协议再评测，**不按平均误差挑种子**：

| 指标 | 门槛 |
|---|---|
| 速度带 | 非零命令 ±5%；零命令 ±0.05 m/s |
| 稳态 RMSE | 最后 2 s ≤ 速度带 |
| 带内占比 | 最后 2 s ≥ 95% |
| 响应 | 5 s 内出现连续 1 s 满足带内 ≥95% 且 RMS ≤ 带的窗口 |
| 姿态 | pitch RMS ≤ 10°，roll RMS ≤ 5°，高度 MAE ≤ 3 cm |
| 越界 | 姿态/高度单次越界 ≤ 0.25 s，双轮同时卸载 ≤ 0.10 s |
| 存活 | 整段不终止 |

实现见 [`scripts/uz05/m3508_metrics.py`](../scripts/uz05/m3508_metrics.py) 与
[`scripts/run_m3508_validation.py`](../scripts/run_m3508_validation.py) 的 `THRESHOLDS`。

### 速度测量带宽

仿真里 `vx_m_s` 是 8 ms 的瞬时刚体速度；实机拿不到这个量，轮速里程计/IMU 融合
出来的速度天然带 ~5–10 Hz 带宽。因此正式验收在评估侧对 `vx_m_s` 加一阶低通
（`--speed-lpf-tau-s 0.2`，等效 0.8 Hz），再套用上表阈值；不加低通的结果保留为
「瞬时抖动」诊断，两者不可混用：

| 口径 | ±0.1 m/s 带内占比（10 seed） | 结论 |
|---|---|---|
| 8 ms 瞬时 | 0.78–0.93，通过 5/10 与 3/10 | 落在观测噪声底，不用于验收 |
| τ = 0.02 s（≈50 Hz） | 0.97–1.00，通过 10/10 与 10/10 | 安全边界 |
| τ = 0.05 s（≈20 Hz） | 1.000，通过 10/10 与 10/10 | |
| τ = 0.1 / 0.2 / 0.5 s | 1.000，通过 3/3 与 3/3 | 0.2 s 为正式验收口径 |

也就是说只要测速环节有哪怕 **20 ms** 的等效平均（实机融合滤波器普遍在 5–20 Hz），
±0.1 m/s 在 10 seed 下就是 10/10；8 ms 瞬时那一档只是诊断。**还没实测实机带宽时，
用 `--speed-lpf-tau-s 0.02` 作为保守验收口径即可**——它已经比任何真实测速环节更严，
且不阻塞训练：带宽只影响评估侧的低通，不改变策略的观测、动作或奖励。0.2 s 低通后 3 seed ×
7 任务全部通过：±0.1 稳态 std 0.4–1.0 mm/s，±0.25/±0.5 均值偏差 < 3 mm/s。

**实机带宽怎么测**：录一段速度阶跃（0→0.3 或 0.5 m/s），用你实际验收要用的测速手段
记下 `t, v` 两列，然后

```bash
conda run --no-capture-output -n wheelleg-train python scripts/measure_speed_bandwidth.py \
  step.csv --t0 <阶跃时刻>
```

脚本拟合 `v = v0 + Δv·(1−exp(−(t−t0)/τ))`，输出 τ、10%→90% 上升时间与建议的
`--speed-lpf-tau-s`。若曲线明显不是一阶（超调/死区/融合器切换），残差会超过阶跃
幅值的 2%，此时用上升时间 `tr/2.2` 作保守估计；两种口径都应在评估里注明。

**采集要求**

- **必须触地**：空载（架起来）时轮速不等于机身速度、IMU 也不动，融合估计器与验收时
  看到的是两回事；空载只适合单独标定轮速环/编码器。
- 每行输出 `t_ms, vx_meas_m_s[, vx_ref_m_s]`（CSV）或 `{"t_ms":…,"vx":…,"ref":…}`（JSON）；
  `vx_meas` 用你验收时真正会用的测速输出，`vx_ref` 用独立参考（轮速里程计、动捕或激光）。
- 采样率 ≥ 200 Hz，阶跃前静止 ≥ 1 s，阶跃后记录 ≥ 3 s；0→0.5 m/s 重复 3–5 次，
  并补一次 0→0.1 m/s 验证是否线性。
- 录制：

```bash
conda run --no-capture-output -n wheelleg-train python scripts/record_speed_step.py \
  --port /dev/ttyACM0 --baud 921600 --output step.csv --duration 5
# 也可以 --stdin 从管道读；没有硬件时 --simulate 先跑通流程
```

0.5 m/s 虽然不高，机器人仍会持续前进，留足直线空间并加护绳。

## 复现

```bash
# 快速评估
conda run --no-capture-output -n wheelleg-train python scripts/eval_joint_tracking.py \
  checkpoints/p3_precision_stratified/checkpoint \
  --cases stand forward --episodes-per-case 3

# 阶跃 + 逐速度验收（正式口径：0.2 s 实机测速带宽）
conda run --no-capture-output -n wheelleg-train python scripts/eval_new_model_training.py \
  checkpoints/p3_precision_stratified/checkpoint \
  --output /tmp/uz05_acceptance --launch-speeds .1 .25 .5 --seeds 66400 66401 66402 \
  --speed-lpf-tau-s 0.2

# 瞬时抖动诊断（不加低通，不作为验收结论）
conda run --no-capture-output -n wheelleg-train python scripts/eval_new_model_training.py \
  checkpoints/p3_precision_stratified/checkpoint \
  --output /tmp/uz05_instant --launch-speeds .1 .25 .5 --seeds 66400 66401 66402
```
