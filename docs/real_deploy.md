# 实机策略部署（numpy 推理 + 串口）

上位机脚本：`scripts/real_deploy.py`；契约编排：`scripts/deploy_contract.py`。
固件侧前提是 `WHEELLEG_JOINT_HOLD=ON`（见 `docs/joint_hold_bench.md`），它让 PC
下行帧能驱动四个 DM 髋关节和两个 GM3508 轮子的速度环。

**观测维度、块顺序、每块缩放、观测 clip、轮速与关节的动作尺度，全部读
`checkpoints/<version>/checkpoint_contract.json`**，脚本里不再硬编码。换 checkpoint
不需要改代码，也不会出现“文档说 44 维、代码写死另一套缩放”这种错位。

## 0. 换一份策略

```bash
# 目录：优先用目录里已导出的 policy_numpy.npz
python3 scripts/real_deploy.py --policy checkpoints/<version> ...

# 直接给 zip：没有 npz 时自动用训练环境（conda run -n wheelleg-train python）
# 调 export_policy_numpy.py 导出，输出 <zip 名>_policy_numpy.npz 放在 zip 旁边
python3 scripts/real_deploy.py --policy checkpoints/<version>/checkpoint_iter_300.zip ...

# 强制重导（比如 zip 换过但 npz 还在）
python3 scripts/real_deploy.py --policy checkpoints/<version> --re-export ...

# 不开串口，只看契约解析结果、44 维观测逐块数值、第一拍动作与目标
python3 scripts/real_deploy.py --policy checkpoints/<version> --dry-run
```

`--dry-run` 会打印 `obs 44 -> 256 -> 128 -> 64 -> 6 -> act 6, clip 100` 这样的
网络结构与逐块观测，**上台架前先看这一段**：
`coordination_reference` 除第 3 项必须是 `+1.000`、`gravity` 的 z 必须是 `-1.000`。

契约和权重对不上时脚本直接退出（`ContractError`），不会带着错位观测跑：
输入维度、块宽、块名缺一不可，动作维度不符也拒跑。

## 1. 观测怎么拼（以 44 维为例）

Actor 输入 = 传感器块 + `coordination_reference`，顺序与 `actor_blocks` 一致，
缩放照 `observation_scale`，最后按 `clip_observations` 裁剪（与训练侧
`ObservationEncoder.encode` 一致）。实机拿不到的量的处理方式写在
`scripts/real_deploy.py` 的 `build_blocks()` 里：

| 块 | 实机来源 |
|---|---|
| `gravity` (3) | 上行 `imu_quaternion` 把世界重力转到机体系 |
| `base_ang_vel` (3) | 上行 `imu_gyro` |
| `heading_error_sincos` (2) | yaw 积分减起始 yaw |
| `base_lin_vel` (3) | 轮速 × 半径当 vx，vy/vz=0（`--vx-source` 可切 VMC，台架要冻结） |
| `base_height_rel` (1) | `--height` 命令值（固件不测机身高度），默认 0.27 |
| `base_pos_rel` (2) | vx 积分 |
| `terrain_preview` (3) | 平地恒 0 |
| `leg_joint_pos` (4) | 上行关节角经 `joint_map.wire_to_model` |
| `leg_joint_vel` (4) | 上行 `leg_velocity` 经 `wire_velocity_to_model` |
| `wheel_joint_vel` (2) | 上行 `wheel_velocity`（模型语义，左轮已取负） |
| `command` (5) | `--vx / --yaw-rate / --height` |
| `previous_action` (6) | 上一拍自己算的动作 |
| `coordination_reference` (6) | 静止时 `[0,0,1,0,pitch/sin(7°),0]` |

关节顺序两边统一用 `scripts/uz05/model.py:16-21` 的 `HIP_JOINTS`：
`(left_J_chassis_link2, left_J_chassis_link4, right_J_chassis_link2, right_J_chassis_link4)`。

## 2. 动作怎么解

与 `scripts/uz05/actuators.py` 的联合模式相同，尺度取契约 `action_blocks`：

```python
wheel = clip(action[0:2], -1, 1) * 48.0   # rad/s，契约 wheel_velocity_left_right
angle = action[2:6] * pi                  # 圆周绝对角，契约 joint_circular_position
q_target = q + wrap(angle - q)            # 提升到最近的一圈
```

> ⚠️ 轮速尺度是 **48 rad/s**（契约值，两个 checkpoint 都一样），不是旧脚本里的
> 16。旧值来自 `JOINT_TRACKING_ACTION_SPEC` 的默认 16，而当前阶段用的是
> `stage.wheel_velocity_scale_rad_s = 48.0`（`scripts/uz05/spec.py:344`）。
> 这一处如果按 16 部署，轮速目标会只有训练值的 1/3，策略的 vx 跟踪会整体偏慢。

`q_target` 是**模型角**，下发前经 `joint_map.model_to_wire` 换成固件 J 值，
再按 `[J1, J0, J3, J2]` 排进下行帧。轮速目标另有 `--max-wheel`（默认等于契约
满量程 48）与 `--max-dw`（每拍变化率）两道限制。

## 3. 下发

33 字节：`A8 E6` + seq(H) + control_enable(1B) + 4×float 关节目标 + 2×float 轮速
+ crc16（覆盖前 29 字节）+ `C3 F7`。上行 94 字节，`values[22]` 是下行 seq 回传、
`values[23]` 是 enable、`values[24]` 是 KP 诊断。

## 4. 台架验证时踩到的四个坑

台架上车被架在铝型材上，**腿和轮子都悬空**。这三条都是在这个条件下暴露的：

1. **使能瞬间腿在自由下坠**。下发第一拍时 `qd` 已经到 −5~−7 rad/s，策略看到
   关节高速下沉就输出饱和补偿（动作从 −0.13 冲到 +0.78，差 0.6 rad ≈ 34°），
   KP=120 猛拉一把，`qd` 更大 ⇒ 正反馈，四条腿抖成一片。
   解法：`--settle N`，开头 N 秒把目标锁死等于当前角，让腿沉到稳态、`qd` 归零
   再开始推理。实测 2 秒足够（`qd` 收到 ±0.01）。

2. **目标一拍跳太大**。即使预热过，策略单拍给的偏移换算成角度也常有 0.5 rad。
   解法：`--max-dq`（默认 0.05 rad/拍，50 Hz 下 = 2.5 rad/s）逐拍限幅。

3. **VMC 估出来的 vx 是假的**。腿一摆动，`base_forward_velocity` 就跳到
   ±0.3~0.4 m/s，而轮子根本没转。策略看到“车在动”就前后找，又反过来让腿动
   ⇒ 极限环。解法：`--freeze-vx` 把 `base_lin_vel` 强制为 0。

三个都加上之后，`policy` 段 `q` 稳定在 `[+0.03, −0.40, −0.03, −0.33]` 附近不再
摆动，`qd` 从 ±7 降到 ±1。

4. **剩下的高频抖动，根因在固件增益而不是策略**。当时 `MotorTask.cpp` 里是
   `kHoldKP = 120`，DM 关节在速度反馈有噪声的情况下接近欠阻尼，KP 越高越容易
   进入“目标动一点 → 速度尖峰 → 位置误差被放大”的高频极限环。把它改成
   `kHoldKP = 60.0f`、`kHoldKD = 2.0f`（`RL_leg/User/Task/MotorTask.cpp:44-45`）
   后，同一条台架命令下抖动消失——**先治执行器，再怀疑策略**。固件另有
   `kHoldSlewPerUpdate = 0.015f`（每 10 ms 一次，等效 1.5 rad/s 的目标变化率上限），
   与上位机的 `--max-dq` 形成双重限幅。

> 副作用要注意：KP 减半后，关节跟随 `q_target` 的滞后变大（稳态误差 ≈ 力矩需求 /
> KP）。策略看到 `leg_joint_pos` 跟不上，可能持续加大动作。台架上补充观察
> `q` 与 `q_tgt` 的差值：若长期有 0.1 rad 以上的固定偏差，说明执行能力
> 已经偏离训练时的设定，应优先恢复增益而不是继续调策略。

## 5. 已知限制

- **轮速目标必须限变化率**。实测（车已触地）`w_tgt` 在 0.2 s 内从 `+4.06` 翻到
  `−7.40`，对应线加速度约 2.9 m/s²，车会被甩一下，vx 反向之后策略再翻回来 ⇒
  振荡。关节有 `--max-dq`，轮速另有幅度限幅（`--max-wheel`，默认契约满量程 48）
  和变化率限幅（`--max-dw`，默认 1.0 rad/s 每拍 = 50 rad/s²）。
- **`--vx-source wheel` 的前提是“轮子着地且不打滑”**。若轮子空转或打滑，
  `轮速 × 半径` 就不是车体速度，vx 立刻变成假信号，与 VMC 一样会诱发自激；
  判断方法看“轮速在转但 vx 与轮速不同号/车无位移”。台架（腿悬空）上请用
  `--no-wheel --freeze-vx`。
- **台架上证明不了策略质量**。仿真里“轮子着地 → 轮速产生前进 → vx 变化”这条
  闭环在台架上不存在（腿悬空、`--no-wheel` 时轮子都不转），所以台架只能验证
  “动作链路通、方向对、限幅有效”。
- **`base_lin_vel` 在真机上不可靠**。`VmcVelocityEstimator` 用关节角/速度/轮速/
  pitch 混合估计，腿动幅度大时就失真（台架实测腿一动它就跳到 ±0.4 m/s，而轮子
  根本没转）。脚本默认用 `--vx-source wheel`：`mean(wheel_velocity) × 0.060 m`
  再过一阶低通（`--vx-tau`，默认 0.1 s），轮子着地时才准确。`--vx-source vmc`
  保留原行为做对照，台架上则用 `--freeze-vx` 直接压 0。
- **`base_height_rel` 填的是 `--height` 命令值**（默认 0.27 = 训练
  `base_height_range` 的站姿中值），而仿真里它是“机身 z − 支撑面高度”，平地站姿
  实测约 0.30。这几厘米的偏差会一直进观测，是目前未消除的 sim2real 差距之一。
- **`coordination_reference` 后三项是简化值**（只填 sensed pitch，hold_return
  速度目标恒 0）。启用 `measured_coordination` 的分支没有复现。

## 6. 下地前清单

1. 有防护（吊装带/两人扶车/急停）
2. 先 `--dry-run` 核对契约与逐块观测数值
3. 台架 `--no-wheel --freeze-vx` 跑通，确认 `q_tgt` 方向与限幅正常
4. 下地前把 `--no-wheel` 去掉，确认轮速方向与前进一致（已实测：同向、前进方向）
5. `--vx-source` 保持默认 `wheel`
6. 从小命令开始：先零命令 `--settle 2 --seconds 10` 看能不能站住，再
   `--vx 0.2 --seconds 5`
7. 随时准备 Ctrl+C —— 脚本会补发 5 帧 `control_enable=0` 失能帧；
   上行中断超过 `--watchdog`（默认 0.30 s）也会自动停机退出

## 7. 指令速查

```bash
# 只看契约与第一拍观测（不开串口）
python3 scripts/real_deploy.py --policy checkpoints/joint_standup160_s0_20261116_131318 \
    --dry-run

# 台架：腿不动只验证链路（轮子不转、vx 压 0）
python3 scripts/real_deploy.py --port /dev/ttyACM1 --seconds 10 \
    --vx 0 --no-wheel --settle 2 --freeze-vx

# 下地：零命令原地站住
python3 scripts/real_deploy.py --port /dev/ttyACM1 --seconds 10 \
    --vx 0 --settle 2 --vx-source wheel

# 下地：小速度前进，顺便记录每拍数据
python3 scripts/real_deploy.py --port /dev/ttyACM1 --seconds 5 \
    --vx 0.2 --settle 2 --vx-source wheel --csv /tmp/deploy_run.csv
```

`--csv` 每拍一行：`t, obs[0..N], act[0..5], wheel_l, wheel_r, q0..q3, frames, bad_crc`，
用于把实机观测与仿真里同一命令下的 `ObservationEncoder` 输出逐项对比
（`bad_crc` 持续增长说明串口有丢帧/错帧，先解决链路再谈策略）。

## 8. 测试

```bash
python3 -m pytest tests/test_deploy_contract.py -q
```

覆盖：块偏移连续且覆盖全维、缺块/错宽/NaN 必须报错、按契约 clip、
动作用契约尺度解码、关节目标提升到最近一圈、真实 checkpoint 的 44→6 契约回归。

## 9. 通信频率

**上行 500 Hz / 下行 125 Hz 是可以的**，但两边都要动，且有一个必须重标的参数。

固件侧（`BoardA_Firmware/RL_leg/User/Task/CommunicationTask.cpp`）：

- `UartTask` 节拍 10 ms → **2 ms**，`UART_TX((ticks++%5u)==0u)`。
- USB CDC 每拍都发 = **500 Hz**；`MotorTask` 本来就是 2 ms，所以每个上行帧都是新数据，不是重复采样。
- UART8 仍是 100 Hz：94 字节 @115200 8N1 约 8.2 ms，物理上跟不动 500 Hz（这也是它每 5 拍才发一次的原因）。
- 带宽：94 B/帧 → 2 个 64 B 包 = 128 B，×500 = 64 KB/s，USB FS 全速实测上限约 1 MB/s，余量足够。

PC 侧：

```bash
python3 scripts/real_deploy.py --port /dev/ttyACM0 --hz 125 \
    --max-dq 0.012 --max-dw 0.12
```

**换频率时 `--max-dq` / `--max-dw` 必须跟着改。** 这两个参数的单位是「每拍」，不是 rad/s：

| `--hz` | 等效斜率（`--max-dq 0.03`） |
|---|---|
| 50 | 1.5 rad/s |
| 125 | 3.75 rad/s |

50 Hz 下调到「够用」的限幅，搬到 125 Hz 就等于放开了 2.5 倍，`qd` 会直接爆表。启动时脚本会打印这两个限幅换算成 rad/s 之后的实际值，看那行即可：

```
节拍 125 Hz（8.0 ms/拍）｜
限幅 0.012 rad/拍 = 1.50 rad/s ｜ 0.12 rad/s/拍 = 15.0 rad/s^2
```

`--vx-tau`、`--settle`、`--prelift` 都是秒，不受频率影响；`--watchdog` 同理。

实测（BoardA，`--no-tx --hz 125`，4 s）：上行 **500.1 fps**（`bad_crc=0`），PC 循环 **125.3 Hz**（拍间隔中位 8.0 ms / p95 8.2 ms），每拍正好 4 个上行帧，无积压。

只验证链路、不驱动电机时用 `--no-tx`：

```bash
python3 scripts/real_deploy.py --no-tx --hz 125 --port /dev/ttyACM0 \
    --vx 0 --settle 1 --seconds 5 --csv /tmp/uplink.csv
```

它连 probe 的目标都不发，固件收不到 `control_enable=1`，`JointHoldRequested()` 恒为 false，电机不会使能。跑完看 CSV 的 `frames` 列做差分即可确认帧率。
