# 台架关节位置保持（`WHEELLEG_JOINT_HOLD`）

用于关节零位 `b` 与符号 `s` 的实车标定。默认构建不含这段代码，行为与采集版完全一致。

## 1. 构建

```bash
cd /home/p/下载/WheelLeg_BoardA_Firmware/RL_leg
cmake --preset Debug -DWHEELLEG_JOINT_HOLD=ON
cmake --build build/Debug
# 产物：build/Debug/RL_leg.bin / .hex / .elf
```

用完恢复采集版：`cmake --preset Debug -DWHEELLEG_JOINT_HOLD=OFF && cmake --build build/Debug`。
两个构建的 FLASH 占用相差约 1.4 KB（60828 B vs 59460 B），可用于确认开关确实生效。

## 2. 这段代码改了什么

| 文件 | 改动 |
| --- | --- |
| `CMakeLists.txt` | 新增 `option(WHEELLEG_JOINT_HOLD ... OFF)`，开启时定义同名宏 |
| `User/Module/Acquisition/AcquisitionSafety.hpp` | 开关打开时，对四个已知 DM 节点放行任意 payload（白名单仍锁死 id） |
| `User/Task/CommunicationTask.hpp` | 新增 `rx()` / `online()` 只读访问 |
| `User/Task/CommunicationTask.cpp` | 新增 `JointHoldRequested()` / `JointHoldTarget()` |
| `User/Task/MotorTask.cpp` | `MotorSafeTick()` 在 `control_enable==1 && 链路在线` 时改发 MIT 位置帧 |

固定参数（`MotorTask.cpp`）：`KP=5, KD=0.5, torque=0`，目标钳在 `±0.9 rad`，
单次更新最多变 `0.015 rad`（每节点 10 ms 轮到一次 ⇒ 上限 1.5 rad/s）。

安全行为：
- `control_enable=0`、链路超时（`statewatch_`，100 ms）或未收到合法下行帧 ⇒ 立刻退回失能帧。
- 轮子节点始终只发零速帧，这段代码不会驱动轮子。

## 3. 上位机

```bash
python scripts/joint_hold.py --port /dev/ttyACM0 --q-link4 0.0 --q-link2 0.0
# 只动 link4，link2 原地保持：
python scripts/joint_hold.py --port /dev/ttyACM0 --q-link4 -0.5
```

脚本先读一帧上行取当前关节角作为渐变起点，按 50 Hz 下发，`--ramp`（默认 3 s）内余弦过渡到目标，
然后保持。Ctrl+C 会补发 5 帧 `control_enable=0`。

只写左腿的 `J0`（link4）与 `J2`（link2），右腿 `J1/J3` 目标始终保持当前值不动。

## 4. 判据

### A. 对称性（验 b 能否左右通用）

`--q-link4 0 --q-link2 0` 之后两条腿应呈镜像姿态（link4 前下方 22.6°、link2 后下方 22.6°）。
右腿明显偏 10° 以上 ⇒ `b` 不能镜像，右腿要单独标。

### B. 绝对零位（验 b 的绝对值）

同一姿态下用手机量角器贴 link4 杆量，应为 −22.6°（模型 `left_site_link4_to_link3` 的 y–z 分量）。
偏差 > 8° 说明 `b` 错。

### C. 差分（定案，最强）

让电机停在两个精确目标上，固定机位各拍一张，只比较“杆转了多少”：

| 命令 | 目标 J0 | link4 转角差应为 |
| --- | --- | --- |
| `--q-link4 0` | +0.8567 | — |
| `--q-link4 0.5` | +1.3567 | **+28.6°** |

- 测出 +28.6° ⇒ `s=+1` 正确，两点的实测角可反解 `b`
- 测出 −28.6° ⇒ `s` 反了
- 转角对但整体偏 ⇒ `b` 有固定误差

这一步不依赖解算髋轴 O 点，避开照片法的全部误差源，精度可到 1–2°。

## 5. 首次上电清单

1. 车固定在台架上，腿悬空，摆动范围内无遮挡。
2. 先只跑 `--q-link4 <当前角>`（目标等于当前值）验证链路与使能，腿应只是“变硬”不移动。
3. 再给一个小目标（如 `--q-link4 -0.2`），确认转向与预期一致再放大行程。
4. 随时准备断电：`KD=0.5` 的阻尼不足以托住腿，断电即自由落体。
