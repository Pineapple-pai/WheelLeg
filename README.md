# WheelLeg · UZ-05 两轮轮腿机器人强化学习

MuJoCo 中的 UZ-05 两轮轮腿机器人（闭链腿 + 独立轮驱），用**纯 PPO** 从零学习站立、
速度跟踪与姿态保持：没有手写平衡环、教师策略、残差策略或辅助退火，动作直接是
4 个腿关节位置目标 + 2 个轮速目标。

本仓库是从长期训练/诊断工作区整理出的可复现版本：保留训练、评估、回放和 178 个单测，
移除实验轨迹、日志和历史 checkpoint（见文末「与完整工作区的差异」）。

![forward 0.25 m/s](docs/media/forward_0p25.gif)

## 一眼看懂

| 项 | 值 |
|---|---|
| 仿真 | MuJoCo 3.15，物理 2 ms，控制 8 ms（125 Hz，4 substeps） |
| 机器人 | 6 个主动关节（4 腿 + 2 轮），闭链腿 + tendon 腿长约束，21 qpos / 20 qvel |
| 动作（6 维） | `[轮速共模 ±8 rad/s, 轮速差模 ±6 rad/s, 4×髋位置偏置 ±0.35 rad]` |
| 观测 | actor 38 维（单帧、无历史堆叠）；critic 56 维特权观测；环境总计 94 维 |
| 算法 | PPO（stable-baselines3 2.3.2），非对称 actor-critic，MLP |
| 命令 | vx ∈ ±2.0 m/s，yaw ±1.5 rad/s，离地高度 0.22–0.32 m，25% 零命令 |
| 回合 | 24 s / 3000 步，35% 运动初态 |
| 默认模型 | `models/uz05_20261105_armature001/uz05_rl.xml`（轮侧 armature 0.001 kg·m² 候选） |
| 演示策略 | `checkpoints/p3_precision_stratified/`（precision 阶段，0.2 s 测速带宽下 ±0.1/±0.25/±0.5 全通过） |

## 方法

- **非对称 actor-critic**：actor 只看能上实机的传感器（IMU 重力/角速度、带噪速度估计、
  高度、地形预览、关节编码器、轮速、上一步动作），critic 额外看真值速度、接触力、
  腿长、力矩，以及本回合采样到的域随机化参数。
- **观测/动作契约**：每个 checkpoint 带 `_contract.json`，绑定模型 XML 哈希、执行器参数、
  观测/动作形状和奖励目标。模型或接口变了就拒绝静默续训；跨模型只能走显式的
  `initialize_model_transfer.py`（记录来源哈希、重置优化器、可审计）。
- **奖励**：vx / yaw / 高度的高斯跟踪项 + 直立项 + 速度/高度误差平方项 + 侧向/竖直速度、
  机体角速度、动作变化、归一化力矩、机身碰撞与倾倒终止惩罚；v16 另加真实轮轴同轴度与
  车身-整机支撑倾角对齐项。没有强制静止关节、没有指定动作方向。
- **域随机化与观测噪声**：质量/摩擦/电机增益/阻尼/延迟等按回合采样；actor 观测叠加
  传感器噪声（速度、关节、轮速、高度、角速度），critic 不加。
- **验收协议**（先冻结、再评测）：非零命令 5% 速度带（零命令 ±0.05 m/s）、最后 2 s
  稳态 RMSE ≤ 带、带内占比 ≥ 95%、5 s 内出现 1 s 合格响应窗口、姿态/高度/存活约束；
  要求全部任务通过，不按平均误差挑种子。

## 快速开始

需要 conda 环境 `wheelleg-train`（Python 3.10 + MuJoCo 3.15，CPU 即可）：

```bash
conda create -n wheelleg-train python=3.10 -y
conda run -n wheelleg-train pip install -r requirements.txt
```

```bash
# 1. 单元测试（172 个，约 13 s；未装 .cache/ UI 运行时则跳过 1 个渲染测试）
conda run --no-capture-output -n wheelleg-train python -m unittest discover -s tests -q

# 2. 快速评估：站立 / 前进 / 后退，各 5 回合（stage 从 checkpoint 契约读取）
conda run --no-capture-output -n wheelleg-train python scripts/eval_joint_tracking.py \
  checkpoints/p3_precision_stratified/checkpoint \
  --cases stand forward reverse --episodes-per-case 5 --ignore-contract

# 3. 验收协议：0→±0.1/±0.25/±0.5 m/s 阶跃，三种子，输出 results.json
#    --speed-lpf-tau-s 0.2 = 实机测速带宽（正式口径），去掉即瞬时抖动诊断
conda run --no-capture-output -n wheelleg-train python scripts/eval_new_model_training.py \
  checkpoints/p3_precision_stratified/checkpoint \
  --output /tmp/uz05_acceptance --launch-speeds .1 .25 .5 --seeds 66400 66401 66402 \
  --speed-lpf-tau-s 0.2 --ignore-contract
```

### 回放

```bash
# 浏览器回放：http://127.0.0.1:8765/（EGL offscreen + JPEG 流）
conda run --no-capture-output -n wheelleg-train python scripts/web_replay_uz05.py

# 原生 MuJoCo 窗口，数字键盘交互（1/2 前后、3/4 转向、5/6 高度、7 站立、R 重置）
conda run --no-capture-output -n wheelleg-train python scripts/replay_joint_tracking.py \
  --case forward --speed 0.25 --yaw-rate 0 --keyboard
```

### 训练

```bash
# 完整 v16 配方：6000 updates × 8 env × 512 steps
bash scripts/train_joint_quiet_v23.sh

# 有界适配：从演示 checkpoint 继续 50 轮，先评源、再评候选，任一步不达标即退出 3
bash scripts/train_joint_transfer.sh
```

训练产物写入 `checkpoints/<version>/`、`runs/<version>/`、`logs/`，均由 `.gitignore` 忽略。

## 结果与已知问题

策略分两段演进，两个都留在仓库里：

1. **演示策略** `checkpoints/armature001_transfer_legacy_20261106/`：旧 plant（轮速纯 P 环），
   用于回放与对照。它的两个历史结论仍然成立：轮速环 `speed_ki=0` 带来约 11% 的等效增益
   损失（`e_ss = b·ω/(kp·kt·η)`，与轮轴台架 6.1% 静差同源）；±0.1 m/s 的残余波动来自
   注入的观测噪声，关噪声后 std 从 5.5 mm/s 降到 7.5e-6 m/s。
2. **P3 策略** `checkpoints/p3_precision_stratified/`：在修好的 plant（PI 轮速环
   `speed_ki=6.0`、观测估计器、命令启动采样）上，用 `precision_fine` 奖励 +
   `startup_stratified` 分层命令从演示策略暖启动 1500 updates 得到。

P3 策略的验收（3 seed、0→±0.1/±0.25/±0.5 m/s 阶跃、**0.2 s 实机测速带宽**）：

| 速度 | 均值 | 稳态 std | 带内占比 | 复合 |
|---|---|---|---|---|
| 0 | +0.0001 | 0.66 mm/s | 100% | 3/3 |
| ±0.1 | +0.1004 / −0.1011 | 0.65 mm/s | 100% | 3/3 |
| ±0.25 | +0.2515 / −0.2528 | 0.65 mm/s | 100% | 3/3 |
| ±0.5 | +0.5028 / −0.5073 | 0.64 mm/s | 100% | 3/3 |

10 seed × ±0.1 的通过率同为 10/10；改用 8 ms 瞬时速度则只有 5/10 与 3/10，
std 2.0–3.9 mm/s、均值仍准确。也就是说剩余抖动全部在观测噪声频带内，而实机拿不到
8 ms 瞬时速度——验收一律在 `eval_new_model_training.py` 里加 `--speed-lpf-tau-s 0.2`
（见 [`docs/joint_tracking.md`](docs/joint_tracking.md)）。τ 扫描显示安全边界很宽：
τ=0.02 s 时 10 seed ±0.1 仍是 10/10，只有 8 ms 瞬时那一档不达标。

实机带宽可用阶跃数据反推：

```bash
conda run --no-capture-output -n wheelleg-train python scripts/measure_speed_bandwidth.py \
  step.csv --t0 <阶跃时刻>
```

输出拟合 τ、10%→90% 上升时间与建议的 `--speed-lpf-tau-s`。

## 目录

```text
scripts/
  train_uz05.py                 PPO 训练入口、接口契约、奖励/终止装配
  uz05/spec.py                 观测、动作、奖励、课程与物理参数的唯一来源
  uz05/env.py                  Gymnasium 环境：命令、奖励、终止、重置投影
  uz05/model.py                MJCF 加载、闭链/接触/地形/域随机化
  uz05/actuators.py            关节 PD + M3508/C620 轮速环与电流-力矩映射
  uz05/observations.py         命名观测块、缩放与传感器噪声
  uz05/policy.py               非对称 actor-critic 网络
  eval_joint_tracking.py       快速评估（站立/前后/转向/混合/高度）
  eval_new_model_training.py   验收协议：阶跃任务 + 逐速度门槛
  web_replay_uz05.py           浏览器回放服务
  replay_joint_tracking.py     原生窗口/键盘回放，可导出视频
  initialize_model_transfer.py 跨模型显式初始化（带来源审计）
  measure_speed_bandwidth.py 由速度阶跃估计测速带宽 τ
  record_speed_step.py 串口/stdin 录制速度阶跃并直接拟合
  measure_actuator_delay.py 由阶跃/正弦数据估计执行器延迟与一阶时间常数
  align_observation.py 实车日志 → 38 维观测，标注 measured/derived/missing
models/                        3 个 MJCF 版本 + 显示网格（14 MB）
checkpoints/                   演示策略 + 2 个测试用历史策略
tests/                         175 个单元/集成测试
docs/                          环境接口、v16 设计、模型标定与硬件资料
```

## 环境说明

CPU 训练即可（8 环境 subproc，约 2–4 kHz 采样步）。原生窗口回放需要 `DISPLAY`；
浏览器回放使用 EGL，无显示器也能跑。`scripts/uz05/replay_viewer.py` 会在首次使用时
把 `mujoco==3.3.7` 安装到 `.cache/mujoco-native-ui-3.3.7`，与训练运行时隔离。

## 文档

- [环境与接口](docs/joint_tracking.md)：观测块、动作语义、奖励项、终止与噪声。
- [v16 设计与消融](docs/joint_tracking_v16.md)：支撑倾角、真实轮轴、关节目标协调。
- [轮侧惯量 0.001 候选](docs/wheel_armature001_20261105.md)：当前模型的来源与计算边界。
- [模型切换成因](docs/model_switch_causes_20261105.md)：armature 0.01→0.0001 的单项对照。
- [实机不确定性敏感性](docs/speed_robustness_20261107.md)：带宽/噪声/延迟 → 通过率，延迟是主要风险。
- [硬件辨识计划](docs/hardware_identification_plan.md) / [实测数据分析](docs/hardware_fast_data_analysis.md)。
- [RL 部署到 STM32](docs/deployment_rl_stm32.md)：125 Hz 策略 + 400 Hz 底层、观测构造、安全回退。
- [执行器延迟测量](docs/hardware_delay_measurement.md)：架空阶跃、400 Hz 同源时间戳、T→控制步数。
- [实车测试计划](docs/hardware_test_plan.md)：拿到车后的测试优先级、每项判据与依赖顺序。
- [实车观测对齐](docs/observation_alignment.md)：38 维观测的来源、缺口与补齐判据。

## 与完整工作区的差异

整理时删除了约 13 GB 实验产物：`diagnostics/`（含 5.4 GB 轨迹 npz 与逐轮报告）、
`runs/`（TensorBoard）、`logs/`、150 余个历史 checkpoint、一次性分析脚本，以及高模
显示网格（154 MB → 14 MB；这些 geom 均为 `contype=0` 纯视觉资产，碰撞用解析几何，
动力学不变）。保留的是当前代码、演示与测试用 checkpoint、精简文档和全部测试。

## License

见 [LICENSE](LICENSE)。
