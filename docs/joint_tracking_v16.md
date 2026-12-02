# v16：整机支撑倾角、真实轮轴与关节目标协调

> 说明：整理仓库时为面试演示做了裁剪。`logs/`、`diagnostics/`、`runs/` 与历史 checkpoint
> 已删除，下文的 JSON 报告名与 v15 权重路径仅记录当时的实验配置，不能直接复跑；
> 当前可运行命令见 README 与 [`joint_tracking.md`](joint_tracking.md)。

## v15最终模型复测

2026-11-03，最终4000轮`joint_tracking_pos_v15/checkpoint`，名义动力学、无推力、
保留观测噪声、高度0.27m、近静止初态、种子20000。报告为：

- `logs/joint_tracking_pos_v15_switch_diagnosis.json`：换向、停车再起步和高速切换。
- `logs/joint_tracking_pos_v15_pitch_axle_audit.json`：车身、整机质心、实际加速度与关节目标。
- `logs/joint_tracking_pos_v15_high_speed_axle_audit.json`：先站立3s，再切±2m/s。

这些是有限复现样本，不是总体成功率或唯一根因的证明。

### 车身确实出现反向倾斜，但整机质心没有反向

模型为X向前、Y向左、Z向上。正pitch将车身+Z转向+X，表示车身上方向前倾。
以轮心中点降低一个轮半径作为支撑几何参考，将整机质心到该参考的向量投影至
航向与世界竖直方向构成的平面，测量整机支撑倾角。这个参考不是力传感器测得的压力中心。
加速度由整机质心速度差分并投影到水平航向计算，未用命令正负代替实际加速度。

`reverse10`各切换首秒的均值：

| 切换 | 实际质心加速度 | 整机质心支撑倾角 | 车身pitch |
|---|---|---|---|
| 站立→+1m/s | +0.968m/s² | +5.48° | −3.29° |
| +1→−1m/s | −1.908m/s² | −10.82° | +6.40° |
| −1→+1m/s | +1.891m/s² | +10.34° | −5.28° |
| +1m/s→站立 | −1.121m/s² | −6.44° | +3.57° |

因此用户观察的“车身反着倾”有实测依据，不能归咎于显示符号。
但不能进一步断言整机质心或前后轮动作符号也反了：整机质心倾角与加速度方向相符。
当前策略通过较大的腿部共同前后摆，允许车身反向倾斜。
v15及此前的pitch奖励一直以车身零pitch为目标，协调姿态成本也以零pitch计算，
并没有明确奖励“加速时车身与整机支撑倾角协调”。这可能形成竞争目标，仍需训练/消融验证。
不把稳态行驶方向当作倾角方向：制动时加速度方向与原速度方向相反。

### 腿长相等不保证轮轴同轴，目标角和实际角均存在差异

两轮轴方向接近平行（夹角数值量级约10⁻⁶°），但两轴所在直线不同。
真实错轴距离取各轮心到另一侧轮轴直线的垂距最大值，包含前后及垂直偏移，
不会因为轮轴平行或腿长相等而自动归零。

`reverse10`中±1m/s片段，以及先站立3s再给−2m/s的末秒均值：

| 目标/实际速度 | 真实腿长差 | 真实轴线偏移 | L1−R1/L2−R2目标差 | 对应实际角差 |
|---|---|---|---|---|
| +1 / +0.96m/s | 3.72mm | 13.44mm | +3.95/+2.28° | +4.10/+2.63° |
| −1 / −0.93m/s | 0.99mm | 26.79mm | −6.31/−6.34° | −6.74/−7.13° |
| −2 / −1.79m/s | 0.19mm | 53.94mm | −12.65/−12.04° | −13.57/−13.64° |

目标角差按周期最短角差计算。MJCF对应关节的正轴方向一致，reset时两组轴点积均为1，
因此这里的L1/R1、L2/R2可以直接比较，未将镜像轴或±2π表示误认为目标不等。
目标差并非所有时候都应强制为零：驱动负载、反馈误差或主动转向可能需要不同目标。
实际轴线几何是主要约束，目标协调仅为较弱的软成本。

v15还没有解决切换摆腿：±1m/s换向轮位偏移仍可达约22.7cm。
`motion`中+2→−2m/s于11.272s触发轮位终止。
先站立3s后直接给+2m/s，于3.712s倾角终止；失败片段不能算作高速稳态能力。
直接reset即给±2m/s也分别在0.560/0.584s倾角终止，完整初态覆盖仍需验收。

## v16修改

1. **用物理支撑倾角误差替换固定零pitch误差。**
   将车身上方向与“轮轴支撑参考→整机质心”的向量投影到航向竖直平面，
   取二者的周期角差。原pitch对齐奖励、pitch连续误差成本和协调姿态成本改用该误差。
   稳态质心接近支撑正上方时仍鼓励车身接近竖直；加速时允许车身沿实际质心倾斜方向变化。
   不按速度命令设置正负pitch，不使用`atan(a/g)`作为教师角度，也不修改PPO动作。
   这是几何目标，不宣称任意瞬间倾角必须与加速度同号；完整动力学还受角动量和驱动作用影响。
2. **直接约束真实轴线偏移。**
   `wheel_axle_alignment = -HuberSquare(max(0, axle_offset−0.002)/0.010)`。
   2mm死区、10mm尺度、权重1，在所有模式固定启用。27mm偏移成本为−4，
   54mm偏移成本约−9.4。不是用更小的腿长差间接代替同轴性。
3. **较弱的关节目标协调。**
   仅站立/直行（yaw命令绝对值≤0.01）计算L1−R1、L2−R2的周期最短角差，
   2°死区、8°尺度、权重0.2，先计算每对成本再平均。
   主动转向时此成本为零，但真实轴线目标仍启用。六路动作继续独立，没有强制同目标。

保留v15各腿前后支撑位置成本，以及原速度误差、换向采样、腿长、roll、
高度、漂移、平滑、饱和和连杆范围目标。物理参数、执行器增益、观测维度和终止边界不变。
v15阶段和奖励保留，可继续复现旧模型。更强同轴目标及倾角目标可能影响跟踪、转向和抗扰，
需联合验收；权重或几何目标变化不能作为已改善的证据。

回放HUD新增：整机支撑倾角、车身与质心倾角误差、轴线偏移、轴夹角、腿长差、
四个关节目标及对应左右目标差。已打开的回放进程需要重启后才能显示。

## 验证与续训

> **2026-11-19 清理说明**：本节及后文命令中的 `scripts/train_joint_transfer.sh`、`scripts/train_joint_phased.sh`、`scripts/eval_joint_tracking.py` 已随旧脚本清理移除，命令仅作历史记录保留。训练统一入口为 `scripts/train_uz05.py`（用 `--stage` 选阶段、`--initialize-from` 指定起始 checkpoint，例如 `--initialize-from checkpoints/standup160_v14_leg_rise/checkpoint.zip --preserve-action-std`）；评估用 `scripts/eval_joint_tracking_transitions.py`。

92项测试通过，包括正pitch前倾符号、质心方向、空间变换不变性、
平行但不共线的轮轴、周期目标差、转向下目标独立性和v15相同动作下的物理轨迹回归。
从v15继承的10次更新（40960步）`joint_tracking_pos_v16_smoke`完成，正常写出模型及归一化量。
短训仍有倾角、轮位和触地终止，仅验证流程；完整v16尚未启动。

```bash
bash scripts/train_joint_transfer.sh \
  --stage joint_tracking_v16 --version joint_tracking_pos_v16 \
  --checkpoint checkpoints/joint_tracking_pos_v15/checkpoint \
  --reset-vecnormalize --preserve-action-std \
  --learning-rate 0.00003 --updates 4000 \
  2>&1 | tee logs/joint_tracking_pos_v16.log
```

## 训练后验收

```bash
# 阶跃/换向评估（脚本保留）
conda run --no-capture-output -n wheelleg-train python scripts/eval_joint_tracking_transitions.py \
checkpoints/joint_tracking_pos_v16/checkpoint \
--profiles reverse10 reverse10_backfirst stop_go10 stop_go10_backfirst motion height2_forward height2_reverse \
--episodes 5 --output /tmp/joint_tracking_v16_switch_eval.json

# 多案例固定回合
conda run --no-capture-output -n wheelleg-train python scripts/eval_joint_tracking.py \
checkpoints/joint_tracking_pos_v16/checkpoint --episodes-per-case 5 --duration 24 \
--heights .22 .27 .32 --speed 2 --cases stand forward reverse yaw_left yaw_right \
--output /tmp/joint_tracking_v16_held_eval.json
```

各结果需更换种子重复；默认只有20000，不能当作统计成功率。
优先比较存活、轮轴偏移、车身与质心倾角误差、共同摆腿幅度/持续时间，
同时检查关节目标/实际角差、真实腿长、T90、±0.05m/s稳定时间和停车漂移。

## 独立贴地起身诊断

本节从随机权重验证单项起身任务；保留现有模型能力的训练使用下一节的联合分支。

独立阶段 `joint_tracking_phase_standup` 使用原物理与六维动作接口，
全部回合从机身底部及双轮同时触地的闭链一致姿态开始（机身高度约 0.109 m），
保持 `[vx, vy, yaw, height, jump]=[0,0,0,.27,0]`。
reset 内先推进 1 秒仿真：关节用现有 PD 保持初始角，轮速目标为零，接触与重力正常生效。
此时不调用策略、不生成 PPO transition；等待完成后返回真实观测并清空执行器历史。
策略接管后全部动作来自 PPO，起身计时从接管开始，等待不占奖励、回合步数或起身宽限。
贴地初态有最多 3 秒的机身接触宽限；达到目标高度附近并脱离机身支撑后，
立即恢复接触终止，3 秒未起身则终止。该标志只改变训练终止逻辑，不给策略额外观测或动作。
高度奖励沿用恢复目标，只把尺度扩到 0.20 m，避免初始约 0.161 m 高度误差落入零梯度区。
不添加起身轨迹或教师；初始保持仅在 reset 准备阶段使用。此姿态仅验证了当前 MJCF 的几何，不代表实物硬限位已验证。

从随机权重训练，不覆盖旧模型；更新次数是实验预算，不是收敛保证：

```bash
SOURCE= PHASE=standup VERSION="standup_ground_s0_$(date +%Y%m%d_%H%M%S)" \
  bash scripts/train_joint_phased.sh --updates 1000 --save-interval 100 --seed 0
```

训练后使用 `scripts/diagnose_replay_transitions.py CHECKPOINT --profiles stand --standup ground`
或 `--standup standing`，并指定独立 `--output`、`--seeds 62000 62001 62002 --no-plots`。

台阶阶段做平移能力保留筛查时，可用 `--flat-terrain` 只把物理地形换成平地，保持检查点的观测历史、动作和归一化接口。对 `forward_04`，每个种子必须跑满 24 s，且末 5 s 中至少 95% 的速度样本落在正向目标的 ±5% 内；检查 `summary.json` 的 `positive_translation_gate_pass`，所有种子通过后才保留该检查点：

```bash
conda run --no-capture-output -n wheelleg-train python scripts/diagnose_replay_transitions.py \
  CHECKPOINT --output diagnostics/translation_retention \
  --profiles forward_04 --seeds 62000 62001 62002 --workers 1 --no-plots --flat-terrain
```
分别在名义域和 `--domain-randomization` 下验收。`standup.pass_standup` 要求完整回合、
贴地起步 3 秒内连续 0.2 秒满足站立条件，以及最后 5 秒至少 95% 同时满足：
高度误差 ≤1 cm、速度 ≤0.02 m/s、偏航角速度 ≤0.05 rad/s、roll/pitch ≤8°、
双轮支撑且机身不触地。普通站姿初态单独检查站立保持。
通过起身验收不代表保留全速度/转向能力。
回放使用 `scripts/replay_joint_tracking.py --checkpoint CHECKPOINT --case stand --body-ground-start`。

## 台阶连续前进训练

台阶任务保持整回合正向速度命令（0.2–0.6 m/s），训练单个 0.15 m 高台阶；actor 继续只用本体观测和四帧历史。15 cm 使用独立阶段 `joint_tracking_phase_motion_refine_stairs_memory4_15cm`，历史 20 cm 阶段和检查点保持原样。目标仍是速度跟踪与前向位移，不指定收腿动作或接触顺序。上一版只在二值顶面接触时给势能进展，500 次更新的检查点没有触发过该项。本轮改为连续轮心势能：轮心接近立面后，轮心抬高和朝踏面移动都会增加势能；通过台阶远沿后，水平进度保持，正常下降不产生回退势能。持续轮/底盘接触超过 0.35 s 且速度低于命令一半时保留失速代价。势能和失速项使用仿真几何/接触，仅作为训练奖励，不增加 actor 观测或规定关节动作。相比原 `stairs_memory4`，降低关节速度、动作平滑、腿长差和轮位差惩罚，并放宽倾角与轮位终止边界；机身落地、执行器/关节物理限位和高度终止仍保留。

从已通过平地正向速度筛选的 `jointtarget_smooth160` 初始化。该迁移保留 actor/critic 权重和动作标准差，使用新 Adam 与奖励归一化统计。奖励定义变更后重新起优化器和奖励归一化，避免把旧奖励尺度的状态带入新目标。先训练 500 次更新，每 100 次保留检查点；这只是实验预算，不代表台阶能力已通过：

```bash
VERSION="stairs15_wheelheight_s0_$(date +%Y%m%d_%H%M%S)"
conda run --no-capture-output -n wheelleg-train python -u scripts/train_uz05.py \
  --stage joint_tracking_phase_motion_refine_stairs_memory4_15cm \
  --command-sampling original \
  --initialize-from checkpoints/jointtarget_smooth160_s0_20261116/checkpoint \
  --preserve-action-std --updates 500 --rollout-steps 512 --batch-size 512 \
  --num-envs 8 --vec-env subproc --device cpu \
  --learning-rate 0.00002 --disable-adaptive-lr --entropy-coef 0.0005 \
  --save-interval 100 --version "$VERSION" --seed 0
```

对每个 100 次更新的检查点分别运行台阶固定速度评估和无障碍平地保留门槛。台阶评估覆盖本次默认回放的 0.3 m/s（seed 20000）以及 0.4 m/s 多种子；平地评估加 `--flat-terrain`。只有轮子顶面支撑/越障、越障后速度恢复，且所有种子的平地正向跟踪硬门槛仍通过，才保留该检查点：

```bash
CHECKPOINT="checkpoints/$VERSION/checkpoint_iter_100"
conda run --no-capture-output -n wheelleg-train python scripts/diagnose_replay_transitions.py \
  "$CHECKPOINT" --output "diagnostics/${VERSION}_stairs03_iter100" \
  --profiles stairs_forward_03 --seeds 20000 --workers 1 --no-plots
conda run --no-capture-output -n wheelleg-train python scripts/diagnose_replay_transitions.py \
  "$CHECKPOINT" --output "diagnostics/${VERSION}_stairs_iter100" \
  --profiles stairs_forward_04 --seeds 62000 62001 62002 --workers 1 --no-plots
conda run --no-capture-output -n wheelleg-train python scripts/diagnose_replay_transitions.py \
  "$CHECKPOINT" --output "diagnostics/${VERSION}_flat_iter100" \
  --profiles forward_04 --seeds 62000 62001 62002 --workers 1 --no-plots --flat-terrain
```
台阶报告中的 `stair_traversal.traversal_pass` 要求回合跑满、机身前进超过台阶末端至少一个轮半径、双轮曾同时获得台面支撑，且末 5 秒速度门槛通过；`positive_translation_gate_pass` 仍是独立平地保留条件。

## 原模型增加贴地起身能力

`REFINE_TARGET=standup160` 必须从 `joint_tracking_phase_motion_refine_jointtarget160`
继承，或从同一联合阶段续训。actor 44 维、critic 特权量 56 维、总观测 100 维和动作 6 维均不变；
命令范围仍为 vx ±1.6 m/s、yaw ±0.75 rad/s、height 0.24–0.30 m。
继承全部网络权重及动作标准差；首次进入联合阶段重建 Adam 和奖励 RMS，同阶段续训保留它们。

默认 `STANDUP_SAMPLING=frames`：并行环境数须为 4 的倍数，rank%4==0 的环境采集贴地任务，
其余环境遍历原 `phased_motion_height160` 完整循环。8 个环境仍为原来的采样维度，
其中 2 个固定贡献起身帧、6 个贡献原任务帧，每个 rollout 帧比例固定为 25%/75%。
短起身回合自动重置后仍采集起身，不会被 24 秒的普通回合稀释。
旧 `STANDUP_SAMPLING=episodes` 保留每五次 reset 一次贴地的分布用于复现；
已完成的 1000 次更新中，其起身实际仅占约 0.30% 训练帧，贴地评估 0/6 通过，不应继续作为默认配置。
贴地回合 0–6 秒保持零速度和 0.27 m 高度；仍须在 3 秒内站起。
6 秒后轮换站立、高度变化、正反平移、左右旋转和四象限融合运动，20 秒停车。
原奖励权重不变；仅贴地回合把高度进展势函数上限由 2 扩到 6，
使约 0.161 m 的初始高度误差有梯度。普通回合的奖励与物理执行保持原样。
没有教师、起身轨迹、残差或部署时辅助控制。

```bash
PHASE=motion_refine REFINE_TARGET=standup160 SPEED_MAX=1.6 \
SOURCE=checkpoints/jointtarget_smooth160_s0_20261116/checkpoint \
VERSION="joint_standup160_s0_$(date +%Y%m%d_%H%M%S)" \
  bash scripts/train_joint_phased.sh --updates 1000 --save-interval 100 --seed 0
```

默认训练后在名义和随机化物理域、三个固定种子下分别运行原运动门槛、真实高度命令门槛、
强制贴地站起和普通初态站立保持。原能力评估强制使用普通初态，贴地任务单独计分。
门槛未通过时保留结果并返回失败；运行完成或单项起身通过均不表示整体策略可替换原模型。
