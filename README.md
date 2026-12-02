# WheelLeg · UZ-05 轮腿机器人强化学习

基于 MuJoCo 的 UZ-05 两轮轮腿机器人纯 PPO 控制策略，支持平移、原地/行进转向与腿长（机身高度）调节。

## 模型能力与量化指标

当前默认回放模型为 `checkpoints/jointtarget_smooth160_s0_20261116/checkpoint`（训练范围：线速度 `±1.6 m/s`、转向 `±0.75 rad/s`、机身高度 `0.24–0.30 m`，平滑加速度参考 `0.8 m/s²`；不含贴地起身与台阶地形）。

基于 `diagnostics/jointtarget_smooth160_s0_20261116_eval/`（45 组动作剖面 × 3 随机种子，单回合 24 s，含观测噪声）：

| 测试项目 | 名义物理域 | 域随机化（质量/摩擦/增益/延迟） | 典型稳态误差（末 5 s） |
|---|---|---|---|
| **整套 45 剖面 24 s 存活率** | **135/135 (100%)** | **135/135 (100%)** | 全程无倾倒 / 触地终止 |
| **原地站立与恢复**（`stand` / `recover`） | 严格门控 **9/9 (100%)** | 严格门控 **9/9 (100%)** | 速度 RMSE `0.003 m/s`，高度 MAE `0.7–1.2 mm`，Pitch RMS `0.54°` |
| **复合弧线运动**（`±1.6 m/s` + `±0.75 rad/s`） | 严格门控 **12/12 (100%)** | 严格门控 **11/12 (91.7%)** | 速度 RMSE `0.014 m/s`，转向 MAE `0.013 rad/s`，速度带内占比 **100%** |
| **复合弧线运动**（`±0.8 m/s` + `±0.75 rad/s`） | 严格门控 **9/12 (75.0%)** | 严格门控 **9/12 (75.0%)** | 速度 RMSE `0.010 m/s`，转向 MAE `0.012 rad/s`，速度带内占比 **100%** |
| **高速平地直行**（`0.8–1.6 m/s`） | 存活 **100%** | 存活 **100%** | 速度 RMSE `0.017–0.027 m/s`（`1.2–1.6 m/s` 启动时存在 `5–13 mm` 高度下沉） |
| **高度保持（±5 mm 容差，全 411 分段）** | **399/411 (97.1%)** | **400/411 (97.3%)** | 多高度 `0.24 / 0.27 / 0.30 m` 站立稳态高度误差 `< 1 mm` |

> **说明**：严格门控要求末 5 s 内 **≥95% 样本同时满足** `±5%` 速度带、转向带、`±5 mm` 高度带且侧向速度 RMS `≤0.05 m/s`。该模型为平滑命令参考训练，直接给大阶跃（无 `0.8 m/s²` 斜坡）会导致前倾触地，键盘/自动回放默认已开启平滑参考。

## 环境准备

需要 conda 环境 `wheelleg-train`（Python 3.10 + MuJoCo 3.15）：

```bash
conda create -n wheelleg-train python=3.10 -y
conda run -n wheelleg-train pip install -r requirements.txt
```

## 交互式键盘回放

```bash
UZ05_MODEL_XML=models/uz05_20261107_radius060_original/uz05_rl.xml \
conda run --no-capture-output -n wheelleg-train python scripts/replay_joint_tracking.py \
  --checkpoint checkpoints/jointtarget_smooth160_s0_20261116/checkpoint \
  --case stand --speed 0.8 --yaw-rate 0.75 --keyboard
```

> 运行前请先点击 MuJoCo 窗口使其获得焦点；键盘控制只在倒下或按 `R` 时重置，切换命令不会重置机器人。

### 键盘按键说明

| 按键 | 功能 |
|---|---|
| `W` / `S` | 按住前进 / 后退（松开归零） |
| `A` / `D` | 按住左转 / 右转，可与 `W`/`S` 组合（松开归零） |
| `Q` / `E` | 按住升高 / 降低腿长（松开保持当前高度） |
| `3` / `4` | 单步微调腿长（`+0.01 m` / `-0.01 m`） |
| `1` / `2` | 固定档位：前进 / 后退 |
| `5` / `6` | 固定档位：原地左转 / 右转 |
| `7` | 固定档位：原地站立 |
| `-` / `+` | 调节目标速度上限 |
| `R` | 重置回合 |

## 自动演示 / 导出视频

```bash
# 依次回放站立、前进、转向、复合运动与变高度动作
UZ05_MODEL_XML=models/uz05_20261107_radius060_original/uz05_rl.xml \
conda run --no-capture-output -n wheelleg-train python scripts/replay_joint_tracking.py \
  --checkpoint checkpoints/jointtarget_smooth160_s0_20261116/checkpoint \
  --case suite --once

# 无显示器环境导出 MP4
UZ05_MODEL_XML=models/uz05_20261107_radius060_original/uz05_rl.xml \
conda run --no-capture-output -n wheelleg-train python scripts/replay_joint_tracking.py \
  --checkpoint checkpoints/jointtarget_smooth160_s0_20261116/checkpoint \
  --case suite --once --video /tmp/uz05_replay.mp4
```
