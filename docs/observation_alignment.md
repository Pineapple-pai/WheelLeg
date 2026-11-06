# 实车观测对齐

策略的 38 维 actor 观测里，有几块在实车上没有现成来源。这个文档记录
「从现有实车日志能组出什么、缺什么、怎么补」，配套脚本
`scripts/align_observation.py`。

## 现状（用 `/home/p/文档/fast_samples.csv` 实测）

| 块 | 宽度 | 来源 | 说明 |
|---|---|---|---|
| gravity | 3 | derived | 陀螺积分 roll/pitch 后投影重力；无绝对姿态，长时间会漂 |
| base_ang_vel | 3 | measured | IMU 角速度，需确认轴序与仿真一致 |
| heading_error_sincos | 2 | derived | yaw 由 gyro 积分；参考航向缺失时按 0 算 |
| base_lin_vel | 3 | derived | 轮速里程计代理 `r·(w_l+w_r)/2`，不含打滑与腿运动 |
| base_height_rel | 1 | missing | 需要腿长/足端高度，日志里没有 |
| base_pos_rel | 2 | derived | 对代理速度积分，会漂移 |
| terrain_preview | 3 | missing | 平地可置 0；坡道需要测距 |
| leg_joint_pos | 4 | measured | 编码器，wrap 到 [-π, π]；需核对零位与符号 |
| leg_joint_vel | 4 | measured | 编码器速度 |
| wheel_joint_vel | 2 | measured | C620 回传 |
| command | 5 | missing | 日志没记命令；影子模式必须补 |
| previous_action | 6 | missing | 日志没记上一帧动作；影子模式必须补 |

脚本输出 `obs.npz`（`t_s`, `obs`, `provenance`）和 `provenance.tsv`。

```bash
python scripts/align_observation.py --csv /home/p/文档/fast_samples.csv --out /tmp/obs_align
```

## 三个必须补齐的缺口

1. **绝对姿态**：`gravity` 靠积分会随转弯/震动漂移。上影子模式时直接把 IMU
   的 roll/pitch（或四元数）记进日志，`gravity` 就能从 derived 升到 measured。
2. **命令**：`command` 整块是 0，没法评估“策略是否理解命令”。影子模式里
   把策略输入的命令（vx, vy, yaw_rate, height, jump）原样记录。
3. **上一帧动作**：`previous_action` 是策略输出回路的一部分，缺了它观测和
   训练分布不一致。影子模式记录每拍 `action[0:6]`。

`base_height_rel` / `terrain_preview` 在平地上可以先置 0 跑通链路，坡道
场景再补测距或腿长估计。

## 判据

对齐完成的标志不是“能拼出 38 维”，而是：

- 同一段运动、同一命令下，实车与仿真的逐块 `mean/std` 相对偏差 < 20%；
- `base_lin_vel` 的符号、量纲与仿真一致（轮速代理最容易差一个系数）；
- `leg_joint_pos` 的零位与仿真 `q_nominal` 对齐，否则 `previous_action` 与
  关节偏置会整体错位。
