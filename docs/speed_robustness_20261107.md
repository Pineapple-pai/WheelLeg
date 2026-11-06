# 实机不确定量的敏感性分析（2026-11-07）

目的：在还没有实机测速带宽/延迟数据的情况下，回答“如果实机比仿真假设更差，
P3 策略会不会崩”，并给出可接受边界。全部评估用
`checkpoints/p3_precision_stratified/checkpoint`，3 个任务（stand、±0.1 m/s 阶跃），
10 个种子（66400–66409），评估口径 `--speed-lpf-tau-s` 按行注明。

## 结果

| 扰动 | stand std | ±0.1 std（正/负） | ±0.1 带内（正/负） | ±0.1 通过率 |
| --- | --- | --- | --- | --- |
| 8 ms 瞬时（诊断口径） | 2.51 mm | 2.50 / 2.49 mm | 0.940 / 0.925 | 0.67 / 0.67 |
| 测速带宽 τ=0.01 s | 1.94 mm | 1.95 / 1.91 mm | 0.985 / 0.972 | 0.90 / 0.80 |
| 测速带宽 τ=0.02 s（保守口径） | 0.64 mm | 0.65 / 0.64 mm | 1.000 / 1.000 | 1.00 / 1.00 |
| 测速带宽 τ=0.10 s | 0.86 mm | 0.86 / 0.85 mm | 1.000 / 1.000 | 1.00 / 1.00 |
| 观测噪声 ×2（宽 ±20 mm/s） | 2.97 mm | 2.98 / 2.92 mm | 0.904 / 0.875 | 0.10 / 0.00 |
| 执行器延迟 1 步（8 ms） | 3.27 mm | 3.68 / 2.69 mm | 0.813 / 0.880 | 0.00 / 0.00 |
| 执行器延迟 2 步（16 ms） | 25.4 mm | 28.1 / 29.0 mm | 0.097 / 0.095 | 0.00 / 0.00 |
| 最坏组合（τ=0.01 + 噪声×2 + 延迟 2 步） | 34.4 mm | 36.2 / 38.2 mm | 0.086 / 0.075 | 0.00 / 0.00 |

复现（示例）：

```bash
conda run --no-capture-output -n wheelleg-train python scripts/eval_new_model_training.py \
  checkpoints/p3_precision_stratified/checkpoint --output /tmp/sens \
  --launch-speeds .1 --tasks stand launch_p0.1 launch_m0.1 \
  --seeds 66400 66401 66402 66403 66404 66405 66406 66407 66408 66409 \
  --speed-lpf-tau-s 0.02 --ignore-contract
# 在命令末尾追加 --noise-scale 2.0 或 --actuator-delay-steps 1 即可复现对应行
```

## 结论

1. **测速带宽不是风险。** 即使测速环节快到来不及平均（等效 τ=10 ms，比任何真实
   估计器都快），±0.1 仍有 90%/80% 通过、带内 0.985/0.972；τ≥0.02 s 全过。
   之前担心的“带宽未知”可以放下。
2. **观测噪声是中等风险。** 噪声翻倍（±10 → ±20 mm/s）后带内降到 0.90/0.875，
   正好卡在 0.95 门槛下。若实机测速噪声确实比仿真假设大一倍，需要重标噪声模型。
3. **执行器延迟是主要风险。** 1 个控制步（8 ms）就让 ±0.1 全部不达标（std 3.7 mm），
   2 步（16 ms）出现系统性振荡（std 25–29 mm）。策略的相位裕度只够覆盖
   训练时未注入的零延迟。

## 修复尝试（150 轮延迟短训）

`scripts/uz05/env.py` 现在实现了延迟通道（`EnvParams.actuator_delay_steps` 固定值 +
`DomainRandomization.actuator_delay_steps` 每回合采样；训练默认 DR 为 0–1 步）。
用 `--version p3_delay150` 从 P3 checkpoint 续训 150 updates（5 个种子复评）：

| 条件 | clean（无额外延迟） | 延迟 1 步 | 延迟 2 步 |
| --- | --- | --- | --- |
| stand std | 1.56 mm | 2.81 mm | 12.7 mm |
| ±0.1 正/负 std | 1.58 / 1.61 mm | 2.99 / 2.44 mm | 18.8 / 20.0 mm |
| ±0.1 通过率 | 0.40 / 0.80 | 0.00 / 0.40 | 0.00 / 0.00 |

150 轮只把延迟 1 步的 std 从 3.7 mm 压到 2.9 mm，仍不达标；而且 clean 条件下的
±0.1 从 1.00 退化到 0.40（短训牺牲了精度）。**结论：100–200 轮不足以补延迟，**
要覆盖 1–2 步需要更长训练（500–1000 updates）并显式把 DR 提到 0–2 步。

## 怎么测执行器延迟

要测的是「指令发出 → 执行器真的动」的时间，它由三段组成：

1. **控制周期采样**：策略 8 ms 一拍，这一拍本身就是 1 个控制步的延迟（观测在下发前
   固定时刻采样，动作到下一个周期才生效）；仿真训练时是 0。
2. **通信**：CAN 1 Mbps，一帧约 108 µs；周期 1–2 ms。
3. **电调/电流环**：M3508 + C620 内部 1 kHz 电流环，通常 1–2 ms，含电机电气时间常数。

### 方法 1：阶跃 + 同一时钟记录（不需要额外仪器，推荐先做）

- 把机器人**架起来**（轮子空转；这里只测电机/执行器环路，不测机身，所以不要求触地）。
- 控制器以固定周期（最好 1–2 ms）下发一个电流或轮速阶跃（如 0 → 3 rad/s 或 0 → 3 A），
  保持 1 s 后再反向；同时以 ≥1 kHz 记录回读的轮速/电流值。
- 发帧前后用 `time.perf_counter_ns()` 打时间戳，保证指令和实际响应在**同一时钟**上。
- 存成 `t_s,target,actual` 三列 CSV，跑：

```bash
conda run --no-capture-output -n wheelleg-train python scripts/measure_actuator_delay.py step.csv
# 纯延迟 T = +9.1 ms（≈ 1.13 个控制步 @ 8 ms）
# 一阶时间常数 τ = 39.2 ms
```

- 重复 20 次取中位数；如果 T 的散布很大，先查 CAN 丢帧、调度抖动和电流限幅。

### 方法 2：正弦扫频（把延迟和机械惯性分开）

- 目标 = A·sin(2πft)，f = 0.5–10 Hz，每个频点至少 3–5 个周期；
- 每个频点存一份 CSV，跑 `--mode sine --freq f`；
- 纯延迟让相位随频率线性下降，机械一阶是 `−atan(2πfτ)`。脚本先用增益解出 τ，
  再从相位里扣掉 `−atan(ωτ)` 得到 T，所以两者不会互相污染。

### 方法 3：GPIO + 电流探头（要电子级归因时）

固件在发 CAN 帧的瞬间翻转一个空闲 GPIO，示波器另一路夹电机相电流（或电调电流环
输出），测 GPIO 上升沿 → 相电流开始变化的时间。这得到的是纯通信 + 电调延迟，
不含控制周期。

### 怎么判读

- **T < 1 个控制步**：实机仍然按 1 步算，因为采样-计算-下发天然占一步。
- **T ≈ 1–2 步**：正好落在敏感性分析里「1 步全挂、2 步失稳」的区间，必须用
  `--actuator-delay-steps 0 2` 重新训练，不能只靠降噪。
- **T > 2 步**：先查 CAN 丢帧/调度抖动，再考虑训练。

即使方法 3 测出 0.5 ms，也不要据此认为「零延迟」——只有把控制周期降到 4 ms 以下，
总延迟才可能低于 1 个 8 ms 步。

## 建议

1. 实机先测执行器延迟（CAN 周期 + 电机响应），这是唯一能决定风险等级的实测项；
   如果 ≤1 步（8 ms），当前主模型可用，把“延迟 1 步不达标”列为已知边界。
2. 若要覆盖 2 步：训练时加 `--actuator-delay-steps 0 2`（写入域随机化并记录进契约），
   从 P3 checkpoint 续训 500–1000 updates，用本表同款评估验收：

   ```bash
   conda run --no-capture-output -n wheelleg-train python -u scripts/train_uz05.py \
     --stage joint_tracking_startup_precision_fine --command-sampling startup_stratified \
     --checkpoint checkpoints/p3_precision_stratified/checkpoint \
     --preserve-action-std --updates 800 --rollout-steps 512 --batch-size 512 \
     --num-envs 8 --vec-env subproc --device cpu --learning-rate 0.0001 \
     --disable-adaptive-lr --entropy-coef 0.001 --save-interval 200 --seed 0 \
     --version p3_delay800 --allow-plant-change --actuator-delay-steps 0 2
   ```
3. 若实测噪声接近 ±20 mm/s：训练时把 `SensorEstimation.noise_scale` 上限从 1.2
   提到 2.0，再短训。
4. 测速带宽可维持 `--speed-lpf-tau-s 0.02` 的保守口径，不必等实测。
