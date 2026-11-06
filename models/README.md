# UZ05 训练模型

三个版本，按轮侧附加惯量（armature）区分，XML 除该值与 `meshdir` 外逐字节一致：

| 目录 | 轮 armature | 说明 |
|---|---:|---|
| `uz05_20261103_v16/` | 0.0001 | v16 6000 轮所用模型；`checkpoints/joint_tracking_pos_v16` 绑定它 |
| `uz05_20261104/` | 0.01 | 来源版本，`checkpoints/joint_tracking_pos_v16_model20261104` 绑定它 |
| `uz05_20261105_armature001/` | **0.001** | **当前默认**，`checkpoints/armature001_transfer_legacy_20261106` 绑定它 |

当前默认取自 `uz05_20261105_armature001/uz05_rl.xml`：在用户提供的新版模型上，仅把左右轮轴
附加惯量从 0.01 改为 **0.001 kg·m²**，作为待标定候选。减速比、电机力矩映射、阻尼、
云台 COM/惯量及其它物理设置保持不变，依据见[轮侧惯量说明](../docs/wheel_armature001_20261105.md)。

显示网格统一复用 `uz05_20261104/meshes/stl/`（整理仓库时按视觉几何降采样，
`contype=0`，不参与碰撞与动力学）。环境加载时会把源平面替换为环境地面，并裁去纯视觉网格；
源 XML 不被改写。保持闭链 Reset 投影，XML 的 stand keyframe 不自动替换训练 Reset。
训练控制器使用自身电流/力矩限幅，不把 XML 堵转上限当作额定输出。

checkpoint 按模型 XML 哈希绑定，改变 armature 后不能直接同模型续训，也不应改写旧契约。
复现 0.01 权重需在启动 Python 前指定模型：

```bash
export UZ05_MODEL_XML="$PWD/models/uz05_20261104/uz05_rl.xml"
```

新开终端默认使用 0.001；已导出该变量时执行 `unset UZ05_MODEL_XML` 恢复默认。
历史训练结果对应当时模型，不自动成为 0.001 版本的成绩。
