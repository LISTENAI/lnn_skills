# 量化效果不达标时的优化策略

## 目录

1. 先定义问题
2. 四阶段误差定位
3. 训练和统计量修复
4. Clamp 和量化参数调优
5. 混合精度与局部隔离
6. 蒸馏和损失设计
7. 结构修改
8. 推荐实验顺序
9. 停止条件

## 1. 先定义问题

先回答以下问题，再改配置：

- 掉点发生在 float -> constrained、constrained -> QAT，还是 QAT PyTorch -> exported/runtime？
- 是全局平均下降，还是集中在某类、长度、信噪比、分辨率或边界样本？
- 指标差是否超过事先定义的 budget？
- loss 不收敛、checkpoint 复载不一致、还是只在 `eval()`/导图后下降？

使用相同 golden inputs 分别保存 float、constrained、QAT outputs，运行 `compare_outputs.py`。最终输出相近不代表中间层都安全，但可先排除整体 pipeline 错配。

## 2. 四阶段误差定位

### A. Pipeline 一致性

逐项确认 model revision、checkpoint 类型、fusion 顺序、YAML、禁用列表、输入 layout/dtype/range、预处理、后处理和 `eval()` 状态。先解决 `missing_keys/unexpected_keys`，不要用 `strict=False` 继续实验。

### B. 约束阶段

若 constrained model 已掉点，优先检查 clamp 过紧、BN/fusion、极端权重和激活分布。此时继续 QAT 通常只会增加变量。

### C. QAT 阶段

若进入 QAT 才掉点，检查：

- optimizer 是否在 `linger.init` 后重建；
- MOM 的 `.is_init/running_data/scale` 是否有效；
- TQT 的 `learning_data` 是否在 optimizer 中、校准是否只执行一次；
- 学习率是否过大、训练是否过短；
- train/eval 切换和 BN running stats 是否稳定；
- 第一层、最后一层、残差合并、LayerNorm/Softmax 和大 projection 是否为高误差点。

### D. 导图/runtime 阶段

若 QAT PyTorch 达标但部署不达标，停止盲目续训。检查 ONNX quant attr、输入 name/dtype/shape、dynamic axes、导出时 scale、Thinker 转换、first mismatch tensor 和 runtime preprocessing。

## 3. 训练和统计量修复

按以下低风险顺序尝试：

1. 降低 QAT learning rate，常见起点为 float LR 的 `0.1x`，必要时进一步降低。
2. 增加 warm-up 或 QAT epoch；同时观察 validation，不以训练 loss 下降代替泛化提升。
3. 从最佳 constrained checkpoint 重新初始化，而不是从较差或过拟合的 float checkpoint 开始。
4. MOM 使用覆盖真实分布的训练 batch 初始化并稳定 running stats；检查长尾场景是否缺失。
5. TQT 用一个代表性 batch 初始化，再确认 `learning_data` 有梯度且 optimizer 持有它。
6. 检查 BN：先保持正常训练，稳定后再做冻结对照；不要同时改 fusion、BN 冻结和学习率。
7. 对梯度异常使用 gradient norm 监控；只有确认 exploding gradient 后才裁剪。

## 4. Clamp 和量化参数调优

Clamp 是分辨率与饱和率的折中：范围过小会截断，范围过大会浪费量化格点。

- activation 从当前值做小范围对数或倍数 sweep，例如 `4/8/16`，逐层或按 stage 观察；
- weight `clamp_factor_value` 可围绕默认 `7` 做小范围 sweep；
- 对明显 outlier layer 优先局部 override，不先放大全局范围；
- 每次同时记录任务指标、输出 SQNR/余弦相似度和部署支持性；
- `a_strategy/w_strategy/is_perchannel/is_symmetry` 在当前代码中主要被保存为配置属性，不要假设改变它们必然切换了完整算法路径。以 source、测试和实际输出为证据。

如果 scale 大量等于 1、非正、非有限，或 MOM `.is_init` 为假，先修复初始化/前向覆盖问题。

## 5. 混合精度与局部隔离

执行本节前读取 `mixed-precision.md`。最终方案优先写入完整 YAML `partN`；`const_module/quant_module` 用于快速定位或动态 tensor op，并记录恢复/导图时的重放顺序。

使用二分或逐 stage 实验定位敏感子图：

1. 将一个 stage 临时设为更高 activation/output/weight bits，其他保持基线；
2. 若指标明显恢复，继续缩小到具体 block/layer；
3. 恢复不敏感层到低位宽；
4. 用目标平台能力和 `tpacker` 验证最终组合。

约束阶段使用 part `clamp_info` 或 `const_module` 做局部 activation/weight range sweep；QAT 阶段使用 part `input_bits/output_bits/weight_bits` 或 `quant_module` 做位宽探测。不要在同一次实验同时改变 stage、位宽、clamp 和学习率。

优先候选通常包括第一层、最后一层、检测/分割 head、LayerNorm、Softmax、attention matmul、残差汇合点和极窄 bottleneck。

`disable_submodel` 可作为诊断对照：如果禁用某段后指标恢复，说明问题位于该段或量化边界。但禁用会引入 float island，最终能否部署必须单独证明。

## 6. 蒸馏和损失设计

当基础 QAT 已正确但仍略低于目标时，可用 frozen float model 作 teacher：

- logit distillation：分类/序列输出对齐；
- feature distillation：只选少量高误差 block，避免损失项过多；
- task loss 始终保留，蒸馏权重做独立 sweep；
- teacher 和 student 使用同一输入与预处理；
- 不让 teacher 进入 `linger.init`。

蒸馏只能补偿可学习误差，不能修复导出属性错误、未初始化 scale 或 runtime 不一致。

## 7. 结构修改

只有前述问题排除后再改结构：

- 用 ReLU/ReLU6 或目标平台已验证的激活替换敏感且不友好的激活；
- 简化长 elementwise chain 和频繁 quant/dequant 边界；
- 平衡残差/concat 分支的范围，去掉隐式 broadcast；
- 缩小极端 FFN expansion、大 classifier 或过宽 projection；
- 让 Conv-BN 相邻并可融合；
- 更早下采样以控制 activation，但对小目标/细粒度任务做专项回归；
- 限制 dynamic shape 最大值，针对真实上界重新训练和验证。

结构变化后必须重跑 float baseline、export preflight、constrain 和 QAT，不能沿用旧结论。

## 8. 推荐实验顺序

| 优先级 | 实验 | 目的 | 进入下一步的证据 |
| --- | --- | --- | --- |
| P0 | 同 pipeline 复测 | 排除评测错配 | float/QAT 可重复 |
| P0 | checkpoint 状态审计 | 排除未初始化/错误复载 | scale 和状态正常 |
| P0 | 导图属性审计 | 区分训练与导出问题 | quant attr 完整 |
| P1 | LR/epoch 单变量调整 | 稳定优化 | 曲线改善且验证集提升 |
| P1 | clamp 小范围 sweep | 平衡饱和与分辨率 | 局部误差和主指标改善 |
| P1 | stage 级高精度/disable | 定位敏感区域 | 能稳定复现恢复 |
| P2 | layer 级 mixed precision | 最小化高精度范围 | 达标且平台可支持 |
| P2 | 蒸馏 | 补偿剩余可学习误差 | 多次 seed 稳定改善 |
| P3 | 结构调整 | 消除根本敏感模式 | 新 float/QAT/部署闭环 |

每个实验只改变一个主要变量，保留 config diff、seed、checkpoint 和结果表。没有证据的“大范围一起调”不可作为结论。

## 9. 停止条件

满足以下任一条件时停止继续训练，转向对应问题：

- float 或 constrained baseline 本身不可复现：修复数据/评估工程；
- checkpoint 严格加载失败：修复结构和权重契约；
- ONNX 缺失预期 quant op/attr：修复导图路径；
- QAT PyTorch 达标但 Thinker first tensor mismatch：进入 runtime/toolchain triage；
- 只有硬件不支持的高位宽才能达标：重新设计结构或重新协商精度目标；
- 多轮单变量实验无稳定提升：回到模型容量、数据和标注质量，而不是继续随机 sweep。
