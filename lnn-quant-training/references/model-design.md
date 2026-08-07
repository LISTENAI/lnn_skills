# 量化友好模型结构设计

## 目录

1. 设计原则
2. 推荐 block
3. 残差和多分支
4. 激活与归一化
5. Transformer、RNN 和序列模型
6. 输入、输出和动态 shape
7. 精度与硬件折中
8. 结构审计清单

## 1. 设计原则

- 从 Linger 当前注册表和目标 Thinker 平台的交集选 op。用 `linger.get_quant_ops_name()` 查本地注册能力；最终平台支持由 `$lnn-model-design` 或 `tpacker` 确认。
- 优先用 `nn.Module` 表达核心计算，例如 `nn.Conv*`、`nn.Linear`、`nn.ReLU`、`nn.MaxPool*`，让 `linger.init` 能显式替换。Tensor op 只有在当前 QTensor dispatch 和导出路径都支持时才使用。
- 让量化边界清晰：一段连续的 quantized block 比频繁 quant/dequant 往返更稳定，也更利于部署优化。
- 控制激活动态范围。避免无界激活、极端 outlier 和相差数个数量级的分支直接合并。
- 在设计阶段就固定输入 layout、rank 和动态维上限。以最大 shape 评估 activation memory。

## 2. 推荐 block

CNN 首选 `Conv -> BN -> ReLU/ReLU6` 或已经验证的融合变体。需要 fusion 时在 constrain/init 前调用一次 `linger.trace_layers(model, dummy, fuse_bn=True)`，并在恢复和导图脚本中复现相同顺序。

优先考虑：

- 小 kernel 的 `Conv1d/Conv2d`，规则 stride/padding/dilation；
- 目标平台支持的 pooling 或 `AdaptiveAvgPool2d(output_size=(1, 1))`；
- 大 projection 前先降低空间或序列维；
- 受支持的 `Linear`、`GRU/LSTM`、`LayerNorm`、`Softmax`；
- 显式 module activation，尤其是 ReLU/ReLU6/GELU/SiLU，具体可部署性再按平台核验。

避免把大量计算藏在自定义 autograd、Python control flow 或临时 `F.xxx` 链中。必须使用自定义 op 时，先做最小模型的 QAT、ONNX 和 `tpacker` 验证。

## 3. 残差和多分支

- 残差两支在 add 前尽量保持相近的数值范围、dtype 和 shape。
- 对 channel/stride 不一致的 shortcut 使用明确、可支持的 projection，不依赖隐式 broadcast。
- concat 前各分支的尺度差异过大时，量化误差通常集中在小幅值分支；可调整分支归一化、激活或 block 宽度。
- 避免长链式 add/mul/concat；合并或简化不会贡献效果的分支。
- 记录 first failing branch，而不是只比较最终 logits。

## 4. 激活与归一化

- ReLU/ReLU6 通常比无界或强非线性激活更易量化，但必须以任务指标验证。
- GELU/SiLU/Sigmoid/Tanh/Softmax 的 Linger 实现和目标平台支持可能不同；使用前检查当前 source 和导出图。
- BN 尽量与 Conv 相邻，便于 fusion。QAT 后期若冻结 BN，固定 affine 参数和 running stats，并做独立对照。
- LayerNorm 对 scale、输入范围和低方差样本敏感；不要把 epsilon、normalized shape 或 layout 的改动和位宽改动混在同一次实验里。
- 不用极大的固定 clamp 值“防饱和”；范围过大会降低有效分辨率。

## 5. Transformer、RNN 和序列模型

- 限制最大 sequence length，并在最大长度上做导出和内存 gate。
- 减少不必要的高 rank transpose/reshape 链，保持 attention 张量 layout 稳定。
- QK matmul、softmax、value matmul 和 FFN projection 是优先敏感点；先做逐段输出对比。
- 大 FFN expansion 会同时放大 weight、activation 和 workspace；若部署压力大，优先减 expansion ratio 或拆 projection。
- GRU/LSTM 的 hidden/cell scale、双向输出和变长输入都需专门验证。不要从单步随机输入结果推断长序列稳定性。

## 6. 输入、输出和动态 shape

- 模型输入尽量是 Tensor 或稳定的 Tensor tuple/dict，避免导出时依赖 Python object。
- 训练和部署采用相同的 normalize、padding value、mask dtype 和 layout。
- dynamic axes 只开放业务确实需要的维，提供 min/max/step；不要把所有维都设为 dynamic。
- 模型输出保持稳定的数量、顺序、name 和 dtype。后处理尽量放在图外，除非其 op 已验证可部署。
- 第一层直接承受输入分布，最后一层直接决定任务决策，通常是混合精度和误差定位的首批候选，但不是默认永久升位宽。

## 7. 精度与硬件折中

- 更早下采样可显著减 activation memory，但可能损失小目标或短时特征。
- 减 channel、FFN ratio 或 classifier width 能减 weight 和 DMA 压力，但需要重新训练确认容量。
- depthwise/group conv 不必然更适合目标 NPU；先确认 group、alignment 和 split 支持。
- mixed precision 只对少数敏感层使用，并同时检查输入、输出和相邻边界位宽。
- `disable_submodel` 适合定位“某段一量化就掉点”，不适合在没有部署路径证据时当最终方案。

## 8. 结构审计清单

- 所有核心算子在 Linger 注册表中有预期映射。
- 目标平台支持导出的 quant op 和位宽。
- Conv-BN fusion 顺序在训练、恢复、导图中一致。
- 无意外 in-place、隐式 broadcast 或数据相关控制流。
- 残差/concat 分支 shape 和动态范围可控。
- 第一层、最后一层、attention/softmax、LayerNorm 和大 projection 已标记为敏感候选。
- 最大输入 shape 下的 parameter、activation 和 workspace 可接受。
- dummy input 能覆盖所有导出分支，并与真实输入 dtype/layout 一致。

