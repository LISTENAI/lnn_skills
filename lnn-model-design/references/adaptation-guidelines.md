# 结构适配指南

在建议模型结构修改前，先读这个文件。

## Blocker 优先级

1. 不支持的 op，或导出后的 ONNX pattern 不被支持。
2. 目标平台不支持的 precision 或 quantization attribute。
3. 单算子参数限制：kernel、stride、dilation、group、padding、input rank、layout、dtype。
4. 单次计算内存限制：convolution input chunk、convolution weight chunk、convolution output chunk、linear/GEMM chunk、share-memory node size、workspace。
5. 总资源压力：模型参数占用的 flash/PSRAM、DMA buffer、峰值 activation memory。
6. 即使通过 packaging 之后仍存在的性能风险：PSRAM 流量过高、dynamic shape 最大值过大、过多的小 op。

## 常见结构修改方向

- 在大改网络前，先判断失败的 op 是否本质上属于 split-policy 问题：weight 过大通常优先考虑 `channel_out` split，feature map 过大通常优先考虑 `h` split，matrix overflow 则根据超限侧决定做 `M` 或 `K` split。
- 记住首轮排查时的实用 chunk 经验值：`venus` conv input 大约 `64KB` / weight 大约 `32KB`，`arcs` conv input 大约 `16KB` / weight 大约 `8KB`，`venusa` conv input 大约 `64KB` / weight 大约 `32KB`，同时 output chunk 压力也很重要。
- 不支持的 activation，优先替换成 `Relu`、`Clip`/Relu6 pattern，只有平台明确支持时才使用 `QGelu`/`QSwish`。
- 不支持的 elementwise chain，优先改成支持的 quantized op（如 `QAdd`、`QMul`、`QCat`、`QSigmoid`、`QTanh`），或在可能时融合进相邻 block。
- 优先使用 `Conv1d/Conv2d`、`Linear`、受支持的 pooling、`GRU/LSTM`、`BMM`、`LayerNorm`、`Softmax`，并确认它们是文档注明可用的 quantized form。
- 当 activation memory 是主压力时，优先减小前期 feature map：更早 downsample、降低 input resolution、减小 channel expansion、限制 dynamic shape 最大值。
- 当 DMA/weight threshold 是主压力时，优先减小 channel、拆分大 projection、把大 kernel factorize；depthwise/separable block 只能在确认目标平台支持 group/depthwise 后再采用。
- 当 convolution workspace 是主压力时，优先用更小的 kernel、受支持的 stride/dilation、通过 `--isstream` 拆 height/width，或在文档建议范围内按 `64KB` 步长调 `threshold2`。
- 尽量减少 PSRAM round trip：热点 tensor 优先留在 share memory；只有在有充分理由时才使用 `--memory node:share-mem`，并用 memory report 回证。
- 如果为了满足 conv 合法性而额外引入 pool 或 shortcut path，重新检查 runtime consistency；这类路径可能 packaging 能过，但会变成第一个 mismatch tensor。
- 当单独的 BN node 导致 runtime placement 问题或无谓增加 operator 数量时，优先考虑用 `linger.trace_layers(..., fuse_bn=True)` 做 Conv-BN fusion；但要在 `quant_init(...)` 之前执行，而且只做一次。
- 对 dynamic shape，必须显式给出 min/max/step，并审查最大值；避免无上界的 sequence length 或 image size。

## 手工尺寸估算

使用 `bytes = product(shape) * dtype_size`。对 QAT 部署，常见起始估算是 int8 activation/weight，bias/accumulator 根据文档通常按 int16 或 int32 估算。

- Input bytes：dynamic axis 展开后的最大 runtime input shape。
- 单个 op 的 weight bytes：`output_channels * input_channels/group * kernel_h * kernel_w * weight_dtype_size`。
- `Linear` weight bytes：`output_features * input_features * weight_dtype_size`。
- Activation bytes：`output tensor shape * output_dtype_size`。把大输出与 `threshold2`、`threshold3`、`threshold4` 对照。
- Total parameters：所有 initializer 之和。把它与 PSRAM/flash 预算和 resource package 约束对照。

## 推荐输出格式

对每一个建议修改，都要写清楚：

- 它解决的是哪个 blocker。
- 影响的具体 layer/op/shape。
- 预期的尺寸下降或支持性改善。
- accuracy/latency tradeoff。
- 用于验证该修改的新命令。

