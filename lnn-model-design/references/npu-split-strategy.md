# NPU 拆分策略

当 `tpacker` 或 runtime 行为提示模型已经超过单次计算限制，而正确修复方式可能是“有意识的 split strategy”而不是彻底重写结构时，读取这个文件。

## 通用原则

- 当 toolchain/runtime 支持时，优先考虑 internal split，而不是 external split。internal split 通常能减少重复 input reload，也能减少显式 output stitching。
- external split 表示原始 op 被拆成多个更小 op，这通常会重复加载 input，并需要显式的 output concat 或 stitching。
- 当 output 必须放在 `psram` 中时，很多 kernel 还需要额外的 share-memory temporary output buffer；这类情况可能 packaging 能过，但 runtime cost 会明显上升。
- 如果 split 依赖按 height 分块，尽早检查 divisibility 和 shape legality。有些场景需要交换或重解释 `h`/`w`，也有些场景本身就是不支持的。
- 较大的 `iqAdd` / `iqCat` / 类似 CPU-style op 即使允许走 PSRAM，也仍要承担数据搬运成本，而且通常要求对齐的 DMA 地址。

## 平台起始经验值

做模型审计时，可先把这些数值视为首轮排查用的 single-compute limit：

| Platform | Conv input chunk | Conv weight chunk | 其他关键限制 |
| --- | --- | --- | --- |
| `venus` | 约 `64KB` | 约 `32KB` | GEMM left matrix 约 `64KB`，right matrix 约 `32KB`；transpose direct path 约 `64KB`；SRAM 约 `640KB` |
| `arcs` | 约 `16KB` | 约 `8KB` | GEMM left matrix 约 `8KB`，right matrix 约 `16KB`；transpose direct path 约 `16KB`；SRAM 约 `384KB` |
| `venusa` | 约 `64KB` | 约 `32KB` | conv output chunk 也是实用限制，约 `64KB`；GEMM 两侧都约 `64KB`；SRAM 约 `384KB` |

当 live source 或 memory report 与这些经验值冲突时，以 live source 和 memory report 为准。

## Convolution / Pooling 经验规则

### weight 过大

当对齐后的 weight 超过平台 chunk limit：

- 优先沿 `channel_out` 拆分
- 保证每个子 op 的对齐 weight chunk 都低于平台 weight limit
- 对 external split，要预期 repeated input load
- 对 external split，也要预期 output stitching 成本

这通常是大 pointwise conv 或后期大 channel conv 的第一选择。

### input tile 过大

当对齐后的 input data 超过平台 input chunk limit：

- 优先沿 `h` 拆分
- 验证拆分后仍满足 kernel/stride/pad legality，以及任何 output divisibility 规则
- 如果 `h` split 仍无法满足约束，再判断 `h/w` reformulation 是否合法；否则把该 op 视为当前形式下不支持

这通常是前期高分辨率 conv 和部分 pooling path 的第一选择。

### input 和 weight 同时超限

组合使用两种策略：

- 用 `channel_out` split 降 weight chunk size
- 用 `h` split 降 input chunk size
- 调试时保持 flag 和 memory placement 稳定，因为 output placement 会明显改变 temporary-space 行为

### 重要例外

- `conv1d` 常常可视作 `h=1` 的 `conv2d`，但有些平台不支持 `conv1d` 做 input-side split。
- depthwise conv 和某些 pooling-style kernel 往往有更严格的 split 支持约束，不要默认普通 conv 规则完全适用。
- 在 `arcs` 上，projection shortcut 和 pool path 需要额外验证，因为 runtime placement 约束更紧。
- 在 `venusa` 上，packaging 期间 output chunk size 往往和 input/weight size 一样重要。

## Matrix / Linear / GEMM 经验规则

当 matrix-like op 超过单次计算限制：

- 如果 left matrix 过大，沿外部维度 `M` 拆分
- 如果 right matrix 过大，沿内部维度 `K` 拆分
- 这两种拆分彼此独立；组合拆分会让 output buffering 更难预测
- 在 `venus` 上，要确认 right-side split divisor 合法；不可整除的 `K`/`col2` 风格 split 可能导致错误结果

对模型设计的含义：

- 大 classifier 和大 projection，往往优先通过减 channel width 来修复
- 如果某个 linear block 只是轻微超限，threshold tuning 可能就够了
- 如果超限很多，就该重设 projection width 或 stage width

## Transpose 经验规则

- 只有当对齐后的 input/output size 都低于平台 direct-path limit 时，才使用 direct transpose。
- 否则优先沿 `M` 拆分。
- 高 rank transpose 的支持范围比 2D 更窄；很多 3D/4D 场景只有在化简成特殊形式后才可用，尤其是 `axis[0] == 0` 时。
- 不要把 transpose 当成免费操作；大 transpose chain 经常会主导 share-memory 压力。

## PSRAM / CPU-style op

对较大的 `iqAdd` / `iqCat` 一类 CPU-style op：

- 允许走 PSRAM spill 的场景是存在的
- 地址尽量 4-byte 对齐，最好 32-byte 对齐，便于 DMA
- 每次 PSRAM bounce 都会增加搬运成本；只有当结构修改代价更大时，才用它来勉强通过部署

## 在适配过程中的使用方法

1. 识别 first failing op 或主导的 memory bucket。
2. 把问题分类成 input-chunk、weight-chunk、output-chunk、workspace 或 runtime placement。
3. 决定修复方式属于哪一类：
   - architecture shrinkage
   - operator replacement
   - threshold tuning
   - stream split
   - explicit op splitting
4. 重新跑 `tpacker`，并保留新的 memory report。
5. 如果 packaging 通过了，但 runtime 或 consistency 失败，把 split policy 视为可疑项，并准备 author handoff bundle。

