# 混合精度与局部约束操作规范

## 目录

1. 入口选择
2. YAML part 规则
3. API 局部覆盖
4. 动态 tensor op
5. 效果调优顺序
6. 验证和交付

项目完整示例和用户说明位于 `../../doc/tutorial/mixed_precision_quantization.md`，推荐配置模板位于 `../../mix_quant.yaml`。处理任何 mixed precision、局部 clamp、`const_module` 或 `quant_module` 任务时先读取项目专题。

## 1. 入口选择

优先把最终方案写成 YAML `part1/part2/...`：

- 用 YAML 同时驱动 `linger.constrain` 和 `linger.init`；
- 把 YAML 与 checkpoint、代码 revision 和指标一起归档；
- 在恢复、评估和导图时复用完全相同的 YAML；
- 只把 `const_module/quant_module` 用于快速定位、消融实验或已动态创建的 tensor op；
- API 方案确认有效后，能迁移到 YAML 的部分必须迁移。

不要把 `disable_submodel` 当作 mixed precision。可用它构造 float island 定位敏感子图，但最终部署必须证明 float/quant 边界和目标 runtime 支持。

## 2. YAML part 规则

按当前实现执行以下规则：

1. 从 trace/fusion 后、constrain/init 前的 `model.named_modules()` 获取 name。
2. 把包含 `name` 的未知顶层 dict 识别为 part；`partN` 只是推荐命名。
3. 按 exact name 或 `name + '.'` 子树前缀匹配；不要使用 wildcard。
4. 按 YAML 顺序 first-match；让各 part 子树互不重叠。
5. 为每个 part 展开完整 `quant_info` 和 `clamp_info`。当前 part 省略字段会使用内置默认值，不可靠地继承自定义全局值。
6. 用 `activate_bits` 设置 part 的常规 activation 位宽；需要区分边界时显式写 `input_bits/output_bits`。
7. 用 `clamp_weight_value` 或 `clamp_factor_value`，不要同时启用两者。
8. 保持 `qat_method/quant_method/device/platform` 为全局策略。当前不能在 part 间混用 MOM/TQT 或不同 fake-quant backend。

用生成器展开 part，减少漏字段：

```bash
python3 lnn-quant-training/scripts/generate_qat_config.py \
  --output configs/mix_quant.yaml \
  --platform venusA \
  --device cuda \
  --quant-method NATIVE \
  --qat-method MOM \
  --weight-bits 8 \
  --activation-bits 8 \
  --parts-json parts.json
```

生成后仍需核对实际 module name、位宽和平台支持，不要把配置生成成功视为部署结论。

## 3. API 局部覆盖

### `const_module`

只在 `linger.constrain` 后调用，对传入子模块及后代递归覆盖：

```python
model = linger.constrain(model, config_file=config_path)
linger.const_module(
    model.backbone.stage2,
    c_activation_val=16,
    c_weight_val=None,
    c_bias_val=None,
    c_weight_factor=5,
)
```

显式传入四个参数。静态 weight clamp 使用 `c_weight_val=<value>, c_weight_factor=None`；动态 weight clamp 使用 `c_weight_val=None, c_weight_factor=<factor>`。

### `quant_module`

只在 `linger.init` 后调用，对已存在量化器递归覆盖：

```python
model = linger.init(model, config_file=config_path)
linger.quant_module(
    model.backbone.stage2,
    c_activation_val=16,
    c_weight_val=None,
    c_bias_val=None,
    c_weight_factor=5,
    data_bits=16,
    weight_bits=8,
    bias_bits=32,
    out_bits=16,
)
```

把 `data_bits/out_bits` 分别视为 input/output bits。API 调用后再完成 calibration、统计量初始化、optimizer 构建和训练。API 修改的是 Python module 属性，不会作为配置写入 checkpoint；恢复和导图必须按相同顺序重放。

## 4. 动态 tensor op

当前 Add、Mul、MatMul、BMM、Cat、GELU、Softmax 等 QTensor op 可在第一次 forward 时动态创建，创建时读取全局 `quant_info`，不会自动应用父 module 命中的 part。

需要局部覆盖时：

1. 用代表性输入 materialize 动态 module；
2. 从 `named_modules()` 定位 `_linger_qtensor...`；
3. 对具体 module 或已包含它的父 module 调用 `quant_module`；
4. 重新稳定 MOM 状态，或按 TQT 流程刷新 scale；
5. 在恢复和导图路径中用相同 forward 和覆盖顺序重放。

优先避免大量动态 API 覆盖。它们难以审计，也容易造成 checkpoint 正常加载但实际位宽不同。

## 5. 效果调优顺序

先确定掉点阶段：

- float -> constrained：调局部 activation/weight clamp、BN/fusion 和结构；
- constrained -> QAT：调局部 input/output/weight bits、量化边界、MOM/TQT 状态和训练超参；
- QAT -> exported/runtime：检查 scale、ONNX attr、输入契约和 Thinker/runtime，不盲目续训。

按以下顺序做 mixed precision 定位：

1. 建立全局 8/8-bit baseline。
2. 一次只把一个 stage 的 activation/output 提升到 16-bit。
3. 指标恢复后在该 stage 内二分到 block/layer。
4. 分别探测 activation、weight 和边界位宽，不在一次实验同时改变 clamp、LR 和多个 stage。
5. 对敏感层做小范围 clamp sweep，例如 activation `4/8/16`、weight factor `5/7/9`。
6. 恢复不敏感层到低位宽，保留最小高精度集合。
7. 重新 QAT、严格复载、导图和目标平台验证。

优先候选包括第一层、最后一层、task head、残差/concat 汇合、LayerNorm、Softmax、attention matmul、RNN state 和大 projection。把这些当候选，不当固定结论。

每个实验记录：

- 唯一 config diff、seed、checkpoint 和代码 revision；
- float/constrained/QAT 同集指标；
- 逐层误差、饱和率、SQNR/余弦相似度；
- 实际 module 位宽/clamp dump；
- ONNX attr、模型大小、memory、latency 和平台支持。

## 6. 验证和交付

量化初始化后检查真实对象，不只检查 YAML：

- 常规模块的 input/output/weight/bias quantizer bits；
- weight `clamp_value/clamp_factor` 与 output `clamp_value`；
- tensor op 的每个 input quantizer；
- part 未命中和重叠 first-match；
- upstream output 与 downstream input 的 QTensor 边界；
- TQT threshold/scale 或 MOM initialization/scale。

导图后使用 `inspect_quant_onnx.py` 审计 bit/scale/platform。只有任务指标、ONNX 属性、Thinker 打包、memory/latency 和 runtime consistency 都满足要求时，才签收 mixed precision 方案。高位宽在 PyTorch 中有效但目标硬件不支持时，回到结构或范围优化，不给出可部署结论。
