# 完整量化训练流程

## 目录

1. 输入与验收契约
2. 环境和可重复性
3. 浮点基线
4. 导图预检
5. 约束训练
6. QAT 初始化
7. 校准策略
8. QAT 微调
9. 评估和 checkpoint
10. 推荐代码骨架
11. 阶段 Gate

## 1. 输入与验收契约

开始前固定以下信息：

- task 和主指标，例如 accuracy、F1、mAP、WER、PESQ 或自定义业务指标；
- float baseline 和最大允许下降，必要时同时定义关键子集指标；
- 输入数量、name、dtype、layout、静态 shape 或每个动态维的 min/max/step；
- 训练、验证和部署预处理，包括 normalize、padding、mask 和后处理；
- Linger platform 名称、目标部署平台、weight/activation/bias 位宽；
- latency、SRAM/PSRAM、模型大小等部署约束；
- float checkpoint、代码 commit、依赖版本和随机种子。

用绝对差和相对差同时汇报，例如 `qat_acc - float_acc` 和相对下降百分比。不要用训练集结果签收。

## 2. 环境和可重复性

记录 Python、PyTorch、Linger、ONNX 和 CUDA 版本。固定 Python/NumPy/PyTorch 随机种子；需要严格复现时再启用 deterministic algorithm，并记录由此产生的性能影响。

确认 config 中的 `device` 与模型、dummy input 和训练数据一致。CPU 调试使用 `quant_method: NATIVE`；CUDA 路径使用当前项目实际支持并已测试的实现。每次实验保存完整 YAML，不只记录少量 override。

## 3. 浮点基线

1. 用最终部署预处理训练或加载 float 模型。
2. 在固定验证集上复测，不直接信任历史日志。
3. 保存 `float_best.pt`、metric JSON 和一小组 golden inputs/outputs。
4. 对模型执行基础数值检查：参数和输出无 NaN/Inf，样本范围与预期一致。
5. 记录每个模型输入的真实范围和 shape；图像、语音和序列模型都不要只记录 nominal shape。

## 4. 导图预检

在完整约束训练和 QAT 前做一次最短预检：

1. 重建模型并加载 float checkpoint。
2. 如需 fusion，调用一次 `linger.trace_layers(model, *dummy_inputs, fuse_bn=True)`。
3. 调用 `linger.init(model, config_file=...)`。
4. 用真实 shape 做一次 forward，使量化器和动态创建的 QTensor op 就位。
5. 调用 `linger.onnx.export`，再运行 `inspect_quant_onnx.py`。
6. 有 Thinker 时立即跑一次 `tpacker`。

此阶段允许使用短数据或随机权重，目标是尽早暴露不支持的结构、动态控制流和导出问题。

## 5. 约束训练

推荐顺序：

1. 创建 float model，加载 `float_best.pt`。
2. 将 model 和 dummy input 放到 config 指定 device。
3. 需要 Conv-BN/activation tracing 时，调用一次 `linger.trace_layers` 并保存返回的 adapter 或 fusion 记录。
4. 调用 `linger.constrain(model, config_file=..., disable_module=..., disable_submodel=...)`。
5. mixed precision 或局部 clamp 最终方案优先通过同一 YAML 的完整 `partN` 应用；API sweep 在此后调用 `const_module`，并记录恢复时的重放顺序。
6. 重建 optimizer 和 scheduler。
7. 用 float 学习率或较小学习率做短周期微调，按验证指标保存 `constrained_best.pt`。
8. 与 float baseline 比较。如果约束阶段已明显掉点，先优化 clamp/结构，不进入 QAT 掩盖问题。

默认起点可使用 activation `[-8, 8]`、weight `mean(abs(weight)) * 7`，但它们只是起点。根据激活分布、任务和实测饱和情况调整。

## 6. QAT 初始化

最直接的路径是在已完成约束训练且仍在内存中的 model 上调用 `linger.init`，这样业务参数会保留。恢复式路径必须按训练时完全相同的顺序重建：

```text
build float model
-> trace_layers（若训练时使用）
-> constrain/init 到匹配结构
-> load matching state_dict strictly
-> rebuild optimizer
```

从 constrained checkpoint 进入 QAT 时：

1. 调用 `linger.init(model, config_file=...)` 替换成量化模块。
2. 如需重新加载 constrained checkpoint，检查严格加载结果；当前 `init` 会为 float checkpoint 补齐量化器自身状态，但业务权重仍应严格匹配。
3. 在 `linger.init` 之后创建 optimizer，确保 TQT 的可学习 `learning_data` 被纳入 optimizer。
4. mixed precision 最终方案优先由同一 YAML 的完整 `partN` 应用；API sweep 在此后调用 `quant_module`，并在 calibration/首次统计和 optimizer 创建前完成。
5. 保存一次 `model.named_modules()` 和实际 quantizer 位宽/clamp 摘要，确认预期层已替换、part 已命中、禁用层未替换。

不要在 optimizer 创建之后再调用 `linger.init`。

## 7. 校准策略

### MOM

当前实现通过训练 forward 更新 `running_data`，并据此计算 power-of-two scale。不要用 `linger.calibration()` 包裹 MOM forward；当前内置校准函数访问 TQT 专有的 `is_calibrate/learning_data`。

- 用若干正常训练 step 完成初始化；
- 在第一个 epoch 后运行 checkpoint 检查，确保 `.is_init` 为真、scale 为正且有限；
- 校准样本必须覆盖真实长尾，但不要为了单个异常值破坏主体分布。

### TQT

TQT 的完整流程以项目专题文档 `../../doc/tutorial/tqt_training.md` 为准。`learning_data` 是可学习参数。可在训练前选择一个具有代表性的 batch，执行一次：

```python
model.eval()
with torch.no_grad(), linger.calibration():
    model(*calibration_inputs)
model.train()
```

当前内置回调禁止同一 quantizer 被重复校准，因此不要循环多个 batch。共享模块可能在一次 forward 中被调用多次，使用前先在最小模型上验证。

使用 `NATIVE` 或 `CUDA_GS` 训练 TQT；当前 `CUDA` 路径不向 `learning_data` 返回梯度。第一个 backward 后审计非 bias 阈值梯度。每次最终验证、保存推理状态或导图前，临时将 `Quantizer` 设为 train 跑一次 no-grad forward，以当前 `learning_data` 刷新 `scale`，然后把完整模型恢复为 eval。

## 8. QAT 微调

- 从 float 阶段学习率约 `0.1x` 起步；loss 抖动时优先降学习率和延长 warm-up。
- 保留原任务 loss；必要时加入 float teacher 的 logit/feature distillation，但单独记录每项 loss。
- 先让所有层稳定，再决定是否冻结 backbone、BN 或部分 quantizer；每种策略都做单变量对照。
- 梯度裁剪只在确有 exploding gradient 证据时启用。
- 每个 epoch 记录 train loss、主验证指标、学习率、float-QAT 输出误差摘要和量化器异常数。
- best checkpoint 按用户验收主指标选择，不按训练 loss 选择。
- 在 `model.eval()` 下复测 best checkpoint；确认保存前后的指标一致。

## 9. 评估和 checkpoint

建议 checkpoint 至少包含：

```python
payload = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict() if scheduler else None,
    "epoch": epoch,
    "best_metric": best_metric,
    "quant_config_path": str(config_path),
    "model_revision": model_revision,
}
```

同时单独保存纯 `state_dict`，便于导图脚本严格加载。不要只保存整个 Python model object；它会耦合类路径和运行环境。

## 10. 推荐代码骨架

```python
import torch
import linger

device = torch.device("cuda")
config_path = "configs/qat.yaml"
dummy = torch.randn(1, 3, 224, 224, device=device)
linger.QUANT_CONFIGS.device = device  # trace_layers 使用这个全局 device

model = build_model().to(device)
model.load_state_dict(torch.load("checkpoints/float_best.pt", map_location=device))

# 只在训练方案需要 fusion 时执行一次，并在后续恢复/导图中复现。
adapter = linger.trace_layers(model, dummy, fuse_bn=True)
model = linger.constrain(model, config_file=config_path)
constrain_optimizer = build_optimizer(model.parameters(), lr=float_lr)
train_constrained(model, constrain_optimizer)
torch.save(model.state_dict(), "checkpoints/constrained_best.pt")

model = linger.init(model, config_file=config_path)
qat_optimizer = build_optimizer(model.parameters(), lr=float_lr * 0.1)

# MOM: 直接训练；TQT: 可先对一个 batch 执行一次 linger.calibration()。
train_qat(model, qat_optimizer)
torch.save(model.state_dict(), "checkpoints/qat_best.pt")
```

这只是结构顺序示例。数据加载、AMP、DDP、scheduler 和任务评估沿用业务工程实现，但每次结构替换后必须重建依赖 model parameters 的对象。若使用 DDP，先完成结构替换，再包装 distributed model。

## 11. 阶段 Gate

| Gate | 必须满足 |
| --- | --- |
| Float | 指标可复现；输入和预处理已固定 |
| Export preflight | Linger ONNX 可生成；预期 quant op 存在 |
| Constrain | 指标下降在预算内；无 NaN/Inf |
| QAT init | 预期模块已替换；checkpoint 严格匹配；optimizer 已重建 |
| QAT | best 指标达标；量化器状态有效；复载结果一致 |
| Export | checker 和量化属性审计通过；输入输出契约正确 |
| Deploy | 目标平台 packaging、memory 和 consistency 通过 |
