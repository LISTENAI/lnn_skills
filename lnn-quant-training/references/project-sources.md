# 当前项目事实来源

需要确认 API、默认值或支持范围时，按以下顺序读取当前 checkout。

## 核心入口

- `linger/__init__.py`：公开 API。
- `linger/initialize.py`：`constrain`、`init`、`const_module`、`quant_module`、calibration、disable、mixed precision 匹配和应用顺序。
- `linger/config.py`：YAML 字段、默认值、enum 解析和 part 识别。
- `linger/layer_tracer.py`：Conv-BN/activation tracing、checkpoint adapter 和调用顺序。
- `linger/quant/quantizer.py`：MOM/TQT 状态、scale、clamp、train/eval 行为。
- `linger/quant/calibrate_funs.py`：内置校准函数及单次校准限制。
- `linger/quant/ops/qconfig.py`：module 和 tensor op 注册表。
- `linger/quant/ops/qmodule/`、`linger/quant/ops/qtensor/`：各算子真实实现和 symbolic export。
- `linger/onnx/export.py`：导出、参数整数化、Dequant 插入、类型标注和 checker。

## 教程与测试

- `doc/tutorial/quant_quick_start.md`：两阶段训练概览和基础字段。
- `doc/tutorial/quant_advanced_guide.md`：disable、校准和 YAML 示例；与 source 冲突时以 source 为准。
- `doc/tutorial/tqt_training.md`：当前 TQT 的配置、校准、训练、监控、恢复和完整导图流程。
- `doc/tutorial/mixed_precision_quantization.md`：YAML part、子模块 API、动态 tensor op 和效果调优完整流程。
- `mix_quant.yaml`：完整 mixed precision 配置模板；module name 需要按业务模型替换。
- `doc/tutorial/export_onnx.md`：导出、dynamic axes 和 `torch.no_grad()`。
- `doc/tutorial/support_quant_ops.md`：文档化 op 表；用注册表补充核对。
- `test/test_alexnet.py`：float、constrain、QAT、export 的端到端示例。
- `test/test_high_precision_linear.py`：16/32-bit quantizer 和导出行为。
- `mix_quant.yaml`：当前 mixed precision part 示例。

## 快速检查命令

```bash
rg -n "@register_qmodule|@register_qtensor_op" linger/quant/ops
rg -n "class QuantInfo|class ClampInfo|class QuantConfig" linger/config.py
rg -n "def calibration|def constrain|def init|def const_module|def quant_module|def disable" linger/initialize.py
rg -n "def export|generate_onnx_qparam_dict" linger/onnx/export.py
pytest -q test/test_high_precision_linear.py test/test_gelu_swish.py
```

部署能力不在 Linger 单仓库内完成证明。需要平台 op、precision、memory、`tpacker` 或 `tvalidator` 结论时，使用同级 `$lnn-model-design` skill 和实际 Thinker checkout。
