# Toolchain 信息来源

当你需要定位当前 LNN toolchain 的实际能力边界时，读取这个文件。优先从 live source/doc 提取信息，不要依赖写死的假设。

## 本地根目录

默认根目录是同时包含 `linger/` 和 `thinker/` 的目录。在当前 workspace 中，它通常就是 skill 目录的父目录。

## 主要信息来源

- 已整理的本地流程笔记：`references/workflow-playbook.md`
- 已整理的拆分策略笔记：`references/npu-split-strategy.md`
- `linger/README.md`：Linger 总览和入口链接
- `linger/doc/tutorial/support_quant_ops.md`：PyTorch op -> Linger quant op -> exported ONNX op 对照表
- `linger/doc/tutorial/quant_quick_start.md`：QAT 流程、constrain/init/export 接口、关键 quant config 字段
- `linger/doc/tutorial/export_onnx.md`：`linger.onnx.export` 的用法、opset、dynamic axes
- `thinker/docs/support_quant_ops.md`：Thinker quant op 语义、attribute、dtype 约束，以及 precision workbook 链接
- `thinker/docs/operator_precision_support.xlsx`：平台 precision 和参数支持速查表；可通过 `collect_toolchain_capabilities.py` 预览或手工查看
- `thinker/docs/thinker_packer.md`：`tpacker` 选项、硬件/内存 threshold、memory report 解读
- `thinker/docs/thinker_validator.md`：`tvalidator` consistency 流程
- `thinker/tools/tpacker/devices/*.py`：平台 SRAM/PSRAM、supported ops、supported precision
- `thinker/tools/tpacker/argument_parser.py`：当前 `tpacker` CLI 默认值和 platform 列表
- `thinker/tools/tpacker/graph_analysis/ops/**/*.py`：每个 op 的 authoritative assertion 和 workspace/weight layout 限制

## 快速发现命令

```bash
python3 lnn-model-design/scripts/collect_toolchain_capabilities.py --toolchain-root . --platform venusa --format markdown
python3 lnn-model-design/scripts/triage_gate_blocker.py --onnx model.onnx --platform venusa --tpacker-log design_gate/tpacker.log --memory-report workspace/model/model_memory_report.txt
rg -n "assert|Unsupported|not support|exceeds limit|workspace|kernel|stride|dilation|group" thinker/tools/tpacker/graph_analysis/ops
rg -n "tpacker|threshold|workspace|dma_buffer|psram|share" thinker/docs thinker/tools/tpacker
rg -n "QConv|QLinear|support|支持|quant|bits|platform" linger/doc linger/linger thinker/docs
```

## 需要抽取的能力字段

- Platform：`sram_size`、`psram_size`、DMA support、supported ops、supported precision
- Packer 默认值：`ramsize`、`psramsize`、`threshold1`、`threshold2`、`threshold3`、`threshold4`、`dma_prefetch`、`platform`
- Op support：Linger source op、Linger quant op、exported ONNX op、Thinker converted op、target-platform availability
- Precision：activation bits、weight bits、bias bits、output bits、per-channel support、platform quant mode
- Memory：最大 shape 下的 input bytes、parameter bytes、largest initializer、largest intermediate output、workspace、DMA buffer、总 PSRAM/resource size

