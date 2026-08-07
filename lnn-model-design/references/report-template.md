# 评估报告模板

最终报告或迭代报告使用这个结构。

## 结论

- Status: PASS / BLOCKED / NEEDS TOOL RUN / NEEDS CUSTOMER INPUT
- Target platform:
- Model artifact/source:
- Input shape and dynamic maxima:
- Evidence level: tvalidator / tpacker / ONNX static / manual estimate

## 兼容性矩阵

| Area | Result | Evidence | Notes |
| --- | --- | --- | --- |
| Linger quant/export ops | PASS/FAIL | doc/script/log | |
| Thinker platform ops | PASS/FAIL | capability scan/tpacker | |
| Precision support | PASS/FAIL | xlsx/doc/assertions | |
| Per-op constraints | PASS/FAIL | source assertions/tpacker | |
| Parameter size | PASS/FAIL | ONNX/script | |
| Input/activation size | PASS/FAIL | ONNX/memory report | |
| Workspace/DMA/PSRAM | PASS/FAIL | tpacker memory report | |
| End-to-end validation | PASS/FAIL/SKIP | tvalidator | |

## Blocker

逐条列出 blocker，并写清具体 op/layer/shape/log line 和 root cause。

## 建议修改

| Priority | Edit | Resolves | Tradeoff | Validation command |
| --- | --- | --- | --- | --- |

## 已执行命令

记录 commands、return code、关键 log snippet 和 artifact path。

## 下一轮迭代

给出最小的下一步动作：修改某层、重新导出、重跑 gate，或向客户确认缺失的 target/input 约束。

## Toolchain 问题移交

当 blocker 更像是 Linger/Thinker 缺陷，而不是普通适配问题时，补充：

- issue bundle path
- `problem.md` / `repro.sh` / `bundle_manifest.json` path
- minimal repro artifact path
- exact failing command
- first failing op/tensor/log line
- 为什么它看起来像 toolchain 问题

