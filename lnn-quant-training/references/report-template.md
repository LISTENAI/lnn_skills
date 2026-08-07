# 量化训练与导图报告模板

## 结论

- Status: PASS / NEEDS TUNING / BLOCKED / EXPORT ONLY / NEEDS RUNTIME VALIDATION
- Task metric and acceptance budget:
- Float / constrained / QAT / runtime result:
- Target platform and precision:
- First blocker or remaining risk:

## 输入契约

| Input | Shape/range | Dtype/layout | Preprocessing | Dynamic min/max/step |
| --- | --- | --- | --- | --- |

## 阶段指标

| Stage | Checkpoint/artifact | Main metric | Delta vs float | Evidence |
| --- | --- | --- | --- | --- |
| Float | | | 0 | |
| Constrained | | | | |
| QAT PyTorch | | | | |
| Export reload | | | | |
| Thinker/runtime | | | | |

## 量化配置

- YAML path/checksum:
- QAT method:
- Global W/A/B bits:
- Clamp settings:
- Mixed precision parts:
- Fusion and disabled modules:
- LR/epochs/optimizer/scheduler/seed:

## 诊断证据

- Checkpoint inspection report:
- Float-QAT output comparison:
- First sensitive/failing layer or tensor:
- 已排除的假设:
- 单变量实验和结果:

## 导图验证

| Check | Result | Command/evidence |
| --- | --- | --- |
| Strict checkpoint reload | PASS/FAIL | |
| Linger export | PASS/FAIL | |
| ONNX checker | PASS/FAIL | |
| Quant attr audit | PASS/FAIL | |
| Dynamic min/typical/max | PASS/FAIL/SKIP | |
| tpacker | PASS/FAIL/SKIP | |
| Runtime consistency | PASS/FAIL/SKIP | |

## Artifact

- float/constrained/QAT checkpoints:
- config and experiment metadata:
- golden inputs/outputs:
- ONNX and audit report:
- pkg/memory/runtime logs:

## 下一步

只列最小可执行动作：要改变的一个变量、预期解决的问题、验证命令和通过条件。
