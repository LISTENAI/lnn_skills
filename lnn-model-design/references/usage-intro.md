# 模型辅助设计 Skill 使用介绍

这个 skill 用于把“客户需求 / 现有模型 / ONNX / 输入尺寸”转成可落地的 LNN 适配结论。

## 适用场景

- 评估新模型是否能在指定平台上跑通。
- 基于现有模型做结构改造、压缩、拆分、动态形状适配。
- 检查 Linger 导出、Thinker 打包、x86 验证是否闭环。
- 当 Linger / Thinker / tpacker / tvalidator 出现疑似工具链问题时，生成作者排查包。

## 双工作模式

- **LNN 实测版**：当本地具备 `linger/` 和 `thinker/` 环境时，以 `tpacker`、`tvalidator`、`test_thinker` / `test_dynamic`、runtime 实测结果为最终依据。
- **脱离 LNN 的静态评估版**：当现场没有完整 LNN 环境时，仍可依据 skill 内置的限制内容完成结构审计、平台适配预判、风险识别和改造建议，但结论属于静态兼容性评估，不等同于最终部署签收。

## 对外说明口径

可直接对外说明为：

> 该模型辅助设计 skill 提供两种工作模式：在具备 LNN 工具链环境时，基于 Linger 导出、Thinker 打包、`tvalidator` 和 runtime 实测结果进行闭环验证，并以实测结果作为最终适配依据；在缺少完整 LNN 环境时，仍可基于 skill 内置的平台硬件限制、算子与精度支持、内存阈值和拆分规则，对模型结构进行离线审计、适配预判和改造建议输出。离线评估结果适用于前期方案收敛和风险识别，但不替代最终部署实测结论。

简化表述也可以写成：

- 有 LNN 环境时，按工具链实测闭环给结论。
- 没有 LNN 环境时，按内置约束规则做静态预审和改造建议。

## 使用方式

1. 先给出目标平台。
2. 再给出模型输入尺寸或动态范围。
3. 如果已有模型，提供 ONNX、PyTorch 结构或导出脚本。
4. 让 skill 先做能力扫描，再做结构审计和适配判断。
5. 如果失败来自工具链而不是模型结构，直接走 author bundle。

## 输出风格

- 先给结论：可用 / 不可用 / 需要调整。
- 再给原因：参数、输入、权重、激活、算子、精度、内存约束。
- 最后给动作：改哪些层、怎么改、用什么命令验证。

## 常用入口

- `lnn-model-design/SKILL.md`
- `lnn-model-design/references/workflow-playbook.md`
- `lnn-model-design/references/author-handoff-template.md`
- `聆思芯片硬件限制.md`
