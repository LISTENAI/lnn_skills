---
name: lnn-deployment-optimization
description: Optimize deployment of Linger-quantized LNN ONNX graphs onto Thinker and NNBLAS hardware. Use when mapping ONNX operators to hardware intrinsics, generating model-specific kernels or host.c/weight.h, choosing whole-graph single-kernel versus reusable NNBLAS operators across algorithm engines, debugging target consistency, measuring board performance, repairing the bound toolchain, or maintaining evidence-backed optimization methods.
compatibility: Requires access to the relevant Linger, Thinker, NNBLAS, compiler, simulator, and target-board components for the requested stage. Static analysis can proceed when some components are unavailable, but must not be reported as runtime-validated.
metadata:
  domain: lnn-deployment
  role: orchestration-and-optimization
---

# LNN 部署优化

本 skill 承接 LNN 量化模型的硬件映射、kernel 组织、NNBLAS 复用、目标验证和性能优化。量化训练细节交给 `$lnn-quant-training`，Linger/Thinker 结构适配 gate 交给 `$lnn-model-design`，常规 Thinker 打包与 Linger/Thinker 一致性流程交给 `$thinker-model-pack-validation`。本 skill 在这些阶段之间编排端到端部署，并负责超出标准打包流程的 NNBLAS 映射与板端优化。

## 启动与依赖发现

开始时读取 `references/mapping-and-kernel-strategy.md` 和 `references/experiments-and-evolution.md` 中与任务有关的章节。按当前配置、环境变量或用户提供的位置发现工具链根目录，不把某一台机器的绝对路径写成通用要求。

绑定能力的默认角色如下：

| 能力 | 默认实现 | 边界 |
| --- | --- | --- |
| 浮点模型量化 | Linger | 允许调整量化策略和参数，保留 float 与量化基线 |
| ONNX 分析、打包及候选生成 | Thinker `tools/tpacker` | 可调用、检查、修复和扩展，但不限制映射搜索，也不是正确性证据 |
| 前向结果比较 | Thinker `tools/tvalidator` | 用相同输入、预处理、shape 和输出约定比较参考端与 Thinker |
| 芯片侧构建/运行检查 | Thinker `tools/tchipcheck` 或项目等价入口 | 以目标板实测身份和原始日志为证据 |
| 性能测量 | Thinker `tools/tprofile` 或项目等价入口 | 一致性通过后测量，区分插桩和正式构建 |
| 算子和 hardware intrinsic | NNBLAS 仓库及目标库 | 映射以真实声明、实现、sim、库和硬件证据为准 |
| host 执行接口 | Thinker `executor/c_api/thinker_api.h` 及实现 | 核对声明、调用约定、实现和构建产物 |

不存在或不可运行的组件要明确标记。继续能够独立完成的静态分析，不声称完成了缺失的验证。

## 标准闭环

1. 冻结模型与输入哈希、目标产品/硬件、算法引擎拓扑、工具链版本、NNBLAS 库身份、构建选项、参考来源和测量口径。
2. 检查 ONNX 的输入输出契约、算子、shape/dynamic range、dtype、量化参数、权重和中间张量规模。先审计真实工具链源码、构建脚本和帮助，不猜参数。
3. 浮点模型走 `$lnn-quant-training` 的量化流程。已有量化 ONNX 先校验图和量化契约，不重复量化，除非用户要求。
4. 根据算法引擎数量和实际拓扑选 kernel 组织方式，具体判据见 `references/mapping-and-kernel-strategy.md`。
5. 建立算子能力与映射清单，生成候选 `host.c`、`weight.h`、模型专用 kernel 或复用 NNBLAS 的调用。必要时修复 tPacker、NNBLAS、Linger、Thinker 校验/评测工具或执行器接口。
6. 先做可执行的逐算子对拍，再做完整图或资源 DAG 验证。默认全输出逐字节一致，且测试多组确定性输入与边界。用户定义其他容差时照其阈值执行并清楚报告。
7. 仅在一致性通过后进行 profiling 和正式性能测量。候选与最佳版本采用相同口径，保存原始记录。
8. 每次只推进可归因候选。记录父 checkpoint、假设、命中代码、正确性、性能、资源、失败和回退。具体停止策略见 `references/experiments-and-evolution.md`。
9. 达到停止条件后保存可恢复的最佳产物和状态，并给出实测与未验证范围。

## 工具链修复权限与纪律

可以按任务需要修复或优化 Linger、Thinker 的 tPacker/tValidator/tChipchecker/tProfile、NNBLAS 以及 `thinker_api.h` 对应实现和调用方。修改前检查仓库工作区、相关调用方和测试，保护已有用户改动。API、模型格式、二进制 ABI、硬件 ABI 或算子语义变化必须追踪兼容影响并执行相应构建、host 回归、sim 和板端验证。工具修复需要记入实验轮次和版本记录，不得把修复前后结果混成同一实验系列。

## 工具边界

- tPacker 可作映射和打包助手，也可被修复或扩展。必须独立审查它生成的图、布局、权重打包和调用参数。其当前能力不能限制替代映射的探索。
- NNBLAS 的符号、源码、sim、静态库和板端表现是不同证据等级。记录具体来源和已验证形状，不能只凭 API 名称推导支持范围。
- 不修改用户给定的 golden、正确性阈值、编译等级、频率、cache 或每帧计时定义来让候选通过。确需改变时由用户要求，并另立结果系列。
- 板卡、烧录器、串口和硬件计数器是共享资源。目标板构建部署、烧录、日志采集和测量必须串行。
- 经验需标明来自实测、host 测试、静态推导还是未验证假设。未经相称回归的经验不能升级为通用默认规则。

## 最终报告

说明模型和产品配置、方法选择、量化配置、映射及 kernel 组织、生成产物、结果一致性及覆盖范围、正式性能与测量口径、资源使用、当前最佳 checkpoint、实验轮数、停止原因、未验证项和真实阻塞。只报告“已测试最佳”，不宣称全局最优或会话结束后仍会后台运行。
