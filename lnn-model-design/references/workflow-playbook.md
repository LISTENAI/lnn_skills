# 工作流手册

当你需要的是完整的端到端 LNN 使用顺序，而不是零散命令时，读取这个文件。

## 角色划分

- `Linger`：float constrain training、QAT、quantized ONNX export
- `tpacker`：ONNX legality check、graph optimization、memory planning、offline package generation
- `test_thinker` / `test_dynamic`：基于打包资源的 x86 simulation
- `tvalidator`：Linger 侧与 Thinker 侧的 tensor dump 对比
- `tprofile`：针对优化后 ONNX 的离线 latency 分析，目前在 `arcs` 上最实用

## 推荐顺序

除非用户明确要求跳到特定阶段，否则按这个顺序：

1. 用 Linger 友好的 module 形式构建 PyTorch 模型。
2. 长时间训练前先做一次 deployability preflight：
   - `linger.quant_init(...)` 到足以导出的程度
   - `linger.onnx.export(...)`
   - `tpacker`
   - 如果 packaging 失败，先改结构
3. 用 `linger.constrain_init(...)` 做 float constrain training。
4. 用 `linger.quant_init(...)` 做 QAT finetuning。
5. 再次导出 ONNX。
6. 跑 `tpacker` 并检查 memory report。
7. 当需要 runtime validation 时，编译 x86 runtime：`libthinker.so` / `test_thinker` / `test_dynamic`。
8. 跑 `tvalidator` 做 consistency 检查。
9. 如果需要性能分析，且平台/工具支持，再跑 `tprofile`。
10. 完成这些后，再把板端集成视为下一步。

## Linger 使用说明

- 优先在 `forward` 中使用模块形式的 `nn.Conv2d`、`nn.Linear`、`nn.BatchNorm*`，避免大量 `F.xxx` 调用。
- 优先使用 `transpose`、`squeeze`、`unsqueeze` 这类 tensor method，避免更难 trace 的 functional 改写。
- 用 `linger.config_save_to_yaml(...)` 导出 config template，再修改这个 template，不要手写一整份 YAML。
- 当需要 Conv-BN fusion 时，在 `quant_init(...)` 之前、且只执行一次 `linger.trace_layers(model, dummy_input, fuse_bn=True)`。
- mixed precision override 用 `linger.quant_module(...)`，但必须在 `quant_init(...)` 之后使用。
- `disable_module` 或 `disable_submodel` 只作为局部调试或兼容性隔离工具，不要默认长期保留。
- `linger.onnx.export(...)` 外层用 `torch.no_grad()` 包住。

## Thinker packaging 说明

先跑最基础的 gate：

```bash
PYTHONPATH=thinker/tools python3 -m tpacker.tpacker -g model.onnx -p venusa -o model.pkg -d True
```

当 `tpacker` 失败，或者下一步不明确时，先用 ONNX 和现有日志跑 `scripts/triage_gate_blocker.py`。如果你使用的是 `scripts/run_toolchain_gate.py`，失败的 gate 现在会自动产出 `blocker_triage.md` 和 `blocker_triage.json`。如果还传入了失败的 `--tvalidator-log`，gate 也会一并 triage runtime/consistency 问题。然后查看 `workspace/<model_name>/` 下的报告，把主压力分类为：

- `dma_buffer*` 大：weight 或 parameter chunk 压力；按 `32KB` 步长调 `threshold1` / `threshold3`
- `workspace` 大：operator temporary buffer 压力；按 `64KB` 步长调 `threshold2`，或直接改 operator shape
- shared tensor 大：intermediate activation 压力；考虑 `threshold4`、streaming、更早 downsample、或减小 channel

不要随意把 tensor 推到 PSRAM。这样可能让 packaging 通过，但会让 runtime traffic 变差，甚至破坏那些必须放在 share-memory 的 op。

如果失败表现为 internal assertion、invalid runtime parameter，或 packaging 之后稳定的 consistency mismatch，就停止做大范围模型改写，立即运行 `scripts/generate_author_issue_bundle.py`，把第一个可复现 case 保存给工具链作者。如果当前流程本来就是通过 `scripts/run_toolchain_gate.py` 驱动的，就加上 `--auto-author-bundle`，并把失败的 `--tvalidator-log` 或 `--runtime-log` 回灌进去，让 triage 后的 `toolchain_issue` 自动产出 bundle。

## x86 验证路径

当 runtime artifact 已经具备时：

1. 编译 `thinker/bin/libthinker.so` 和 simulator binary。
2. 静态 shape 的 package 用 `test_thinker`。
3. 动态 shape 的 package 用 `test_dynamic`。
4. 优先用 `tvalidator` 找到 first mismatching tensor，而不是只盯最终输出调试。

对 dynamic model，必须保持 ONNX dynamic axis name、`tpacker --dynamic_shape`、`test_dynamic`、`tvalidator --cfg` 一致。当 author handoff 是从 runtime log 自动生成时，默认 `test_dynamic` repro 命令会对每个声明的 dynamic axis 取最大值，除非已知实际失败 shape 需要更小的值。如果 bundle 里只有 ONNX 和日志，则会从 ONNX graph 推断占位的 input/output 文件数量，使 repro 命令仍能匹配模型 IO 结构。

## 最小闭环

对新环境或状态不明确的 toolchain，先验证最短闭环：

1. 使用一个已知可用的 Linger test model
2. 做一次短的 constrain/QAT 训练
3. 导出 ONNX
4. 跑 `tpacker`
5. 编译 x86 simulator
6. 跑一次 x86 inference
7. 跑 `tvalidator`
8. 如有需要再跑 `tprofile`

在投入大量时间适配大型自定义模型之前，先做这个最小闭环。

