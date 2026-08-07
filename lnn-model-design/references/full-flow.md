# 完整的 Linger 到 Thinker 流程

当你需要通过真实工具链确认模型结构时，读取这个文件。

## 0. 实用执行顺序

为了形成可靠的闭环，按这个顺序走：

1. 长时间训练前，先做一次快速 deployability preflight
2. 完成 constrain/QAT 工作
3. 导出 ONNX
4. 用 `tpacker` 打包
5. 当需要 runtime 检查时，编译或定位 `thinker/bin/libthinker.so`
6. 跑 x86 simulation 或 `tvalidator`
7. 当平台支持且确实关心性能时，再跑 `tprofile`

## 1. Linger quantization/export

在用户模型准备好或已经完成 QAT 初始化后，最小导出模式如下：

```python
import torch
import linger

model.eval()
dummy_input = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    linger.onnx.export(
        model,
        dummy_input,
        "model.onnx",
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
    )
```

如果是 dynamic axes，先把 axis name 定义好，后续再传匹配的 `tpacker --dynamic_shape` / `tvalidator --cfg`。

## 2. Thinker packaging

当 packaging 因为内存失败时，先看 `workspace/<model_name>/`，把主压力分类为 DMA、workspace 或 intermediate tensor size，再决定是否调整 threshold，避免盲调。

基础 gate：

```bash
PYTHONPATH=thinker/tools python3 -m tpacker.tpacker -g model.onnx -p venusa -o model.pkg -d True
```

常用 memory tuning 选项：

```bash
PYTHONPATH=thinker/tools python3 -m tpacker.tpacker   -g model.onnx -p venusa -o model.pkg -d True   --ramsize 393216 --psramsize 8388608   --threshold1 262144 --threshold2 262144 --threshold3 262144 --threshold4 262144
```

结合 `thinker/docs/thinker_packer.md` 和 `workspace/<model_name>/` 下生成的 memory report 解读失败原因。

## 3. consistency 验证

如果缺少 `libthinker.so`，先编译或定位与当前工具链匹配的 x86 runtime。需要在 `tvalidator` 之外直接做 runtime 复现时，静态 shape 资源用 `test_thinker`，动态 shape 资源用 `test_dynamic`。

当 `libthinker.so` 和输入都具备时：

```bash
PYTHONPATH=thinker/tools python3 -m tvalidator.validator   -g model.onnx   -r model.pkg   -l thinker/bin/libthinker.so   -i input_0.npy
```

dynamic shape 示例：

```bash
PYTHONPATH=thinker/tools python3 -m tvalidator.validator   -g model.onnx -r model.pkg -l thinker/bin/libthinker.so   --cfg seq_len=32:384:32
```

## 4. 签收标准

- Linger export 命令成功，且产出的 ONNX 中确实包含预期的 custom/quantized op。
- `tpacker` 在目标平台和最大 dynamic shape 下成功。
- memory report 中的峰值 SRAM/PSRAM、workspace 在限制内，且 PSRAM 流量可接受。
- `tvalidator` 通过，或者报告中明确说明为什么不能运行。
- 任何剩余的性能风险都已量化，并给出后续 profiling 命令。

如果 packaging 或 validation 指向 program defect 或稳定的 consistency 问题，就停止签收，先运行 `scripts/generate_author_issue_bundle.py`，再决定是否继续做结构修改。

