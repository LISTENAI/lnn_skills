# 量化训练后的完整导图与验证流程

## 目录

1. 导出前冻结
2. 重建与加载
3. Warm-up 和导出
4. ONNX 静态验证
5. 数值与部署验证
6. 动态输入和多输入
7. 常见失败处理
8. 导出签收清单

## 1. 导出前冻结

固定并归档：

- best QAT `state_dict`；
- 最终 YAML 和所有 mixed-precision part；
- model code revision、fusion 设置、禁用列表；
- 每个输入的 name、shape、dtype、layout、range；
- 每个输出的 name、语义和后处理；
- opset 和 dynamic axes；
- 一组真实 golden inputs 和 QAT PyTorch outputs。

导出 checkpoint 必须先在独立进程中复载并达到训练时记录的验证指标。

## 2. 重建与加载

导出脚本必须复现训练结构顺序：

1. `build_model()`；
2. 如训练时使用，执行相同 `linger.trace_layers(model, *dummy_inputs, fuse_bn=True)`；
3. 执行相同 `linger.init(model, config_file=..., disable_module=..., disable_submodel=...)`；
4. 加载纯 QAT `state_dict`，默认 `strict=True`；
5. 检查 missing/unexpected keys；
6. 移到 config 对应 device，切换 `eval()`。

不要把整个 pickle model 当作唯一导出入口。若 checkpoint 是包装 dict，明确提取 `model` 或 `state_dict` 字段。

## 3. Warm-up 和导出

用真实输入范围和准确 shape 执行一次 eval forward，确认输出无 NaN/Inf，并保存 PyTorch output。当前 `linger.onnx.export` 也会做 export prepare forward，但显式 warm-up 能更早发现输入契约或量化器状态问题。

```python
from pathlib import Path
import torch
import linger

device = torch.device("cuda")
config_path = "configs/qat.yaml"
output_path = Path("artifacts/model_quant.onnx")
output_path.parent.mkdir(parents=True, exist_ok=True)

dummy = torch.randn(1, 3, 224, 224, device=device)
linger.QUANT_CONFIGS.device = device  # trace_layers 使用这个全局 device
model = build_model().to(device)
linger.trace_layers(model, dummy, fuse_bn=True)  # 仅当训练时使用
model = linger.init(model, config_file=config_path)

state = torch.load("checkpoints/qat_best.pt", map_location=device)
state = state.get("model", state.get("state_dict", state)) if isinstance(state, dict) else state
model.load_state_dict(state, strict=True)
model.eval()

with torch.no_grad():
    torch_output = model(dummy)
    linger.onnx.export(
        model,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
    )
```

项目教程常见 opset 11/12，当前测试也覆盖 13。选择与当前 PyTorch、ONNX 和 Thinker 已验证组合一致的版本，不以“越新越好”为原则。

## 4. ONNX 静态验证

先执行：

```bash
python3 -c 'import onnx; m=onnx.load("artifacts/model_quant.onnx"); onnx.checker.check_model(m); print("OK")'
python3 lnn-quant-training/scripts/inspect_quant_onnx.py artifacts/model_quant.onnx --format markdown --fail-on-issues
```

检查报告至少覆盖：

- graph input/output name、dtype、shape 和 dynamic dim；
- `linger` domain node 数量和 op 分布；
- quantized op 的 scale/bit/platform 属性是否存在、为正且有限；
- Quant/Dequant 数量、标准域 compute op 分布和可疑边界；标准域 op 也可能承载已量化 tensor，不能仅凭 domain 判定 float island；
- initializer dtype 与大小；
- graph 是否完全没有 Linger quant op。

普通 ONNX checker 只验证结构合法性，不证明量化语义或目标平台支持。

## 5. 数值与部署验证

### PyTorch 侧

用固定验证集复测导出前重建的 QAT model。把 golden input 对应输出保存为 `.npz`，与训练阶段保存的 QAT output 比较，确认独立复载无变化。

### ONNX/runtime 侧

Linger ONNX 包含 custom-domain quant op，普通 ONNX Runtime 通常不能直接执行。优先使用 Thinker 的 packaging/runtime/tvalidator 路径：

```bash
PYTHONPATH=thinker/tools python3 -m tpacker.tpacker \
  -g artifacts/model_quant.onnx -p venusa -o artifacts/model.pkg -d True

PYTHONPATH=thinker/tools python3 -m tvalidator.validator \
  -g artifacts/model_quant.onnx \
  -r artifacts/model.pkg \
  -l thinker/bin/libthinker.so \
  -i artifacts/input_0.npy
```

以 first mismatching tensor 为起点定位，不只看最终输出。没有 Thinker 环境时，报告为“Linger ONNX 静态验证通过，目标 runtime 未验证”，不得写成部署通过。

## 6. 动态输入和多输入

`dynamic_axes` 的 key 必须与 `input_names/output_names` 一致，dummy input 必须是合法实例：

```python
dynamic_axes = {
    "tokens": {0: "batch", 1: "seq"},
    "mask": {0: "batch", 1: "seq"},
    "logits": {0: "batch", 1: "seq"},
}

with torch.no_grad():
    linger.onnx.export(
        model,
        (tokens, mask),
        "artifacts/model_dynamic.onnx",
        opset_version=13,
        input_names=["tokens", "mask"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
    )
```

在 min、typical、max shape 上分别做 PyTorch 和 runtime 验证。Thinker 的 `--dynamic_shape`、validator cfg 和 ONNX axis name 必须一致。

## 7. 常见失败处理

| 现象 | 优先检查 |
| --- | --- |
| missing/unexpected keys | fusion/init 顺序、checkpoint 类型、module name、配置差异 |
| 导出时 scale/attribute 异常 | MOM/TQT 状态、是否复载 best QAT、warm-up 输入覆盖 |
| 图中没有 `linger` op | 是否调用 `linger.init`、是否大量 disable、核心层是否可替换 |
| 导出 trace 走错分支 | dummy input、eval 状态、数据相关 control flow |
| dynamic shape 打包失败 | axis name、最大 shape、目标 op 的动态支持 |
| PyTorch QAT 达标但 runtime 掉点 | preprocessing、input dtype/layout、first mismatch tensor、Thinker 转换 |
| vanilla ORT 报 custom op 不存在 | 使用 Thinker/runtime validator，不把它误判为 Linger 导图失败 |

若 `linger.onnx.export`、`tpacker` 或 runtime 在受支持图上出现 internal assertion 或稳定 consistency mismatch，交给 `$lnn-model-design` 的 toolchain bug handoff 流程生成最小复现包。

## 8. 导出签收清单

- 独立进程严格复载 QAT checkpoint，任务指标达标。
- dummy/golden input 与部署 dtype、layout、shape、range 一致。
- `model.eval()` 和 `torch.no_grad()` 已使用。
- ONNX checker 通过。
- 量化图审计无 missing/invalid quant attr，预期 Linger op 存在。
- 动态模型在 min/typical/max shape 验证。
- 有目标 toolchain 时，`tpacker`、memory report 和 consistency 通过。
- 所有命令、日志、config、checkpoint、ONNX、pkg 和输入 artifact 已归档。
