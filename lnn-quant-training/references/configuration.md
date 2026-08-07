# Linger 3.x 量化配置参考

## 目录

1. 推荐生成方式
2. 基础字段
3. quant_info
4. clamp_info
5. Mixed precision part
6. 子模块 API 覆盖
7. MOM 与 TQT
8. 当前实现注意事项

## 1. 推荐生成方式

优先运行：

```bash
python3 lnn-quant-training/scripts/generate_qat_config.py \
  --output configs/qat.yaml \
  --platform venusA \
  --device cuda \
  --qat-method MOM \
  --weight-bits 8 \
  --activation-bits 8
```

也可使用 `linger.config_save_to_yaml("configs/qat.yaml")` 导出当前全局配置后修改。当前实现会创建父目录，因此 path 应包含有效父目录；不要传只有文件名且父目录为空的 path。

## 2. 基础字段

| 字段 | 推荐/当前语义 |
| --- | --- |
| `open_quant` | 保留为 `true`；当前主要是配置状态字段 |
| `quant_method` | CPU/通用调试用 `NATIVE`；CUDA 路径按环境选择 `CUDA` 或已验证实现 |
| `device` | `cpu`、`cuda` 或具体 CUDA device string |
| `dtype` | 通常 `torch.float32` |
| `seed` | 实验随机种子 |
| `calibration` | 配置中保持 `false`，用上下文临时开启 |
| `platform` | Linger enum 名称：`venus`、`mars`、`arcs`、`venusA`、`jupiter` |

注意 Linger 配置使用 `venusA`，Thinker CLI 常用小写 `venusa`，不要混用。

## 3. quant_info

| 字段 | 默认起点 | 说明 |
| --- | --- | --- |
| `weight_bits` | `8` | 常见低位宽为 4/8；高位宽是否可部署另行确认 |
| `activate_bits` | `8` | 同时影响常规模块输入/输出，part 可分设 input/output |
| `bias_bits` | `32` | bias 通常使用高精度累计尺度 |
| `a_strategy` | `RANGE_MEAN` | 当前对象保存该配置，但算法路径要以 source/实测为准 |
| `w_strategy` | `RANGE_MEAN` | 同上 |
| `is_symmetry` | `true` | 当前方案按对称量化使用 |
| `is_perchannel` | `false` | 当前文档注明未支持，不要仅改开关就声称已启用 |
| `round_mode` | `floor_add` | activation 舍入；weight/bias 内部通常使用 round |
| `activation_type` | `none` | fusion/tracer 可能按 module 写入具体类型 |
| `qat_method` | `MOM` | `MOM` 或 `TQT` |
| `w_calibrate_name` | `abs_max` | TQT/校准路径的 weight 初始化方法 |
| `a_calibrate_name` | `top_10` | TQT/校准路径的 activation 初始化方法 |

高精度 bits 在当前 quantizer 中走特殊数值路径并限制非 bias scale，但目标硬件和 op 是否接受必须单独验证。

## 4. clamp_info

| 字段 | 默认起点 | 说明 |
| --- | --- | --- |
| `clamp_activation_value` | `8` | activation 约束到对称范围；`null` 表示不做固定约束 |
| `clamp_weight_value` | `null` | weight 静态约束值 |
| `clamp_factor_value` | `7` | weight 动态范围约为 `mean(abs(w)) * factor` |
| `clamp_bias_value` | `null` | bias 静态约束值 |

静态 weight clamp 和动态 factor 的选择应有明确实验，不要同时设置多个冲突来源。

## 5. Mixed precision part

最终 mixed precision 和局部 clamp 方案推荐使用配置文件。完整工作流、API 对照和效果调优读取 `mixed-precision.md`。当前 loader 把任意包含 `name` dict 的未知顶层字段识别为一个 part。`name` 按 module 完整 name 或其子树前缀匹配；先出现的 part 优先。

```yaml
part1:
  name:
    - backbone.stem
    - head.classifier
  quant_info:
    a_calibrate_name: top_10
    a_strategy: RANGE_MEAN
    activate_bits: 8
    activation_type: none
    input_bits: 8
    output_bits: 16
    weight_bits: 8
    bias_bits: 32
    is_perchannel: false
    is_symmetry: true
    qat_method: MOM
    round_mode: floor_add
    w_calibrate_name: abs_max
    w_strategy: RANGE_MEAN
  clamp_info:
    clamp_activation_value: 8
    clamp_weight_value: null
    clamp_factor_value: 7
    clamp_bias_value: null
```

规则：

- `weight_bits/activate_bits/bias_bits` 在替换 module 时应用；
- `input_bits/output_bits` 在替换后再次遍历量化器并覆盖对应端点；
- 当前 loader 会先为每个 part 创建完整的内置默认 `QuantInfo/ClampInfo`，再合并到全局配置；part 中省略的字段可能回到内置默认，而不是继承自定义全局值。为避免隐式变化，每个 part 都写完整配置；本 skill 的生成器会自动展开；
- module name 必须来自 `model.named_modules()`；
- 父层 name 会匹配整棵子树；避免重叠 part，或明确 first-match 顺序；
- 每次修改后打印实际量化 module/quantizer bits，不只检查 YAML 文本。

## 6. 子模块 API 覆盖

- `linger.const_module` 在 `linger.constrain` 后对子模块树递归覆盖 `clamp_activation/clamp_weight/clamp_factor/clamp_bias`；
- `linger.quant_module` 在 `linger.init` 后对子模块树递归覆盖 input/weight/bias/output bits 和有效 clamp 字段；
- 对多输入 tensor op，`quant_module` 会覆盖每个 input quantizer；
- API override 不进入 YAML/checkpoint，恢复和导图必须重放；最终静态 module 方案应迁移到 YAML part；
- 动态 QTensor op 首次 forward 才创建，且当前使用全局 `quant_info`。需要局部覆盖时先 materialize，再调用 `quant_module`。

## 7. MOM 与 TQT

### MOM

- `running_data` 和 `is_init` 是 buffer；
- 训练时以 momentum 更新范围，scale 使用 power-of-two；
- eval 使用保存的 scale；
- 当前不要调用 `linger.calibration()`。

### TQT

- `learning_data` 是 Parameter；
- `is_calibrate` 和 `scale` 是 buffer；
- `linger.init` 后重建 optimizer；
- 可用一个代表性 batch 执行一次 calibration；不要循环多 batch。
- 训练后端使用 `NATIVE` 或 `CUDA_GS`；当前 `CUDA` 路径不会训练 `learning_data`；
- `qat_method` 由全局配置读取，当前不能通过 mixed precision part 在不同层混用 MOM/TQT；
- eval 读取保存的 `scale`，最终验证和导图前需要按 `../../doc/tutorial/tqt_training.md` 刷新 scale。

## 8. 当前实现注意事项

- `QUANT_CONFIGS` 是进程级单例。一个进程连续跑多组 config 时要防止上一实验状态残留，可靠对照优先使用独立进程。
- `disable_module`/`disable_quant_ops` 会从全局注册表移除类型/op，影响当前进程后续模型。
- `disable_submodel` 支持 exact name、子树前缀和 fnmatch pattern；禁用边界会自动把 QTensor 输入还原为 float。
- `quant_method` 除 `CUDA/CUDA_GS` 外的当前 forward 分支通常回落到 native 逻辑；不要只依据枚举名称声称 COMPILE/TRITON 已启用。
- `a_strategy/w_strategy/is_perchannel/open_quant` 在当前代码中的消费有限。改变配置后必须通过 source、module state、输出或导出图证明行为确实变化。
- YAML 中枚举大小写必须与 Python enum attribute 一致；无效枚举当前可能只打印警告并保留旧值，运行前检查加载后的 `QUANT_CONFIGS`。
