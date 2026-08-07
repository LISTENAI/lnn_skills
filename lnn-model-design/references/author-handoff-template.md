# 作者问题提交流程模板

当失败更像是 Linger/Thinker 程序缺陷，而不是普通的模型结构不兼容时，读取这个文件。

## 触发条件

当满足以下任一情况时，生成 author handoff bundle：

- `tpacker`、`tvalidator`、`linger.onnx.export`，或 Thinker runtime 路径出现 internal assertion 或 program error。
- 一个已经通过静态支持检查和 packaging 的 graph，在 runtime 阶段仍然报 invalid-parameter 风格错误。
- `tvalidator` 报告稳定的 consistency mismatch，并且在合理的结构简化后仍然存在，且能够定位到具体 op/subgraph。
- 同样的失败能在 random weight 或 reduced subgraph 下复现，说明问题不是客户数据特有的。

## 输出 bundle

创建类似 `lnn_model_design_reports/<case>_author_issue/` 的目录，并放入这些文件：

- `problem.md`：给作者的问题描述
- `repro.sh` 或 `repro.py`：精确可复现命令
- `bundle_manifest.json`：复制进来的 artifact 列表、checksum、环境快照
- 最小模型 artifact：按需要包含 `.py`、`.onnx`、`.pkg`
- 必需输入：`.npy`、`.bin` 或 config 文件
- 失败日志：export、`tpacker`、`tvalidator`、runtime stderr/stdout
- 可选 tensor dump：首个 mismatch 或失败 op 的 dump

原则上优先保留“仍可复现问题的最小 bundle”。

## Bundle 生成脚本

优先使用脚本生成，不要手工拼装 bundle：

```bash
python3 lnn-model-design/scripts/generate_author_issue_bundle.py \
  --case-name arcs_case1 \
  --platform arcs \
  --onnx model.onnx \
  --pkg design_gate/model.pkg \
  --tpacker-log design_gate/tpacker.log \
  --tvalidator-log design_gate/tvalidator.log \
  --triage-json design_gate/blocker_triage.json \
  --input-shape 1x3x224x224 \
  --input-artifact input_0.npy \
  --repro-cmd 'PYTHONPATH=thinker/tools python3 -m tvalidator.validator -g model.onnx -r design_gate/model.pkg -l thinker/bin/libthinker.so -i input_0.npy'
```

这个脚本会把传入的 artifact 复制到一个干净 bundle 中，生成 `problem.md`、可执行的 `repro.sh`，并在 `bundle_manifest.json` 中记录 checksum 和环境信息。如果整个 gate 是通过 `scripts/run_toolchain_gate.py` 驱动的，也可以开启 `--auto-author-bundle`，这样 triage 为 `toolchain_issue` 时会自动产出 bundle；把失败的 `--tvalidator-log` 或 `--runtime-log` 回灌进去即可。如果默认的 runtime repro 命令不合适，用 `--author-repro-cmd` 覆盖。对 `test_dynamic`，默认 `repro.sh` 会从每个 `--dynamic_shape name=min:max:factor` 项中取最大值，生成 runtime `axis:value` 示例；如果只有 ONNX graph 和日志，则会从 model graph 推断占位的 input/output 文件数量，使 repro 命令仍能匹配 multi-input 或 multi-output 模型。

## 最小化规则

1. 保持 target platform、input shape 和关键 tool flag 不变。
2. 先删除无关 layer 或 head，不要一开始就改失败的 op 本身。
3. 如果 random weight 也能复现，切换到 random weight，以去掉客户数据相关性。
4. 如果 subgraph 就能复现，保存 subgraph，不要继续提交完整模型。
5. 一旦 case 已明显变小且仍然复现，就停止继续做无边界缩减。

## `problem.md` 模板

````md
# LNN Toolchain Issue

## Summary

- Component: Linger / Thinker / tpacker / tvalidator / runtime
- Platform: `arcs` / `venus` / `venusa` / `mars`
- Model artifact: path to the minimal reproducer
- Input shape: exact shape or dynamic range
- Expected result: what should have happened
- Actual result: exact failure or mismatch

## Environment

- Toolchain root:
- Python version:
- Key package versions:
- Build/runtime library path:

## Reproduction

1. Prepare files in this bundle.
2. Run:

```bash
# exact commands here
```

3. Observe the failure:

```text
# short log excerpt here
```

## First Failing Evidence

- First failing command:
- First failing op / tensor / log line:
- Return code / exception:
- Whether the issue reproduces with random weights:
- Whether the issue reproduces on a reduced subgraph:

## Artifacts

- `problem.md`
- `repro.sh` / `repro.py`
- model files:
- input files:
- logs:
- dumps:

## Notes

- Architecture-side work already tried:
- Why this now looks like a toolchain defect rather than a normal adaptation issue:
````

## 提交说明

- 在 `problem.md` 中只引用最小但足够定性的 decisive log fragment；完整日志保留为独立文件。
- 让 repro 命令在 bundle 根目录可直接 copy-paste 执行。
- first failing tensor/op 名称必须与 ONNX 或日志中的名字完全一致。
- 如果是 consistency 失败，同时记录 first mismatch tensor name 和它的 shape。
- 如果 packaging 成功但 runtime 失败，把成功的 pack summary 和失败的 runtime log 一起放入 bundle。
- 如果已经有 gate triage 输出，把 `blocker_triage.json` 放进 bundle，方便作者看到为什么停止继续做 architecture-side churn。

