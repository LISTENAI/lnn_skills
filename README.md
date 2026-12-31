# lnn_skills

## 中文

用于 LNN 模型设计、量化训练、打包验证和硬件部署优化的可复用 skills。

## Skills 列表

- `lnn-quant-training`：Linger 约束训练、QAT、混合精度、精度恢复、ONNX 导出和量化计算图验证。
- `lnn-model-design`：模型结构与工具链兼容性评估、Thinker 打包流程和工具链问题移交。
- `thinker-model-pack-validation`：Thinker 打包配置、算子拆分分析、内存调优以及 Linger/Thinker 一致性验证。
- `lnn-deployment-optimization`：面向硬件的 ONNX 映射、单/多算法引擎 kernel 组织、NNBLAS 复用、目标端正确性与性能验证，以及基于证据的实验迭代。

## 部署优化

完整部署任务使用 `lnn-deployment-optimization` 编排其他 skills。它可以调用、检查、修复或扩展绑定工具链（包括 tPacker），同时保留独立的映射路径，并依据 NNBLAS 和目标端证据验证生成结果。

工具链位置因环境而异。运行时应配置或发现本机的 Linger、Thinker、NNBLAS、编译器、仿真器和开发板路径。共享说明中不要依赖开发机上的绝对路径。

## 安装 OpenCode Agent

OpenCode 不会因为注册 `skills.paths` 就自动安装本仓库里的 agent。克隆本仓库后，把仓库提供的 agent 文件复制到 OpenCode 的全局 agent 目录，并把仓库根目录加入全局 skills 搜索路径。

```bash
mkdir -p ~/.config/opencode/agents
cp agents/lnn-agent.md ~/.config/opencode/agents/lnn-agent.md
```

在 `~/.config/opencode/opencode.json` 中保留现有配置，并将以下四个 canonical skill 目录追加到 `skills.paths`。这里不注册仓库根目录，避免同时发现 Codex/Antigravity 的轻量入口文件和 canonical skill 而产生同名项：

```json
{
  "$schema": "https://opencode.ai/config.json",
  "skills": {
    "paths": [
      "/absolute/path/to/lnn_skills/lnn-quant-training",
      "/absolute/path/to/lnn_skills/lnn-model-design",
      "/absolute/path/to/lnn_skills/lnn-model-pack-validation",
      "/absolute/path/to/lnn_skills/lnn-deployment-optimization"
    ]
  }
}
```

重启 OpenCode 后即可选择 `lnn-agent`。后续更新 agent 时，从仓库根目录重新执行复制命令，再重启 OpenCode。skills 内容通过 `skills.paths` 直接从克隆仓库读取，更新仓库即可更新 skills。

仓库中的 `agents/lnn-agent.md` 是可分发模板，不包含特定机器的工具链绝对路径。运行时会从配置、环境变量、项目或用户提供的位置发现工具链。具体依赖和使用方式见各 skill 的 `compatibility` 与 README。

模型选择：OpenCode 版 agent 未在 frontmatter 中指定 `model`，使用当前会话选择的模型或 OpenCode 默认模型。Codex 版未指定模型，继承父会话模型。Antigravity 版使用 `model: inherit`。三者都不要求特定模型供应商。DeepSeek 等模型可用的前提是对应框架/provider 已配置该模型，并支持 agent 任务所需的工具调用；代码修改和板端闭环建议使用工具调用稳定、上下文足够的模型。

## Codex 与 Antigravity

本仓库包含 Codex 和 Google Antigravity 的仓库级入口。直接将本仓库作为工作区打开时，两者都能从 `.agents/skills/` 发现技能入口。Antigravity 使用 `.agents/agents/lnn-agent.md`，Codex 使用 `.codex/agents/lnn-agent.toml`，两种框架不会加载对方格式的 agent 文件。

如果要在其他项目中全局使用，先将仓库克隆到一个固定位置，再按对应框架安装。以下示例假设仓库位于 `$HOME/src/lnn_skills`。

Codex 全局安装 agent 和 skills：

```bash
mkdir -p ~/.codex/agents ~/.agents/skills
cp "$HOME/src/lnn_skills/.codex/agents/lnn-agent.toml" ~/.codex/agents/lnn-agent.toml
cp -a "$HOME/src/lnn_skills/lnn-quant-training" ~/.agents/skills/
cp -a "$HOME/src/lnn_skills/lnn-model-design" ~/.agents/skills/
cp -a "$HOME/src/lnn_skills/lnn-model-pack-validation" ~/.agents/skills/
cp -a "$HOME/src/lnn_skills/lnn-deployment-optimization" ~/.agents/skills/
```

Codex 可根据任务将工作委派给 `lnn-agent`，也可以在提示中明确要求使用它。技能可用 `$lnn-deployment-optimization` 等名称显式调用，也可由 Codex 根据任务自动选择。若只在某个仓库使用，可改为复制到该仓库的 `.codex/agents/` 和 `.agents/skills/`。

Antigravity 全局安装 agent 和 skills：

```bash
mkdir -p ~/.gemini/config/agents ~/.gemini/config/skills
cp "$HOME/src/lnn_skills/.agents/agents/lnn-agent.md" ~/.gemini/config/agents/lnn-agent.md
cp -a "$HOME/src/lnn_skills/lnn-quant-training" ~/.gemini/config/skills/
cp -a "$HOME/src/lnn_skills/lnn-model-design" ~/.gemini/config/skills/
cp -a "$HOME/src/lnn_skills/lnn-model-pack-validation" ~/.gemini/config/skills/
cp -a "$HOME/src/lnn_skills/lnn-deployment-optimization" ~/.gemini/config/skills/
```

Antigravity CLI 可用 `/agents` 查看 agent，并通过 `/lnn-deployment-optimization` 显式调用 skill；App 和 IDE 会按任务自动匹配，也可以在输入中提到 skill 名称。CLI 更新 skills 后运行 `/skills reload`，App/IDE 在下次刷新或新一轮对话中读取更新。更新全局 agent 时重新复制对应文件。

Codex 和 Antigravity 都支持 `SKILL.md` 的渐进加载，但 agent 配置格式不同。本仓库保留各自入口文件，详细流程仍以每个 skill 目录中的 canonical `SKILL.md` 和 references 为准。

### 通过 OpenCode agent 使用

全局 agent `lnn-agent` 会根据任务调用 OpenCode 的 `skill` 工具加载所需 skill。可以直接选择 `lnn-agent`，也可以在请求中明确指定，例如：

```text
使用 lnn-agent 将 artifacts/model.onnx 映射到目标 NNBLAS，并完成一致性验证和板端性能评测。目标产品有多个算法引擎，最多迭代 8 轮。
```

agent 会按需要加载 `lnn-deployment-optimization`，并在任务涉及量化、结构适配或常规 tPacker 打包时继续加载相应 skill。单阶段任务只加载对应 skill。

## English

Reusable skills for LNN model design, quantization training, package validation, and hardware deployment optimization.

### Skills

- `lnn-quant-training`: Linger constrained training, QAT, mixed precision, accuracy recovery, ONNX export, and quantized graph validation.
- `lnn-model-design`: Model architecture and toolchain compatibility assessment, Thinker packaging workflow, and toolchain issue handoff.
- `thinker-model-pack-validation`: Thinker package configuration, operator split analysis, memory tuning, and Linger/Thinker consistency validation.
- `lnn-deployment-optimization`: Hardware-aware ONNX mapping, single- and multi-engine kernel organization, NNBLAS reuse, target correctness and performance validation, and evidence-backed experiment iteration.

### Deployment Optimization

Use `lnn-deployment-optimization` to coordinate the other skills for end-to-end deployment tasks. It may call, inspect, repair, or extend the bound toolchain, including tPacker, while retaining an independent mapping path and validating generated results against NNBLAS and target-side evidence.

Toolchain locations vary by environment. Configure or discover local Linger, Thinker, NNBLAS, compiler, simulator, and board paths at runtime. Shared instructions should not rely on developer-machine absolute paths.

### Installing the OpenCode Agent

OpenCode does not install an agent merely because the repository is added to `skills.paths`. After cloning this repository, copy the provided agent file to the global agent directory and add the four canonical skill directories to the global skill search path.

```bash
mkdir -p ~/.config/opencode/agents
cp agents/lnn-agent.md ~/.config/opencode/agents/lnn-agent.md
```

Merge the following field into `~/.config/opencode/opencode.json`, preserving existing configuration. If `skills.paths` already exists, append the four canonical skill directory paths:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "skills": {
    "paths": [
      "/absolute/path/to/lnn_skills/lnn-quant-training",
      "/absolute/path/to/lnn_skills/lnn-model-design",
      "/absolute/path/to/lnn_skills/lnn-model-pack-validation",
      "/absolute/path/to/lnn_skills/lnn-deployment-optimization"
    ]
  }
}
```

Restart OpenCode, then select `lnn-agent`. To update the agent, repeat the copy command from the repository root and restart OpenCode. Skills are read directly from the cloned repository through `skills.paths`, so updating the repository updates the skills.

The repository's `agents/lnn-agent.md` is a distributable template and contains no machine-specific toolchain paths. At runtime, it discovers paths from configuration, environment variables, the project, or user-provided locations. See each skill's `compatibility` and README for its dependencies and usage.

Model selection: The OpenCode agent does not set `model` in frontmatter, so it uses the model selected for the current session or OpenCode's default. The Codex agent does not set a model and inherits the parent session's model. The Antigravity agent uses `model: inherit`. None of these definitions requires a specific model provider. DeepSeek and other models can be used when the relevant framework/provider has the model configured and it supports the tool calls required by the task. For code changes and board-validation workflows, choose a model with reliable tool calling and sufficient context.

## Codex and Antigravity

This repository includes workspace-level entrypoints for Codex and Google Antigravity. When the repository itself is opened as the workspace, both discover skill entrypoints under `.agents/skills/`. Antigravity uses `.agents/agents/lnn-agent.md`, while Codex uses `.codex/agents/lnn-agent.toml`. The two frameworks do not load each other's agent file format.

For global use in other projects, clone this repository to a stable location and install it for the relevant framework. The commands below assume the checkout is at `$HOME/src/lnn_skills`.

Install the Codex global agent and skills:

```bash
mkdir -p ~/.codex/agents ~/.agents/skills
cp "$HOME/src/lnn_skills/.codex/agents/lnn-agent.toml" ~/.codex/agents/lnn-agent.toml
cp -a "$HOME/src/lnn_skills/lnn-quant-training" ~/.agents/skills/
cp -a "$HOME/src/lnn_skills/lnn-model-design" ~/.agents/skills/
cp -a "$HOME/src/lnn_skills/lnn-model-pack-validation" ~/.agents/skills/
cp -a "$HOME/src/lnn_skills/lnn-deployment-optimization" ~/.agents/skills/
```

In Codex, ask it to delegate the task to `lnn-agent`, or name the agent in your prompt. Skills can be invoked explicitly with names such as `$lnn-deployment-optimization`, or selected automatically based on the task. For project-only use, copy the files to that repository's `.codex/agents/` and `.agents/skills/` directories instead.

Install the Antigravity global agent and skills:

```bash
mkdir -p ~/.gemini/config/agents ~/.gemini/config/skills
cp "$HOME/src/lnn_skills/.agents/agents/lnn-agent.md" ~/.gemini/config/agents/lnn-agent.md
cp -a "$HOME/src/lnn_skills/lnn-quant-training" ~/.gemini/config/skills/
cp -a "$HOME/src/lnn_skills/lnn-model-design" ~/.gemini/config/skills/
cp -a "$HOME/src/lnn_skills/lnn-model-pack-validation" ~/.gemini/config/skills/
cp -a "$HOME/src/lnn_skills/lnn-deployment-optimization" ~/.gemini/config/skills/
```

In Antigravity CLI, use `/agents` to inspect the agent and invoke a skill explicitly with `/lnn-deployment-optimization`. The App and IDE can activate skills from the task, or you can mention a skill by name. After updating CLI skills, run `/skills reload`. The App/IDE reads updates on refresh or the next turn. Re-copy the agent file when updating the global agent.

Codex and Antigravity both support progressive loading of `SKILL.md`, but their agent configuration formats differ. This repository provides framework-specific entrypoints while keeping the detailed workflow in each skill's canonical `SKILL.md` and references.

### Using the OpenCode Agent

The global `lnn-agent` selects and loads skills through OpenCode's `skill` tool based on the requested deliverable. Select `lnn-agent` directly or make the routing explicit in the request:

```text
Use lnn-agent to map artifacts/model.onnx to the target NNBLAS and complete consistency validation and board performance measurement. The product has multiple algorithm engines. Limit the search to 8 iterations.
```

The agent loads `lnn-deployment-optimization` as needed, then adds the quantization, architecture, or standard tPacker validation skill when those stages are part of the task. Single-stage requests load only the relevant skill.
