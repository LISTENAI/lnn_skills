#!/usr/bin/env python3
"""Generate an author-facing issue bundle for suspected LNN toolchain defects."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


ANSI_RE = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")
LOG_PATTERNS = [
    re.compile(r"AssertionError:\s*.+"),
    re.compile(r"Error occurred:\s*.+"),
    re.compile(r"tForward failed, error code=\s*.+"),
    re.compile(r"invalid parameter.*", re.I),
    re.compile(r"first mismatch tensor:\s*.+", re.I),
    re.compile(r"first mismatch shape:\s*.+", re.I),
    re.compile(r"consisten\w*\s+failed.*", re.I),
    re.compile(r"RuntimeError:\s*.+"),
    re.compile(r"ValueError:\s*.+"),
]


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def find_toolchain_root(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / "linger").is_dir() or not (root / "thinker").is_dir():
            raise SystemExit(f"toolchain root must contain linger/ and thinker/: {root}")
        return root

    script = Path(__file__).resolve()
    seen: set[Path] = set()
    for base in [Path.cwd().resolve(), *script.parents]:
        for cand in [base, *base.parents]:
            if cand in seen:
                continue
            seen.add(cand)
            if (cand / "linger").is_dir() and (cand / "thinker").is_dir():
                return cand
    return None


def ensure_exists(path_str: str) -> Path:
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"artifact does not exist: {path}")
    return path


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-") or "artifact"


def unique_dest(dest_dir: Path, name: str) -> Path:
    base = dest_dir / safe_name(name)
    if not base.exists():
        return base
    stem = base.stem
    suffix = base.suffix
    for idx in range(2, 1000):
        cand = dest_dir / f"{stem}_{idx}{suffix}"
        if not cand.exists():
            return cand
    raise SystemExit(f"could not find unique destination name for {name}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_artifact(src: Path, dest_dir: Path, role: str, manifest: List[Dict[str, Any]], bundle_root: Path) -> str:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = unique_dest(dest_dir, src.name)
    if src.is_dir():
        shutil.copytree(src, dest)
        manifest.append(
            {
                "role": role,
                "source": str(src),
                "bundle_path": str(dest.relative_to(bundle_root)),
                "kind": "directory",
            }
        )
    else:
        shutil.copy2(src, dest)
        manifest.append(
            {
                "role": role,
                "source": str(src),
                "bundle_path": str(dest.relative_to(bundle_root)),
                "kind": "file",
                "sha256": sha256_file(dest),
                "bytes": dest.stat().st_size,
            }
        )
    return str(dest.relative_to(bundle_root))


def maybe_import(module_name: str) -> Dict[str, str]:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return {"status": f"unavailable: {exc}"}
    version = getattr(module, "__version__", None)
    result = {"status": "ok", "module_file": str(getattr(module, "__file__", ""))}
    if version:
        result["version"] = str(version)
    return result


def collect_environment(toolchain_root: Optional[Path]) -> Dict[str, Any]:
    env = {
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "cwd": str(Path.cwd().resolve()),
        "toolchain_root": str(toolchain_root) if toolchain_root else "not found",
        "packages": {
            "torch": maybe_import("torch"),
            "onnx": maybe_import("onnx"),
            "linger": maybe_import("linger"),
        },
    }
    thinker_lib = toolchain_root / "thinker" / "bin" / "libthinker.so" if toolchain_root else None
    env["libthinker_so"] = str(thinker_lib) if thinker_lib and thinker_lib.exists() else "not found"
    return env


def load_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def extract_log_excerpt(paths: Sequence[Path]) -> str:
    for path in paths:
        if not path.exists() or path.is_dir():
            continue
        text = strip_ansi(path.read_text(encoding="utf-8", errors="ignore"))
        for pattern in LOG_PATTERNS:
            match = pattern.search(text)
            if match:
                return match.group(0).strip()
        lines = [line.rstrip() for line in text.splitlines() if line.strip()]
        if lines:
            return "\n".join(lines[-min(6, len(lines)):])
    return "n/a"


def infer_component(args: argparse.Namespace, triage: Dict[str, Any]) -> str:
    if args.component != "auto":
        return args.component
    if args.runtime_log:
        return "runtime"
    if args.tvalidator_log:
        return "tvalidator"
    if args.tpacker_log:
        return "tpacker"
    if args.export_log:
        return "linger"
    primary = ((triage.get("result") or {}).get("primary") or "").lower()
    if primary == "toolchain_issue":
        return "thinker"
    return "thinker"


def infer_first_failing_op(args: argparse.Namespace, triage: Dict[str, Any], excerpt: str) -> str:
    if args.first_failing_op:
        return args.first_failing_op
    result = triage.get("result") or {}
    mismatch_node = result.get("first_mismatch_node") or {}
    if mismatch_node:
        return f"{mismatch_node.get('op_type', '?')} {mismatch_node.get('name', '?')}"
    mismatch = (result.get("tvalidator_log") or {}).get("first_mismatch_tensor")
    if mismatch:
        return mismatch
    if excerpt != "n/a":
        return excerpt.splitlines()[0][:240]
    return "unknown"


def infer_expected(args: argparse.Namespace, component: str) -> str:
    if args.expected:
        return args.expected
    mapping = {
        "linger": "Linger export should complete without program error and emit the expected ONNX.",
        "tpacker": "tpacker should package the provided ONNX without internal assertion or invalid program state.",
        "tvalidator": "tvalidator should pass consistency on the packaged model for the provided input.",
        "runtime": "Thinker runtime should execute the packaged model without invalid parameter or tForward failure.",
        "thinker": "The toolchain stage should complete without program error or unexpected consistency mismatch.",
    }
    return mapping.get(component, mapping["thinker"])


def infer_actual(args: argparse.Namespace, excerpt: str) -> str:
    if args.actual:
        return args.actual
    if excerpt != "n/a":
        return excerpt
    return "See attached logs."


def infer_summary(args: argparse.Namespace, component: str, actual: str, triage: Dict[str, Any]) -> str:
    if args.summary:
        return args.summary
    primary = ((triage.get("result") or {}).get("primary") or "").strip()
    if primary == "toolchain_issue":
        return f"{component} shows a suspected toolchain defect: {actual}"
    return f"{component} issue bundle prepared from the first reproducible failing artifacts."


def infer_why(args: argparse.Namespace, triage: Dict[str, Any], actual: str) -> str:
    if args.why:
        return args.why
    primary = ((triage.get("result") or {}).get("primary") or "").strip()
    if primary == "toolchain_issue":
        return "The blocker triage ranked this as `toolchain_issue`, so the next step is author-side reproduction rather than more architecture churn."
    if "invalid parameter" in actual.lower() or "tforward failed" in actual.lower():
        return "The packaged model reaches a runtime/program error rather than a normal unsupported-op or memory-overflow path."
    if "mismatch" in actual.lower():
        return "The model packages but shows a reproducible consistency mismatch, which suggests a toolchain-side correctness problem."
    return "This bundle captures the smallest currently available reproducible case so the tool authors can verify whether the failure is in the toolchain."


def parse_dynamic_shape_cfg(raw: Optional[str]) -> List[tuple[str, int]]:
    if not raw:
        return []
    result: List[tuple[str, int]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        name, values = item.split("=", 1)
        parts = [int(x) for x in values.split(":") if x]
        if not parts:
            continue
        actual = parts[1] if len(parts) >= 2 else parts[0]
        result.append((name.strip(), actual))
    return result


def infer_onnx_io_counts(onnx_path: Optional[str]) -> tuple[int, int]:
    if not onnx_path:
        return (0, 0)

    try:
        import onnx  # type: ignore
    except Exception:
        return (0, 0)

    try:
        model = onnx.load(Path(onnx_path).expanduser().resolve(), load_external_data=False)
    except Exception:
        return (0, 0)

    initializer_names = {item.name for item in model.graph.initializer}
    input_count = sum(1 for item in model.graph.input if item.name not in initializer_names)
    output_count = len(model.graph.output)
    return (input_count, output_count)


def placeholder_bin_paths(prefix: str, count: int) -> List[str]:
    actual_count = max(1, count)
    return [f"{prefix}_{idx}.bin" for idx in range(actual_count)]


def infer_repro_commands(args: argparse.Namespace, copied: Dict[str, List[str]], toolchain_root: Optional[Path]) -> List[str]:
    if args.repro_cmd:
        return args.repro_cmd

    commands: List[str] = []
    default_root = str(toolchain_root) if toolchain_root else "/path/to/toolchain"
    commands.append(f'TOOLCHAIN_ROOT="${{TOOLCHAIN_ROOT:-{default_root}}}"')
    commands.append('export PYTHONPATH="$TOOLCHAIN_ROOT/thinker/tools${PYTHONPATH:+:$PYTHONPATH}"')

    onnx_rel = next((p for p in copied.get("model", []) if p.endswith(".onnx")), None)
    pkg_rel = next((p for p in copied.get("model", []) if p.endswith(".pkg")), None)
    input_paths = copied.get("inputs", [])
    input_rel = input_paths[0] if input_paths else None
    onnx_input_count, onnx_output_count = infer_onnx_io_counts(args.onnx)

    if args.tvalidator_log and onnx_rel and pkg_rel:
        cmd = (
            f'python3 -m tvalidator.validator -g {shlex.quote(onnx_rel)} '
            f'-r {shlex.quote(pkg_rel)} -l "$TOOLCHAIN_ROOT/thinker/bin/libthinker.so"'
        )
        if input_rel:
            cmd += f" -i {shlex.quote(input_rel)}"
        if args.dynamic_shape:
            cmd += f" --cfg {shlex.quote(args.dynamic_shape)}"
        commands.append(cmd)
        return commands

    if args.runtime_log and pkg_rel:
        if input_paths:
            quoted_inputs = [shlex.quote(p) for p in input_paths]
        else:
            quoted_inputs = [shlex.quote(p) for p in placeholder_bin_paths("inputs/input", onnx_input_count)]
            commands.append("# replace the placeholder input files below with the actual runtime inputs")
        num_input = len(quoted_inputs)
        quoted_outputs = [shlex.quote(p) for p in placeholder_bin_paths("outputs/output", onnx_output_count)]
        dynamic_axes = parse_dynamic_shape_cfg(args.dynamic_shape)
        commands.append("mkdir -p outputs")
        if dynamic_axes:
            axis_args = [shlex.quote(f"{name}:{value}") for name, value in dynamic_axes]
            commands.append("# default values below use the maximum value from each `--dynamic_shape name=min:max:factor` item")
            commands.append(
                f'"$TOOLCHAIN_ROOT/thinker/bin/test_dynamic" {shlex.quote(pkg_rel)} {num_input} {len(axis_args)} ' +
                " ".join(quoted_inputs + axis_args + quoted_outputs)
            )
        else:
            commands.append("# replace the input/output paths below if your runtime harness needs different files")
            commands.append(
                f'"$TOOLCHAIN_ROOT/thinker/bin/test_thinker" {shlex.quote(pkg_rel)} ' +
                " ".join(quoted_inputs + quoted_outputs)
            )
        return commands

    if onnx_rel:
        out_pkg = pkg_rel or "model/repacked.pkg"
        cmd = (
            f"python3 -m tpacker.tpacker -g {shlex.quote(onnx_rel)} "
            f"-p {shlex.quote(args.platform)} -o {shlex.quote(out_pkg)} -d True"
        )
        commands.append(cmd)
        return commands

    commands.append("# add the exact repro command here")
    return commands


def copied_by_role(manifest: Sequence[Dict[str, Any]], role: str) -> List[str]:
    return [item["bundle_path"] for item in manifest if item["role"] == role]


def format_artifacts(manifest: Sequence[Dict[str, Any]], role: str) -> str:
    lines = [f"- `{item['bundle_path']}`" for item in manifest if item["role"] == role]
    return "\n".join(lines) if lines else "- none"


def package_version(environment: Dict[str, Any], name: str) -> str:
    pkg = (environment.get("packages") or {}).get(name) or {}
    return pkg.get("version") or pkg.get("status") or "unknown"


def build_problem_md(
    args: argparse.Namespace,
    component: str,
    environment: Dict[str, Any],
    manifest: Sequence[Dict[str, Any]],
    summary: str,
    expected: str,
    actual: str,
    excerpt: str,
    first_failing_op: str,
    repro_commands: Sequence[str],
    why_text: str,
) -> str:
    model_rel = ", ".join(f"`{p}`" for p in copied_by_role(manifest, "model")) or "none"
    input_shape = args.input_shape or args.dynamic_shape or "not recorded"
    arch_notes = args.architecture_note or ["not recorded"]
    first_command = repro_commands[-1] if repro_commands else "not recorded"
    ret_or_exc = args.return_code or (excerpt.splitlines()[0] if excerpt != "n/a" else "not recorded")
    lines = [
        "# LNN Toolchain Issue",
        "",
        "## Summary",
        "",
        f"- Summary: {summary}",
        f"- Component: {component}",
        f"- Platform: `{args.platform}`",
        f"- Model artifact: {model_rel}",
        f"- Input shape: {input_shape}",
        f"- Expected result: {expected}",
        f"- Actual result: {actual}",
        "",
        "## Environment",
        "",
        f"- Toolchain root: `{environment['toolchain_root']}`",
        f"- Python version: `{environment['python_version']}`",
        f"- Python executable: `{environment['python_executable']}`",
        f"- Build/runtime library path: `{environment['libthinker_so']}`",
        f"- Package versions: `torch={package_version(environment, 'torch')}`, `onnx={package_version(environment, 'onnx')}`, `linger={package_version(environment, 'linger')}`",
        "",
        "## Reproduction",
        "",
        "1. Prepare files in this bundle.",
        "2. Run:",
        "",
        "```bash",
        *repro_commands,
        "```",
        "",
        "3. Observe the failure:",
        "",
        "```text",
        excerpt,
        "```",
        "",
        "## First Failing Evidence",
        "",
        f"- First failing command: `{first_command}`",
        f"- First failing op / tensor / log line: {first_failing_op}",
        f"- Return code / exception: {ret_or_exc}",
        f"- Whether the issue reproduces with random weights: {args.weights_mode}",
        f"- Whether the issue reproduces on a reduced subgraph: {args.reduced_subgraph}",
        "",
        "## Artifacts",
        "",
        "- `problem.md`",
        "- `repro.sh`",
        "- `bundle_manifest.json`",
        "- model files:",
        format_artifacts(manifest, "model"),
        "- input files:",
        format_artifacts(manifest, "inputs"),
        "- logs:",
        format_artifacts(manifest, "logs"),
        "- dumps:",
        format_artifacts(manifest, "dumps"),
        "- extra files:",
        format_artifacts(manifest, "extra"),
        "",
        "## Notes",
        "",
        f"- Architecture-side work already tried: {'; '.join(arch_notes)}",
        f"- Why this now looks like a toolchain defect rather than a normal adaptation issue: {why_text}",
        "",
    ]
    return "\n".join(lines)


def write_repro_sh(path: Path, commands: Sequence[str]) -> None:
    content = "#!/usr/bin/env sh\nset -eu\n\n" + "\n".join(commands) + "\n"
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | 0o111)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-name", required=True, help="short case label used in the bundle directory name")
    parser.add_argument("--platform", required=True, help="target platform")
    parser.add_argument("--toolchain-root", help="directory containing linger/ and thinker/")
    parser.add_argument("--out-dir", help="bundle directory; default lnn_model_design_reports/<case>_author_issue")
    parser.add_argument("--component", default="auto", choices=["auto", "linger", "thinker", "tpacker", "tvalidator", "runtime"])
    parser.add_argument("--summary", help="one-line issue summary")
    parser.add_argument("--expected", help="expected result")
    parser.add_argument("--actual", help="actual result")
    parser.add_argument("--input-shape", help="exact input shape")
    parser.add_argument("--dynamic-shape", help="dynamic input cfg/range")
    parser.add_argument("--first-failing-op", help="first failing op/tensor/log token")
    parser.add_argument("--return-code", help="return code or exception name")
    parser.add_argument("--weights-mode", default="unknown", choices=["unknown", "original", "random"])
    parser.add_argument("--reduced-subgraph", default="unknown", help="yes/no/path/description for reduced subgraph reproduction")
    parser.add_argument("--why", help="why the case looks like a toolchain defect")
    parser.add_argument("--architecture-note", action="append", default=[], help="architecture-side attempts already tried")
    parser.add_argument("--repro-cmd", action="append", default=[], help="exact repro command; may be repeated")
    parser.add_argument("--onnx", help="minimal ONNX reproducer")
    parser.add_argument("--pkg", help="packaged model artifact if available")
    parser.add_argument("--model-script", action="append", default=[], help="minimal Python export/build script")
    parser.add_argument("--input-artifact", action="append", default=[], help="required input/config artifact")
    parser.add_argument("--log", action="append", default=[], help="additional log file")
    parser.add_argument("--dump", action="append", default=[], help="tensor dump or debug dump path")
    parser.add_argument("--extra-artifact", action="append", default=[], help="extra file or directory to include")
    parser.add_argument("--triage-json", help="triage result JSON")
    parser.add_argument("--tpacker-log", help="tpacker log")
    parser.add_argument("--tvalidator-log", help="tvalidator log")
    parser.add_argument("--runtime-log", help="runtime log")
    parser.add_argument("--export-log", help="Linger export log")
    args = parser.parse_args(argv)

    toolchain_root = find_toolchain_root(args.toolchain_root)
    default_out = Path("lnn_model_design_reports") / f"{safe_name(args.case_name)}_author_issue"
    bundle_root = Path(args.out_dir).expanduser().resolve() if args.out_dir else (Path.cwd() / default_out).resolve()
    if bundle_root.exists() and any(bundle_root.iterdir()):
        raise SystemExit(f"bundle directory already exists and is not empty: {bundle_root}")
    bundle_root.mkdir(parents=True, exist_ok=True)

    triage = load_json(Path(args.triage_json).expanduser().resolve()) if args.triage_json else {}
    component = infer_component(args, triage)

    manifest: List[Dict[str, Any]] = []
    copied: Dict[str, List[str]] = {"model": [], "inputs": [], "logs": [], "dumps": [], "extra": []}

    for raw in [args.onnx, args.pkg, *args.model_script]:
        if raw:
            copied["model"].append(copy_artifact(ensure_exists(raw), bundle_root / "model", "model", manifest, bundle_root))

    for raw in args.input_artifact:
        copied["inputs"].append(copy_artifact(ensure_exists(raw), bundle_root / "inputs", "inputs", manifest, bundle_root))

    for raw in [args.triage_json, args.tpacker_log, args.tvalidator_log, args.runtime_log, args.export_log, *args.log]:
        if raw:
            copied["logs"].append(copy_artifact(ensure_exists(raw), bundle_root / "logs", "logs", manifest, bundle_root))

    for raw in args.dump:
        copied["dumps"].append(copy_artifact(ensure_exists(raw), bundle_root / "dumps", "dumps", manifest, bundle_root))

    for raw in args.extra_artifact:
        copied["extra"].append(copy_artifact(ensure_exists(raw), bundle_root / "extra", "extra", manifest, bundle_root))

    environment = collect_environment(toolchain_root)
    log_paths = [ensure_exists(p) for p in [args.tvalidator_log, args.runtime_log, args.tpacker_log, args.export_log, *args.log] if p]
    excerpt = extract_log_excerpt(log_paths)
    actual = infer_actual(args, excerpt)
    summary = infer_summary(args, component, actual, triage)
    expected = infer_expected(args, component)
    first_failing_op = infer_first_failing_op(args, triage, excerpt)
    why_text = infer_why(args, triage, actual)
    repro_commands = infer_repro_commands(args, copied, toolchain_root)

    problem_md = build_problem_md(
        args,
        component,
        environment,
        manifest,
        summary,
        expected,
        actual,
        excerpt,
        first_failing_op,
        repro_commands,
        why_text,
    )
    (bundle_root / "problem.md").write_text(problem_md, encoding="utf-8")
    write_repro_sh(bundle_root / "repro.sh", repro_commands)

    metadata = {
        "case_name": args.case_name,
        "platform": args.platform,
        "component": component,
        "summary": summary,
        "expected": expected,
        "actual": actual,
        "input_shape": args.input_shape,
        "dynamic_shape": args.dynamic_shape,
        "first_failing_op": first_failing_op,
        "return_code": args.return_code,
        "weights_mode": args.weights_mode,
        "reduced_subgraph": args.reduced_subgraph,
        "why": why_text,
        "repro_commands": repro_commands,
        "environment": environment,
        "manifest": manifest,
        "triage_primary": ((triage.get("result") or {}).get("primary")),
    }
    (bundle_root / "bundle_manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print(f"bundle_root: {bundle_root}")
    print(f"problem_md: {bundle_root / 'problem.md'}")
    print(f"repro_sh: {bundle_root / 'repro.sh'}")
    print(f"manifest: {bundle_root / 'bundle_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
