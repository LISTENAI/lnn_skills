#!/usr/bin/env python3
"""Run a practical ONNX gate: capability scan, static audit, Thinker tpacker, blocker triage, and optional author handoff bundle generation."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
COLLECT = SCRIPT_DIR / "collect_toolchain_capabilities.py"
INSPECT = SCRIPT_DIR / "inspect_onnx_model.py"
TRIAGE = SCRIPT_DIR / "triage_gate_blocker.py"
AUTHOR_BUNDLE = SCRIPT_DIR / "generate_author_issue_bundle.py"


def find_toolchain_root(explicit: Optional[str]) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    for base in [Path.cwd().resolve(), *Path(__file__).resolve().parents]:
        for cand in [base, *base.parents]:
            if (cand / "linger").is_dir() and (cand / "thinker").is_dir():
                return cand
    raise SystemExit("could not find toolchain root; pass --toolchain-root")


def run(cmd: List[str], log: Path, env: Optional[dict] = None) -> int:
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    log.write_text(proc.stdout, encoding="utf-8")
    return proc.returncode


def tpacker_command(root: Path, args, output_pkg: Path) -> tuple[List[str], dict]:
    env = os.environ.copy()
    pythonpath = str(root / "thinker" / "tools")
    env["PYTHONPATH"] = pythonpath + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    exe = shutil.which("tpacker")
    if exe:
        cmd = [exe]
    else:
        cmd = [sys.executable, "-m", "tpacker.tpacker"]
    cmd += ["-g", str(Path(args.onnx).resolve()), "-p", args.platform, "-o", str(output_pkg), "-d", str(args.dump)]
    for name in ["ramsize", "psramsize", "threshold1", "threshold2", "threshold3", "threshold4"]:
        value = getattr(args, name)
        if value is not None:
            cmd += ["--" + name, str(value)]
    if args.dynamic_shape:
        cmd += ["--dynamic_shape", args.dynamic_shape]
    if args.memory:
        cmd += ["--memory", args.memory]
    if args.isstream:
        cmd += ["--isstream", args.isstream]
    if args.dma_prefetch is not None:
        cmd += ["--dma_prefetch", args.dma_prefetch]
    return cmd, env


def find_memory_report(root: Path, onnx_path: Path) -> Optional[Path]:
    workspace_root = root / "workspace"
    case_dir = workspace_root / onnx_path.stem
    direct = case_dir / f"{onnx_path.stem}_memory_report.txt"
    if direct.exists():
        return direct
    if case_dir.is_dir():
        candidates = sorted(case_dir.glob("*_memory_report.txt"))
        if candidates:
            return candidates[0]
    if workspace_root.is_dir():
        candidates = sorted(workspace_root.glob(f"**/{onnx_path.stem}_memory_report.txt"))
        if candidates:
            return candidates[0]
    return None


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def unique_dir(base: Path) -> Path:
    if not base.exists() or not any(base.iterdir()):
        return base
    parent = base.parent
    stem = base.name
    for idx in range(2, 1000):
        cand = parent / f"{stem}_{idx}"
        if not cand.exists() or not any(cand.iterdir()):
            return cand
    raise SystemExit(f"could not find unique directory name for {base}")


def infer_input_shape(inspect_json: Path) -> Optional[str]:
    if not inspect_json.exists():
        return None
    data = load_json(inspect_json)
    inputs = data.get("inputs") or []
    if not inputs:
        return None
    shape = inputs[0].get("shape") or []
    if not shape:
        return None
    return "x".join(str(dim) for dim in shape)


def parse_tvalidator_status(path: Optional[str]) -> dict:
    if not path:
        return {"provided": False, "failed": False, "passed": False, "label": "not_provided"}
    log_path = Path(path).expanduser().resolve()
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    lower = text.lower()
    failed = (
        "Consistency verification failed!" in text
        or re.search(r"tForward failed with code:\s*\d+", text) is not None
        or ("invalid" in lower and "parameter" in lower)
    )
    passed = "Consistency verification passed!" in text or "✔ Consistency verification passed!" in text
    label = "failed" if failed else "passed" if passed else "provided"
    return {"provided": True, "failed": failed, "passed": passed, "label": label, "path": log_path}


def parse_runtime_status(path: Optional[str]) -> dict:
    if not path:
        return {"provided": False, "failed": False, "passed": False, "label": "not_provided"}
    log_path = Path(path).expanduser().resolve()
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    lower = text.lower()
    failed = (
        re.search(r"tForward failed(?: with code:|, error code=)\s*\d+", text) is not None
        or ("invalid" in lower and "parameter" in lower)
        or "AssertionError:" in text
        or "RuntimeError:" in text
        or "ValueError:" in text
    )
    label = "failed" if failed else "provided"
    return {"provided": True, "failed": failed, "passed": False, "label": label, "path": log_path}


def run_blocker_triage(
    onnx_path: Path,
    platform: str,
    cap_json: Path,
    tpacker_log: Path,
    memory_report: Optional[Path],
    tvalidator_log: Optional[Path],
    runtime_log: Optional[Path],
    out_dir: Path,
) -> dict:
    triage_json = out_dir / "blocker_triage.json"
    triage_md = out_dir / "blocker_triage.md"

    base_cmd = [
        sys.executable,
        str(TRIAGE),
        "--onnx",
        str(onnx_path),
        "--platform",
        platform,
        "--capabilities-json",
        str(cap_json),
    ]
    if tpacker_log.exists():
        base_cmd += ["--tpacker-log", str(tpacker_log)]
    if memory_report is not None:
        base_cmd += ["--memory-report", str(memory_report)]
    if tvalidator_log is not None:
        base_cmd += ["--tvalidator-log", str(tvalidator_log)]
    if runtime_log is not None:
        base_cmd += ["--runtime-log", str(runtime_log)]

    rc_json = run(base_cmd + ["--format", "json", "--output", str(triage_json)], out_dir / "triage_json.log")
    rc_md = run(base_cmd + ["--format", "markdown", "--output", str(triage_md)], out_dir / "triage_markdown.log")
    triage_data = load_json(triage_json) if triage_json.exists() else {}
    return {
        "json": triage_json,
        "markdown": triage_md,
        "memory_report": memory_report,
        "tvalidator_log": tvalidator_log,
        "runtime_log": runtime_log,
        "rc_json": rc_json,
        "rc_markdown": rc_md,
        "data": triage_data,
        "primary": ((triage_data.get("result") or {}).get("primary")),
    }


def run_author_bundle(
    args,
    onnx_path: Path,
    inspect_json: Path,
    tpacker_log: Path,
    triage: dict,
    pkg: Path,
    memory_report: Optional[Path],
    out_dir: Path,
) -> Optional[dict]:
    primary = triage.get("primary")
    if not args.force_author_bundle:
        if not args.auto_author_bundle or primary != "toolchain_issue":
            return None

    bundle_base = Path(args.author_bundle_dir).expanduser().resolve() if args.author_bundle_dir else out_dir.parent / f"{out_dir.name}_author_issue"
    bundle_dir = unique_dir(bundle_base)
    case_name = args.author_case_name or bundle_base.name.removesuffix("_author_issue")

    cmd = [
        sys.executable,
        str(AUTHOR_BUNDLE),
        "--case-name",
        case_name,
        "--platform",
        args.platform,
        "--out-dir",
        str(bundle_dir),
        "--onnx",
        str(onnx_path),
        "--triage-json",
        str(triage["json"]),
    ]
    if tpacker_log.exists():
        cmd += ["--tpacker-log", str(tpacker_log)]
    if pkg.exists():
        cmd += ["--pkg", str(pkg)]
    if args.tvalidator_log:
        cmd += ["--tvalidator-log", str(Path(args.tvalidator_log).expanduser().resolve())]
    if args.runtime_log:
        cmd += ["--runtime-log", str(Path(args.runtime_log).expanduser().resolve())]

    input_shape = args.author_input_shape or infer_input_shape(inspect_json)
    if input_shape:
        cmd += ["--input-shape", input_shape]
    if args.dynamic_shape:
        cmd += ["--dynamic-shape", args.dynamic_shape]
    for item in args.author_model_script:
        cmd += ["--model-script", item]
    for item in args.author_input_artifact:
        cmd += ["--input-artifact", item]
    for item in args.author_extra_artifact:
        cmd += ["--extra-artifact", item]
    if memory_report is not None:
        cmd += ["--extra-artifact", str(memory_report)]
    for item in args.author_architecture_note:
        cmd += ["--architecture-note", item]
    for item in args.author_repro_cmd:
        cmd += ["--repro-cmd", item]

    log = out_dir / "author_bundle.log"
    rc = run(cmd, log)
    return {
        "dir": bundle_dir,
        "log": log,
        "rc": rc,
        "primary": primary,
        "case_name": case_name,
    }


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True, help="ONNX model path")
    parser.add_argument("--platform", required=True, help="target platform")
    parser.add_argument("--toolchain-root", help="directory containing linger/ and thinker/")
    parser.add_argument("--out-dir", default="lnn_gate", help="directory for reports/logs")
    parser.add_argument("--skip-tpacker", action="store_true", help="only collect capabilities and inspect ONNX")
    parser.add_argument("--skip-triage", action="store_true", help="do not run blocker triage when failure evidence exists")
    parser.add_argument("--tvalidator-log", help="optional existing tvalidator log path to triage runtime/consistency failures")
    parser.add_argument("--runtime-log", help="optional existing runtime/test_thinker/test_dynamic log path to triage runtime failures")
    parser.add_argument("--auto-author-bundle", action="store_true", help="auto-generate an author issue bundle when blocker triage ranks toolchain_issue")
    parser.add_argument("--force-author-bundle", action="store_true", help="generate an author issue bundle whenever blocker triage runs")
    parser.add_argument("--author-bundle-dir", help="override auto-generated author issue bundle directory")
    parser.add_argument("--author-case-name", help="override author issue bundle case name")
    parser.add_argument("--author-input-shape", help="exact input shape string to record in the author issue bundle")
    parser.add_argument("--author-model-script", action="append", default=[], help="model/export script to copy into the author issue bundle")
    parser.add_argument("--author-input-artifact", action="append", default=[], help="input/config artifact to copy into the author issue bundle")
    parser.add_argument("--author-extra-artifact", action="append", default=[], help="extra artifact to copy into the author issue bundle")
    parser.add_argument("--author-architecture-note", action="append", default=[], help="architecture-side attempts already tried")
    parser.add_argument("--author-repro-cmd", action="append", default=[], help="exact repro command to write into the author issue bundle")
    parser.add_argument("--dump", default="True", help="tpacker dump flag")
    parser.add_argument("--dynamic_shape", help="tpacker dynamic shape string")
    parser.add_argument("--memory", help="tpacker memory placement string")
    parser.add_argument("--isstream", choices=["split_h", "split_w"], help="tpacker stream mode")
    parser.add_argument("--dma_prefetch", choices=["True", "False", "true", "false", "1", "0"], help="tpacker DMA prefetch")
    parser.add_argument("--ramsize", type=int)
    parser.add_argument("--psramsize", type=int)
    parser.add_argument("--threshold1", type=int)
    parser.add_argument("--threshold2", type=int)
    parser.add_argument("--threshold3", type=int)
    parser.add_argument("--threshold4", type=int)
    args = parser.parse_args(argv)

    root = find_toolchain_root(args.toolchain_root)
    onnx_path = Path(args.onnx).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cap_json = out_dir / "capabilities.json"
    cap_md = out_dir / "capabilities.md"
    inspect_md = out_dir / "onnx_audit.md"
    inspect_json = out_dir / "onnx_audit.json"
    summary = out_dir / "summary.md"
    pkg = out_dir / "model.pkg"
    tpacker_log = out_dir / "tpacker.log"
    memory_report = find_memory_report(root, onnx_path)
    tvalidator_status = parse_tvalidator_status(args.tvalidator_log)
    runtime_status = parse_runtime_status(args.runtime_log)

    rc_collect_json = run([
        sys.executable,
        str(COLLECT),
        "--toolchain-root",
        str(root),
        "--platform",
        args.platform,
        "--format",
        "json",
        "--output",
        str(cap_json),
    ], out_dir / "collect_json.log")
    rc_collect_md = run([
        sys.executable,
        str(COLLECT),
        "--toolchain-root",
        str(root),
        "--platform",
        args.platform,
        "--format",
        "markdown",
        "--output",
        str(cap_md),
    ], out_dir / "collect_markdown.log")

    rc_inspect_json = run([
        sys.executable,
        str(INSPECT),
        str(onnx_path),
        "--capabilities-json",
        str(cap_json),
        "--platform",
        args.platform,
        "--format",
        "json",
        "--output",
        str(inspect_json),
    ], out_dir / "inspect_json.log")
    rc_inspect_md = run([
        sys.executable,
        str(INSPECT),
        str(onnx_path),
        "--capabilities-json",
        str(cap_json),
        "--platform",
        args.platform,
        "--format",
        "markdown",
        "--output",
        str(inspect_md),
    ], out_dir / "inspect_markdown.log")

    rc_tpacker = None
    triage = None
    author_bundle = None
    cmd: List[str] = []
    if not args.skip_tpacker:
        cmd, env = tpacker_command(root, args, pkg)
        rc_tpacker = run(cmd, tpacker_log, env=env)

    validation_failed = tvalidator_status["failed"] or runtime_status["failed"]
    should_triage = not args.skip_triage and ((rc_tpacker not in (None, 0)) or validation_failed)
    if should_triage:
        triage = run_blocker_triage(
            onnx_path=onnx_path,
            platform=args.platform,
            cap_json=cap_json,
            tpacker_log=tpacker_log,
            memory_report=memory_report,
            tvalidator_log=tvalidator_status.get("path") if tvalidator_status["failed"] else None,
            runtime_log=runtime_status.get("path") if runtime_status["failed"] else None,
            out_dir=out_dir,
        )
        if args.auto_author_bundle or args.force_author_bundle:
            author_bundle = run_author_bundle(
                args=args,
                onnx_path=onnx_path,
                inspect_json=inspect_json,
                tpacker_log=tpacker_log,
                triage=triage,
                pkg=pkg,
                memory_report=memory_report,
                out_dir=out_dir,
            )

    lines = [
        "# LNN Toolchain Gate Summary",
        "",
        f"- Toolchain root: `{root}`",
        f"- ONNX: `{onnx_path}`",
        f"- Platform: `{args.platform}`",
        f"- Capability scan JSON: `{cap_json}` rc={rc_collect_json}",
        f"- Capability scan MD: `{cap_md}` rc={rc_collect_md}",
        f"- ONNX audit JSON: `{inspect_json}` rc={rc_inspect_json}",
        f"- ONNX audit MD: `{inspect_md}` rc={rc_inspect_md}",
    ]
    if args.skip_tpacker:
        lines.append("- tpacker: skipped")
    else:
        lines.append(f"- tpacker command: `{' '.join(cmd)}`")
        lines.append(f"- tpacker log: `{tpacker_log}` rc={rc_tpacker}")
        lines.append(f"- package: `{pkg}`")
    if args.tvalidator_log:
        lines.append(f"- tvalidator log: `{Path(args.tvalidator_log).expanduser().resolve()}` status={tvalidator_status['label']}")
    if args.runtime_log:
        lines.append(f"- runtime log: `{Path(args.runtime_log).expanduser().resolve()}` status={runtime_status['label']}")
    if triage is not None:
        lines.append(f"- blocker triage JSON: `{triage['json']}` rc={triage['rc_json']}")
        lines.append(f"- blocker triage MD: `{triage['markdown']}` rc={triage['rc_markdown']}")
        if triage.get("primary"):
            lines.append(f"- blocker triage primary: `{triage['primary']}`")
        if triage.get("memory_report") is not None:
            lines.append(f"- memory report: `{triage['memory_report']}`")
    elif ((rc_tpacker not in (None, 0)) or validation_failed) and args.skip_triage:
        lines.append("- blocker triage: skipped by flag")
    if author_bundle is not None:
        lines.append(f"- author issue bundle: `{author_bundle['dir']}` rc={author_bundle['rc']}")
        lines.append(f"- author bundle log: `{author_bundle['log']}`")
    lines.append("")

    if validation_failed:
        if triage is not None and triage.get("primary") == "toolchain_issue":
            if author_bundle is not None:
                lines.append("Verdict: packaging completed, but the provided runtime/validation log indicates a likely toolchain issue. Inspect `blocker_triage.md` and the author issue bundle.")
            else:
                lines.append("Verdict: packaging completed, but the provided runtime/validation log indicates a likely toolchain issue. Inspect `blocker_triage.md` and prepare an author issue bundle.")
        elif triage is not None:
            lines.append("Verdict: packaging completed, but the provided runtime/validation log indicates a deployment failure. Inspect `blocker_triage.md` first to decide whether the next move targets structure, split policy, threshold tuning, or a toolchain issue.")
        else:
            lines.append("Verdict: packaging completed, but the provided runtime/validation log indicates a deployment failure. Inspect the first failing log and triage it.")
    elif rc_tpacker == 0:
        if tvalidator_status["passed"]:
            lines.append("Verdict: tpacker PASS and the provided tvalidator log PASS. Continue with performance profiling or board integration.")
        elif tvalidator_status["provided"] or runtime_status["provided"]:
            lines.append("Verdict: tpacker PASS. Additional runtime/validation logs were provided but no explicit failure was detected; inspect them manually if needed.")
        else:
            lines.append("Verdict: tpacker PASS. Continue with tvalidator or runtime validation when inputs are available.")
    elif rc_tpacker is None:
        lines.append("Verdict: static gate only. Run tpacker for deployment signoff.")
    else:
        if triage is not None and triage.get("primary") == "toolchain_issue":
            if author_bundle is not None:
                lines.append("Verdict: tpacker FAIL with a likely toolchain issue. Inspect `blocker_triage.md` and the author issue bundle.")
            else:
                lines.append("Verdict: tpacker FAIL with a likely toolchain issue. Inspect `blocker_triage.md` and prepare an author issue bundle.")
        elif triage is not None:
            lines.append("Verdict: tpacker FAIL. Inspect `blocker_triage.md` first to decide whether the next move targets structure, split policy, threshold tuning, or a toolchain issue.")
        else:
            lines.append("Verdict: tpacker FAIL. Inspect tpacker.log and update the architecture or memory settings.")
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.read_text(encoding="utf-8"))

    failures = [rc_collect_json, rc_collect_md, rc_inspect_json, rc_inspect_md]
    if rc_tpacker is not None:
        failures.append(rc_tpacker)
    if triage is not None:
        failures.extend([triage["rc_json"], triage["rc_markdown"]])
    if author_bundle is not None:
        failures.append(author_bundle["rc"])
    if validation_failed:
        failures.append(1)
    return 0 if all(code == 0 for code in failures) else 1


if __name__ == "__main__":
    raise SystemExit(main())
