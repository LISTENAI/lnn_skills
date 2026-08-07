#!/usr/bin/env python3
"""Inspect Linger quantizer state in a trusted PyTorch checkpoint."""
from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Mapping


STATE_FIELDS = {"scale", "is_init", "is_calibrate", "running_data", "learning_data"}
WRAPPER_KEYS = ("model", "state_dict", "model_state_dict")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Checkpoint containing a state_dict")
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    parser.add_argument("--output", help="Write the report to this path")
    parser.add_argument(
        "--allow-unsafe-load",
        action="store_true",
        help="Allow torch.load without weights_only=True on old PyTorch versions",
    )
    parser.add_argument("--fail-on-issues", action="store_true")
    return parser.parse_args()


def load_checkpoint(path: Path, allow_unsafe: bool):
    try:
        import torch
    except Exception as exc:
        raise SystemExit(f"PyTorch is required: {exc}")

    parameters = inspect.signature(torch.load).parameters
    if "weights_only" in parameters:
        return torch.load(path, map_location="cpu", weights_only=True)
    if not allow_unsafe:
        raise SystemExit(
            "this PyTorch version does not support weights_only=True; "
            "inspect only a trusted checkpoint and pass --allow-unsafe-load"
        )
    return torch.load(path, map_location="cpu")


def tensor_mapping(value: Any) -> bool:
    if not isinstance(value, Mapping) or not value:
        return False
    return any(hasattr(item, "detach") for item in value.values())


def unwrap_state_dict(value: Any) -> tuple[Mapping[str, Any], str]:
    if tensor_mapping(value):
        return value, "root"
    if isinstance(value, Mapping):
        for key in WRAPPER_KEYS:
            candidate = value.get(key)
            if tensor_mapping(candidate):
                return candidate, key
    raise SystemExit("could not find a tensor state_dict at root/model/state_dict/model_state_dict")


def scalar(value: Any) -> float | bool | None:
    try:
        detached = value.detach().cpu()
        if detached.numel() != 1:
            return None
        item = detached.item()
        return bool(item) if detached.dtype.name == "bool" else float(item)
    except Exception:
        try:
            item = value.detach().cpu().item()
            return bool(item) if isinstance(item, bool) else float(item)
        except Exception:
            return None


def analyze(path: Path, state: Mapping[str, Any], wrapper: str) -> Dict[str, Any]:
    quantizers: Dict[str, Dict[str, Any]] = {}
    nonfinite_tensors = []
    tensor_count = 0
    parameter_count = 0

    for key, value in state.items():
        if not hasattr(value, "detach"):
            continue
        tensor_count += 1
        try:
            tensor = value.detach().cpu()
            parameter_count += int(tensor.numel())
            if tensor.is_floating_point() and not bool(tensor.isfinite().all()):
                nonfinite_tensors.append(key)
        except Exception:
            pass

        prefix, dot, field = key.rpartition(".")
        if not dot or field not in STATE_FIELDS or "quantizer" not in prefix:
            continue
        quantizers.setdefault(prefix, {})[field] = scalar(value)

    issues = []
    warnings = []
    field_counts = Counter()
    scales = []
    mom_uninitialized = []
    tqt_uncalibrated = []

    for name, fields in quantizers.items():
        field_counts.update(fields)
        scale = fields.get("scale")
        if isinstance(scale, (int, float)):
            scales.append(float(scale))
            if not math.isfinite(float(scale)) or float(scale) <= 0:
                issues.append(f"{name}.scale is invalid: {scale}")
        if fields.get("is_init") is False:
            mom_uninitialized.append(name)
        running = fields.get("running_data")
        if fields.get("is_init") is True and isinstance(running, (int, float)) and running <= 0:
            issues.append(f"{name}.running_data is non-positive after MOM initialization: {running}")
        if fields.get("is_calibrate") is False:
            tqt_uncalibrated.append(name)
        learning = fields.get("learning_data")
        if isinstance(learning, (int, float)) and not math.isfinite(float(learning)):
            issues.append(f"{name}.learning_data is non-finite: {learning}")

    if not quantizers:
        issues.append("no Linger quantizer state keys were found")
    if nonfinite_tensors:
        issues.append(f"{len(nonfinite_tensors)} floating tensors contain NaN/Inf")
    if mom_uninitialized:
        warnings.append(f"{len(mom_uninitialized)} MOM quantizers have is_init=false")
    if tqt_uncalibrated:
        warnings.append(
            f"{len(tqt_uncalibrated)} TQT quantizers have is_calibrate=false; "
            "this is informational when QAT trained learning_data without explicit calibration"
        )

    return {
        "checkpoint": str(path),
        "state_dict_wrapper": wrapper,
        "tensor_count": tensor_count,
        "tensor_elements": parameter_count,
        "quantizer_count": len(quantizers),
        "quantizer_field_counts": dict(sorted(field_counts.items())),
        "scale_summary": {
            "count": len(scales),
            "min": min(scales) if scales else None,
            "max": max(scales) if scales else None,
            "equal_to_one": sum(value == 1.0 for value in scales),
        },
        "mom_uninitialized": mom_uninitialized,
        "tqt_uncalibrated": tqt_uncalibrated,
        "nonfinite_tensors": nonfinite_tensors,
        "issues": issues,
        "warnings": warnings,
    }


def markdown(report: Dict[str, Any]) -> str:
    scales = report["scale_summary"]
    lines = [
        "# Linger Quant Checkpoint Inspection",
        "",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- State dict wrapper: `{report['state_dict_wrapper']}`",
        f"- Tensor entries/elements: {report['tensor_count']} / {report['tensor_elements']}",
        f"- Quantizers: {report['quantizer_count']}",
        f"- Scales: count={scales['count']}, min={scales['min']}, max={scales['max']}, equal_to_one={scales['equal_to_one']}",
        "",
        "## Quantizer Fields",
        "",
    ]
    for key, count in report["quantizer_field_counts"].items():
        lines.append(f"- `{key}`: {count}")
    if not report["quantizer_field_counts"]:
        lines.append("- None")

    for title, key in (("Issues", "issues"), ("Warnings", "warnings")):
        lines.extend(["", f"## {title}", ""])
        values = report[key]
        lines.extend(f"- {value}" for value in values) if values else lines.append("- None")
    if report["mom_uninitialized"]:
        lines.extend(["", "## MOM Uninitialized", ""])
        lines.extend(f"- `{name}`" for name in report["mom_uninitialized"])
    if report["tqt_uncalibrated"]:
        lines.extend(["", "## TQT Not Explicitly Calibrated", ""])
        lines.extend(f"- `{name}`" for name in report["tqt_uncalibrated"])
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    path = Path(args.checkpoint).expanduser().resolve()
    checkpoint = load_checkpoint(path, args.allow_unsafe_load)
    state, wrapper = unwrap_state_dict(checkpoint)
    report = analyze(path, state, wrapper)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n" if args.format == "json" else markdown(report)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 2 if args.fail_on_issues and report["issues"] else 0


if __name__ == "__main__":
    sys.exit(main())

