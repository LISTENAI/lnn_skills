#!/usr/bin/env python3
"""Compare matching arrays in float and quantized NPY/NPZ output artifacts."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict


np = None
EPS = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="Float reference .npy or .npz")
    parser.add_argument("candidate", help="Quantized candidate .npy or .npz")
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    parser.add_argument("--output", help="Write the report to this path")
    parser.add_argument("--max-abs", type=float)
    parser.add_argument("--max-relative-l2", type=float)
    parser.add_argument("--min-cosine", type=float)
    parser.add_argument("--min-sqnr", type=float)
    parser.add_argument("--min-top1-agreement", type=float)
    return parser.parse_args()


def require_numpy() -> None:
    global np, EPS
    try:
        import numpy as numpy_module
    except Exception as exc:
        raise SystemExit(f"NumPy is required to compare NPY/NPZ artifacts: {exc}")
    np = numpy_module
    EPS = np.finfo(np.float64).eps


def load_arrays(path: Path) -> Dict[str, np.ndarray]:
    if path.suffix.lower() == ".npy":
        return {"output": np.load(path, allow_pickle=False)}
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as bundle:
            return {key: bundle[key] for key in bundle.files}
    raise SystemExit(f"unsupported artifact type: {path}; use .npy or .npz")


def finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def compare_array(reference: np.ndarray, candidate: np.ndarray) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "reference_shape": list(reference.shape),
        "candidate_shape": list(candidate.shape),
        "reference_dtype": str(reference.dtype),
        "candidate_dtype": str(candidate.dtype),
    }
    if reference.shape != candidate.shape:
        result["issue"] = "shape mismatch"
        return result

    ref = reference.astype(np.float64, copy=False).reshape(-1)
    cand = candidate.astype(np.float64, copy=False).reshape(-1)
    result["elements"] = int(ref.size)
    result["reference_nonfinite"] = int((~np.isfinite(ref)).sum())
    result["candidate_nonfinite"] = int((~np.isfinite(cand)).sum())
    if ref.size == 0:
        result["issue"] = "empty array"
        return result
    if result["reference_nonfinite"] or result["candidate_nonfinite"]:
        result["issue"] = "non-finite values present"
        return result

    error = cand - ref
    abs_error = np.abs(error)
    ref_norm = float(np.linalg.norm(ref))
    error_norm = float(np.linalg.norm(error))
    denominator = float(np.linalg.norm(ref) * np.linalg.norm(cand))
    cosine = float(np.dot(ref, cand) / denominator) if denominator > EPS else (1.0 if error_norm <= EPS else 0.0)
    sqnr = float("inf") if error_norm <= EPS else 20.0 * math.log10(max(ref_norm, EPS) / error_norm)

    result.update(
        {
            "mae": float(abs_error.mean()),
            "rmse": float(np.sqrt(np.mean(error * error))),
            "max_abs": float(abs_error.max()),
            "p50_abs": float(np.quantile(abs_error, 0.50)),
            "p95_abs": float(np.quantile(abs_error, 0.95)),
            "p99_abs": float(np.quantile(abs_error, 0.99)),
            "relative_l2": float(error_norm / max(ref_norm, EPS)),
            "cosine": finite_or_none(cosine),
            "sqnr_db": finite_or_none(sqnr),
        }
    )
    if reference.ndim >= 2 and reference.shape[-1] > 1:
        ref_top1 = np.argmax(reference, axis=-1)
        cand_top1 = np.argmax(candidate, axis=-1)
        result["top1_agreement"] = float(np.mean(ref_top1 == cand_top1))
    else:
        result["top1_agreement"] = None
    return result


def threshold_failures(metrics: Dict[str, Any], args: argparse.Namespace) -> list[str]:
    if "issue" in metrics:
        return [str(metrics["issue"])]
    failures = []
    checks = (
        ("max_abs", args.max_abs, lambda value, limit: value <= limit, "<="),
        ("relative_l2", args.max_relative_l2, lambda value, limit: value <= limit, "<="),
        ("cosine", args.min_cosine, lambda value, limit: value >= limit, ">="),
        ("sqnr_db", args.min_sqnr, lambda value, limit: value >= limit, ">="),
        ("top1_agreement", args.min_top1_agreement, lambda value, limit: value >= limit, ">="),
    )
    for key, limit, predicate, operator in checks:
        if limit is None:
            continue
        value = metrics.get(key)
        if value is None or not predicate(value, limit):
            failures.append(f"{key}={value} does not satisfy {operator} {limit}")
    return failures


def build_report(args: argparse.Namespace) -> Dict[str, Any]:
    reference_path = Path(args.reference).expanduser().resolve()
    candidate_path = Path(args.candidate).expanduser().resolve()
    reference = load_arrays(reference_path)
    candidate = load_arrays(candidate_path)
    common = sorted(reference.keys() & candidate.keys())
    missing_candidate = sorted(reference.keys() - candidate.keys())
    missing_reference = sorted(candidate.keys() - reference.keys())
    arrays = {}
    failures = []

    for key in common:
        metrics = compare_array(reference[key], candidate[key])
        current_failures = threshold_failures(metrics, args)
        metrics["failures"] = current_failures
        arrays[key] = metrics
        failures.extend(f"{key}: {message}" for message in current_failures)
    failures.extend(f"missing candidate array: {key}" for key in missing_candidate)
    failures.extend(f"missing reference array: {key}" for key in missing_reference)
    if not common:
        failures.append("no matching array keys")

    return {
        "reference": str(reference_path),
        "candidate": str(candidate_path),
        "matching_keys": common,
        "missing_candidate_keys": missing_candidate,
        "missing_reference_keys": missing_reference,
        "arrays": arrays,
        "failures": failures,
        "passed": not failures,
    }


def markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Float vs Quantized Output Comparison",
        "",
        f"- Reference: `{report['reference']}`",
        f"- Candidate: `{report['candidate']}`",
        f"- Status: {'PASS' if report['passed'] else 'FAIL'}",
        "",
        "| Array | Shape | MAE | Max abs | Relative L2 | Cosine | SQNR dB | Top-1 agreement |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, metrics in report["arrays"].items():
        shape = "x".join(str(value) for value in metrics["reference_shape"])
        values = [
            key,
            shape,
            metrics.get("mae"),
            metrics.get("max_abs"),
            metrics.get("relative_l2"),
            metrics.get("cosine"),
            metrics.get("sqnr_db"),
            metrics.get("top1_agreement"),
        ]
        lines.append("| " + " | ".join("-" if value is None else str(value) for value in values) + " |")
    lines.extend(["", "## Failures", ""])
    lines.extend(f"- {value}" for value in report["failures"]) if report["failures"] else lines.append("- None")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    require_numpy()
    report = build_report(args)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n" if args.format == "json" else markdown(report)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
