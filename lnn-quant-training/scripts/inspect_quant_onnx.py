#!/usr/bin/env python3
"""Inspect Linger custom-domain nodes and quantization attributes in ONNX."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict


LINGER_DOMAIN = "linger"
CUSTOM_QUANT_PASSTHROUGH_OPS = {"Squeeze"}
SHAPE_OPS = {
    "Cast", "Concat", "Constant", "Expand", "Flatten", "Gather", "Identity",
    "Pad", "Reshape", "Shape", "Slice", "Split", "Squeeze", "Tile", "TopK",
    "Transpose", "Unsqueeze",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Linger-exported ONNX model")
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    parser.add_argument("--output", help="Write the report to this path")
    parser.add_argument("--fail-on-issues", action="store_true")
    parser.add_argument(
        "--fail-on-standard-op",
        dest="fail_on_standard_op",
        action="append",
        default=[],
        help="Fail when this standard-domain op type is present; may be repeated",
    )
    return parser.parse_args()


def require_onnx():
    try:
        import onnx  # type: ignore
        from onnx import helper  # type: ignore
    except Exception as exc:
        raise SystemExit(f"onnx is required: {exc}")
    return onnx, helper


def dimension(dim) -> int | str:
    if dim.HasField("dim_value"):
        return int(dim.dim_value)
    if dim.HasField("dim_param"):
        return str(dim.dim_param)
    return "?"


def value_info(value, onnx) -> Dict[str, Any]:
    tensor_type = value.type.tensor_type
    return {
        "name": value.name,
        "dtype": onnx.TensorProto.DataType.Name(tensor_type.elem_type) if tensor_type.elem_type else "UNKNOWN",
        "shape": [dimension(dim) for dim in tensor_type.shape.dim],
    }


def normalize_attribute(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, tuple):
        return list(value)
    return value


def inspect_model(path: Path, forbidden_standard_ops: list[str]) -> Dict[str, Any]:
    onnx, helper = require_onnx()
    model = onnx.load(str(path))
    checker_error = None
    try:
        onnx.checker.check_model(model)
    except Exception as exc:
        checker_error = str(exc)

    graph = model.graph
    initializer_names = {item.name for item in graph.initializer}
    inputs = [value_info(value, onnx) for value in graph.input if value.name not in initializer_names]
    outputs = [value_info(value, onnx) for value in graph.output]
    custom_counts = Counter()
    standard_counts = Counter()
    standard_compute_counts = Counter()
    bit_counts = Counter()
    platforms = Counter()
    invalid_attributes = []
    missing_attributes = []
    custom_nodes = []

    for index, node in enumerate(graph.node):
        if node.domain == LINGER_DOMAIN:
            custom_counts[node.op_type] += 1
            attrs = {attr.name: normalize_attribute(helper.get_attribute_value(attr)) for attr in node.attribute}
            scale_attrs = {key: value for key, value in attrs.items() if key.startswith("scale_")}
            bit_attrs = {key: value for key, value in attrs.items() if key.endswith("_bits") or key.endswith("_bits_i") or key == "data_bits"}
            platform = attrs.get("platform") or attrs.get("platform_s")
            if platform is not None:
                platforms[str(platform)] += 1
            for key, value in scale_attrs.items():
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    invalid_attributes.append(f"node[{index}] {node.op_type} {key} is not numeric: {value!r}")
                else:
                    if not math.isfinite(numeric) or numeric <= 0:
                        invalid_attributes.append(f"node[{index}] {node.op_type} {key} is invalid: {numeric}")
            for key, value in bit_attrs.items():
                try:
                    numeric = int(value)
                except (TypeError, ValueError):
                    invalid_attributes.append(f"node[{index}] {node.op_type} {key} is not an integer: {value!r}")
                else:
                    bit_counts[numeric] += 1
                    if numeric <= 0 or numeric > 32:
                        invalid_attributes.append(f"node[{index}] {node.op_type} {key} is outside 1..32: {numeric}")

            requires_quant_attributes = node.op_type not in CUSTOM_QUANT_PASSTHROUGH_OPS
            if requires_quant_attributes and not scale_attrs:
                missing_attributes.append(f"node[{index}] {node.op_type} has no scale attribute")
            if requires_quant_attributes and node.op_type != "Dequant" and not bit_attrs:
                missing_attributes.append(f"node[{index}] {node.op_type} has no bit-width attribute")
            if requires_quant_attributes and node.op_type != "Dequant" and platform is None:
                missing_attributes.append(f"node[{index}] {node.op_type} has no platform attribute")
            custom_nodes.append(
                {
                    "index": index,
                    "name": node.name,
                    "op_type": node.op_type,
                    "scales": scale_attrs,
                    "bits": bit_attrs,
                    "platform": platform,
                }
            )
        else:
            standard_counts[node.op_type] += 1
            if node.op_type not in SHAPE_OPS:
                standard_compute_counts[node.op_type] += 1

    issues = []
    if checker_error:
        issues.append(f"ONNX checker failed: {checker_error}")
    if not custom_nodes:
        issues.append("no linger custom-domain nodes were found")
    issues.extend(invalid_attributes)
    issues.extend(missing_attributes)
    for op_type in forbidden_standard_ops:
        count = standard_counts.get(op_type, 0)
        if count:
            issues.append(f"forbidden standard-domain op {op_type} is present {count} time(s)")

    initializer_dtype_counts = Counter(onnx.TensorProto.DataType.Name(item.data_type) for item in graph.initializer)
    initializer_bytes = sum(len(item.raw_data) for item in graph.initializer)
    return {
        "model": str(path),
        "checker_error": checker_error,
        "ir_version": int(model.ir_version),
        "opsets": [{"domain": item.domain, "version": int(item.version)} for item in model.opset_import],
        "inputs": inputs,
        "outputs": outputs,
        "node_count": len(graph.node),
        "linger_node_count": len(custom_nodes),
        "linger_op_counts": dict(sorted(custom_counts.items())),
        "standard_op_counts": dict(sorted(standard_counts.items())),
        "standard_compute_op_counts": dict(sorted(standard_compute_counts.items())),
        "bit_attribute_counts": {str(key): value for key, value in sorted(bit_counts.items())},
        "platform_attribute_counts": dict(sorted(platforms.items())),
        "initializer_count": len(graph.initializer),
        "initializer_raw_bytes": initializer_bytes,
        "initializer_dtype_counts": dict(sorted(initializer_dtype_counts.items())),
        "custom_nodes": custom_nodes,
        "issues": issues,
    }


def markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Linger Quantized ONNX Inspection",
        "",
        f"- Model: `{report['model']}`",
        f"- ONNX checker: {'FAIL' if report['checker_error'] else 'PASS'}",
        f"- Nodes / Linger nodes: {report['node_count']} / {report['linger_node_count']}",
        f"- Bit attributes: `{report['bit_attribute_counts']}`",
        f"- Platforms: `{report['platform_attribute_counts']}`",
        f"- Initializers/raw bytes: {report['initializer_count']} / {report['initializer_raw_bytes']}",
        "",
        "## Graph IO",
        "",
        "| Kind | Name | Dtype | Shape |",
        "| --- | --- | --- | --- |",
    ]
    for kind, values in (("input", report["inputs"]), ("output", report["outputs"])):
        for value in values:
            lines.append(f"| {kind} | `{value['name']}` | {value['dtype']} | `{value['shape']}` |")

    for title, key in (
        ("Linger Ops", "linger_op_counts"),
        ("Standard Compute Ops", "standard_compute_op_counts"),
        ("Initializer Dtypes", "initializer_dtype_counts"),
    ):
        lines.extend(["", f"## {title}", ""])
        values = report[key]
        lines.extend(f"- `{name}`: {count}" for name, count in values.items()) if values else lines.append("- None")

    lines.extend(["", "## Issues", ""])
    lines.extend(f"- {value}" for value in report["issues"]) if report["issues"] else lines.append("- None")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    path = Path(args.model).expanduser().resolve()
    report = inspect_model(path, args.fail_on_standard_op)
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
