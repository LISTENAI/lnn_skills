#!/usr/bin/env python3
"""Inspect an ONNX model for LNN/Linger/Thinker architecture gating."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


QUANT_TO_THINKER = {
    "QConv1d": "Conv1dInt",
    "QConv2d": "Conv2dInt",
    "QConvTranspose1d": "ConvTranspose2dInt",
    "QConvTranspose2d": "ConvTranspose2dInt",
    "QLinear": "LinearInt",
    "QAvgPool1d": "AvgPool2dInt",
    "QAvgPool2d": "AvgPool2dInt",
    "QMaxPool1d": "MaxPool",
    "QMaxPool2d": "MaxPool",
    "QGRU": "GRUInt",
    "QLSTM": "LSTMInt",
    "QBmm": "BmmInt",
    "QSigmoid": "iqSigmoid",
    "QTanh": "iqTanh",
    "QCat": "iqCat",
    "QAdd": "iqAdd",
    "QMul": "iqMul",
    "QSoftmax": "SoftmaxInt",
    "QLayerNorm": "LayerNormInt",
    "QLayerNorm2d": "LayerNormInt",
    "QBatchNorm2d": "BatchNorm2dInt",
    "Relu": "Relu",
    "Clip": "Clip",
    "Transpose": "Transpose",
    "Reshape": "Reshape",
    "Squeeze": "Squeeze",
    "Unsqueeze": "Unsqueeze",
    "Flatten": "Flatten",
    "Slice": "Slice",
    "Split": "Split",
    "Gather": "Gather",
    "Tile": "Tile",
    "Cast": "Cast",
    "Quant": "Quant",
    "Dequant": "Dequant",
}


def require_onnx():
    try:
        import onnx  # type: ignore
        from onnx import shape_inference  # type: ignore
        return onnx, shape_inference
    except Exception as exc:  # pragma: no cover - depends on environment
        raise SystemExit(
            "Python package 'onnx' is required for ONNX inspection. "
            "Install/use the Linger+Thinker environment or rely on manual/static audit. "
            f"Import error: {exc}"
        )


def dtype_table(onnx) -> Dict[int, Tuple[str, int]]:
    tp = onnx.TensorProto
    return {
        tp.FLOAT: ("float32", 4),
        tp.UINT8: ("uint8", 1),
        tp.INT8: ("int8", 1),
        tp.UINT16: ("uint16", 2),
        tp.INT16: ("int16", 2),
        tp.INT32: ("int32", 4),
        tp.INT64: ("int64", 8),
        tp.FLOAT16: ("float16", 2),
        tp.DOUBLE: ("float64", 8),
        tp.UINT32: ("uint32", 4),
        tp.UINT64: ("uint64", 8),
        tp.BOOL: ("bool", 1),
    }


def dim_to_value(dim) -> Any:
    if dim.HasField("dim_value"):
        return int(dim.dim_value)
    if dim.HasField("dim_param"):
        return str(dim.dim_param)
    return "?"


def tensor_type_info(value_info, dtypes: Dict[int, Tuple[str, int]]) -> Optional[Dict[str, Any]]:
    ttype = value_info.type.tensor_type
    if not ttype.HasField("elem_type"):
        return None
    elem_type = int(ttype.elem_type)
    dtype, itemsize = dtypes.get(elem_type, (f"elem_type_{elem_type}", 0))
    shape: List[Any] = []
    dynamic = False
    if ttype.HasField("shape"):
        for dim in ttype.shape.dim:
            value = dim_to_value(dim)
            if not isinstance(value, int):
                dynamic = True
            shape.append(value)
    nbytes = static_nbytes(shape, itemsize)
    return {
        "name": value_info.name,
        "dtype": dtype,
        "itemsize": itemsize,
        "shape": shape,
        "dynamic": dynamic,
        "nbytes_static": nbytes,
    }


def static_nbytes(shape: Sequence[Any], itemsize: int) -> Optional[int]:
    if itemsize <= 0 or not shape:
        return None
    total = 1
    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            return None
        total *= dim
    return total * itemsize


def initializer_info(init, dtypes: Dict[int, Tuple[str, int]]) -> Dict[str, Any]:
    dtype, itemsize = dtypes.get(int(init.data_type), (f"elem_type_{init.data_type}", 0))
    elems = math.prod(init.dims) if init.dims else 0
    raw_size = len(init.raw_data) if init.raw_data else elems * itemsize
    return {
        "name": init.name,
        "dtype": dtype,
        "shape": list(init.dims),
        "elements": elems,
        "nbytes": raw_size,
    }


def load_capabilities(path: Optional[str], platform: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if platform and data.get("devices"):
        data["selected_device"] = data["devices"].get(platform.lower())
    return data


def assess_ops(op_counts: Counter, capabilities: Dict[str, Any]) -> Dict[str, Any]:
    dev = capabilities.get("selected_device") or {}
    supported = set(dev.get("supported_operators", []))
    direct_supported: List[str] = []
    mapped_supported: List[Dict[str, str]] = []
    unsupported: List[Dict[str, str]] = []
    for op in sorted(op_counts):
        if op in supported:
            direct_supported.append(op)
            continue
        mapped = QUANT_TO_THINKER.get(op)
        if mapped and mapped in supported:
            mapped_supported.append({"onnx_op": op, "thinker_op": mapped})
        else:
            unsupported.append({"onnx_op": op, "hint": mapped or "no known Linger->Thinker mapping"})
    return {
        "supported_reference_count": len(supported),
        "direct_supported": direct_supported,
        "mapped_supported": mapped_supported,
        "unsupported_or_needs_tpacker_confirmation": unsupported,
    }


def inspect_model(path: Path, infer_shapes: bool, capabilities: Dict[str, Any]) -> Dict[str, Any]:
    onnx, shape_inference = require_onnx()
    model = onnx.load(str(path))
    if infer_shapes:
        try:
            model = shape_inference.infer_shapes(model)
        except Exception as exc:
            shape_error = str(exc)
        else:
            shape_error = None
    else:
        shape_error = "shape inference disabled"

    dtypes = dtype_table(onnx)
    graph = model.graph
    inputs = [tensor_type_info(v, dtypes) for v in graph.input]
    outputs = [tensor_type_info(v, dtypes) for v in graph.output]
    value_infos = [tensor_type_info(v, dtypes) for v in graph.value_info]
    inputs = [x for x in inputs if x]
    outputs = [x for x in outputs if x]
    value_infos = [x for x in value_infos if x]
    initializers = [initializer_info(i, dtypes) for i in graph.initializer]
    op_counts = Counter(node.op_type for node in graph.node)
    static_tensors = [*inputs, *outputs, *value_infos]
    largest_tensors = sorted(
        [t for t in static_tensors if t.get("nbytes_static") is not None],
        key=lambda x: x["nbytes_static"],
        reverse=True,
    )[:20]
    largest_initializers = sorted(initializers, key=lambda x: x["nbytes"], reverse=True)[:20]

    return {
        "model_path": str(path),
        "ir_version": model.ir_version,
        "producer_name": model.producer_name,
        "opset_imports": [{"domain": o.domain, "version": o.version} for o in model.opset_import],
        "shape_inference_error": shape_error,
        "inputs": inputs,
        "outputs": outputs,
        "dynamic_inputs": [x for x in inputs if x.get("dynamic")],
        "node_count": len(graph.node),
        "op_counts": dict(sorted(op_counts.items())),
        "initializer_count": len(initializers),
        "initializer_total_bytes": sum(i["nbytes"] for i in initializers),
        "largest_initializers": largest_initializers,
        "largest_static_tensors": largest_tensors,
        "op_assessment": assess_ops(op_counts, capabilities) if capabilities else {},
    }


def fmt_bytes(value: Optional[int]) -> str:
    if value is None:
        return "unknown"
    units = ["B", "KB", "MB", "GB"]
    v = float(value)
    for unit in units:
        if v < 1024 or unit == units[-1]:
            return f"{v:.1f}{unit}" if unit != "B" else f"{int(v)}B"
        v /= 1024
    return str(value)


def to_markdown(data: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# ONNX Architecture Audit")
    lines.append("")
    lines.append(f"- Model: `{data['model_path']}`")
    lines.append(f"- Nodes: {data['node_count']}")
    lines.append(f"- Initializers: {data['initializer_count']} ({fmt_bytes(data['initializer_total_bytes'])})")
    if data.get("shape_inference_error"):
        lines.append(f"- Shape inference: {data['shape_inference_error']}")
    lines.append("")
    lines.append("## Inputs")
    for item in data["inputs"]:
        lines.append(f"- {item['name']}: {item['dtype']} {item['shape']} ({fmt_bytes(item.get('nbytes_static'))})")
    lines.append("")
    lines.append("## Outputs")
    for item in data["outputs"]:
        lines.append(f"- {item['name']}: {item['dtype']} {item['shape']} ({fmt_bytes(item.get('nbytes_static'))})")
    lines.append("")
    lines.append("## Op Histogram")
    for op, count in data["op_counts"].items():
        lines.append(f"- {op}: {count}")
    if data.get("op_assessment"):
        assessment = data["op_assessment"]
        lines.append("")
        lines.append("## Platform Op Assessment")
        lines.append(f"- Supported reference ops: {assessment.get('supported_reference_count')}")
        if assessment.get("mapped_supported"):
            lines.append("- Mapped supported: " + ", ".join(f"{x['onnx_op']}->{x['thinker_op']}" for x in assessment["mapped_supported"]))
        if assessment.get("unsupported_or_needs_tpacker_confirmation"):
            lines.append("- Unsupported or requires tpacker confirmation:")
            for item in assessment["unsupported_or_needs_tpacker_confirmation"]:
                lines.append(f"  - {item['onnx_op']}: {item['hint']}")
    lines.append("")
    lines.append("## Largest Initializers")
    for item in data["largest_initializers"]:
        lines.append(f"- {item['name']}: {item['dtype']} {item['shape']} {fmt_bytes(item['nbytes'])}")
    lines.append("")
    lines.append("## Largest Static Tensors")
    for item in data["largest_static_tensors"]:
        lines.append(f"- {item['name']}: {item['dtype']} {item['shape']} {fmt_bytes(item.get('nbytes_static'))}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx_path", help="ONNX model to inspect")
    parser.add_argument("--capabilities-json", help="JSON from collect_toolchain_capabilities.py")
    parser.add_argument("--platform", help="target platform used with --capabilities-json")
    parser.add_argument("--no-shape-inference", action="store_true")
    parser.add_argument("--format", choices=["json", "markdown"], default="json")
    parser.add_argument("--output", help="write output file instead of stdout")
    args = parser.parse_args(argv)

    capabilities = load_capabilities(args.capabilities_json, args.platform)
    data = inspect_model(Path(args.onnx_path), not args.no_shape_inference, capabilities)
    text = json.dumps(data, ensure_ascii=False, indent=2) if args.format == "json" else to_markdown(data)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
