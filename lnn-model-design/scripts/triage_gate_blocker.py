#!/usr/bin/env python3
"""Triage whether an LNN gate failure looks like a structure, split-policy, threshold, or toolchain issue."""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


QUANT_TO_THINKER = {
    "QConv1d": "Conv1dInt",
    "QConv2d": "Conv2dInt",
    "QConvTranspose1d": "ConvTranspose2dInt",
    "QConvTranspose2d": "ConvTranspose2dInt",
    "QLinear": "LinearInt",
    "QBmm": "BmmInt",
    "QAvgPool1d": "AvgPool2dInt",
    "QAvgPool2d": "AvgPool2dInt",
    "QMaxPool1d": "MaxPool",
    "QMaxPool2d": "MaxPool",
    "QBatchNorm2d": "BatchNorm2dInt",
    "QAdd": "iqAdd",
    "QMul": "iqMul",
    "QSigmoid": "iqSigmoid",
    "QTanh": "iqTanh",
    "QSoftmax": "SoftmaxInt",
    "QLayerNorm": "LayerNormInt",
    "QLayerNorm2d": "LayerNormInt",
    "Relu": "Relu",
    "Clip": "Clip",
    "Transpose": "Transpose",
    "Reshape": "Reshape",
    "Flatten": "Flatten",
    "Slice": "Slice",
    "Split": "Split",
    "Gather": "Gather",
    "Tile": "Tile",
    "Quant": "Quant",
    "Dequant": "Dequant",
}

PLATFORM_HINTS = {
    "venus": {
        "conv_input_chunk": 64 * 1024,
        "conv_weight_chunk": 32 * 1024,
        "linear_left_chunk": 64 * 1024,
        "linear_right_chunk": 32 * 1024,
        "transpose_chunk": 64 * 1024,
        "sram": 640 * 1024,
    },
    "arcs": {
        "conv_input_chunk": 16 * 1024,
        "conv_weight_chunk": 8 * 1024,
        "linear_left_chunk": 8 * 1024,
        "linear_right_chunk": 16 * 1024,
        "transpose_chunk": 16 * 1024,
        "sram": 384 * 1024,
    },
    "venusa": {
        "conv_input_chunk": 64 * 1024,
        "conv_weight_chunk": 32 * 1024,
        "conv_output_chunk": 64 * 1024,
        "linear_left_chunk": 64 * 1024,
        "linear_right_chunk": 64 * 1024,
        "transpose_chunk": 64 * 1024,
        "sram": 384 * 1024,
    },
    "mars": {
        "sram": 384 * 1024,
    },
}

CATEGORY_LABELS = {
    "structure": "structure_issue",
    "split_policy": "split_policy_issue",
    "threshold": "threshold_tuning_issue",
    "toolchain": "toolchain_issue",
}


def require_onnx():
    try:
        import onnx  # type: ignore
        from onnx import helper  # type: ignore
        from onnx import shape_inference  # type: ignore
        return onnx, helper, shape_inference
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Python package 'onnx' is required for blocker triage. "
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


def static_nbytes(shape: Sequence[Any], itemsize: int) -> Optional[int]:
    if itemsize <= 0 or not shape:
        return None
    total = 1
    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            return None
        total *= dim
    return total * itemsize


def tensor_type_info(value_info, dtypes: Dict[int, Tuple[str, int]]) -> Optional[Dict[str, Any]]:
    ttype = value_info.type.tensor_type
    if not ttype.HasField("elem_type"):
        return None
    elem_type = int(ttype.elem_type)
    dtype, itemsize = dtypes.get(elem_type, (f"elem_type_{elem_type}", 0))
    shape: List[Any] = []
    if ttype.HasField("shape"):
        for dim in ttype.shape.dim:
            shape.append(dim_to_value(dim))
    return {
        "name": value_info.name,
        "dtype": dtype,
        "itemsize": itemsize,
        "shape": shape,
        "nbytes_static": static_nbytes(shape, itemsize),
    }


def initializer_info(init, dtypes: Dict[int, Tuple[str, int]]) -> Dict[str, Any]:
    dtype, itemsize = dtypes.get(int(init.data_type), (f"elem_type_{init.data_type}", 0))
    elems = math.prod(init.dims) if init.dims else 0
    raw_size = len(init.raw_data) if init.raw_data else elems * itemsize
    return {
        "name": init.name,
        "dtype": dtype,
        "shape": list(init.dims),
        "itemsize": itemsize,
        "nbytes": raw_size,
    }


def find_toolchain_root(explicit: Optional[str]) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / "linger").is_dir() or not (root / "thinker").is_dir():
            raise SystemExit(f"toolchain root must contain linger/ and thinker/: {root}")
        return root
    script = Path(__file__).resolve()
    candidates = [Path.cwd().resolve(), *script.parents]
    seen: set[Path] = set()
    for base in candidates:
        for cand in [base, *base.parents]:
            if cand in seen:
                continue
            seen.add(cand)
            if (cand / "linger").is_dir() and (cand / "thinker").is_dir():
                return cand
    raise SystemExit("could not find toolchain root; pass --toolchain-root")


def load_capabilities(path: Optional[str], platform: str, root: Path) -> Dict[str, Any]:
    if path:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    else:
        collect = Path(__file__).with_name("collect_toolchain_capabilities.py")
        with tempfile.NamedTemporaryFile("w+", suffix=".json", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            cmd = [
                sys.executable,
                str(collect),
                "--toolchain-root",
                str(root),
                "--platform",
                platform,
                "--format",
                "json",
                "--output",
                str(tmp_path),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if proc.returncode != 0:
                raise SystemExit(f"failed to collect capabilities automatically:\n{proc.stdout}")
            data = json.loads(tmp_path.read_text(encoding="utf-8"))
        finally:
            tmp_path.unlink(missing_ok=True)
    data["selected_device"] = (data.get("devices") or {}).get(platform.lower())
    return data


def inspect_onnx(path: Path) -> Dict[str, Any]:
    onnx, helper, shape_inference = require_onnx()
    model = onnx.load(str(path))
    try:
        model = shape_inference.infer_shapes(model)
        shape_error = None
    except Exception as exc:
        shape_error = str(exc)
    dtypes = dtype_table(onnx)
    graph = model.graph
    tensors: Dict[str, Dict[str, Any]] = {}
    for value in list(graph.input) + list(graph.output) + list(graph.value_info):
        info = tensor_type_info(value, dtypes)
        if info:
            tensors[info["name"]] = info
    initializers = {init.name: initializer_info(init, dtypes) for init in graph.initializer}
    op_counts = Counter(node.op_type for node in graph.node)
    nodes: List[Dict[str, Any]] = []
    for idx, node in enumerate(graph.node):
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        node_info = {
            "index": idx,
            "name": node.name or f"{node.op_type}_{idx}",
            "op_type": node.op_type,
            "inputs": list(node.input),
            "outputs": list(node.output),
            "attrs": attrs,
        }
        nodes.append(node_info)
    return {
        "shape_inference_error": shape_error,
        "op_counts": dict(sorted(op_counts.items())),
        "tensors": tensors,
        "initializers": initializers,
        "nodes": nodes,
        "initializer_total_bytes": sum(v["nbytes"] for v in initializers.values()),
    }


def assess_unsupported_ops(op_counts: Dict[str, int], capabilities: Dict[str, Any]) -> List[str]:
    dev = capabilities.get("selected_device") or {}
    supported = set(dev.get("supported_operators", []))
    issues: List[str] = []
    for op in sorted(op_counts):
        if op in supported:
            continue
        mapped = QUANT_TO_THINKER.get(op)
        if mapped and mapped in supported:
            continue
        issues.append(f"{op} (mapped: {mapped or 'none'})")
    return issues


def parse_memory_report(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    totals = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"\|MemType\.([A-Z_]+)\s+total size:\s*(\d+)", text)
    }
    named = {}
    for name in ["workspace", "dma_buffer1", "dma_buffer2"]:
        m = re.search(rf"\|{re.escape(name)}\s+\d+\s+\d+\s+\d+\s+(\d+)\s*\|", text)
        if m:
            named[name] = int(m.group(1))
    return {"totals": totals, "named": named, "path": path}


def parse_tpacker_log(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    result: Dict[str, Any] = {"path": path, "text": text}
    patterns = {
        "share_mem_exceed": r"SHARE-MEM to be allocated was\s+(\d+), exceed\s+(\d+)\s+Byte",
        "kernel_stride": r"Kernel size must be >= stride size",
        "mem_psram": r"MemType\.PSRAM need capacity:\s*(\d+)\s*Bytes",
        "mem_share": r"MemType\.SHARE_MEM need capacity:\s*(\d+)\s*Bytes",
        "assertion": r"AssertionError:\s*(.+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if not m:
            continue
        if len(m.groups()) == 0:
            result[key] = True
        elif len(m.groups()) == 1:
            result[key] = m.group(1)
        else:
            result[key] = [int(x) if x.isdigit() else x for x in m.groups()]
    return result


def parse_tvalidator_log(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    result: Dict[str, Any] = {"path": path, "text": text}
    if "Consistency verification failed!" in text:
        result["consistency_failed"] = True
    if "Consistency verification passed!" in text or "✔ Consistency verification passed!" in text:
        result["consistency_passed"] = True
    m = re.search(r"First mismatch tensor:\s*([^\n\r]+)", text)
    if m:
        result["first_mismatch_tensor"] = m.group(1).strip()
    m = re.search(r"Shape:\s*(\([^\n\r]+\))", text)
    if m:
        result["first_mismatch_shape"] = m.group(1).strip()
    m = re.search(r"tForward failed with code:\s*(\d+)", text)
    if m:
        result["tforward_failed_code"] = int(m.group(1))
    if "invalid" in text.lower() and "parameter" in text.lower():
        result["invalid_parameter"] = True
    return result


def parse_runtime_log(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    result: Dict[str, Any] = {"path": path, "text": text}
    m = re.search(r"tForward failed(?: with code:|, error code=)\s*(\d+)", text)
    if m:
        result["tforward_failed_code"] = int(m.group(1))
    if "invalid" in text.lower() and "parameter" in text.lower():
        result["invalid_parameter"] = True
    m = re.search(r"AssertionError:\s*([^\n\r]+)", text)
    if m:
        result["assertion"] = m.group(1).strip()
    m = re.search(r"RuntimeError:\s*([^\n\r]+)", text)
    if m:
        result["runtime_error"] = m.group(1).strip()
    m = re.search(r"ValueError:\s*([^\n\r]+)", text)
    if m:
        result["value_error"] = m.group(1).strip()
    return result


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


def estimate_split_pressure(onnx_data: Dict[str, Any], platform: str) -> List[Dict[str, Any]]:
    hints = PLATFORM_HINTS.get(platform.lower(), {})
    tensors = onnx_data["tensors"]
    initializers = onnx_data["initializers"]
    findings: List[Dict[str, Any]] = []
    for node in onnx_data["nodes"]:
        op = node["op_type"]
        if op in {"QConv2d", "QConv1d", "Conv2d", "Conv1d"}:
            in_name = node["inputs"][0] if node["inputs"] else None
            w_name = node["inputs"][1] if len(node["inputs"]) > 1 else None
            out_name = node["outputs"][0] if node["outputs"] else None
            input_bytes = (tensors.get(in_name) or {}).get("nbytes_static")
            weight_bytes = (initializers.get(w_name) or {}).get("nbytes")
            output_bytes = (tensors.get(out_name) or {}).get("nbytes_static")
            if input_bytes and hints.get("conv_input_chunk") and input_bytes > hints["conv_input_chunk"]:
                findings.append({
                    "kind": "conv_input_chunk",
                    "node": node["name"],
                    "op_type": op,
                    "bytes": input_bytes,
                    "limit": hints["conv_input_chunk"],
                })
            if weight_bytes and hints.get("conv_weight_chunk") and weight_bytes > hints["conv_weight_chunk"]:
                findings.append({
                    "kind": "conv_weight_chunk",
                    "node": node["name"],
                    "op_type": op,
                    "bytes": weight_bytes,
                    "limit": hints["conv_weight_chunk"],
                })
            if output_bytes and hints.get("conv_output_chunk") and output_bytes > hints["conv_output_chunk"]:
                findings.append({
                    "kind": "conv_output_chunk",
                    "node": node["name"],
                    "op_type": op,
                    "bytes": output_bytes,
                    "limit": hints["conv_output_chunk"],
                })
            ks = node["attrs"].get("kernel_shape")
            st = node["attrs"].get("strides")
            if isinstance(ks, list) and isinstance(st, list) and len(ks) >= 2 and len(st) >= 2 and (ks[0] < st[0] or ks[1] < st[1]):
                findings.append({
                    "kind": "illegal_kernel_stride",
                    "node": node["name"],
                    "op_type": op,
                    "kernel_shape": ks,
                    "strides": st,
                })
        elif op in {"QLinear", "Linear", "QBmm"}:
            in_name = node["inputs"][0] if node["inputs"] else None
            w_name = node["inputs"][1] if len(node["inputs"]) > 1 else None
            input_bytes = (tensors.get(in_name) or {}).get("nbytes_static")
            weight_bytes = (initializers.get(w_name) or {}).get("nbytes")
            if input_bytes and hints.get("linear_left_chunk") and input_bytes > hints["linear_left_chunk"]:
                findings.append({
                    "kind": "linear_left_chunk",
                    "node": node["name"],
                    "op_type": op,
                    "bytes": input_bytes,
                    "limit": hints["linear_left_chunk"],
                })
            if weight_bytes and hints.get("linear_right_chunk") and weight_bytes > hints["linear_right_chunk"]:
                findings.append({
                    "kind": "linear_right_chunk",
                    "node": node["name"],
                    "op_type": op,
                    "bytes": weight_bytes,
                    "limit": hints["linear_right_chunk"],
                })
        elif op == "Transpose":
            in_name = node["inputs"][0] if node["inputs"] else None
            input_bytes = (tensors.get(in_name) or {}).get("nbytes_static")
            if input_bytes and hints.get("transpose_chunk") and input_bytes > hints["transpose_chunk"]:
                findings.append({
                    "kind": "transpose_chunk",
                    "node": node["name"],
                    "op_type": op,
                    "bytes": input_bytes,
                    "limit": hints["transpose_chunk"],
                })
    return findings


def map_tensor_to_node(nodes: List[Dict[str, Any]], tensor_name: Optional[str]) -> Optional[Dict[str, Any]]:
    if not tensor_name:
        return None
    for node in nodes:
        if tensor_name in node["outputs"]:
            return node
    return None


def classify(onnx_data: Dict[str, Any], capabilities: Dict[str, Any], tpacker: Dict[str, Any], memory: Dict[str, Any], tvalidator: Dict[str, Any], runtime: Dict[str, Any], platform: str) -> Dict[str, Any]:
    unsupported_ops = assess_unsupported_ops(onnx_data["op_counts"], capabilities)
    split_findings = estimate_split_pressure(onnx_data, platform)
    first_mismatch_node = map_tensor_to_node(onnx_data["nodes"], tvalidator.get("first_mismatch_tensor"))

    scores = {"structure": 0, "split_policy": 0, "threshold": 0, "toolchain": 0}
    evidence = {k: [] for k in scores}

    if unsupported_ops:
        scores["structure"] += 5
        evidence["structure"].append(f"unsupported or unmapped ops: {', '.join(unsupported_ops[:8])}")

    illegal = [f for f in split_findings if f["kind"] == "illegal_kernel_stride"]
    if illegal:
        scores["structure"] += 6
        for item in illegal[:4]:
            evidence["structure"].append(
                f"{item['node']} has kernel {item['kernel_shape']} smaller than stride {item['strides']}"
            )

    chunk_over = [f for f in split_findings if f["kind"] != "illegal_kernel_stride"]
    if chunk_over:
        scores["split_policy"] += min(5, len(chunk_over))
        for item in chunk_over[:6]:
            evidence["split_policy"].append(
                f"{item['node']} exceeds {item['kind']} hint: {fmt_bytes(item['bytes'])} > {fmt_bytes(item['limit'])}"
            )

    if tpacker.get("kernel_stride"):
        scores["structure"] += 6
        evidence["structure"].append("tpacker assertion: kernel size must be >= stride size")

    if tpacker.get("share_mem_exceed"):
        need, limit = tpacker["share_mem_exceed"]
        scores["threshold"] += 5
        evidence["threshold"].append(
            f"tpacker share-memory overflow: needs {fmt_bytes(need)}, limit {fmt_bytes(limit)}"
        )

    named = memory.get("named") or {}
    if named:
        dominant_name, dominant_value = max(named.items(), key=lambda kv: kv[1])
        if dominant_name.startswith("dma_buffer"):
            scores["threshold"] += 3
            evidence["threshold"].append(
                f"memory report dominated by {dominant_name} at {fmt_bytes(dominant_value)}; threshold1/3 tuning is likely relevant"
            )
        elif dominant_name == "workspace":
            scores["threshold"] += 3
            evidence["threshold"].append(
                f"memory report dominated by workspace at {fmt_bytes(dominant_value)}; threshold2 or operator-shape reduction is likely relevant"
            )

    share_total = (memory.get("totals") or {}).get("SHARE_MEM")
    sram_limit = ((capabilities.get("selected_device") or {}).get("sram_size") or PLATFORM_HINTS.get(platform.lower(), {}).get("sram"))
    if share_total and sram_limit and share_total > sram_limit:
        scores["threshold"] += 2
        evidence["threshold"].append(
            f"memory report share-memory total {fmt_bytes(share_total)} exceeds platform SRAM {fmt_bytes(sram_limit)}"
        )

    if tvalidator.get("tforward_failed_code") is not None:
        scores["toolchain"] += 6
        evidence["toolchain"].append(f"runtime tForward failed with code {tvalidator['tforward_failed_code']}")
    if tvalidator.get("invalid_parameter"):
        scores["toolchain"] += 4
        evidence["toolchain"].append("runtime reported invalid parameter on a packaged model")
    if tvalidator.get("consistency_failed"):
        scores["toolchain"] += 5
        msg = f"tvalidator found first mismatch tensor {tvalidator.get('first_mismatch_tensor', '?')}"
        if tvalidator.get("first_mismatch_shape"):
            msg += f" shape {tvalidator['first_mismatch_shape']}"
        evidence["toolchain"].append(msg)
        if first_mismatch_node:
            evidence["toolchain"].append(
                f"first mismatch maps to node {first_mismatch_node['index']} {first_mismatch_node['op_type']} {first_mismatch_node['name']}"
            )
            if first_mismatch_node["op_type"] in {"QAvgPool2d", "QMaxPool2d", "Transpose", "QAdd", "Concat", "QConv2d"}:
                scores["split_policy"] += 1
                evidence["split_policy"].append(
                    f"first mismatch occurs at split-sensitive op {first_mismatch_node['op_type']} ({first_mismatch_node['name']})"
                )

    if runtime.get("tforward_failed_code") is not None:
        scores["toolchain"] += 6
        evidence["toolchain"].append(f"runtime log reported tForward failure code {runtime['tforward_failed_code']}")
    if runtime.get("invalid_parameter"):
        scores["toolchain"] += 4
        evidence["toolchain"].append("runtime log reported invalid parameter on a packaged model")
    if runtime.get("assertion"):
        scores["toolchain"] += 4
        evidence["toolchain"].append(f"runtime log assertion: {runtime['assertion']}")
    if runtime.get("runtime_error"):
        scores["toolchain"] += 4
        evidence["toolchain"].append(f"runtime log runtime error: {runtime['runtime_error']}")
    if runtime.get("value_error"):
        scores["toolchain"] += 3
        evidence["toolchain"].append(f"runtime log value error: {runtime['value_error']}")

    if tvalidator.get("consistency_passed"):
        evidence["toolchain"].append("tvalidator passed; runtime consistency issue is less likely")

    ranking = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    primary, primary_score = ranking[0]
    if primary_score <= 0:
        primary = "threshold"
        primary_score = 1
        evidence[primary].append("no decisive signal found; defaulting to memory/threshold triage because packaging evidence is incomplete")
        ranking = sorted({**scores, primary: primary_score}.items(), key=lambda kv: kv[1], reverse=True)

    confidence = "high" if primary_score >= 6 else "medium" if primary_score >= 3 else "low"

    actions = {
        "structure": [
            "replace or refactor the failing op/pattern before tuning thresholds",
            "check unsupported ops, illegal kernel/stride/group/pad combinations, and export-time graph patterns",
            "rerun `inspect_onnx_model.py` and `run_toolchain_gate.py` after the smallest structural edit",
        ],
        "split_policy": [
            "check whether the failing op should be split by `channel_out`, `h`, `M`, or `K` instead of shrinking the whole network first",
            "review `references/npu-split-strategy.md` for platform-specific chunk rules and exceptions",
            "keep memory placement stable while testing one split hypothesis at a time",
        ],
        "threshold": [
            "inspect `workspace/<model_name>/*memory_report.txt` and classify pressure as dma_buffer, workspace, or shared tensors",
            "tune `threshold1`/`threshold3` in 32KB steps for DMA pressure, `threshold2` in 64KB steps for workspace pressure, and `threshold4` carefully for large intermediates",
            "avoid pushing tensors to PSRAM unless the report shows that architecture changes are worse",
        ],
        "toolchain": [
            "stop broad model churn and prepare an author handoff bundle",
            "save the first failing command, log excerpt, mismatch tensor/op, and the smallest reproducing ONNX/pkg/input set",
            "use `references/author-handoff-template.md` to structure the issue report",
        ],
    }

    return {
        "primary": CATEGORY_LABELS[primary],
        "confidence": confidence,
        "ranking": [
            {
                "category": CATEGORY_LABELS[name],
                "score": score,
                "evidence": evidence[name],
                "next_actions": actions[name],
            }
            for name, score in ranking
            if score > 0
        ],
        "unsupported_ops": unsupported_ops,
        "split_findings": split_findings,
        "first_mismatch_node": first_mismatch_node,
        "memory_report": memory,
        "tpacker_log": {k: v for k, v in tpacker.items() if k != "text"},
        "tvalidator_log": {k: v for k, v in tvalidator.items() if k != "text"},
        "runtime_log": {k: v for k, v in runtime.items() if k != "text"},
    }


def to_markdown(result: Dict[str, Any], onnx_path: str, platform: str) -> str:
    lines: List[str] = []
    lines.append("# Gate Blocker Triage")
    lines.append("")
    lines.append(f"- ONNX: `{onnx_path}`")
    lines.append(f"- Platform: `{platform}`")
    lines.append(f"- Primary judgment: `{result['primary']}`")
    lines.append(f"- Confidence: `{result['confidence']}`")
    lines.append("")
    lines.append("## Ranked Hypotheses")
    for item in result["ranking"]:
        lines.append("")
        lines.append(f"### {item['category']} (score={item['score']})")
        for ev in item["evidence"]:
            lines.append(f"- Evidence: {ev}")
        for action in item["next_actions"]:
            lines.append(f"- Next: {action}")
    if result.get("unsupported_ops"):
        lines.append("")
        lines.append("## Unsupported Ops")
        for op in result["unsupported_ops"]:
            lines.append(f"- {op}")
    if result.get("split_findings"):
        lines.append("")
        lines.append("## Single-Compute Pressure")
        for item in result["split_findings"][:12]:
            if item["kind"] == "illegal_kernel_stride":
                lines.append(
                    f"- {item['node']}: kernel {item['kernel_shape']} vs stride {item['strides']}"
                )
            else:
                lines.append(
                    f"- {item['node']}: {item['kind']} {fmt_bytes(item['bytes'])} vs hint {fmt_bytes(item['limit'])}"
                )
    first = result.get("first_mismatch_node")
    if first:
        lines.append("")
        lines.append("## First Mismatch Mapping")
        lines.append(
            f"- Tensor maps to node {first['index']} `{first['op_type']}` `{first['name']}`"
        )
    mem = result.get("memory_report") or {}
    if mem:
        lines.append("")
        lines.append("## Memory Report Snapshot")
        for name, value in (mem.get("named") or {}).items():
            lines.append(f"- {name}: {fmt_bytes(value)}")
        for name, value in (mem.get("totals") or {}).items():
            lines.append(f"- MemType.{name}: {fmt_bytes(value)}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True, help="ONNX model path")
    parser.add_argument("--platform", required=True, help="target platform")
    parser.add_argument("--toolchain-root", help="directory containing linger/ and thinker/")
    parser.add_argument("--capabilities-json", help="optional existing capabilities.json")
    parser.add_argument("--tpacker-log", help="optional tpacker log path")
    parser.add_argument("--memory-report", help="optional tpacker memory report path")
    parser.add_argument("--tvalidator-log", help="optional tvalidator log path")
    parser.add_argument("--runtime-log", help="optional runtime/test_thinker/test_dynamic log path")
    parser.add_argument("--format", choices=["json", "markdown"], default="markdown")
    parser.add_argument("--output", help="write output to file instead of stdout")
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = find_toolchain_root(args.toolchain_root)
    onnx_path = Path(args.onnx).expanduser().resolve()
    capabilities = load_capabilities(args.capabilities_json, args.platform, root)
    onnx_data = inspect_onnx(onnx_path)
    tpacker = parse_tpacker_log(args.tpacker_log)
    memory = parse_memory_report(args.memory_report)
    tvalidator = parse_tvalidator_log(args.tvalidator_log)
    runtime = parse_runtime_log(args.runtime_log)
    result = classify(onnx_data, capabilities, tpacker, memory, tvalidator, runtime, args.platform)
    payload = {
        "onnx": str(onnx_path),
        "platform": args.platform,
        "result": result,
    }

    if args.format == "json":
        rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    else:
        rendered = to_markdown(result, str(onnx_path), args.platform)

    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
