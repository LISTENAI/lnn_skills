#!/usr/bin/env python3
"""Collect Linger/Thinker capability data from a local LNN toolchain checkout."""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def find_toolchain_root(explicit: Optional[str]) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / "linger").exists() or not (root / "thinker").exists():
            raise SystemExit(f"toolchain root must contain linger/ and thinker/: {root}")
        return root

    script = Path(__file__).resolve()
    candidates: List[Path] = []
    for base in [Path.cwd().resolve(), *script.parents]:
        candidates.extend([base, *base.parents])
    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if (cand / "linger").is_dir() and (cand / "thinker").is_dir():
            return cand
    raise SystemExit("could not find a directory containing linger/ and thinker/; pass --toolchain-root")


def safe_literal(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [safe_literal(x) for x in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(safe_literal(x) for x in node.elts)
    if isinstance(node, ast.Dict):
        return {safe_literal(k): safe_literal(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -safe_literal(node.operand)
    if isinstance(node, ast.BinOp):
        left = safe_literal(node.left)
        right = safe_literal(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
    raise ValueError(f"unsupported literal node: {type(node).__name__}")


def literal_assignments(path: Path) -> Dict[str, Any]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
        return {}
    values: Dict[str, Any] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and (target.id.endswith("CONFIG") or target.id.endswith("CONFIGS")):
                try:
                    values[target.id] = safe_literal(node.value)
                except Exception:
                    pass
    return values


def collect_devices(root: Path) -> Dict[str, Any]:
    devices_dir = root / "thinker" / "tools" / "tpacker" / "devices"
    devices: Dict[str, Any] = {}
    for path in sorted(devices_dir.glob("*.py")):
        if path.name in {"__init__.py", "device_info.py"}:
            continue
        assigns = literal_assignments(path)
        config = next((v for v in assigns.values() if isinstance(v, dict)), None)
        if not config:
            continue
        key = path.stem.lower()
        devices[key] = {
            "source": rel(path, root),
            "declared_name": config.get("name"),
            "sram_size": config.get("sram_size"),
            "psram_size": config.get("psram_size"),
            "dma_support": config.get("dma_support"),
            "supported_operators": sorted(config.get("supported_operators", [])),
            "supported_precision": sorted(config.get("supported_precision", [])),
        }
    return devices


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def parse_platform_list(text: str) -> List[str]:
    match = re.search(r"def\s+get_platform_list\s*\([^)]*\).*?return\s+\[(.*?)\]", text, re.S)
    if not match:
        return []
    return [m.group(1) for m in re.finditer(r"['\"]([^'\"]+)['\"]", match.group(1))]


def iter_add_argument_calls(text: str) -> Iterable[str]:
    needle = "add_argument("
    idx = 0
    while True:
        start = text.find(needle, idx)
        if start < 0:
            return
        pos = start + len(needle)
        depth = 1
        quote = None
        escape = False
        while pos < len(text) and depth:
            ch = text[pos]
            if quote:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote:
                    quote = None
            else:
                if ch in {"'", '"'}:
                    quote = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            pos += 1
        yield text[start:pos]
        idx = pos


def parse_argparse_defaults(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""
    defaults: Dict[str, Any] = {"platform_list": parse_platform_list(text)}
    wanted = [
        "output_path", "dump", "inputs", "outputs", "dynamic_shape", "strategy", "isstream",
        "platform", "ramsize", "psramsize", "dma_prefetch", "memory", "threshold1",
        "threshold2", "threshold3", "threshold4",
    ]
    calls = list(iter_add_argument_calls(text))
    for name in wanted:
        option = f"--{name}"
        call = next((c for c in calls if option in c), None)
        if not call:
            continue
        match = re.search(r"default\s*=\s*([^,\n\)]+)", call)
        if match:
            defaults[name] = coerce_literal(match.group(1).strip())
        else:
            defaults[name] = None
    return defaults


def coerce_literal(raw: str) -> Any:
    raw = raw.strip()
    try:
        return ast.literal_eval(raw)
    except Exception:
        pass
    if raw in {"None", "True", "False"}:
        return {"None": None, "True": True, "False": False}[raw]
    try:
        return int(raw)
    except ValueError:
        return raw


def parse_markdown_table(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    rows: List[Dict[str, str]] = []
    headers: Optional[List[str]] = None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or not stripped.endswith("|"):
            continue
        cells = [cleanup_md_cell(c) for c in stripped.strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in cells):
            continue
        if headers is None:
            headers = cells
            continue
        if headers and len(cells) == len(headers):
            rows.append(dict(zip(headers, cells)))
    return rows


def cleanup_md_cell(cell: str) -> str:
    cell = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cell)
    return cell.replace("`", "").strip()


def collect_linger_ops(root: Path) -> List[Dict[str, str]]:
    return parse_markdown_table(root / "linger" / "doc" / "tutorial" / "support_quant_ops.md")


def collect_thinker_doc_ops(root: Path) -> List[str]:
    path = root / "thinker" / "docs" / "support_quant_ops.md"
    if not path.exists():
        return []
    ops: List[str] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = re.match(r"^#{3,}\s+(.+?)\s*$", line)
        if match:
            name = match.group(1).strip().strip("`")
            if name and not name.startswith("输入") and not name.startswith("输出"):
                ops.append(name)
    return ops


def list_op_sources(root: Path) -> List[str]:
    ops_dir = root / "thinker" / "tools" / "tpacker" / "graph_analysis" / "ops"
    if not ops_dir.exists():
        return []
    return [rel(p, root) for p in sorted(ops_dir.rglob("*.py")) if p.name != "__init__.py"]


def read_shared_strings(zf: zipfile.ZipFile) -> List[str]:
    try:
        data = zf.read("xl/sharedStrings.xml")
    except KeyError:
        return []
    root = ET.fromstring(data)
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    values: List[str] = []
    for si in root.findall("a:si", ns):
        parts = [t.text or "" for t in si.findall(".//a:t", ns)]
        values.append("".join(parts))
    return values


def workbook_sheets(zf: zipfile.ZipFile) -> List[Tuple[str, str]]:
    try:
        workbook = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    except KeyError:
        return []
    ns = {
        "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
        "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
    }
    rel_map: Dict[str, str] = {}
    for relnode in rels.findall("pr:Relationship", ns):
        rid = relnode.attrib.get("Id")
        target = relnode.attrib.get("Target", "")
        if rid:
            rel_map[rid] = "xl/" + target.lstrip("/") if not target.startswith("xl/") else target
    sheets: List[Tuple[str, str]] = []
    for sheet in workbook.findall(".//a:sheet", ns):
        name = sheet.attrib.get("name", "sheet")
        rid = sheet.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        if rid and rid in rel_map:
            sheets.append((name, rel_map[rid]))
    return sheets


def cell_value(cell: ET.Element, shared: List[str], ns: Dict[str, str]) -> str:
    typ = cell.attrib.get("t")
    if typ == "s":
        v = cell.find("a:v", ns)
        if v is not None and v.text is not None:
            try:
                return shared[int(v.text)]
            except Exception:
                return v.text
    if typ == "inlineStr":
        parts = [t.text or "" for t in cell.findall(".//a:t", ns)]
        return "".join(parts)
    v = cell.find("a:v", ns)
    return v.text if v is not None and v.text is not None else ""


def xlsx_preview(path: Path, max_rows: int) -> Dict[str, Any]:
    result: Dict[str, Any] = {"source": str(path), "sheets": {}}
    if not path.exists():
        result["error"] = "missing"
        return result
    try:
        with zipfile.ZipFile(path) as zf:
            shared = read_shared_strings(zf)
            ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for name, sheet_path in workbook_sheets(zf):
                try:
                    sheet = ET.fromstring(zf.read(sheet_path))
                except KeyError:
                    continue
                rows: List[List[str]] = []
                for row in sheet.findall(".//a:sheetData/a:row", ns):
                    vals = [cell_value(cell, shared, ns) for cell in row.findall("a:c", ns)]
                    if any(vals):
                        rows.append(vals)
                    if len(rows) >= max_rows:
                        break
                result["sheets"][name] = rows
    except Exception as exc:
        result["error"] = str(exc)
    return result


def collect(root: Path, platform: Optional[str], xlsx_rows: int) -> Dict[str, Any]:
    docs = {
        "linger_support_quant_ops": rel(root / "linger" / "doc" / "tutorial" / "support_quant_ops.md", root),
        "linger_quant_quick_start": rel(root / "linger" / "doc" / "tutorial" / "quant_quick_start.md", root),
        "linger_export_onnx": rel(root / "linger" / "doc" / "tutorial" / "export_onnx.md", root),
        "thinker_support_quant_ops": rel(root / "thinker" / "docs" / "support_quant_ops.md", root),
        "thinker_precision_xlsx": rel(root / "thinker" / "docs" / "operator_precision_support.xlsx", root),
        "thinker_packer": rel(root / "thinker" / "docs" / "thinker_packer.md", root),
        "thinker_validator": rel(root / "thinker" / "docs" / "thinker_validator.md", root),
    }
    devices = collect_devices(root)
    selected = devices.get(platform.lower()) if platform else None
    return {
        "toolchain_root": str(root),
        "selected_platform": platform,
        "documents": docs,
        "devices": devices,
        "selected_device": selected,
        "tpacker_defaults": parse_argparse_defaults(root / "thinker" / "tools" / "tpacker" / "argument_parser.py"),
        "linger_quant_ops": collect_linger_ops(root),
        "thinker_doc_ops": collect_thinker_doc_ops(root),
        "thinker_op_source_files": list_op_sources(root),
        "precision_workbook_preview": xlsx_preview(root / "thinker" / "docs" / "operator_precision_support.xlsx", xlsx_rows),
    }


def to_markdown(data: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# LNN Toolchain Capability Scan")
    lines.append("")
    lines.append(f"- Toolchain root: `{data['toolchain_root']}`")
    lines.append(f"- Selected platform: `{data.get('selected_platform') or 'not specified'}`")
    lines.append("")
    lines.append("## Documents")
    for key, value in data["documents"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    lines.append("## Platforms")
    lines.append("| platform | declared | SRAM | PSRAM | DMA | precision | ops |")
    lines.append("| --- | --- | ---: | ---: | --- | --- | ---: |")
    for key, dev in sorted(data["devices"].items()):
        lines.append(
            f"| {key} | {dev.get('declared_name')} | {dev.get('sram_size')} | {dev.get('psram_size')} | "
            f"{dev.get('dma_support')} | {', '.join(dev.get('supported_precision', []))} | {len(dev.get('supported_operators', []))} |"
        )
    if data.get("selected_device"):
        dev = data["selected_device"]
        lines.append("")
        lines.append(f"### Selected Device Operators ({data.get('selected_platform')})")
        lines.append(", ".join(dev.get("supported_operators", [])))
    lines.append("")
    lines.append("## tpacker Defaults")
    for key, value in sorted(data["tpacker_defaults"].items()):
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    lines.append("## Linger Quant Ops")
    lines.append(f"- Rows parsed: {len(data['linger_quant_ops'])}")
    for row in data["linger_quant_ops"][:12]:
        lines.append("- " + " | ".join(f"{k}: {v}" for k, v in row.items()))
    if len(data["linger_quant_ops"]) > 12:
        lines.append(f"- ... {len(data['linger_quant_ops']) - 12} more")
    lines.append("")
    lines.append("## Thinker Documented Ops")
    lines.append(f"- Headings parsed: {len(data['thinker_doc_ops'])}")
    if data["thinker_doc_ops"]:
        lines.append("- " + ", ".join(data["thinker_doc_ops"][:80]))
    lines.append("")
    lines.append("## Precision Workbook Preview")
    preview = data.get("precision_workbook_preview", {})
    if preview.get("error"):
        lines.append(f"- Error: {preview['error']}")
    else:
        for sheet, rows in preview.get("sheets", {}).items():
            lines.append(f"### {sheet}")
            for row in rows[:5]:
                lines.append("- " + " | ".join(row))
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolchain-root", help="directory containing linger/ and thinker/")
    parser.add_argument("--platform", help="target platform: venus, mars, arcs, venusa")
    parser.add_argument("--format", choices=["json", "markdown"], default="json")
    parser.add_argument("--output", help="write output to file instead of stdout")
    parser.add_argument("--xlsx-rows", type=int, default=12, help="preview rows per precision workbook sheet")
    args = parser.parse_args(argv)

    root = find_toolchain_root(args.toolchain_root)
    data = collect(root, args.platform, args.xlsx_rows)
    text = json.dumps(data, ensure_ascii=False, indent=2) if args.format == "json" else to_markdown(data)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
