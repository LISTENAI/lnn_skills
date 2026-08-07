#!/usr/bin/env python3
"""Generate a validated Linger 3.x QAT YAML configuration."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List


PLATFORMS = ("venus", "mars", "arcs", "venusA", "jupiter")
QAT_METHODS = ("MOM", "TQT")
QUANT_METHODS = ("NATIVE", "CUDA", "CUDA_GS")


def optional_positive_float(value: str) -> float | None:
    if value.lower() in {"none", "null"}:
        return None
    result = float(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("value must be positive or 'none'")
    return result


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Output YAML path")
    parser.add_argument("--platform", choices=PLATFORMS, default="venusA")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="torch.float32")
    parser.add_argument("--quant-method", choices=QUANT_METHODS, default="NATIVE")
    parser.add_argument("--qat-method", choices=QAT_METHODS, default="MOM")
    parser.add_argument("--weight-bits", type=positive_int, default=8)
    parser.add_argument("--activation-bits", type=positive_int, default=8)
    parser.add_argument("--bias-bits", type=positive_int, default=32)
    parser.add_argument("--activation-clamp", type=optional_positive_float, default=8.0)
    weight_group = parser.add_mutually_exclusive_group()
    weight_group.add_argument("--weight-clamp", type=optional_positive_float)
    weight_group.add_argument("--weight-clamp-factor", type=optional_positive_float)
    parser.add_argument("--bias-clamp", type=optional_positive_float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--parts-json",
        help="Optional JSON file containing a list of mixed-precision part objects",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output")
    return parser.parse_args()


def require_yaml():
    try:
        import yaml  # type: ignore
    except Exception as exc:
        raise SystemExit(f"PyYAML is required: {exc}")
    return yaml


def load_parts(path: str | None) -> List[Dict[str, Any]]:
    if path is None:
        return []
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise SystemExit("--parts-json must contain a JSON list")

    parts: List[Dict[str, Any]] = []
    for index, part in enumerate(raw, 1):
        if not isinstance(part, dict):
            raise SystemExit(f"part {index} must be an object")
        names = part.get("name")
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not names or not all(isinstance(x, str) and x for x in names):
            raise SystemExit(f"part {index} requires a non-empty string list in 'name'")

        quant_info = part.get("quant_info", {})
        clamp_info = part.get("clamp_info", {})
        if not isinstance(quant_info, dict) or not isinstance(clamp_info, dict):
            raise SystemExit(f"part {index} quant_info/clamp_info must be objects")
        for key, value in quant_info.items():
            if key.endswith("_bits") and (not isinstance(value, int) or value <= 0):
                raise SystemExit(f"part {index} {key} must be a positive integer")
        parts.append({"name": names, "quant_info": quant_info, "clamp_info": clamp_info})
    return parts


def build_config(args: argparse.Namespace, parts: List[Dict[str, Any]]) -> Dict[str, Any]:
    weight_clamp_factor = args.weight_clamp_factor
    if args.weight_clamp is None and weight_clamp_factor is None:
        weight_clamp_factor = 7.0
    config: Dict[str, Any] = {
        "calibration": False,
        "clamp_info": {
            "clamp_activation_value": args.activation_clamp,
            "clamp_bias_value": args.bias_clamp,
            "clamp_factor_value": weight_clamp_factor,
            "clamp_weight_value": args.weight_clamp,
        },
        "device": args.device,
        "dtype": args.dtype,
        "open_quant": True,
        "platform": args.platform,
        "quant_info": {
            "a_calibrate_name": "top_10",
            "a_strategy": "RANGE_MEAN",
            "activate_bits": args.activation_bits,
            "activation_type": "none",
            "bias_bits": args.bias_bits,
            "is_perchannel": False,
            "is_symmetry": True,
            "qat_method": args.qat_method,
            "round_mode": "floor_add",
            "w_calibrate_name": "abs_max",
            "w_strategy": "RANGE_MEAN",
            "weight_bits": args.weight_bits,
        },
        "quant_method": args.quant_method,
        "seed": args.seed,
    }
    for index, part in enumerate(parts, 1):
        config[f"part{index}"] = {
            "name": part["name"],
            "quant_info": {**config["quant_info"], **part["quant_info"]},
            "clamp_info": {**config["clamp_info"], **part["clamp_info"]},
        }
    return config


def main() -> int:
    args = parse_args()
    output = Path(args.output).expanduser()
    if output.exists() and not args.force:
        raise SystemExit(f"refusing to overwrite existing file: {output}; pass --force")

    parts = load_parts(args.parts_json)
    config = build_config(args, parts)
    yaml = require_yaml()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(config, sort_keys=False, default_flow_style=False, allow_unicode=False),
        encoding="utf-8",
    )
    print(f"wrote {output} ({len(parts)} mixed-precision parts)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
