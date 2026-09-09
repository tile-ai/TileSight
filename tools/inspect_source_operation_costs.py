"""Inspect official TileSight operation-cost bindings for one source entry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tilesight_for_tilelang.backends.tilesight_h200 import bind_source_operation_costs
from tilesight_for_tilelang.entry import resolve_kernel_entry
from tilesight_for_tilelang.models import KernelEntry
from tilesight_for_tilelang.source_dag import build_source_dag


def _mapping(value: str) -> dict[str, object]:
    loaded = json.loads(value)
    if type(loaded) is not dict:
        raise argparse.ArgumentTypeError("expected one JSON object")
    return loaded


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("function")
    parser.add_argument("--factory-args", type=_mapping, default={})
    parser.add_argument("--factory-args-file", type=Path)
    parser.add_argument("--specialization", type=_mapping, default={})
    parser.add_argument("--kernel-id", default="kernel")
    args = parser.parse_args()
    factory_args = args.factory_args
    if args.factory_args_file is not None:
        factory_args = json.loads(
            args.factory_args_file.read_text(encoding="utf-8")
        )
        if type(factory_args) is not dict:
            parser.error("--factory-args-file must contain one JSON object")
    entry = KernelEntry(
        file=str(args.file.resolve()),
        function=args.function,
        factory_args=factory_args,
        specialization=args.specialization,
    )
    resolved = resolve_kernel_entry(entry)
    source = build_source_dag(
        resolved.prim_func,
        kernel_id=args.kernel_id,
        specialization=args.specialization,
        source_ref=resolved.artifact.canonical_file,
    )
    result = bind_source_operation_costs(
        source,
        parameter_bindings=factory_args,
    )
    print(json.dumps(result.payload(), ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if all(item.status != "unsupported" for item in result.phases) else 2


if __name__ == "__main__":
    raise SystemExit(main())
