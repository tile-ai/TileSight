"""Import inventory kernel classes and record class-level introspection facts."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    inventory = json.loads(arguments.inventory.read_text(encoding="utf-8"))
    rows = []
    for item in inventory["kernels"]:
        identifier = item["kernel_class"]
        module_name, class_name = identifier.rsplit(".", 1)
        try:
            value = getattr(importlib.import_module(module_name), class_name)
            rows.append(
                {
                    "kernel_class": identifier,
                    "import_status": "complete",
                    "is_abstract": inspect.isabstract(value),
                    "abstract_methods": sorted(getattr(value, "__abstractmethods__", ())),
                    "direct_bases": [
                        f"{base.__module__}.{base.__qualname__}"
                        for base in value.__bases__
                    ],
                    "general": bool(getattr(value, "general", False)),
                    "supported_archs": getattr(value, "supported_archs", None),
                }
            )
        except Exception as error:
            rows.append(
                {
                    "kernel_class": identifier,
                    "import_status": "failed",
                    "exception_type": type(error).__name__,
                    "exception_message": str(error),
                }
            )
    payload = {
        "schema_version": "tileops-kernel-class-introspection/v1",
        "tileops_revision": inventory.get("tileops_revision"),
        "kernel_class_count": len(rows),
        "import_complete_count": sum(
            item["import_status"] == "complete" for item in rows
        ),
        "abstract_class_count": sum(item.get("is_abstract", False) for item in rows),
        "rows": rows,
    }
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}))
    return 0 if payload["import_complete_count"] == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
