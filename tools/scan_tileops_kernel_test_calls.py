"""Index official TileOps kernel construction sites for scan fixture design.

This tool never imports or executes TileOps.  It connects the kernel-centric
static inventory to calls in the official tests, benchmarks and workloads.
Arguments are retained as source expressions; ``literal_replayable`` is true
only when every argument can be decoded with :func:`ast.literal_eval`.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "tileops-kernel-construction-inventory/v1"


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted(node.value)
        return None if parent is None else f"{parent}.{node.attr}"
    return None


def _literal(node: ast.AST) -> tuple[bool, Any]:
    try:
        return True, ast.literal_eval(node)
    except (TypeError, ValueError):
        return False, None


def _argument(node: ast.AST, source: str) -> dict[str, Any]:
    replayable, value = _literal(node)
    result: dict[str, Any] = {
        "source": ast.get_source_segment(source, node) or ast.unparse(node),
        "literal_replayable": replayable,
    }
    if replayable:
        result["value"] = value
    return result


def build_inventory(tileops_root: Path, kernel_inventory: Path) -> dict[str, Any]:
    kernel_payload = json.loads(kernel_inventory.read_text(encoding="utf-8"))
    kernels = {
        row["kernel_class"]: row for row in kernel_payload["kernels"]
    }
    ops = {row["op_class"]: row for row in kernel_payload.get("ops", ())}
    subjects = {**{key: "kernel" for key in kernels}, **{key: "op" for key in ops}}
    by_short: dict[str, list[str]] = {}
    for subject_id in subjects:
        by_short.setdefault(subject_id.rsplit(".", 1)[-1], []).append(subject_id)

    search_roots = [
        tileops_root / "tests",
        tileops_root / "benchmarks",
        tileops_root / "workloads",
    ]
    calls: list[dict[str, Any]] = []
    for root in search_roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                called = _dotted(node.func)
                if called is None:
                    continue
                candidates = by_short.get(called.rsplit(".", 1)[-1], ())
                if len(candidates) != 1:
                    continue
                positional = [_argument(item, source) for item in node.args]
                keywords = [
                    {
                        "name": item.arg,
                        **_argument(item.value, source),
                    }
                    for item in node.keywords
                ]
                replayable = all(
                    item["literal_replayable"] for item in (*positional, *keywords)
                )
                calls.append(
                    {
                        "construction_kind": subjects[candidates[0]],
                        "subject_class": candidates[0],
                        "source_file": str(path.relative_to(tileops_root)).replace(
                            "\\", "/"
                        ),
                        "source_line": node.lineno,
                        "call_expression": ast.get_source_segment(source, node)
                        or ast.unparse(node),
                        "positional_arguments": positional,
                        "keyword_arguments": keywords,
                        "literal_replayable": replayable,
                    }
                )

    calls.sort(
        key=lambda item: (
            item["construction_kind"],
            item["subject_class"],
            item["source_file"],
            item["source_line"],
        )
    )
    classes_with_calls = {item["subject_class"] for item in calls}
    classes_with_literal_calls = {
        item["subject_class"] for item in calls if item["literal_replayable"]
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "tileops_revision": kernel_payload.get("tileops_revision"),
        "kernel_inventory_schema": kernel_payload.get("schema_version"),
        "search_roots": [
            str(item.relative_to(tileops_root)).replace("\\", "/")
            for item in search_roots
            if item.is_dir()
        ],
        "kernel_class_count": len(kernels),
        "op_class_count": len(ops),
        "construction_call_count": len(calls),
        "kernel_classes_with_construction_calls": len(
            classes_with_calls & set(kernels)
        ),
        "op_classes_with_construction_calls": len(classes_with_calls & set(ops)),
        "kernel_classes_with_literal_replayable_calls": len(
            classes_with_literal_calls & set(kernels)
        ),
        "op_classes_with_literal_replayable_calls": len(
            classes_with_literal_calls & set(ops)
        ),
        "calls": calls,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tileops-root", type=Path, required=True)
    parser.add_argument("--kernel-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    payload = build_inventory(
        arguments.tileops_root.resolve(), arguments.kernel_inventory.resolve()
    )
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
