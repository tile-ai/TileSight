"""Statically audit entry surfaces for unresolved Stage-R1 TileOps kernels.

This tool does not edit TileOps and does not infer model semantics.  It records
the Python call graph reachable from ``Kernel.forward`` and identifies module
functions that syntactically construct a ``@tilelang.jit`` builder.  The result
is evidence for a reviewed, versioned private provider catalog.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any


def _call_name(node: ast.Call) -> str:
    def render(value: ast.expr) -> str:
        if isinstance(value, ast.Name):
            return value.id
        if isinstance(value, ast.Attribute):
            return f"{render(value.value)}.{value.attr}"
        return type(value).__name__

    return render(node.func)


def _decorator_name(node: ast.expr) -> str:
    value = node.func if isinstance(node, ast.Call) else node
    if isinstance(value, ast.Name):
        return value.id
    if isinstance(value, ast.Attribute):
        return f"{_decorator_name(value.value)}.{value.attr}"
    return type(value).__name__


def _source_segment(source: str, node: ast.AST) -> str:
    return ast.get_source_segment(source, node) or ast.dump(node, include_attributes=False)


def _function_facts(source: str, function: ast.FunctionDef) -> dict[str, Any]:
    calls = [
        {
            "callee": _call_name(node),
            "arguments": [_source_segment(source, item) for item in node.args],
            "keywords": {
                str(item.arg): _source_segment(source, item.value)
                for item in node.keywords
            },
            "line": node.lineno,
        }
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
    ]
    nested_jit_functions = [
        node.name
        for node in ast.walk(function)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any("tilelang.jit" in _decorator_name(item) for item in node.decorator_list)
    ]
    assignments = [
        _source_segment(source, node)
        for node in ast.walk(function)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and "self.kernel" in _source_segment(source, node)
    ]
    return {
        "parameters": [item.arg for item in function.args.args],
        "calls": calls,
        "nested_tilelang_jit_functions": nested_jit_functions,
        "self_kernel_assignments": assignments,
    }


def _reachable_module_functions(
    start: str,
    functions: dict[str, ast.FunctionDef],
    facts: dict[str, dict[str, Any]],
) -> list[str]:
    queue = [start]
    seen: set[str] = set()
    while queue:
        name = queue.pop(0)
        if name in seen or name not in functions:
            continue
        seen.add(name)
        for call in facts[name]["calls"]:
            callee = call["callee"]
            if callee in functions and callee not in seen:
                queue.append(callee)
    return sorted(seen)


def _module_path(tileops_root: Path, kernel_class: str) -> tuple[Path, str]:
    module, class_name = kernel_class.rsplit(".", 1)
    relative = Path(*module.split(".")).with_suffix(".py")
    return tileops_root / "src" / relative, class_name


def audit_record(tileops_root: Path, record: dict[str, Any]) -> dict[str, Any]:
    kernel_class = record["kernel_class"]
    path, class_name = _module_path(tileops_root, kernel_class)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    classes = {
        node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
    }
    owner = classes.get(class_name)
    if owner is None:
        raise ValueError(f"class {class_name!r} not found in {path}")
    forward = next(
        (
            node
            for node in owner.body
            if isinstance(node, ast.FunctionDef) and node.name == "forward"
        ),
        None,
    )
    if forward is None:
        raise ValueError(f"class {class_name!r} has no forward method in {path}")
    facts = {name: _function_facts(source, item) for name, item in functions.items()}
    facts["<forward>"] = _function_facts(source, forward)
    reachable = {"<forward>"}
    direct = [
        call["callee"]
        for call in facts["<forward>"]["calls"]
        if call["callee"] in functions
    ]
    for name in direct:
        reachable.update(_reachable_module_functions(name, functions, facts))
    builder_factories = sorted(
        name
        for name in reachable
        if facts[name]["nested_tilelang_jit_functions"]
    )
    return {
        "kernel_class": kernel_class,
        "discovering_op": record.get("discovering_op"),
        "role": record.get("role"),
        "source_file": path.relative_to(tileops_root).as_posix(),
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "forward_line": forward.lineno,
        "reachable_module_functions": sorted(reachable),
        "reachable_builder_factories": builder_factories,
        "function_facts": {name: facts[name] for name in sorted(reachable)},
        "provisional_disposition": (
            "dynamic_single_factory_candidate"
            if len(builder_factories) == 1
            else "multi_factory_candidate"
            if len(builder_factories) > 1
            else "opaque_no_reachable_tilelang_jit_factory"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tileops-root", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--legacy-matrix", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    observation = json.loads(arguments.observation.read_text(encoding="utf-8"))
    if arguments.legacy_matrix is None:
        unresolved = [
            item
            for item in observation["records"]
            if item["resolution"]["status"] != "single"
        ]
    else:
        legacy = json.loads(arguments.legacy_matrix.read_text(encoding="utf-8"))
        unresolved = [
            {
                "kernel_class": item["kernel_class"],
                "discovering_op": None,
                "role": None,
            }
            for item in legacy["rows"]
            if item.get("actual_support") == "entry_unavailable"
        ]
    rows = [audit_record(arguments.tileops_root, item) for item in unresolved]
    counts: dict[str, int] = {}
    for row in rows:
        disposition = row["provisional_disposition"]
        counts[disposition] = counts.get(disposition, 0) + 1
    payload = {
        "schema_version": "tileops-entry-surface-audit/v1",
        "tileops_revision": observation["provider_revision"],
        "observation_sha256": hashlib.sha256(
            arguments.observation.read_bytes()
        ).hexdigest(),
        "row_count": len(rows),
        "provisional_disposition_counts": dict(sorted(counts.items())),
        "rows": rows,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
