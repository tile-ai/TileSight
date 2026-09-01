"""Build a deterministic static inventory of TileOps kernel classes.

The inventory is deliberately kernel-centric.  TileOps ``Op`` classes are only
recorded as discovery provenance; they are never treated as profiling units.
Static ``call_extern`` reachability is a conservative exclusion hint.  The
final exclusion decision is made again after materializing a concrete TIR
specialization, because source branches may remove an extern call.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SCHEMA_VERSION = "tileops-kernel-static-inventory/v1"


def _qualname(module: str, name: str) -> str:
    return f"{module}.{name}"


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted(node.value)
        return None if parent is None else f"{parent}.{node.attr}"
    return None


def _module_name(source_root: Path, path: Path) -> str:
    relative = path.relative_to(source_root).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_value(root: Path, *arguments: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=False,
        capture_output=True,
        text=True,
    )
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else None


class _CallCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.calls: set[str] = set()
        self.has_call_extern = False

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        name = _dotted(node.func)
        if name is not None:
            self.calls.add(name)
            if name.rsplit(".", 1)[-1] == "call_extern":
                self.has_call_extern = True
        self.generic_visit(node)


def _calls(node: ast.AST) -> tuple[set[str], bool]:
    visitor = _CallCollector()
    visitor.visit(node)
    return visitor.calls, visitor.has_call_extern


class _ReferenceCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.references: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:  # noqa: N802
        self.references.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:  # noqa: N802
        name = _dotted(node)
        if name is not None:
            self.references.add(name)
        self.generic_visit(node)


def _references(node: ast.AST) -> set[str]:
    visitor = _ReferenceCollector()
    visitor.visit(node)
    return visitor.references


def _imports(tree: ast.Module) -> dict[str, str]:
    result: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == "*":
                    continue
                result[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                result[alias.asname or alias.name.split(".")[0]] = alias.name
    return result


def _resolve(name: str, imports: dict[str, str], module: str) -> str:
    head, *tail = name.split(".")
    if head in imports:
        return ".".join((imports[head], *tail))
    if len(tail) == 0:
        return f"{module}.{head}"
    return name


@dataclass(frozen=True)
class _ModuleFacts:
    module: str
    path: Path
    imports: dict[str, str]
    classes: dict[str, ast.ClassDef]
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    function_calls: dict[str, set[str]]
    function_references: dict[str, set[str]]
    function_extern: dict[str, bool]


def _parse_modules(source_root: Path, roots: Iterable[Path]) -> dict[str, _ModuleFacts]:
    result: dict[str, _ModuleFacts] = {}
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            module = _module_name(source_root, path)
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            classes = {
                node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
            }
            functions = {
                node.name: node
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            function_calls: dict[str, set[str]] = {}
            function_references: dict[str, set[str]] = {}
            function_extern: dict[str, bool] = {}
            for name, node in functions.items():
                calls, extern = _calls(node)
                function_calls[name] = calls
                function_references[name] = _references(node)
                function_extern[name] = extern
            result[module] = _ModuleFacts(
                module=module,
                path=path,
                imports=_imports(tree),
                classes=classes,
                functions=functions,
                function_calls=function_calls,
                function_references=function_references,
                function_extern=function_extern,
            )
    return result


def _reachable_functions(
    seeds: Iterable[str],
    *,
    owner: _ModuleFacts,
    modules: dict[str, _ModuleFacts],
) -> tuple[set[str], bool]:
    """Follow statically named calls through TileOps modules."""

    function_index = {
        f"{facts.module}.{name}": (facts, name)
        for facts in modules.values()
        for name in facts.functions
    }
    pending = [_resolve(item, owner.imports, owner.module) for item in seeds]
    visited: set[str] = set()
    extern = False
    while pending:
        identifier = pending.pop()
        if identifier in visited or identifier not in function_index:
            continue
        visited.add(identifier)
        facts, name = function_index[identifier]
        extern = extern or facts.function_extern[name]
        pending.extend(
            _resolve(item, facts.imports, facts.module)
            for item in facts.function_calls[name]
        )
    return visited, extern


def _is_named_kind(node: ast.ClassDef, suffix: str) -> bool:
    if node.name.endswith(suffix):
        return True
    return any((_dotted(base) or "").rsplit(".", 1)[-1].endswith(suffix) for base in node.bases)


def build_inventory(tileops_root: Path) -> dict[str, object]:
    source_root = tileops_root / "src"
    kernel_root = source_root / "tileops" / "kernels"
    op_root = source_root / "tileops" / "ops"
    if not kernel_root.is_dir() or not op_root.is_dir():
        raise FileNotFoundError("TileOps root must contain src/tileops/{kernels,ops}")
    modules = _parse_modules(source_root, (kernel_root, op_root))

    kernels: dict[str, dict[str, object]] = {}
    short_kernel_names: dict[str, set[str]] = {}
    for facts in modules.values():
        if not facts.module.startswith("tileops.kernels"):
            continue
        for name, node in facts.classes.items():
            if name == "Kernel" or not _is_named_kind(node, "Kernel"):
                continue
            calls, class_extern = _calls(node)
            reachable, reachable_extern = _reachable_functions(
                calls, owner=facts, modules=modules
            )
            extern_functions = []
            for identifier in reachable:
                function_module, function_name = identifier.rsplit(".", 1)
                function_facts = modules.get(function_module)
                if (
                    function_facts is not None
                    and function_facts.function_extern[function_name]
                ):
                    extern_functions.append(identifier)
            kernel_id = _qualname(facts.module, name)
            kernels[kernel_id] = {
                "kernel_class": kernel_id,
                "source_file": str(facts.path.relative_to(tileops_root)).replace("\\", "/"),
                "source_digest": _digest(facts.path),
                "source_line": node.lineno,
                "op_classes": [],
                "mapping_evidence": [],
                "static_extern_candidate": bool(class_extern or reachable_extern),
                "extern_reachable_functions": sorted(extern_functions),
                "static_disposition": (
                    "extern_candidate_requires_tir_check"
                    if class_extern or reachable_extern
                    else "candidate_requires_fixture"
                ),
            }
            short_kernel_names.setdefault(name, set()).add(kernel_id)

    ops: dict[str, dict[str, object]] = {}
    unresolved_references: list[dict[str, object]] = []
    for facts in modules.values():
        if not facts.module.startswith("tileops.ops"):
            continue
        for op_name, node in facts.classes.items():
            if op_name == "Op" or not _is_named_kind(node, "Op"):
                continue
            op_id = _qualname(facts.module, op_name)
            calls, _extern = _calls(node)
            references = _references(node)
            reachable, _reachable_extern = _reachable_functions(
                calls, owner=facts, modules=modules
            )
            expanded_references = set(references)
            for helper in reachable:
                helper_module, helper_name = helper.rsplit(".", 1)
                helper_facts = modules.get(helper_module)
                if helper_facts is not None:
                    expanded_references.update(
                        _resolve(item, helper_facts.imports, helper_facts.module)
                        for item in helper_facts.function_references[helper_name]
                    )
            matched: set[str] = set()
            for reference in expanded_references:
                resolved = _resolve(reference, facts.imports, facts.module)
                if resolved in kernels:
                    matched.add(resolved)
                    continue
                short = reference.rsplit(".", 1)[-1]
                candidates = short_kernel_names.get(short, set())
                if len(candidates) == 1:
                    matched.update(candidates)
            for kernel_id in sorted(matched):
                kernels[kernel_id]["op_classes"].append(op_id)
                kernels[kernel_id]["mapping_evidence"].append(
                    {
                        "kind": "ast_call_reference",
                        "op_class": op_id,
                        "op_source_file": str(facts.path.relative_to(tileops_root)).replace("\\", "/"),
                    }
                )
            ops[op_id] = {
                "op_class": op_id,
                "source_file": str(facts.path.relative_to(tileops_root)).replace(
                    "\\", "/"
                ),
                "source_digest": _digest(facts.path),
                "source_line": node.lineno,
                "kernel_classes": sorted(matched),
                "kernelish_references": sorted(
                    reference
                    for reference in expanded_references
                    if reference.rsplit(".", 1)[-1].endswith("Kernel")
                ),
            }
            kernelish = sorted(
                reference
                for reference in expanded_references
                if reference.rsplit(".", 1)[-1].endswith("Kernel")
            )
            if kernelish and not matched:
                unresolved_references.append(
                    {"op_class": op_id, "kernelish_calls": kernelish}
                )

    rows = []
    for kernel_id in sorted(kernels):
        row = kernels[kernel_id]
        row["op_classes"] = sorted(set(row["op_classes"]))
        row["mapping_evidence"] = sorted(
            row["mapping_evidence"], key=lambda item: (item["op_class"], item["kind"])
        )
        rows.append(row)
    return {
        "schema_version": SCHEMA_VERSION,
        "profile_unit": "kernel_specialization",
        "op_semantics": "discovery_provenance_only",
        "tileops_root": str(tileops_root.resolve()),
        "tileops_revision": _git_value(tileops_root, "rev-parse", "HEAD"),
        "tileops_dirty": bool(_git_value(tileops_root, "status", "--porcelain")),
        "kernel_class_count": len(rows),
        "op_class_count": len(ops),
        "static_extern_candidate_count": sum(
            bool(row["static_extern_candidate"]) for row in rows
        ),
        "kernels": rows,
        "ops": [ops[op_id] for op_id in sorted(ops)],
        "unresolved_op_kernel_references": unresolved_references,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tileops-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    payload = build_inventory(arguments.tileops_root.resolve())
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
