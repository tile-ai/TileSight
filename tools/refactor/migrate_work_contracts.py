"""Mechanical M1 split: work inputs and source graph data become contracts."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src/tilesight_for_tilelang"


def read(path):
    return (PACKAGE / path).read_text(encoding="utf-8")


def write(path, value):
    target = PACKAGE / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(value, encoding="utf-8", newline="\n")


def segment(source, node):
    first = min([node.lineno, *(x.lineno for x in getattr(node, "decorator_list", []))])
    return "".join(source.splitlines(keepends=True)[first - 1:node.end_lineno])


def names(node):
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def alias(path, target):
    write(path, '"""Compatibility alias to canonical ' + target + '."""\n'
        'from importlib import import_module as _import_module\nimport sys as _sys\n'
        '_sys.modules[__name__] = _import_module("tilesight_for_tilelang.' + target + '")\n')


def extract_classes(old, target, header, extra=(), substitutions=()):
    source = read(old)
    selected = [n for n in ast.parse(source).body if
                (isinstance(n, ast.ClassDef) and not n.name.startswith("_")) or
                (isinstance(n, ast.FunctionDef) and n.name in extra)]
    body = "\n\n".join(segment(source, n) for n in selected)
    for before, after in substitutions:
        body = body.replace(before, after)
    write(target, header + "\n\n" + body + "\n")
    remaining = source
    for node in selected:
        remaining = remaining.replace(segment(source, node), "")
    exported = [name for node in selected for name in names(node)]
    statement = "from ." + target[:-3].replace("/", ".") + " import " + ", ".join(exported) + "\n"
    # Insert at the first ordinary import, after future directives and docstring.
    first = next(n for n in ast.parse(remaining).body if isinstance(n, (ast.Import, ast.ImportFrom)) and not (isinstance(n, ast.ImportFrom) and n.module == "__future__"))
    lines = remaining.splitlines(keepends=True)
    lines.insert(first.lineno - 1, statement)
    write(old, "".join(lines))


def main():
    if (PACKAGE / "contracts/work/facts.py").exists():
        raise RuntimeError("work contracts already migrated")
    write("contracts/errors.py", read("errors.py").replace("from .models import Diagnostic", "from .core import Diagnostic"))
    alias("errors.py", "contracts.errors")
    write("contracts/work/policies.py", read("dag_lowering_contract.py").replace("from .errors import FALLBACK_ERROR_CODES", "from ..errors import FALLBACK_ERROR_CODES"))
    alias("dag_lowering_contract.py", "contracts.work.policies")
    source = read("lowering/contracts.py")
    nodes = ast.parse(source).body
    imports = "\n".join(segment(source, n) for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom)))
    imports = imports.replace("from ..dag_lowering_contract import", "from .policies import").replace("from ..models import Diagnostic", "from ..core import Diagnostic")
    group_names = ("common", "facts", "topology", "requests", "readiness", "results")
    groups = {name: [] for name in group_names}
    original_exports = ""
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Expr)):
            continue
        ns = names(node)
        if "__all__" in ns:
            original_exports = segment(source, node)
            continue
        group = "common" if node.lineno < 116 or "_STATIC_READINESS_FLAGS" in ns else "facts" if node.lineno < 689 else "topology" if node.lineno < 1525 else "requests" if node.lineno < 2253 else "readiness" if node.lineno < 2623 else "results"
        groups[group].append(node)
    earlier, facade = [], []
    for group, members in groups.items():
        inherited = "\n".join(f"from .{g} import {', '.join(ns)}" for g, ns in earlier if ns)
        body = "\n\n".join(segment(source, node) for node in members)
        exports = [name for node in members for name in names(node)]
        write(f"contracts/work/{group}.py", f'"""Canonical {group} contracts for semantic work and model input."""\n' + imports + "\n" + inherited + "\n\n" + body + "\n")
        earlier.append((group, exports))
        facade.append(f"from .{group} import {', '.join(exports)}")
    write("contracts/work/__init__.py", '"""Work/input contract facade; definitions are partitioned by concern."""\n' + "\n".join(facade) + "\n" + original_exports)
    alias("lowering/contracts.py", "contracts.work")

    # Cost composition remains an algorithm in lowering until M3; only data move.
    source = read("lowering/transfer_contracts.py")
    compose = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "project_blocking_transfer_cost")
    data = source.replace(segment(source, compose), "")
    data = data.replace('    "project_blocking_transfer_cost",\n', "")
    write("contracts/work/transfer.py", data)
    ns = [name for n in ast.parse(data).body for name in names(n) if name != "__all__"]
    old_exports = next(n for n in ast.parse(source).body if "__all__" in names(n))
    write("lowering/transfer_contracts.py", '"""Transfer composition and compatibility imports for canonical data."""\nfrom __future__ import annotations\nfrom math import ceil, isfinite\nfrom typing import Literal, TypeAlias\nfrom ..contracts.work.transfer import ' + ", ".join(ns) + "\n\n" + segment(source, compose) + "\n\n" + segment(source, old_exports))

    write("contracts/source/__init__.py", '"""Data-only bindings, finite graph instances, and synchronization proofs."""\n')
    extract_classes("branch_partition.py", "contracts/source/partition.py",
        '"""Parameterized selector and actor partition proof records."""\nfrom __future__ import annotations\nfrom dataclasses import asdict, dataclass\nfrom typing import Any, Literal\nfrom .. import content_digest')
    extract_classes("source_regions.py", "contracts/source/regions.py",
        '"""Canonical source bindings and execution-region data."""\nfrom __future__ import annotations\nfrom dataclasses import asdict, dataclass\nfrom typing import Any, Literal\nfrom .. import content_digest\nfrom .partition import ParameterizedSelectorProof')
    extract_classes("source_pipeline.py", "contracts/source/pipeline.py",
        '"""Finite phase instances and their dependency records."""\nfrom dataclasses import dataclass')
    extract_classes("source_pipeline_data.py", "contracts/source/access.py",
        '"""Source access instance and data-version proof records."""\nfrom dataclasses import dataclass')
    extract_classes("source_synchronization.py", "contracts/source/synchronization.py",
        '"""Synchronization records with pure type/reference/graph validation."""\nfrom dataclasses import dataclass, fields, is_dataclass\nfrom graphlib import CycleError, TopologicalSorter\nfrom types import UnionType\nfrom typing import get_args, get_origin',
        extra=("validate_synchronization_plan", "_validate_record_types", "_has_cycle"),
        substitutions=(("from .vnext_codec import _encode", "from ..codec.vnext import _encode"), ("from .vnext_codec import _decode", "from ..codec.vnext import _decode")))
    print("M1 work/input/source graph schemas moved; original algorithm bodies retained")


if __name__ == "__main__":
    main()
