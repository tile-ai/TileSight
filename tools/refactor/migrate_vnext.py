"""Emit reviewable apply_patch chunks for the M1 vNext domain migration.

Reads the frozen source revision; never writes files itself. Apply each emitted
chunk in order. Definition bodies are preserved except relocated local imports.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = "2357b769"
PREFIX = "src/tilesight_for_tilelang/"
PACKAGE = "tilesight_for_tilelang"


def original(name: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{BASE}:{PREFIX}{name}"], cwd=ROOT
    ).decode("utf-8")


def source_piece(source: str, node: ast.AST) -> str:
    first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
    return "\n".join(source.splitlines()[first - 1 : node.end_lineno])


def relocated_local_imports(source: str) -> str:
    source = re.sub(
        r"(?m)^(\s*)from \.serialization import ",
        rf"\1from {PACKAGE}.contracts.codec.serialization import ",
        source,
    )
    return re.sub(
        r"(?m)^(\s*)from \.([a-zA-Z_][\w.]*) import ",
        rf"\1from {PACKAGE}.\2 import ",
        source,
    )


def build_files() -> dict[str, str]:
    source = original("vnext_schema.py")
    tree = ast.parse(source)
    nodes = {}
    external = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            nodes[node.name] = node
        elif isinstance(node, ast.Assign):
            nodes[node.targets[0].id] = node
        elif isinstance(node, ast.Import):
            for alias in node.names:
                external[alias.asname or alias.name] = f"import {alias.name}" + (
                    f" as {alias.asname}" if alias.asname else ""
                )
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            module = node.module
            if node.level:
                module = {
                    "models": "contracts.core",
                    "semantic_order": "contracts.relations",
                }.get(module, module)
                module = f"{PACKAGE}.{module}"
            for alias in node.names:
                external[alias.asname or alias.name] = f"from {module} import {alias.name}" + (
                    f" as {alias.asname}" if alias.asname else ""
                )
    exports = ast.literal_eval(nodes.pop("__all__").value)
    owner = {}
    common = {
        "VNEXT_SCHEMA_VERSION", "CoverageState", "PhysicalTransportKind",
        "PostconditionReport", "_resolved_type_hints", "_require_choice",
        "_deep_immutable", "_require_instance_tuple", "_require_json_mapping",
        "_collect_type_errors", "_duplicate_ids", "_error", "_invalid_identity_paths",
    }
    semantic = {
        "OccurrenceState", "ExpressionClass", "CallEffect", "LayoutKind",
        "SemanticFact", "_FLOAT_LITERAL_WIDTHS", "_CALL_EFFECT_RANK",
        "_require_json_literal",
    }
    graph = {
        "CompletionSemantics", "DerivedEvidenceStatus", "DerivedEvidencePayload",
        "PhaseGroupingRationale", "_require_derived_status", "_known_extent",
    }
    for name, node in nodes.items():
        if name in common:
            group = "contracts.schema.common"
        elif name in semantic or (name.startswith("Semantic") and isinstance(node, ast.Assign)) or 409 <= node.lineno <= 1225:
            group = "contracts.schema.semantic"
        elif name in graph or (name.startswith(("Resolved", "GraphHint")) and isinstance(node, ast.Assign)) or 1241 <= node.lineno <= 1710 or 2309 <= node.lineno <= 2678:
            group = "contracts.schema.graph"
        elif name in {"BindingKind", "BindingScope"} or (name.startswith("Physical") and isinstance(node, ast.Assign)) or 1714 <= node.lineno <= 2305:
            group = "contracts.schema.physical"
        elif name == "AnalysisPlanBundle":
            group = "contracts.schema.bundle"
        elif name == "_validate_resolution_references":
            group = "model.validation.resolution"
        elif name in {"validate_graph_completeness", "validate_vnext_bundle", "require_valid_vnext_bundle"}:
            group = "model.validation.bundle"
        elif node.lineno >= 2824:
            group = "contracts.schema.validation"
        else:
            raise AssertionError(f"unassigned symbol: {name}")
        owner[name] = group

    files = {}
    groups = defaultdict(list)
    for name, node in nodes.items():
        groups[owner[name]].append((name, node))
    dependencies = {}
    for group, definitions in groups.items():
        names = {name for name, _ in definitions}
        loaded = {
            child.id
            for _, node in definitions
            for child in ast.walk(node)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        }
        imports = {external[name] for name in loaded & external.keys()}
        dependencies[group] = {owner[name] for name in (loaded & owner.keys()) - names}
        imports.update(
            f"from {PACKAGE}.{owner[name]} import {name}"
            for name in sorted((loaded & owner.keys()) - names)
        )
        if group.startswith("contracts."):
            assert not any(dep.startswith("model.") for dep in dependencies[group]), group
        body = "\n\n\n".join(
            relocated_local_imports(source_piece(source, node)) for _, node in definitions
        )
        files[PREFIX + group.replace(".", "/") + ".py"] = (
            f'"""Canonical {group.replace(".", " ")} definitions."""\n'
            "from __future__ import annotations\n\n"
            + "\n".join(sorted(imports)) + "\n\n\n" + body + "\n"
        )

    # Check the ownership graph, including annotations and post-init helpers.
    def visit(group, active, done):
        if group in active:
            raise AssertionError(f"cyclic schema imports: {active} -> {group}")
        if group in done:
            return
        for dep in dependencies[group]:
            visit(dep, (*active, group), done)
        done.add(group)

    visited = set()
    for group in groups:
        visit(group, (), visited)

    public_contracts = [name for name in exports if owner[name].startswith("contracts.")]
    files[PREFIX + "contracts/schema/__init__.py"] = (
        '"""Pure frozen vNext contracts; full model validation lives in model.validation."""\n'
        + "\n".join(f"from {PACKAGE}.{owner[name]} import {name}" for name in public_contracts)
        + "\n\n__all__ = " + repr(public_contracts) + "\n"
    )
    model_exports = ["require_valid_vnext_bundle", "validate_graph_completeness", "validate_vnext_bundle"]
    files[PREFIX + "model/validation/__init__.py"] = (
        '"""Full postcondition validation, including canonical model projections."""\n'
        + "\n".join(f"from .bundle import {name}" for name in model_exports)
        + "\n\n__all__ = " + repr(model_exports) + "\n"
    )

    relation_source = original("semantic_order.py")
    files[PREFIX + "contracts/relations.py"] = relation_source
    files[PREFIX + "semantic_order.py"] = (
        '"""Compatibility alias for canonical contract relations."""\n'
        "import sys as _sys\n"
        "from .contracts import relations as _implementation\n"
        "_sys.modules[__name__] = _implementation\n"
    )

    schema_imports = sorted(set(external.values()))
    schema_imports.extend(
        f"from {PACKAGE}.{owner[name]} import {name}"
        for name in nodes if owner[name].startswith("contracts.")
    )
    lazy = {name: f"{PACKAGE}.{group}" for name, group in owner.items() if group.startswith("model.")}
    files[PREFIX + "vnext_schema.py"] = (
        '"""Compatibility facade for the canonical vNext contracts and validators."""\n'
        "from __future__ import annotations\n\n"
        "from importlib import import_module as _import_module\n"
        + "\n".join(schema_imports)
        + "\n\n__all__ = " + repr(exports)
        + "\n\n_MODEL_SYMBOLS = " + repr(lazy)
        + '\n\ndef __getattr__(name: str):\n'
        + '    module_name = _MODEL_SYMBOLS.get(name)\n'
        + '    if module_name is None:\n'
        + '        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")\n'
        + '    value = getattr(_import_module(module_name), name)\n'
        + '    globals()[name] = value\n'
        + '    return value\n'
        + '\n\ndef __dir__():\n'
        + '    return sorted(set(globals()) | _MODEL_SYMBOLS.keys())\n'
    )

    codec = original("vnext_codec.py")
    codec_tree = ast.parse(codec)
    codec_nodes = {n.name: n for n in codec_tree.body if isinstance(n, ast.FunctionDef)}
    type_names = [name for name in exports if isinstance(nodes[name], ast.ClassDef)]
    assert len(type_names) == 67
    registry = (
        'def _type_registry() -> dict[str, type[Any]]:\n'
        '    return {\n'
        '        "Diagnostic": Diagnostic,\n'
        '        "FactSource": FactSource,\n'
        + "".join(f'        "{name}": {name},\n' for name in type_names)
        + '    }'
    )
    codec_imports = [
        "from collections.abc import Mapping", "from dataclasses import fields, is_dataclass",
        "from math import isfinite", "from typing import Any",
        f"from {PACKAGE}.contracts.core import Diagnostic, FactSource, _FrozenJsonMap",
    ]
    codec_imports.extend(f"from {PACKAGE}.{owner[name]} import {name}" for name in type_names)
    files[PREFIX + "contracts/codec/vnext.py"] = (
        '"""Pure tagged JSON machinery for canonical vNext contract types.\n\n'
        'Public encode/decode with complete postconditions lives in model.codec.\n"""\n'
        "from __future__ import annotations\n\n"
        + "\n".join(codec_imports)
        + '\n\nTYPE_TAG = "$type"\nMAP_TAG = "$map"\n\n\n'
        + registry + "\n\n\n"
        + source_piece(codec, codec_nodes["_encode"]) + "\n\n\n"
        + source_piece(codec, codec_nodes["_decode"]) + "\n"
    )
    files[PREFIX + "model/codec.py"] = (
        '"""Strict vNext bundle codec with complete model postconditions."""\n'
        "from __future__ import annotations\n\n"
        "from collections.abc import Mapping\nfrom typing import Any\n"
        f"from {PACKAGE}.contracts.codec.vnext import _decode, _encode, _type_registry\n"
        f"from {PACKAGE}.contracts.schema.bundle import AnalysisPlanBundle\n"
        "from .validation import require_valid_vnext_bundle\n\n\n"
        + source_piece(codec, codec_nodes["encode_analysis_plan_bundle"]) + "\n\n\n"
        + source_piece(codec, codec_nodes["decode_analysis_plan_bundle"])
        + '\n\n__all__ = ["decode_analysis_plan_bundle", "encode_analysis_plan_bundle"]\n'
    )
    files[PREFIX + "vnext_codec.py"] = (
        '"""Compatibility facade for strict tagged vNext bundle serialization."""\n'
        "from __future__ import annotations\n\n"
        "from collections.abc import Mapping\nfrom dataclasses import fields, is_dataclass\n"
        "from math import isfinite\nfrom typing import Any\n"
        "from . import vnext_schema\n"
        "from .contracts.core import Diagnostic, FactSource, _FrozenJsonMap\n"
        "from .contracts.schema.bundle import AnalysisPlanBundle\n"
        "from .contracts.codec.vnext import MAP_TAG, TYPE_TAG, _decode, _encode, _type_registry\n"
        "from .model.codec import decode_analysis_plan_bundle, encode_analysis_plan_bundle\n"
        "from .model.validation import require_valid_vnext_bundle\n"
        '\n__all__ = ["decode_analysis_plan_bundle", "encode_analysis_plan_bundle"]\n'
    )
    for path, body in files.items():
        ast.parse(body, filename=path)
    return files


def patches():
    files = build_files()
    # Build new owners before replacing compatibility facades.
    ordered = sorted(files, key=lambda path: (path in {
        PREFIX + "vnext_schema.py", PREFIX + "vnext_codec.py", PREFIX + "semantic_order.py"
    }, path))
    for path in ordered:
        target = (ROOT / path).as_posix()
        if path in {PREFIX + "vnext_schema.py", PREFIX + "vnext_codec.py", PREFIX + "semantic_order.py"}:
            yield f"*** Begin Patch\n*** Delete File: {target}\n*** End Patch\n"
        lines = files[path].splitlines()
        for offset in range(0, len(lines), 240):
            part = lines[offset : offset + 240]
            if offset == 0:
                yield "*** Begin Patch\n*** Add File: " + target + "\n" + "\n".join("+" + line for line in part) + "\n*** End Patch\n"
            else:
                yield (
                    "*** Begin Patch\n*** Update File: " + target + "\n@@\n"
                    + "\n".join(" " + line for line in lines[offset - 3 : offset]) + "\n"
                    + "\n".join("+" + line for line in part)
                    + "\n*** End of File\n*** End Patch\n"
                )


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int)
    args = parser.parse_args()
    result = list(patches())
    if args.part is None:
        print(json.dumps({"chunks": len(result), "files": list(build_files())}))
    else:
        print(result[args.part], end="")


if __name__ == "__main__":
    main()
