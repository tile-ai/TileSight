"""Emit apply_patch chunks for the M2 semantic contracts/catalog migration."""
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
BASELINE = "b650b440"
PREFIX = "src/tilesight_for_tilelang/"
PACKAGE = "tilesight_for_tilelang"


def original(name):
    return subprocess.check_output(
        ["git", "show", f"{BASELINE}:{PREFIX}{name}.py"], cwd=ROOT
    ).decode("utf-8")


def first_line(node):
    return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])


def piece(source, node):
    return "\n".join(source.splitlines()[first_line(node) - 1 : node.end_lineno])


def definitions(source):
    result = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            result[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Name):
                result[target.id] = node
    return result


def imports(source):
    result = {}
    relocated = {
        ("vnext_schema", "CallEffect"): "contracts.schema.semantic",
        ("semantic_callees", "call_surfaces"): "model.semantics.catalog.surfaces",
        ("semantic_callees", "canonical_effect_set"): "contracts.semantics.effects",
        ("coverage_contracts", "CompiledKernelKey"): "contracts.identity.kernel",
        ("call_match_catalog", "CALL_MATCH_CONTEXT_PAYLOADS"): "model.semantics.catalog.contexts",
    }
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                result[alias.asname or alias.name] = "import " + alias.name
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            for alias in node.names:
                module = node.module
                if node.level:
                    module = PACKAGE + "." + relocated.get((module, alias.name), module)
                result[alias.asname or alias.name] = f"from {module} import {alias.name}"
    return result


def module_body(source, names, owners, external, group, preserve_imported_names=False):
    own_nodes = [(name, node) for name, node in names.items() if owners[name] == group]
    loaded = {
        node.id for _, definition in own_nodes for node in ast.walk(definition)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    needed = set(external) if preserve_imported_names else loaded & external.keys()
    import_lines = {external[name] for name in needed}
    peer_names = set(names) if preserve_imported_names else loaded & names.keys()
    import_lines.update(
        f"from {PACKAGE}.{owners[name]} import {name}"
        for name in peer_names if owners[name] != group
    )
    if group.startswith("contracts."):
        assert all(f"{PACKAGE}.model." not in line for line in import_lines), group
    parts = []
    for _, node in own_nodes:
        body = piece(source, node)
        body = re.sub(
            r"(?m)^(\s*)from \.([a-zA-Z_][\w.]*) import ",
            rf"\1from {PACKAGE}.\2 import ", body,
        )
        parts.append(body)
    return (
        f'"""Canonical {group.replace(".", " ")} definitions."""\n'
        "from __future__ import annotations\n\n"
        + "\n".join(sorted(import_lines)) + "\n\n\n"
        + "\n\n\n".join(parts) + "\n"
    )


def alias(module, target):
    return (
        f'"""Compatibility alias for {target}."""\n'
        "import sys as _sys\n"
        "from importlib import import_module as _import_module\n"
        f'_sys.modules[__name__] = _import_module("{PACKAGE}.{target}")\n'
    )


def files():
    result = {
        PREFIX + "contracts/identity/__init__.py": '"""Pure identities shared by compilation and semantic contracts."""\n',
        PREFIX + "model/semantics/catalog/__init__.py": '"""Reviewed authoritative call surfaces and accepted match contexts."""\n',
    }
    source = original("coverage_contracts")
    nodes = definitions(source)
    identity_common = {"COVERAGE_IDENTITY_SCHEMA_VERSION", "_DIGEST_PATTERN", "_require_text", "_require_digest", "_wire_value"}
    identity_kernel = {"EntryAttemptKey", "CompiledKernelKey"}
    selected = {name: node for name, node in nodes.items() if name in identity_common | identity_kernel}
    owners = {
        name: "contracts.identity.common" if name in identity_common else "contracts.identity.kernel"
        for name in selected
    }
    for group in sorted(set(owners.values())):
        result[PREFIX + group.replace(".", "/") + ".py"] = module_body(source, selected, owners, imports(source), group)
    lines = source.splitlines()
    for node in sorted(selected.values(), key=first_line, reverse=True):
        del lines[first_line(node) - 1 : node.end_lineno]
    coverage = re.sub(r"\n{4,}", "\n\n\n", "\n".join(lines) + "\n")
    forwarded = "\n".join(f"from .{owners[name]} import {name}" for name in selected)
    result[PREFIX + "coverage_contracts.py"] = coverage.replace(
        "from .contracts import content_digest", "from .contracts import content_digest\n" + forwarded, 1
    )

    for old_name, canonical in [
        ("semantic_callees", "model.semantics.catalog.surfaces"),
        ("call_semantics", "model.semantics.resolution"),
    ]:
        source = original(old_name)
        nodes = definitions(source)
        owners = {}
        for name, node in nodes.items():
            if old_name == "semantic_callees":
                if name in {"_EFFECT_RANK", "canonical_effect_set"}:
                    owner = "contracts.semantics.effects"
                elif name == "CallSurface":
                    owner = "contracts.semantics.surface"
                else:
                    owner = canonical
            elif name in {"CallSemanticDisposition", "ExternBoundaryReview", "CallSemanticDescriptor", "ResolvedCallSemantic", "CallSemanticMaintenanceImpact"}:
                owner = "contracts.semantics.descriptor"
            elif name in {"CallGuardStep", "CallAlternativeKey", "GuardedCallOccurrenceKey", "canonical_call_identity_payload"}:
                owner = "contracts.semantics.occurrence"
            elif name.startswith("CALL_") or name in {"_require_text", "_canonical_json", "_require_digest", "_require_unique_text", "_wire"}:
                owner = "contracts.semantics.common"
            else:
                owner = canonical
            owners[name] = owner
        for group in sorted(set(owners.values())):
            result[PREFIX + group.replace(".", "/") + ".py"] = module_body(
                source, nodes, owners, imports(source), group,
                preserve_imported_names=group == canonical,
            )
        result[PREFIX + old_name + ".py"] = alias(old_name, canonical)

    result[PREFIX + "model/semantics/catalog/contexts.py"] = original("call_match_catalog")
    result[PREFIX + "call_match_catalog.py"] = alias("call_match_catalog", "model.semantics.catalog.contexts")
    for path, body in result.items():
        ast.parse(body, filename=path)
    return result


def patches():
    content = files()
    old_paths = {PREFIX + name + ".py" for name in ("coverage_contracts", "semantic_callees", "call_semantics", "call_match_catalog")}
    for path in sorted(content, key=lambda item: (item in old_paths, item)):
        target = (ROOT / path).as_posix()
        if path in old_paths:
            yield f"*** Begin Patch\n*** Delete File: {target}\n*** End Patch\n"
        lines = content[path].splitlines()
        offset = 0
        while offset < len(lines):
            end = offset
            characters = 0
            while end < len(lines) and end - offset < 200:
                if end > offset and characters + len(lines[end]) > 14000:
                    break
                characters += len(lines[end]) + 1
                end += 1
            if offset == 0:
                header = f"*** Begin Patch\n*** Add File: {target}\n"
                tail = "\n*** End Patch\n"
            else:
                header = f"*** Begin Patch\n*** Update File: {target}\n@@\n" + "\n".join(" " + line for line in lines[max(0, offset - 3):offset]) + "\n"
                tail = "\n*** End of File\n*** End Patch\n"
            yield header + "\n".join("+" + line for line in lines[offset:end]) + tail
            offset = end


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int)
    args = parser.parse_args()
    chunks = list(patches())
    print(json.dumps({"chunks": len(chunks), "files": list(files())}) if args.part is None else chunks[args.part], end="\n" if args.part is None else "")


if __name__ == "__main__":
    main()
