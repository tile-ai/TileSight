"""One-time mechanical M1 move of foundation/result/report definitions.

Run only in the isolated migration checkout. The original definitions are
copied verbatim; imports and thin compatibility facades are the only edits.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src/tilesight_for_tilelang"


def read(name):
    return (PACKAGE / name).read_text(encoding="utf-8")


def write(name, value):
    target = PACKAGE / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(value, encoding="utf-8", newline="\n")


def segment(source, node):
    first = min([node.lineno, *(x.lineno for x in getattr(node, "decorator_list", []))])
    return "".join(source.splitlines(keepends=True)[first - 1:node.end_lineno])


def module_alias(old, target):
    write(old, '"""Compatibility module; definitions live at ' + target + '."""\n'
          'from importlib import import_module as _import_module\nimport sys as _sys\n'
          '_sys.modules[__name__] = _import_module("tilesight_for_tilelang.' + target + '")\n')


def main():
    if (PACKAGE / "contracts/core.py").exists():
        raise RuntimeError("foundation has already migrated")
    old_helpers = read("contracts.py")
    tree = ast.parse(old_helpers)
    git_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "git_source_commit")
    pure = old_helpers[:old_helpers.index("def git_source_commit")].replace("import subprocess\n", "")
    write("contracts/codec/json.py", pure)
    write("model/provenance.py", '"""Source checkout provenance; outside data contracts."""\nfrom __future__ import annotations\nimport re\nimport subprocess\nfrom pathlib import Path\n\n' + segment(old_helpers, git_node))
    write("model/__init__.py", '"""Python/TIR analysis and TileSight model orchestration."""\n')
    write("contracts/codec/__init__.py", '"""Pure data encoders and decoders."""\n')
    (PACKAGE / "contracts.py").unlink()
    write("contracts/__init__.py", '"""Canonical pure-data contracts, organized by concern."""\n'
          'from .codec.json import (byte_digest, canonical_json, content_digest, normalize_compile_options, normalize_target_arch, text_digest)\n'
          '__all__ = ["byte_digest", "canonical_json", "content_digest", "normalize_compile_options", "normalize_target_arch", "text_digest"]\n')
    core = read("models.py").replace("from .contracts import content_digest", "from . import content_digest")
    write("contracts/core.py", core)
    module_alias("models.py", "contracts.core")
    write("contracts/codec/serialization.py", read("serialization.py"))
    module_alias("serialization.py", "contracts.codec.serialization")
    for filename in ("compiler.py", "vnext_api.py"):
        source = read(filename).replace("    git_source_commit,\n", "")
        source = source.replace("from .contracts import (", "from .model.provenance import git_source_commit\nfrom .contracts import (")
        write(filename, source)

    # Public v0.3 result records are data-only; split by existing dependency order.
    source = read("public_contracts.py")
    nodes = ast.parse(source).body
    imports = "\n".join(segment(source, n) for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom)))
    imports = imports.replace("from .contracts import content_digest", "from .. import content_digest").replace("from .models import (", "from ..core import (")
    groups = {"common": [], "memory": [], "performance": [], "profile": []}
    original_exports = None
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            continue
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            original_exports = segment(source, node)
            continue
        group = "common" if node.lineno < 64 else "memory" if node.lineno < 786 else "performance" if node.lineno < 2155 else "profile"
        groups[group].append(node)
    earlier_names = []
    facade_imports = []
    for group, members in groups.items():
        names = []
        for node in members:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                names.append(node.name)
            elif isinstance(node, ast.Assign):
                names.extend(t.id for t in node.targets if isinstance(t, ast.Name))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.append(node.target.id)
        inherited = "\n".join(f"from .{g} import {', '.join(ns)}" for g, ns in earlier_names if ns)
        body = "\n\n".join(segment(source, n) for n in members)
        write(f"contracts/results/{group}.py", f'"""Canonical {group} result contracts."""\n' + imports + "\n" + inherited + "\n\n" + body + "\n")
        earlier_names.append((group, names))
        if names:
            facade_imports.append(f"from .contracts.results.{group} import {', '.join(names)}")
    write("contracts/results/__init__.py", '"""Model result schemas and their structural validation."""\n')
    # Also preserve core aliases visible in the old module for type inspection.
    facade = imports.replace("from .. import content_digest", "from .contracts import content_digest").replace("from ..core import (", "from .contracts.core import (")
    write("public_contracts.py", '"""Compatibility facade over the single canonical result definitions."""\n' + facade + "\n" + "\n".join(facade_imports) + "\n" + (original_exports or ""))

    source = read("report_view.py")
    classes = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef)]
    write("contracts/report.py", '"""Shared immutable table and timeline data for every renderer."""\nfrom __future__ import annotations\nfrom dataclasses import dataclass\nfrom typing import Any\n\n' + "\n\n".join(segment(source, n) for n in classes))
    original = read("report_view.py")
    for node in classes:
        source = source.replace(segment(original, node), "")
    source = source.replace("from dataclasses import dataclass\n", "from .contracts.report import ReportTable, TimelineResourceLane, TimelineEntry, ReportViewModel\n")
    write("report_view.py", source)

    source = read("source_report_view.py")
    validator = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "validate_source_report_payload")
    validation = segment(source, validator)
    constant = next(n for n in ast.parse(read("source_profile.py")).body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SOURCE_PROFILE_SCHEMA_VERSION" for t in n.targets))
    write("contracts/results/source.py", '"""Authoritative source-profile wire version and structural result checks."""\nfrom __future__ import annotations\nimport json\nimport math\nfrom typing import Any\n\n' + segment(read("source_profile.py"), constant) + "\nSCHEMA = SOURCE_PROFILE_SCHEMA_VERSION\n\n" + validation)
    source = source.replace(validation, "").replace("SCHEMA = 'tilesight-tilelang-source-profile/v1'", "from .contracts.results.source import SCHEMA, validate_source_report_payload")
    write("source_report_view.py", source)
    profile = read("source_profile.py").replace(segment(read("source_profile.py"), constant), "from .contracts.results.source import SOURCE_PROFILE_SCHEMA_VERSION\n")
    write("source_profile.py", profile)

    # Importing data contracts must not eagerly initialize model or renderers.
    init = read("__init__.py")
    exports_node = next(n for n in ast.parse(init).body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets))
    exports = ast.literal_eval(exports_node.value)
    mapping = {name: "api" for name in exports}
    for name in ("Diagnostic", "KernelEntry"):
        mapping[name] = "contracts.core"
    for name in ("AdapterProfileReport", "NumericRequestResult"):
        mapping[name] = "contracts.results.profile"
    mapping["RequestMemoryAnalysis"] = "contracts.results.memory"
    write("__init__.py", '"""Public TileSight for TileLang API, loaded on demand."""\nfrom importlib import import_module as _import_module\n\n__version__ = "0.3.0"\n__all__ = ' + repr(exports) + '\n_EXPORTS = ' + repr(mapping) + '\n\ndef __getattr__(name):\n    if name not in _EXPORTS:\n        raise AttributeError(name)\n    value = getattr(_import_module("." + _EXPORTS[name], __name__), name)\n    globals()[name] = value\n    return value\n\ndef __dir__():\n    return sorted(set(globals()) | set(__all__))\n')
    print("M1 foundation/results/report definitions moved; canonical source is under contracts/")


if __name__ == "__main__":
    main()
