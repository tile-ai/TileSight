"""M3 mechanical model relocation with explicit package and resource handling."""
import ast
import argparse
import importlib.util
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2] / "src" / "tilesight_for_tilelang"
PREFIX = "tilesight_for_tilelang."
MOVES = {
    "source_profile": "model.api",
    "source_dag": "model.analysis",
    "vnext_api": "model.bundle_api",
    "report_validation": "model.validation.profile",
    "model_report": "model.result_adapter",
    "compiler": "model.frontend.compiler",
    "census": "model.frontend.census",
    "semantic_values": "model.queries.values",
    "phase_facts": "model.queries.phases",
    "source_semantics": "model.queries.semantics",
    "workload_values": "model.values.resolver",
    "source_value_analysis": "model.values.analysis",
    "source_work": "model.work.source",
    "source_regions": "model.graph.regions",
    "source_pipeline": "model.graph.pipeline",
    "source_pipeline_data": "model.graph.pipeline_data",
    "source_pipeline_periodic": "model.graph.periodic_pipeline",
    "source_synchronization": "model.graph.synchronization",
    "branch_partition": "model.graph.partition",
    "access_relations": "model.graph.access_relations",
    "schedule_resolver": "model.graph.resolve",
}
for name in ("actor", "phase", "region", "periodic", "dependency", "state", "hint"):
    MOVES[name + "_projector"] = "model.graph." + name + "_projector"
for path in (ROOT / "backends" / "tilesight_h200").glob("*.py"):
    if path.stem != "__init__":
        MOVES["backends.tilesight_h200." + path.stem] = "model.backends.tilesight." + path.stem
for path in (ROOT / "lowering").glob("*.py"):
    if path.stem not in {"__init__", "contracts"}:
        MOVES["lowering." + path.stem] = "model.lowering." + path.stem

PACKAGES = {"backends.tilesight_h200": "model.backends.tilesight", "lowering": "model.lowering"}
REFERENCES = {**MOVES, **PACKAGES,
    "lowering.contracts": "contracts.work",
    "models": "contracts.core",
    "errors": "contracts.errors",
    "semantic_order": "contracts.relations",
    "vnext_codec": "model.codec",
    "entry": "model.frontend.entry",
    "ir_utils": "model.frontend.ir",
    "tilelang_compat": "model.frontend.compat",
    "source_normalization": "model.frontend.normalization",
    "semantic_extractor": "model.semantics.extract",
    "semantic_callees": "model.semantics.catalog.surfaces",
    "semantic_literals": "model.semantics.literals",
    "call_semantics": "model.semantics.resolution",
}


def canonical(module):
    if not module.startswith(PREFIX):
        return module
    relative = module[len(PREFIX):]
    return PREFIX + REFERENCES.get(relative, relative)


def rewrite(text, module, is_package=False):
    lines = text.splitlines(keepends=True)
    package = PREFIX + module if is_package else (PREFIX + module).rpartition(".")[0]
    nodes = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.ImportFrom) and n.module != "__future__"]
    for node in sorted(nodes, key=lambda n: n.lineno, reverse=True):
        original = "." * node.level + (node.module or "")
        absolute = importlib.util.resolve_name(original, package) if node.level else original
        if not absolute.startswith("tilesight_for_tilelang"):
            continue
        if node.module is None:
            indent = " " * node.col_offset
            replacement = "".join(indent + "import " + canonical(absolute + "." + alias.name) + " as " + (alias.asname or alias.name) + "\n" for alias in node.names)
            lines[node.lineno - 1:node.end_lineno] = [replacement]
        else:
            target = canonical(absolute)
            lines[node.lineno - 1] = re.sub(r"\bfrom\s+" + re.escape(original) + r"\s+import\b", "from " + target + " import", lines[node.lineno - 1], count=1)
    return "".join(lines)


def ensure_packages(path):
    parent = path.parent
    while parent != ROOT:
        parent.mkdir(parents=True, exist_ok=True)
        init = parent / "__init__.py"
        if not init.exists():
            init.write_text('"""Model implementation consuming canonical contracts."""\n', encoding="utf-8")
        parent = parent.parent


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--only", choices=sorted(MOVES))
args = parser.parse_args()
selected = {args.only: MOVES[args.only]} if args.only else MOVES
for old_module, new_module in selected.items():
    old = ROOT / (old_module.replace(".", "/") + ".py")
    new = ROOT / (new_module.replace(".", "/") + ".py")
    if new.exists():
        raise SystemExit(f"refuse overwrite {new}")
    ensure_packages(new)
    text = rewrite(old.read_text(encoding="utf-8"), old_module)
    if old_module in {"lowering.costs", "lowering.direct_access_cost"}:
        # One additional directory level; preserve all three search candidates.
        text = text.replace("Path(__file__).resolve().parents[3]", "Path(__file__).resolve().parents[4]")
        text = text.replace("Path(__file__).resolve().parents[2]", "Path(__file__).resolve().parents[3]")
    new.write_text(text, encoding="utf-8")
    old.write_text('"""Compatibility alias for ' + new_module + '."""\nfrom importlib import import_module\nimport sys\n\nsys.modules[__name__] = import_module("' + PREFIX + new_module + '")\n', encoding="utf-8")

# Preserve old package paths so importing an old child uses its alias file,
# never executes a canonical child a second time under a legacy module name.
for old_module, new_module in ({} if args.only else PACKAGES).items():
    old = ROOT / old_module.replace(".", "/") / "__init__.py"
    new = ROOT / new_module.replace(".", "/") / "__init__.py"
    text = rewrite(old.read_text(encoding="utf-8"), old_module, is_package=True)
    new.write_text(text, encoding="utf-8")
    old.write_text(text, encoding="utf-8")

# Complete canonical imports within earlier model stages as well.
for path in (ROOT / "model").rglob("*.py"):
    relative = path.relative_to(ROOT).with_suffix("").as_posix().replace("/", ".")
    is_package = path.name == "__init__.py"
    module = relative.removesuffix(".__init__") if is_package else relative
    path.write_text(rewrite(path.read_text(encoding="utf-8"), module, is_package), encoding="utf-8")

print(f"moved {len(selected)} model modules and preserved legacy package boundaries")
