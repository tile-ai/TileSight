"""Mechanical M2 relocation; keep original module aliases and function bodies."""
import ast
import importlib.util
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2] / "src" / "tilesight_for_tilelang"
MOVES = {
    "entry": "model.frontend.entry",
    "ir_utils": "model.frontend.ir",
    "tilelang_compat": "model.frontend.compat",
    "source_normalization": "model.frontend.normalization",
    "_tileops.entry_provider": "model.frontend.tileops",
    "semantic_extractor": "model.semantics.extract",
    "semantic_literals": "model.semantics.literals",
    "semantic_handler_registry": "model.semantics.registry",
}


def rewrite_imports(text, module):
    lines = text.splitlines(keepends=True)
    package = ("tilesight_for_tilelang." + module).rpartition(".")[0]
    for node in sorted(ast.walk(ast.parse(text)), key=lambda n: getattr(n, "lineno", 0), reverse=True):
        if not isinstance(node, ast.ImportFrom) or not node.level:
            continue
        original = "." * node.level + (node.module or "")
        absolute = importlib.util.resolve_name(original, package)
        relative = absolute.removeprefix("tilesight_for_tilelang.")
        if relative in MOVES:
            absolute = "tilesight_for_tilelang." + MOVES[relative]
        lines[node.lineno - 1] = re.sub(r"\bfrom\s+" + re.escape(original) + r"\s+import\b", "from " + absolute + " import", lines[node.lineno - 1], count=1)
    return "".join(lines)


for old_module, new_module in MOVES.items():
    old = ROOT / (old_module.replace(".", "/") + ".py")
    new = ROOT / (new_module.replace(".", "/") + ".py")
    if new.exists():
        raise SystemExit(f"refuse overwrite {new}")
    new.parent.mkdir(parents=True, exist_ok=True)
    init = new.parent / "__init__.py"
    if not init.exists():
        init.write_text('"""Model implementation, consuming canonical contracts."""\n', encoding="utf-8")
    new.write_text(rewrite_imports(old.read_text(encoding="utf-8"), old_module), encoding="utf-8")
    old.write_text('"""Compatibility alias; implementation is maintained in ' + new_module + '."""\nfrom importlib import import_module\nimport sys\n\nsys.modules[__name__] = import_module("tilesight_for_tilelang.' + new_module + '")\n', encoding="utf-8")
