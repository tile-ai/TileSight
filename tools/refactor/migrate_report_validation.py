"""Emit reviewable M4 patches separating structural and strict report validation."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "7df87e51"
PREFIX = "src/tilesight_for_tilelang/"


def original(path):
    return subprocess.check_output(
        ["git", "show", BASELINE + ":" + PREFIX + path], cwd=ROOT
    ).decode("utf-8")


def source_range(source, start, end):
    return "\n".join(source.splitlines()[start - 1:end])


def source_node(source, node):
    return source_range(source, node.lineno, node.end_lineno)


def files():
    facade = original("public_contracts.py")
    legacy = facade.replace("from .contracts", "from tilesight_for_tilelang.contracts")
    source = original("model/validation/profile.py")
    tree = ast.parse(source)
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    function = functions["_validate_payload"]
    body = function.body
    assert len(body) == 28 and isinstance(body[15], ast.If) and isinstance(body[16], ast.If)
    prelude = source_range(source, body[11].lineno, body[13].end_lineno)
    envelope = (
        "def _validate_envelope(payload: dict[str, Any]) -> dict[str, Mapping[str, Any]]:\n"
        + source_range(source, body[0].lineno, body[10].end_lineno)
        + '\n    return {item["stage"]: item for item in stages}\n'
    )
    semantic_if = body[15]
    readiness_if = body[16]
    assert isinstance(semantic_if.body[-1], ast.Try) and isinstance(readiness_if.body[-1], ast.Try)
    semantic_shape = (
        "def _require_semantic_shape(\n"
        "    semantic_plan: Any, by_name: Mapping[str, Mapping[str, Any]]\n"
        ") -> bool:\n"
        + source_range(source, semantic_if.lineno, semantic_if.body[0].end_lineno)
        + "\n        return True\n    return False\n"
    )
    readiness_shape = (
        "def _require_readiness_shape(\n"
        "    semantic_analysis: Any, readiness: Any,\n"
        "    by_name: Mapping[str, Mapping[str, Any]],\n"
        ") -> bool:\n"
        + source_range(source, readiness_if.lineno, readiness_if.body[0].end_lineno)
        + "\n        return True\n    return False\n"
    )
    tail = (
        "def _validate_payload_tail(\n"
        "    payload: dict[str, Any], by_name: Mapping[str, Mapping[str, Any]]\n"
        ") -> dict[str, Any]:\n"
        + source_range(source, body[17].lineno, body[-1].end_lineno) + "\n"
    )
    structure = (
        "def _validate_payload_structure(payload: dict[str, Any]) -> dict[str, Any]:\n"
        "    by_name = _validate_envelope(payload)\n" + prelude
        + "\n    _require_semantic_shape(semantic_plan, by_name)\n"
        "    _require_readiness_shape(semantic_analysis, readiness, by_name)\n"
        "    return _validate_payload_tail(payload, by_name)\n"
    )
    strict = (
        "def _validate_payload(payload: dict[str, Any]) -> dict[str, Any]:\n"
        "    by_name = _validate_envelope(payload)\n" + prelude
        + "\n    if _require_semantic_shape(semantic_plan, by_name):\n"
        + source_node(source, semantic_if.body[-1])
        + "\n    if _require_readiness_shape(semantic_analysis, readiness, by_name):\n"
        + source_node(source, readiness_if.body[-1])
        + "\n    return _validate_payload_tail(payload, by_name)\n"
    )
    pure_prefix = source_range(source, 1, function.lineno - 1)
    pure_prefix = pure_prefix.replace(
        '"""Strict validation for the v0.3 public report/CLI artifact."""',
        '"""Structural report validation without embedded model-artifact decoding."""',
    ).replace(
        "import tilesight_for_tilelang.public_contracts as public_contracts",
        "from . import legacy as public_contracts",
    ).replace("from tilesight_for_tilelang.public_contracts import (", "from .legacy import (")
    structural_entry = source_node(source, functions["require_valid_report_payload"]).replace(
        "require_valid_report_payload", "require_structural_report_payload"
    ).replace("_validate_payload(payload)", "_validate_payload_structure(payload)")
    structural_entry = structural_entry.replace(
        "    payload = _canonicalize(value)",
        '    """Validate report fields and shapes; do not decode embedded model artifacts."""\n'
        "    payload = _canonicalize(value)",
    )
    structural_report = source_node(source, functions["require_valid_report"]).replace(
        "require_valid_report", "require_structural_report"
    )
    standalone_names = [
        "require_valid_model_performance_report_payload",
        "require_valid_numeric_request_result_payload",
        "require_valid_numeric_request_result",
    ]
    pure = pure_prefix.rstrip() + "\n\n\n" + "\n\n".join([
        envelope, semantic_shape, readiness_shape, tail, structure,
        structural_entry, structural_report,
        *(source_node(source, functions[name]) for name in standalone_names),
    ]) + "\n\n\n__all__ = " + repr([
        "require_structural_report_payload", "require_structural_report", *standalone_names,
    ]) + "\n"
    strict_names = {"_validate_payload", "require_valid_report_payload", "require_valid_report"}
    forwarded = [name for name in functions if name not in strict_names]
    forwarded += ["_STAGE_STATUSES", "_OVERALL_STATUSES", "_REGISTERED", "_validate_envelope", "_require_semantic_shape", "_require_readiness_shape", "_validate_payload_tail"]
    strict_imports = source_range(source, 1, 30).replace(
        "import tilesight_for_tilelang.public_contracts as public_contracts",
        "from tilesight_for_tilelang.contracts.results import legacy as public_contracts",
    ).replace(
        "from tilesight_for_tilelang.public_contracts import (",
        "from tilesight_for_tilelang.contracts.results.legacy import (",
    )
    strict_module = strict_imports + "\n" + "\n".join(
        "from tilesight_for_tilelang.contracts.results.validation import " + name
        for name in forwarded
    ) + "\n\n\n" + strict + "\n\n" + "\n\n\n".join(
        source_node(source, functions[name])
        for name in ("require_valid_report_payload", "require_valid_report")
    ) + "\n\n\n" + source_node(source, tree.body[-1]) + "\n"
    result = {
        "contracts/results/legacy.py": legacy,
        "contracts/results/validation.py": pure,
        "model/validation/profile.py": strict_module,
        "public_contracts.py": (
            '"""Compatibility alias for the canonical legacy result namespace."""\n'
            "from importlib import import_module\nimport sys\n\n"
            'sys.modules[__name__] = import_module("tilesight_for_tilelang.contracts.results.legacy")\n'
        ),
    }
    for path, text in result.items():
        ast.parse(text, filename=path)
    return result


def patches():
    for path, text in files().items():
        target = (ROOT / PREFIX / path).as_posix()
        if path in {"model/validation/profile.py", "public_contracts.py"}:
            yield f"*** Begin Patch\n*** Delete File: {target}\n*** End Patch\n"
        lines = text.splitlines()
        for offset in range(0, len(lines), 180):
            if offset == 0:
                header = f"*** Begin Patch\n*** Add File: {target}\n"
                tail = "\n*** End Patch\n"
            else:
                header = f"*** Begin Patch\n*** Update File: {target}\n@@\n" + "\n".join(" " + line for line in lines[offset-3:offset]) + "\n"
                tail = "\n*** End of File\n*** End Patch\n"
            yield header + "\n".join("+" + line for line in lines[offset:offset+180]) + tail


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int)
    args = parser.parse_args()
    chunks = list(patches())
    print(json.dumps({"chunks": len(chunks), "files": list(files())}) if args.part is None else chunks[args.part], end="\n" if args.part is None else "")


if __name__ == "__main__":
    main()
