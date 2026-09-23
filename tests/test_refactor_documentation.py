"""Maintained delivery guides agree with paths and public entry signatures."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
CURRENT = [
    "README.md", "CONTRIBUTING.md", "examples/README.md", "runtime/README.md",
    "tools/README.md", "tools/tileops_cases/README.md", "experiments/README.md",
    "docs/README.md", "docs/manifests/README.md", "docs/validation/current.md",
    *["docs/design/" + name for name in (
        "architecture.md", "data-contracts.md", "semantic-mapping.md",
        "reporting.md", "analysis-paths.md", "runtime-feedback.md",
    )],
]


def test_current_guide_links_resolve():
    for relative in CURRENT:
        path = ROOT / relative
        for target in re.findall(r"\[[^\]]+\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
            if "://" in target or target.startswith("#"):
                continue
            assert (path.parent / target.split("#", 1)[0]).exists(), (relative, target)


def test_python_examples_parse_and_use_real_api_keywords():
    from tilesight_for_tilelang.model.api import profile_source_file, profile_source_primfunc
    from tilesight_for_tilelang.contracts.runtime import RuntimeRequest
    from tilesight_for_tilelang.report import render_report_html, render_report_tables

    functions = {f.__name__: f for f in (profile_source_file, profile_source_primfunc, RuntimeRequest, render_report_html, render_report_tables)}
    for relative in CURRENT:
        text = (ROOT / relative).read_text(encoding="utf-8")
        for example in re.findall(r"```python\n(.*?)```", text, re.DOTALL):
            tree = ast.parse(example)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions:
                    parameters = inspect.signature(functions[node.func.id]).parameters
                    assert all(keyword.arg in parameters for keyword in node.keywords), (relative, node.func.id)


def test_source_cli_documented_flags_match_real_parser():
    from tilesight_for_tilelang.source_cli import _parser

    parser = _parser()
    options = {option for action in parser._actions for option in action.option_strings}
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    cli_section = text.split("### Source CLI options", 1)[1].split("## Runtime", 1)[0]
    documented = set(re.findall(r"`(--[a-z-]+)(?:\s|`)", cli_section))
    assert documented <= options
    assert options - {"-h", "--help"} <= documented


def test_readme_example_input_paths_exist():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    references = set(re.findall(r"examples/(?:kernels|configs)/[a-zA-Z0-9_.-]+", text))
    assert len(references) == 3
    assert all((ROOT / name).is_file() for name in references)
