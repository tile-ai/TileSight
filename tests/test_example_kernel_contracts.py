"""The four public examples are self-contained and use the source entry."""
from __future__ import annotations

import builtins
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
CASES = {"gemm", "gqa", "sum", "gelu"}


def _load(path):
    spec = importlib.util.spec_from_file_location(f"_example_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exactly_four_public_kernels_and_lazy_imports(monkeypatch):
    assert {p.stem for p in (ROOT / "examples/kernels").glob("*.py")} == CASES
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"tilelang", "tileops", "torch"}:
            raise AssertionError(f"eager dependency import: {name}")
        return real_import(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", guarded_import)
        assert callable(_load(ROOT / "examples/python_api.py").main)
        for case in CASES:
            module = _load(ROOT / "examples/kernels" / f"{case}.py")
            assert callable(module.build_kernel)


def test_configs_bind_factories_and_keep_expected_cases():
    api = _load(ROOT / "examples/python_api.py")
    assert set(api.CASES) == CASES
    used = set()
    for case, (factory_path, schedule_path) in api.CASES.items():
        factory = json.loads((ROOT / "examples/configs" / factory_path).read_text())
        build = _load(ROOT / "examples/kernels" / f"{case}.py").build_kernel
        inspect.signature(build).bind(**factory)
        used.add(factory_path)
        if schedule_path:
            used.add(schedule_path)
            assert json.loads((ROOT / "examples/configs" / schedule_path).read_text())
    assert {p.name for p in (ROOT / "examples/configs").glob("*.json")} == used
    assert (ROOT / "examples/LICENSE.TileOps").is_file()


def test_historical_specimens_are_preserved():
    # Normalized source hashes at 1e12c10; no Git history needed in a source archive.
    expected = {
        "gemm.py": "95aea78209ea996cfe6df5c2a1dad87f0168561885296caf5518ef10fc7bd9d0",
        "softcap_attention.py": "ae23419ccfdd09050ca6663d5bc64ecab74465798cec6ee103a422b922d435d9",
        "elementwise_reduction.py": "0b35caf0a3fa595584957bb455f833718b80320c3c3ace7ca55bb97120202037",
    }
    for name, digest in expected.items():
        text = (ROOT / "tests/fixtures/source_examples/kernels" / name).read_text(encoding="utf-8")
        assert hashlib.sha256(text.strip().encode()).hexdigest() == digest


@pytest.mark.skipif(os.environ.get("TILESIGHT_TEST_EXAMPLE_MODELS") != "1",
                    reason="opt-in real TileLang and official TileSight model validation")
@pytest.mark.parametrize("case,expected_us", [
    ("gemm", 2671.755831318539), ("gqa", 502.6986365502127),
    ("sum", 36.6214095238095), ("gelu", 71.2313904761905),
])
def test_example_public_entry_and_reports(case, expected_us, tmp_path, monkeypatch):
    from tilelang.jit import JITImpl
    api = _load(ROOT / "examples/python_api.py")
    original_import = builtins.__import__
    real_get_tir = JITImpl.get_tir
    tirs = []

    def no_tileops(name, *args, **kwargs):
        if name == "tileops" or name.startswith("tileops."):
            raise AssertionError("examples must not import external TileOps")
        return original_import(name, *args, **kwargs)

    def no_compile(*args, **kwargs):
        raise AssertionError("source example must not compile CUDA")

    def capture_tir(self, *args, **kwargs):
        prim = real_get_tir(self, *args, **kwargs)
        tirs.append(prim.script())
        return prim

    output = tmp_path / case
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", no_tileops)
        patch.setattr(JITImpl, "compile", no_compile)
        patch.setattr(JITImpl, "get_tir", capture_tir)
        patch.setattr(sys, "argv", ["python_api.py", case, "--output-dir", str(output)])
        assert api.main() == 0
    payload = json.loads((output / "model.json").read_text())
    assert payload["status"] == "complete"
    actual_us = payload["results"]["kernel_body_latency"]["seconds"] * 1e6
    assert actual_us == pytest.approx(expected_us, rel=1e-9, abs=1e-8)
    assert tirs
    (output / "kernel.tir.txt").write_text(tirs[-1], encoding="utf-8")
    print(case, "TIR SHA256", hashlib.sha256(tirs[-1].encode()).hexdigest())
    assert (output / "report.html").stat().st_size > 1000
    assert list((output / "tables").glob("*.csv"))
