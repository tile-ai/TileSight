"""The source product has no self-calibration or compiled profile executor."""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import tomllib

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_comparator_does_not_ignore_cost_or_cache_digests():
    from tools.refactor.check_history_cleanup_payloads import compare

    assert compare({"source_dag": {"bundle_digest": "a"}}, {"source_dag": {"bundle_digest": "b"}})[0][1]
    assert not compare({"cost": {"seconds": 1}}, {"cost": {"seconds": 2}})[0][1]
    assert not compare({"cache": {"digest": "a"}}, {"cache": {"digest": "b"}})[0][1]
    assert not compare({"phase": [1]}, {"phase": [1, 2]})[0][1]


def test_public_model_exports_and_console_scripts_are_source_only():
    import tilesight_for_tilelang as package
    from tilesight_for_tilelang import api
    from tilesight_for_tilelang.model import api as model

    for name in ("profile", "profile_primfunc", "profile_tilelang_kernel"):
        assert not hasattr(package, name)
        assert not hasattr(api, name)
    assert package.profile_source_file is model.profile_source_file
    assert package.profile_source_primfunc is model.profile_source_primfunc
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert metadata["project"]["scripts"] == {
        "tilesight-tilelang-source": "tilesight_for_tilelang.source_cli:main"
    }
    assert "data-files" not in metadata["tool"]["setuptools"]
    assert not list((ROOT / "calibration_packs").rglob("*.json"))


@pytest.mark.parametrize("module", [
    "cli", "compiler", "physical_overlay", "calibration_registry",
    "workload_models.builtin", "model.lowering.costs", "model.lowering.direct_access_cost",
    "model.lowering.assembler", "model.result_adapter",
])
def test_retired_executors_are_not_importable(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("tilesight_for_tilelang." + module)


def test_source_catalog_is_closed_and_has_no_artifact_executors():
    from tilesight_for_tilelang.catalog import build_stage_a_catalog, validate_catalog
    from tilesight_for_tilelang.catalog.types import ComponentKind, TileLangSurface
    from tilesight_for_tilelang.catalog.providers import resolve_python_symbol

    registry = build_stage_a_catalog()
    assert validate_catalog(registry).valid
    assert {s.id for s in registry.surfaces()} == {
        "TL.SEM.ASYNC_COPY.V1", "TL.SEM.ATOMICADD.V1", "TL.SEM.COPY.V1",
        "TL.SEM.FILL.V1", "TL.SEM.GEMM.V1", "TL.SEM.REDUCE.V1",
        "TL.SEM.TMA_COPY.V1", "TL.SEM.WGMMA_GEMM.V1",
    }
    assert all(isinstance(s, TileLangSurface) for s in registry.surfaces())
    assert all(c.kind != ComponentKind.PHYSICAL_EXTRACTOR for c in registry.components())
    for component in registry.components():
        assert callable(resolve_python_symbol(component.entrypoint_symbol))
    impact = registry.impact_for_surface("TL.SEM.GEMM.V1")
    assert "SEM.DECODER.GEMM.V1" in impact.component_ids


def test_dispatch_installs_current_callback_and_restores(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    bridge = importlib.import_module("tileops_scan_pytest_plugin")
    from tools.scan.worker import Observer

    class Kernel:
        config = {}
        def __call__(self, *args, **kwargs):
            raise AssertionError("test must stop before GPU execution")
    Kernel.__module__ = "tileops.kernels.fake"

    class Op:
        def get_or_build_kernel(self, name, inputs=(), *, key=None, build=None):
            return build()

    for name, attrs in {
        "tileops.kernels.kernel_base": {"Kernel": Kernel},
        "tileops.ops.op_base": {"Op": Op},
    }.items():
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delenv("TILESIGHT_TILEOPS_SOURCE_ROOT", raising=False)
    monkeypatch.setenv("TILESIGHT_TILEOPS_PROFILE_MODE", "numeric")
    monkeypatch.setenv("TILESIGHT_TILEOPS_ISOLATED_WORKER", "1")
    monkeypatch.delenv("TILESIGHT_TILEOPS_STAGE5", raising=False)
    monkeypatch.setattr(bridge, "_PROFILED_CLASSES", set())
    monkeypatch.setattr(bridge, "_PROFILE_RECORDS", [])
    monkeypatch.setattr(bridge, "_RECORDS", [])
    observer = Observer(tmp_path / "record.json", "test", {})
    received = []
    monkeypatch.setattr(observer, "profile", lambda kernel, **kwargs: received.append((kernel, kwargs)) or {"status": "complete"})
    original_callback = bridge._profile_kernel
    original_call = Kernel.__call__
    try:
        bridge.pytest_configure(SimpleNamespace())
        observer.pytest_configure(SimpleNamespace())
        kernel = Op().get_or_build_kernel("main", build=Kernel)
        with pytest.raises(bridge._KernelBoundaryCaptured):
            kernel(7, output=8)
        assert received == [(kernel, {"numeric": True, "call_args": (7,), "call_kwargs": {"output": 8}})]
        assert bridge._RECORDS[-1]["capture_scope"] == "first_kernel_boundary"
    finally:
        observer.pytest_unconfigure(SimpleNamespace())
        bridge.pytest_unconfigure(SimpleNamespace())
    assert bridge._profile_kernel is original_callback
    assert Kernel.__call__ is original_call
    with pytest.raises(RuntimeError, match="compiled-profile scan path has been removed"):
        original_callback(kernel, numeric=True)
