"""Native lowering may mutate input; its separate source evidence must not."""
import importlib
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("tilelang") is None,
                                reason="requires real CPU TileLang")


@pytest.mark.parametrize("late_failure", [False, True])
def test_compiler_input_mutation_cannot_modify_source_evidence(monkeypatch, late_failure):
    from tilelang import tvm
    import tilelang
    from tests.test_device_execution_context import simple_prim
    from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir
    prim = simple_prim()
    source = tvm.IRModule({"main": prim}).with_attr("source_module_marker", "preserved")
    before_module, before_prim = tvm.ir.save_json(source), tvm.ir.save_json(prim)
    lower = importlib.import_module("tilelang.engine.lower")
    official = lower.lower_to_host_device_ir
    seen = []

    def modify_working_module(working, *args, **kwargs):
        assert working.same_as(source)
        assert tvm.ir.save_json(working) == before_module
        assert str(working.attrs["source_module_marker"]) == "preserved"
        key, func = next(iter(working.functions.items()))
        assert func.same_as(prim)
        working.update_func(key, func.with_attr("working_copy_test", 1))
        seen.append(working)
        return official(working, *args, **kwargs)

    monkeypatch.setattr(lower, "lower_to_host_device_ir", modify_working_module)
    if late_failure:
        @tvm.tirx.transform.prim_func_pass(opt_level=0, name="tl.LowerTileOp")
        def fail_after_middle(func, mod, ctx):
            raise RuntimeError("deliberate late failure after input mutation")
        monkeypatch.setattr(tilelang.transform, "LowerTileOp", lambda: fail_after_middle)
    result = capture_kernel_ir(prim, ir_module=source,
                               target={"kind": "cuda", "arch": "sm_90a"})
    result.verify()
    assert len(seen) == 1
    assert tvm.ir.save_json(source) != before_module
    assert tvm.ir.save_json(prim) == before_prim
    assert not result.source_module.same_as(source)
    assert not result.source_prim_func.same_as(prim)
    assert result.source_prim_func.same_as(next(iter(result.source_module.functions.values())))
    assert tvm.ir.save_json(result.source_module) == before_module
    assert dict(result.artifacts)["source"] == before_module
    assert bool(result.lowering_failure_json) == late_failure
    from dataclasses import replace
    with pytest.raises(ValueError, match="CAPTURE_OBJECT_MISMATCH"):
        replace(result, source_module=source).verify()


def test_native_layout_input_is_not_reconstructed_for_lowering():
    from pathlib import Path
    import json
    from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir

    root = Path(__file__).resolve().parents[1] / "examples"
    spec = importlib.util.spec_from_file_location("_layout_capture_gemm", root / "kernels/gemm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    builder = module.build_kernel(**json.loads((root / "configs/gemm-h200-8192-shape.json").read_text()))
    prim = builder.get_tir(**json.loads((root / "configs/gemm-h200-8192-schedule.json").read_text()))
    result = capture_kernel_ir(prim, builder=builder, target={"kind": "cuda", "arch": "sm_90a"})
    result.verify()
    assert result.lowering_failure_json is None
    assert result.device_module is not None
