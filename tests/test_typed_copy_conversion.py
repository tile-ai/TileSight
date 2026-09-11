"""Typed copies keep one access owner and one numeric-conversion count."""

import json
import os
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from tilesight_for_tilelang.lowering.contracts import WorkDomainOwnership
from tilesight_for_tilelang.lowering.transfer_contracts import (
    CopyConversion,
    copy_conversion,
)
from tilesight_for_tilelang.lowering.work import TileLangSemanticInterpreter


def copy_work(
    src="float32",
    dst="float16",
    src_shape=(64, 128),
    dst_shape=(64, 128),
    destination_scope="fragment",
    transport=None,
):
    accesses = {
        "read": NS(
            id="read",
            buffer_id="a",
            access_kind="read",
            region_shape=src_shape,
            requested_transport=transport,
        ),
        "write": NS(
            id="write",
            buffer_id="b",
            access_kind="write",
            region_shape=dst_shape,
            requested_transport=transport,
        ),
    }
    facts = NS(
        accesses=accesses,
        domains={},
        buffers={
            "a": NS(id="a", shape=src_shape, dtype=src, scope="fragment"),
            "b": NS(id="b", shape=dst_shape, dtype=dst, scope=destination_scope),
        },
    )
    op = NS(
        id="copy",
        kind="copy",
        access_ids=("read", "write"),
        domain_id=None,
        primitive_payload=None,
        value_root_ids=(),
        region_id="op",
    )
    return TileLangSemanticInterpreter()._transfer(op, facts, {}), facts, op


@pytest.mark.parametrize("scope", ["fragment", "shared", "global"])
def test_conversion_preserves_accesses_and_zero_semantic_flops(scope):
    work, _, _ = copy_work(destination_scope=scope)
    assert work.compute.status == work.access.status == "complete"
    conversion = copy_conversion(work.work.attrs)
    assert conversion == CopyConversion(
        "float32", "float16", 8192, 1, ("read", "write")
    )
    assert work.work.kind == "transfer" and work.work.flops == 0
    assert work.access.value.read_bytes == 32768
    assert work.access.value.write_bytes == 16384
    assert copy_conversion(json.loads(json.dumps(dict(work.work.attrs)))) == conversion


@pytest.mark.parametrize("src,dst", [("float16", "float16"), ("half", "float16")])
def test_same_storage_type_has_no_conversion(src, dst):
    work, _, _ = copy_work(src, dst)
    assert work.compute.status == "complete"
    assert copy_conversion(work.work.attrs) is None


def test_equal_element_domains_need_not_have_equal_rank():
    work, _, _ = copy_work(src_shape=(8192,), dst_shape=(64, 128))
    assert work.compute.status == "complete"
    assert copy_conversion(work.work.attrs).logical_elements == 8192


@pytest.mark.parametrize("shape", [(64, 64), ("unknown", 128)])
def test_unproved_equal_domains_do_not_borrow_peer_size(shape):
    work, _, _ = copy_work(src_shape=shape)
    assert work.compute.status != "complete"
    assert work.access.status == "complete"  # old access witness remains separate


def test_explicit_tma_cannot_silently_convert():
    work, _, _ = copy_work(transport="tma")
    assert work.compute.status == "unsupported"


def test_unknown_memory_semantics_do_not_imply_numeric_conversion():
    _, facts, op = copy_work()
    op.kind = "memory"
    work = TileLangSemanticInterpreter()._transfer(op, facts, {})
    assert work.compute.status == "unsupported"


def test_storage_dtype_is_not_rewritten_to_issue_proxy(official):
    from tilesight_for_tilelang.backends.tilesight_h200.operation_costs import (
        _bind_operation,
    )

    work, _, _ = copy_work(dst="int8")
    arch = official.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    evidence, op = _bind_operation(work, official, arch)
    assert evidence.status == "complete"
    assert op.result.storage_dtype.name == "int8"
    assert op.operands[0].storage_dtype.name == "fp32"
    assert evidence.bindings[0].dtype == "int32"
    assert any(e.role == "copy.issue" for e in evidence.dtype_normalizations)


@pytest.mark.parametrize("extent", [0, 1, 3, 64])
def test_execution_count_has_exactly_one_owner(extent):
    work, facts, op = copy_work()
    facts.semantic = NS(
        regions=(
            NS(id="loop", parent_id=None, loop_axis_id="k"),
            NS(id="op", parent_id="loop", loop_axis_id=None),
        )
    )
    facts.axes = {"k": NS(id="k", extent=extent, kind="serial", binding_tag=None)}
    counted = TileLangSemanticInterpreter()._with_execution_count(
        work,
        op,
        facts,
        WorkDomainOwnership(()),
        {},
    )
    conversion = copy_conversion(counted.work.attrs)
    assert conversion.logical_elements == 8192 * extent
    assert conversion.base_elements == 8192
    assert conversion.execution_multiplier == extent
    assert counted.access.value.read_bytes == conversion.logical_elements * 4
    assert counted.access.value.write_bytes == conversion.logical_elements * 2
    assert dict(counted.work.attrs).get("tl.work.official_repetitions", 1) == 1
    if extent > 0:
        from tilesight_for_tilelang.lowering.contracts import WorkAxisOwnership

        lifted = WorkDomainOwnership(
            (
                WorkAxisOwnership(
                    "k",
                    {"kind": "whole_axis"},
                    extent,
                    "periodic_iteration",
                    ("k",),
                ),
            )
        )
        assert (
            TileLangSemanticInterpreter()._with_execution_count(
                work,
                op,
                facts,
                lifted,
                {},
            )
            == work
        )


@pytest.fixture(scope="module")
def official():
    if not os.environ.get("TILESIGHT_SOURCE_ROOT"):
        pytest.skip("requires pinned official TileSight checkout")
    from tilesight_for_tilelang.backends.tilesight_h200.capabilities import (
        load_official_tilesight,
    )

    return load_official_tilesight()


def test_official_cuda_binding_is_explicitly_a_generic_proxy(official):
    from tilesight_for_tilelang.backends.tilesight_h200.operation_costs import (
        _bind_operation,
    )

    work, _, _ = copy_work()
    arch = official.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    evidence, op = _bind_operation(work, official, arch)
    assert evidence.status == "complete"
    (binding,) = evidence.bindings
    assert binding.count == binding.issue_equivalent_flops == 8192
    assert binding.semantic_flops == 0
    assert binding.engine == "cuda"
    assert binding.dtype == "fp16"
    assert binding.per_sm_service_s > 0
    assert dict(binding.provenance)["dedicated_conversion_calibration"] is False
    assert dict(binding.provenance)["issue_dtype_policy"] == "destination_dtype"
    assert "proxy" in evidence.reason
    assert op is not None


def test_zero_conversion_has_no_empty_official_resource(official):
    from tilesight_for_tilelang.backends.tilesight_h200.operation_costs import (
        _bind_operation,
    )

    work, _, _ = copy_work(src_shape=(0,), dst_shape=(0,))
    arch = official.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    evidence, op = _bind_operation(work, official, arch)
    assert evidence.status == "not_applicable" and op is None


def test_duplicate_repetition_is_rejected(official):
    from tilesight_for_tilelang.backends.tilesight_h200.operation_costs import (
        _bind_operation,
    )

    work, _, _ = copy_work()
    changed = replace(
        work.work, attrs={**dict(work.work.attrs), "tl.work.official_repetitions": 3}
    )
    work = replace(work, compute=replace(work.compute, value=changed))
    arch = official.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    evidence, op = _bind_operation(work, official, arch)
    assert evidence.status == "unsupported" and op is None


def test_conversion_phase_does_not_claim_dedicated_calibration_confidence(official):
    from tilesight_for_tilelang.backends.tilesight_h200.operation_costs import (
        _phase_timing,
    )
    from tilesight_for_tilelang.source_work import SourceWorkPhase

    work, _, _ = copy_work()
    phase = SourceWorkPhase("phase.copy", (work.operation_id,), (work,))
    arch = official.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    evidence, timing = _phase_timing(phase, official, arch)
    assert evidence.status == "complete" and evidence.confidence == "low"
    assert timing is not None
