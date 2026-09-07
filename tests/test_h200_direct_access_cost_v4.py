from __future__ import annotations

import json
from dataclasses import replace
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import pytest

from tilesight_for_tilelang.lowering.direct_access_cost import (
    DirectAccessPhaseBinding,
    H200DirectAccessCostProvider,
    default_direct_store_v4_pack_path,
    direct_store_v4_domain_issues,
    load_direct_store_v4_pack,
    phase_binding_from_projections,
)
from tilesight_for_tilelang.lowering.transfer_contracts import (
    AccessStreamProjectionSet,
    ExactAccessStreamFact,
)
from tools.fit_h200_transfer_spatial_v4 import predict_spatial_v4_body_s

ROOT = Path(__file__).resolve().parents[1]
_DIGEST = "a" * 64


def _stream(stimulus):
    return ExactAccessStreamFact(
        direction="write",
        total_logical_bytes=stimulus["total_logical_bytes_per_cta"],
        participating_threads=stimulus["participating_threads"],
        semantic_access_bytes=stimulus["semantic_access_bytes"],
        total_access_count=stimulus["total_access_count"],
        max_accesses_per_thread=stimulus["max_accesses_per_thread"],
        coalescing_policy="ideal_contiguous",
        source_access_ids=("access:store",),
    )


def _provider(stimulus):
    physical_bytes = ceil(stimulus["total_logical_bytes_per_cta"] / 128) * 128
    binding = DirectAccessPhaseBinding(
        phase_id="phase:store",
        stream=_stream(stimulus),
        physical_bytes_per_cta=physical_bytes,
        memory_demand_digest=_DIGEST,
        memory_hierarchy_evidence_digests=("b" * 64,),
        shared_memory_evidence_digests=(),
        memory_capacity_digest="c" * 64,
    )
    return H200DirectAccessCostProvider(
        pack=load_direct_store_v4_pack(default_direct_store_v4_pack_path()),
        bindings=(binding,),
        total_work_units=stimulus["grid_ctas"],
        block_threads=stimulus["block_threads"],
        configured_residency=stimulus["requested_resident_ctas_per_sm"],
    )


def _context(kind, *, work_units, residency):
    slots = min(132, work_units)
    return SimpleNamespace(
        wave_kind=kind,
        physical_sm_count=132,
        logical_slot_count=132,
        active_physical_sms=slots,
        active_logical_slots=slots,
        resident_work_units_per_slot=residency,
        work_units=work_units,
    )


def _formal_body(provider):
    grid = provider.total_work_units
    capacity = 132 * provider.configured_residency
    full_waves, tail = divmod(grid, capacity)

    def group(work_units, residency, kind):
        resolved = provider.resolve(
            "phase:store",
            _context(kind, work_units=work_units, residency=residency),
        )
        assert resolved is not None
        local = resolved.contribution.local_completion.latency_s
        service = resolved.contribution.resource_services[0]
        return (
            local
            if service.completion_relation == "deferred"
            else max(local, service.service_time_s * residency)
        )

    if full_waves:
        total = full_waves * group(capacity, provider.configured_residency, "full")
        if tail:
            slots = min(132, tail)
            tail_residency = min(
                provider.configured_residency,
                ceil(tail / slots),
            )
            total += group(
                tail,
                tail_residency,
                "underfilled" if slots < 132 else "tail",
            )
        return total
    slots = min(132, tail)
    residency = min(provider.configured_residency, ceil(tail / slots))
    return group(tail, residency, "underfilled")


def test_formal_wave_decomposition_reproduces_every_frozen_v4_holdout_case():
    inventory = json.loads(
        (ROOT / "docs/manifests/h200-transfer-spatial-v4-holdout.json").read_text(
            encoding="utf-8"
        )
    )
    pack = load_direct_store_v4_pack(default_direct_store_v4_pack_path())
    for case in inventory["cases"]:
        stimulus = case["stimulus"]
        expected = predict_spatial_v4_body_s(stimulus, pack)["predicted_body_s"]
        assert _formal_body(_provider(stimulus)) == pytest.approx(
            expected, rel=1e-12, abs=1e-18
        )


def test_guarded_alternatives_must_have_identical_exact_write_workloads():
    stimulus = json.loads(
        (ROOT / "docs/manifests/h200-transfer-spatial-v4-holdout.json").read_text(
            encoding="utf-8"
        )
    )["cases"][0]["stimulus"]
    stream = _stream(stimulus)
    projection = AccessStreamProjectionSet(
        schema_version="tl.access-stream/v1",
        owner_operation_id="operation:a",
        execution_domain_threads=128,
        execution_domain_evidence_ids=("axis:thread",),
        streams=(stream,),
        evidence_ids=("axis:thread", "access:store"),
    )
    alternative = replace(projection, owner_operation_id="operation:b")
    binding = phase_binding_from_projections(
        phase_id="phase:store",
        alternatives=(projection, alternative),
        physical_bytes_per_cta=stream.total_logical_bytes,
        memory_demand_digest=_DIGEST,
        memory_hierarchy_evidence_digests=("b" * 64,),
        shared_memory_evidence_digests=(),
        memory_capacity_digest="c" * 64,
    )
    assert binding.stream == stream
    different = replace(
        alternative,
        streams=(
            replace(
                stream,
                total_logical_bytes=stream.total_logical_bytes * 2,
                total_access_count=stream.total_access_count * 2,
                max_accesses_per_thread=stream.max_accesses_per_thread * 2,
            ),
        ),
    )
    with pytest.raises(ValueError, match="unequal workloads"):
        phase_binding_from_projections(
            phase_id="phase:store",
            alternatives=(projection, different),
            physical_bytes_per_cta=stream.total_logical_bytes,
            memory_demand_digest=_DIGEST,
            memory_hierarchy_evidence_digests=("b" * 64,),
            shared_memory_evidence_digests=(),
            memory_capacity_digest="c" * 64,
        )


def test_explicit_direct_store_binding_fails_closed_outside_pack_domain():
    stimulus = json.loads(
        (ROOT / "docs/manifests/h200-transfer-spatial-v4-holdout.json").read_text(
            encoding="utf-8"
        )
    )["cases"][0]["stimulus"]
    provider = replace(_provider(stimulus), block_threads=64)
    with pytest.raises(ValueError, match="block_threads_outside_calibration_validity"):
        provider.resolve(
            "phase:store",
            _context("underfilled", work_units=131, residency=1),
        )


def test_frozen_p3_domain_coverage_is_explicit_not_silently_extrapolated():
    inventory = json.loads(
        (ROOT / "docs/manifests/h200-transfer-p3_replacement.json").read_text(
            encoding="utf-8"
        )
    )
    pack = load_direct_store_v4_pack(default_direct_store_v4_pack_path())
    supported = 0
    rejected = 0
    for case in inventory["cases"]:
        stimulus = case["stimulus"]
        issues = direct_store_v4_domain_issues(
            pack=pack,
            stream=_stream(stimulus),
            block_threads=stimulus["block_threads"],
            configured_residency=stimulus["requested_resident_ctas_per_sm"],
        )
        supported += not issues
        rejected += bool(issues)
    assert (supported, rejected) == (144, 60)


def test_finite_acceptance_keeps_memory_service_deferred_from_phase_completion():
    stimulus = json.loads(
        (ROOT / "docs/manifests/h200-transfer-spatial-v4-holdout.json").read_text(
            encoding="utf-8"
        )
    )["cases"][0]["stimulus"]
    small = {
        **stimulus,
        "max_accesses_per_thread": 2,
        "total_access_count": stimulus["participating_threads"] * 2,
        "total_logical_bytes_per_cta": (
            stimulus["participating_threads"]
            * 2
            * stimulus["semantic_access_bytes"]
        ),
    }
    provider = _provider(small)
    resolution = provider.resolve(
        "phase:store",
        _context("underfilled", work_units=small["grid_ctas"], residency=1),
    )
    assert resolution is not None
    assert resolution.completion_policy == (
        "local_completion_with_deferred_resource_service"
    )
    assert (
        resolution.contribution.resource_services[0].completion_relation == "deferred"
    )
    assert _formal_body(provider) == pytest.approx(
        resolution.total_local_completion_s
    )
