"""Opt-in latency model, consumer-order templates and producer prefetch (dev-latency)."""

import dataclasses

import pytest

import tilesight as sight
from tilesight.arch.h200_sxm import H200_SXM
from tilesight import examples as ex
from tilesight.program.contract import ContractError
from tilesight.program.latency_model import (
    B200_LATENCY, H200_SXM_LATENCY, TENSOR_WAIT_DEPTH, AsyncLatencyModel, latency_profile, tensor_issue,
)
from tilesight.program.spatial import list_schedule, persistent_schedule
from tilesight.program.contract import Persistent, UnitPipeline
from tilesight.program.unit_pipeline import UnitProfile

PREFETCH = UnitPipeline(producer_prefetch=True)

OPTS = sight.Options(cache="fast", ii_mode="periodic_best")
LAT = sight.Context(latency_model=H200_SXM_LATENCY, label="h200_latency")


def _arch():
    return H200_SXM().set_to_microbench()


def _gemm(**kw):
    args = dict(m=512, n=512, k=2048, block_m=128, block_n=256, block_k=64, stages=2, dtype="fp16")
    args.update(kw)
    return ex.gemm_program(**args)


def _body(program, options=OPTS, context=None):
    res = sight.analyze(program, _arch(), options=options, context=context) if context else \
        sight.analyze(program, _arch(), options=options)
    return res, res.launches["main"].kernel_body_s


def test_defaults_do_not_change_canonical_forms():
    assert "latency_model" not in sight.Context().canonical()
    assert "unit_overlap" not in sight.Options().canonical()
    assert LAT.canonical()["latency_model"]["arch"] == "h200"
    assert sight.Options(unit_overlap="producer_prefetch").canonical()["unit_overlap"] == "producer_prefetch"


def test_latency_model_adds_completion_latency_beyond_service():
    base, t0 = _body(_gemm())
    lat, t1 = _body(_gemm(), context=LAT)
    assert t1 > t0
    sources = {op.op_id: dict(op.cost_groups[0].provenance)["latency_extra_source"] for op in lat.ops.values()}
    assert sources["load_A"].startswith("latency_model:h200")
    assert sources["store_C"].startswith("latency_model:h200")
    for op in base.ops.values():
        assert dict(op.cost_groups[0].provenance)["latency_extra_source"] == "default_zero"


def test_explicit_op_latency_takes_precedence_over_model():
    program = _gemm()
    _, with_model = _body(program, context=LAT)
    context = dataclasses.replace(LAT, latency_table=sight.LatencyTable((
        sight.LatencyEntry(arch="*", kind="load", latency=0.0, measured_quantity="extra_latency"),)))
    res, with_table = _body(program, context=context)
    load = dict(res.ops["main/k/load_A"].cost_groups[0].provenance)["latency_extra_source"]
    assert load.startswith("latency_table")
    assert with_table < with_model


def test_tensor_wait_depth_controls_the_wait0_overhead():
    res0, _ = _body(_gemm(tensor_wait_depth=0), context=LAT)
    res1, _ = _body(_gemm(tensor_wait_depth=1), context=LAT)
    extra0 = res0.ops["main/k/mma"].cost_groups[0].provenance
    extra1 = res1.ops["main/k/mma"].cost_groups[0].provenance
    assert dict(extra0)["latency_extra_source"].startswith("latency_model")
    assert dict(extra1)["latency_extra_source"] == "default_zero"
    assert dict(tensor_issue(0)) == {TENSOR_WAIT_DEPTH: 0}
    with pytest.raises(ContractError):
        tensor_issue(-1)


def test_model_validation_and_profiles():
    assert latency_profile("h200") is H200_SXM_LATENCY
    assert latency_profile("b200") is B200_LATENCY
    assert latency_profile("v100") is None          # no measured spec
    with pytest.raises(ContractError):
        AsyncLatencyModel(arch="x", load_hit_cycles=10, load_miss_cycles=5, load_bytes_per_cycle=1)
    with pytest.raises(ContractError):
        AsyncLatencyModel(arch="x", load_hit_cycles=1, load_miss_cycles=2, load_bytes_per_cycle=0)
    m = H200_SXM_LATENCY
    assert m.load_cycles(0, 0.0) == pytest.approx(m.load_hit_cycles + 2 * m.handoff_cycles)
    assert m.load_cycles(112, 1.0) == pytest.approx(m.load_miss_cycles + 1 + 2 * m.handoff_cycles)
    assert m.store_cycles_for(3200) == pytest.approx(m.store_cycles + 100)


def test_fa3_in_order_template_is_slower_than_overlap():
    kw = dict(batch=1, heads=8, seq_len=1024, head_dim=128, dtype="fp16")
    _, overlap = _body(ex.fa3_program(**kw))
    res, in_order = _body(ex.fa3_program(consumer_order="in_order", **kw))
    assert in_order > overlap * 1.2
    notes = " ".join(res.diagnostics.notes)
    assert "gemm_PV" in notes and "gemm_QK" in notes
    with pytest.raises(ValueError):
        ex.fa3_program(consumer_order="sideways", **kw)
    with pytest.raises(ValueError):
        ex.fa3_program(consumer_order="in_order", pv_via_smem=True, **kw)


def test_list_schedule_producer_prefetch_hides_fill_behind_previous_tail():
    groups = ["g"] * 4
    cost = {"g": 10.0}
    plain = list_schedule(groups, cost, slots=2)
    pre = list_schedule(groups, cost, slots=2, pipeline=PREFETCH,
                        profiles={"g": UnitProfile.build(10.0, lead_s=3.0, tail_s=5.0)})
    assert plain.kernel_body_s == pytest.approx(20.0)
    assert pre.kernel_body_s == pytest.approx(17.0)          # the second unit's lead runs under the first one's tail
    capped = list_schedule(groups, cost, slots=2, pipeline=PREFETCH,
                           profiles={"g": UnitProfile.build(10.0, lead_s=3.0, tail_s=1.0)})
    assert capped.kernel_body_s == pytest.approx(19.0)       # the producer is free only for the last time unit
    assert pre.scope.endswith("+unit_pipeline(producer_prefetch, accumulators=1, older_first)")


def test_persistent_schedule_producer_prefetch():
    persistent = Persistent(partitions=(((0, 3),),))
    plain = persistent_schedule(["g"] * 3, {"g": 10.0}, persistent, slots=1)
    pre = persistent_schedule(["g"] * 3, {"g": 10.0}, persistent, slots=1, pipeline=PREFETCH,
                              profiles={"g": UnitProfile.build(10.0, lead_s=2.0, tail_s=4.0)})
    assert plain.kernel_body_s == pytest.approx(30.0)
    assert pre.kernel_body_s == pytest.approx(26.0)


def test_unit_overlap_only_matters_with_several_units_per_slot():
    context = LAT
    one_wave = _gemm(m=1024, n=1024, k=1024)                 # 32 tiles < 132 slots
    many = _gemm(m=4096, n=8192, k=512)                      # 1024 tiles
    prefetch = sight.Options(cache="fast", ii_mode="periodic_best", unit_overlap="producer_prefetch")
    assert _body(one_wave, context=context)[1] == pytest.approx(_body(one_wave, prefetch, context)[1])
    assert _body(many, prefetch, context)[1] < _body(many, context=context)[1]
    with pytest.raises(ContractError):
        sight.Options(unit_overlap="always")


def test_producer_prefetch_does_not_cross_the_tail_barrier():
    groups = ["g"] * 3
    plain = list_schedule(groups, {"g": 10.0}, slots=2, tail_units=1, tail_cost_by_group={"g": 10.0})
    pre = list_schedule(groups, {"g": 10.0}, slots=2, tail_units=1, tail_cost_by_group={"g": 10.0},
                        pipeline=PREFETCH, profiles={"g": UnitProfile.build(10.0, lead_s=3.0, tail_s=5.0)})
    assert plain.kernel_body_s == pytest.approx(20.0)
    assert pre.kernel_body_s == pytest.approx(20.0)
