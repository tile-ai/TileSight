"""Opt-in loaded load latency (MVA, ``program/loaded_latency.py``): network solvers and the two-pass use."""

import math
from dataclasses import replace

import pytest

from tilesight.arch.h200_sxm import H200_SXM
from tilesight import program as sight
from tilesight import examples as ex
from tilesight.examples.elementwise_add import elementwise_add_program
from tilesight.examples.reductions import reduce_sum_program
from tilesight.program.loaded_latency import (
    _delta_per_sm, amva_shared, analyze_loaded, loaded_latency_model, mva_exact, mva_inputs, steady_only_launches,
)

OPTS = sight.Options(cache="fast", ii_mode="resource_ii")
ARCH_LAT = sight.Context(latency_model="arch")
# (shared, own, Z): GEMM-like (B6000 128x128x64 tile, SM-port and compute bound) and a DRAM-heavy mix
NETWORKS = [
    ({"l2": 6.89, "dram": 25.72}, {"sm": 549.1, "compute": 1941.9}, 844.96),
    ({"l2": 120.0, "dram": 400.0}, {"sm": 550.0, "compute": 300.0}, 850.0),
]


def _arch():
    return H200_SXM().set_to_microbench()


def _body(result):
    return sum(l.kernel_body_s for l in result.launches.values())


def _gemm():
    return ex.gemm_program(m=4096, n=4096, k=1024, block_m=128, block_n=128, block_k=64, stages=3, dtype="bf16",
                           accumulation_dtype="fp32", tensor_wait_depth=1)


@pytest.mark.parametrize("shared,own,Z", NETWORKS)
def test_one_customer_adds_no_waiting(shared, own, Z):
    queues = dict(shared, **own)
    X, R = mva_exact(1, queues, Z)
    assert R == queues and X == pytest.approx(1.0 / (Z + sum(queues.values())))
    X, R = amva_shared(1, 1, shared, own, Z)
    assert R == queues and X == pytest.approx(1.0 / (Z + sum(queues.values())))
    d = {"qs": queues, "Z": Z}
    assert _delta_per_sm("W1", 1, d)[0] == 0.0
    # variant A adds the L2/DRAM service shares even with one load in flight (the double count)
    assert _delta_per_sm("A", 1, d)[0] == pytest.approx(shared["l2"] + shared["dram"])


@pytest.mark.parametrize("shared,own,Z", NETWORKS)
@pytest.mark.parametrize("ng", [2, 3, 4, 8, 16, 32])
def test_amva_one_class_is_close_to_exact_mva(shared, own, Z, ng):
    queues = dict(shared, **own)
    x_exact, r_exact = mva_exact(ng, queues, Z)
    x_amva, r_amva = amva_shared(1, ng, shared, own, Z)
    # Bard-Schweitzer's error is largest at a few customers (here at most ~5 %) and vanishes as Ng grows
    assert x_amva == pytest.approx(x_exact, rel=0.06)
    assert Z + sum(r_amva.values()) == pytest.approx(Z + sum(r_exact.values()), rel=0.06)
    if ng >= 32:
        assert x_amva == pytest.approx(x_exact, rel=0.01)


def test_gemm_loaded_latency_is_close_to_isolated():
    arch, program = _arch(), _gemm()
    base = None
    for variant in ("W", "Wss"):
        res = analyze_loaded(program, arch, options=OPTS, context=ARCH_LAT, variant=variant)
        base = _body(res.isolated)
        assert math.isfinite(res.kernel_body_s) and res.kernel_body_s > 0
        assert res.kernel_body_s == pytest.approx(base, rel=0.05)
        assert res.kernel_body_s == pytest.approx(sum(res.launch_bodies.values()))
        d = res.diagnostics
        assert d["variant"] == variant and d["loop"] == "main/k" and d["ring_stages"] == 3.0
        assert d["delta"] > 0 and d["mult"] == pytest.approx(d["loaded"] / d["iso"])
        lat0, lat = res.isolated_context.latency_model, res.loaded_context.latency_model
        assert lat.load_hit_cycles == pytest.approx(lat0.load_hit_cycles + d["delta"])
        assert lat.load_miss_cycles == pytest.approx(lat0.load_miss_cycles + d["delta"])
        assert replace(lat, load_hit_cycles=lat0.load_hit_cycles, load_miss_cycles=lat0.load_miss_cycles,
                       source=lat0.source) == lat0
        if variant == "W":
            w_body = res.kernel_body_s
            assert res.kernel_body_s == pytest.approx(_body(res.loaded))
    assert res.kernel_body_s <= w_body          # Wss keeps the fill/drain at the isolated latency


def test_steps_match_analyze_loaded():
    arch, program = _arch(), _gemm()
    res = analyze_loaded(program, arch, options=OPTS, variant="Wss")   # default context: latency_model="arch"
    r1 = sight.analyze(program, arch, options=OPTS, context=res.isolated_context)
    lat, d = loaded_latency_model(r1, program, arch, res.isolated_context.latency_model, variant="W")
    assert d["delta"] == res.diagnostics["delta"]
    r2 = sight.analyze(program, arch, options=OPTS, context=replace(res.isolated_context, latency_model=lat))
    assert _body(r2) == _body(res.loaded)
    assert steady_only_launches(r1, r2) == res.launch_bodies


def test_bandwidth_saturated_reduce_is_unchanged_by_wss():
    arch, program = _arch(), reduce_sum_program(rows=16384, hidden=4096)
    res = analyze_loaded(program, arch, options=OPTS, context=ARCH_LAT, variant="Wss")
    assert res.kernel_body_s == pytest.approx(_body(res.isolated), rel=0.01)
    assert res.diagnostics["delta"] > 0          # the waiting is there; it only reaches fill/drain


def test_variants_and_inputs_are_checked():
    arch, program = _arch(), _gemm()
    with pytest.raises(ValueError, match="variant"):
        analyze_loaded(program, arch, options=OPTS, variant="B")
    with pytest.raises(ValueError, match="isolated latency model"):
        analyze_loaded(program, arch, options=OPTS, context=sight.Context())
    add = elementwise_add_program(m=1024, n=4096)
    r = sight.analyze(add, arch, options=OPTS, context=ARCH_LAT)
    with pytest.raises(ValueError, match="no loop region"):
        mva_inputs(r, add, arch, sight.H200_SXM_LATENCY)
