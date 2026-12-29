"""Measured per-GPU latency spec in the arch (tilesight/arch/measured_latency.py, set_to_microbench())."""

import pytest

import tilesight as sight
from tilesight.arch.a100 import A100
from tilesight.arch.a100_40g import A100_40G
from tilesight.arch.b200 import B200
from tilesight.arch.b6000 import B6000
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.arch.mi210 import MI210
from tilesight.arch.measured_latency import LOAD_PROTOCOLS
from tilesight import examples as ex
from tilesight.program.analysis import UnsupportedError
from tilesight.program.builder import tiles
from tilesight.program.generic_oracle import ArchView
from tilesight.program.latency_model import (
    B6000_CPASYNC_LATENCY, B6000_TMA_LATENCY, H200_SXM_LATENCY, AsyncLatencyModel, latency_profile,
)

MEASURED = (H200_SXM, B200, B6000, A100, A100_40G, MI210)
OPTS = sight.Options(cache="fast", ii_mode="resource_ii")


def _gemm(**kw):
    args = dict(m=2048, n=2048, k=1024, block_m=128, block_n=128, block_k=64, stages=3, dtype="fp16")
    args.update(kw)
    return ex.gemm_program(**args)


@pytest.mark.parametrize("cls", MEASURED)
def test_every_measured_arch_carries_a_complete_spec(cls):
    arch = cls().set_to_microbench()
    spec = arch.latency_spec
    assert spec["kernel_launch_s"] > 0 and spec["launch_wave_s"] >= 0
    assert spec["default_protocol"] in spec["protocols"]
    assert set(spec["protocols"]) <= set(LOAD_PROTOCOLS)
    for fields in spec["protocols"].values():
        AsyncLatencyModel(**fields)
    assert spec["launch_table"] and spec["measured_on"]


def test_spec_does_not_change_the_arch_digest_and_matches_the_constants():
    arch = H200_SXM().set_to_microbench()
    digest = ArchView.digest_of(arch)
    del arch.latency_spec
    assert ArchView.digest_of(arch) == digest
    assert latency_profile(H200_SXM().set_to_microbench()) == H200_SXM_LATENCY
    assert latency_profile(B6000().set_to_microbench(), "cp_async_bar") == B6000_CPASYNC_LATENCY
    assert latency_profile("h200") == H200_SXM_LATENCY


def test_launch_cost_defaults_to_the_arch_value():
    assert "launch_wave_s" not in sight.Options().canonical() and "cta_dispatch_s" not in sight.Options().canonical()
    measured = H200_SXM().set_to_microbench()
    assert measured.kernel_launch_s == pytest.approx(1.920e-6)
    assert H200_SXM().kernel_launch_s == pytest.approx(2.0e-6)          # not measured: the 2 us default
    res = sight.analyze(_gemm(), measured, options=OPTS)
    assert res.launches["main"].launch_overhead_s == pytest.approx(measured.kernel_launch_s)
    fixed = sight.analyze(_gemm(), measured, options=sight.Options(cache="fast", ii_mode="resource_ii", kernel_launch_s=2e-6))
    assert fixed.launches["main"].launch_overhead_s == pytest.approx(2e-6)


def test_arch_latency_mode_equals_the_explicit_profile_and_per_wave_is_explicit():
    arch = H200_SXM().set_to_microbench()
    explicit = sight.analyze(_gemm(), arch, options=OPTS, context=sight.Context(latency_model=H200_SXM_LATENCY))
    resolved = sight.analyze(_gemm(), arch, options=OPTS, context=sight.Context(latency_model="arch"))
    assert resolved.launches["main"].total_s == pytest.approx(explicit.launches["main"].total_s)
    wave = arch.latency_spec["launch_wave_s"]
    per_wave = sight.analyze(_gemm(), arch, options=sight.Options(cache="fast", ii_mode="resource_ii", launch_wave_s=wave))
    lw = per_wave.launches["main"]
    assert lw.launch_overhead_s == pytest.approx(arch.kernel_launch_s + max(lw.waves - 1, 0) * wave)


def test_declared_load_protocol_selects_the_profile():
    arch = B6000().set_to_microbench()
    ctx = sight.Context(latency_model="arch")
    default = sight.analyze(_gemm(), arch, options=OPTS, context=ctx)
    tma = sight.analyze(_gemm(load_protocol="tma_mbarrier"), arch, options=OPTS, context=ctx)
    by_hand = sight.analyze(_gemm(load_protocol="tma_mbarrier"), arch, options=OPTS,
                         context=sight.Context(latency_model=B6000_TMA_LATENCY))
    assert dict(default.diagnostics.provenance)["context"]["latency_model"]["source"] == B6000_CPASYNC_LATENCY.source
    assert tma.launches["main"].total_s == pytest.approx(by_hand.launches["main"].total_s)
    with pytest.raises(UnsupportedError):
        sight.analyze(_gemm(load_protocol="tma_mbarrier"), MI210().set_to_microbench(), options=OPTS, context=ctx)


def test_cta_dispatch_interval_is_a_lower_bound_on_the_body():
    arch = H200_SXM().set_to_microbench()
    base = sight.analyze(_gemm(), arch, options=OPTS).launches["main"]
    slow = sight.analyze(_gemm(), arch, options=sight.Options(cache="fast", ii_mode="resource_ii", cta_dispatch_s=1e-6))
    assert slow.launches["main"].kernel_body_s == pytest.approx(max(base.kernel_body_s, base.physical_ctas * 1e-6))


def test_every_entry_point_uses_the_arch_launch_cost():
    from tilesight.arch.measured_latency import launch_cost_s
    from tilesight.arch.h200_sxm import H200_SXM
    measured = H200_SXM().set_to_microbench()
    assert launch_cost_s(measured) == measured.kernel_launch_s == 1.920e-6
    assert launch_cost_s(measured, 0.0) == 0.0                 # an explicit value wins (body-only parity)
    assert launch_cost_s(H200_SXM()) == 2.0e-6                 # unmeasured arch: 2 us
    from tilesight.core.native_executor import NativeModelOptions
    assert NativeModelOptions().kernel_launch_s is None


def test_dispatched_ctas_count_cluster_ctas_and_persistent_slots():
    arch = H200_SXM().set_to_microbench()
    clustered = sight.analyze(_gemm(cluster=(2, 1, 1)), arch, options=OPTS).launches["main"]
    assert clustered.physical_ctas == 2 * (2048 // 128) ** 2
    kb = sight.KernelBuilder("main", grid={"i": 64}, threads=128, cluster=(2, 1, 1),
                          scheduler=sight.Persistent(tuple(((4 * c, 4 * c + 4),) for c in range(16))))
    X = kb.tensor("X", (64 * 128, 64), "fp32")
    x = kb.fragment("x", (128, 64), "fp32")
    kb.copy(X[tiles("i"), :], x, name="load_X")
    persistent = sight.analyze(kb.program(), arch, options=OPTS).launches["main"]
    assert persistent.physical_ctas == 16 * 2                         # cta_count x cluster size, not 64 tiles


def test_a_cluster_work_unit_has_the_shares_of_its_sms():
    arch = H200_SXM().set_to_microbench()
    context = sight.Context(latency_model=H200_SXM_LATENCY)
    single, pair = (sight.analyze(_gemm(dtype="bf16", cluster=cluster), arch, options=sight.Options(cache="fast"),
                               context=context) for cluster in ((1, 1, 1), (2, 1, 1)))
    assert pair.launches["main"].slots * 2 == single.launches["main"].slots == arch.sm_count
    one, two = (dict(r.ops["main/k/mma"].cost_groups[0].service_s) for r in (single, pair))
    assert all(two[resource] == pytest.approx(one[resource] / 2) for resource in ("tensor", "lsu", "issue"))
    one, two = (dict(r.ops["main/k/load_A"].cost_groups[0].service_s) for r in (single, pair))
    assert all(two[resource] == pytest.approx(one[resource] / 2) for resource in ("tma", "smem", "l1_5"))
    # the latency model sees each CTA's half of the tile
    group = pair.ops["main/k/load_A"].cost_groups[0]
    provenance = dict(group.provenance)
    clock = dict(ArchView.from_arch(arch, context).clocks_hz)["sm"]
    cycles = H200_SXM_LATENCY.load_cycles(provenance["executed_bytes"] / 2, provenance["latency_model_miss_fraction"])
    assert group.completion_latency_s == pytest.approx(max(max(dict(group.service_s).values()), cycles / clock))


def test_a_load_served_by_l1_5_alone_has_the_hit_latency():
    from tilesight.program.generic_oracle import dram_miss_fraction
    from tilesight.program.traffic import Traffic
    assert dram_miss_fraction(Traffic(payload_read_bytes=4096, l1_5_read_request_bytes=4096)) == 0.0
    assert dram_miss_fraction(Traffic(payload_read_bytes=4096, ddr_read_bytes=4096)) == 1.0      # no cache model
    assert dram_miss_fraction(Traffic(payload_read_bytes=4096, l2_read_request_bytes=4096,
                                      ddr_read_bytes=1024)) == pytest.approx(0.25)
