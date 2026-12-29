"""CPU-only distributed accounting checks. No experiment files or CUDA devices required."""
from dataclasses import replace

import pytest

from tilesight.arch.h200_sxm import H200_SXM
from tilesight.distributed import (
    B200_NVLINK, H200_NVLINK, Transfer, Ulysses,
    nvlink_payload, predict_fused,
)
from tilesight.power import Activity, PowerModel, predict
from tilesight import examples
from tilesight.program import Context, Options
from tilesight.program.latency_model import H200_SXM_LATENCY


@pytest.mark.parametrize("op,tx,rx", [
    ("multicast", 1, 8), ("reduce_load", 8, 1), ("reduce_broadcast", 9, 9),
    ("store", 7, 7), ("add", 7, 7),
])
def test_payload_8ranks(op, tx, rx):
    traffic = nvlink_payload(op, 8192, 8)
    assert (traffic.tx, traffic.rx) == (tx * 1024, rx * 1024)


def test_uniform_store_vs_add():
    store = Transfer(B200_NVLINK, "store", 8 << 20, 8)
    add = replace(store, primitive="add")
    assert add.payload == store.payload
    assert add.link_s > store.link_s
    assert add.endpoint_j == pytest.approx((7 << 20) * B200_NVLINK.add_pj * 1e-12)
    assert add.source_bytes == 0
    assert store.source_bytes == store.size
    assert add.memory_events()["mem_read_byte"] == add.size
    assert add.memory_events(0.)["mem_read_byte"] == 0
    assert "tma_dram_byte" not in add.memory_events()
    assert add.l2_bytes == add.size
    with pytest.raises(ValueError):
        replace(store, size=3)
    with pytest.raises(ValueError):
        replace(store, primitive="unknown")


@pytest.mark.parametrize("profile", [H200_NVLINK, B200_NVLINK])
def test_multicast_sm_curve(profile):
    curve = profile.multicast_curve
    for sms, rate in curve:
        assert profile.multicast_gbs(sms, 2) == pytest.approx(rate)
    # Same injection load: 4x the ranks needs a quarter of the SMs.
    assert profile.multicast_gbs(4, 8) == pytest.approx(profile.multicast_gbs(16, 2))
    assert profile.multicast_gbs(2, 2) == pytest.approx(curve[0][1] / 2)
    mid = profile.multicast_gbs(24, 2)
    assert mid == pytest.approx((dict(curve)[16] + dict(curve)[32]) / 2)
    assert profile.multicast_gbs(profile.sms, 8) == curve[-1][1] < profile.link_gbs
    full = Transfer(profile, "multicast", 8 << 20, 8)
    assert full.link_s == pytest.approx((8 << 20) / (profile.link_gbs * 1e9))
    few = replace(full, sms=4)
    assert few.link_s == pytest.approx((8 << 20) / (profile.multicast_gbs(4, 8) * 1e9))
    assert few.link_s > replace(full, sms=16).link_s > full.link_s
    assert replace(profile, multicast_curve=()).multicast_gbs(4, 8) == profile.link_gbs
    for bad in (0, profile.sms + 1):
        with pytest.raises(ValueError):
            replace(full, sms=bad)
    with pytest.raises(ValueError):
        Transfer(profile, "store", 8 << 20, 8, sms=4)
    with pytest.raises(ValueError):
        replace(profile, multicast_curve=((8, 400.), (4, 300.)))


@pytest.mark.parametrize("gpu", ["h200_sxm", "b200_feed"])
def test_endpoint_energy_only_charges_board(gpu):
    model = PowerModel.load(gpu)
    a = Activity(0.001, 1e9, 100, (("tensor_bf16_flop", 1.e11),), gap_s=0.00025)
    p = model.power(a, 1e9)
    q = model.power(replace(a, endpoint_j=0.025), 1e9)
    assert q.endpoint_w == pytest.approx(20.)
    assert q.total_w == pytest.approx(p.total_w + 20.)
    assert q.terms()["endpoint"] == q.endpoint_w
    assert q.die_estimate_w == p.die_estimate_w
    assert q.mem_total_w == p.mem_total_w
    assert "endpoint_w" not in p.to_dict()
    assert "endpoint_j" not in a.to_dict()
    capped = model.solve(lambda f: replace(a, sm_clock_hz=f, endpoint_j=2.))
    assert capped.limited_by == "f_min"
    with pytest.raises(ValueError):
        model.power(replace(a, endpoint_j=-1.), 1e9)


def test_fused_memory_replaces_output_once():
    shape = dict(m=1024, n=2048, k=512)
    program = examples.gemm_program(**shape, block_m=128, block_n=256,
                                    block_k=64, stages=4, dtype="bf16")
    arch, kw = H200_SXM().set_to_microbench(), dict(context=Context(latency_model=H200_SXM_LATENCY),
                                                    options=Options(cache="fast", ii_mode="resource_ii"))
    sparse = predict(program, arch, **kw)
    p = predict(program, arch, full_grid=True, **kw)
    assert sparse.kernel_body_s == pytest.approx(p.kernel_body_s, rel=1e-3)
    assert len(sparse.grid) < len(p.grid)
    with pytest.raises(ValueError, match="full_grid"):
        sparse.duration_at(sparse.f_eff_hz)
    a = p.activity
    assert p.duration_at(p.f_eff_hz) == pytest.approx(p.kernel_body_s)
    assert p.duration_at(p.grid[-1][0] * 2) == pytest.approx(p.grid[-1][1])
    add = Transfer(H200_NVLINK, "add", 2 * shape["m"] * shape["n"], 8)
    rs = predict_fused(p, add, waves=1, comm_sms=0, replaces_output=True)
    assert rs.resources.hbm_write_bytes == a.count("mem_write_byte")
    assert rs.resources.hbm_read_bytes == a.count("mem_read_byte") + add.size
    assert rs.solution.activity.count("store_byte") == add.size
    assert rs.pipeline_s == pytest.approx(rs.compute_s + add.link_s)
    assert rs.total_s >= rs.resources.hbm_s
    mc = Transfer(H200_NVLINK, "multicast", 2 * shape["m"] * shape["k"], 8)
    ag = predict_fused(p, mc, waves=3, comm_sms=8, replaces_output=False)
    assert ag.resources.hbm_write_bytes == a.count("mem_write_byte") + mc.size
    assert ag.resources.hbm_read_bytes == a.count("mem_read_byte") + mc.size // 8
    assert ag.resources.l2_bytes == rs.resources.l2_bytes + mc.size * 9 // 8
    assert a.active_sms < ag.solution.activity.active_sms <= a.active_sms + 8
    assert a.count("store_byte") == add.size
    slow = replace(mc, sms=8).link_s
    assert slow > mc.link_s
    assert ag.pipeline_s == pytest.approx(ag.compute_s / 3 + max(ag.compute_s, slow) * 2 / 3 + slow / 3)
    with pytest.raises(ValueError):
        predict_fused(p, replace(mc, sms=16), waves=3, comm_sms=8, replaces_output=False)
    with pytest.raises(ValueError):
        predict_fused(p, mc, waves=2, comm_sms=132, replaces_output=False)
    with pytest.raises(ValueError):
        predict_fused(p, add, waves=2, comm_sms=0, replaces_output=False)


@pytest.mark.parametrize("profile,threads", [(H200_NVLINK, 256), (B200_NVLINK, 512)])
def test_ulysses_real_batch(profile, threads):
    workload = Ulysses(batch=2, seq_len=512, heads=128)
    assert workload.rank_bytes == 2 * 512 * 16 * 128 * 2
    assert workload.attention_program(profile.gpu).launches[0].threads == threads
    r = workload.predict(profile)
    assert r.exchange.payload.tx == workload.rank_bytes * 7 // 8
    assert r.attention.activity.count("store_byte") == workload.rank_bytes
    expected = r.attention.kernel_body_s + 4 * (r.exchange.link_s + 2.5e-6) + 13 * 10e-6
    assert r.total_s == pytest.approx(expected)
    assert r.attention.activity.tensor_flops > 0
    assert r.attention.activity.endpoint_j == 0.
    assert workload.compose(r.attention, profile, launch_s=0.).total_s == pytest.approx(
        r.total_s - 13 * r.launch_s)
    with pytest.raises(ValueError):
        Ulysses(1, 512, 64)
    with pytest.raises(ValueError):
        Ulysses(1, 512, 128).compose(r.attention, profile)
