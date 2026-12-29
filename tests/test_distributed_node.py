"""Node: communication attached to a tile program. CPU only, no archived data."""
from dataclasses import replace
import math
import random

import pytest

from tilesight.distributed import (
    AllGather, AllToAll, B200_ROW_MULTICAST_8, Collective, CopyEngine, H200_ROW_MULTICAST_8, Multicast, Node, ReduceScatter,
    RowSchedule, Transfer, Ulysses, local_first, panels, predict_fused, rotated_panels, shortlist, switch_collective,
)
from tilesight.examples.distributed_gemm import tk_ag_gemm, tk_gemm_rs
from tilesight import examples
from tilesight.program import Options
from tilesight.program.contract import ExplicitOrder

FAST = Options(cache="fast", ii_mode="resource_ii")


def gemm(m=4096, n=512, k=1024, bm=128, bn=256, mapper="linear_block_id"):
    return examples.gemm_program(m=m, n=n, k=k, block_m=bm, block_n=bn, block_k=64, stages=3, dtype="bf16", mapper=mapper)


def fa3(**kw):
    return examples.fa3_program(**dict(dict(batch=1, seq_len=4096, head_dim=128, heads=8, kv_heads=8, dtype="bf16", causal=False,
                                            block_m=128, block_n=128, stages=2, tensor_wait_depth=1, pv_via_smem=False), **kw))


def replay(node, program, arrival, compute_s, slots):
    """Event replay of the slots. arrival(coordinates) is the time at which a tile may start."""
    launch = program.launches[0]
    if isinstance(launch.scheduler, str):
        chains = [list(range(s, launch.work_count, slots)) for s in range(min(slots, launch.work_count))]
    else:
        chains = [[i for a, b in p for i in range(a, b)] for p in launch.scheduler.partitions]
    period, coords, ends = compute_s / max(map(len, chains)), launch.instance_coordinates(), []
    for chain in chains:
        t = 0.
        for i in chain:
            t = max(t, arrival(dict(zip(launch.work_axis_names, coords[i])))) + period
        ends.append(t)
    return max(ends)


@pytest.mark.parametrize("gpu,service,c", [("h200", H200_ROW_MULTICAST_8, 8), ("b200", B200_ROW_MULTICAST_8, 4)])
def test_same_result_as_the_explicit_row_schedule(gpu, service, c):
    node, m, k, n = Node(gpu), 4096, 2048, 512
    program, comm, kw = tk_ag_gemm(node, m, k, n, comm_sms=c)
    p = node.predict(program, comm, **kw)
    wide = gpu == "b200"
    bm, per = (256, 2) if wide else (128, 1)
    tiles = m // bm * (n // 256)
    slots = min((node.profile.sms - c) // per, tiles)
    row = RowSchedule.from_tiles(shard_rows=m // 8, reduction=k, columns=n, comm_m=256, comm_k=128, compute_m=bm, compute_n=256, slots=slots,
                                 chunks=3, service=service, sm_per_slot=per, element_bytes=2)
    compute = node.compute(node.place(program, (comm,), sms_per_tile=per), sms_per_tile=per, options=kw["options"], data=kw["data"])
    f = predict_fused(compute, Transfer(node.profile, "multicast", 2 * m * k, 8, node.hop_s), waves=math.ceil(tiles / slots), comm_sms=c,
                      replaces_output=False, row_schedule=row)
    assert p.body_s == pytest.approx(f.solution.activity.duration_s, rel=1e-12)
    assert p.total_s == pytest.approx(p.body_s + 20e-6)
    assert p.fused.solution.activity.active_sms == pytest.approx(f.solution.activity.active_sms)
    assert node.predict(program, comm, compute=compute, **kw).body_s == p.body_s
    assert node.predict(program, comm, compute=compute, clock="max", **kw).clock_hz >= p.clock_hz


def test_same_result_as_the_wave_model_for_remote_add():
    node = Node("h200")
    program, comm, kw = tk_gemm_rs(node, 4096, 1024, 2048)
    p = node.predict(program, comm, **kw)
    compute = node.compute(node.place(program, (comm,), persistent=True), options=kw["options"])
    f = predict_fused(compute, Transfer(node.profile, "add", 2 * 4096 * 2048, 8, node.hop_s), waves=math.ceil(32 * 8 / 132), comm_sms=0, replaces_output=True)
    assert p.body_s == pytest.approx(f.solution.activity.duration_s, rel=1e-12)


def test_random_orders_equal_an_event_replay():
    rng = random.Random(1)
    for ranks in (2, 4, 8):
        node = Node("b200", ranks)
        for wait, engine in (("tile", Multicast(4, (256, 128), calibration="two_gpu")), ("tile", CopyEngine()), ("shard", CopyEngine())):
            order = [(r, c) for r in range(32) for c in range(6)]
            rng.shuffle(order)
            rank = rng.randrange(ranks)
            comm = AllGather("A", engine=engine, wait=wait)
            program = node.place(gemm(n=1536, mapper=ExplicitOrder(tuple(order), "random")), (comm,))
            line, (link,) = node.timeline(program, (comm,), rank=rank)
            shard = 32 // ranks

            def arrival(at):
                owner, row = divmod(at["m"], shard)
                if owner == rank:
                    return 0.
                if isinstance(engine, Multicast):                # 256-row blocks, 8 per row, 12 in flight
                    blocks = shard // 2 * 8
                    return node.hop_s + link.link_s * min(blocks, (row // 2 + 1) * 8 + 11) / blocks
                done = 1. if wait == "shard" else (row + 1) / shard
                return node.hop_s + link.link_s * ((owner - rank) % ranks - 1 + done) / (ranks - 1)
            for compute in (0., link.link_s / 4, link.link_s, 5 * link.link_s):
                want = max(replay(node, program, arrival, compute, 148), line.comm_end_s)
                assert line.duration(compute) == pytest.approx(want), (ranks, wait, engine)


def test_waiting_for_more_data_is_never_faster():
    node, program = Node("h200"), fa3()
    launch = node.place(program, ())
    compute = 5e-5                                         # shorter than the transfers
    t = {}
    for wait in ("step", "shard", "all"):
        comms = [AllGather(x, axis="kv", wait=wait) for x in ("K", "V")]
        line, transfers = node.timeline(launch, comms)
        assert [x.size for x in transfers] == [4096 * 128 * 8 * 2] * 2            # 8 heads
        assert line.comm_end_s == pytest.approx(node.hop_s + 2 * transfers[0].link_s)        # one link for both
        t[wait] = line.duration(compute)
    assert compute < t["step"] <= t["shard"] <= t["all"] == pytest.approx(line.comm_end_s + compute)


def test_streamed_attention_and_causal_tiles():
    node = Node("h200")
    comms = [AllGather(x, axis="kv", wait="step") for x in ("K", "V")]
    p = node.predict(fa3(), comms, options=FAST)
    assert p.body_s >= max(p.compute_s, p.timeline.comm_end_s)
    assert p.fused.solution.activity.endpoint_j == pytest.approx(sum(t.endpoint_j for t in p.transfers))
    causal = node.place(fa3(causal=True), ())
    line, _ = node.timeline(causal, comms)
    assert line.length > line.waves                       # work in loop iterations, because the tiles differ
    assert line.duration(1e-9) == pytest.approx(line.comm_end_s, rel=1e-3)


def test_input_and_output_communication_in_one_kernel():
    node = Node("b200")
    program = gemm(mapper=local_first(32, 2, 8, group=12))
    ag, rs = AllGather("A", engine=Multicast(8, (256, 128))), ReduceScatter("C")
    one, both = node.predict(program, ag, options=FAST), node.predict(program, (ag, rs), options=FAST)
    assert [t.primitive for t in both.transfers] == ["multicast", "add"]
    assert both.body_s >= one.body_s
    assert both.body_s >= sum(t.link_s for t in both.transfers[1:]) + both.timeline.comm_end_s - node.hop_s
    assert both.fused.solution.activity.count("store_byte") == one.fused.solution.activity.count("store_byte")


def test_sequence_matches_ulysses_and_standalone_collectives():
    node, u = Node("h200"), Ulysses(1, 4096, 128)
    attention = u.predict_attention("h200")
    a2a = Collective("all_to_all", u.rank_bytes)
    s = node.sequence(a2a, a2a, a2a, attention, a2a)
    assert s.total_s == pytest.approx(u.compose(attention, node.profile).total_s)
    assert node.sequence(Collective("all_reduce", 1 << 26)).total_s == pytest.approx(switch_collective(node.profile, "all_reduce", 1 << 26))
    with pytest.raises(ValueError):
        node.sequence()


def test_tuning_with_a_shared_node():
    node, rows = Node("h200"), []
    for i, (c, bn) in enumerate((c, bn) for c in (2, 8, 32) for bn in (128, 256)):
        program, comm, kw = tk_ag_gemm(node, 2048, 1024, 512, comm_sms=c, block_n=bn)
        rows.append(node.predict(program, comm, **kw).candidate(i, (128, bn, 64), 4))
    best = min(rows, key=lambda r: r.fused_s)
    assert best.index in shortlist(rows, 2)


def test_orders():
    for order in (local_first(16, 3, 4, group=5, rank=2), rotated_panels(16, 3, 4, group=5, rank=2)):
        assert sorted(order.order) == [(r, c) for r in range(16) for c in range(3)]
    assert {r // 4 for r, _ in local_first(16, 3, 4, group=5, rank=2).order[:12]} == {2}
    assert rotated_panels(16, 3, 4, group=16, rank=3).order == tuple(panels(16, 3, 16))
    with pytest.raises(ValueError):
        local_first(15, 3, 4, group=5)


def test_unsupported_descriptions_fail():
    node, program = Node("b200"), gemm()
    mc = Multicast(8, (256, 128))
    bad = [
        (AllGather("X"), "exactly one load"), (AllGather("C"), "exactly one load"), (ReduceScatter("A"), "exactly one store"),
        (AllGather("A", dim=2), "outside"), (AllGather("A", engine=replace(mc, tile=(256,))), "one size per tensor"),
        (AllGather("A", engine=replace(mc, tile=(384, 128))), "whole number"), (AllGather("A", engine=replace(mc, tile=(128, 128))), "no multicast calibration"),
        (AllGather("A", engine=replace(mc, window=2)), "no multicast calibration"), (AllGather("A", wait="step"), "loop"),
        (AllGather("A", engine=replace(mc, calibration=H200_ROW_MULTICAST_8)), "does not match"), ((), "no communication"),
        ((ReduceScatter("C"), ReduceScatter("C")), "one output"), (AllGather("A", engine=replace(mc, sms=147)), "no SM is left"),
    ]
    for comm, text in bad:
        with pytest.raises(ValueError, match=text):
            node.predict(program, comm, options=FAST, sms_per_tile=2 if text == "no SM is left" else 1)
    with pytest.raises(ValueError, match="name the axis"):
        node.timeline(fa3(), [AllGather("K")])
    with pytest.raises(ValueError, match="multicast calibration"):
        Node("b200", 2).predict(program, AllGather("A", engine=mc), options=FAST)
    with pytest.raises(ValueError, match="do not split"):
        Node("b200", 3).predict(program, AllGather("A"), options=FAST)
    with pytest.raises(ValueError):
        AllToAll("A", engine=mc)
    with pytest.raises(ValueError):
        Node("a100")
