"""Opt-in explicit L1.5 group per SM slot (arch.l1_5_slot_groups, CacheProblem.l1_5_slot_groups)."""

import pytest

import tilesight as sight
from tilesight.arch.h200_sxm import H200_SXM
from tilesight import examples as ex

OPTS = sight.Options(cache="fast", ii_mode="resource_ii")


def _loads(arch):
    res = sight.analyze(ex.gemm_program(m=2048, n=2048, k=512, block_m=128, block_n=128, block_k=64, stages=3,
                                     dtype="bf16"), arch, options=OPTS)
    ops = [res.ops["main/k/load_A"].traffic_total, res.ops["main/k/load_B"].traffic_total]
    return res, sum(t.l1_5_read_request_bytes for t in ops), sum(t.l2_read_request_bytes for t in ops)


def test_consecutive_slot_groups_reproduce_the_default_grouping():
    _, l15, l2 = _loads(H200_SXM().set_to_microbench())
    a = H200_SXM().set_to_microbench()
    a.l1_5_slot_groups = tuple(min(s // 8, 16) for s in range(a.sm_count))
    same, l15_s, l2_s = _loads(a)
    assert l15_s == pytest.approx(l15)
    assert l2_s == pytest.approx(l2)


def test_one_group_per_sm_removes_l1_5_merging_and_wrong_length_is_ignored():
    a = H200_SXM().set_to_microbench()
    a.l1_5_slot_groups = tuple(range(a.sm_count))        # every SM alone: no cross-CTA L1.5 reuse
    _, l15, l2 = _loads(a)
    assert l2 == pytest.approx(l15, rel=1e-6)
    b = H200_SXM().set_to_microbench()
    b.l1_5_slot_groups = (0, 1, 2)                         # not one entry per SM: default grouping
    _, _, l2_b = _loads(b)
    _, _, l2_d = _loads(H200_SXM().set_to_microbench())
    assert l2_b == pytest.approx(l2_d)
