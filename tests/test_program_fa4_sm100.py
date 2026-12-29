"""FA4 SM100 forward written from flash-attention eaf806d (examples.fa4_sm100)."""

import pytest

from tilesight.arch.b200 import B200
from tilesight import examples as ex
from tilesight import program as sight

ARCH = B200().set_to_microbench()
OPTIONS = sight.Options(cache="fast", ii_mode="periodic_best")


def _trips(program):
    """kv iterations summed over the work units."""
    units = program.launches[0].work_units
    groups = dict(units.groups)
    return sum(run.count * dict(groups[run.group_id].loop_trip_counts)["kv"] for run in units.order)


def test_softmax_is_its_source_phases_with_the_work_of_one_op():
    """Same operations per element as fa4_wasp's online_softmax (minus its every-iteration O rescale)."""
    from tilesight.power import activity_from_result
    shape = dict(batch=1, heads=4, kv_heads=4, seq_len=1024, head_dim=64, kv_stages=10)
    new = ex.fa4_sm100_program(**shape)
    old = ex.fa4_wasp_program(causal=True, q_stages=2, **shape)
    ops = [op.op_id for op in new.launches[0].loop("kv").body.ops]
    for suffix in ("_s0", "_s1"):
        phases = [ops.index(name + suffix) for name in ("tmem_ld_S", "row_max", "exp2_P", "tmem_st_P", "row_sum")]
        assert phases == sorted(phases)
    assert not any(name.startswith(("tmem_ld_O_s", "rescale_O_s", "tmem_st_O_s")) for name in ops)
    a_new = activity_from_result(sight.analyze(new, ARCH, options=OPTIONS), new, event_set="b200")
    a_old = activity_from_result(sight.analyze(old, ARCH, options=OPTIONS), old, event_set="b200")
    assert a_new.count("sfu_op") == pytest.approx(a_old.count("sfu_op"))
    assert a_new.count("tensor_bf16_flop") == pytest.approx(a_old.count("tensor_bf16_flop"))


def test_pack_gqa_iterations_and_forced_rescale():
    """PackGQA: per q head 68 kv iterations at s = 2048 and qh = 4 (MHA tiling: 72); only unpacked tiles carry the
    forced stage-0 rescale."""
    gqa = ex.fa4_sm100_program(heads=32, kv_heads=8, seq_len=2048, head_dim=128)
    mha = ex.fa4_sm100_program(heads=32, kv_heads=32, seq_len=2048, head_dim=128)
    unpacked = ex.fa4_sm100_program(heads=32, kv_heads=8, seq_len=2048, head_dim=128, pack_gqa=False)
    assert _trips(gqa) == 68 * 32 and _trips(mha) == 72 * 32 and _trips(unpacked) == 72 * 32
    assert dict(gqa.launches[0].metadata)["pack_gqa"] and not dict(mha.launches[0].metadata)["pack_gqa"]
    names = lambda p: {op.op_id for op in p.launches[0].ops()}
    assert "rescale_O_forced_s0" in names(mha) and "rescale_O_forced_s0" not in names(gqa)
    assert "rescale_O_forced_s0" not in names(ex.fa4_sm100_program(heads=4, seq_len=1024, forced_rescale=False))
    r = sight.analyze(gqa, ARCH, options=OPTIONS)
    assert r.launches["main"].work_units == 8 * 2048 * 4 // 256
