"""Multi-die L2 in the reduction-axis cache model: arch.l2_dies / l2_slot_dies,
CacheProblem.l2_dies / l2_slot_dies."""

import pytest

import tilesight as sight
from tilesight.arch.b200 import B200
from tilesight.core.cache import CacheLevelConfig, CacheProblem, PanelTraversal, TileGrid
from tilesight.core.errors import ModelingValidationError
from tilesight import examples as ex

OPTS = sight.Options(cache="fast", ii_mode="resource_ii", cache_sample_budget=None)


def _dram(arch, m=8192, n=8192, k=8192):
    program = ex.gemm_program(m=m, n=n, k=k, block_m=128, block_n=256, block_k=64, stages=3, dtype="fp16")
    res = sight.analyze(program, arch, options=OPTS)
    return list(res.launches.values())[0].traffic_total.ddr_read_bytes


def test_b200_default_is_dual_die_and_single_l2_opt_out():
    a = B200().set_to_microbench()
    assert a.l2_dies == 2 and len(a.l2_slot_dies[148]) == 148 and len(a.l2_slot_dies[74]) == 74
    assert _dram(a) == pytest.approx(_dram(B200().set_to_microbench().set_dual_die_l2()), rel=1e-12)
    one = B200().set_to_microbench().set_single_l2()
    assert one.l2_dies == 1 and one.l2_slot_dies is None


def test_explicit_one_die_is_identical_to_single_l2():
    base = _dram(B200().set_to_microbench().set_single_l2())
    a = B200().set_to_microbench().set_single_l2()
    a.l2_dies = 1
    assert _dram(a) == pytest.approx(base, rel=1e-12)


def test_two_dies_read_more_when_the_working_set_needs_the_whole_l2():
    one = _dram(B200().set_to_microbench().set_single_l2())
    two = B200().set_to_microbench().set_single_l2()
    two.l2_dies = 2
    assert _dram(two) > 1.2 * one
    # a problem that fits one die's L2 is unchanged (compulsory reads only)
    small_one = _dram(B200().set_to_microbench().set_single_l2(), 2048, 2048, 2048)
    assert _dram(two, 2048, 2048, 2048) == pytest.approx(small_one, rel=0.02)


def test_set_dual_die_l2_reads_more_than_single_l2():
    assert _dram(B200().set_to_microbench()) > _dram(B200().set_to_microbench().set_single_l2())


def test_problem_validation_and_digest():
    grid = TileGrid((4, 4), axes=("m", "n"))
    l2 = CacheLevelConfig("l2", 1 << 20, 4096, 8, 128)
    base = CacheProblem(grid=grid, accesses=(), traversal=PanelTraversal(row_panel=2, sm_count=4), l2=l2)
    dies = CacheProblem(grid=grid, accesses=(), traversal=PanelTraversal(row_panel=2, sm_count=4), l2=l2, l2_dies=2,
                        l2_slot_dies=(0, 1, 0, 1))
    assert "l2_dies" not in base.canonical() and dies.canonical()["l2_dies"] == 2
    assert base.digest != dies.digest
    with pytest.raises(ModelingValidationError):
        CacheProblem(grid=grid, accesses=(), traversal=PanelTraversal(row_panel=2, sm_count=4), l2=l2, l2_dies=2,
                     l2_slot_dies=(0, 2, 0, 1))
    with pytest.raises(ModelingValidationError):
        CacheProblem(grid=grid, accesses=(), traversal=PanelTraversal(row_panel=2, sm_count=4), l2=l2, l2_dies=0)


def test_kernel_overheads():
    """B200.set_kernel_overheads: fixed + per-wave cycles at the SM clock, on
    by default."""
    assert B200().kernel_fixed_cycles > 0 and B200().kernel_wave_cycles > 0
    program = ex.gemm_program(m=1024, n=1024, k=1024, block_m=128, block_n=256, block_k=64, stages=3, dtype="fp16")
    off = B200().set_to_microbench().set_kernel_overheads(0.0, 0.0)
    base = list(sight.analyze(program, off, options=OPTS).launches.values())[0]
    arch = B200().set_to_microbench().set_kernel_overheads(fixed_cycles=1000.0, wave_cycles=0.0)
    more = list(sight.analyze(program, arch, options=OPTS).launches.values())[0]
    assert more.kernel_body_s == pytest.approx(base.kernel_body_s + 1000.0 / arch.max_freq, rel=1e-9)
