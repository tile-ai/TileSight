"""§9.1: the ``fast`` GEMM cache problem is the same source as the general GEMM helper."""

import pytest

from tilesight.arch.h100_sxm import H100_SXM
from tilesight import program as sight
from tilesight.core.cache import SamplingConfig, gemm_cache_problem, model_cache
from tilesight import examples as ex
from tilesight.program.cache_binding import cache_problem_for

ARCH = H100_SXM()


def _strip_names(canonical):
    for access in canonical["accesses"]:
        access["name"] = "_"
    return canonical


def test_fast_gemm_cache_problem_matches_general_gemm_helper():
    block_m, block_n, block_k = 128, 128, 64
    m, n, k = 4 * block_m, ARCH.sm_count * block_n, 8 * block_k  # grid_n == sm_count -> row-major waves
    unit = float(block_m * block_k * 2)
    budget = None  # full observation: sampling phase is hashed from access names
    program = ex.gemm_program(m=m, n=n, k=k, block_m=block_m, block_n=block_n, block_k=block_k)
    options = sight.Options(cache="fast", cache_sample_budget=budget, cache_reuse_unit_bytes=unit)
    launch = program.launches[0]
    ours = cache_problem_for(launch, ARCH, options, slots=ARCH.sm_count, sm_count=ARCH.sm_count)
    reference = gemm_cache_problem(
        m, n, k, block_m, block_n, block_k,
        l2_capacity_bytes=ARCH.l2_capacity, sm_count=ARCH.sm_count,
        mem_levels={"in1": [1, 0, 0, 2], "in2": [1, 0, 0, 2], "out1": [1, 0, 0, 2]},
        row_panel=n // block_n, column_panel=1,
        l1_5_group_size=ARCH.l1_5_group_size, l1_5_capacity_per_group=ARCH.l1_5_capacity_per_group,
        reuse_unit_bytes=unit, reduction_mode="stable_shadow_cohort", representative_k=0,
        sampling=SamplingConfig(seed=0, sample_budget=budget),
    )
    ours_canonical = _strip_names(ours.canonical())
    reference_canonical = _strip_names(reference.canonical())
    # Traversals differ in spelling (row-major vs. degenerate panel) but visit the same order.
    ours_canonical.pop("traversal")
    reference_canonical.pop("traversal")
    assert ours_canonical == reference_canonical
    assert ours.reuse_digest != reference.reuse_digest  # names differ; nothing else does

    ours_result = model_cache(ours)
    reference_result = model_cache(reference)
    for mine, theirs in (("load_A", "A"), ("load_B", "B"), ("store_C", "C")):
        a = ours_result.by_name(mine)
        b = reference_result.by_name(theirs)
        assert a.request_count == b.request_count
        assert a.l1_5_hit_rate == b.l1_5_hit_rate
        assert a.l2_served_rate == b.l2_served_rate
        assert a.ddr_miss_rate == b.ddr_miss_rate
        assert a.traffic == b.traffic
    assert ours_result.histogram.exact is False  # stable shadow: representative K only

    # And analyze() prices exactly that CacheResult: per-execution = per-request average.
    result = sight.analyze(program, ARCH, options=options)
    report = result.cache[0]
    assert report.problem_digest == ours.digest
    for mine, theirs in (("load_A", "A"), ("load_B", "B")):
        access = [x for x in report.per_access if x.op_path == "main/k/" + mine][0]
        b = reference_result.by_name(theirs)
        assert access.traffic_per_request.ddr_read_bytes == pytest.approx(b.traffic.ddr_read_bytes / b.request_count)
        assert access.l2_served_rate == pytest.approx(b.l2_served_rate)
        op = result.ops["main/k/" + mine]
        # loads execute grid x K times; the representative-K model represents grid requests
        assert op.count == b.request_count * (k // block_k)
        assert op.traffic_total.ddr_read_bytes == pytest.approx(b.traffic.ddr_read_bytes * (k // block_k))
    store = result.ops["main/k/store_C"]
    c = reference_result.by_name("C")
    assert store.count == c.request_count
    assert store.traffic_total.ddr_write_bytes == pytest.approx(c.traffic.ddr_write_bytes)
