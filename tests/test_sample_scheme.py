"""Cache sampling schemes (cache.ir.SamplingConfig.scheme, Options.cache_sample_scheme):
the default "systematic" scheme is unchanged, "jittered" / "random" spread the recorded requests over the
processing order instead of one fixed residue, and bad names are rejected."""

import numpy as np
import pytest

import tilesight as sight
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.core.cache import SamplingConfig
from tilesight.core.cache.legacy_volume import _is_sampled, _sampling_plan
from tilesight.core.errors import ModelingValidationError
from tilesight.program import CutlassSm90, analyze
from tilesight import examples as ex
from tilesight.program.contract import ContractError


def _gemm(m=2048, n=14336, k=2048):
    mapper = CutlassSm90(cluster_m=1, cluster_n=2, max_swizzle_size=1, raster_order="along_m")
    return ex.gemm_program(m=m, n=n, k=k, block_m=128, block_n=256, block_k=64, stages=4, dtype="bf16", mapper=mapper,
                           tensor_wait_depth=1)


def _dram(program, budget, scheme="systematic", seed=0):
    opts = sight.Options(cache="fast", ii_mode="resource_ii", cache_sample_budget=budget, cache_sample_scheme=scheme,
                      cache_seed=seed)
    return list(analyze(program, H200_SXM(), options=opts).launches.values())[0].traffic_total.ddr_read_bytes


def test_default_scheme_is_unchanged():
    assert SamplingConfig().canonical() == {"seed": 0, "sample_budget": None}
    assert SamplingConfig(sample_budget=64, scheme="systematic").canonical() == {"seed": 0, "sample_budget": 64}
    assert SamplingConfig(sample_budget=64, scheme="jittered").canonical()["scheme"] == "jittered"
    assert "cache_sample_scheme" not in sight.Options().canonical()
    assert sight.Options(cache_sample_scheme="random").canonical()["cache_sample_scheme"] == "random"
    program = _gemm()
    assert _dram(program, 256) == _dram(program, 256, "systematic")


def test_bad_scheme_names_are_rejected():
    with pytest.raises(ModelingValidationError):
        SamplingConfig(sample_budget=8, scheme="stratified")
    with pytest.raises(ContractError):
        sight.Options(cache_sample_scheme="stratified")


class _Access:   # the fields _sampling_plan reads
    def __init__(self, name, repetitions=1):
        self.name, self.repetitions = name, repetitions


class _Grid:
    def __init__(self, tiles):
        self.total_tiles = tiles


class _Problem:
    def __init__(self, tiles, budget, scheme, seed=3):
        self.grid = _Grid(tiles)
        self.sampling = SamplingConfig(seed=seed, sample_budget=budget, scheme=scheme)


def test_plans_spread_the_samples_over_the_waves():
    # one access, 10 waves of 132 requests, a budget of 10: the period is one wave
    accesses = (_Access("load_A"),)
    plans = {s: _sampling_plan(_Problem(1320, 10, s), accesses)["load_A"] for s in ("systematic", "jittered", "random")}
    positions = {s: [i % 132 for i in range(1320) if _is_sampled(p, i)] for s, p in plans.items()}
    # systematic: the same in-wave position every wave; jittered: one per wave at varying positions; random: 10 draws
    assert len(set(positions["systematic"])) == 1 and len(positions["systematic"]) == 10
    assert len(positions["jittered"]) == 10 and len(set(positions["jittered"])) >= 8
    assert len(positions["random"]) == 10
    for s, p in plans.items():
        assert p[3] == len(positions[s]) and p[2] == pytest.approx(1320 / p[3])
    # deterministic per seed, different between seeds
    again = _sampling_plan(_Problem(1320, 10, "jittered"), accesses)["load_A"]
    other = _sampling_plan(_Problem(1320, 10, "jittered", seed=4), accesses)["load_A"]
    assert np.array_equal(again[1], plans["jittered"][1]) and not np.array_equal(other[1], plans["jittered"][1])


def test_scattered_schemes_are_closer_to_the_full_count():
    program = _gemm()
    full = _dram(program, None)
    err = {s: np.mean([abs(_dram(program, 256, s, seed) / full - 1) for seed in range(12)])
           for s in ("systematic", "jittered", "random")}
    assert err["jittered"] < err["systematic"] and err["random"] < err["systematic"]
    for s in ("jittered", "random"):
        assert _dram(program, None, s) == full   # no budget: every request, whatever the scheme
