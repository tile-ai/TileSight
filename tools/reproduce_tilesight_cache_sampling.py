"""Reproduce cache-name sampling sensitivity using only official TileSight APIs.

Consumes a captured CacheProblem, not TileLang, adapter lowering, CUDA or CUPTI.
Python call profiling observes the full model's per-access probabilities without
editing upstream code. These probabilities are modeled values, not measurements.
"""

import argparse
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tilesight-root", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.tilesight_root))
    from tilesight.tilesight_new_api.cache import (
        CacheAccessIR, CacheLevelConfig, CacheProblem, Projection,
        ProgressJitterConfig, ReductionConfig, RowMajorTraversal, SamplingConfig,
        TensorTileRegion, TileGrid, WritePolicy, model_cache,
    )
    from tilesight.tilesight_new_api.cache.legacy_volume import _sampling_plan
    from tilesight.util.sdcm import sdcm

    raw = json.loads(args.capture.read_text())["problem"]
    accesses = []
    for item in raw["accesses"]:
        region = dict(item["region"])
        region["index_map"] = Projection(tuple(region["index_map"]["axes"]))
        region["tile_shape"] = tuple(region["tile_shape"])
        accesses.append(CacheAccessIR(**{
            **item, "region": TensorTileRegion(**region),
            "write_policy": None if item["write_policy"] is None else WritePolicy(**item["write_policy"]),
        }))
    problem = CacheProblem(
        grid=TileGrid(tuple(raw["grid"]["shape"]), axes=tuple(raw["grid"]["axes"])),
        accesses=tuple(accesses), traversal=RowMajorTraversal(**raw["traversal"]),
        l2=CacheLevelConfig(**raw["l2"]), l1_5=CacheLevelConfig(**raw["l1_5"]),
        l1_5_group_size=raw["l1_5_group_size"], inner_iterations=raw["inner_iterations"],
        reduction=ReductionConfig(**{**raw["reduction"], "progress_jitter": ProgressJitterConfig(**raw["reduction"]["progress_jitter"])}),
        sampling=SamplingConfig(**raw["sampling"]), backend=raw["backend"],
    )
    full = replace(problem, sampling=replace(problem.sampling, sample_budget=None))
    observations = []

    def observe(frame, event, arg):
        if event != "call" or frame.f_code.co_name != "record_measurement":
            return
        if not frame.f_code.co_filename.endswith("cache/tile_reuse_distance.py"):
            return
        values = frame.f_locals
        if values["access"].name != full.accesses[0].name:
            return
        caller = frame.f_back.f_locals
        l1 = min(1., max(0., float(sdcm(values["l1_5_distance"], full.l1_5.associativity, full.l1_5.capacity_units))))
        l2 = min(1., max(0., float(sdcm(values["l2_distance"], full.l2.associativity, full.l2.capacity_units))))
        observations.append({"index": caller["index"], "coordinate": caller["coordinate"],
                             "l1_hit": l1, "ddr_miss": (1-l1)*(1-l2),
                             "l2_cold": values["l2_cold"]})

    sys.setprofile(observe)
    try:
        full_result = model_cache(full)
    finally:
        sys.setprofile(None)
    assert len(observations) == 4096
    full_a = full_result.per_access[0]
    assert math.isclose(sum(x["ddr_miss"] for x in observations)/4096, full_a.ddr_miss_rate, abs_tol=1e-12)
    variants = []
    for prefix, names in (
        ("example", ("access_0001_read", "access_0003_read", "access_0011_write")),
        ("tileops", ("access_0005_read", "access_0007_read", "access_0023_write")),
    ):
        renamed = replace(problem, accesses=tuple(replace(a, name=n) for a, n in zip(problem.accesses, names, strict=True)))
        for budget in (512, 1024, 2048, None):
            variant = replace(renamed, sampling=replace(renamed.sampling, sample_budget=budget))
            plan = _sampling_plan(variant, variant.accesses)
            period, offset, weight, count = plan[names[0]]
            selected = [x for x in observations if x["index"] % period == offset]
            result = model_cache(variant)
            a = result.per_access[0]
            reconstructed = sum(x["ddr_miss"] for x in selected)/len(selected)
            assert math.isclose(reconstructed, a.ddr_miss_rate, abs_tol=1e-12), "sampled stack query differs from full-query selection"
            row = {"names": prefix, "budget": budget, "A_sample_plan": plan[names[0]],
                   "A_l1_hit": a.l1_5_hit_rate, "A_ddr_miss": a.ddr_miss_rate,
                   "A_sampled_positive_misses": sum(x["ddr_miss"] > 1e-10 for x in selected),
                   "A_sampled_cold": sum(x["l2_cold"] for x in selected),
                   "selected_first_indices": [x["index"] for x in selected[:8]],
                   "reconstructed_from_full_queries": reconstructed}
            variants.append(row)
            print(json.dumps(row), flush=True)
    output = {"scope": "official model sampling diagnosis; no product changes or GPU measurements",
              "official_problem": asdict(problem), "variants": variants,
              "full_A_positive_miss_count": sum(x["ddr_miss"] > 1e-10 for x in observations),
              "full_A_queries": observations}
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)


if __name__ == "__main__":
    main()
