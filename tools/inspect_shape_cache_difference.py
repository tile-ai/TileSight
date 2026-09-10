"""Read-only cache sensitivity experiment on already captured semantic bundles.

Variants are diagnostic only; this script does not change the production route.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--tilesight", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latency", action="store_true")
    args = parser.parse_args()
    from tilesight_for_tilelang.backends.tilesight_h200.capabilities import (
        load_official_tilesight,
    )
    from tilesight_for_tilelang.backends.tilesight_h200.memory_costs import (
        _architecture,
        _model_config,
        bind_source_memory_costs,
    )
    from tilesight_for_tilelang.backends.tilesight_h200.native import (
        model_source_native_latency,
    )
    from tilesight_for_tilelang.lowering.cache import (
        CacheProjectionPolicy,
        CacheProjectionRequest,
    )
    from tilesight_for_tilelang.lowering.cache_projection import project_cache_problem
    from tilesight_for_tilelang.source_dag import (
        SourceDAG,
        assess_periodic_readiness,
        assess_source_dag,
    )
    from tilesight_for_tilelang.vnext_codec import decode_analysis_plan_bundle

    loaded = load_official_tilesight(args.tilesight)
    from tilesight.tilesight_new_api.cache import (
        RowMajorTraversal,
        SamplingConfig,
        model_cache,
    )
    from tilesight.tilesight_new_api.cache.traversal import iter_coordinates

    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    rows = []
    for name in ("gemm.fp16.8192x8192x8192", "gemm.fp16.16384x4096x8192"):
        path = args.captures / f"{name}.json"
        raw = json.loads(path.read_text())
        bundle = decode_analysis_plan_bundle(raw["bundle"])
        source = SourceDAG(
            bundle,
            assess_source_dag(bundle),
            assess_periodic_readiness(bundle),
            None,
            None,
        )
        memory = bind_source_memory_costs(
            source, source_root=args.tilesight, parameter_bindings=raw["parameters"]
        )
        request = CacheProjectionRequest(
            "tilesight-h200-source-cache-request/v1",
            bundle,
            source.graph.root_execution_region_id,
            _architecture(loaded, arch),
            _model_config(),
            CacheProjectionPolicy(
                sample_budget=512,
                seed=0,
                reduction_mode="auto",
                unknown_traversal="row_major_if_proved",
                transaction_policy="payload_only",
            ),
        )
        projection = project_cache_problem(request)
        if projection.problem is None:
            raise ValueError(projection.report)
        problem = projection.problem
        variants = []
        for label, traversal, budget, seed in (
            ("production", problem.traversal, 512, 0),
            ("seed1", problem.traversal, 512, 1),
            ("seed2", problem.traversal, 512, 2),
            ("seed3", problem.traversal, 512, 3),
            ("full_sampling", problem.traversal, None, 0),
            (
                "logical_n_fast_full_sampling",
                RowMajorTraversal(wave_size=132, sm_count=132),
                None,
                0,
            ),
        ):
            variant = replace(
                problem,
                traversal=traversal,
                sampling=SamplingConfig(seed=seed, sample_budget=budget),
            )
            result = model_cache(variant)
            record = {
                "label": label,
                "traversal": traversal.canonical(),
                "sampling": variant.sampling.canonical(),
                "first_coordinates": list(
                    islice(iter_coordinates(problem.grid, traversal), 8)
                ),
                "per_access": [asdict(item) for item in result.per_access],
                "aggregate": asdict(result.aggregate),
                "histogram": {
                    key: value
                    for key, value in asdict(result.histogram).items()
                    if key != "bins"
                },
            }
            variants.append(record)
            if args.latency and label in {
                "production",
                "full_sampling",
                "logical_n_fast_full_sampling",
            }:
                # Controlled input sensitivity only. No production files or
                # official costs are patched; do not publish this as a default result.
                with patch(
                    "tilesight_for_tilelang.backends.tilesight_h200.memory_costs.project_cache_problem",
                    return_value=replace(projection, problem=variant),
                ):
                    native = model_source_native_latency(
                        source,
                        source_root=args.tilesight,
                        parameter_bindings=raw["parameters"],
                    )
                record["diagnostic_native"] = native.payload()
            print(
                json.dumps(
                    {
                        "case": name,
                        "label": label,
                        "ddr_miss_rates": {
                            a.name: a.ddr_miss_rate for a in result.per_access
                        },
                        "diagnostic_latency_s": record.get("diagnostic_native", {}).get(
                            "ordered_range_s"
                        ),
                    }
                ),
                flush=True,
            )
        rows.append(
            {
                "case": name,
                "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "parameters": raw["parameters"],
                "launch": raw["launch"],
                "memory": memory.payload(),
                "problem": problem.canonical(),
                "projection_report": asdict(projection.report),
                "variants": variants,
            }
        )
    args.output.write_text(
        json.dumps(
            {"tilesight_revision": loaded.revision, "cases": rows},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
