"""Diagnostic capture of the actual source memory binder inputs, without scheduling."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from tilelang.jit import JITImpl
    from tileops.kernels.gemm import _gemm_kernel
    from tilesight_for_tilelang.entry import resolve_kernel_entry
    from tilesight_for_tilelang.models import KernelEntry
    from tilesight_for_tilelang.source_dag import build_source_dag
    from tilesight_for_tilelang.source_regions import build_source_binding_context
    from tilesight_for_tilelang.source_value_analysis import prepare_source_values
    from tilesight_for_tilelang.backends.tilesight_h200 import memory_costs
    from tilesight_for_tilelang.lowering import cache_projection

    root = Path(__file__).resolve().parents[1]
    parameters = {
        "block_M": 128, "block_N": 128, "block_K": 64,
        "num_stages": 3, "thread_num": 128, "enable_rasteration": False,
    }
    problems = []
    with patch.object(JITImpl, "compile", side_effect=AssertionError("compilation forbidden")):
        example = resolve_kernel_entry(KernelEntry(
            file=str(root / "tests/fixtures/source_examples/kernels/gemm.py"), function="build_kernel",
            factory_args={"m": 8192, "n": 8192, "k": 8192}, specialization=parameters,
        )).prim_func
        tileops = _gemm_kernel(8192, 8192, 8192, False, True, "float16", traced=False).get_tir(
            block_m=128, block_n=128, block_k=64, num_stages=3,
        )
        cases = [
            ("example", example, parameters),
            ("tileops_nt", tileops, dict(m=8192, n=8192, k=8192, trans_a=False,
                                        trans_b=True, block_m=128, block_n=128,
                                        block_k=64, num_stages=3)),
        ]
        for name, prim, params in cases:
            source = build_source_dag(prim, kernel_id=name, specialization=params)
            context = build_source_binding_context(source, scalar_parameters=params, prim_func=prim)
            bound = {**params, **dict(context.scalar_values)}
            source, bound, _ = prepare_source_values(source, bound, {})
            capture = {}

            def traced(request):
                try:
                    regular = cache_projection._regular_contraction_projection(request)
                    capture["regular_probe"] = {"success": True}
                except (KeyError, TypeError, ValueError) as error:
                    capture["regular_probe"] = {"success": False, "reason": str(error)}
                result = cache_projection.project_cache_problem(request)
                problems.append(result.problem)
                capture["report"] = asdict(result.report)
                capture["bindings"] = [asdict(b) for b in result.bindings]
                capture["problem"] = None if result.problem is None else asdict(result.problem)
                return result

            with patch.object(memory_costs, "project_cache_problem", side_effect=traced):
                memory = memory_costs.bind_source_memory_costs(
                    source, parameter_bindings=bound,
                    buffer_shape_overrides={x.buffer_fact_id: x.shape for x in context.buffer_shapes},
                    scalar_buffer_values={},
                )
            capture["memory"] = memory.payload()
            semantic = source.bundle.semantic
            capture["buffers"] = [asdict(b) for b in semantic.buffers]
            capture["axes"] = [asdict(a) for a in semantic.axes]
            capture["accesses"] = [asdict(a) for a in semantic.accesses]
            (args.output / f"{name}.json").write_text(json.dumps(capture, indent=2, default=str))
            print(json.dumps({"case": name, "regular": capture["regular_probe"],
                              "cache_assumptions": memory.cache_assumptions,
                              "cache_aggregate": dict(memory.cache_aggregate)}), flush=True)
    from tilesight.tilesight_new_api.cache import model_cache
    left, right = problems
    renamed = replace(left, accesses=tuple(
        replace(a, name=b.name) for a, b in zip(left.accesses, right.accesses, strict=True)
    ))
    assert asdict(renamed) == asdict(right), "more than names differ"
    comparisons = []
    for label, problem in (
        ("example_names_replaced_by_tileops", renamed),
        ("example_no_sampling", replace(left, sampling=replace(left.sampling, sample_budget=None))),
        ("tileops_no_sampling", replace(right, sampling=replace(right.sampling, sample_budget=None))),
    ):
        result = model_cache(problem)
        item = {"case": label, "aggregate": asdict(result.aggregate),
                "per_access": [asdict(x) for x in result.per_access]}
        comparisons.append(item)
        print(json.dumps({"case": label, "aggregate": item["aggregate"]}), flush=True)
    (args.output / "counterfactuals.json").write_text(json.dumps(comparisons, indent=2, default=str))


if __name__ == "__main__":
    main()
