"""Replay two frozen GEMMs with official non-sampled cache modeling.

No measured times enter the model. CUPTI numbers are historical comparisons.
The only product change for this experiment is sample_budget=512 -> None.
"""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example-baseline", type=Path, required=True)
    parser.add_argument("--tileops-baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    example_row = next(r for r in json.loads(args.example_baseline.read_text()) if r["case"] == "gemm")
    tileops_old = json.loads(args.tileops_baseline.read_text())
    from tilelang.jit import JITImpl
    from tileops.kernels.gemm import _gemm_kernel
    from tilesight_for_tilelang.entry import resolve_kernel_entry
    from tilesight_for_tilelang.models import KernelEntry
    from tilesight_for_tilelang.source_profile import profile_source_primfunc
    from tilesight_for_tilelang.contracts import canonical_json
    from tilesight_for_tilelang.backends.tilesight_h200 import memory_costs

    root = Path(__file__).resolve().parents[1]
    cases = (
        ("example", example_row["profile"], example_row["tir_sha256"], 2063.3525),
        ("tileops_nt", tileops_old, "942ed47f4712589fdf8e26c50909482b8abf2755eec11750ffcbb86037bd6371", 2416.447),
    )
    summaries = []
    for name, baseline, expected_sha, historical_cupti_us in cases:
        entry = baseline["entry"]
        params = entry["model_parameters"]
        captures = []
        original_project = memory_costs.project_cache_problem
        original_evaluate = memory_costs.evaluate_cache_projection

        def capture_projection(request):
            if request.policy.sample_budget is not None:
                raise AssertionError("formal memory binder still samples")
            result = original_project(request)
            captures.append({"policy": asdict(request.policy), "report": asdict(result.report)})
            return result

        def capture_evaluation(projection, **kwargs):
            result = original_evaluate(projection, **kwargs)
            captures[-1]["hierarchy"] = asdict(result)
            return result

        with patch.object(JITImpl, "compile", side_effect=AssertionError("compilation forbidden")):
            if name == "example":
                prim = resolve_kernel_entry(KernelEntry(
                    file=str(root / "tests/fixtures/source_examples/kernels/gemm.py"), function="build_kernel",
                    factory_args={"m": 8192, "n": 8192, "k": 8192}, specialization=entry["specialization"],
                )).prim_func
            else:
                prim = _gemm_kernel(8192, 8192, 8192, False, True, "float16", traced=False).get_tir(
                    block_m=128, block_n=128, block_k=64, num_stages=3,
                )
            tir = prim.script()
            sha = hashlib.sha256(tir.encode()).hexdigest()
            if expected_sha not in {sha, hashlib.sha256(tir.strip().encode()).hexdigest()}:
                raise AssertionError("TIR differs from baseline")
            with patch.object(memory_costs, "project_cache_problem", side_effect=capture_projection), patch.object(
                memory_costs, "evaluate_cache_projection", side_effect=capture_evaluation,
            ):
                profile = profile_source_primfunc(
                    prim, kernel_id=entry["kernel_id"], model_parameters=params,
                    specialization=entry["specialization"], source_ref=entry["source_ref"],
                ).payload()
        (args.output / f"{name}.profile.json").write_text(json.dumps(profile, indent=2, allow_nan=False))
        (args.output / f"{name}.cache.json").write_text(canonical_json(captures))
        if profile["status"] != "complete" or not captures:
            raise AssertionError("formal profile incomplete or memory path not captured")
        assessment = {k: v for k, v in profile["source_dag"].items() if k != "bundle_digest"}
        previous_assessment = {k: v for k, v in baseline["source_dag"].items() if k != "bundle_digest"}
        if canonical_json(assessment) != canonical_json(previous_assessment):
            raise AssertionError("source assessment changed beyond bundle digest")
        loop = profile["tilesight_periodic"]["loops"][0]
        old_loop = baseline["tilesight_periodic"]["loops"][0]
        for field in ("phase_ids", "dependencies", "token_buffers", "iterations", "stages"):
            if canonical_json(loop[field]) != canonical_json(old_loop[field]):
                raise AssertionError(f"non-cost loop input changed: {field}")
        current_us = profile["results"]["kernel_body_latency"]["seconds"] * 1e6
        summary = {
            "case": name, "tir_sha256": sha, "source_assessment_unchanged_except_digest": True,
            "source_bundle_digest": profile["source_dag"]["bundle_digest"],
            "baseline_bundle_digest": baseline["source_dag"]["bundle_digest"],
            "loop_topology_unchanged": True, "status": profile["status"],
            "previous_prediction_us": baseline["results"]["kernel_body_latency"]["seconds"] * 1e6,
            "prediction_us": current_us, "historical_cupti_us": historical_cupti_us,
            "new_cupti_measurement": False,
            "error_percent": 100 * (current_us / historical_cupti_us - 1),
            "previous_best_ii_ns": old_loop["best_ii_s"] * 1e9,
            "best_ii_ns": loop["best_ii_s"] * 1e9,
            "worst_ii_ns": loop["worst_ii_s"] * 1e9,
            "cache_evaluations": len(captures),
        }
        summaries.append(summary)
        (args.output / "summary.json").write_text(json.dumps(summaries, indent=2))
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
