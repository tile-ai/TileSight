"""Rebuild the previously accurate BF16 GEMM TIR and re-run the public model.

No GPU execution, compiler artifacts, residency overrides or timing overrides.
The frozen observation supplies identity/parameters, not model cost inputs.
"""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = json.loads((args.reference / "observation.profile.json").read_text())
    old_tir = (args.reference / "observation.tir.txt").read_text()
    entry = baseline["entry"]
    params = entry["model_parameters"]

    from tilelang.jit import JITImpl
    from tileops.kernels.gemm import _gemm_kernel

    from tilesight_for_tilelang.source_profile import profile_source_primfunc

    with patch.object(
        JITImpl, "compile", side_effect=AssertionError("compilation forbidden")
    ):
        builder = _gemm_kernel(
            params["m"],
            params["n"],
            params["k"],
            params["trans_a"],
            params["trans_b"],
            "bfloat16",
            traced=False,
        )
        prim = builder.get_tir(
            **{
                key: params[key]
                for key in ("block_m", "block_n", "block_k", "num_stages")
            }
        )
        tir = prim.script()
        (args.output / "kernel.tir.txt").write_text(tir)
        if tir.strip() != old_tir.strip():
            raise ValueError("rebuilt TIR differs from the frozen CUPTI case")
        result = profile_source_primfunc(
            prim,
            kernel_id=entry["kernel_id"],
            model_parameters=params,
            specialization=entry["specialization"],
            source_ref=entry["source_ref"],
        ).payload()
    (args.output / "profile.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    native = result["tilesight_native_latency"]
    previous = baseline["tilesight_native_latency"]
    spatial = native.get("source_pipeline", {}).get("source_residency")
    summary = {
        "case_id": "89fb6fdbc806d77f",
        "kernel": entry["kernel_id"],
        "parameters": params,
        "dtype": "bfloat16",
        "matches_frozen_tir": True,
        "tir_sha256": hashlib.sha256(tir.encode()).hexdigest(),
        "tir_stripped_sha256": hashlib.sha256(tir.strip().encode()).hexdigest(),
        "kernel_python_sha256": hashlib.sha256(
            Path(inspect.getsourcefile(inspect.unwrap(_gemm_kernel))).read_bytes()
        ).hexdigest(),
        "status": result["status"],
        "previous_seconds": baseline["results"]["kernel_body_latency"]["seconds"],
        "current_seconds": result["results"]["kernel_body_latency"]["seconds"],
        "previous_range": previous.get("ordered_range_s"),
        "current_range": native.get("ordered_range_s"),
        "phase_timings_identical": native.get("phase_timings")
        == previous.get("phase_timings"),
        "source_residency": spatial,
        "official_configured_residencies": [
            dict(row["provenance"])["configured_resident_ctas_per_sm"]
            for row in native.get("source_pipeline", {}).get("grid_summaries", [])
        ],
        "new_cupti_measurement": False,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print(json.dumps(summary), flush=True)
    if result["status"] != "complete":
        raise ValueError("source profile did not complete; inspect profile.json")


if __name__ == "__main__":
    main()
