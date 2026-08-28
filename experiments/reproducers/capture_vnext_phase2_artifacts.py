"""Compile one real Phase-2 census case and persist auditable artifacts."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

CASES = ("gemm", "sum", "fft_c2c", "persistent_attention")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _case(case: str, torch: Any, device: int) -> tuple[Any, dict[str, Any], str]:
    from experiments.reproducers.gate_vnext_phase1_semantics import (
        _attention_case,
        _gemm_case,
        _second_batch_case,
        _single_kernel_case,
    )

    if case == "gemm":
        return _gemm_case()
    if case == "sum":
        return _single_kernel_case(case, torch)
    if case == "persistent_attention":
        return _attention_case(torch, device)
    return _second_batch_case(case, torch, device)


def _pattern_counts(source: str) -> dict[str, int]:
    patterns = {
        "kernel_definitions": r'extern\s+"C"\s+__global__',
        "launch_bounds": r"__launch_bounds__\s*\(",
        "thread_predicates": r"threadIdx\.x\s*[<>=]",
        "setmaxnreg_alloc": r"warpgroup_reg_alloc\s*<",
        "setmaxnreg_dealloc": r"warpgroup_reg_dealloc\s*<",
        "wgmma_ss": r"tl::wgmma_ss\s*<",
        "wgmma_rs": r"tl::wgmma_rs\s*<",
        "tma_load": r"(?:tma_load|cuda::device::experimental::cp_async_bulk)",
        "tma_store": r"(?:tma_store|cp_async_bulk_tensor.*shared::cta.*global)",
        "cp_async": r"cp\.async|cp_async",
        "warp_shuffle": r"__shfl|shfl\.sync",
        "barrier": r"(?:barrier|mbarrier)",
        "sync": r"__syncthreads|syncwarp",
    }
    return {
        name: len(re.findall(pattern, source, flags=re.IGNORECASE))
        for name, pattern in patterns.items()
    }


def main() -> int:
    arguments = _arguments()
    import torch

    from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
    from tilesight_for_tilelang.compiler import TileLangCompiler
    from tilesight_for_tilelang.serialization import to_jsonable
    from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle

    torch.cuda.set_device(arguments.device)
    prim_func, specialization, kernel_id = _case(
        arguments.case, torch, arguments.device
    )
    case_dir = arguments.output_dir / arguments.case
    case_dir.mkdir(parents=True, exist_ok=True)
    _snapshot, _census, semantic_bundle = analyze_semantic_primfunc_vnext(
        prim_func,
        kernel_id=kernel_id,
        target_arch="sm_90a",
        specialization=specialization,
    )
    semantic_path = case_dir / "semantic_bundle.json"
    semantic_path.write_text(
        json.dumps(
            encode_analysis_plan_bundle(semantic_bundle),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    result = TileLangCompiler(cache_dir=None).compile(
        prim_func,
        target_arch="sm_90a",
        artifact_dir=case_dir,
    )
    if result.artifact is None:
        raise RuntimeError(
            "compilation failed: "
            + "; ".join(item.message for item in result.diagnostics)
        )
    artifact = result.artifact
    source = artifact.generated_device_source or ""
    if not source:
        raise RuntimeError("compiler returned no generated CUDA")
    source_path = case_dir / "generated_device_source.cu"
    source_path.write_text(source, encoding="utf-8")
    summary = {
        "case": arguments.case,
        "kernel_id": kernel_id,
        "specialization": specialization,
        "artifact": to_jsonable(replace(artifact, generated_device_source=None)),
        "runtime_kernel_present": result.runtime_kernel is not None,
        "runtime_kernel_resource_members": sorted(
            name
            for name in dir(result.runtime_kernel)
            if any(
                token in name.lower()
                for token in ("occup", "grid", "block", "shared", "reg", "thread")
            )
        ),
        "diagnostics": [to_jsonable(item) for item in result.diagnostics],
        "pattern_counts": _pattern_counts(source),
        "source_path": str(source_path),
        "semantic_path": str(semantic_path),
    }
    summary_path = case_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
