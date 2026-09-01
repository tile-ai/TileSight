"""Launch frozen Stage-6 anchors for external CUPTI activity timing.

The driver compiles the exact direct JIT factory and specialization recorded
in the anchor manifest.  ``cudaProfilerStart/Stop`` only delimit capture; no
CUDA event or host-wall-clock duration is created.  Each captured launch reads
a distinct preallocated input slab.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import runpy
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case", choices=("gemm", "reduce", "conv1x1"), required=True
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--captures", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _compile(case: str, torch: Any) -> tuple[Any, tuple[Any, ...], dict[str, Any]]:
    if case == "gemm":
        build_kernel = runpy.run_path(
            str(REPO_ROOT / "tests" / "test_gemm_vertical.py")
        )["build_kernel"]

        specialization = {
            "block_M": 128,
            "block_N": 128,
            "block_K": 32,
            "num_stages": 3,
            "thread_num": 128,
        }
        kernel = build_kernel().compile(**specialization)
        return kernel, ((1024, 1024), (1024, 1024)), {
            "case_id": "gemm_1024_fp16",
            "specialization": specialization,
        }
    if case == "reduce":
        from tileops.kernels.reduction.reduce import _simple_reduce_kernel

        specialization = {"block_m": 8, "threads": 128}
        kernel = _simple_reduce_kernel(4096, 1024, "sum", "float16").compile(
            **specialization
        )
        return kernel, ((4096, 1024),), {
            "case_id": "reduce_sum_4096x1024_fp16",
            "specialization": specialization,
        }

    from tileops.kernels.convolution import _conv2d_1x1_kernel

    specialization = {
        "block_m": 64,
        "block_n": 128,
        "block_k": 128,
        "num_stages": 2,
        "threads": 128,
        "enable_rasterization": True,
    }
    kernel = _conv2d_1x1_kernel(
        1, 128, 64, 64, 256, 1, 1, 0, 0, False, "float16"
    ).compile(**specialization)
    return kernel, ((1, 128, 64, 64), (256, 128), (256,)), {
        "case_id": "conv2d_1x1_n1_c128_h64_w64_o256_fp16",
        "specialization": specialization,
    }


def main() -> int:
    arguments = _arguments()
    if min(arguments.warmup, arguments.captures) <= 0:
        raise ValueError("warmup and captures must be positive")

    import torch

    cache_value = os.environ.get("TILELANG_CACHE_DIR")
    if not cache_value:
        raise RuntimeError("Stage-6 capture requires an isolated TILELANG_CACHE_DIR")
    cache_dir = Path(cache_value).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    initial_cache_entries = tuple(cache_dir.iterdir())
    if initial_cache_entries:
        raise RuntimeError("Stage-6 TILELANG_CACHE_DIR is not fresh")
    kernel, input_shapes, metadata = _compile(arguments.case, torch)
    compiled_cache_entries = sum(1 for _ in cache_dir.rglob("*"))
    if compiled_cache_entries == 0:
        raise RuntimeError("fresh TileLang compilation produced no cache artifacts")
    slab_count = arguments.warmup + arguments.captures
    slabs = tuple(
        torch.empty((slab_count, *shape), dtype=torch.float16, device="cuda")
        for shape in input_shapes
    )
    result = None
    for index in range(arguments.warmup):
        result = kernel(*(slab[index] for slab in slabs))
    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()
    for index in range(arguments.warmup, slab_count):
        result = kernel(*(slab[index] for slab in slabs))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    if result is None:
        raise RuntimeError("anchor kernel did not return an output")

    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    adapter = kernel.adapter
    source = adapter.get_kernel_source()
    kernel_match = re.search(
        r"__global__\s+void(?:\s+__launch_bounds__\([^)]*\))?\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        source,
    )
    if kernel_match is None:
        raise RuntimeError("generated CUDA does not expose a global kernel name")
    payload = {
        "schema_version": "dag-lowering-stage6-anchor-cupti/v1",
        "case": arguments.case,
        **metadata,
        "input_shapes": [list(shape) for shape in input_shapes],
        "dtype": "float16",
        "capture": {
            "timing_source": "external_cupti_activity",
            "warmup": arguments.warmup,
            "captured_launches": arguments.captures,
            "disjoint_input_slab_per_launch": True,
            "cuda_events_used": False,
        },
        "compiled": {
            "kernel_name": kernel_match.group(1),
            "generated_cuda": source,
            "fresh_cache_directory": str(cache_dir),
            "initial_cache_entry_count": 0,
            "compiled_cache_entry_count": compiled_cache_entries,
        },
        "device": {
            "name": properties.name,
            "sm_count": properties.multi_processor_count,
        },
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
