"""CUPTI slope driver for Work-native compute and transfer calibration.

The setup load and final store sit outside the fitted serial loop.  Each
captured launch uses a disjoint input slab, and no CUDA event is created.
External Nsight Systems CUPTI activity timestamps are the timing authority.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _build_kernel(
    *,
    mode: str,
    grid_ctas: int,
    chain_iterations: int,
    rows: int,
    columns: int,
):
    import tilelang
    import tilelang.language as T

    if mode in {"global_fragment_stream", "shared_fragment_stream"}:
        shared_ring_tiles = 4

        @tilelang.jit(
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
            compile_flags=["-O3", "--use_fast_math"],
        )
        def stream_kernel(
            input_value,
            grid_ctas: int,
            chain_iterations: int,
            rows: int,
            columns: int,
            thread_num: int,
        ):
            input_value: T.Tensor(
                (
                    grid_ctas
                    * (
                        chain_iterations
                        if mode == "global_fragment_stream"
                        else shared_ring_tiles
                    )
                    * rows,
                    columns,
                ),
                T.float32,
            )
            output = T.empty((grid_ctas * rows, columns), T.float32)

            with T.Kernel(grid_ctas, threads=thread_num) as bx:
                shared = T.alloc_shared((shared_ring_tiles * rows, columns), T.float32)
                values = T.alloc_fragment((rows, columns), T.float32)
                accumulator = T.alloc_fragment((rows, columns), T.float32)
                T.clear(accumulator)
                if mode == "shared_fragment_stream":
                    T.copy(input_value[bx * shared_ring_tiles * rows, 0], shared)
                for stream_index in T.serial(chain_iterations):
                    if mode == "global_fragment_stream":
                        T.copy(
                            input_value[
                                (bx * chain_iterations + stream_index) * rows, 0
                            ],
                            values,
                        )
                    else:
                        T.copy(
                            shared[(stream_index % shared_ring_tiles) * rows, 0],
                            values,
                        )
                    for i, j in T.Parallel(rows, columns):
                        accumulator[i, j] = accumulator[i, j] + values[i, j]
                T.copy(accumulator, output[bx * rows, 0])
            return output

        return stream_kernel

    if mode in {
        "exp_chain",
        "log_chain",
        "log2_chain",
        "sqrt_chain",
        "rsqrt_chain",
        "sin_chain",
        "cos_chain",
    }:

        @tilelang.jit(
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
            compile_flags=["-O3", "--use_fast_math"],
        )
        def sfu_kernel(
            input_value,
            grid_ctas: int,
            chain_iterations: int,
            rows: int,
            columns: int,
            thread_num: int,
        ):
            input_value: T.Tensor((grid_ctas * rows, columns), T.float32)
            output = T.empty((grid_ctas * rows, columns), T.float32)

            with T.Kernel(grid_ctas, threads=thread_num) as bx:
                values = T.alloc_fragment((rows, columns), T.float32)
                T.copy(input_value[bx * rows, 0], values)
                if mode == "exp_chain":
                    for _ in T.serial(chain_iterations):
                        for i, j in T.Parallel(rows, columns):
                            values[i, j] = T.exp(values[i, j] * 0.0001 - 0.5)
                elif mode == "log_chain":
                    for _ in T.serial(chain_iterations):
                        for i, j in T.Parallel(rows, columns):
                            values[i, j] = T.log(values[i, j] * 0.0001 + 1.5)
                elif mode == "log2_chain":
                    for _ in T.serial(chain_iterations):
                        for i, j in T.Parallel(rows, columns):
                            values[i, j] = T.log2(values[i, j] * 0.0001 + 1.5)
                elif mode == "sqrt_chain":
                    for _ in T.serial(chain_iterations):
                        for i, j in T.Parallel(rows, columns):
                            values[i, j] = T.sqrt(values[i, j] * 0.0001 + 1.5)
                elif mode == "rsqrt_chain":
                    for _ in T.serial(chain_iterations):
                        for i, j in T.Parallel(rows, columns):
                            values[i, j] = T.rsqrt(values[i, j] * 0.0001 + 1.5)
                elif mode == "sin_chain":
                    for _ in T.serial(chain_iterations):
                        for i, j in T.Parallel(rows, columns):
                            values[i, j] = T.sin(values[i, j])
                elif mode == "cos_chain":
                    for _ in T.serial(chain_iterations):
                        for i, j in T.Parallel(rows, columns):
                            values[i, j] = T.cos(values[i, j])
                T.copy(values, output[bx * rows, 0])
            return output

        return sfu_kernel

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=["-O3", "--use_fast_math"],
    )
    def kernel(
        input_value,
        grid_ctas: int,
        chain_iterations: int,
        rows: int,
        columns: int,
        thread_num: int,
    ):
        input_value: T.Tensor((grid_ctas * rows, columns), T.float32)
        if mode in {"reduce_sum", "reduce_max"}:
            output = T.empty((grid_ctas, rows), T.float32)
        else:
            output = T.empty((grid_ctas * rows, columns), T.float32)

        with T.Kernel(grid_ctas, threads=thread_num) as bx:
            values = T.alloc_fragment((rows, columns), T.float32)
            reduced = T.alloc_fragment((rows,), T.float32)
            T.copy(input_value[bx * rows, 0], values)
            if mode == "arithmetic":
                for _ in T.serial(chain_iterations):
                    for i, j in T.Parallel(rows, columns):
                        values[i, j] = values[i, j] * 1.00003125 + 0.0001220703125
            elif mode == "compare_conversion":
                for _ in T.serial(chain_iterations):
                    for i, j in T.Parallel(rows, columns):
                        converted = T.cast(values[i, j], T.float16)
                        values[i, j] = T.if_then_else(
                            converted < T.float16(0),
                            T.cast(-converted, T.float32),
                            T.cast(converted, T.float32),
                        )
            elif mode == "exp2_chain":
                for _ in T.serial(chain_iterations):
                    for i, j in T.Parallel(rows, columns):
                        values[i, j] = T.exp2(values[i, j] * 0.0001 - 0.5)
            elif mode == "tanh_chain":
                for _ in T.serial(chain_iterations):
                    for i, j in T.Parallel(rows, columns):
                        values[i, j] = T.tanh(values[i, j] / 50.0) * 50.0
            elif mode == "reduce_sum":
                T.clear(reduced)
                for _ in T.serial(chain_iterations):
                    T.reduce_sum(values, reduced, dim=1, clear=False)
            elif mode == "reduce_max":
                T.fill(reduced, -T.infinity(T.float32))
                for _ in T.serial(chain_iterations):
                    T.reduce_max(values, reduced, dim=1, clear=False)
            if mode in {"reduce_sum", "reduce_max"}:
                T.copy(reduced, output[bx, 0])
            else:
                T.copy(values, output[bx * rows, 0])
        return output

    return kernel


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "arithmetic",
            "compare_conversion",
            "exp2_chain",
            "tanh_chain",
            "exp_chain",
            "log_chain",
            "log2_chain",
            "sqrt_chain",
            "rsqrt_chain",
            "sin_chain",
            "cos_chain",
            "reduce_sum",
            "reduce_max",
            "global_fragment_stream",
            "shared_fragment_stream",
        ),
    )
    parser.add_argument("--grid-ctas", type=int, default=132)
    parser.add_argument("--chain-iterations", type=int, required=True)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--columns", type=int, default=128)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--target-arch", default="sm_90a")
    parser.add_argument("--metadata-output", type=Path)
    parser.add_argument("--kernel-source-output", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = _arguments()
    if (
        min(
            arguments.grid_ctas,
            arguments.chain_iterations,
            arguments.rows,
            arguments.columns,
            arguments.threads,
            arguments.warmup,
            arguments.iterations,
        )
        <= 0
    ):
        raise ValueError("all sizes and iteration counts must be positive")
    os.environ.setdefault("TILELANG_DISABLE_CACHE", "1")
    import tilelang
    import torch

    specialization = {
        "grid_ctas": arguments.grid_ctas,
        "chain_iterations": arguments.chain_iterations,
        "rows": arguments.rows,
        "columns": arguments.columns,
        "thread_num": arguments.threads,
    }
    kernel = _build_kernel(
        mode=arguments.mode,
        grid_ctas=arguments.grid_ctas,
        chain_iterations=arguments.chain_iterations,
        rows=arguments.rows,
        columns=arguments.columns,
    )
    prim_func = kernel.get_tir(**specialization)
    compiled = tilelang.compile(
        prim_func,
        target={"kind": "cuda", "arch": arguments.target_arch},
    )
    if arguments.kernel_source_output is not None:
        arguments.kernel_source_output.parent.mkdir(parents=True, exist_ok=True)
        compiled.export_sources(kernel_path=str(arguments.kernel_source_output))
    if arguments.compile_only:
        print(json.dumps({"compile_only": True}, indent=2))
        return

    slab_count = arguments.warmup + arguments.iterations
    input_rows = arguments.grid_ctas * arguments.rows
    if arguments.mode == "global_fragment_stream":
        input_rows *= arguments.chain_iterations
    elif arguments.mode == "shared_fragment_stream":
        input_rows *= 4
    input_value = torch.randn(
        (slab_count, input_rows, arguments.columns),
        device="cuda",
        dtype=torch.float32,
    )
    result = None
    for index in range(arguments.warmup):
        result = compiled(input_value[index])
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for index in range(arguments.warmup, slab_count):
        result = compiled(input_value[index])
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert result is not None

    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    metadata = {
        "experiment": "tilelang_work_primitive_cupti",
        "timing_source": "external_cupti_activity",
        "mode": arguments.mode,
        "grid_ctas": arguments.grid_ctas,
        "chain_iterations_per_cta": arguments.chain_iterations,
        "domain_shape": [arguments.rows, arguments.columns],
        "logical_elements": arguments.rows * arguments.columns,
        "combine_count": arguments.rows * (arguments.columns - 1),
        "finalize_count": arguments.rows,
        "dtype": "float32",
        "semantic_threads": arguments.threads,
        "warmup": arguments.warmup,
        "captured_iterations": arguments.iterations,
        "disjoint_slab_per_launch": True,
        "gpu_name": properties.name,
        "sm_count": properties.multi_processor_count,
        "target_arch": arguments.target_arch,
        "boundary_policy": "one setup load and one final store outside fitted loop",
    }
    if arguments.mode in {"global_fragment_stream", "shared_fragment_stream"}:
        metadata.update(
            {
                "request_bytes_per_iteration_per_cta": (
                    arguments.rows * arguments.columns * 4
                ),
                "checksum_lane_operations_per_iteration": (
                    arguments.rows * arguments.columns // arguments.threads
                ),
                "stream_addresses_reused_within_launch": (
                    arguments.mode == "shared_fragment_stream"
                ),
                "shared_ring_tiles": (
                    4 if arguments.mode == "shared_fragment_stream" else 0
                ),
                "boundary_policy": (
                    (
                        "one four-tile global-to-shared setup copy, one fragment "
                        "clear and "
                        "one final global store outside the fitted loop; each "
                        "iteration reads the next tile in a four-tile shared ring "
                        "and performs one "
                        "register add per loaded element to prevent DCE"
                    )
                    if arguments.mode == "shared_fragment_stream"
                    else (
                        "one fragment clear and one final global store outside the "
                        "fitted loop; each iteration reads a disjoint global tile "
                        "and performs one register add per loaded element to prevent DCE"
                    )
                ),
            }
        )
    expression_contracts = {
        "exp2_chain": ("tirx.exp2", 2),
        "tanh_chain": ("tirx.tanh", 2),
        "exp_chain": ("tirx.exp", 2),
        "log_chain": ("tirx.log", 2),
        "log2_chain": ("tirx.log2", 2),
        "sqrt_chain": ("tirx.sqrt", 2),
        "rsqrt_chain": ("tirx.rsqrt", 2),
        "sin_chain": ("tirx.sin", 0),
        "cos_chain": ("tirx.cos", 0),
    }
    if arguments.mode in expression_contracts:
        sfu_operation, arithmetic_operations = expression_contracts[arguments.mode]
        metadata.update(
            {
                "sfu_operation": sfu_operation,
                "sfu_operations_per_element": 1,
                "arithmetic_operations_per_element": arithmetic_operations,
            }
        )
    text = json.dumps(metadata, indent=2, sort_keys=True)
    if arguments.metadata_output is not None:
        arguments.metadata_output.parent.mkdir(parents=True, exist_ok=True)
        arguments.metadata_output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
