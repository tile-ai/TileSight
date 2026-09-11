"""Isolated host-launch attribute experiment, not a product/model modification.

Uses a Cython launcher control to avoid rebuilding the shared TVM runtime.
The kernel body, TIR and actual dynamic shared allocation are unchanged.
"""
import argparse
import ctypes
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import measure_source_examples_cupti as measurement

HELPERS = r'''
extern "C" int smem_experiment_configure(int mode) {
    int device = 0, optin = 0;
    cudaFuncAttributes attr;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attr, main_kernel);
    if (status != cudaSuccess) return int(status);
    status = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (status != cudaSuccess) return int(status);
    if (mode & 1) {
        status = cudaFuncSetAttribute(main_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      optin - int(attr.sharedSizeBytes));
        if (status != cudaSuccess) return int(status);
    }
    if (mode & 2) {
        status = cudaFuncSetAttribute(main_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (status != cudaSuccess) return int(status);
    }
    return 0;
}
extern "C" int smem_experiment_query(long long* values) {
    cudaFuncAttributes attr;
    cudaError_t status = cudaFuncGetAttributes(&attr, main_kernel);
    if (status != cudaSuccess) return int(status);
    int active = 0;
    // Exact physical launch shape/allocation of this frozen diagnostic kernel.
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, main_kernel, 256, 40960);
    if (status != cudaSuccess) return int(status);
    values[0] = attr.numRegs;
    values[1] = attr.sharedSizeBytes;
    values[2] = attr.maxDynamicSharedSizeBytes;
    values[3] = attr.preferredShmemCarveout;
    values[4] = active;
    values[5] = attr.localSizeBytes;
    return 0;
}
'''
MODES = {"control": 0, "max_dynamic_limit": 1, "max_carveout": 2, "both": 3}


def child(args):
    import tilelang
    from tilelang.jit.adapter.libgen import LibraryGenerator

    original_compile = tilelang.compile
    original_update = LibraryGenerator.update_lib_code
    evidence = {"mode": args.mode, "backend": "cython",
                "actual_dynamic_shared_bytes": 40960, "actual_block_threads": 256}

    def update(generator, code):
        if 'main_kernel' not in code:
            raise ValueError("unexpected generated kernel name")
        args.output.with_suffix(".host.cu").write_text(code + HELPERS)
        return original_update(generator, code + HELPERS)

    def compile_kernel(*positional, **keywords):
        keywords["execution_backend"] = "cython"
        kernel = original_compile(*positional, **keywords)
        device_code = kernel.get_kernel_source()
        expected = json.loads(args.codegen_identity.read_text())["generated_cuda_sha256"]
        digest = hashlib.sha256(device_code.encode()).hexdigest()
        if digest != expected:
            raise ValueError(f"device source differs from original measured code: {digest} != {expected}")
        evidence["device_source_sha256"] = digest
        library = kernel.adapter.lib
        library.smem_experiment_configure.argtypes = [ctypes.c_int]
        library.smem_experiment_configure.restype = ctypes.c_int
        library.smem_experiment_query.argtypes = [ctypes.POINTER(ctypes.c_longlong)]
        library.smem_experiment_query.restype = ctypes.c_int
        def query():
            values = (ctypes.c_longlong * 6)()
            status = library.smem_experiment_query(values)
            if status:
                raise RuntimeError(f"CUDA function query error: {status}")
            return dict(zip(("registers_per_thread", "static_shared_bytes", "max_dynamic_shared_bytes",
                             "preferred_carveout_percent", "occupancy_api_ctas_per_sm", "local_bytes_per_thread"), values))
        evidence["before"] = query()
        status = library.smem_experiment_configure(MODES[args.mode])
        if status:
            raise RuntimeError(f"CUDA attribute setting error: {status}")
        evidence["after"] = query()
        return kernel

    args.case, args.policy = "attention", "same_address"
    try:
        with patch.object(LibraryGenerator, "update_lib_code", update), patch.object(tilelang, "compile", compile_kernel):
            measurement.measure(args)
    finally:
        measurement.dump(args.output.with_suffix(".settings.json"), evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--codegen-identity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--captures", type=int, default=30)
    args = parser.parse_args()
    if args.mode:
        child(args)
        return
    from tileops_cupti_validation import read_cupti_kernel_statistics
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for mode in args.modes:
        for session in range(1, args.sessions + 1):
            stem = args.output / f"{mode}-{session}"
            command = ["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                       "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                       "--force-overwrite=false", "--output", str(stem), sys.executable,
                       str(Path(__file__).resolve()), "--examples", str(args.examples.resolve()),
                       "--models", str(args.models.resolve()), "--codegen-identity", str(args.codegen_identity.resolve()),
                       "--mode", mode, "--captures", str(args.captures), "--output", str(stem)+".json"]
            measurement.dump(str(stem)+".command.json", command)
            before = measurement.device()
            with Path(str(stem)+".log").open("w") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "TILELANG_DISABLE_CACHE": "1"})
            if result.returncode:
                raise RuntimeError(f"failed {stem}: see log")
            for report in ("cuda_gpu_kern_sum", "cuda_gpu_trace"):
                with Path(str(stem)+f".{report}.csv").open("w") as output:
                    subprocess.run(["nsys", "stats", "--report", report, "--format", "csv",
                                    str(stem)+".nsys-rep"], stdout=output, check=True)
            stats = read_cupti_kernel_statistics(str(stem)+".cuda_gpu_kern_sum.csv", str(stem)+".cuda_gpu_trace.csv",
                                                expected_instances=args.captures)
            item = {"mode": mode, "session": session, "device_before": before, "device_after": measurement.device(),
                    "statistics": asdict(stats), "settings": json.loads(Path(str(stem)+".settings.json").read_text())}
            records.append(item)
            measurement.dump(args.output / "results.json", records)
            print(json.dumps({"mode": mode, "session": session, "median_us": stats.median_s*1e6,
                              "settings": item["settings"]["after"]}), flush=True)


if __name__ == "__main__":
    main()
