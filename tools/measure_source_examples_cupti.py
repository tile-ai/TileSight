"""CUPTI measurements for the exact frozen GEMM/softcap Attention examples.

No model changes. Python/TIR identity is checked before compilation. nsys
captures only warmed kernel launches; validation and preparation are outside.

Pass --examples tests/fixtures/source_examples/kernels for these frozen cases.
The current public GEMM is a different, explicitly warp-specialized kernel.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

CASES = {
    "gemm": ("gemm.py", {"m": 8192, "n": 8192, "k": 8192}, {
        "block_M": 128, "block_N": 128, "block_K": 64, "num_stages": 3,
        "thread_num": 128, "enable_rasteration": False}),
    "attention": ("softcap_attention.py", {
        "batch": 1, "heads": 16, "seq_q": 8192, "seq_kv": 8192,
        "head_dim": 64, "softcap": 50.0}, {}),
}


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def device():
    return subprocess.check_output([
        "nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
        "--query-gpu=uuid,name,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu",
        "--format=csv,noheader"], text=True).strip()


def measure(args):
    import torch
    import tilelang
    filename, factory, specialization = CASES[args.case]
    source = args.examples / filename
    spec = importlib.util.spec_from_file_location("measurement_kernel", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    builder = module.build_kernel(**factory)
    prim = builder.get_tir(**specialization)
    tir = prim.script()
    tir_sha = hashlib.sha256(tir.encode()).hexdigest()
    model = next(item for item in json.loads(args.models.read_text()) if item["case"] == args.case)
    if model["tir_sha256"] != tir_sha:
        raise ValueError(f"TIR identity mismatch: measured {tir_sha}, model {model['tir_sha256']}")
    args.output.with_suffix(".tir.txt").write_text(tir)
    # Preserve the T.empty return contract: the ordinary adapter allocates output.
    # CUPTI durations include only device kernels, not host allocation time.
    # Attention declares out_idx on @tilelang.jit, not on the returned PrimFunc.
    kernel = tilelang.compile(prim, target="cuda", out_idx=[3] if args.case == "attention" else None)
    torch.manual_seed(20260911)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.case == "gemm":
        tensors = [torch.randn((8192, 8192), device="cuda", dtype=torch.float16)
                   for _ in range(2)]
    else:
        tensors = [torch.randn((1, 16, 8192, 64), device="cuda", dtype=torch.float16)
                   for _ in range(3)]
    output = kernel(*tensors)
    rows = [0, 1, 63, 64, 127, 128, 4096, 8190, 8191]
    if args.case == "gemm":
        reference = tensors[0][rows].float() @ tensors[1].float().T
        actual = output[rows].float()
        atol, rtol = 0.15, 0.01
    else:
        q, k, v = tensors
        scores = q[:, :, rows].float() @ k.float().transpose(-1, -2)
        # The specimen applies softcap BEFORE the head-dimension scale.
        scores = torch.tanh(scores / 50.0) * 50.0 * 0.125
        reference = scores.softmax(-1) @ v.float()
        actual = output[:, :, rows].float()
        atol, rtol = 0.002, 0.02
    torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)
    correctness = {"passed": True, "rows": rows, "scope": "sampled rows, all output columns/heads",
                   "atol": atol, "rtol": rtol,
                   "max_abs_error": (actual - reference).abs().max().item()}
    del actual, reference
    pools = [tensors]
    if args.policy == "rotating":
        pools += [[t.clone() for t in tensors] for _ in range(7)]
    for inputs in pools:
        kernel(*inputs)
    for _ in range(20):
        kernel(*tensors)
    torch.cuda.synchronize()
    info = {
        "case": args.case, "factory": factory, "specialization": specialization,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "tir_sha256": tir_sha, "matches_frozen_model_tir": True,
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "tilelang": tilelang.__version__, "tilelang_file": tilelang.__file__,
        "correctness": correctness, "device_before": device(),
        "measurement": {"source": "CUPTI Activity via Nsight Systems", "cuda_events": False,
                        "captures": args.captures, "warmup": 20, "policy": args.policy,
                        "pool_count": len(pools), "l2_flush": False, "seed": 20260911,
                        "fresh_compile": True, "output_preallocated": False,
                        "input_pool_bytes": sum(t.numel()*t.element_size() for ins in pools for t in ins),
                        "addresses": [[t.data_ptr() for t in ins] for ins in pools]},
    }
    dump(args.output, info)
    outputs = []
    torch.cuda.cudart().cudaProfilerStart()
    for index in range(args.captures):
        inputs = pools[(index + 1) % len(pools)]
        outputs.append(kernel(*inputs))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    info["device_after"] = device()
    info["measurement"]["output_addresses"] = [out.data_ptr() for out in outputs]
    dump(args.output, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--policy", choices=["same_address", "rotating"])
    parser.add_argument("--captures", type=int, default=30)
    parser.add_argument("--sessions", type=int, default=3)
    args = parser.parse_args()
    if args.case:
        measure(args)
        return
    from tileops_cupti_validation import read_cupti_kernel_statistics
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for case in args.cases:
        for policy in ("same_address", "rotating"):
            for session in range(1, args.sessions + 1):
                prefix = args.output / f"{case}-{policy}-{session}"
                command = ["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                           "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                           "--force-overwrite=false", "--output", str(prefix), sys.executable,
                           str(Path(__file__).resolve()), "--examples", str(args.examples.resolve()),
                           "--models", str(args.models.resolve()), "--output", str(prefix)+".json",
                           "--case", case, "--policy", policy, "--captures", str(args.captures)]
                dump(str(prefix)+".command.json", command)
                samples, stop = [], threading.Event()
                def monitor():
                    while not stop.is_set():
                        try:
                            samples.append({"time": time.time(), "device": device()})
                        except Exception as error:
                            samples.append({"time": time.time(), "error": str(error)})
                        stop.wait(0.25)
                thread = threading.Thread(target=monitor)
                thread.start()
                try:
                    with Path(str(prefix)+".log").open("w") as log:
                        run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                             env={**os.environ, "TILELANG_DISABLE_CACHE": "1"})
                finally:
                    stop.set()
                    thread.join()
                    dump(str(prefix)+".monitor.json", samples)
                if run.returncode:
                    raise RuntimeError(f"capture failed: {prefix}, code {run.returncode}; see log")
                for report in ("cuda_gpu_kern_sum", "cuda_gpu_trace"):
                    with Path(str(prefix)+f".{report}.csv").open("w") as output:
                        subprocess.run(["nsys", "stats", "--report", report, "--format", "csv",
                                        str(prefix)+".nsys-rep"], stdout=output, check=True)
                stats = read_cupti_kernel_statistics(str(prefix)+".cuda_gpu_kern_sum.csv",
                                                    str(prefix)+".cuda_gpu_trace.csv",
                                                    expected_instances=args.captures)
                record = {"case": case, "policy": policy, "session": session, **asdict(stats)}
                dump(str(prefix)+".statistics.json", record)
                records.append(record)
                dump(args.output / "statistics.json", records)
                print(json.dumps({"case": case, "policy": policy, "session": session,
                                  "median_us": stats.median_s*1e6, "p10_us": stats.p10_s*1e6,
                                  "p90_us": stats.p90_s*1e6}), flush=True)
    print("All captures complete", flush=True)


if __name__ == "__main__":
    main()
