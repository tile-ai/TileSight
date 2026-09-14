"""Compile/run one static source-entry PrimFunc and attest its manifest to NCU.

Reuses the public source entry and TileLang compiler. No kernel family knowledge;
all explicit PrimFunc buffers are allocated and passed, including output buffers.
The capture request must use profile_from_start=off and warmup matching --warmup.
"""

import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    import tilelang
    import torch
    from tilesight_tilelang_runtime.contracts import digest, read_json, write_json
    from tilesight_tilelang_runtime.joint import prepare_manifest
    from tilesight_for_tilelang.contracts.core import KernelEntry
    from tilesight_for_tilelang.model.frontend.entry import resolve_kernel_entry
    entry = read_json(args.entry)
    manifest = prepare_manifest(entry)
    resolved = resolve_kernel_entry(KernelEntry(file=entry["file"], function=entry["function"], factory_args=entry["factory_args"],
        specialization=entry.get("specialization", {}), prim_func_name=entry.get("prim_func_name"), source_root=entry.get("source_root")))
    prim = resolved.prim_func
    compiled = tilelang.compile(prim, out_idx=[])
    buffers = []
    for parameter in prim.params:
        if parameter not in prim.buffer_map:
            raise ValueError("driver supports static buffer parameters; scalar parameters require a case-specific driver")
        buffer = prim.buffer_map[parameter]
        shape = tuple(int(n) for n in buffer.shape)
        dtype = getattr(torch, str(buffer.dtype))
        value = torch.zeros(shape, dtype=dtype, device="cuda")
        external = entry.get("input_values", {}).get(buffer.name)
        if external:
            if external.get("kind") != "uniform_tensor":
                raise ValueError("driver supports only explicit uniform tensor values")
            value.fill_(external["value"])
        buffers.append(value)
    for _ in range(args.warmup):
        compiled(*buffers)
    torch.cuda.synchronize()
    properties = torch.cuda.get_device_properties(0)
    device_uuid = str(properties.uuid)
    if not device_uuid.startswith("GPU-"):
        device_uuid = "GPU-" + device_uuid
    environment = subprocess.run(["nvidia-smi", "--id=" + device_uuid, "--query-gpu=name,uuid,clocks.current.sm,clocks.current.memory,driver_version", "--format=csv,noheader,nounits"],
                                 check=True, capture_output=True, text=True).stdout.strip()
    write_json(args.receipt, {"schema_version": "tilesight-runtime-driver-receipt/v1", "manifest_digest": digest(manifest),
        "source_identity": manifest["source_identity"], "device_uuid": device_uuid, "device_name": properties.name,
        "sm_count": properties.multi_processor_count, "warmup": args.warmup, "target_calls": 1,
        "tilelang_version": tilelang.__version__, "environment": environment, "input_initialization": "zero except declared uniform_tensor values",
        "correctness_validation": "not_run; this driver attests capture identity, not numerical accuracy"})
    torch.cuda.cudart().cudaProfilerStart()
    compiled(*buffers)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
