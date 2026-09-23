"""Compile/run one explicitly bound source-entry PrimFunc and attest it to NCU.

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
    parser.add_argument("--compile-options", help="JSON containing explicit pass_configs/compile_flags")
    args = parser.parse_args()
    import tilelang
    import torch
    from tilesight_tilelang_runtime.contracts import artifact, read_json, write_json
    from tilesight_tilelang_runtime.joint import prepare_manifest
    from tilesight_tilelang_runtime.source_identity import receipt_identity_fields, compiled_driver_options
    from tilesight_for_tilelang.model.api import prepare_source_file
    from tilesight_tilelang_runtime.preparation import prepare_runtime
    from tilesight_for_tilelang.model.frontend.capture import compiler_identity
    from capture.source_driver_contract import input_specs, validate_compile_options, compile_captured_source
    entry = read_json(args.entry)
    prepared = prepare_source_file(**entry)
    runtime_prepared = prepare_runtime(prepared)
    manifest = prepare_manifest(entry, prepared=prepared, runtime_prepared=runtime_prepared)
    prim = runtime_prepared.compiler_input()
    specs = input_specs(prim, prepared.parameters)
    expected_options = compiled_driver_options(manifest)
    options = validate_compile_options(read_json(args.compile_options) if args.compile_options else expected_options)
    if options != expected_options:
        raise ValueError("driver compile options differ from the prepared compiler configuration")
    options_artifact = artifact(args.compile_options) if args.compile_options else None
    dtypes = [getattr(torch, item["dtype"]) for item in specs]
    compiled = compile_captured_source(prim, manifest, out_idx=[])
    buffers = []
    for spec, dtype in zip(specs, dtypes):
        value = torch.zeros(tuple(spec["shape"]), dtype=dtype, device="cuda")
        external = prepared.input_values.get(spec["name"])
        if external:
            if external.get("kind") != "uniform_tensor":
                raise ValueError("driver supports only explicit uniform tensor values")
            value.fill_(external["value"])
        buffers.append(value)
    actual_specs = [{**spec, "shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch.")}
                    for spec, tensor in zip(specs, buffers)]
    for _ in range(args.warmup):
        compiled(*buffers)
    torch.cuda.synchronize()
    properties = torch.cuda.get_device_properties(0)
    device_uuid = str(properties.uuid)
    if not device_uuid.startswith("GPU-"):
        device_uuid = "GPU-" + device_uuid
    environment = subprocess.run(["nvidia-smi", "--id=" + device_uuid, "--query-gpu=name,uuid,clocks.current.sm,clocks.current.memory,driver_version", "--format=csv,noheader,nounits"],
                                 check=True, capture_output=True, text=True).stdout.strip()
    write_json(args.receipt, {**receipt_identity_fields(manifest),
        "device_uuid": device_uuid, "device_name": properties.name,
        "sm_count": properties.multi_processor_count, "warmup": args.warmup, "target_calls": 1,
        "tilelang_version": tilelang.__version__, "environment": environment, "input_initialization": "zero except declared uniform_tensor values",
        "runtime_inputs": actual_specs, "runtime_compile_options": options,
        "runtime_compiler_identity": compiler_identity(),
        "compile_options_artifact": options_artifact,
        "correctness_validation": "not_run; this driver attests capture identity, not numerical accuracy"})
    torch.cuda.cudart().cudaProfilerStart()
    compiled(*buffers)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
