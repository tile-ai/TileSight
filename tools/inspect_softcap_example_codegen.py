"""Diagnostic-only codegen inspection of the frozen CUPTI Attention example.

Does not execute a GPU kernel or supply physical artifacts to the model.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import tilelang

    metadata = json.loads(args.metadata.read_text())
    source = args.examples / "softcap_attention.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != metadata["source_sha256"]:
        raise ValueError("Python identity differs from measured example")
    spec = importlib.util.spec_from_file_location("softcap_codegen", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prim = module.build_kernel(**metadata["factory"]).get_tir(**metadata["specialization"])
    if hashlib.sha256(prim.script().encode()).hexdigest() != metadata["tir_sha256"]:
        raise ValueError("TIR identity differs from measured example")
    kernel = tilelang.compile(prim, target="cuda", out_idx=[3])
    args.output.mkdir(parents=True, exist_ok=False)
    code = kernel.get_kernel_source()
    (args.output / "kernel.cu").write_text(code)
    (args.output / "kernel.tir.txt").write_text(prim.script())
    record = {"source_sha256": metadata["source_sha256"], "tir_sha256": metadata["tir_sha256"],
              "generated_cuda_sha256": hashlib.sha256(code.encode()).hexdigest(),
              "tilelang": tilelang.__version__, "tilelang_file": tilelang.__file__,
              "scope": "fresh codegen of measured source; not original binary capture, no GPU kernel execution"}
    (args.output / "identity.json").write_text(json.dumps(record, indent=2)+"\n")
    for n, line in enumerate(code.splitlines(), 1):
        if any(word in line.lower() for word in ("wgmma", "gemm", "tma", "async", "threadidx.x", "reg_alloc", "reg_dealloc")):
            print(f"{n}: {line}")


if __name__ == "__main__":
    main()
