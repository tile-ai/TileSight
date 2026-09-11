"""CPU source-only before/after regression, using real Python builders."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    from tilelang.jit import JITImpl
    from tileops.kernels.attention.gqa_dense import _gqa_dense_ws_kernel

    from tilesight_for_tilelang import compute_expression_graph as cse
    from tilesight_for_tilelang.entry import resolve_kernel_entry
    from tilesight_for_tilelang.models import KernelEntry
    from tilesight_for_tilelang.source_profile import profile_source_primfunc

    root = Path(__file__).resolve().parents[1]
    entries = [
        (
            "gemm",
            KernelEntry(
                file=str(root / "tests/fixtures/source_examples/kernels/gemm.py"),
                function="build_kernel",
                factory_args={"m": 8192, "n": 8192, "k": 8192},
                specialization={
                    "block_M": 128,
                    "block_N": 128,
                    "block_K": 64,
                    "num_stages": 3,
                    "thread_num": 128,
                    "enable_rasteration": False,
                },
            ),
        ),
        (
            "attention",
            KernelEntry(
                file=str(root / "tests/fixtures/source_examples/kernels/softcap_attention.py"),
                function="build_kernel",
                factory_args={
                    "batch": 1,
                    "heads": 16,
                    "seq_q": 8192,
                    "seq_kv": 8192,
                    "softcap": 50.0,
                },
            ),
        ),
        (
            "elementwise_reduction",
            KernelEntry(
                file=str(root / "tests/fixtures/source_examples/kernels/elementwise_reduction.py"),
                function="build_kernel",
                factory_args={"rows": 128, "columns": 128},
            ),
        ),
    ]
    original = cse.build_compute_expression_graph

    def identity(values, operation_id, roots):
        return cse.ComputeExpressionGraph(
            operation_id,
            tuple(
                (eid, eid)
                for eid in sorted(values.owned_compute_nodes(operation_id, roots))
            ),
            "occurrence_baseline",
        )

    records = []
    with patch.object(
        JITImpl, "compile", side_effect=AssertionError("no kernel compilation allowed")
    ):
        cases = []
        for name, entry in entries:
            resolved = resolve_kernel_entry(entry)
            cases.append((name, resolved.prim_func, dict(entry.specialization)))
        cases.append(
            (
                "gqa",
                _gqa_dense_ws_kernel.__wrapped__.get_tir(
                    B=1,
                    H=16,
                    Hkv=4,
                    D=64,
                    is_causal=False,
                    sm_scale=0.125,
                    softcap=0.0,
                    dtype="float16",
                ),
                {"seq_len_q": 8192, "seq_len_kv": 8192},
            )
        )
        for name, prim, bindings in cases:
            pair = {}
            for reuse in (False, True):
                cse.build_compute_expression_graph = original if reuse else identity
                try:
                    result = profile_source_primfunc(
                        prim,
                        kernel_id=name,
                        model_parameters=bindings,
                        specialization=bindings,
                    ).payload()
                finally:
                    cse.build_compute_expression_graph = original
                pair["after" if reuse else "before"] = {
                    "status": result["status"],
                    "dag": result["source_dag"],
                    "semantic_summary": result["semantic_summary"],
                    "latency": result["results"]["kernel_body_latency"],
                    "phase_timings": result["tilesight_native_latency"][
                        "phase_timings"
                    ],
                }
            records.append({"case": name, **pair})
            print(json.dumps(records[-1]), flush=True)
            args.output.write_text(json.dumps(records, indent=2) + "\n")
            assert pair["before"]["status"] == pair["after"]["status"] == "complete", (
                name
            )
            for field in ("dag", "semantic_summary", "latency", "phase_timings"):
                assert pair["before"][field] == pair["after"][field], (name, field)
    args.output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
