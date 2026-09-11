"""Replay bounded real builders through the unmodified source-profile entry.

No residency/CSE overrides or GPU execution. References supply frozen input
identity and prior results, never model parameters learned from measurements.
"""

import argparse
import hashlib
import importlib
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=[
            "gelu",
            "relu",
            "sum-8192",
            "sum-16384",
            "gemm",
            "attention",
            "elementwise_reduction",
            "gqa",
        ],
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Record an independently imported historical adapter without requiring new context",
    )
    args = parser.parse_args()
    from tilelang.jit import JITImpl

    from tilesight_for_tilelang.contracts import canonical_json
    from tilesight_for_tilelang.entry import resolve_kernel_entry
    from tilesight_for_tilelang.models import KernelEntry
    from tilesight_for_tilelang.source_profile import profile_source_primfunc
    from tilesight_for_tilelang.source_work import project_source_work

    root = Path(__file__).resolve().parents[1]
    records = []
    with patch.object(
        JITImpl, "compile", side_effect=AssertionError("no kernel compilation allowed")
    ):
        for name in args.cases:
            reference = None
            expected_sha = None
            if name in {"gelu", "relu"}:
                from tileops.kernels.elementwise._builders import _make_unary_regcopy
                from tileops.kernels.elementwise._op_body import register_op_func

                reference = json.loads(
                    (args.references / f"{name}-reference.json").read_text()
                )
                entry = reference["profile"]["entry"]
                parameters = entry["model_parameters"]
                module, cls = entry["kernel_id"].rsplit(".", 1)
                op = getattr(importlib.import_module(module), cls)
                op_name = register_op_func(
                    "formal_replay." + entry["kernel_id"], op.op_func
                )
                dtype = reference["semantic"]["buffers"][0]["dtype"]
                builder = _make_unary_regcopy(
                    parameters["N_total"],
                    dtype,
                    op_name,
                    threads=parameters["threads"],
                    num_per_thread=parameters["num_per_thread"],
                )
                prim = builder.get_tir(
                    parameters["threads"], parameters["num_per_thread"]
                )
                expected_sha = reference["tir_sha256"]
                kernel_id = entry["kernel_id"]
            elif name.startswith("sum-"):
                from tileops.kernels.reduction.reduce import ReduceKernel

                reference = json.loads((args.references / f"{name}.json").read_text())
                parameters = reference["parameters"]
                prim = ReduceKernel._simple_reduce_kernel(
                    parameters["M"], parameters["N"], "sum", "float16"
                ).get_tir(parameters["block_m"], parameters["threads"])
                if prim.script().strip() != reference["primfunc"].strip():
                    raise AssertionError(
                        f"{name}: rebuilt TIR differs from frozen source"
                    )
                expected_sha = reference["primfunc_sha256"]
                kernel_id = "tileops.kernels.reduction.reduce.ReduceKernel"
            elif name == "gqa":
                from tileops.kernels.attention.gqa_dense import _gqa_dense_ws_kernel

                prim = _gqa_dense_ws_kernel.__wrapped__.get_tir(
                    B=1,
                    H=16,
                    Hkv=4,
                    D=64,
                    is_causal=False,
                    sm_scale=0.125,
                    softcap=0.0,
                    dtype="float16",
                )
                parameters = {"seq_len_q": 8192, "seq_len_kv": 8192}
                kernel_id = name
            else:
                specs = {
                    "gemm": (
                        "gemm.py",
                        {"m": 8192, "n": 8192, "k": 8192},
                        {
                            "block_M": 128,
                            "block_N": 128,
                            "block_K": 64,
                            "num_stages": 3,
                            "thread_num": 128,
                            "enable_rasteration": False,
                        },
                    ),
                    "attention": (
                        "softcap_attention.py",
                        {
                            "batch": 1,
                            "heads": 16,
                            "seq_q": 8192,
                            "seq_kv": 8192,
                            "softcap": 50.0,
                        },
                        {},
                    ),
                    "elementwise_reduction": (
                        "elementwise_reduction.py",
                        {"rows": 128, "columns": 128},
                        {},
                    ),
                }
                filename, factory, parameters = specs[name]
                entry = KernelEntry(
                    file=str(root / "tests/fixtures/source_examples/kernels" / filename),
                    function="build_kernel",
                    factory_args=factory,
                    specialization=parameters,
                )
                prim = resolve_kernel_entry(entry).prim_func
                kernel_id = name
            text = prim.script()
            sha = hashlib.sha256(text.encode()).hexdigest()
            if expected_sha is not None and expected_sha not in {
                sha,
                hashlib.sha256(text.strip().encode()).hexdigest(),
            }:
                raise AssertionError(
                    f"{name}: TIR digest differs from frozen source: {sha}"
                )
            profile = profile_source_primfunc(
                prim,
                kernel_id=kernel_id,
                model_parameters=parameters,
                specialization=parameters,
            )
            payload = profile.payload()
            record = {
                "case": name,
                "tir_sha256": sha,
                "profile": payload,
                "baseline_adapter": args.baseline,
            }
            if name in {"gelu", "relu", "sum-8192", "sum-16384"}:
                work = project_source_work(
                    profile.source_dag,
                    parameter_bindings=parameters,
                    finite_region_axis_ids=profile.execution_region_plan.finite_region_axis_ids,
                    lift_periodic_axes=False,
                )
                record["workload"] = json.loads(canonical_json(asdict(work)))
            records.append(record)
            args.output.write_text(json.dumps(records, indent=2) + "\n")
            assert payload["status"] == "complete", (
                name,
                payload["results"]["kernel_body_latency"],
            )
            spatial = (
                payload["tilesight_native_latency"]
                .get("source_pipeline", {})
                .get("source_residency")
            )
            if (
                not args.baseline
                and payload["tilesight_native_latency"]["execution_kind"]
                == "static_grid"
            ):
                assert spatial is not None, name
                policy = spatial.get("residency_policy", {})
                expected_residency = (
                    1
                    if policy.get("id") == "h200.wgmma_single_cta.v1"
                    else spatial["source_capacity_ctas_per_sm"]
                )
                assert spatial["modeled_ctas_per_sm"] == expected_residency
                assert spatial["selected_ctas_per_sm"] == expected_residency
                for summary in payload["tilesight_native_latency"]["source_pipeline"][
                    "grid_summaries"
                ]:
                    submitted = dict(summary["provenance"])
                    assert (
                        submitted["configured_resident_ctas_per_sm"]
                        == expected_residency
                    )
                assert spatial["analysis_method"] == "resource_bound"
                assert "one resident CTA per H200 SM" not in json.dumps(payload)
            print(
                json.dumps(
                    {
                        "case": name,
                        "status": payload["status"],
                        "us": payload["results"]["kernel_body_latency"]["seconds"]
                        * 1e6,
                        "source_residency": spatial,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
