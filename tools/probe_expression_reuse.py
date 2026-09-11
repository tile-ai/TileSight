"""Replay frozen TIR through official source profile; no GPU work or fitting.

Example: --profile /path/case.profile.json --output /tmp/probe.json
Sibling case.tir.txt provides original TIR. Overrides are process-local only.
"""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--residency", type=int)
    parser.add_argument("--reuse", choices=("on", "off"), default="on")
    parser.add_argument(
        "--unary-builder-dtype",
        help="Rebuild official TileOps register-copy unary with get_tir, never compile",
    )
    args = parser.parse_args()
    import tilelang  # noqa: F401 -- registers tile operators without compilation
    from tvm.script import from_source

    from tilesight_for_tilelang import compute_expression_graph as cse
    from tilesight_for_tilelang.backends.tilesight_h200.capabilities import (
        load_official_tilesight,
    )
    from tilesight_for_tilelang.source_profile import profile_source_primfunc

    saved = json.loads(args.profile.read_text())
    tir_path = args.profile.with_name(
        args.profile.name.replace(".profile.json", ".tir.txt")
    )
    text = tir_path.read_text()
    entry = saved["entry"]
    if args.unary_builder_dtype:
        import importlib

        from tileops.kernels.elementwise._builders import _make_unary_regcopy
        from tileops.kernels.elementwise._op_body import register_op_func

        module, name = entry["kernel_id"].rsplit(".", 1)
        cls = getattr(importlib.import_module(module), name)
        p = entry["model_parameters"]
        if p["strategy"] != "register_copy":
            raise ValueError("unary builder probe only supports explicit register_copy")
        op_name = register_op_func("diagnostic." + entry["kernel_id"], cls.op_func)
        builder = _make_unary_regcopy(
            p["N_total"],
            args.unary_builder_dtype,
            op_name,
            threads=p["threads"],
            num_per_thread=p["num_per_thread"],
        )
        primfunc = builder.get_tir(p["threads"], p["num_per_thread"])
        if primfunc.script().strip() != text.strip():
            raise ValueError("rebuilt PrimFunc differs from frozen TIR")
    else:
        primfunc = from_source(text)
    loaded = load_official_tilesight()
    native = loaded.modules["tilesight.tilesight_new_api.native_executor"]
    original_native, original_graph = (
        native.model_native,
        cse.build_compute_expression_graph,
    )
    native_calls = []

    def model(*pos, **kw):
        positional = list(pos)
        options = positional[3] if len(positional) > 3 else kw.get("options")
        if args.residency is not None:
            options = replace(
                options,
                resident_ctas_per_sm=args.residency,
                multi_cta_policy="resource_bound" if args.residency > 1 else "reject",
            )
            if len(positional) > 3:
                positional[3] = options
            else:
                kw["options"] = options
        result = original_native(*positional, **kw)
        native_calls.append(
            {
                "resident_ctas_per_sm": options.resident_ctas_per_sm,
                "multi_cta_policy": options.multi_cta_policy,
                "kernel_body_s": result.kernel_body_s,
            }
        )
        return result

    def no_reuse(values, operation_id, roots):
        owned = values.owned_compute_nodes(operation_id, roots)
        return cse.ComputeExpressionGraph(
            operation_id, tuple((e, e) for e in sorted(owned)), "occurrence_baseline"
        )

    native.model_native = model
    if args.reuse == "off":
        cse.build_compute_expression_graph = no_reuse
    try:
        profile = profile_source_primfunc(
            primfunc,
            kernel_id=entry["kernel_id"],
            model_parameters=entry.get("model_parameters", {}),
            specialization=entry.get("specialization", {}),
        )
        result = profile.payload()
        from dataclasses import asdict

        from tilesight_for_tilelang.semantic_values import SemanticValueIndex

        values = SemanticValueIndex(profile.source_dag.bundle.semantic)
        expression_graphs = [
            asdict(cse.build_compute_expression_graph(values, op.id, op.value_root_ids))
            for op in values.semantic.operations
        ]
        from tilesight_for_tilelang.contracts import canonical_json
        from tilesight_for_tilelang.source_work import project_source_work

        semantic = json.loads(canonical_json(asdict(values.semantic)))
        work = project_source_work(
            profile.source_dag,
            parameter_bindings=entry.get("model_parameters", {}),
            finite_region_axis_ids=profile.execution_region_plan.finite_region_axis_ids,
            lift_periodic_axes=False,
        )
        workload = json.loads(canonical_json(asdict(work)))
    finally:
        native.model_native, cse.build_compute_expression_graph = (
            original_native,
            original_graph,
        )
    output = {
        "tir_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "reuse": args.reuse,
        "residency_override": args.residency,
        "native_calls": native_calls,
        "baseline_latency": saved["results"]["kernel_body_latency"],
        "profile": result,
        "diagnostic_context": {
            "scope": "isolated experiment, not a production residency policy",
            "authoritative_options": "native_calls records the options actually submitted to TileSight",
            "profile_assumptions_are_baseline": args.residency is not None,
            "note": "When residency is overridden, nested profile assumptions may still describe the adapter's original single-CTA assembly; do not present that nested payload as an unmodified production report.",
        },
    }
    output["expression_graphs"] = expression_graphs
    output["semantic"] = semantic
    output["workload"] = workload
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "status": result["status"],
                "latency": result["results"]["kernel_body_latency"],
                "native_calls": native_calls,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
