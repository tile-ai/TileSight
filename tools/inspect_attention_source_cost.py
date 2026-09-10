"""Read-only source/cost audit of a frozen case; no model overrides."""

import argparse
import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from verify_large_kernel_structure import construct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--simplify-ir",
        action="store_true",
        help="Diagnostic only: TVM Simplify before analysis; not a production change",
    )
    args = parser.parse_args()
    from tilesight_for_tilelang._tileops.entry_provider import (
        SUPPORTED_TILEOPS_REVISION,
        TileOpsEntryProviderV1,
    )
    from tilesight_for_tilelang.backends.tilesight_h200.operation_costs import (
        bind_source_operation_costs,
    )
    from tilesight_for_tilelang.source_dag import build_source_dag
    from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle

    case = next(
        c
        for c in json.loads(args.manifest.read_text())["cases"]
        if c["case_id"] == args.case
    )
    kernel = construct(case)
    resolution = TileOpsEntryProviderV1(
        tileops_revision=SUPPORTED_TILEOPS_REVISION
    ).resolve(kernel)
    if resolution.status != "single":
        raise ValueError(resolution.status)
    candidate = resolution.candidates[0]
    prim = candidate.prim_func
    original_script = prim.script()
    if args.simplify_ir:
        from tilelang import tvm

        prim = tvm.tirx.transform.Simplify()(tvm.IRModule({"main": prim}))["main"]
    parameters = {k: v for k, v in vars(kernel).items() if type(v) in {int, bool, str}}
    parameters.update(kernel.config)
    parameters.update(candidate.builder_kwargs)
    source = build_source_dag(prim, kernel_id=args.case, specialization=parameters)
    costs = bind_source_operation_costs(source, parameter_bindings=parameters)
    script = prim.script()
    payload = {
        "case": case,
        "parameters": parameters,
        "primfunc": script,
        "simplify_ir": args.simplify_ir,
        "original_primfunc_sha256": hashlib.sha256(
            original_script.encode()
        ).hexdigest(),
        "primfunc_sha256": hashlib.sha256(script.encode()).hexdigest(),
        "operations": [asdict(o) for o in source.bundle.semantic.operations],
        "costs": costs.payload(),
        "bundle": encode_analysis_plan_bundle(source.bundle),
    }
    if args.simplify_ir:
        from tilesight_for_tilelang.source_profile import profile_source_primfunc

        payload["diagnostic_profile"] = profile_source_primfunc(
            prim,
            kernel_id=args.case,
            model_parameters=parameters,
            specialization=parameters,
        ).payload()
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=encode) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"case": args.case, "phases": len(costs.phases)}))


def encode(value):
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(type(value).__name__)


if __name__ == "__main__":
    main()
