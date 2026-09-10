"""Inspect captured semantic workload/ownership without compiling or modeling time."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from tilesight_for_tilelang.source_dag import (
    SourceDAG,
    assess_periodic_readiness,
    assess_source_dag,
)
from tilesight_for_tilelang.source_value_analysis import prepare_source_values
from tilesight_for_tilelang.vnext_codec import (
    decode_analysis_plan_bundle,
    encode_analysis_plan_bundle,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--parameters", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--work",
        action="store_true",
        help="Also run the formal semantic Work projection",
    )
    args = parser.parse_args()
    bundle = decode_analysis_plan_bundle(
        json.loads(args.bundle.read_text(encoding="utf-8"))
    )
    source = SourceDAG(
        bundle, assess_source_dag(bundle), assess_periodic_readiness(bundle), None, None
    )
    parameter_text = (
        Path(args.parameters[1:]).read_text(encoding="utf-8")
        if args.parameters.startswith("@")
        else args.parameters
    )
    source, params, analysis = prepare_source_values(source, json.loads(parameter_text))
    semantic = source.bundle.semantic
    graph = source.graph
    actions = {a.id: a for a in source.bundle.candidate_actions}
    accesses = {a.id: a for a in semantic.accesses}
    buffers = {b.id: b for b in semantic.buffers}
    result = {
        "parameters": params,
        "assessment": asdict(source.assessment),
        "value_analysis": analysis.payload(),
        "loops": [
            {
                "id": l.id,
                "region": l.region_id,
                "kind": l.loop_kind,
                "iterations": l.trip_count,
            }
            for l in semantic.loops
        ],
        "generic_phases": [
            {
                "id": p.id,
                "regions": p.semantic_region_ids,
                "actions": [
                    {
                        "id": a.id,
                        "regions": a.semantic_region_ids,
                        "operations": a.operation_ids
                        if hasattr(a, "operation_ids")
                        else (),
                        "accesses": [
                            {
                                "id": aid,
                                "buffer": accesses[aid].buffer_id,
                                "buffer_name": buffers[accesses[aid].buffer_id].name,
                                "scope": buffers[accesses[aid].buffer_id].scope,
                                "source": accesses[aid].source.source_ref,
                            }
                            for aid in a.access_ids
                        ],
                    }
                    for a in (actions[aid] for aid in p.candidate_action_ids)
                ],
            }
            for p in graph.phases
            if p.actor_id == "actor:generic"
        ],
        "diagnostics": [
            {"code": d.code, "details": dict(d.details)} for d in graph.diagnostics
        ],
    }
    if args.work:
        from tilesight_for_tilelang.source_work import project_source_work

        work = project_source_work(
            source, parameter_bindings=params, lift_periodic_axes=False
        )
        result["work"] = asdict(work)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "facts.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    (args.output / "bundle.json").write_text(
        json.dumps(encode_analysis_plan_bundle(source.bundle), indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "assessment": result["assessment"],
                "loops": result["loops"],
                "generic_phases": len(result["generic_phases"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
