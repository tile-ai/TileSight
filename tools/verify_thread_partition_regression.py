"""Rebuild source actor projections and compare official TileSight frozen timings."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from tilesight_for_tilelang.backends.tilesight_h200 import native, periodic
from tilesight_for_tilelang.phase_projector import action_semantic_regions
from tilesight_for_tilelang.schedule_resolver import resolve_schedule
from tilesight_for_tilelang.source_dag import (
    SourceDAG,
    assess_periodic_readiness,
    assess_source_dag,
)
from tilesight_for_tilelang.source_regions import build_execution_region_plan
from tilesight_for_tilelang.source_value_analysis import prepare_source_values
from tilesight_for_tilelang.vnext_codec import decode_analysis_plan_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reproject-access-origins",
        action="store_true",
        help="Explicitly rebuild historical action origins and schedule; never accept old derived edges",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source_hashes = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path("src/tilesight_for_tilelang").rglob("*.py"))
    }
    records = []
    for path in sorted(args.references.glob("*/reference.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        profile = data["profile"]
        before = json.loads(
            (args.baseline / (path.parent.name + ".json")).read_text(encoding="utf-8")
        )
        original = decode_analysis_plan_bundle(
            data["original_bundle"], validate=not args.reproject_access_origins
        )
        if args.reproject_access_origins:
            original = replace(
                original,
                resolved_schedule=None,
                candidate_actions=tuple(
                    replace(a, semantic_region_ids=action_semantic_regions(original, a))
                    for a in original.candidate_actions
                ),
            )
        original = resolve_schedule(replace(original, resolved_schedule=None))
        raw = SourceDAG(
            original,
            assess_source_dag(original),
            assess_periodic_readiness(original),
            None,
            None,
        )
        bound = decode_analysis_plan_bundle(
            data["bundle"], validate=not args.reproject_access_origins
        )
        root = next(
            r for r in bound.semantic.regions if r.id == bound.semantic.root_region_id
        )
        source, _, _ = prepare_source_values(
            raw,
            root.source.details["workload_parameters"],
            root.source.details["workload_input_values"],
        )
        binding = profile["source_binding_context"]
        context = {
            "parameter_bindings": profile["entry"]["model_parameters"],
            "buffer_shape_overrides": {
                x["buffer_fact_id"]: tuple(x["shape"]) for x in binding["buffer_shapes"]
            },
            "scalar_buffer_values": {
                x["buffer_fact_id"]: int(x["value"])
                for x in binding["scalar_buffer_values"]
            },
        }
        schedule = periodic.schedule_source_dag(source, **context)
        plan = build_execution_region_plan(
            source,
            parameter_bindings=context["parameter_bindings"],
            scalar_buffer_values=context["scalar_buffer_values"],
            lift_periodic_axes=schedule.status == "complete",
        )
        result = native.model_source_native_latency(
            source, **context, periodic_projection=schedule, execution_region_plan=plan
        )
        current = {
            "tilesight_periodic": schedule.payload(),
            "tilesight_native_latency": result.payload(),
        }
        current = json.loads(json.dumps(current, allow_nan=False))
        (args.output / (path.parent.name + ".json")).write_text(
            json.dumps(current, indent=2), encoding="utf-8"
        )
        record = {
            "case_id": path.parent.name,
            "status": result.status,
            "reference_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "baseline_sha256": hashlib.sha256(
                (args.baseline / (path.parent.name + ".json")).read_bytes()
            ).hexdigest(),
            "periodic_unchanged": current["tilesight_periodic"]
            == before["tilesight_periodic"],
            "native_unchanged": current["tilesight_native_latency"]
            == before["tilesight_native_latency"],
        }
        records.append(record)
        print(json.dumps(record), flush=True)
    payload = {
        "scope": "Source tree rebuild and official TileSight CPU replay; no GPU timing",
        "reproject_access_origins": args.reproject_access_origins,
        "cases": records,
        "source_sha256": source_hashes,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return (
        0
        if records
        and all(r["periodic_unchanged"] and r["native_unchanged"] for r in records)
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
