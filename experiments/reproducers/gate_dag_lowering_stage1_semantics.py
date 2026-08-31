"""Audit Stage-1 semantic extraction on the five pinned DAG anchors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _resolve_symbol(name: str) -> Any:
    import importlib

    module_name, symbol_name = name.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), symbol_name)


def _primfunc(value: Any) -> Any:
    import tvm
    import tvm.tirx

    if isinstance(value, tvm.tirx.PrimFunc):
        return value
    if isinstance(value, tvm.ir.IRModule):
        functions = tuple(
            function
            for function in value.functions.values()
            if isinstance(function, tvm.tirx.PrimFunc)
        )
        if len(functions) == 1:
            return functions[0]
    raise TypeError("Stage-1 anchor must resolve to exactly one PrimFunc")


def _argument_record(argument: Any) -> dict[str, Any]:
    return {
        "name": argument.name,
        "role": argument.role,
        "literal": argument.literal,
        "value_expr_ids": list(argument.value_expr_ids),
        "semantic_fact_ids": list(argument.semantic_fact_ids),
    }


def _raw_annotations(prim_func: Any) -> list[dict[str, str]]:
    from tvm import tirx

    result: list[dict[str, str]] = []

    def visit(node: Any) -> bool:
        if isinstance(node, tirx.For):
            result.extend(
                {
                    "key": str(key),
                    "value_type": type(value).__name__,
                    "value": str(value),
                }
                for key, value in node.annotations.items()
            )
        elif isinstance(node, tirx.AttrStmt):
            result.append(
                {
                    "key": str(node.attr_key),
                    "value_type": type(node.value).__name__,
                    "value": str(node.value),
                    "node_type": type(node.node).__name__,
                    "node": str(node.node),
                }
            )
        return True

    tirx.stmt_functor.pre_order_visit(prim_func.body, visit)
    return result


def main() -> int:
    arguments = _arguments()
    manifest = json.loads(arguments.manifest.read_text(encoding="utf-8"))

    from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
    from tilesight_for_tilelang.vnext_codec import (
        decode_analysis_plan_bundle,
        encode_analysis_plan_bundle,
    )

    errors: list[str] = []
    observations = []
    for case in manifest["cases"]:
        case_id = case["case_id"]
        try:
            factory = _resolve_symbol(case["factory_symbol"])
            builder = factory(*case["factory_args"], **case["factory_kwargs"])
            prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
            _snapshot, census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=case_id,
                target_arch=manifest["environment"]["target_arch"],
                specialization=case["get_tir_kwargs"],
            )
            clone = decode_analysis_plan_bundle(encode_analysis_plan_bundle(bundle))
            semantic = bundle.semantic
            census_ids = set(semantic.census_occurrence_ids)
            disposition_ids = {item.occurrence_id for item in semantic.dispositions}
            if len(semantic.dispositions) != len(census.occurrences):
                errors.append(f"{case_id}: disposition/census cardinality differs")
            if disposition_ids != census_ids:
                errors.append(f"{case_id}: disposition/census identities differ")
            if clone.facts_digest != bundle.facts_digest:
                errors.append(f"{case_id}: codec round-trip changed facts digest")
            if bundle.physical_overlay is not None or bundle.resolved_schedule is not None:
                errors.append(f"{case_id}: semantic gate produced later-stage facts")
            expected_semantic = case["analysis_expected"]["semantic"]
            if semantic.coverage_state != expected_semantic:
                errors.append(
                    f"{case_id}: expected semantic={expected_semantic}, "
                    f"observed {semantic.coverage_state}"
                )
            if semantic.diagnostics:
                errors.append(
                    f"{case_id}: fixed semantic anchor has diagnostics "
                    f"{[item.code for item in semantic.diagnostics]}"
                )
            if any(item.kind == "opaque" for item in semantic.operations):
                errors.append(f"{case_id}: fixed semantic anchor retained opaque work")

            launch_observation = case.get("launch_observation", {})
            expected_grid = launch_observation.get(
                "semantic_cta_grid",
                launch_observation.get("physical_cta_grid"),
            )
            if semantic.launch is None:
                errors.append(f"{case_id}: semantic launch fact is missing")
            elif expected_grid is not None:
                if list(semantic.launch.grid) != expected_grid:
                    errors.append(
                        f"{case_id}: expected grid={expected_grid}, "
                        f"observed {list(semantic.launch.grid)}"
                    )
                observed_threads = 1
                for extent in semantic.launch.block:
                    if type(extent) is not int:
                        observed_threads = None
                        break
                    observed_threads *= extent
                if observed_threads != launch_observation["semantic_threads"]:
                    errors.append(
                        f"{case_id}: expected threads="
                        f"{launch_observation['semantic_threads']}, observed "
                        f"{observed_threads}"
                    )
            if launch_observation.get("swizzle") and not any(
                item.key == "threadblock_swizzle_pattern"
                for item in semantic.annotations
            ):
                errors.append(f"{case_id}: scheduler/swizzle annotation is missing")

            interesting_calls = []
            for operation in semantic.operations:
                payload = operation.primitive_payload
                identity = operation.call_identity or ""
                if not (
                    operation.kind == "opaque"
                    or "extern" in identity
                    or "sync" in identity
                    or "swizzle" in identity
                ):
                    continue
                interesting_calls.append(
                    {
                        "operation_id": operation.id,
                        "kind": operation.kind,
                        "call_identity": operation.call_identity,
                        "side_effect_status": operation.side_effect_status,
                        "arguments": (
                            []
                            if payload is None
                            else [_argument_record(item) for item in payload.arguments]
                        ),
                    }
                )
            observations.append(
                {
                    "case_id": case_id,
                    "coverage_state": semantic.coverage_state,
                    "facts_digest": bundle.facts_digest,
                    "census_occurrences": len(census.occurrences),
                    "dispositions": len(semantic.dispositions),
                    "launch": (
                        None
                        if semantic.launch is None
                        else {
                            "grid": list(semantic.launch.grid),
                            "block": list(semantic.launch.block),
                            "cluster": (
                                None
                                if semantic.launch.cluster is None
                                else list(semantic.launch.cluster)
                            ),
                        }
                    ),
                    "annotation_keys": sorted(
                        {item.key for item in semantic.annotations}
                    ),
                    "raw_annotations": _raw_annotations(prim_func),
                    "operation_kinds": {
                        kind: sum(item.kind == kind for item in semantic.operations)
                        for kind in sorted({item.kind for item in semantic.operations})
                    },
                    "interesting_calls": interesting_calls,
                    "diagnostics": [
                        {
                            "code": item.code,
                            "boundary": item.boundary,
                            "source_path": item.source_path,
                        }
                        for item in semantic.diagnostics
                    ],
                    "round_trip": True,
                }
            )
        except Exception as exc:  # noqa: BLE001 - executable audit boundary
            errors.append(f"{case_id}: {type(exc).__name__}: {exc}")

    result = {
        "schema_version": "dag-lowering-stage1-semantic-gate/v1",
        "status": "pass" if not errors else "fail",
        "observations": observations,
        "errors": errors,
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text, encoding="utf-8")
    print(text)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
