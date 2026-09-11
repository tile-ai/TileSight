"""Capture small immutable CPU regression oracles before production migration."""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def observations(payloads):
    from tilesight_for_tilelang import build_report_view_model
    from tilesight_for_tilelang.report_html import render_html_document
    from tilesight_for_tilelang.report_renderers import _csv_bytes
    from tilesight_for_tilelang.semantic_callees import call_surfaces
    from tilesight_for_tilelang.call_semantics import DEFAULT_CALL_SEMANTIC_REGISTRY
    from tilesight_for_tilelang.semantic_handler_registry import registered_semantic_tileop_handlers
    from tilesight_for_tilelang import semantic_extractor  # register real builtins
    from tilesight_for_tilelang.serialization import to_jsonable
    from tests.test_typed_copy_conversion import copy_work
    from tests.test_vnext_phase0_contracts import _valid_bundle
    from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
    from tests.test_source_synchronization import ready_fixture
    from tilesight_for_tilelang.source_synchronization import build_source_synchronization_plan
    from tilesight_for_tilelang.source_pipeline import project_source_event_phases
    result = {"reports": {}}
    for name, payload in payloads.items():
        view = build_report_view_model(payload)
        result["reports"][name] = {"payload": digest(payload), "view": digest(asdict(view)),
            "html": hashlib.sha256(render_html_document(view).encode()).hexdigest(),
            "csv": {t.name: hashlib.sha256(_csv_bytes(t)).hexdigest() for t in view.tables}}
    result["semantic_surfaces"] = digest([asdict(s) for s in call_surfaces()])
    result["call_descriptors"] = digest([to_jsonable(s) for s in DEFAULT_CALL_SEMANTIC_REGISTRY._descriptors])
    result["handler_registrations"] = [asdict(s) for s in registered_semantic_tileop_handlers()]
    result["typed_copy"] = {dtype: to_jsonable(copy_work(dst=dtype)[0]) for dtype in ("float16", "int8", "float32")}
    result["minimal_bundle"] = encode_analysis_plan_bundle(_valid_bundle())
    source = ready_fixture().source_dag()
    sync = build_source_synchronization_plan(source)
    result["finite_pipeline"] = to_jsonable(project_source_event_phases(source, sync))
    result["synchronization"] = to_jsonable(sync)
    return result


def main():
    destination = ROOT / "tests/fixtures/refactor"
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "oracle.json").exists():
        raise RuntimeError("frozen oracle exists; never refresh it to fix a migration")
    from tests.test_source_report_rendering import payload
    complete = payload()
    worst = copy.deepcopy(complete)
    worst["results"]["kernel_body_latency"].update(seconds=0.003, selected_order="periodic_worst_order")
    reports = {"complete": complete, "selected_worst": worst,
        "semantic_incomplete": dict(complete, status="semantic_incomplete"),
        "unsupported": dict(complete, status="projection_unsupported", tilesight_native_latency={}, tilesight_periodic={}, results={}),
        "failed": {"schema_version": complete["schema_version"], "status": "failed", "error": {"code": "SOURCE_INPUT_REQUIRED", "message": "fixture missing input"}}}
    result = observations(reports)
    (destination / "source-reports.json").write_text(canonical(reports) + "\n", encoding="utf-8")
    (destination / "oracle.json").write_text(canonical(result) + "\n", encoding="utf-8")
    print(json.dumps({"reports": len(reports), "handlers": len(result["handler_registrations"]), "oracle_sha256": digest(result)}))


if __name__ == "__main__":
    main()
