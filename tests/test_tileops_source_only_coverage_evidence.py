from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = (
    REPO_ROOT
    / "docs/manifests/tileops-source-only-latency-stage6-summary.json"
)
RAW_EVIDENCE = (
    REPO_ROOT
    / "docs/manifests/tileops-source-only-latency-stage6-raw.tar.gz"
)


def _digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_tree_digest(root: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    files = sorted(root.rglob("*.py"))
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return len(files), digest.hexdigest()


def test_tileops_source_only_coverage_evidence_closes_frozen_denominators() -> None:
    envelope = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    payload = envelope["payload"]
    assert _digest(payload) == envelope["payload_sha256"]
    assert payload["tileops_revision"] == (
        "95ba6cae78856ec2f610535fde3d44df198d39e8"
    )
    assert payload["tilesight_revision"] == (
        "48e4158459bee5df830ae4ab7dda541edaa3dc4d"
    )
    assert payload["execution_contract"] == {
        "cost_owner": "official TileSight H200 APIs",
        "cuda_artifacts_consumed": False,
        "device_execution": False,
        "local_calibration_consumed": False,
        "scanner_policy": "stop_at_first_kernel_call_no_kernel_execution",
    }
    assert payload["reconciliation"]["observed_identity_count"] == 191
    assert RAW_EVIDENCE.is_file()
    assert hashlib.sha256(RAW_EVIDENCE.read_bytes()).hexdigest() == (
        "e2e7b8484f008635048ebc826ee4c73d5ddb2db0a536a4cd39d44732bbf03817"
    )
    source_identity = payload["source_identity"]
    assert source_identity["adapter"] == {
        "import_path": (
            "/home/ang.gao/tilesight-source-final-OVe1Qt/src/"
            "tilesight_for_tilelang/__init__.py"
        ),
        "python_file_count": 153,
        "root": (
            "/home/ang.gao/tilesight-source-final-OVe1Qt/src/"
            "tilesight_for_tilelang"
        ),
        "sha256": (
            "6e161f00b01c57f0f14cbc8cdb89bfe7ea989d5a77fefc87e63e001fcba6c46c"
        ),
    }
    assert _source_tree_digest(REPO_ROOT / "src/tilesight_for_tilelang") == (
        source_identity["adapter"]["python_file_count"],
        source_identity["adapter"]["sha256"],
    )
    assert source_identity["tileops"] == {
        "revision": "95ba6cae78856ec2f610535fde3d44df198d39e8",
        "root": "/home/ang.gao/tileops-verified-z8Crl8/TileOPs",
        "tracked_clean": True,
    }
    assert source_identity["tilesight"] == {
        "revision": "48e4158459bee5df830ae4ab7dda541edaa3dc4d",
        "root": (
            "/home/ang.gao/tilesight-official-clean-48e4158-sw7etf/"
            "TileSight_author"
        ),
        "tracked_clean": True,
    }
    assert {
        item["path"] for item in payload["scanner_sources"]
    } == {
        "tools/tileops_scan_pytest_plugin.py",
        "tools/source_only_tileops_plugin.py",
        "tools/run_source_only_tileops_scan.py",
        "tools/build_tileops_source_only_coverage_evidence.py",
    }
    for item in payload["scanner_sources"]:
        assert hashlib.sha256(
            (REPO_ROOT / item["path"]).read_bytes()
        ).hexdigest() == item["sha256"]
    summary = payload["summary"]
    assert summary["representative_kernel_classes"] == 191
    assert summary["source_accessible"] == 172
    assert summary["source_dag_complete"] == 172
    assert summary["latency_complete"] == 172
    assert summary["entry_unavailable"] == 19
    assert summary["scanner_exception"] == 0
    assert summary["dispositions"] == {
        "entry_unavailable": 19,
        "latency_complete": 172,
    }
    assert summary["generic_context_cost_probe"] == {
        "complete": 171,
        "unsupported": 1,
    }
    assert summary["closure"] == {
        "official_bindings": 4351,
        "semantic_accesses": 3733,
        "semantic_operations": 2578,
        "source_phases": 3019,
        "submitted_timings": 3609,
        "topology_facts": 3334,
    }

    rows = payload["rows"]
    assert len(rows) == 191
    assert len({row["kernel_class"] for row in rows}) == 191
    completed = [row for row in rows if row["disposition"] == "latency_complete"]
    unavailable = [row for row in rows if row["disposition"] == "entry_unavailable"]
    assert len(completed) == 172
    assert len(unavailable) == 19
    for row in completed:
        assert row["entry_provider_status"] == "single"
        assert row["source_dag_status"] == "complete"
        assert row["native_status"] == "complete"
        assert row["source_digest"]
        assert row["native_digest"]
        closure = row["closure"]
        assert closure["semantic_operation_count"] >= 1
        assert closure["semantic_access_count"] >= 0
        assert closure["source_phase_count"] >= 1
        assert closure["work_accounting_digest"]
        assert closure["work_multiplicity_digest"]
        assert closure["operation_cost_digest"]
        assert closure["memory_cost_digest"]
        assert closure["effective_execution_plan_digest"]
        assert closure["topology_digest"]
        assert closure["submitted_timing_digest"]
        assert closure["submitted_timing_count"] >= closure["source_phase_count"]
        assert closure["cost_closure_mode"] in {
            "single_context",
            "persistent_contextual",
        }
        assert math.isfinite(row["latency_best_s"])
        assert math.isfinite(row["latency_worst_s"])
        assert row["latency_best_s"] > 0.0
        assert row["latency_worst_s"] > 0.0
        assert row["latency_lower_s"] == min(
            row["latency_best_s"], row["latency_worst_s"]
        )
        assert row["latency_upper_s"] == max(
            row["latency_best_s"], row["latency_worst_s"]
        )
        assert 0.0 < row["latency_lower_s"] <= row["latency_upper_s"]
    for row in unavailable:
        assert row["entry_provider_status"] != "single"
        assert row["source_dag_status"] is None
        assert row["native_status"] is None

    by_kernel = {row["kernel_class"]: row for row in completed}
    topk = by_kernel["tileops.kernels.topk_selector.TopkSelectorKernel"]
    assert topk["closure"]["persistent_policy"] == "serial_source"
    assert topk["closure"]["scenario_count"] == 0
    assert topk["latency_scope"] == "composed"
    persistent_gqa = by_kernel[
        "tileops.kernels.attention.gqa_fwd_ws.GQAFwdWsPersistentCausalKernel"
    ]
    assert persistent_gqa["closure"]["persistent_policy"] == "native_assignment"
    assert persistent_gqa["execution_kind"] == "persistent_grid"
