#!/usr/bin/env python3
"""Validate the accepted Stage-A maintainability catalog baseline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from tests.catalog_coverage import (
    run_registered_tests,
    validate_registered_test_claims,
)
from tilesight_for_tilelang.catalog import (
    build_stage_a_catalog,
    validate_gate_runners,
    validate_stage_a_baseline,
)


def main() -> int:
    registry = build_stage_a_catalog()
    report = validate_stage_a_baseline(registry)
    test_claim_errors = validate_registered_test_claims(registry)
    test_execution_errors = run_registered_tests(registry)
    gate_runner_report = validate_gate_runners(registry, REPO_ROOT)
    result = {
        "catalog_schema_version": registry.snapshot_payload()["catalog_schema_version"],
        "snapshot_digest": f"sha256:{registry.snapshot_digest}",
        "counts": {
            "surfaces": len(registry.surfaces()),
            "components": len(registry.components()),
            "fields": len(registry.fields()),
            "rule_families": len(registry.rule_families()),
            "rules": len(registry.rules()),
            "relations": len(registry.relations()),
            "tests": len(registry.tests()),
            "gates": len(registry.gates()),
            "coverages": len(registry.coverages()),
        },
        "issues": [
            {
                "code": item.code,
                "message": item.message,
                "object_id": item.object_id,
                "severity": item.severity,
            }
            for item in report.issues
        ],
        "test_claim_errors": test_claim_errors,
        "test_execution_errors": test_execution_errors,
        "gate_runner_issues": [
            {
                "code": item.code,
                "message": item.message,
                "object_id": item.object_id,
                "severity": item.severity,
            }
            for item in gate_runner_report.issues
        ],
        "valid": (
            report.valid
            and gate_runner_report.valid
            and not test_claim_errors
            and not test_execution_errors
        ),
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
