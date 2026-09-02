"""Build the exact official-test selection for Stage-B semantic capture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.coverage_contracts import stage0_baseline_from_payload
from tilesight_for_tilelang.coverage_stagef import stagef_delta_from_payload


def _load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path}: JSON root must be an object")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage0-baseline", type=Path, required=True)
    parser.add_argument("--stagef-delta", type=Path, required=True)
    parser.add_argument("--stage0-capture", type=Path, required=True)
    parser.add_argument("--stagef-capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    stage0_envelope = _load(arguments.stage0_baseline)
    stagef_envelope = _load(arguments.stagef_delta)
    stage0_payload = stage0_envelope.get("payload")
    stagef_payload = stagef_envelope.get("payload")
    if not isinstance(stage0_payload, dict) or not isinstance(stagef_payload, dict):
        raise TypeError("upstream manifest has no payload")
    stage0_digest = content_digest(stage0_payload)
    stagef_digest = content_digest(stagef_payload)
    if stage0_envelope.get("payload_digest") != stage0_digest:
        raise ValueError("Stage-0 envelope digest is stale")
    if stagef_envelope.get("payload_digest") != stagef_digest:
        raise ValueError("Stage-F envelope digest is stale")
    stage0 = stage0_baseline_from_payload(stage0_payload)
    stagef = stagef_delta_from_payload(stagef_payload, stage0)

    stage0_capture = _load(arguments.stage0_capture)
    stagef_capture = _load(arguments.stagef_capture)
    stage0_tests = {
        item["kernel_class"]: item["test_id"]
        for item in stage0_capture.get("profile_observations", ())
        if item.get("entry_materialization", {}).get("status") == "concrete_primfunc"
    }
    stagef_tests = {
        item["kernel_class"]: item["test_id"]
        for item in stagef_capture.get("records", ())
        if item.get("candidate_profiles")
    }
    compiled_by_class = {
        item.compiled.entry_attempt.kernel_class: item.compiled
        for item in stage0.entries
        if item.compiled is not None
    }
    for repair in stagef.repairs:
        compiled_by_class[repair.compiled.entry_attempt.kernel_class] = repair.compiled
    records = []
    for kernel_class, compiled in sorted(compiled_by_class.items()):
        test_id = stage0_tests.get(kernel_class, stagef_tests.get(kernel_class))
        if test_id is None:
            raise ValueError(f"no official pytest evidence for {kernel_class}")
        records.append(
            {
                "kernel_class": kernel_class,
                "test_id": test_id,
                "compiled_kernel_digest": compiled.digest,
                "primfunc_digest": compiled.primfunc_digest,
                "primfunc_symbol": compiled.primfunc_symbol,
            }
        )
    node_ids = [item["test_id"] for item in records]
    if len(node_ids) != len(set(node_ids)):
        repeated = sorted({item for item in node_ids if node_ids.count(item) > 1})
        raise ValueError(
            f"one official test owns multiple selected kernels: {repeated}"
        )
    payload = {
        "schema_version": "tileops-latency-stageb-selection/v1",
        "source_stage0_payload_digest": stage0_digest,
        "source_stagef_payload_digest": stagef_digest,
        "record_count": len(records),
        "records": records,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "record_count": len(records),
                "selection_digest": content_digest(payload),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
