"""Published positive case records remain tied to the frozen central inputs."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from tools.tileops_cases.core import digest, load_yaml


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "tools/tileops_cases"


def test_positive_inventory_matches_case_identity_and_configuration():
    cases = {case["id"]: case for case in load_yaml(SUITE / "cases.yaml")["cases"]}
    snapshot = json.loads((SUITE / "snapshot.json").read_text(encoding="utf-8"))
    with (SUITE / "verified-model-cases.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 236
    assert len({row["case_id"] for row in rows}) == len(rows)
    for row in rows:
        case = cases[row["case_id"]]
        assert row["tileops_op"] == case["op"] != "source_only"
        assert row["case_digest"] == digest(case)
        assert row["kernel_name"] == case["kernel"]["symbol"]
        assert row["kernel_path"] == case["kernel"]["path"]
        assert json.loads(row["builder_configuration_json"]) == case["builder"]
        assert json.loads(row["inputs_json"]) == case["inputs"]
        assert json.loads(row["input_values_json"]) == case.get("input_values", {})
        assert json.loads(row["target_json"]) == case["target"]
        assert row["analysis_path"] == "high-ir"
        assert row["validation_scope"] == "historical_model_complete_not_runtime_or_joint_acceptance"
        assert row["tileops_commit"] == snapshot["commit"]
        assert row["historical_ledger_sha256"] == "a27bc96ed5fa0c496e51e6a01065fa0e4b471f1e400a70ced6dc2d1458e65bd8"
        latency = float(row["model_latency_us"])
        assert math.isfinite(latency) and latency > 0
    with (SUITE / "verified-operators.csv").open(encoding="utf-8", newline="") as stream:
        operators = list(csv.DictReader(stream))
    assert len(operators) == 164
    assert {row["tileops_op"] for row in operators} == {row["tileops_op"] for row in rows}
    for operator in operators:
        matching = [row for row in rows if row["tileops_op"] == operator["tileops_op"]]
        assert int(operator["verified_case_count"]) == len(matching)
        assert set(operator["case_ids"].split(";")) == {row["case_id"] for row in matching}
        assert set(operator["kernel_names"].split(";")) == {row["kernel_name"] for row in matching}


def test_frozen_case_provenance_is_relocated_without_rewriting():
    index = json.loads((SUITE / "provenance/index.json").read_text(encoding="utf-8"))
    assert index["role"] == "provenance_only_not_executable_input"
    records = index["files"]
    assert len(records) == 5
    assert len({record["original_path"] for record in records}) == len(records)
    case_text = (SUITE / "cases.yaml").read_text(encoding="utf-8")
    for record in records:
        assert record["original_path"] in case_text
        target = (ROOT / record["path"]).resolve()
        assert (SUITE / "provenance").resolve() in target.parents
        assert hashlib.sha256(target.read_bytes()).hexdigest() == record["sha256"]
