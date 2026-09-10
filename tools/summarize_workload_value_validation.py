"""Summarize the recorded workload-value regression; never run a kernel."""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def latency_records(value):
    if isinstance(value, dict):
        if "kernel_body_latency" in value:
            yield value["kernel_body_latency"]
        for item in value.values():
            yield from latency_records(item)
    elif isinstance(value, list):
        for item in value:
            yield from latency_records(item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.evidence
    records = []
    for path in sorted((root / "final-v2").glob("*/reference.json")):
        data = read(path)
        profile = data["profile"]
        observation = read(path.with_name("observation.json"))
        before = read(root / "selected-r1" / path.parent.name / "observation.json")
        records.append({
            "case_id": path.parent.name,
            "kernel_class": observation["kernel_class"],
            "input_recipe": observation["input_recipe"],
            "config": observation.get("config"),
            "entry": profile["entry"],
            "inputs": profile["value_analysis"]["inputs"],
            "quantity_analysis": profile["value_analysis"],
            "before_latency_records": [before["latency"]],
            "after_latency": profile["results"]["kernel_body_latency"],
            "reference_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    for path in sorted((root / "extra-controls-r2").glob("*.json")):
        data = read(path)
        before = read(root / "extra-controls-r1" / path.name)
        records.append({
            "case_id": path.stem,
            "case": data.get("case"),
            "parameters": data.get("parameters"),
            "entry": data["profile"]["entry"],
            "inputs": data["profile"]["value_analysis"]["inputs"],
            "before_latency_records": list(latency_records(before)),
            "after_latency": data["profile"]["results"]["kernel_body_latency"],
            "reference_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    result = {
        "schema": "workload-value-validation/v1",
        "scope": "quantity interpretation and formal profile regression; no new CUPTI",
        "environment": read(root / "final-environment.json"),
        "replay": read(root / "quantity-replay-r3" / "manifest.json"),
        "cases": records,
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
