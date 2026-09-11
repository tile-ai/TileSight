"""Check frozen per-CTA evidence while allowing justified grid-time changes."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    root = args.directory
    current = json.loads((root / "formal.json").read_text())
    baseline = {r["case"]: r for r in json.loads((root / "baseline.json").read_text())}
    historical = {
        r["case"]: r["after"]
        for r in json.loads((root / "historical-regression.json").read_text())
    }
    assert {r["case"] for r in current} == {
        "gelu",
        "relu",
        "sum-8192",
        "sum-16384",
        "gemm",
        "attention",
        "elementwise_reduction",
        "gqa",
    }
    rows = []
    for record in current:
        name, profile = record["case"], record["profile"]
        if name in baseline:
            old_record = baseline[name]
            old_profile = old_record["profile"]
            old = {
                "status": old_profile["status"],
                "dag": old_profile["source_dag"],
                "semantic_summary": old_profile["semantic_summary"],
                "phase_timings": old_profile["tilesight_native_latency"][
                    "phase_timings"
                ],
                "latency": old_profile["results"]["kernel_body_latency"],
            }
            assert record["tir_sha256"] == old_record["tir_sha256"], name
            assert record["workload"] == old_record["workload"], name
        else:
            old = historical[name]
        assert old["status"] == profile["status"] == "complete", name
        # Cross-process semantic stable_id values make bundle digests differ.
        # Do not relabel an assessment comparison as byte-identical raw DAGs.
        assert {k: v for k, v in old["dag"].items() if k != "bundle_digest"} == {
            k: v for k, v in profile["source_dag"].items() if k != "bundle_digest"
        }, name
        assert old["semantic_summary"] == profile["semantic_summary"], name
        native = profile["tilesight_native_latency"]
        assert old["phase_timings"] == native["phase_timings"], name
        evidence = native["source_pipeline"]
        spatial = evidence["source_residency"]
        for summary in evidence["grid_summaries"]:
            submitted = dict(summary["provenance"])
            assert submitted["multi_cta_policy"] == "resource_bound", name
            assert (
                submitted["configured_resident_ctas_per_sm"]
                == spatial["modeled_ctas_per_sm"]
            ), name
        assert (
            spatial["source_capacity_ctas_per_sm"] == spatial["modeled_ctas_per_sm"]
        ), name
        order = native["periodic_best_order"]
        rows.append(
            {
                "case": name,
                "before_us": old["latency"]["seconds"] * 1e6,
                "after_us": profile["results"]["kernel_body_latency"]["seconds"] * 1e6,
                "source_and_modeled_ctas_per_sm": spatial["modeled_ctas_per_sm"],
                "limiting_resources": spatial["limiting_resources"],
                "per_cta_timings_unchanged": True,
                "dag_assessment_unchanged_except_bundle_digest": True,
                "bundle_digest_identical": old["dag"]["bundle_digest"]
                == profile["source_dag"]["bundle_digest"],
                "raw_workload_unchanged": True
                if name in baseline
                else "not_archived_for_historical_examples",
                "full_waves": order["full_waves"],
                "tail_work_units": order["tail_work_units"],
                "tail_us": order["tail_wave_s"] * 1e6,
                "policy": "resource_bound",
            }
        )
    output = {
        "scope": "eight frozen source-profile examples; no accuracy fit or new CUPTI",
        "passed": True,
        "cases": rows,
    }
    (root / "comparison.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
