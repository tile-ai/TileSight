"""Check final source-pipeline evidence and write a small reproducible index."""

import argparse
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

from tilesight_for_tilelang.contracts import content_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--regression", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("evidence gate requires assertions enabled")
    hashes = {}
    with tarfile.open(args.source_archive) as archive:
        for member in archive.getmembers():
            if (
                member.isfile()
                and member.name.startswith("src/")
                and member.name.endswith(".py")
            ):
                blob = archive.extractfile(member).read()
                assert Path(member.name).read_bytes() == blob, member.name
                hashes[member.name] = hashlib.sha256(blob).hexdigest()
    rows = []
    for directory in sorted(args.results.iterdir()):
        gate = json.loads((directory / "gate.json").read_text(encoding="utf-8"))
        row = {
            "case": directory.name,
            "gate": str(directory / "gate.json"),
            "status": gate["status"],
            "inputs": gate["input_values"],
            "specialization": gate["specialization"],
            "source_sha256": gate["source_sha256"],
            "tir_sha256": gate["tir_sha256"],
        }
        if gate["status"] != "complete":
            row.update(
                error_code=gate.get("error_code"),
                error=gate["error"],
                error_details=gate.get("error_details"),
            )
            rows.append(row)
            continue
        payload = json.loads((directory / "profile.json").read_text(encoding="utf-8"))
        assert payload["results"] == gate["results"]
        schedule = payload["tilesight_periodic"]["source_pipeline"]
        costs = schedule["costs"]
        native = payload["tilesight_native_latency"]
        assert costs["quantity_context"]["model_digest"] == content_digest(
            json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
        )
        assert costs["quantity_context"]["original_digest"] == content_digest(
            json.loads((directory / "original-bundle.json").read_text(encoding="utf-8"))
        )
        assert all(
            r["selection_policy"] in {"exact", "inactive_region"}
            for r in costs["quantity_context"]["resolutions"]
        )
        phases = {p["phase_id"]: p for p in costs["phase_timings"]}
        work = {p["phase_id"]: p for p in costs["source_work"]["phases"]}
        for pid in costs["metadata_zero_phase_ids"]:
            assert not work[pid]["operations"]
            assert phases[pid]["latency_s"] == 0 and not phases[pid]["resources"]
        instances = {n["id"]: n for n in costs["finite_projection"]["instances"]}
        timings = {t["instance_id"]: t for t in costs["timing_instances"]}
        assert len(timings) == len(costs["timing_instances"])
        assert set(timings) == {
            n for n, value in instances.items() if value["workload_owner"]
        }
        services = defaultdict(float)
        resource_users = defaultdict(set)
        for iid, record in timings.items():
            phase = phases[record["source_phase_id"]]
            assert record["source_phase_id"] == instances[iid]["source_phase_id"]
            assert record["timing"]["latency"] == phase["latency_s"]
            assert len(phase["resources"]) == len(
                {r["resource"] for r in phase["resources"]}
            )
            assert [
                (r["resource"], r["service_time"], r["offset"])
                for r in record["timing"]["resources"]
            ] == [
                (r["resource"], r["service_time_s"], r["offset_s"])
                for r in phase["resources"]
            ]
            for r in record["timing"]["resources"]:
                services[r["resource"]] += r["service_time"]
                resource_users[r["resource"]].add(iid)
        for candidate in schedule["finite_candidates"]:
            finite = candidate["result"]
            assert all(s <= finite["makespan_s"] + 1e-15 for s in services.values())
            for resource, users in finite["resource_orders"]:
                assert (
                    len(users) == len(set(users))
                    and set(users) == resource_users[resource]
                )
        for summary in native["source_pipeline"]["grid_summaries"]:
            assert all(
                isclose(r["service_time"], services[r["resource"]], rel_tol=1e-12)
                for r in summary["timing"]["resources"]
            )
        row.update(
            logical_ii_s=schedule["best_logical_ii_s"],
            combined_ii_s=schedule["best_combined_ii_s"],
            search_complete=schedule["search_complete"],
            kernel_body_s=payload["results"]["kernel_body_latency"]["seconds"],
            finite_candidates=[
                {
                    "name": c["periodic_witness"],
                    "makespan_s": c["result"]["makespan_s"],
                    "anchors": c["result"]["anchor_times_s"],
                }
                for c in schedule["finite_candidates"]
            ],
            phase_count=len(phases),
            finite_instances=len(instances),
            timing_owners=len(timings),
            metadata_zero_count=len(costs["metadata_zero_phase_ids"]),
            phase_coverage=dict(
                Counter(c["disposition"] for c in costs["phase_coverage"])
            ),
            static_contexts=len(costs["static_cost_contexts"]),
            residency=native["source_pipeline"]["source_residency"],
            grid=native["source_pipeline"]["grid_summaries"][0]["grid"],
            profile_sha256=hashlib.sha256(
                (directory / "profile.json").read_bytes()
            ).hexdigest(),
            services_s=dict(services),
            assumptions=native["assumptions"],
        )
        rows.append(row)
    result = {
        "scope": "source-only official-cost pipeline; not CUPTI accuracy evidence",
        "cases": rows,
        "source_hashes": hashes,
        "source_archive_sha256": hashlib.sha256(
            args.source_archive.read_bytes()
        ).hexdigest(),
        "regression_manifest": str(args.regression),
        "regression_sha256": hashlib.sha256(args.regression.read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                r["case"]: {
                    k: r.get(k)
                    for k in ("status", "kernel_body_s", "logical_ii_s", "error_code")
                }
                for r in rows
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
