"""Compare frozen GQA profiles; reuse CUPTI only with unchanged TIR and inputs."""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for case in ("8192", "16384", "softcap"):
        before_dir, after_dir = [
            root / ("result-" + case) for root in (args.before, args.after)
        ]
        before, after = [
            read(root / "profile.json") for root in (before_dir, after_dir)
        ]
        old_gate, new_gate = [
            read(root / "gate.json") for root in (before_dir, after_dir)
        ]
        identity_fields = (
            "source_sha256",
            "tir_sha256",
            "tileops_revision",
            "tilesight_revision",
            "specialization",
            "input_values",
            "function",
        )
        assert all(old_gate[k] == new_gate[k] for k in identity_fields)
        assert old_gate["status"] == new_gate["status"] == "complete"
        old, new = [p["tilesight_periodic"]["source_pipeline"] for p in (before, after)]
        # Fresh captures can change stable provenance identities. Retain their
        # digests; compare every explicit structural field rather than hiding them.
        provenance_changes = {}
        for projection, provenance_keys in (
            ("finite_projection", {"semantic_digest", "synchronization_digest"}),
            ("periodic_projection", {"projection_digest"}),
        ):
            left, right = old["costs"][projection], new["costs"][projection]
            assert left.keys() == right.keys()
            for key in left:
                if key in provenance_keys:
                    provenance_changes[projection + "." + key] = [left[key], right[key]]
                else:
                    assert left[key] == right[key], (projection, key)
        old_phases = {
            p["phase_id"]: p for p in old["costs"]["operation_cost"]["phases"]
        }
        changed = []
        combined = {p["phase_id"]: p for p in new["costs"]["phase_timings"]}
        for phase in new["costs"]["operation_cost"]["phases"]:
            previous = old_phases[phase["phase_id"]]
            if phase == previous:
                continue
            conversions = []
            for operation in phase["operations"]:
                attrs = dict(operation["source_attrs"])
                if "tl.work.copy_conversion" not in attrs:
                    continue
                detail = dict(attrs["tl.work.copy_conversion"])
                bindings = operation["bindings"]
                assert len(bindings) == 1 and bindings[0]["op_class"] == "cast"
                assert (
                    bindings[0]["count"]
                    == detail["base_elements"] * detail["execution_multiplier"]
                )
                assert bindings[0]["semantic_flops"] == 0
                assert phase["confidence"] == "low"
                conversions.append(
                    {
                        "operation_id": operation["semantic_operation_id"],
                        "conversion": detail,
                        "bindings": bindings,
                    }
                )
            assert conversions, "non-conversion operation cost changed"
            changed.append(
                {
                    "phase_id": phase["phase_id"],
                    "before_latency_s": previous["latency_s"],
                    "after_latency_s": phase["latency_s"],
                    "conversions": conversions,
                    "combined_timing": combined[phase["phase_id"]],
                }
            )
        assert changed
        rows.append(
            {
                "case": case,
                "identity": {k: new_gate[k] for k in identity_fields},
                "before_profile_sha256": hashlib.sha256(
                    (before_dir / "profile.json").read_bytes()
                ).hexdigest(),
                "after_profile_sha256": hashlib.sha256(
                    (after_dir / "profile.json").read_bytes()
                ).hexdigest(),
                "topology_unchanged": True,
                "provenance_digests": provenance_changes,
                "changed_compute_phases": changed,
                "before_logical_ii_s": old["best_logical_ii_s"],
                "after_logical_ii_s": new["best_logical_ii_s"],
                "before_finite_cta_s": old["finite_candidates"][0]["result"][
                    "makespan_s"
                ],
                "after_finite_cta_s": new["finite_candidates"][0]["result"][
                    "makespan_s"
                ],
                "before_kernel_s": before["results"]["kernel_body_latency"]["seconds"],
                "after_kernel_s": after["results"]["kernel_body_latency"]["seconds"],
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "scope": "typed-copy correction; no new runtime measurement",
                "cases": rows,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    for row in rows:
        print(
            json.dumps(
                {
                    k: v
                    for k, v in row.items()
                    if k not in {"identity", "changed_compute_phases"}
                }
            )
        )


if __name__ == "__main__":
    main()
