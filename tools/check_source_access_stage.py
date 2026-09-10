"""Verify source access/work evidence, without generating or timing a kernel."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from tilesight_for_tilelang.access_relations import AccessRelationIndex, AccessUseIndex
from tilesight_for_tilelang.vnext_codec import (
    decode_analysis_plan_bundle,
    encode_analysis_plan_bundle,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    path = args.directory / "bundle.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    bundle = decode_analysis_plan_bundle(payload)
    assert encode_analysis_plan_bundle(bundle) == payload
    uses = AccessUseIndex(bundle.semantic)
    relations = AccessRelationIndex(bundle.semantic, uses)
    work = json.loads((args.directory / "facts.json").read_text(encoding="utf-8"))[
        "work"
    ]
    actions = {a.id: a for a in bundle.candidate_actions}
    op_owner = {
        oid: p
        for p in bundle.resolved_schedule.phases
        for aid in p.candidate_action_ids
        for oid in actions[aid].operation_ids
    }
    contractions = []
    groups = defaultdict(float)
    for operation in work["interpreted_operations"]:
        compute = operation["compute"]["value"]
        if compute is None or compute["kind"] != "contraction":
            continue
        attrs = dict(compute["attrs"])
        phase = op_owner[operation["operation_id"]]
        shape = tuple(attrs["tl.work.shape"])
        repetitions = compute["flops"] / (2 * shape[0] * shape[1] * shape[2])
        groups[(phase.actor_id, shape)] += repetitions
        contractions.append(
            {
                "operation_id": operation["operation_id"],
                "phase_id": phase.id,
                "actor_id": phase.actor_id,
                "shape": shape,
                "repetitions": repetitions,
                "flops": compute["flops"],
            }
        )
    output = {
        "scope": "source Work and dependency facts only; NOT an asynchronous pipeline completion gate",
        "bundle_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "strict_roundtrip": True,
        "header_uses": [
            asdict(u)
            for a in bundle.semantic.accesses
            for u in uses.uses(a.id)
            if u.role == "loop_bound"
        ],
        "contraction_operations": contractions,
        "contraction_repetitions": [
            {"actor_id": a, "shape": s, "repetitions": n}
            for (a, s), n in groups.items()
        ],
        "compute_statuses": dict(
            Counter(op["compute"]["status"] for op in work["interpreted_operations"])
        ),
        "access_statuses": dict(
            Counter(op["access"]["status"] for op in work["interpreted_operations"])
        ),
        # Save all proven same-storage disjoint pairs; no buffer display-name filter.
        "disjoint_relations": [
            asdict(relations.compare(a.id, b.id))
            for i, a in enumerate(bundle.semantic.accesses)
            for b in bundle.semantic.accesses[i + 1 :]
            if a.buffer_id == b.buffer_id
            and relations.compare(a.id, b.id).relation == "disjoint"
        ],
    }
    (args.directory / "access-work-gate.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in output.items()
                if k
                not in {"header_uses", "contraction_operations", "disjoint_relations"}
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
