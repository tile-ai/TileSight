"""Regenerate serialized vNext Phase 0 contract fixtures.

This is deliberately not a test module. Run it from the repository root after an
intentional schema change, then review and update the manifest digests.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

OUTPUT_DIR = Path(__file__).parent / "fixtures" / "vnext-phase0" / "generated"


def _write(name: str, value: object) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / name).write_text(
        json.dumps(value, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def main() -> int:
    from tests.test_vnext_phase0_contracts import _valid_bundle
    from tilesight_for_tilelang.vnext_codec import _encode
    from tilesight_for_tilelang.vnext_schema import (
        CandidateScheduleAction,
        DependencyDerivationEvidence,
        DerivedEvidenceRecord,
        LogicalMultiplicityEvidence,
        PhaseGroupingEvidence,
        ResolvedDependency,
        ResolvedExecutionRegion,
    )

    valid = _valid_bundle()
    dropped_semantic_action = replace(valid, candidate_actions=())
    derived_expression = replace(
        valid.semantic.expressions[0],
        source=replace(valid.semantic.expressions[0].source, kind="enriched_fact"),
    )
    invalid_purity = replace(
        valid,
        semantic=replace(valid.semantic, expressions=(derived_expression,)),
    )

    root = replace(
        valid.resolved_schedule.execution_regions[0],
        child_ids=("resolved:duplicate-owner",),
    )
    duplicate_owner = ResolvedExecutionRegion(
        "resolved:duplicate-owner",
        "physical_only",
        root.id,
        phase_ids=("phase:add",),
    )
    invalid_topology = replace(
        valid,
        resolved_schedule=replace(
            valid.resolved_schedule,
            execution_regions=(
                root,
                valid.resolved_schedule.execution_regions[1],
                duplicate_owner,
            ),
        ),
    )

    lane = replace(
        valid.physical_overlay.lane_mappings[0],
        layout_mapping_id="layout:missing",
    )
    invalid_separation = replace(
        valid,
        physical_overlay=replace(valid.physical_overlay, lane_mappings=(lane,)),
    )

    invalid_identity = replace(
        valid,
        semantic=replace(
            valid.semantic,
            operations=(replace(valid.semantic.operations[0], stable_id=""),),
        ),
    )
    invalid_lane_axis = replace(
        valid,
        physical_overlay=replace(
            valid.physical_overlay,
            lane_mappings=(
                replace(
                    valid.physical_overlay.lane_mappings[0],
                    lanes_per_axis=(("axis:missing", 128),),
                ),
            ),
        ),
    )

    loop_proof = DerivedEvidenceRecord(
        "evidence:fake-loop",
        "fixture-dependency-analyzer",
        "1",
        ("op:add",),
        DependencyDerivationEvidence(
            ("op:add",), ("op:add",), "loop_carried", 1, "exact"
        ),
        1.0,
    )
    fake_loop_region = replace(
        valid.resolved_schedule.execution_regions[0], kind="loop"
    )
    fake_loop_dependency = ResolvedDependency(
        "dependency:fake-loop",
        "phase:add",
        "phase:add",
        "loop_carried",
        (loop_proof.id,),
        1,
    )
    invalid_loop_context = replace(
        valid,
        derived_evidence=(loop_proof,),
        resolved_schedule=replace(
            valid.resolved_schedule,
            execution_regions=(
                fake_loop_region,
                valid.resolved_schedule.execution_regions[1],
            ),
            dependencies=(fake_loop_dependency,),
        ),
    )

    second_action = CandidateScheduleAction(
        "action:root-region",
        ("region:root",),
        requested_completion_semantics="synchronous",
        producer_id="fixture_candidate_analyzer",
        producer_version="1",
    )
    padded_proof = DerivedEvidenceRecord(
        "evidence:padded-grouping",
        "fixture-grouping-analyzer",
        "1",
        ("op:add", "axis:i", "region:root"),
        LogicalMultiplicityEvidence((128,), 128, ("op:add",), ("axis:i",), "exact"),
        1.0,
    )
    grouping = PhaseGroupingEvidence(
        "grouping:padded",
        ("action:add", second_action.id),
        (),
        (padded_proof.id,),
        "explicit_sequence",
        valid.semantic.operations[0].source,
        "fixture-grouping-analyzer",
        "1",
    )
    grouped_phase = replace(
        valid.resolved_schedule.phases[0],
        candidate_action_ids=("action:add", second_action.id),
        grouping_evidence_ids=(grouping.id,),
    )
    invalid_padded_grouping = replace(
        valid,
        derived_evidence=(padded_proof,),
        candidate_actions=(*valid.candidate_actions, second_action),
        phase_grouping_evidence=(grouping,),
        resolved_schedule=replace(
            valid.resolved_schedule,
            phases=(grouped_phase,),
            consumed_action_ids=("action:add", second_action.id),
            consumed_grouping_evidence_ids=(grouping.id,),
        ),
    )
    invalid_legacy_schema = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.22"),
    )
    invalid_previous_schema = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.23"),
    )
    invalid_older_schema = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.24"),
    )
    invalid_previous_schema_125 = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.25"),
    )
    invalid_immediate_previous_schema = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.26"),
    )
    invalid_immediate_previous_schema_127 = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.27"),
    )
    invalid_immediate_previous_schema_128 = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.28"),
    )
    invalid_immediate_previous_schema_129 = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.29"),
    )
    invalid_immediate_previous_schema_130 = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.30"),
    )
    invalid_immediate_previous_schema_131 = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.31"),
    )
    invalid_immediate_previous_schema_132 = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.32"),
    )
    invalid_immediate_previous_schema_133 = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.33"),
    )
    invalid_immediate_previous_schema_134 = replace(
        valid,
        semantic=replace(valid.semantic, schema_version="1.34"),
    )

    for name, bundle in (
        ("vnext-valid-minimal.json", valid),
        ("vnext-invalid-purity.json", invalid_purity),
        ("vnext-invalid-topology.json", invalid_topology),
        ("vnext-invalid-layer-separation.json", invalid_separation),
        ("vnext-invalid-dropped-action.json", dropped_semantic_action),
        ("vnext-invalid-identity.json", invalid_identity),
        ("vnext-invalid-lane-axis.json", invalid_lane_axis),
        ("vnext-invalid-loop-context.json", invalid_loop_context),
        ("vnext-invalid-padded-grouping.json", invalid_padded_grouping),
        ("vnext-invalid-legacy-schema-1.22.json", invalid_legacy_schema),
        ("vnext-invalid-previous-schema-1.23.json", invalid_previous_schema),
        (
            "vnext-invalid-immediate-previous-schema-1.24.json",
            invalid_older_schema,
        ),
        (
            "vnext-invalid-immediate-previous-schema-1.25.json",
            invalid_previous_schema_125,
        ),
        (
            "vnext-invalid-immediate-previous-schema-1.26.json",
            invalid_immediate_previous_schema,
        ),
        (
            "vnext-invalid-immediate-previous-schema-1.27.json",
            invalid_immediate_previous_schema_127,
        ),
        (
            "vnext-invalid-immediate-previous-schema-1.28.json",
            invalid_immediate_previous_schema_128,
        ),
        (
            "vnext-invalid-immediate-previous-schema-1.29.json",
            invalid_immediate_previous_schema_129,
        ),
        (
            "vnext-invalid-immediate-previous-schema-1.30.json",
            invalid_immediate_previous_schema_130,
        ),
        (
            "vnext-invalid-immediate-previous-schema-1.31.json",
            invalid_immediate_previous_schema_131,
        ),
        (
            "vnext-invalid-immediate-previous-schema-1.32.json",
            invalid_immediate_previous_schema_132,
        ),
        (
            "vnext-invalid-immediate-previous-schema-1.33.json",
            invalid_immediate_previous_schema_133,
        ),
        (
            "vnext-invalid-immediate-previous-schema-1.34.json",
            invalid_immediate_previous_schema_134,
        ),
    ):
        # Negative fixtures intentionally bypass the public encoder. The public
        # boundary rejects invalid bundles before persistence.
        _write(name, _encode(bundle))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
