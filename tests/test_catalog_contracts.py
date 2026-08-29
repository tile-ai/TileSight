from __future__ import annotations

import dataclasses
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tests.catalog_coverage import covers_catalog_rules
from tilesight_for_tilelang.catalog.types import FallbackPolicy, TestEvidenceKind


def _registry_with_replacement(registry, replacement):
    from tilesight_for_tilelang.catalog.registry import CatalogBuilder

    builder = CatalogBuilder()
    for group in (
        registry.fields(),
        registry.components(),
        registry.surfaces(),
        registry.rule_families(),
        registry.tests(),
        registry.rules(),
        registry.gates(),
        registry.relations(),
        registry.coverages(),
    ):
        builder.extend(
            replacement if item.id == replacement.id else item for item in group
        )
    return builder.freeze()


class CatalogMetadataContractTest(unittest.TestCase):
    @covers_catalog_rules(
        test_id="TEST.SEM.REGISTERED_SURFACES.001",
        rule_ids=("SEM.COVERAGE.REGISTERED_SURFACES.002",),
        expected_policy=FallbackPolicy.REJECT,
        evidence_kind=TestEvidenceKind.SYNTHETIC_POSITIVE,
    )
    def test_all_builtin_semantic_surfaces_have_live_handlers(self):
        from tilesight_for_tilelang.catalog import build_stage_a_catalog
        from tilesight_for_tilelang.semantic_handler_registry import (
            registered_semantic_tileop_names,
        )

        registry = build_stage_a_catalog()
        selected = {
            selector.value
            for surface in registry.surfaces()
            if surface.id.startswith("TL.SEM.")
            for selector in surface.selectors
        }
        self.assertEqual(selected, set(registered_semantic_tileop_names()))

    def test_stage_a_baseline_is_closed_and_deterministic(self):
        from tilesight_for_tilelang.catalog import (
            build_stage_a_catalog,
            validate_stage_a_baseline,
        )

        first = build_stage_a_catalog()
        second = build_stage_a_catalog()
        report = validate_stage_a_baseline(first)
        self.assertTrue(report.valid, report.issues)
        self.assertEqual(first.snapshot_digest, second.snapshot_digest)
        self.assertEqual(first.snapshot_payload(), second.snapshot_payload())
        self.assertGreaterEqual(len(first.surfaces()), 10)
        self.assertGreaterEqual(len(first.components()), 5)
        self.assertEqual(len(first.rule_families()), 10)
        self.assertGreaterEqual(len(first.rules()), 5)

    def test_checked_in_snapshot_roundtrips_and_matches_runtime_catalog(self):
        from tilesight_for_tilelang.catalog import (
            build_stage_a_catalog,
            load_catalog_snapshot,
        )

        path = (
            REPO_ROOT
            / "tests"
            / "fixtures"
            / "catalog"
            / ("stage-a-tilelang-v0.1.12-hopper.json")
        )
        snapshot = load_catalog_snapshot(path)
        registry = build_stage_a_catalog()
        self.assertEqual(snapshot.payload, registry.snapshot_payload())
        self.assertEqual(snapshot.snapshot_digest, f"sha256:{registry.snapshot_digest}")
        self.assertEqual(snapshot.source_snapshot_digest, snapshot.snapshot_digest)
        self.assertEqual(snapshot.source_catalog_schema_version, "1.0")

    def test_snapshot_loader_rejects_unknown_major_and_digest_damage(self):
        from tempfile import TemporaryDirectory

        from tilesight_for_tilelang.catalog import (
            CatalogSnapshotError,
            build_stage_a_catalog,
            load_catalog_snapshot,
        )

        registry = build_stage_a_catalog()
        valid = {
            "catalog_schema_version": "1.0",
            "snapshot_digest": f"sha256:{registry.snapshot_digest}",
            "payload": registry.snapshot_payload(),
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            damaged = dict(valid)
            damaged["snapshot_digest"] = "sha256:" + "0" * 64
            path.write_text(json.dumps(damaged), encoding="utf-8")
            with self.assertRaisesRegex(CatalogSnapshotError, "digest mismatch"):
                load_catalog_snapshot(path)
            unknown = json.loads(json.dumps(valid))
            unknown["catalog_schema_version"] = "2.0"
            unknown["payload"]["catalog_schema_version"] = "2.0"
            from tilesight_for_tilelang.contracts import content_digest

            unknown["snapshot_digest"] = f"sha256:{content_digest(unknown['payload'])}"
            path.write_text(json.dumps(unknown), encoding="utf-8")
            with self.assertRaisesRegex(
                CatalogSnapshotError, "unsupported catalog schema major"
            ):
                load_catalog_snapshot(path)

    def test_migrated_snapshot_reports_source_and_current_digests_separately(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import tilesight_for_tilelang.catalog.snapshot as snapshot_module
        from tilesight_for_tilelang.contracts import content_digest

        payload = {"catalog_schema_version": "1.0", "value": "before"}
        source_digest = f"sha256:{content_digest(payload)}"
        envelope = {
            "catalog_schema_version": "1.0",
            "snapshot_digest": source_digest,
            "payload": payload,
        }
        migrators = vars(snapshot_module)["_MIGRATORS"]
        with (
            TemporaryDirectory() as directory,
            patch.object(snapshot_module, "CATALOG_SCHEMA_VERSION", "1.1"),
            patch.dict(migrators, {}, clear=True),
        ):

            @snapshot_module.register_payload_migrator("1.0")
            def migrate(value):
                return {
                    **value,
                    "catalog_schema_version": "1.1",
                    "value": "after",
                }

            path = Path(directory) / "snapshot.json"
            path.write_text(json.dumps(envelope), encoding="utf-8")
            migrated = snapshot_module.load_catalog_snapshot(path)
            self.assertEqual(migrated.source_snapshot_digest, source_digest)
            self.assertEqual(migrated.source_catalog_schema_version, "1.0")
            self.assertEqual(migrated.catalog_schema_version, "1.1")
            self.assertEqual(
                migrated.snapshot_digest,
                f"sha256:{content_digest(migrated.payload)}",
            )
            self.assertNotEqual(
                migrated.snapshot_digest,
                migrated.source_snapshot_digest,
            )

    def test_metadata_contracts_are_frozen_and_strict(self):
        from tilesight_for_tilelang.catalog import build_stage_a_catalog
        from tilesight_for_tilelang.catalog.types import FallbackPolicy

        registry = build_stage_a_catalog()
        surface = registry.get_surface("TL.SEM.GEMM.V1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            surface.id = "TL.SEM.FORGED.V1"
        with self.assertRaises(TypeError):
            replace(surface, fallback=FallbackPolicy.REJECT.value)
        field = registry.fields()[0]
        with self.assertRaisesRegex(ValueError, "major.minor"):
            replace(field, added_in_catalog_schema="future")
        with self.assertRaisesRegex(ValueError, "after the active"):
            replace(field, added_in_catalog_schema="1.1")

    def test_provider_authority_and_metadata_are_single_source(self):
        from tilesight_for_tilelang.catalog import (
            build_stage_a_catalog,
            validate_catalog,
        )

        registry = build_stage_a_catalog()
        surface = registry.get_surface("TL.PHY.HOPPER.TMA.V1")
        duplicate = replace(
            surface.selectors[1],
            provider_symbol=surface.selectors[0].provider_symbol,
        )
        malformed = replace(surface, selectors=(surface.selectors[0], duplicate))
        report = validate_catalog(_registry_with_replacement(registry, malformed))
        self.assertIn(
            "CATALOG_SELECTOR_PROVIDER_OWNER_DUPLICATE",
            {item.code for item in report.issues},
        )
        repeated = replace(surface, selectors=(surface.selectors[0],) * 2)
        repeated_codes = {
            item.code
            for item in validate_catalog(
                _registry_with_replacement(registry, repeated)
            ).issues
        }
        self.assertIn("CATALOG_SELECTOR_OWNER_DUPLICATE", repeated_codes)
        self.assertIn("CATALOG_SELECTOR_PROVIDER_OWNER_DUPLICATE", repeated_codes)
        mismatched = replace(
            surface,
            canonical_fingerprint_families=("tma.forged",),
        )
        report = validate_catalog(_registry_with_replacement(registry, mismatched))
        self.assertIn(
            "CATALOG_SELECTOR_PROVIDER_METADATA_MISMATCH",
            {item.code for item in report.issues},
        )

    @covers_catalog_rules(
        test_id="TEST.SEM.REGISTERED_SURFACES.NEGATIVE.001",
        rule_ids=("SEM.COVERAGE.REGISTERED_SURFACES.002",),
        expected_policy=FallbackPolicy.REJECT,
        evidence_kind=TestEvidenceKind.SYNTHETIC_NEGATIVE,
    )
    def test_surface_output_and_coverage_closures_fail_closed(self):
        from unittest.mock import patch

        import tilesight_for_tilelang.semantic_handler_registry as handler_registry
        from tilesight_for_tilelang.catalog import (
            build_stage_a_catalog,
            validate_catalog,
        )

        registry = build_stage_a_catalog()
        gemm = registry.get_surface("TL.SEM.GEMM.V1")
        malformed = replace(
            gemm,
            emitted_fact_kinds=(*gemm.emitted_fact_kinds, "semantic.forged"),
        )
        codes = {
            item.code
            for item in validate_catalog(
                _registry_with_replacement(registry, malformed)
            ).issues
        }
        self.assertIn("CATALOG_SURFACE_FACT_KIND_UNKNOWN", codes)
        self.assertIn("CATALOG_SURFACE_OUTPUT_UNPRODUCED", codes)

        gemm_component = registry.get_component("SEM.DECODER.GEMM.V1")
        incomplete_provider = replace(
            gemm_component,
            emits=tuple(
                item
                for item in gemm_component.emits
                if item != "semantic.operation.contraction"
            ),
        )
        self.assertIn(
            "CATALOG_SURFACE_OUTPUT_UNPRODUCED",
            {
                item.code
                for item in validate_catalog(
                    _registry_with_replacement(registry, incomplete_provider)
                ).issues
            },
        )

        missing_provider_output = replace(
            gemm,
            emitted_fact_kinds=tuple(
                item
                for item in gemm.emitted_fact_kinds
                if item != "semantic.mma_lowering_policy"
            ),
        )
        self.assertIn(
            "CATALOG_SURFACE_OUTPUT_UNDECLARED",
            {
                item.code
                for item in validate_catalog(
                    _registry_with_replacement(registry, missing_provider_output)
                ).issues
            },
        )

        handlers = vars(handler_registry)["_HANDLERS"]
        without_fill_handler = {
            name: handler
            for name, handler in handlers.items()
            if name != "tl.tileop.fill"
        }
        with patch.dict(handlers, without_fill_handler, clear=True):
            missing_handler_report = validate_catalog(registry)
        self.assertIn(
            "SELECTOR.TL.SEM.FILL.CALL.V1",
            {
                item.object_id
                for item in missing_handler_report.issues
                if item.code == "CATALOG_SELECTOR_PROVIDER_INVALID"
            },
        )

        rule = registry.get_rule("SEM.COVERAGE.REGISTERED_SURFACES.002")
        without_fill = replace(
            rule,
            tilelang_surface_ids=tuple(
                item for item in rule.tilelang_surface_ids if item != "TL.SEM.FILL.V1"
            ),
        )
        issues = validate_catalog(
            _registry_with_replacement(registry, without_fill)
        ).issues
        self.assertIn(
            "TL.SEM.FILL.V1",
            {
                item.object_id
                for item in issues
                if item.code == "CATALOG_SURFACE_TEST_OR_GATE_MISSING"
            },
        )
        positive_only = replace(rule, test_ids=("TEST.SEM.REGISTERED_SURFACES.001",))
        self.assertIn(
            "CATALOG_RULE_NEGATIVE_TEST_MISSING",
            {
                item.code
                for item in validate_catalog(
                    _registry_with_replacement(registry, positive_only)
                ).issues
            },
        )

    def test_relation_evidence_gate_must_cover_both_endpoints(self):
        from tilesight_for_tilelang.catalog import (
            build_stage_a_catalog,
            validate_catalog,
        )

        registry = build_stage_a_catalog()
        relation = registry.get_relation("REL.TL.TMA_COPY.TMA.HOPPER.V1")
        malformed = replace(relation, evidence_gate_ids=("GATE.H200.GEMM.V1",))
        report = validate_catalog(_registry_with_replacement(registry, malformed))
        self.assertIn(
            "CATALOG_RELATION_GATE_ENDPOINT_MISSING",
            {item.code for item in report.issues},
        )

    def test_relation_predicate_uses_the_versioned_field_registry(self):
        from tilesight_for_tilelang.catalog import (
            build_stage_a_catalog,
            validate_catalog,
        )
        from tilesight_for_tilelang.catalog.registry import CatalogBuilder
        from tilesight_for_tilelang.catalog.types import (
            EvidenceStage,
            PredicateOperator,
            RelationPredicate,
        )

        registry = build_stage_a_catalog()
        relation = registry.get_relation("REL.TL.GEMM.WGMMA.HOPPER.V1")
        bad_condition = RelationPredicate(
            "FIELD.ANALYSIS.TARGET_ARCH.V1",
            PredicateOperator.EQ,
            90,
            EvidenceStage.ANALYSIS_INPUT,
        )
        malformed = replace(relation, condition=bad_condition)
        builder = CatalogBuilder()
        builder.extend(
            malformed if item.id == relation.id else item
            for group in (
                registry.fields(),
                registry.components(),
                registry.surfaces(),
                registry.rule_families(),
                registry.tests(),
                registry.rules(),
                registry.gates(),
                registry.relations(),
                registry.coverages(),
            )
            for item in group
        )
        report = validate_catalog(builder.freeze())
        self.assertIn(
            "CATALOG_RELATION_VALUE_TYPE_INVALID",
            {item.code for item in report.issues},
        )

    def test_executable_selector_payload_is_part_of_snapshot(self):
        from tilesight_for_tilelang.catalog import build_stage_a_catalog

        payload = build_stage_a_catalog().snapshot_payload()
        selectors = {item["id"]: item for item in payload["selector_runtime_payloads"]}
        wgmma = selectors["SELECTOR.TL.PHY.HOPPER.WGMMA.V1"]
        self.assertEqual(
            wgmma["provider_object"]["object_kind"],
            "artifact_pattern_provider",
        )
        self.assertIn("wgmma_", wgmma["provider_object"]["pattern"])
        self.assertEqual(
            wgmma["provider_object"]["surface_id"],
            "TL.PHY.HOPPER.WGMMA.V1",
        )
        semantic = selectors["SELECTOR.TL.SEM.GEMM.CALL.V1"]
        self.assertIn("tl.tileop.gemm", semantic["provider_values"])

    def test_surface_impact_query_is_bidirectional(self):
        from tilesight_for_tilelang.catalog import build_stage_a_catalog

        registry = build_stage_a_catalog()
        impact = registry.impact_for_surface("TL.SEM.GEMM.V1")
        self.assertIn("TL.PHY.HOPPER.WGMMA.V1", impact.surface_ids)
        self.assertIn("SEM.DECODER.GEMM.V1", impact.component_ids)
        self.assertIn("SCH.PHASE_ORIGIN.CANONICAL.001", impact.rule_ids)
        self.assertIn("TEST.SCH.PHASE_ORIGIN.001", impact.test_ids)
        self.assertIn("GATE.H200.GEMM.V1", impact.gate_ids)
        reverse = registry.impact_for_surface("TL.PHY.HOPPER.WGMMA.V1")
        self.assertIn("TL.SEM.GEMM.V1", reverse.surface_ids)
        self.assertIn("COVERAGE.H200.PERSISTENT_ATTENTION.V1", reverse.coverage_ids)

    def test_rule_test_decorator_claims_match_catalog(self):
        from tests.catalog_coverage import validate_registered_test_claims
        from tilesight_for_tilelang.catalog import build_stage_a_catalog

        errors = validate_registered_test_claims(build_stage_a_catalog())
        self.assertEqual(errors, ())

    def test_catalog_rejects_unknown_reference_without_hiding_known_objects(self):
        from tilesight_for_tilelang.catalog import (
            build_stage_a_catalog,
            validate_catalog,
        )
        from tilesight_for_tilelang.catalog.registry import CatalogBuilder

        registry = build_stage_a_catalog()
        relation = registry.relations()[0]
        malformed = replace(relation, target_ids=("TL.PHY.HOPPER.UNKNOWN.V1",))
        builder = CatalogBuilder()
        for group in (
            registry.fields(),
            registry.components(),
            registry.surfaces(),
            registry.rule_families(),
            registry.tests(),
            registry.rules(),
            registry.gates(),
            registry.relations(),
            registry.coverages(),
        ):
            builder.extend(
                malformed if item.id == relation.id else item for item in group
            )
        report = validate_catalog(builder.freeze())
        self.assertFalse(report.valid)
        self.assertIn(
            "CATALOG_RELATION_ENDPOINT_UNKNOWN",
            {item.code for item in report.issues},
        )
        self.assertEqual(
            builder.freeze().get_surface("TL.SEM.GEMM.V1").id,
            "TL.SEM.GEMM.V1",
        )


if __name__ == "__main__":
    unittest.main()
