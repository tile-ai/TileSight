from __future__ import annotations

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from tilesight_for_tilelang.call_semantics import (
    DEFAULT_CALL_SEMANTIC_REGISTRY,
    CallSemanticDisposition,
    CallSemanticRegistry,
    ExternBoundaryReview,
)
from tilesight_for_tilelang.catalog import build_stage_a_catalog
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.lowering.components import builtin_work_component_registry


def _opaque_call(operator: str) -> dict:
    return {
        "id": "call:0001",
        "occurrence_ids": ["occ:body.preorder[0001]"],
        "call_surface_id": None,
        "operator_identity": operator,
        "callee_identity": operator,
        "effect_set": ["opaque"],
        "resolution": "opaque",
    }


def _context(operator: str) -> dict:
    descriptor = next(
        item
        for item in DEFAULT_CALL_SEMANTIC_REGISTRY.descriptors
        if item.operator_identity == operator and item.accepted_match_context_payloads
    )
    return json.loads(descriptor.accepted_match_context_payloads[0])


class CallSemanticRegistryStageBTests(unittest.TestCase):
    def test_default_registry_is_order_independent(self) -> None:
        descriptors = DEFAULT_CALL_SEMANTIC_REGISTRY.descriptors
        reordered = CallSemanticRegistry(tuple(reversed(descriptors)))
        self.assertEqual(
            DEFAULT_CALL_SEMANTIC_REGISTRY.snapshot_payload(),
            reordered.snapshot_payload(),
        )

    def test_exact_resolution_replaces_opaque_semantics(self) -> None:
        call = _opaque_call("tirx.rsqrt")
        resolution = DEFAULT_CALL_SEMANTIC_REGISTRY.resolve(
            call,
            match_context=_context("tirx.rsqrt"),
            source_occurrence_digest=content_digest(call),
        )
        self.assertIsNotNone(resolution)
        assert resolution is not None
        self.assertEqual(
            resolution.semantic_disposition, CallSemanticDisposition.MODELED
        )
        self.assertEqual(resolution.work_kind, "pointwise")
        self.assertEqual(resolution.operation_histogram, (("sfu", 1),))
        normalized = dict(resolution.normalized_call_payload)
        self.assertEqual(normalized["resolution"], "exact")
        self.assertEqual(normalized["effect_set"], ["sfu"])

    def test_zero_match_remains_unresolved(self) -> None:
        self.assertIsNone(
            DEFAULT_CALL_SEMANTIC_REGISTRY.resolve(
                _opaque_call("tirx.future_intrinsic"),
                match_context=_context("tirx.rsqrt"),
                source_occurrence_digest="0" * 64,
            )
        )

    def test_overlapping_descriptors_fail_as_ambiguous(self) -> None:
        descriptor = next(
            item
            for item in DEFAULT_CALL_SEMANTIC_REGISTRY.descriptors
            if item.operator_identity == "tirx.rsqrt"
        )
        overlapping = replace(descriptor, surface_id="TIRX.CALL.RSQRT.OVERLAP.V1")
        registry = CallSemanticRegistry((descriptor, overlapping))
        with self.assertRaisesRegex(ValueError, "DAG_CALL_SEMANTIC_AMBIGUOUS"):
            registry.resolve(
                _opaque_call("tirx.rsqrt"),
                match_context=_context("tirx.rsqrt"),
                source_occurrence_digest="0" * 64,
            )

    def test_same_name_with_unreviewed_signature_does_not_match(self) -> None:
        context = _context("tirx.rsqrt")
        context["argument_expressions"] = []
        self.assertIsNone(
            DEFAULT_CALL_SEMANTIC_REGISTRY.resolve(
                _opaque_call("tirx.rsqrt"),
                match_context=context,
                source_occurrence_digest="0" * 64,
            )
        )

    def test_exact_source_effect_must_equal_descriptor(self) -> None:
        call = _opaque_call("tirx.rsqrt")
        call.update(
            {
                "call_surface_id": "TIRX.CALL.RSQRT.V1",
                "effect_set": ["pure_arithmetic"],
                "resolution": "exact",
            }
        )
        with self.assertRaisesRegex(ValueError, "contradicts its descriptor"):
            DEFAULT_CALL_SEMANTIC_REGISTRY.resolve(
                call,
                match_context=_context("tirx.rsqrt"),
                source_occurrence_digest="0" * 64,
            )

    def test_registry_snapshot_changes_with_descriptor_contract(self) -> None:
        descriptors = DEFAULT_CALL_SEMANTIC_REGISTRY.descriptors
        original = descriptors[0]
        changed = replace(original, descriptor_version="2")
        registry = CallSemanticRegistry((changed, *descriptors[1:]))
        self.assertNotEqual(
            DEFAULT_CALL_SEMANTIC_REGISTRY.snapshot_payload()["snapshot_digest"],
            registry.snapshot_payload()["snapshot_digest"],
        )

    def test_every_surface_has_a_central_reverse_impact_chain(self) -> None:
        catalog = build_stage_a_catalog()
        component_descriptors = builtin_work_component_registry().descriptors()
        impacts = DEFAULT_CALL_SEMANTIC_REGISTRY.maintenance_impacts
        self.assertEqual(
            {item.surface_id for item in impacts},
            {item.surface_id for item in DEFAULT_CALL_SEMANTIC_REGISTRY.descriptors},
        )
        for descriptor in DEFAULT_CALL_SEMANTIC_REGISTRY.descriptors:
            impact = catalog.impact_for_call_surface(descriptor.surface_id)
            self.assertEqual(impact.descriptor_digest, descriptor.digest)
            self.assertTrue(impact.test_symbols)
            if descriptor.work_kind is not None:
                self.assertEqual(impact.work_kinds, (descriptor.work_kind,))
            if impact.binding_status == "unbound":
                self.assertEqual(impact.calibration_contract_ids, ())
                self.assertIsNotNone(impact.unresolved_reason_code)
            else:
                expected_components = tuple(
                    sorted(
                        item.component_id
                        for item in component_descriptors
                        if item.accepted_kind == descriptor.work_kind
                        and (
                            descriptor.work_kind != "pointwise"
                            or dict(item.required_attr_values).get("tl.work.has_sfu")
                            == (descriptor.operation_category == "sfu")
                        )
                    )
                )
                self.assertEqual(impact.component_schema_ids, expected_components)
                self.assertEqual(
                    impact.calibration_contract_ids,
                    tuple(
                        sorted(
                            {
                                item.calibration_model_kind
                                for item in component_descriptors
                                if item.component_id in expected_components
                            }
                        )
                    ),
                )
                self.assertIsNone(impact.unresolved_reason_code)

    def test_call_impact_does_not_claim_tensor_only_capacity_component(self) -> None:
        for impact in DEFAULT_CALL_SEMANTIC_REGISTRY.maintenance_impacts:
            self.assertNotIn("resource_capacity/v1", impact.component_schema_ids)

    def test_component_without_calibration_contract_is_a_distinct_gap(self) -> None:
        registry = builtin_work_component_registry()
        pointwise = next(
            item
            for item in registry.descriptors()
            if item.component_id == "tilelang.pointwise.cuda_sfu.v1"
        )

        class _Registry:
            def descriptors(self):
                return (replace(pointwise, calibration_model_kind=None),)

        descriptor = next(
            item
            for item in DEFAULT_CALL_SEMANTIC_REGISTRY.descriptors
            if item.operation_category == "sfu"
        )
        with patch(
            "tilesight_for_tilelang.lowering.components.builtin_work_component_registry",
            return_value=_Registry(),
        ):
            impact = DEFAULT_CALL_SEMANTIC_REGISTRY._maintenance_impact(descriptor)
        self.assertEqual(impact.binding_status, "unbound")
        self.assertEqual(
            impact.unresolved_reason_code, "CALIBRATION_CONTRACT_NOT_REGISTERED"
        )
        self.assertEqual(
            impact.component_schema_ids, ("tilelang.pointwise.cuda_sfu.v1",)
        )
        self.assertEqual(impact.calibration_contract_ids, ())

    def test_true_extern_cannot_be_claimed_without_boundary_review(self) -> None:
        descriptor = DEFAULT_CALL_SEMANTIC_REGISTRY.descriptors[0]
        with self.assertRaisesRegex(ValueError, "extern boundary review"):
            replace(
                descriptor,
                semantic_disposition=(CallSemanticDisposition.TRUE_EXTERN_UNSUPPORTED),
                work_kind=None,
                operation_category=None,
            )

    def test_true_extern_catalog_is_an_exact_registry_projection(self) -> None:
        descriptor = next(
            item
            for item in DEFAULT_CALL_SEMANTIC_REGISTRY.descriptors
            if item.accepted_match_context_payloads
        )
        review = ExternBoundaryReview(
            contract_id="reviewed.extern.boundary",
            contract_version="1",
            abi_signature_digest="1" * 64,
            effect_boundary_digest="2" * 64,
            unsupported_reason_code="EXTERN_BODY_UNAVAILABLE",
            review_evidence_ids=("review:1",),
        )
        unsupported = replace(
            descriptor,
            semantic_disposition=CallSemanticDisposition.TRUE_EXTERN_UNSUPPORTED,
            semantic_kind="unsupported_extern",
            work_kind=None,
            operation_category=None,
            operation_histogram_projector_id=None,
            operation_histogram_projector_version=None,
            extern_boundary_review=review,
        )
        registry = CallSemanticRegistry((unsupported,))
        catalog = registry.extern_boundary_catalog_payload()
        self.assertEqual(
            catalog["entries"][0]["review"]["contract_id"], review.contract_id
        )
        registry.require_exact_extern_boundary_catalog(catalog)
        forged = dict(catalog)
        forged["entries"] = []
        with self.assertRaisesRegex(ValueError, "not the registry projection"):
            registry.require_exact_extern_boundary_catalog(forged)


if __name__ == "__main__":
    unittest.main()
