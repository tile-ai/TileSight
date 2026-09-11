"""Canonical model semantics resolution definitions."""
from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from enum import Enum
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.identity.kernel import CompiledKernelKey
from tilesight_for_tilelang.contracts.schema.semantic import CallEffect
from tilesight_for_tilelang.contracts.semantics.common import CALL_EFFECT_PROJECTOR_ID
from tilesight_for_tilelang.contracts.semantics.common import CALL_EFFECT_PROJECTOR_VERSION
from tilesight_for_tilelang.contracts.semantics.common import CALL_HISTOGRAM_PROJECTOR_ID
from tilesight_for_tilelang.contracts.semantics.common import CALL_HISTOGRAM_PROJECTOR_VERSION
from tilesight_for_tilelang.contracts.semantics.common import CALL_MATCHER_ID
from tilesight_for_tilelang.contracts.semantics.common import CALL_MATCHER_VERSION
from tilesight_for_tilelang.contracts.semantics.common import CALL_RESULT_PROJECTOR_ID
from tilesight_for_tilelang.contracts.semantics.common import CALL_RESULT_PROJECTOR_VERSION
from tilesight_for_tilelang.contracts.semantics.common import CALL_SEMANTIC_REGISTRY_SCHEMA_VERSION
from tilesight_for_tilelang.contracts.semantics.common import _canonical_json
from tilesight_for_tilelang.contracts.semantics.common import _require_digest
from tilesight_for_tilelang.contracts.semantics.common import _require_text
from tilesight_for_tilelang.contracts.semantics.common import _require_unique_text
from tilesight_for_tilelang.contracts.semantics.common import _wire
from tilesight_for_tilelang.contracts.semantics.descriptor import CallSemanticDescriptor
from tilesight_for_tilelang.contracts.semantics.descriptor import CallSemanticDisposition
from tilesight_for_tilelang.contracts.semantics.descriptor import CallSemanticMaintenanceImpact
from tilesight_for_tilelang.contracts.semantics.descriptor import ExternBoundaryReview
from tilesight_for_tilelang.contracts.semantics.descriptor import ResolvedCallSemantic
from tilesight_for_tilelang.contracts.semantics.effects import canonical_effect_set
from tilesight_for_tilelang.contracts.semantics.occurrence import CallAlternativeKey
from tilesight_for_tilelang.contracts.semantics.occurrence import CallGuardStep
from tilesight_for_tilelang.contracts.semantics.occurrence import GuardedCallOccurrenceKey
from tilesight_for_tilelang.contracts.semantics.occurrence import canonical_call_identity_payload
from tilesight_for_tilelang.model.semantics.catalog.contexts import CALL_MATCH_CONTEXT_PAYLOADS
from tilesight_for_tilelang.model.semantics.catalog.surfaces import call_surfaces
from typing import Any
import json


_CALL_SEMANTIC_TEST_SYMBOLS = tuple(
    sorted(
        {
            "tests.test_call_semantics_stageb.CallSemanticRegistryStageBTests",
            "tests.test_coverage_stageb_contracts.CoverageStageBContractTests",
        }
    )
)


class CallSemanticRegistry:
    """Order-independent, ambiguity-detecting descriptor registry."""

    def __init__(self, descriptors: Sequence[CallSemanticDescriptor]) -> None:
        self._descriptors = tuple(
            sorted(descriptors, key=lambda item: (item.surface_id, item.digest))
        )
        ids = tuple(item.surface_id for item in self._descriptors)
        if len(ids) != len(set(ids)):
            raise ValueError("call semantic registry repeats a surface ID")
        self._maintenance_impacts = tuple(
            self._maintenance_impact(item) for item in self._descriptors
        )

    @staticmethod
    def _maintenance_impact(
        descriptor: CallSemanticDescriptor,
    ) -> CallSemanticMaintenanceImpact:
        from tilesight_for_tilelang.model.lowering.components import builtin_work_component_registry
        if descriptor.work_kind is None:
            components: tuple[str, ...] = ()
            calibrations: tuple[str, ...] = ()
            work_kinds: tuple[str, ...] = ()
            status = "unbound"
            unresolved = "CALL_TRUE_EXTERN_HAS_NO_WORK"
        else:
            work_kinds = (descriptor.work_kind,)
            candidates = tuple(
                item
                for item in builtin_work_component_registry().descriptors()
                if item.accepted_kind == descriptor.work_kind
                and (
                    descriptor.work_kind != "pointwise"
                    or dict(item.required_attr_values).get("tl.work.has_sfu")
                    == (descriptor.operation_category == "sfu")
                )
            )
            components = tuple(sorted(item.component_id for item in candidates))
            calibration_kinds = {
                item.calibration_model_kind for item in candidates
            }
            if len(calibration_kinds) > 1:
                raise ValueError(
                    "call impact candidates disagree on calibration contract: "
                    f"{descriptor.surface_id}"
                )
            model_kind = next(iter(calibration_kinds), None)
            calibrations = () if model_kind is None else (model_kind,)
            if components and model_kind is not None:
                status = "bound"
                unresolved = None
            elif components:
                status = "unbound"
                unresolved = "CALIBRATION_CONTRACT_NOT_REGISTERED"
            else:
                status = "unbound"
                unresolved = "WORK_COMPONENT_NOT_REGISTERED"
        return CallSemanticMaintenanceImpact(
            surface_id=descriptor.surface_id,
            descriptor_digest=descriptor.digest,
            work_kinds=work_kinds,
            component_schema_ids=tuple(sorted(components)),
            calibration_contract_ids=tuple(sorted(calibrations)),
            binding_status=status,
            unresolved_reason_code=unresolved,
            test_symbols=_CALL_SEMANTIC_TEST_SYMBOLS,
        )

    @property
    def descriptors(self) -> tuple[CallSemanticDescriptor, ...]:
        return self._descriptors

    @property
    def maintenance_impacts(self) -> tuple[CallSemanticMaintenanceImpact, ...]:
        return self._maintenance_impacts

    def impact_for_surface(self, surface_id: str) -> CallSemanticMaintenanceImpact:
        matches = tuple(
            item for item in self._maintenance_impacts if item.surface_id == surface_id
        )
        if len(matches) != 1:
            raise KeyError(surface_id)
        return matches[0]

    def matches(
        self,
        operator_identity: str,
        external_callee: str | None,
        match_context: Mapping[str, Any],
    ) -> tuple[CallSemanticDescriptor, ...]:
        context_payload = _canonical_json(match_context)
        return tuple(
            item
            for item in self.identity_matches(operator_identity, external_callee)
            if context_payload in item.accepted_match_context_payloads
        )

    def identity_matches(
        self, operator_identity: str, external_callee: str | None
    ) -> tuple[CallSemanticDescriptor, ...]:
        return tuple(
            item
            for item in self._descriptors
            if item.operator_identity == operator_identity
            and item.external_callee == external_callee
        )

    def resolve(
        self,
        call: Mapping[str, Any],
        *,
        match_context: Mapping[str, Any],
        source_occurrence_digest: str | None = None,
    ) -> ResolvedCallSemantic | None:
        operator = call.get("operator_identity")
        callee = call.get("callee_identity")
        if type(operator) is not str or type(callee) is not str:
            raise TypeError("call occurrence has no canonical operator/callee identity")
        external = callee if callee != operator else None
        if match_context.get("schema_version") != "tilelang-call-match-context/v1":
            raise ValueError("call resolution requires a canonical match context")
        matches = self.matches(operator, external, match_context)
        if not matches:
            return None
        if len(matches) != 1:
            raise ValueError("DAG_CALL_SEMANTIC_AMBIGUOUS")
        descriptor = matches[0]
        if call.get("resolution") == "exact":
            if (
                call.get("call_surface_id") != descriptor.surface_id
                or tuple(call.get("effect_set", ())) != descriptor.effect_set
            ):
                raise ValueError("exact source call contradicts its descriptor")
        elif call.get("resolution") != "opaque" or call.get("effect_set") != ["opaque"]:
            raise ValueError("source call has an invalid resolution/effect contract")
        source_digest = source_occurrence_digest or content_digest(
            canonical_call_identity_payload(call)
        )
        _require_digest("source_occurrence_digest", source_digest)
        normalized = canonical_call_identity_payload(call)
        normalized.update(
            {
                "call_surface_id": descriptor.surface_id,
                "effect_set": list(descriptor.effect_set),
                "resolution": "exact",
            }
        )
        normalized_digest = content_digest(normalized)
        histogram = (
            ()
            if descriptor.operation_category is None
            else ((descriptor.operation_category, 1),)
        )
        return ResolvedCallSemantic(
            source_occurrence_digest=source_digest,
            descriptor_id=descriptor.surface_id,
            descriptor_version=descriptor.descriptor_version,
            descriptor_digest=descriptor.digest,
            match_context_digest=content_digest(match_context),
            semantic_disposition=descriptor.semantic_disposition,
            normalized_call_payload=tuple(sorted(normalized.items())),
            normalized_call_digest=normalized_digest,
            result_semantics_id=descriptor.result_semantics_id,
            semantic_kind=descriptor.semantic_kind,
            work_kind=descriptor.work_kind,
            operation_histogram=histogram,
        )

    def snapshot_payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": CALL_SEMANTIC_REGISTRY_SCHEMA_VERSION,
            "matcher_id": CALL_MATCHER_ID,
            "matcher_version": CALL_MATCHER_VERSION,
            "effect_projector_id": CALL_EFFECT_PROJECTOR_ID,
            "effect_projector_version": CALL_EFFECT_PROJECTOR_VERSION,
            "result_projector_id": CALL_RESULT_PROJECTOR_ID,
            "result_projector_version": CALL_RESULT_PROJECTOR_VERSION,
            "histogram_projector_id": CALL_HISTOGRAM_PROJECTOR_ID,
            "histogram_projector_version": CALL_HISTOGRAM_PROJECTOR_VERSION,
            "descriptors": [_wire(asdict(item)) for item in self._descriptors],
            "maintenance_impacts": [
                _wire(asdict(item)) for item in self._maintenance_impacts
            ],
        }
        payload["snapshot_digest"] = content_digest(payload)
        return payload

    def extern_boundary_catalog_payload(self) -> dict[str, Any]:
        registry = self.snapshot_payload()
        entries = []
        for descriptor in self._descriptors:
            review = descriptor.extern_boundary_review
            if review is None:
                continue
            entries.append(
                {
                    "descriptor_id": descriptor.surface_id,
                    "descriptor_version": descriptor.descriptor_version,
                    "descriptor_digest": descriptor.digest,
                    "review": _wire(asdict(review)),
                }
            )
        payload = {
            "schema_version": "tilelang-extern-support-boundary/v1",
            "source_registry_snapshot_digest": registry["snapshot_digest"],
            "entries": entries,
        }
        payload["catalog_digest"] = content_digest(payload)
        return payload

    def require_exact_extern_boundary_catalog(self, payload: Mapping[str, Any]) -> None:
        if dict(payload) != self.extern_boundary_catalog_payload():
            raise ValueError(
                "extern support-boundary catalog is not the registry projection"
            )

    @property
    def reviewed_extern_descriptor_ids(self) -> frozenset[str]:
        return frozenset(
            item.surface_id
            for item in self._descriptors
            if item.extern_boundary_review is not None
        )


def _disposition_for_effects(
    effects: tuple[CallEffect, ...],
) -> CallSemanticDisposition:
    if "atomic" in effects:
        return CallSemanticDisposition.ATOMIC
    if "sync" in effects:
        return CallSemanticDisposition.SYNCHRONIZATION
    if "control" in effects:
        return CallSemanticDisposition.CONTROL
    return CallSemanticDisposition.MODELED


def _category_for_effects(effects: tuple[CallEffect, ...]) -> tuple[str, str, str]:
    if "atomic" in effects:
        return "atomic", "atomic", "memory_effect"
    if "sync" in effects:
        return "synchronization", "synchronization", "token_or_value"
    if "control" in effects:
        return "control", "control", "token"
    if "sfu" in effects:
        return "pointwise", "sfu", "value"
    if "conversion" in effects:
        return "pointwise", "conversion", "value"
    if "memory_read" in effects or "memory_write" in effects:
        return "transfer", "memory_transfer", "memory_effect"
    return "pointwise", "arithmetic", "value"


def _descriptor(
    surface_id: str,
    operator: str,
    effects: tuple[CallEffect, ...],
    *,
    external_callee: str | None = None,
    semantic_opcode: str | None = None,
    semantic_kind: str | None = None,
    work_kind: str | None = None,
    operation_category: str | None = None,
    result_semantics_id: str | None = None,
) -> CallSemanticDescriptor:
    default_work, default_category, default_result = _category_for_effects(effects)
    return CallSemanticDescriptor(
        surface_id=surface_id,
        descriptor_version="1",
        registry_schema_version=CALL_SEMANTIC_REGISTRY_SCHEMA_VERSION,
        operator_identity=operator,
        external_callee=external_callee,
        matcher_id=CALL_MATCHER_ID,
        matcher_version=CALL_MATCHER_VERSION,
        signature_policy_id="tir.call.signature.current.v1",
        argument_role_policy_id="tir.call.arguments.authoritative.v1",
        result_use_policy_id="semantic.expression.result-use.v1",
        accepted_match_context_payloads=CALL_MATCH_CONTEXT_PAYLOADS.get(surface_id, ()),
        effect_projector_id=CALL_EFFECT_PROJECTOR_ID,
        effect_projector_version=CALL_EFFECT_PROJECTOR_VERSION,
        result_semantics_id=result_semantics_id or default_result,
        result_semantics_version="1",
        operation_histogram_projector_id=CALL_HISTOGRAM_PROJECTOR_ID,
        operation_histogram_projector_version=CALL_HISTOGRAM_PROJECTOR_VERSION,
        semantic_disposition=_disposition_for_effects(effects),
        effect_set=effects,
        semantic_kind=semantic_kind or default_work,
        work_kind=work_kind or default_work,
        operation_category=operation_category or default_category,
        semantic_opcode=semantic_opcode,
    )


def _surface_descriptor(value: Any) -> CallSemanticDescriptor:
    return _descriptor(
        value.surface_id,
        value.operator,
        value.effect_set,
        external_callee=value.external_callee,
        semantic_opcode=value.semantic_opcode,
        semantic_kind=value.semantic_kind,
        work_kind=value.work_kind,
        operation_category=value.operation_category,
        result_semantics_id=value.result_semantics_id,
    )


DEFAULT_CALL_SEMANTIC_REGISTRY = CallSemanticRegistry(
    tuple(_surface_descriptor(item) for item in call_surfaces())
)


__all__ = [
    "CALL_SEMANTIC_REGISTRY_SCHEMA_VERSION",
    "DEFAULT_CALL_SEMANTIC_REGISTRY",
    "CallAlternativeKey",
    "CallGuardStep",
    "CallSemanticDescriptor",
    "CallSemanticDisposition",
    "CallSemanticMaintenanceImpact",
    "CallSemanticRegistry",
    "ExternBoundaryReview",
    "GuardedCallOccurrenceKey",
    "ResolvedCallSemantic",
    "canonical_call_identity_payload",
]
