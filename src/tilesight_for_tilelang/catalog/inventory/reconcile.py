"""Central catalog/inventory ownership and publication policy."""

from __future__ import annotations

from dataclasses import dataclass

from ..registry import CatalogRegistry
from ..types import (
    ArtifactInstructionSurface,
    ComponentKind,
    ProviderMode,
    SourceLocator,
    TileLangSurface,
)
from .authority import catalog_inventory_digest, validate_capture_binding
from .registry import InventoryProfileContract
from .types import (
    InventoryCaptureEnvelope,
    InventoryIssue,
    InventoryObservation,
    IssueSeverity,
    ObservationKind,
    ReconciliationReport,
    ReconciliationStatus,
    ScanCompleteness,
)


@dataclass(frozen=True)
class InventoryPolicy:
    """The single severity policy for Stage-B inventory reconciliation."""

    profile: InventoryProfileContract

    def __post_init__(self) -> None:
        if type(self.profile) is not InventoryProfileContract:
            raise TypeError("InventoryPolicy.profile has invalid type")

    @property
    def required_scanner_ids(self) -> tuple[str, ...]:
        return tuple(item.scanner_id for item in self.profile.required_scanners)

    def severity(
        self,
        kind: ObservationKind | None,
        status: ReconciliationStatus,
        *,
        payload: dict[str, object] | None = None,
        owner_ids: tuple[str, ...] = (),
    ) -> IssueSeverity:
        if status in {
            ReconciliationStatus.DECLARED_UNOBSERVED,
            ReconciliationStatus.OWNERSHIP_AMBIGUOUS,
            ReconciliationStatus.PAYLOAD_DRIFT,
            ReconciliationStatus.SCANNER_FAILED,
        }:
            return IssueSeverity.ERROR
        if status is ReconciliationStatus.EVIDENCE_UNRESOLVED:
            if kind is ObservationKind.PROJECTOR_REFERENCE or owner_ids:
                return IssueSeverity.ERROR
            return IssueSeverity.WARNING
        if kind in {
            ObservationKind.SEMANTIC_HANDLER,
            ObservationKind.PHYSICAL_EXTRACTOR_REGISTRATION,
            ObservationKind.ARTIFACT_PROVIDER,
            ObservationKind.KNOWN_FINGERPRINT,
            ObservationKind.PERMANENT_TEST_CLAIM,
            ObservationKind.DECLARED_SYMBOL,
            ObservationKind.UPSTREAM_SOURCE_LOCATOR,
            ObservationKind.PROJECTOR_REFERENCE,
        }:
            return IssueSeverity.ERROR
        if kind is ObservationKind.DIAGNOSTIC_EMISSION:
            severity = (payload or {}).get("severity")
            return IssueSeverity.INFO if severity == "info" else IssueSeverity.WARNING
        if kind in {
            ObservationKind.ARTIFACT_PATTERN_CANDIDATE,
            ObservationKind.PROJECTOR_CANDIDATE,
            ObservationKind.LEGACY_REFERENCE,
        }:
            return IssueSeverity.WARNING
        return IssueSeverity.WARNING


@dataclass(frozen=True)
class ReconciliationIssueGroup:
    severity: IssueSeverity
    status: ReconciliationStatus
    code: str
    observation_kind: str
    count: int


def summarize_reconciliation_issues(
    report: ReconciliationReport, capture: InventoryCaptureEnvelope
) -> tuple[ReconciliationIssueGroup, ...]:
    """Collapse audit-preserving raw issues into stable gate-sized groups."""

    kind_by_subject = {
        item.subject_key: item.kind.value for item in capture.payload.observations
    }
    counts: dict[tuple[IssueSeverity, ReconciliationStatus, str, str], int] = {}
    for issue in report.issues:
        key = (
            issue.severity,
            issue.status,
            issue.code,
            kind_by_subject.get(issue.subject_key, "catalog_or_scanner"),
        )
        counts[key] = counts.get(key, 0) + 1
    return tuple(
        ReconciliationIssueGroup(*key, count)
        for key, count in sorted(
            counts.items(),
            key=lambda item: (
                item[0][0].value,
                item[0][1].value,
                item[0][2],
                item[0][3],
            ),
        )
    )


def default_inventory_policy(profile: InventoryProfileContract) -> InventoryPolicy:
    return InventoryPolicy(profile)


def _payload(observation: InventoryObservation) -> dict[str, object]:
    return dict(observation.normalized_payload)


def _locator_key(locator: SourceLocator) -> tuple[str, str, str, str, str]:
    return (
        locator.repository,
        locator.revision,
        locator.relative_path,
        locator.symbol,
        locator.locator_kind,
    )


def observation_owner_ids(
    observation: InventoryObservation, catalog: CatalogRegistry
) -> tuple[str, ...]:
    data = _payload(observation)
    if observation.kind is ObservationKind.SEMANTIC_HANDLER:
        value = data.get("call_identity")
        return tuple(
            item.id
            for item in catalog.surfaces()
            if type(item) is TileLangSurface
            and any(selector.value == value for selector in item.selectors)
        )
    if observation.kind is ObservationKind.PHYSICAL_EXTRACTOR_REGISTRATION:
        symbol = data.get("implementation_symbol")
        return tuple(
            item.id
            for item in catalog.components()
            if item.kind is ComponentKind.PHYSICAL_EXTRACTOR
            and symbol in (item.entrypoint_symbol, *item.implementation_symbols)
        )
    if observation.kind is ObservationKind.ARTIFACT_PROVIDER:
        surface_id = data.get("surface_id")
        symbol = data.get("implementation_symbol")
        return tuple(
            item.id
            for item in catalog.surfaces()
            if type(item) is ArtifactInstructionSurface
            and item.id == surface_id
            and any(
                selector.provider_mode is ProviderMode.PYTHON_OBJECT
                and selector.provider_symbol == symbol
                for selector in item.selectors
            )
        )
    if observation.kind is ObservationKind.KNOWN_FINGERPRINT:
        surface_id = data.get("surface_id")
        family = data.get("family")
        return tuple(
            item.id
            for item in catalog.surfaces()
            if type(item) is ArtifactInstructionSurface
            and item.id == surface_id
            and family in item.canonical_fingerprint_families
        )
    if observation.kind is ObservationKind.DIAGNOSTIC_EMISSION:
        code = data.get("code")
        return tuple(
            item.id for item in catalog.rules() if code in item.diagnostic_codes
        )
    if observation.kind is ObservationKind.PERMANENT_TEST_CLAIM:
        test_id = data.get("test_id")
        return tuple(item.id for item in catalog.tests() if item.id == test_id)
    if observation.kind is ObservationKind.DECLARED_SYMBOL:
        component_id = data.get("component_id")
        return tuple(
            item.id for item in catalog.components() if item.id == component_id
        )
    if observation.kind is ObservationKind.PROJECTOR_REFERENCE:
        component_id = data.get("component_id")
        return tuple(
            item.id for item in catalog.components() if item.id == component_id
        )
    if observation.kind is ObservationKind.LEGACY_REFERENCE:
        target_id = data.get("target_id")
        return tuple(item.id for item in catalog.components() if item.id == target_id)
    if observation.kind is ObservationKind.UPSTREAM_SOURCE_LOCATOR:
        key = (
            data.get("repository"),
            data.get("revision"),
            data.get("path"),
            data.get("symbol"),
            data.get("locator_kind"),
        )
        owners: list[str] = []
        for item in (*catalog.surfaces(), *catalog.relations()):
            if any(_locator_key(locator) == key for locator in item.authority_refs):
                owners.append(item.id)
        return tuple(sorted(owners))
    return ()


def _metadata_matches(
    observation: InventoryObservation, owners: tuple[str, ...], catalog: CatalogRegistry
) -> bool:
    data = _payload(observation)
    if observation.kind is ObservationKind.ARTIFACT_PROVIDER and len(owners) == 1:
        surface = catalog.get_surface(owners[0])
        assert type(surface) is ArtifactInstructionSurface
        return (
            data.get("fallback_policy") == surface.fallback.value
            and data.get("fingerprint_families")
            == surface.canonical_fingerprint_families
            and data.get("emitted_physical_kinds") == surface.emitted_physical_kinds
        )
    if observation.kind is ObservationKind.PERMANENT_TEST_CLAIM and len(owners) == 1:
        descriptor = catalog.get_test(owners[0])
        return (
            data.get("rule_ids") == descriptor.rule_ids
            and data.get("expected_policy") == descriptor.expected_policy.value
            and data.get("evidence_kind") == descriptor.evidence_kind.value
            and data.get("unittest_symbol") == descriptor.unittest_symbol
            and data.get("runtime_discovered") is True
            and data.get("runtime_passed") is True
            and data.get("runtime_skipped") is False
        )
    if observation.kind is ObservationKind.DECLARED_SYMBOL and len(owners) == 1:
        descriptor = catalog.get_component(owners[0])
        symbol = data.get("symbol")
        role = data.get("role")
        expected = (
            descriptor.entrypoint_symbol
            if role == "entrypoint"
            else descriptor.implementation_symbols
        )
        return (
            data.get("component_kind") == descriptor.kind.value
            and data.get("contract_valid") is True
            and (symbol == expected if role == "entrypoint" else symbol in expected)
        )
    if observation.kind is ObservationKind.PROJECTOR_REFERENCE:
        return data.get("evidence_status") == "resolved" and len(owners) == 1
    if observation.kind is ObservationKind.UPSTREAM_SOURCE_LOCATOR:
        return (
            data.get("revision_verified") is True
            and data.get("symbol_verified") is True
        )
    if observation.kind is ObservationKind.DIAGNOSTIC_EMISSION:
        return data.get("evidence_status") == "resolved"
    if observation.kind is ObservationKind.LEGACY_REFERENCE:
        return data.get("evidence_status") == "resolved"
    return True


def _issue(
    policy: InventoryPolicy,
    *,
    code: str,
    status: ReconciliationStatus,
    subject_key: str,
    owners: tuple[str, ...] = (),
    observations: tuple[str, ...] = (),
    kind: ObservationKind | None = None,
    payload: dict[str, object] | None = None,
    message: str,
) -> InventoryIssue:
    return InventoryIssue(
        code,
        status,
        policy.severity(kind, status, payload=payload, owner_ids=owners),
        subject_key,
        tuple(sorted(set(owners))),
        tuple(sorted(set(observations))),
        message,
    )


def _declared_requirements(
    catalog: CatalogRegistry,
) -> tuple[tuple[str, str, object], ...]:
    requirements: list[tuple[str, str, object]] = []
    for surface in catalog.surfaces():
        if type(surface) is TileLangSurface:
            for selector in surface.selectors:
                requirements.append(
                    (
                        f"semantic selector {selector.id}",
                        surface.id,
                        lambda obs, value=selector.value: (
                            obs.kind is ObservationKind.SEMANTIC_HANDLER
                            and _payload(obs).get("call_identity") == value
                        ),
                    )
                )
        else:
            for selector in surface.selectors:
                requirements.append(
                    (
                        f"artifact selector {selector.id}",
                        surface.id,
                        lambda obs, symbol=selector.provider_symbol: (
                            obs.kind is ObservationKind.ARTIFACT_PROVIDER
                            and _payload(obs).get("implementation_symbol") == symbol
                        ),
                    )
                )
            for family in surface.canonical_fingerprint_families:
                requirements.append(
                    (
                        f"fingerprint {surface.id}:{family}",
                        surface.id,
                        lambda obs, sid=surface.id, value=family: (
                            obs.kind is ObservationKind.KNOWN_FINGERPRINT
                            and _payload(obs).get("surface_id") == sid
                            and _payload(obs).get("family") == value
                        ),
                    )
                )
    for component in catalog.components():
        for role, symbol in (
            ("entrypoint", component.entrypoint_symbol),
            *(("implementation", item) for item in component.implementation_symbols),
        ):
            requirements.append(
                (
                    f"component symbol {component.id}:{role}:{symbol}",
                    component.id,
                    lambda obs, cid=component.id, item=symbol, expected_role=role: (
                        obs.kind is ObservationKind.DECLARED_SYMBOL
                        and _payload(obs).get("component_id") == cid
                        and _payload(obs).get("symbol") == item
                        and _payload(obs).get("role") == expected_role
                    ),
                )
            )
        if component.kind is ComponentKind.PHYSICAL_EXTRACTOR:
            requirements.append(
                (
                    f"physical extractor {component.id}",
                    component.id,
                    lambda obs, symbols=(component.entrypoint_symbol, *component.implementation_symbols): (
                        obs.kind is ObservationKind.PHYSICAL_EXTRACTOR_REGISTRATION
                        and _payload(obs).get("implementation_symbol") in symbols
                    ),
                )
            )
    for descriptor in catalog.tests():
        requirements.append(
            (
                f"permanent test {descriptor.id}",
                descriptor.id,
                lambda obs, test_id=descriptor.id: (
                    obs.kind is ObservationKind.PERMANENT_TEST_CLAIM
                    and _payload(obs).get("test_id") == test_id
                ),
            )
        )
    for rule in catalog.rules():
        for code in rule.diagnostic_codes:
            requirements.append(
                (
                    f"catalog-critical diagnostic {rule.id}:{code}",
                    rule.id,
                    lambda obs, expected=code: (
                        obs.kind is ObservationKind.DIAGNOSTIC_EMISSION
                        and _payload(obs).get("code") == expected
                        and _payload(obs).get("evidence_role") == "production_emission"
                        and _payload(obs).get("evidence_status") == "resolved"
                    ),
                )
            )
    for component in catalog.components():
        if component.kind is ComponentKind.PROJECTOR:
            requirements.append(
                (
                    f"scheduling-critical projector {component.id}",
                    component.id,
                    lambda obs, component_id=component.id: (
                        obs.kind is ObservationKind.PROJECTOR_REFERENCE
                        and _payload(obs).get("component_id") == component_id
                        and _payload(obs).get("evidence_status") == "resolved"
                    ),
                )
            )
    locators: dict[tuple[str, str, str, str, str], set[str]] = {}
    for item in (*catalog.surfaces(), *catalog.relations()):
        for locator in item.authority_refs:
            locators.setdefault(_locator_key(locator), set()).add(item.id)
    for key, owners in sorted(locators.items()):
        requirements.append(
            (
                "upstream locator " + ":".join(key),
                ",".join(sorted(owners)),
                lambda obs, expected=key: (
                    obs.kind is ObservationKind.UPSTREAM_SOURCE_LOCATOR
                    and (
                        _payload(obs).get("repository"),
                        _payload(obs).get("revision"),
                        _payload(obs).get("path"),
                        _payload(obs).get("symbol"),
                        _payload(obs).get("locator_kind"),
                    )
                    == expected
                ),
            )
        )
    return tuple(requirements)


def reconcile_inventory(
    capture: InventoryCaptureEnvelope,
    catalog: CatalogRegistry,
    *,
    profile: InventoryProfileContract,
    policy: InventoryPolicy | None = None,
) -> ReconciliationReport:
    """Reconcile one immutable capture without executing any scanner again."""

    capture = validate_capture_binding(capture, catalog, profile)
    catalog_digest = catalog_inventory_digest(catalog)
    policy = policy or default_inventory_policy(profile)
    if policy.profile != profile:
        raise ValueError("inventory policy/profile contract mismatch")
    issues: list[InventoryIssue] = []
    matched: set[str] = set()

    run_ids = tuple(item.scanner_id for item in capture.payload.scanner_runs)
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("inventory capture contains duplicate scanner IDs")
    runs = {item.scanner_id: item for item in capture.payload.scanner_runs}
    expected_runs = {item.scanner_id: item for item in profile.required_scanners}
    for scanner_id in sorted(set(runs) | set(expected_runs)):
        run = runs.get(scanner_id)
        expected = expected_runs.get(scanner_id)
        valid_contract = (
            run is not None
            and expected is not None
            and run.scanner_version == expected.scanner_version
            and run.scope_id == expected.scope_id
            and run.completeness is ScanCompleteness.COMPLETE
        )
        if not valid_contract:
            issues.append(
                _issue(
                    policy,
                    code="INV_SCANNER_FAILED",
                    status=ReconciliationStatus.SCANNER_FAILED,
                    subject_key=f"scanner:{scanner_id}",
                    message="required scanner is absent or non-complete",
                )
            )

    observations_by_scanner: dict[str, list[InventoryObservation]] = {}
    for observation in capture.payload.observations:
        observations_by_scanner.setdefault(observation.scanner_id, []).append(
            observation
        )
    for scanner_id in sorted(set(runs) | set(observations_by_scanner)):
        run = runs.get(scanner_id)
        expected = expected_runs.get(scanner_id)
        scanner_observations = observations_by_scanner.get(scanner_id, [])
        actual_keys = tuple(sorted(item.subject_key for item in scanner_observations))
        valid = (
            run is not None
            and expected is not None
            and actual_keys == run.observation_keys
            and all(
                item.scanner_version == run.scanner_version
                for item in scanner_observations
            )
            and all(
                item.kind in expected.observation_kinds for item in scanner_observations
            )
        )
        if not valid:
            issues.append(
                _issue(
                    policy,
                    code="INV_SCANNER_FAILED",
                    status=ReconciliationStatus.SCANNER_FAILED,
                    subject_key=f"scanner_observation_contract:{scanner_id}",
                    observations=actual_keys,
                    message="scanner run and observation authority are not closed",
                )
            )

    by_subject: dict[str, list[InventoryObservation]] = {}
    for observation in capture.payload.observations:
        by_subject.setdefault(observation.subject_key, []).append(observation)
    for subject, observations in sorted(by_subject.items()):
        payloads = {item.normalized_payload for item in observations}
        if len(payloads) > 1:
            issues.append(
                _issue(
                    policy,
                    code="INV_PAYLOAD_DRIFT",
                    status=ReconciliationStatus.PAYLOAD_DRIFT,
                    subject_key=subject,
                    observations=tuple(item.subject_key for item in observations),
                    kind=observations[0].kind,
                    message="multiple scanners reported conflicting payloads",
                )
            )
            continue
        observation = observations[0]
        data = _payload(observation)
        owners = observation_owner_ids(observation, catalog)
        if data.get("evidence_status") == "unresolved":
            issues.append(
                _issue(
                    policy,
                    code="INV_EVIDENCE_UNRESOLVED",
                    status=ReconciliationStatus.EVIDENCE_UNRESOLVED,
                    subject_key=subject,
                    owners=owners,
                    observations=(subject,),
                    kind=observation.kind,
                    payload=data,
                    message="observation evidence is unresolved",
                )
            )
            continue
        if observation.kind is ObservationKind.UPSTREAM_SOURCE_LOCATOR:
            owner_count_valid = bool(owners)
        else:
            owner_count_valid = len(owners) == 1
        if not owners:
            issues.append(
                _issue(
                    policy,
                    code="INV_OBSERVED_UNOWNED",
                    status=ReconciliationStatus.OBSERVED_UNOWNED,
                    subject_key=subject,
                    observations=(subject,),
                    kind=observation.kind,
                    payload=data,
                    message="observed subject has no catalog owner",
                )
            )
        elif not owner_count_valid:
            issues.append(
                _issue(
                    policy,
                    code="INV_OWNERSHIP_AMBIGUOUS",
                    status=ReconciliationStatus.OWNERSHIP_AMBIGUOUS,
                    subject_key=subject,
                    owners=owners,
                    observations=(subject,),
                    kind=observation.kind,
                    payload=data,
                    message="observed subject has ambiguous catalog ownership",
                )
            )
        elif not _metadata_matches(observation, owners, catalog):
            issues.append(
                _issue(
                    policy,
                    code="INV_PAYLOAD_DRIFT",
                    status=ReconciliationStatus.PAYLOAD_DRIFT,
                    subject_key=subject,
                    owners=owners,
                    observations=(subject,),
                    kind=observation.kind,
                    payload=data,
                    message="observed metadata disagrees with its catalog declaration",
                )
            )
        else:
            matched.add(subject)

    observations = capture.payload.observations
    for label, owner_text, predicate in _declared_requirements(catalog):
        if not any(predicate(item) for item in observations):
            owners = tuple(sorted(owner_text.split(",")))
            issues.append(
                _issue(
                    policy,
                    code="INV_DECLARED_UNOBSERVED",
                    status=ReconciliationStatus.DECLARED_UNOBSERVED,
                    subject_key=f"declared:{label}",
                    owners=owners,
                    message="catalog declaration has no corresponding observation",
                )
            )

    return ReconciliationReport(
        capture.capture_digest,
        catalog_digest,
        tuple(sorted(matched)),
        tuple(
            sorted(
                {item.identity: item for item in issues}.values(),
                key=lambda item: item.identity,
            )
        ),
    )


__all__ = [
    "InventoryPolicy",
    "ReconciliationIssueGroup",
    "catalog_inventory_digest",
    "default_inventory_policy",
    "observation_owner_ids",
    "reconcile_inventory",
    "summarize_reconciliation_issues",
]
