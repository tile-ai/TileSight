"""Explicit, deterministic registry for maintainability inventory scanners."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..registry import CatalogRegistry
from .types import InventoryObservation, ObservationKind, ScannerRun


@dataclass(frozen=True)
class InventoryContext:
    """Explicit filesystem and catalog roots available to bounded scanners."""

    adapter_repository_root: Path
    adapter_source_package_root: Path
    tests_root: Path
    catalog_registry: CatalogRegistry
    adapter_revision: str
    profile_id: str
    target_architecture: str
    adapter_repository: str = "superAngGao/tilesight-for-tilelang"
    tilelang_source_root: Path | None = None

    def __post_init__(self) -> None:
        for name in (
            "adapter_repository_root",
            "adapter_source_package_root",
            "tests_root",
        ):
            value = getattr(self, name)
            if not isinstance(value, Path) or not value.is_absolute():
                raise ValueError(f"InventoryContext.{name} must be an absolute Path")
        if self.tilelang_source_root is not None and (
            not isinstance(self.tilelang_source_root, Path)
            or not self.tilelang_source_root.is_absolute()
        ):
            raise ValueError(
                "InventoryContext.tilelang_source_root must be null or an absolute Path"
            )
        if type(self.catalog_registry) is not CatalogRegistry:
            raise TypeError("InventoryContext.catalog_registry must be CatalogRegistry")
        repository_root = self.adapter_repository_root.resolve()
        for name in ("adapter_source_package_root", "tests_root"):
            try:
                getattr(self, name).resolve().relative_to(repository_root)
            except ValueError as error:
                raise ValueError(
                    f"InventoryContext.{name} must stay inside adapter_repository_root"
                ) from error
        for name in (
            "adapter_revision",
            "profile_id",
            "target_architecture",
            "adapter_repository",
        ):
            value = getattr(self, name)
            if type(value) is not str or not value or value.strip() != value:
                raise ValueError(f"InventoryContext.{name} must be normalized text")


@dataclass(frozen=True)
class ScannerResult:
    run: ScannerRun
    observations: tuple[InventoryObservation, ...]

    def __post_init__(self) -> None:
        if type(self.run) is not ScannerRun:
            raise TypeError("ScannerResult.run must be ScannerRun")
        if type(self.observations) is not tuple or any(
            type(item) is not InventoryObservation for item in self.observations
        ):
            raise TypeError(
                "ScannerResult.observations must contain InventoryObservation"
            )
        identities = tuple(item.identity for item in self.observations)
        if identities != tuple(sorted(identities)) or len(identities) != len(
            set(identities)
        ):
            raise ValueError(
                "ScannerResult observations must use sorted unique identities"
            )
        if any(
            item.scanner_id != self.run.scanner_id
            or item.scanner_version != self.run.scanner_version
            for item in self.observations
        ):
            raise ValueError("ScannerResult observation scanner identity mismatch")
        observed_keys = tuple(sorted(item.subject_key for item in self.observations))
        if observed_keys != self.run.observation_keys:
            raise ValueError(
                "ScannerResult run observation keys do not match observations"
            )


class InventoryScanner(Protocol):
    scanner_id: str
    scanner_version: str
    scope_id: str
    observation_kinds: tuple[ObservationKind, ...]

    def scan(self, context: InventoryContext) -> ScannerResult: ...


def _scanner_identity(scanner: InventoryScanner) -> tuple[str, str]:
    for name in ("scanner_id", "scanner_version", "scope_id"):
        value = getattr(scanner, name, None)
        if type(value) is not str or not value or value.strip() != value:
            raise ValueError(f"inventory scanner {name} must be normalized text")
    kinds = getattr(scanner, "observation_kinds", None)
    if (
        type(kinds) is not tuple
        or not kinds
        or any(type(item) is not ObservationKind for item in kinds)
    ):
        raise TypeError("inventory scanner observation_kinds are invalid")
    if tuple(sorted(kinds, key=lambda item: item.value)) != kinds or len(kinds) != len(
        set(kinds)
    ):
        raise ValueError(
            "inventory scanner observation_kinds must be sorted and unique"
        )
    if not callable(getattr(scanner, "scan", None)):
        raise TypeError("inventory scanner must provide scan(context)")
    return scanner.scanner_id, scanner.scope_id


@dataclass(frozen=True)
class ScannerRegistration:
    scanner_id: str
    scanner_version: str
    scope_id: str
    observation_kinds: tuple[ObservationKind, ...]
    scanner: InventoryScanner = field(compare=False, repr=False)

    def __post_init__(self) -> None:
        self.validate_live_metadata()

    def validate_live_metadata(self) -> None:
        """Reject any mutation of the scanner contract captured at freeze time."""

        _scanner_identity(self.scanner)
        actual = (
            self.scanner.scanner_id,
            self.scanner.scanner_version,
            self.scanner.scope_id,
            self.scanner.observation_kinds,
        )
        declared = (
            self.scanner_id,
            self.scanner_version,
            self.scope_id,
            self.observation_kinds,
        )
        if declared != actual:
            raise ValueError(
                "scanner identity drifted from frozen registration metadata: "
                f"{actual!r} != {declared!r}"
            )

    @classmethod
    def from_scanner(cls, scanner: InventoryScanner) -> ScannerRegistration:
        _scanner_identity(scanner)
        return cls(
            scanner.scanner_id,
            scanner.scanner_version,
            scanner.scope_id,
            scanner.observation_kinds,
            scanner,
        )


@dataclass(frozen=True)
class RequiredScannerContract:
    scanner_id: str
    scanner_version: str
    scope_id: str
    observation_kinds: tuple[ObservationKind, ...]

    @classmethod
    def from_registration(
        cls, registration: ScannerRegistration
    ) -> RequiredScannerContract:
        return cls(
            registration.scanner_id,
            registration.scanner_version,
            registration.scope_id,
            registration.observation_kinds,
        )


@dataclass(frozen=True)
class InventoryProfileContract:
    profile_id: str
    target_architecture: str
    adapter_repository: str
    required_scanners: tuple[RequiredScannerContract, ...]

    def __post_init__(self) -> None:
        for name in ("profile_id", "target_architecture", "adapter_repository"):
            value = getattr(self, name)
            if type(value) is not str or not value or value.strip() != value:
                raise ValueError(f"InventoryProfileContract.{name} is invalid")
        if type(self.required_scanners) is not tuple or not self.required_scanners:
            raise ValueError(
                "InventoryProfileContract.required_scanners cannot be empty"
            )
        identities = tuple(item.scanner_id for item in self.required_scanners)
        if identities != tuple(sorted(set(identities))):
            raise ValueError("profile required scanners must be sorted and unique")

    @classmethod
    def from_registry(
        cls,
        profile_id: str,
        target_architecture: str,
        adapter_repository: str,
        registry: InventoryScannerRegistry,
    ) -> InventoryProfileContract:
        return cls(
            profile_id,
            target_architecture,
            adapter_repository,
            tuple(
                RequiredScannerContract.from_registration(item)
                for item in registry.registrations()
            ),
        )


class InventoryScannerCatalog:
    """Mutable construction boundary for explicit scanner registration."""

    def __init__(self) -> None:
        self._scanners: list[InventoryScanner] = []

    def register(self, scanner: InventoryScanner) -> None:
        _scanner_identity(scanner)
        self._scanners.append(scanner)

    def extend(self, scanners: Iterable[InventoryScanner]) -> None:
        for scanner in scanners:
            self.register(scanner)

    def freeze(self) -> InventoryScannerRegistry:
        return InventoryScannerRegistry(tuple(self._scanners))


class InventoryScannerRegistry:
    """Immutable scanner snapshot with unique ID and authority scopes."""

    def __init__(self, scanners: tuple[InventoryScanner, ...]) -> None:
        if type(scanners) is not tuple:
            raise TypeError("InventoryScannerRegistry scanners must be a tuple")
        by_id: dict[str, ScannerRegistration] = {}
        authorities: dict[tuple[ObservationKind, str], str] = {}
        for scanner in scanners:
            registration = ScannerRegistration.from_scanner(scanner)
            if registration.scanner_id in by_id:
                raise ValueError(
                    "inventory scanner ID already registered: "
                    f"{registration.scanner_id!r}"
                )
            by_id[registration.scanner_id] = registration
            for kind in registration.observation_kinds:
                authority = (kind, registration.scope_id)
                previous = authorities.get(authority)
                if previous is not None:
                    raise ValueError(
                        "inventory scanner authority already registered for "
                        f"{(kind.value, registration.scope_id)!r}: {previous!r}"
                    )
                authorities[authority] = registration.scanner_id
        self._registrations = tuple(
            sorted(by_id.values(), key=lambda item: item.scanner_id)
        )

    def registrations(self) -> tuple[ScannerRegistration, ...]:
        return self._registrations

    def scanners(self) -> tuple[InventoryScanner, ...]:
        return tuple(item.scanner for item in self._registrations)

    def scanner(self, scanner_id: str) -> InventoryScanner:
        for registration in self._registrations:
            if registration.scanner_id == scanner_id:
                return registration.scanner
        raise KeyError(scanner_id)

    def scan_all(self, context: InventoryContext) -> tuple[ScannerResult, ...]:
        results: list[ScannerResult] = []
        for registration in self._registrations:
            registration.validate_live_metadata()
            result = registration.scanner.scan(context)
            registration.validate_live_metadata()
            run_identity = (
                result.run.scanner_id,
                result.run.scanner_version,
                result.run.scope_id,
            )
            frozen_identity = (
                registration.scanner_id,
                registration.scanner_version,
                registration.scope_id,
            )
            if run_identity != frozen_identity:
                raise ValueError(
                    "scanner result identity drifted from frozen registration: "
                    f"{run_identity!r} != {frozen_identity!r}"
                )
            unexpected = {item.kind for item in result.observations} - set(
                registration.observation_kinds
            )
            if unexpected:
                raise ValueError(
                    "scanner emitted observation kinds outside frozen authority: "
                    f"{tuple(sorted(item.value for item in unexpected))!r}"
                )
            results.append(result)
        return tuple(results)


def default_inventory_scanner_registry() -> InventoryScannerRegistry:
    """Build the explicit Stage B built-in scanner snapshot."""

    from .scanners import (
        ArtifactProviderScanner,
        DeclaredSymbolProjectorScanner,
        LegacyReferenceScanner,
        PermanentTestClaimScanner,
        PhysicalExtractorScanner,
        ProductionDiagnosticScanner,
        SemanticHandlerScanner,
        TestDiagnosticExpectationScanner,
        UpstreamSourceLocatorScanner,
    )

    catalog = InventoryScannerCatalog()
    catalog.extend(
        (
            SemanticHandlerScanner(),
            PhysicalExtractorScanner(),
            ArtifactProviderScanner(),
            PermanentTestClaimScanner(),
            ProductionDiagnosticScanner(),
            TestDiagnosticExpectationScanner(),
            DeclaredSymbolProjectorScanner(),
            LegacyReferenceScanner(),
            UpstreamSourceLocatorScanner(),
        )
    )
    return catalog.freeze()


def default_inventory_profile_contract() -> InventoryProfileContract:
    """Return the frozen scanner authority for the published Stage-B profile."""

    return InventoryProfileContract.from_registry(
        "tilelang-v0.1.12-sm90a-v1",
        "sm_90a",
        "superAngGao/tilesight-for-tilelang",
        default_inventory_scanner_registry(),
    )


__all__ = [
    "InventoryContext",
    "InventoryProfileContract",
    "InventoryScanner",
    "InventoryScannerCatalog",
    "InventoryScannerRegistry",
    "RequiredScannerContract",
    "ScannerRegistration",
    "ScannerResult",
    "default_inventory_profile_contract",
    "default_inventory_scanner_registry",
]
