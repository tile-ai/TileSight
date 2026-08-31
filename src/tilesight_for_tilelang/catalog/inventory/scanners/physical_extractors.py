"""Inventory the live default physical-extractor registry."""

from __future__ import annotations

from ....physical_overlay import default_physical_extractor_registry
from ..registry import InventoryContext, ScannerResult
from ..types import InventoryObservation, ObservationKind, ScanCompleteness
from ._common import SCANNER_EVIDENCE_ERRORS, scanner_result, symbol_evidence


class PhysicalExtractorScanner:
    scanner_id = "builtin.physical_extractors"
    scanner_version = "1.0"
    scope_id = "adapter.physical_extractors"
    observation_kinds = (ObservationKind.PHYSICAL_EXTRACTOR_REGISTRATION,)

    def scan(self, context: InventoryContext) -> ScannerResult:
        try:
            registrations = default_physical_extractor_registry().registrations()
        except SCANNER_EVIDENCE_ERRORS:
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.FAILED,
                diagnostic_codes=("INV_SCANNER_FAILED",),
            )
        observations: list[InventoryObservation] = []
        failed = 0
        for item in registrations:
            try:
                evidence = symbol_evidence(context, item.implementation_symbol)
            except SCANNER_EVIDENCE_ERRORS:
                failed += 1
                continue
            observations.append(
                InventoryObservation(
                    ObservationKind.PHYSICAL_EXTRACTOR_REGISTRATION,
                    "physical_extractor:"
                    f"{item.checkpoint_kind}:{item.extractor_id}:"
                    f"{item.extractor_version}",
                    (
                        ("checkpoint_kind", item.checkpoint_kind),
                        ("extractor_id", item.extractor_id),
                        ("extractor_version", item.extractor_version),
                        ("implementation_symbol", item.implementation_symbol),
                        ("priority", item.priority),
                    ),
                    (evidence,),
                    self.scanner_id,
                    self.scanner_version,
                )
            )
        if failed:
            completeness = (
                ScanCompleteness.PARTIAL if observations else ScanCompleteness.FAILED
            )
            diagnostic = "INV_SCANNER_PARTIAL" if observations else "INV_SCANNER_FAILED"
            return scanner_result(
                self,
                observations,
                completeness=completeness,
                diagnostic_codes=(diagnostic,),
            )
        return scanner_result(self, observations)


__all__ = ["PhysicalExtractorScanner"]
