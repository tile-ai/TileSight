"""Inventory the live TileLang semantic-handler registry."""

from __future__ import annotations

from ....semantic_handler_registry import registered_semantic_tileop_handlers
from ..registry import InventoryContext, ScannerResult
from ..types import InventoryObservation, ObservationKind, ScanCompleteness
from ._common import SCANNER_EVIDENCE_ERRORS, scanner_result, symbol_evidence


class SemanticHandlerScanner:
    scanner_id = "builtin.semantic_handlers"
    scanner_version = "1.0"
    scope_id = "adapter.semantic_handlers"
    observation_kinds = (ObservationKind.SEMANTIC_HANDLER,)

    def scan(self, context: InventoryContext) -> ScannerResult:
        try:
            registrations = registered_semantic_tileop_handlers()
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
                    ObservationKind.SEMANTIC_HANDLER,
                    f"semantic_handler:{item.call_identity}",
                    (
                        ("call_identity", item.call_identity),
                        ("implementation_symbol", item.implementation_symbol),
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


__all__ = ["SemanticHandlerScanner"]
