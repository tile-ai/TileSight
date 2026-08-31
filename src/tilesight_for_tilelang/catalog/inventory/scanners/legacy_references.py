"""Bounded AST inventory of references to the frozen Stage-D legacy set."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

from ..registry import InventoryContext, ScannerResult
from ..types import InventoryObservation, ObservationKind, ScanCompleteness
from ._common import scanner_result, source_evidence
from ._python_ast import LexicalBindingIndex, adapter_module_name, literal_text


@dataclass(frozen=True)
class _LegacyTarget:
    target_id: str
    symbol: str
    match_descendants: bool


_LEGACY_TARGETS = (
    _LegacyTarget(
        "LEGACY.TILELANG_DECODER_MODULE.V1",
        "tilesight_for_tilelang.tilelang_decoder",
        True,
    ),
    _LegacyTarget(
        "LEGACY.DECODER_REGISTRY_MODULE.V1",
        "tilesight_for_tilelang.decoder_registry",
        True,
    ),
    _LegacyTarget(
        "LEGACY.VNEXT_TO_LEGACY_PROJECTOR.V1",
        "tilesight_for_tilelang.legacy_projector.project_vnext_bundle_to_legacy",
        False,
    ),
    _LegacyTarget(
        "LEGACY.KERNEL_PLAN.V1",
        "tilesight_for_tilelang.models.KernelPlan",
        False,
    ),
    _LegacyTarget(
        "LEGACY.PRIMITIVE_GRAPH_MODULE.V1",
        "tilesight_for_tilelang.primitive_graph",
        True,
    ),
    _LegacyTarget(
        "LEGACY.GEMM_SCHEDULE_MODULE.V1",
        "tilesight_for_tilelang.gemm_schedule",
        True,
    ),
)


def _target_for(symbol: str | None) -> _LegacyTarget | None:
    if symbol is None:
        return None
    for target in _LEGACY_TARGETS:
        if symbol == target.symbol or (
            target.match_descendants and symbol.startswith(f"{target.symbol}.")
        ):
            return target
    return None


def _definition_module(target: _LegacyTarget) -> str:
    if target.match_descendants:
        return target.symbol
    return target.symbol.rsplit(".", 1)[0]


def _observation(
    scanner,
    context: InventoryContext,
    source: Path,
    module_name: str,
    node: ast.AST,
    target: _LegacyTarget | None,
    symbol: str | None,
    reference_kind: str,
    evidence_status: str,
) -> InventoryObservation:
    relative = source.relative_to(context.adapter_repository_root).as_posix()
    target_id = target.target_id if target is not None else None
    target_symbol = target.symbol if target is not None else None
    return InventoryObservation(
        ObservationKind.LEGACY_REFERENCE,
        f"legacy_reference:{relative}:{node.lineno}:{node.col_offset}:"
        f"{target_id or 'unresolved'}:{reference_kind}:{symbol or 'unresolved'}",
        (
            ("column", node.col_offset),
            ("evidence_status", evidence_status),
            ("line", node.lineno),
            ("reference_kind", reference_kind),
            ("referrer_module", module_name),
            ("resolved_symbol", symbol),
            ("target_id", target_id),
            ("target_symbol", target_symbol),
        ),
        (
            source_evidence(
                context,
                source,
                f"{module_name}:{node.lineno}:{node.col_offset}",
            ),
        ),
        scanner.scanner_id,
        scanner.scanner_version,
    )


class LegacyReferenceScanner:
    scanner_id = "builtin.legacy_references"
    scanner_version = "1.0"
    scope_id = "adapter.legacy_references"
    observation_kinds = (ObservationKind.LEGACY_REFERENCE,)

    def scan(self, context: InventoryContext) -> ScannerResult:
        root = context.adapter_source_package_root
        if not root.is_dir():
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.FAILED,
                diagnostic_codes=("INV_SCANNER_FAILED",),
            )
        observations: list[InventoryObservation] = []
        failures = 0
        unresolved = 0
        parsed_files = 0
        for source in sorted(root.rglob("*.py")):
            try:
                tree = ast.parse(
                    source.read_text(encoding="utf-8"), filename=str(source)
                )
                module_name = adapter_module_name(context, source)
                bindings = LexicalBindingIndex(
                    module_name,
                    tree,
                    is_package=source.name == "__init__.py",
                )
            except (OSError, SyntaxError, UnicodeError, ValueError):
                failures += 1
                continue
            parsed_files += 1
            parents = {
                child: parent
                for parent in ast.walk(tree)
                for child in ast.iter_child_nodes(parent)
            }
            for node in ast.walk(tree):
                if type(node) is ast.Import:
                    for alias in node.names:
                        target = _target_for(alias.name)
                        if target is None or module_name == _definition_module(target):
                            continue
                        observations.append(
                            _observation(
                                self,
                                context,
                                source,
                                module_name,
                                node,
                                target,
                                alias.name,
                                "import",
                                "resolved",
                            )
                        )
                elif type(node) is ast.ImportFrom:
                    for alias in node.names:
                        local_name = alias.asname or alias.name
                        binding = bindings.binding_for_name(local_name, node)
                        symbol = binding.symbol if binding is not None else None
                        target = _target_for(symbol)
                        if target is None or module_name == _definition_module(target):
                            continue
                        observations.append(
                            _observation(
                                self,
                                context,
                                source,
                                module_name,
                                node,
                                target,
                                symbol,
                                "from_import",
                                "resolved",
                            )
                        )
                elif type(node) in {ast.Name, ast.Attribute}:
                    if type(parents.get(node)) is ast.Attribute:
                        continue
                    if not isinstance(node.ctx, ast.Load):
                        continue
                    provenance = bindings.expression_provenance(node)
                    symbols = provenance.symbols
                    targets = tuple(
                        (symbol, target)
                        for symbol in symbols
                        if (target := _target_for(symbol)) is not None
                        and module_name != _definition_module(target)
                    )
                    if not targets:
                        continue
                    candidate_targets = tuple(_target_for(symbol) for symbol in symbols)
                    target_ids = {
                        target.target_id
                        for target in candidate_targets
                        if target is not None
                    }
                    all_candidates_are_target = all(
                        target is not None for target in candidate_targets
                    )
                    status = (
                        "resolved"
                        if provenance.complete
                        and all_candidates_are_target
                        and len(target_ids) == 1
                        else "unresolved"
                    )
                    if status == "unresolved":
                        unresolved += 1
                    for symbol, target in targets:
                        observations.append(
                            _observation(
                                self,
                                context,
                                source,
                                module_name,
                                node,
                                target,
                                symbol,
                                (
                                    "attribute"
                                    if type(node) is ast.Attribute
                                    else "name"
                                ),
                                status,
                            )
                        )
                elif type(node) is ast.Call:
                    provenance = bindings.expression_provenance(node.func)
                    call_symbols = provenance.symbols
                    if type(node.func) is ast.Subscript:
                        targets = tuple(
                            (symbol, target)
                            for symbol in call_symbols
                            if (target := _target_for(symbol)) is not None
                            and module_name != _definition_module(target)
                        )
                        candidate_targets = tuple(
                            _target_for(symbol) for symbol in call_symbols
                        )
                        target_ids = {
                            target.target_id
                            for target in candidate_targets
                            if target is not None
                        }
                        status = (
                            "resolved"
                            if provenance.complete
                            and candidate_targets
                            and all(target is not None for target in candidate_targets)
                            and len(target_ids) == 1
                            else "unresolved"
                        )
                        if targets and status == "unresolved":
                            unresolved += 1
                        for symbol, target in targets:
                            observations.append(
                                _observation(
                                    self,
                                    context,
                                    source,
                                    module_name,
                                    node,
                                    target,
                                    symbol,
                                    "subscript_call",
                                    status,
                                )
                            )
                    import_symbols = tuple(
                        symbol
                        for symbol in call_symbols
                        if symbol.rsplit(".", 1)[-1] in {"import_module", "__import__"}
                    )
                    if not import_symbols:
                        continue
                    symbol = import_symbols[0] if len(import_symbols) == 1 else None
                    call_status = (
                        "resolved"
                        if provenance.complete
                        and len(import_symbols) == len(call_symbols)
                        and len(set(import_symbols)) == 1
                        and symbol is not None
                        else "unresolved"
                    )
                    imported = literal_text(node.args[0]) if node.args else None
                    if imported is not None:
                        normalized = imported.lstrip(".")
                        candidate = (
                            normalized
                            if normalized.startswith("tilesight_for_tilelang")
                            else f"tilesight_for_tilelang.{normalized}"
                        )
                        target = _target_for(candidate)
                        if target is None:
                            continue
                        observations.append(
                            _observation(
                                self,
                                context,
                                source,
                                module_name,
                                node,
                                target,
                                candidate,
                                "dynamic_import_literal",
                                call_status,
                            )
                        )
                        if call_status == "unresolved":
                            unresolved += 1
                    else:
                        unresolved += 1
                        observations.append(
                            _observation(
                                self,
                                context,
                                source,
                                module_name,
                                node,
                                None,
                                symbol,
                                "dynamic_import",
                                "unresolved",
                            )
                        )

        diagnostics: list[str] = []
        if failures:
            diagnostics.append("INV_SCANNER_PARTIAL")
        if unresolved:
            diagnostics.append("INV_EVIDENCE_UNRESOLVED")
        completeness = (
            ScanCompleteness.PARTIAL if failures else ScanCompleteness.COMPLETE
        )
        if not parsed_files:
            completeness = ScanCompleteness.FAILED
            diagnostics = ["INV_SCANNER_FAILED"]
        return scanner_result(
            self,
            observations,
            completeness=completeness,
            diagnostic_codes=tuple(sorted(set(diagnostics))),
        )


__all__ = ["LegacyReferenceScanner"]
