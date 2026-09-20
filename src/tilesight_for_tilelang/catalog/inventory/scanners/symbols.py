"""Declared component symbols and bounded scheduling-projector references."""

from __future__ import annotations

import ast
import inspect
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...providers import resolve_python_symbol
from ...types import ComponentDescriptor, ComponentKind
from ..registry import InventoryContext, ScannerResult
from ..types import InventoryObservation, ObservationKind, ScanCompleteness
from ._common import SCANNER_EVIDENCE_ERRORS, scanner_result, source_evidence
from ._python_ast import LexicalBindingIndex

_SUSPICIOUS_PROJECTOR_NAME = re.compile(r"(?:project|canonical)", re.IGNORECASE)


@dataclass(frozen=True)
class _ProjectorRoot:
    root_symbol: str
    helper_symbols: tuple[str, ...]


_PROJECTOR_ROOTS = (
    _ProjectorRoot(
        "tilesight_for_tilelang.schedule_resolver.resolve_schedule",
        (
            "tilesight_for_tilelang.schedule_resolver._action_regions",
            "tilesight_for_tilelang.schedule_resolver._resolve_schedule",
            "tilesight_for_tilelang.schedule_resolver.project_schedule_dependencies",
        ),
    ),
    _ProjectorRoot(
        "tilesight_for_tilelang.vnext_schema._validate_resolution_references",
        (),
    ),
)


def _minimum_component_contract(
    component: ComponentDescriptor, symbol: str, value: Any
) -> bool:
    if component.kind is ComponentKind.PHYSICAL_EXTRACTOR:
        if symbol == component.entrypoint_symbol:
            return (
                isinstance(value, type)
                and type(getattr(value, "checkpoint_kind", None)) is str
                and type(getattr(value, "extractor_id", None)) is str
                and callable(getattr(value, "extract", None))
            )
        return callable(value) or isinstance(value, type)
    if component.kind in {
        ComponentKind.SEMANTIC_EXTRACTOR,
        ComponentKind.SEMANTIC_DECODER,
        ComponentKind.PROJECTOR,
        ComponentKind.VALIDATOR,
        ComponentKind.COST_COMPONENT,
        ComponentKind.LEGACY_BRIDGE,
    }:
        return callable(value)
    return False


def _source_for_symbol(symbol: str, value: Any) -> Path:
    source = inspect.getsourcefile(value)
    if source is None:
        raise ValueError(f"cannot locate source for component symbol {symbol!r}")
    return Path(source)


def _component_symbol_observation(
    scanner,
    context: InventoryContext,
    component: ComponentDescriptor,
    symbol: str,
    role: str,
) -> InventoryObservation:
    value = resolve_python_symbol(symbol)
    source = _source_for_symbol(symbol, value)
    contract_valid = _minimum_component_contract(component, symbol, value)
    return InventoryObservation(
        ObservationKind.DECLARED_SYMBOL,
        f"declared_symbol:{component.id}:{role}:{symbol}",
        (
            ("component_id", component.id),
            ("component_kind", component.kind.value),
            ("contract_valid", contract_valid),
            ("role", role),
            ("symbol", symbol),
            ("symbol_kind", "type" if isinstance(value, type) else "callable"),
        ),
        (source_evidence(context, source, symbol),),
        scanner.scanner_id,
        scanner.scanner_version,
    )


def _module_and_function(symbol: str) -> tuple[str, Path, ast.Module, ast.AST]:
    value = resolve_python_symbol(symbol)
    source = _source_for_symbol(symbol, value)
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    module_name = value.__module__
    function_name = value.__name__
    function = next(
        (
            item
            for item in tree.body
            if type(item) in {ast.FunctionDef, ast.AsyncFunctionDef}
            and item.name == function_name
        ),
        None,
    )
    if function is None:
        raise ValueError(f"cannot locate AST definition for {symbol!r}")
    return module_name, source, tree, function


def _function_bindings(
    module_name: str, source: Path, tree: ast.Module, function: ast.AST
) -> LexicalBindingIndex:
    return LexicalBindingIndex(
        module_name, tree, is_package=source.name == "__init__.py"
    )


def _bounded_function_nodes(function: ast.AST) -> tuple[ast.AST, ...]:
    result: list[ast.AST] = []

    def visit(node: ast.AST) -> None:
        result.append(node)
        for child in ast.iter_child_nodes(node):
            if child is not function and type(child) in {
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Lambda,
            }:
                continue
            visit(child)

    visit(function)
    return tuple(result)


def _call_observations(
    scanner,
    context: InventoryContext,
    root_symbol: str,
    caller_symbol: str,
    projector_components: dict[str, str],
) -> tuple[list[InventoryObservation], bool]:
    module_name, source, tree, function = _module_and_function(caller_symbol)
    bindings = _function_bindings(module_name, source, tree, function)
    observations: list[InventoryObservation] = []
    unresolved = False
    for node in _bounded_function_nodes(function):
        if type(node) is not ast.Call:
            continue
        symbol = bindings.resolve(node.func)
        component_id = projector_components.get(symbol or "")
        if component_id is not None:
            observations.append(
                InventoryObservation(
                    ObservationKind.PROJECTOR_REFERENCE,
                    f"projector_reference:{root_symbol}:{caller_symbol}:"
                    f"{node.lineno}:{node.col_offset}:{symbol}",
                    (
                        ("caller_symbol", caller_symbol),
                        ("component_id", component_id),
                        ("evidence_status", "resolved"),
                        ("line", node.lineno),
                        ("reference_kind", "direct_call"),
                        ("root_symbol", root_symbol),
                        ("symbol", symbol),
                    ),
                    (source_evidence(context, source, caller_symbol),),
                    scanner.scanner_id,
                    scanner.scanner_version,
                )
            )
            continue

        dynamic_reason: str | None = None
        if type(node.func) is ast.Subscript:
            dynamic_reason = "container_callable"
        elif type(node.func) is ast.Lambda:
            dynamic_reason = "lambda_callable"
        elif type(node.func) is ast.Call:
            nested = bindings.resolve(node.func.func)
            if nested is not None and nested.rsplit(".", 1)[-1] in {
                "getattr",
                "partial",
            }:
                dynamic_reason = "dynamic_callable"
        elif type(node.func) is ast.Name:
            candidates = bindings.bindings_for_name(node.func.id, node.func)
            if any(binding.kind == "parameter" for binding in candidates):
                dynamic_reason = "parameter_callable"
            elif any(
                binding.kind == "assignment"
                or (
                    binding.kind == "unbound_local"
                    and binding.symbol in projector_components
                )
                for binding in candidates
            ):
                dynamic_reason = "dynamic_callable"
        elif type(node.func) is ast.Attribute:
            targets = set(bindings.expression_candidate_symbols(node.func))
            if targets & projector_components.keys():
                dynamic_reason = "attribute_projector_alias"
        if dynamic_reason is not None:
            unresolved = True
            observations.append(
                InventoryObservation(
                    ObservationKind.PROJECTOR_REFERENCE,
                    f"projector_reference_unresolved:{root_symbol}:{caller_symbol}:"
                    f"{node.lineno}:{node.col_offset}",
                    (
                        ("caller_symbol", caller_symbol),
                        ("component_id", None),
                        ("evidence_status", "unresolved"),
                        ("line", node.lineno),
                        ("reason", dynamic_reason),
                        ("reference_kind", "dynamic_call"),
                        ("root_symbol", root_symbol),
                        ("symbol", None),
                    ),
                    (source_evidence(context, source, caller_symbol),),
                    scanner.scanner_id,
                    scanner.scanner_version,
                )
            )
            continue

        terminal_name = (symbol or "").rsplit(".", 1)[-1]
        if symbol is not None and _SUSPICIOUS_PROJECTOR_NAME.search(terminal_name):
            observations.append(
                InventoryObservation(
                    ObservationKind.PROJECTOR_CANDIDATE,
                    f"projector_candidate:{root_symbol}:{caller_symbol}:"
                    f"{node.lineno}:{node.col_offset}:{symbol}",
                    (
                        ("caller_symbol", caller_symbol),
                        ("evidence_status", "review_only"),
                        ("line", node.lineno),
                        ("reason", "versioned_name_heuristic"),
                        ("root_symbol", root_symbol),
                        ("symbol", symbol),
                    ),
                    (source_evidence(context, source, caller_symbol),),
                    scanner.scanner_id,
                    scanner.scanner_version,
                )
            )
    return observations, unresolved


class DeclaredSymbolProjectorScanner:
    scanner_id = "builtin.declared_symbols_and_projectors"
    scanner_version = "1.0"
    scope_id = "adapter.declared_symbols_and_projectors"
    observation_kinds = (
        ObservationKind.DECLARED_SYMBOL,
        ObservationKind.PROJECTOR_CANDIDATE,
        ObservationKind.PROJECTOR_REFERENCE,
    )

    def scan(self, context: InventoryContext) -> ScannerResult:
        observations: list[InventoryObservation] = []
        failures = 0
        invalid_contracts = 0
        components = context.catalog_registry.components()
        if not components:
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.FAILED,
                diagnostic_codes=("INV_SCANNER_FAILED",),
            )
        for component in components:
            symbols = (
                (component.entrypoint_symbol, "entrypoint"),
                *(
                    (item, "implementation")
                    for item in component.implementation_symbols
                ),
            )
            for symbol, role in symbols:
                try:
                    observation = _component_symbol_observation(
                        self, context, component, symbol, role
                    )
                except (*SCANNER_EVIDENCE_ERRORS, SyntaxError, UnicodeError):
                    failures += 1
                    continue
                if not dict(observation.normalized_payload)["contract_valid"]:
                    invalid_contracts += 1
                observations.append(observation)

        projector_components = {
            symbol: component.id
            for component in components
            if component.kind is ComponentKind.PROJECTOR
            for symbol in (
                component.entrypoint_symbol,
                *component.implementation_symbols,
            )
        }
        # Facades expose the same callable as its canonical model module. Keep
        # both identities so direct canonical imports close the declared binding.
        for symbol, component_id in tuple(projector_components.items()):
            try:
                value = resolve_python_symbol(symbol)
                canonical_symbol = f"{value.__module__}.{value.__qualname__}"
            except SCANNER_EVIDENCE_ERRORS:
                failures += 1
                continue
            projector_components[canonical_symbol] = component_id
        for root in _PROJECTOR_ROOTS:
            root_component = projector_components.get(root.root_symbol)
            if root_component is not None:
                try:
                    value = resolve_python_symbol(root.root_symbol)
                    source = _source_for_symbol(root.root_symbol, value)
                    observations.append(
                        InventoryObservation(
                            ObservationKind.PROJECTOR_REFERENCE,
                            f"projector_reference_root:{root.root_symbol}",
                            (
                                ("caller_symbol", root.root_symbol),
                                ("component_id", root_component),
                                ("evidence_status", "resolved"),
                                ("line", None),
                                ("reference_kind", "bounded_root"),
                                ("root_symbol", root.root_symbol),
                                ("symbol", root.root_symbol),
                            ),
                            (source_evidence(context, source, root.root_symbol),),
                            self.scanner_id,
                            self.scanner_version,
                        )
                    )
                except (*SCANNER_EVIDENCE_ERRORS, SyntaxError, UnicodeError):
                    failures += 1
            for caller in (root.root_symbol, *root.helper_symbols):
                try:
                    found, unresolved = _call_observations(
                        self,
                        context,
                        root.root_symbol,
                        caller,
                        projector_components,
                    )
                except (*SCANNER_EVIDENCE_ERRORS, SyntaxError, UnicodeError):
                    failures += 1
                    continue
                observations.extend(found)
                invalid_contracts += int(unresolved)

        diagnostic_codes: list[str] = []
        if failures:
            diagnostic_codes.append("INV_SCANNER_PARTIAL")
        if invalid_contracts:
            diagnostic_codes.append("INV_EVIDENCE_UNRESOLVED")
        completeness = (
            ScanCompleteness.PARTIAL
            if failures or invalid_contracts
            else ScanCompleteness.COMPLETE
        )
        if failures and not observations:
            completeness = ScanCompleteness.FAILED
            diagnostic_codes = ["INV_SCANNER_FAILED"]
        return scanner_result(
            self,
            observations,
            completeness=completeness,
            diagnostic_codes=tuple(sorted(set(diagnostic_codes))),
        )


__all__ = ["DeclaredSymbolProjectorScanner"]
