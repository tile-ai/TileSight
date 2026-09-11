"""Bounded production diagnostic emissions and separate test expectations."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, replace
from pathlib import Path

from ..registry import InventoryContext, ScannerResult
from ..types import InventoryObservation, ObservationKind, ScanCompleteness
from ._common import scanner_result, source_evidence
from ._python_ast import (
    LexicalBindingIndex,
    adapter_module_name,
    call_argument,
    dotted_expression,
    literal_text,
    test_module_name,
)

_CODE_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


@dataclass(frozen=True)
class _DiagnosticFactorySpec:
    symbol: str
    code_position: int
    code_keyword: str
    severity_position: int
    severity_keyword: str
    default_severity: str | None


_FACTORIES = (
    _DiagnosticFactorySpec(
        "tilesight_for_tilelang.models.Diagnostic", 0, "code", 1, "severity", None
    ),
    _DiagnosticFactorySpec(
        "tilesight_for_tilelang.catalog.validation.CatalogIssue",
        0,
        "code",
        3,
        "severity",
        "error",
    ),
    _DiagnosticFactorySpec(
        "tilesight_for_tilelang.catalog.validation._issue",
        0,
        "code",
        99,
        "severity",
        "error",
    ),
    _DiagnosticFactorySpec(
        "tilesight_for_tilelang.dependency_projector._diagnostic",
        0,
        "code",
        99,
        "severity",
        "warning",
    ),
    _DiagnosticFactorySpec(
        "tilesight_for_tilelang.entry._error",
        0,
        "code",
        99,
        "severity",
        "error",
    ),
    _DiagnosticFactorySpec(
        "tilesight_for_tilelang.errors.diagnostic_from_exception",
        99,
        "code",
        99,
        "severity",
        "error",
    ),
    _DiagnosticFactorySpec(
        "tilesight_for_tilelang.physical_extractors.tilelang_cuda._diagnostic",
        0,
        "code",
        99,
        "severity",
        "warning",
    ),
    _DiagnosticFactorySpec(
        "tilesight_for_tilelang.plan_validation._error",
        0,
        "code",
        99,
        "severity",
        "error",
    ),
    _DiagnosticFactorySpec(
        "tilesight_for_tilelang.schedule_resolver._diagnostic",
        0,
        "code",
        99,
        "severity",
        "warning",
    ),
    _DiagnosticFactorySpec(
        "tilesight_for_tilelang.vnext_schema._error",
        0,
        "code",
        99,
        "severity",
        "error",
    ),
)
# AST bindings name the actual import spelling, while old callers retain their
# compatibility symbols. Derive aliases from the same factory policy rows.
_RELOCATED_FACTORY_SYMBOLS = {
    "tilesight_for_tilelang.dependency_projector._diagnostic": "tilesight_for_tilelang.model.graph.dependency_projector._diagnostic",
    "tilesight_for_tilelang.schedule_resolver._diagnostic": "tilesight_for_tilelang.model.graph.resolve._diagnostic",
    "tilesight_for_tilelang.models.Diagnostic": "tilesight_for_tilelang.contracts.core.Diagnostic",
    "tilesight_for_tilelang.vnext_schema._error": "tilesight_for_tilelang.contracts.schema.common._error",
    "tilesight_for_tilelang.errors.diagnostic_from_exception": "tilesight_for_tilelang.contracts.errors.diagnostic_from_exception",
    "tilesight_for_tilelang.entry._error": "tilesight_for_tilelang.model.frontend.entry._error",
}
_FACTORIES = (*_FACTORIES, *(
    replace(item, symbol=_RELOCATED_FACTORY_SYMBOLS[item.symbol])
    for item in _FACTORIES if item.symbol in _RELOCATED_FACTORY_SYMBOLS
))
_FACTORY_BY_SYMBOL = {item.symbol: item for item in _FACTORIES}
_FOUNDATIONAL_FACTORIES = {
    "tilesight_for_tilelang.models.Diagnostic",
    "tilesight_for_tilelang.contracts.core.Diagnostic",
    "tilesight_for_tilelang.catalog.validation.CatalogIssue",
}


@dataclass(frozen=True)
class _ParsedModule:
    source: Path
    module_name: str
    tree: ast.Module
    bindings: LexicalBindingIndex


def _parsed_modules(
    context: InventoryContext, root: Path, module_name, *, pattern: str = "*.py"
) -> tuple[tuple[_ParsedModule, ...], int]:
    parsed: list[_ParsedModule] = []
    failures = 0
    for source in sorted(root.rglob(pattern)):
        try:
            text = source.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(source))
            name = module_name(context, source)
            bindings = LexicalBindingIndex(
                name, tree, is_package=source.name == "__init__.py"
            )
        except (OSError, SyntaxError, UnicodeError, ValueError):
            failures += 1
            continue
        parsed.append(
            _ParsedModule(
                source,
                name,
                tree,
                bindings,
            )
        )
    return tuple(parsed), failures


def _static_text(node: ast.expr | None) -> str | None:
    """Prove only a direct string literal; named values remain unresolved."""

    return literal_text(node)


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


def _unregistered_factory_definitions(module: _ParsedModule) -> set[ast.AST]:
    returned_targets: dict[ast.AST, set[str | ast.AST]] = {}
    for statement in ast.walk(module.tree):
        if type(statement) not in {ast.FunctionDef, ast.AsyncFunctionDef}:
            continue
        symbol = module.bindings.scope_for(statement).qualified_name
        if symbol in _FACTORY_BY_SYMBOL:
            continue
        targets: set[str | ast.AST] = set()
        for node in _bounded_function_nodes(statement):
            if type(node) is ast.Return and node.value is not None:
                targets.update(_returned_factory_targets(module, node.value, set()))
        returned_targets[statement] = targets

    known_symbols = set(_FACTORY_BY_SYMBOL)
    known_definitions: set[ast.AST] = set()
    changed = True
    while changed:
        changed = False
        for definition, targets in returned_targets.items():
            if definition in known_definitions:
                continue
            if (targets & known_symbols) or (targets & known_definitions):
                known_definitions.add(definition)
                changed = True
    return known_definitions


def _returned_factory_targets(
    module: _ParsedModule,
    expression: ast.expr,
    visited_bindings: set[int],
) -> set[str | ast.AST]:
    """Find bounded call targets that can be the value of one return expression."""

    if type(expression) is ast.Call:
        targets: set[str | ast.AST] = set(
            module.bindings.expression_candidate_symbols(expression.func)
        )
        targets.update(
            binding.node
            for binding in module.bindings.expression_candidate_bindings(
                expression.func
            )
            if binding.kind == "definition"
        )
        return targets
    if type(expression) in {ast.IfExp, ast.BoolOp}:
        candidates = (
            (expression.body, expression.orelse)
            if type(expression) is ast.IfExp
            else tuple(expression.values)
        )
        result: set[str | ast.AST] = set()
        for candidate in candidates:
            result.update(
                _returned_factory_targets(
                    module,
                    candidate,
                    visited_bindings,
                )
            )
        return result
    if type(expression) is ast.Name:
        result: set[str | ast.AST] = set()
        for binding in module.bindings.bindings_for_name(expression.id, expression):
            if binding.value is None or id(binding) in visited_bindings:
                continue
            result.update(
                _returned_factory_targets(
                    module,
                    binding.value,
                    visited_bindings | {id(binding)},
                )
            )
        return result
    return set()


def _references_unregistered_factory(
    module: _ParsedModule,
    expression: ast.expr,
    definitions: set[ast.AST],
) -> bool:
    return any(
        binding.kind == "definition" and binding.node in definitions
        for binding in module.bindings.expression_candidate_bindings(expression)
    )


def _factory_evidence(
    module: _ParsedModule,
    expression: ast.expr,
    unregistered_factory_definitions: set[ast.AST],
    parameter_factory_nodes: set[ast.AST],
    visited_bindings: frozenset[int] = frozenset(),
) -> bool:
    """Whether bounded provenance relates an expression to a diagnostic factory."""

    provenance = module.bindings.expression_provenance(expression)
    if set(provenance.symbols) & _FACTORY_BY_SYMBOL.keys():
        return True
    for binding in provenance.bindings:
        if (
            binding.kind == "definition"
            and binding.node in unregistered_factory_definitions
        ):
            return True
        if binding.kind == "parameter" and binding.node in parameter_factory_nodes:
            return True
        identity = id(binding)
        if (
            binding.kind == "assignment"
            and binding.value is not None
            and type(binding.value) not in {ast.List, ast.Tuple, ast.Set, ast.Dict}
            and identity not in visited_bindings
            and _factory_evidence(
                module,
                binding.value,
                unregistered_factory_definitions,
                parameter_factory_nodes,
                visited_bindings | {identity},
            )
        ):
            return True

    if type(expression) is ast.Lambda:
        return type(expression.body) is ast.Call and _factory_evidence(
            module,
            expression.body.func,
            unregistered_factory_definitions,
            parameter_factory_nodes,
            visited_bindings,
        )
    if type(expression) is not ast.Call:
        return False

    nested = module.bindings.resolve(expression.func)
    if nested == "builtins.getattr" and len(expression.args) >= 2:
        attribute = literal_text(expression.args[1])
        if attribute is None:
            return False
        bases = module.bindings.expression_provenance(expression.args[0])
        return any(
            f"{base}.{attribute}" in _FACTORY_BY_SYMBOL for base in bases.symbols
        )
    if nested == "functools.partial" and expression.args:
        return _factory_evidence(
            module,
            expression.args[0],
            unregistered_factory_definitions,
            parameter_factory_nodes,
            visited_bindings,
        )
    return False


def _definition_parameter_arguments(
    module: _ParsedModule,
    definition: ast.FunctionDef | ast.AsyncFunctionDef,
    call: ast.Call,
) -> tuple[tuple[ast.arg, ast.expr], ...]:
    positional = [*definition.args.posonlyargs, *definition.args.args]
    dotted = dotted_expression(call.func)
    decorator_provenance = tuple(
        module.bindings.expression_provenance(decorator, decorator)
        for decorator in definition.decorator_list
    )
    is_classmethod = any(
        provenance.complete and provenance.symbols == ("builtins.classmethod",)
        for provenance in decorator_provenance
    )
    classmethod_is_unresolved = not is_classmethod and any(
        "builtins.classmethod" in provenance.symbols or not provenance.complete
        for provenance in decorator_provenance
    )
    offsets = (0,)
    if (
        type(call.func) is ast.Attribute
        and positional
        and positional[0].arg in {"self", "cls"}
    ):
        if is_classmethod or dotted is not None and dotted[0] in {"self", "cls"}:
            offsets = (1,)
        elif classmethod_is_unresolved:
            offsets = (0, 1)
    result: list[tuple[ast.arg, ast.expr]] = []
    for offset in offsets:
        for parameter, argument in zip(positional[offset:], call.args, strict=False):
            result.append((parameter, argument))
    by_name = {
        parameter.arg: parameter
        for parameter in (*positional, *definition.args.kwonlyargs)
    }
    for keyword in call.keywords:
        if keyword.arg is not None and keyword.arg in by_name:
            result.append((by_name[keyword.arg], keyword.value))
    return tuple(result)


def _factory_parameter_nodes(
    module: _ParsedModule,
    unregistered_factory_definitions: set[ast.AST],
) -> set[ast.AST]:
    """Close module-local factory arguments over bounded direct call edges."""

    definitions = tuple(
        node
        for node in ast.walk(module.tree)
        if type(node) in {ast.FunctionDef, ast.AsyncFunctionDef}
    )
    known: set[ast.AST] = set()

    for definition in definitions:
        positional = [*definition.args.posonlyargs, *definition.args.args]
        if definition.args.defaults:
            default_parameters = positional[-len(definition.args.defaults) :]
            for parameter, default in zip(
                default_parameters,
                definition.args.defaults,
                strict=True,
            ):
                if _factory_evidence(
                    module,
                    default,
                    unregistered_factory_definitions,
                    known,
                ):
                    known.add(parameter)
        for parameter, default in zip(
            definition.args.kwonlyargs,
            definition.args.kw_defaults,
            strict=True,
        ):
            if default is not None and _factory_evidence(
                module,
                default,
                unregistered_factory_definitions,
                known,
            ):
                known.add(parameter)

    changed = True
    while changed:
        changed = False
        for call in (node for node in ast.walk(module.tree) if type(node) is ast.Call):
            target_definitions = {
                binding.node
                for binding in module.bindings.expression_candidate_bindings(call.func)
                if binding.kind == "definition"
                and type(binding.node) in {ast.FunctionDef, ast.AsyncFunctionDef}
            }
            for definition in target_definitions:
                for parameter, argument in _definition_parameter_arguments(
                    module,
                    definition,
                    call,
                ):
                    if parameter in known or not _factory_evidence(
                        module,
                        argument,
                        unregistered_factory_definitions,
                        known,
                    ):
                        continue
                    known.add(parameter)
                    changed = True
    return known


def _indirect_factory_reason(
    module: _ParsedModule,
    call: ast.Call,
    unregistered_factory_definitions: set[ast.AST],
    parameter_factory_nodes: set[ast.AST],
) -> str | None:
    if type(call.func) is ast.Subscript:
        return (
            "container_factory_lookup"
            if _factory_evidence(
                module,
                call.func,
                unregistered_factory_definitions,
                parameter_factory_nodes,
            )
            else None
        )
    if type(call.func) is ast.Lambda:
        return (
            "lambda_factory"
            if _factory_evidence(
                module,
                call.func,
                unregistered_factory_definitions,
                parameter_factory_nodes,
            )
            else None
        )
    if type(call.func) is ast.Call:
        nested = module.bindings.resolve(call.func.func)
        if nested in {"builtins.getattr", "functools.partial"} and _factory_evidence(
            module,
            call.func,
            unregistered_factory_definitions,
            parameter_factory_nodes,
        ):
            return "reflective_factory_lookup"
        return None
    if type(call.func) is ast.Attribute:
        if _references_unregistered_factory(
            module,
            call.func,
            unregistered_factory_definitions,
        ):
            return "attribute_unregistered_factory_alias"
        if _factory_evidence(
            module,
            call.func,
            unregistered_factory_definitions,
            parameter_factory_nodes,
        ):
            return "attribute_factory_alias"
        return None
    if type(call.func) is not ast.Name:
        return None
    bindings = module.bindings.bindings_for_name(call.func.id, call.func)
    if not bindings:
        return None
    if any(
        binding.kind == "parameter" and binding.node in parameter_factory_nodes
        for binding in bindings
    ):
        return "parameter_callable"
    assignments = tuple(binding for binding in bindings if binding.kind == "assignment")
    if not assignments:
        return None
    if not _factory_evidence(
        module,
        call.func,
        unregistered_factory_definitions,
        parameter_factory_nodes,
    ):
        return None
    if any(
        type(binding.value) is ast.Lambda
        and _factory_evidence(
            module,
            binding.value,
            unregistered_factory_definitions,
            parameter_factory_nodes,
        )
        for binding in assignments
    ):
        return "lambda_factory"
    return "factory_alias_assignment"


def _diagnostic_observation(
    scanner,
    context: InventoryContext,
    module: _ParsedModule,
    call: ast.Call,
    *,
    code: str | None,
    severity: str | None,
    factory_symbol: str | None,
    status: str,
    reason: str | None,
) -> InventoryObservation:
    subject = (
        f"diagnostic_emission:{module.source.relative_to(context.adapter_repository_root).as_posix()}:"
        f"{call.lineno}:{call.col_offset}"
    )
    return InventoryObservation(
        ObservationKind.DIAGNOSTIC_EMISSION,
        subject,
        (
            ("code", code),
            ("column", call.col_offset),
            ("evidence_role", "production_emission"),
            ("evidence_status", status),
            ("factory_symbol", factory_symbol),
            ("line", call.lineno),
            ("reason", reason),
            ("severity", severity),
        ),
        (
            source_evidence(
                context,
                module.source,
                f"{module.module_name}:{call.lineno}:{call.col_offset}",
            ),
        ),
        scanner.scanner_id,
        scanner.scanner_version,
    )


class ProductionDiagnosticScanner:
    scanner_id = "builtin.production_diagnostics"
    scanner_version = "1.0"
    scope_id = "adapter.production_diagnostics"
    observation_kinds = (ObservationKind.DIAGNOSTIC_EMISSION,)

    def scan(self, context: InventoryContext) -> ScannerResult:
        root = context.adapter_source_package_root
        if not root.is_dir():
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.FAILED,
                diagnostic_codes=("INV_SCANNER_FAILED",),
            )
        modules, failures = _parsed_modules(context, root, adapter_module_name)
        observations: list[InventoryObservation] = []
        unresolved = 0
        for module in modules:
            unregistered = _unregistered_factory_definitions(module)
            factory_parameters = _factory_parameter_nodes(module, unregistered)
            for node in ast.walk(module.tree):
                if type(node) is not ast.Call:
                    continue
                symbol = module.bindings.resolve(node.func)
                spec = _FACTORY_BY_SYMBOL.get(symbol)
                owner = module.bindings.owner_symbol(node)
                if (
                    spec is not None
                    and symbol in _FOUNDATIONAL_FACTORIES
                    and owner in _FACTORY_BY_SYMBOL
                ):
                    continue
                if spec is not None:
                    code_node = call_argument(
                        node, spec.code_position, spec.code_keyword
                    )
                    severity_node = call_argument(
                        node, spec.severity_position, spec.severity_keyword
                    )
                    code = _static_text(code_node)
                    severity = (
                        _static_text(severity_node)
                        if severity_node is not None
                        else spec.default_severity
                    )
                    reason_parts: list[str] = []
                    if code is None:
                        reason_parts.append("dynamic_code")
                    if severity not in {"info", "warning", "error"}:
                        severity = None
                        reason_parts.append("dynamic_severity")
                    status = "resolved" if not reason_parts else "unresolved"
                    if reason_parts:
                        unresolved += 1
                    observations.append(
                        _diagnostic_observation(
                            self,
                            context,
                            module,
                            node,
                            code=code,
                            severity=severity,
                            factory_symbol=symbol,
                            status=status,
                            reason=("+".join(reason_parts) if reason_parts else None),
                        )
                    )
                    continue

                # Preserve the most specific provenance category for
                # receiver/class attributes.  For a plain name, concrete
                # definition identity is stronger than the intervening alias
                # assignment category (and survives later redefinition).
                if type(node.func) is ast.Attribute:
                    reason = _indirect_factory_reason(
                        module,
                        node,
                        unregistered,
                        factory_parameters,
                    )
                    if reason is None and _references_unregistered_factory(
                        module,
                        node.func,
                        unregistered,
                    ):
                        reason = "unregistered_factory"
                elif _references_unregistered_factory(
                    module,
                    node.func,
                    unregistered,
                ):
                    reason = "unregistered_factory"
                else:
                    reason = _indirect_factory_reason(
                        module,
                        node,
                        unregistered,
                        factory_parameters,
                    )
                if reason is None:
                    continue
                code_node = call_argument(node, 0, "code")
                dynamic_code = _static_text(code_node) is None
                if dynamic_code:
                    reason = f"{reason}+dynamic_code"
                unresolved += 1
                observations.append(
                    _diagnostic_observation(
                        self,
                        context,
                        module,
                        node,
                        code=None,
                        severity=None,
                        factory_symbol=symbol,
                        status="unresolved",
                        reason=reason,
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
        if not modules:
            completeness = ScanCompleteness.FAILED
            diagnostics = ["INV_SCANNER_FAILED"]
        return scanner_result(
            self,
            observations,
            completeness=completeness,
            diagnostic_codes=tuple(sorted(set(diagnostics))),
        )


def _contains_code_projection(
    node: ast.AST,
    bindings: LexicalBindingIndex,
    visited_bindings: frozenset[int] = frozenset(),
) -> bool:
    if type(node) is ast.Attribute and node.attr == "code":
        return True
    if type(node) is ast.Subscript and literal_text(node.slice) == "code":
        return True
    if type(node) is ast.Name:
        return any(
            binding.value is not None
            and id(binding) not in visited_bindings
            and _contains_code_projection(
                binding.value,
                bindings,
                visited_bindings | {id(binding)},
            )
            for binding in bindings.bindings_for_name(node.id, node)
        )
    return any(
        _contains_code_projection(child, bindings, visited_bindings)
        for child in ast.iter_child_nodes(node)
    )


def _test_expectations(
    module: _ParsedModule,
) -> tuple[tuple[ast.AST, str, str], ...]:
    tree = module.tree
    bindings = module.bindings

    result: dict[tuple[int, int, str], tuple[ast.AST, str, str]] = {}
    for node in ast.walk(tree):
        if type(node) is ast.Call and type(node.func) is ast.Attribute:
            method = node.func.attr
            if method in {"assertEqual", "assertNotEqual"} and len(node.args) >= 2:
                for projected, expected in (
                    (node.args[0], node.args[1]),
                    (node.args[1], node.args[0]),
                ):
                    code = literal_text(expected)
                    if code is not None and _contains_code_projection(
                        projected, bindings
                    ):
                        result[(node.lineno, node.col_offset, code)] = (
                            node,
                            code,
                            method,
                        )
            elif method in {"assertIn", "assertNotIn"} and len(node.args) >= 2:
                code = literal_text(node.args[0])
                if code is not None and _contains_code_projection(
                    node.args[1], bindings
                ):
                    result[(node.lineno, node.col_offset, code)] = (
                        node,
                        code,
                        method,
                    )
        elif type(node) is ast.Compare:
            values = (node.left, *node.comparators)
            if not any(_contains_code_projection(item, bindings) for item in values):
                continue
            for item in values:
                code = literal_text(item)
                if code is not None and _CODE_PATTERN.fullmatch(code):
                    result[(node.lineno, node.col_offset, code)] = (
                        node,
                        code,
                        "comparison",
                    )
    return tuple(result[key] for key in sorted(result))


class TestDiagnosticExpectationScanner:
    scanner_id = "builtin.test_diagnostic_expectations"
    scanner_version = "1.0"
    scope_id = "adapter.test_diagnostic_expectations"
    observation_kinds = (ObservationKind.DIAGNOSTIC_EMISSION,)

    def scan(self, context: InventoryContext) -> ScannerResult:
        root = context.tests_root
        if not root.is_dir():
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.FAILED,
                diagnostic_codes=("INV_SCANNER_FAILED",),
            )
        modules, failures = _parsed_modules(
            context, root, test_module_name, pattern="test_*.py"
        )
        observations: list[InventoryObservation] = []
        for module in modules:
            for node, code, expectation_kind in _test_expectations(module):
                relative = module.source.relative_to(
                    context.adapter_repository_root
                ).as_posix()
                observations.append(
                    InventoryObservation(
                        ObservationKind.DIAGNOSTIC_EMISSION,
                        f"diagnostic_expectation:{relative}:{node.lineno}:"
                        f"{node.col_offset}:{code}",
                        (
                            ("code", code),
                            ("column", node.col_offset),
                            ("evidence_role", "test_expectation"),
                            ("evidence_status", "resolved"),
                            ("expectation_kind", expectation_kind),
                            ("line", node.lineno),
                        ),
                        (
                            source_evidence(
                                context,
                                module.source,
                                f"{module.module_name}:{node.lineno}:{node.col_offset}",
                            ),
                        ),
                        self.scanner_id,
                        self.scanner_version,
                    )
                )
        completeness = (
            ScanCompleteness.PARTIAL if failures else ScanCompleteness.COMPLETE
        )
        diagnostics = ("INV_SCANNER_PARTIAL",) if failures else ()
        if not modules:
            completeness = ScanCompleteness.FAILED
            diagnostics = ("INV_SCANNER_FAILED",)
        return scanner_result(
            self,
            observations,
            completeness=completeness,
            diagnostic_codes=diagnostics,
        )


__all__ = ["ProductionDiagnosticScanner", "TestDiagnosticExpectationScanner"]
