"""Inventory permanent catalog-test claims from bounded test roots."""

from __future__ import annotations

import ast
import inspect
import io
import sys
import unittest
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...providers import resolve_python_symbol
from ...types import FallbackPolicy, TestEvidenceKind
from ..registry import InventoryContext, ScannerResult
from ..types import (
    InventoryObservation,
    ObservationKind,
    ScanCompleteness,
)
from ._common import scanner_result, source_evidence


@contextmanager
def _repository_import_root(root: Path):
    """Resolve repository-owned tests independently of the caller's cwd.

    InventoryContext, rather than ambient ``sys.path``, is the authority for
    the repository being scanned.  Restore the process import path exactly so
    this bounded runtime check does not leak configuration into later scanners.
    """

    previous = tuple(sys.path)
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        sys.path[:] = previous


@dataclass(frozen=True)
class _SourceClaim:
    test_id: str
    rule_ids: tuple[str, ...]
    expected_policy: FallbackPolicy
    evidence_kind: TestEvidenceKind
    unittest_symbol: str
    source: Path


def _decorator_name(node: ast.expr) -> str | None:
    function = node.func if type(node) is ast.Call else node
    if type(function) is ast.Name:
        return function.id
    if type(function) is ast.Attribute:
        return function.attr
    return None


def _enum_member(
    node: ast.expr | None, enum_type: type[Any], default: Any
) -> Any | None:
    if node is None:
        return default
    if type(node) is not ast.Attribute:
        return None
    try:
        return enum_type[node.attr]
    except KeyError:
        return None


def _source_claim(
    decorator: ast.Call,
    *,
    unittest_symbol: str,
    source: Path,
) -> _SourceClaim | None:
    keywords = {item.arg: item.value for item in decorator.keywords if item.arg}
    try:
        test_id = ast.literal_eval(keywords["test_id"])
        rule_ids = ast.literal_eval(keywords["rule_ids"])
    except (KeyError, ValueError, TypeError, SyntaxError):
        return None
    expected_policy = _enum_member(
        keywords.get("expected_policy"),
        FallbackPolicy,
        FallbackPolicy.REJECT,
    )
    evidence_kind = _enum_member(
        keywords.get("evidence_kind"),
        TestEvidenceKind,
        TestEvidenceKind.SYNTHETIC_NEGATIVE,
    )
    if (
        type(test_id) is not str
        or type(rule_ids) is not tuple
        or not rule_ids
        or any(type(item) is not str for item in rule_ids)
        or type(expected_policy) is not FallbackPolicy
        or type(evidence_kind) is not TestEvidenceKind
    ):
        return None
    return _SourceClaim(
        test_id,
        rule_ids,
        expected_policy,
        evidence_kind,
        unittest_symbol,
        source,
    )


def _module_name(context: InventoryContext, source: Path) -> str:
    relative = source.relative_to(context.adapter_repository_root).with_suffix("")
    return ".".join(relative.parts)


def _claims_in_file(
    context: InventoryContext, source: Path
) -> tuple[tuple[_SourceClaim, ...], tuple[str, ...]]:
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    except (OSError, UnicodeError, SyntaxError):
        return (), ("INV_EVIDENCE_UNRESOLVED",)
    module_name = _module_name(context, source)
    decorator_names = {"covers_catalog_rules"}
    for statement in tree.body:
        if type(statement) is ast.ImportFrom:
            for name in statement.names:
                if name.name == "covers_catalog_rules" and name.asname:
                    decorator_names.add(name.asname)
    claims: list[_SourceClaim] = []
    diagnostics: list[str] = []

    def visit_body(body: list[ast.stmt], owners: tuple[str, ...]) -> None:
        for statement in body:
            if type(statement) is ast.ClassDef:
                visit_body(statement.body, (*owners, statement.name))
                continue
            if type(statement) not in (ast.FunctionDef, ast.AsyncFunctionDef):
                continue
            symbol = ".".join((module_name, *owners, statement.name))
            for decorator in statement.decorator_list:
                if _decorator_name(decorator) not in decorator_names:
                    continue
                if type(decorator) is not ast.Call:
                    diagnostics.append("INV_EVIDENCE_UNRESOLVED")
                    continue
                claim = _source_claim(
                    decorator,
                    unittest_symbol=symbol,
                    source=source,
                )
                if claim is None:
                    diagnostics.append("INV_EVIDENCE_UNRESOLVED")
                else:
                    claims.append(claim)

    visit_body(tree.body, ())
    return tuple(claims), tuple(diagnostics)


def _test_ids(suite: unittest.TestSuite) -> tuple[str, ...]:
    result: list[str] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            result.extend(_test_ids(item))
        else:
            result.append(item.id())
    return tuple(result)


class PermanentTestClaimScanner:
    scanner_id = "builtin.permanent_test_claims"
    scanner_version = "1.0"
    scope_id = "adapter.permanent_tests"
    observation_kinds = (ObservationKind.PERMANENT_TEST_CLAIM,)

    def scan(self, context: InventoryContext) -> ScannerResult:
        if not context.tests_root.is_dir():
            return scanner_result(
                self,
                (),
                completeness=ScanCompleteness.FAILED,
                diagnostic_codes=("INV_SCANNER_FAILED",),
            )
        source_claims: list[_SourceClaim] = []
        diagnostics: list[str] = []
        for source in sorted(context.tests_root.rglob("test_*.py")):
            claims, file_diagnostics = _claims_in_file(context, source)
            source_claims.extend(claims)
            diagnostics.extend(file_diagnostics)

        observations: list[InventoryObservation] = []
        with _repository_import_root(context.adapter_repository_root):
            for source_claim in source_claims:
                try:
                    method = resolve_python_symbol(source_claim.unittest_symbol)
                    method_source = inspect.getsourcefile(method)
                    if (
                        method_source is None
                        or Path(method_source).resolve() != source_claim.source.resolve()
                    ):
                        raise ValueError(
                            "runtime test symbol is not owned by its scanned source"
                        )
                    from tests.catalog_coverage import CatalogTestClaim

                    runtime_claim = getattr(method, "__catalog_test_claim__", None)
                    if type(runtime_claim) is not CatalogTestClaim:
                        raise TypeError("runtime method has no exact CatalogTestClaim")
                    expected = CatalogTestClaim(
                        source_claim.test_id,
                        source_claim.rule_ids,
                        source_claim.expected_policy,
                        source_claim.evidence_kind,
                    )
                    if runtime_claim != expected:
                        raise ValueError("source and runtime CatalogTestClaim disagree")
                    suite = unittest.defaultTestLoader.loadTestsFromName(
                        source_claim.unittest_symbol
                    )
                    discovered_ids = _test_ids(suite)
                    runtime_discovered = discovered_ids == (
                        source_claim.unittest_symbol,
                    )
                    owner_symbol = source_claim.unittest_symbol.rsplit(".", 1)[0]
                    owner = resolve_python_symbol(owner_symbol)
                    runtime_skipped = bool(
                        getattr(owner, "__unittest_skip__", False)
                        or getattr(method, "__unittest_skip__", False)
                    )
                    stream = io.StringIO()
                    execution = unittest.TextTestRunner(
                        stream=stream, verbosity=0
                    ).run(suite)
                    runtime_passed = execution.wasSuccessful() and not (
                        execution.skipped or execution.expectedFailures
                    )
                    if not runtime_discovered or runtime_skipped or not runtime_passed:
                        diagnostics.append("INV_EVIDENCE_UNRESOLVED")
                except (
                    AttributeError,
                    ImportError,
                    LookupError,
                    ModuleNotFoundError,
                    OSError,
                    TypeError,
                    ValueError,
                ):
                    runtime_discovered = False
                    runtime_passed = False
                    runtime_skipped = False
                    diagnostics.append("INV_EVIDENCE_UNRESOLVED")

                observations.append(
                    InventoryObservation(
                        ObservationKind.PERMANENT_TEST_CLAIM,
                        f"permanent_test_claim:{source_claim.test_id}",
                        (
                            ("evidence_kind", source_claim.evidence_kind.value),
                            ("expected_policy", source_claim.expected_policy.value),
                            ("rule_ids", source_claim.rule_ids),
                            ("runtime_discovered", runtime_discovered),
                            ("runtime_passed", runtime_passed),
                            ("runtime_skipped", runtime_skipped),
                            ("test_id", source_claim.test_id),
                            ("unittest_symbol", source_claim.unittest_symbol),
                        ),
                        (
                            source_evidence(
                                context,
                                source_claim.source,
                                source_claim.unittest_symbol,
                            ),
                        ),
                        self.scanner_id,
                        self.scanner_version,
                    )
                )

        completeness = (
            ScanCompleteness.PARTIAL if diagnostics else ScanCompleteness.COMPLETE
        )
        return scanner_result(
            self,
            observations,
            completeness=completeness,
            diagnostic_codes=tuple(sorted(set(diagnostics))),
        )


__all__ = ["PermanentTestClaimScanner"]
