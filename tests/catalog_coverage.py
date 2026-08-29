"""Stable rule-coverage metadata attached to permanent unittest methods."""

from __future__ import annotations

import io
import unittest
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from tilesight_for_tilelang.catalog.providers import resolve_python_symbol
from tilesight_for_tilelang.catalog.registry import CatalogRegistry
from tilesight_for_tilelang.catalog.types import (
    FallbackPolicy,
    TestEvidenceKind,
    require_catalog_id,
)


@dataclass(frozen=True)
class CatalogTestClaim:
    test_id: str
    rule_ids: tuple[str, ...]
    expected_policy: FallbackPolicy
    evidence_kind: TestEvidenceKind


_TestMethod = TypeVar("_TestMethod", bound=Callable[..., object])


def covers_catalog_rules(
    *,
    test_id: str,
    rule_ids: tuple[str, ...],
    expected_policy: FallbackPolicy = FallbackPolicy.REJECT,
    evidence_kind: TestEvidenceKind = TestEvidenceKind.SYNTHETIC_NEGATIVE,
) -> Callable[[_TestMethod], _TestMethod]:
    require_catalog_id(test_id, "test")
    if type(rule_ids) is not tuple or not rule_ids:
        raise ValueError("catalog test claim requires rule IDs")
    for rule_id in rule_ids:
        require_catalog_id(rule_id, "rule")
    if len(rule_ids) != len(set(rule_ids)):
        raise ValueError("catalog test claim cannot repeat rule IDs")
    if type(expected_policy) is not FallbackPolicy:
        raise TypeError("expected_policy must be FallbackPolicy")
    if type(evidence_kind) is not TestEvidenceKind:
        raise TypeError("evidence_kind must be TestEvidenceKind")
    claim = CatalogTestClaim(test_id, rule_ids, expected_policy, evidence_kind)

    def decorator(method: _TestMethod) -> _TestMethod:
        if hasattr(method, "__catalog_test_claim__"):
            raise ValueError(
                f"test method {method.__qualname__} already has a catalog claim"
            )
        method.__catalog_test_claim__ = claim
        return method

    return decorator


def validate_registered_test_claims(registry: CatalogRegistry) -> tuple[str, ...]:
    errors: list[str] = []
    for descriptor in registry.tests():
        try:
            method = resolve_python_symbol(descriptor.unittest_symbol)
        except (AttributeError, ImportError, ModuleNotFoundError) as error:
            errors.append(f"{descriptor.id}: unresolved unittest symbol: {error}")
            continue
        claim = getattr(method, "__catalog_test_claim__", None)
        if type(claim) is not CatalogTestClaim:
            errors.append(f"{descriptor.id}: unittest method has no CatalogTestClaim")
            continue
        expected = CatalogTestClaim(
            descriptor.id,
            descriptor.rule_ids,
            descriptor.expected_policy,
            descriptor.evidence_kind,
        )
        if claim != expected:
            errors.append(f"{descriptor.id}: descriptor/decorator claim mismatch")
            continue
        suite = unittest.defaultTestLoader.loadTestsFromName(descriptor.unittest_symbol)
        discovered_ids = tuple(test.id() for test in suite)
        if discovered_ids != (descriptor.unittest_symbol,):
            errors.append(
                f"{descriptor.id}: unittest discovery returned {discovered_ids!r}"
            )
        owner_symbol = descriptor.unittest_symbol.rsplit(".", 1)[0]
        owner = resolve_python_symbol(owner_symbol)
        if getattr(owner, "__unittest_skip__", False) or getattr(
            method, "__unittest_skip__", False
        ):
            errors.append(f"{descriptor.id}: permanent catalog test is skipped")
    return tuple(errors)


def run_registered_tests(registry: CatalogRegistry) -> tuple[str, ...]:
    """Execute the exact permanent-test set named by the catalog."""

    suite = unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromName(descriptor.unittest_symbol)
        for descriptor in registry.tests()
    )
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    if result.wasSuccessful():
        return ()
    return tuple(
        f"{test.id()}: {text.splitlines()[-1] if text.splitlines() else 'failed'}"
        for test, text in (*result.failures, *result.errors)
    )


__all__ = [
    "CatalogTestClaim",
    "covers_catalog_rules",
    "run_registered_tests",
    "validate_registered_test_claims",
]
