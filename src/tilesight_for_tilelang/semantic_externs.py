"""Versioned semantics for pure external expressions.

This registry is deliberately exact.  An external symbol is interpreted only
when the call operator, callee symbol, and handler schema all match.  Statement
externs and unknown expression externs remain opaque at the extractor boundary.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PureExternalExpressionHandler:
    """Semantic identity assigned to one proven-pure external expression."""

    call_operator: str
    callee_symbol: str
    schema_version: str
    semantic_opcode: str

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.call_operator, self.callee_symbol, self.schema_version)


_HANDLERS = (
    PureExternalExpressionHandler(
        call_operator="tirx.call_extern",
        callee_symbol="tl::tileops_tanh_approx_f32",
        schema_version="v1",
        semantic_opcode="sfu.tanh.approx.f32",
    ),
)
_BY_KEY = {item.key: item for item in _HANDLERS}


def resolve_pure_external_expression(
    call_operator: str,
    callee_symbol: str,
    *,
    schema_version: str = "v1",
) -> PureExternalExpressionHandler | None:
    """Resolve an exact external-expression semantic key, or return ``None``."""

    return _BY_KEY.get((call_operator, callee_symbol, schema_version))


def pure_external_expression_handlers() -> tuple[PureExternalExpressionHandler, ...]:
    """Return the immutable built-in handler inventory for audit tooling."""

    return _HANDLERS


__all__ = [
    "PureExternalExpressionHandler",
    "pure_external_expression_handlers",
    "resolve_pure_external_expression",
]
