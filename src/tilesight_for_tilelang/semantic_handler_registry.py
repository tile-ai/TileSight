"""Extensible registry for TileLang primitive semantic handlers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

SemanticTileOpHandler = Callable[[Any, Any, str, str], Any]
_HANDLERS: dict[str, SemanticTileOpHandler] = {}


@dataclass(frozen=True)
class SemanticHandlerRegistration:
    """Read-only identity of one live semantic handler registration."""

    call_identity: str
    implementation_symbol: str

    def __post_init__(self) -> None:
        for name in ("call_identity", "implementation_symbol"):
            value = getattr(self, name)
            if type(value) is not str or not value or value.strip() != value:
                raise ValueError(
                    f"SemanticHandlerRegistration.{name} must be normalized text"
                )


def register_semantic_tileop_handler(
    call_identity: str,
) -> Callable[[SemanticTileOpHandler], SemanticTileOpHandler]:
    """Register one primitive semantic decoder by normalized call identity."""

    if not call_identity or call_identity.strip() != call_identity:
        raise ValueError("semantic tile-op identity must be normalized and non-empty")

    def decorator(handler: SemanticTileOpHandler) -> SemanticTileOpHandler:
        if call_identity in _HANDLERS:
            raise ValueError(
                f"semantic tile-op handler already registered for {call_identity!r}"
            )
        _HANDLERS[call_identity] = handler
        return handler

    return decorator


def get_semantic_tileop_handler(
    call_identity: str,
) -> SemanticTileOpHandler | None:
    return _HANDLERS.get(call_identity)


def registered_semantic_tileop_names() -> tuple[str, ...]:
    return tuple(item.call_identity for item in registered_semantic_tileop_handlers())


def registered_semantic_tileop_handlers() -> tuple[SemanticHandlerRegistration, ...]:
    """Return a frozen snapshot generated from the live handler table."""

    return tuple(
        SemanticHandlerRegistration(
            call_identity,
            f"{handler.__module__}.{handler.__qualname__}",
        )
        for call_identity, handler in sorted(_HANDLERS.items())
    )


__all__ = [
    "SemanticHandlerRegistration",
    "SemanticTileOpHandler",
    "get_semantic_tileop_handler",
    "register_semantic_tileop_handler",
    "registered_semantic_tileop_handlers",
    "registered_semantic_tileop_names",
]
