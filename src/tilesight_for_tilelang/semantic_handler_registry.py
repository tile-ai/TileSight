"""Extensible registry for TileLang primitive semantic handlers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

SemanticTileOpHandler = Callable[[Any, Any, str, str], Any]
_HANDLERS: dict[str, SemanticTileOpHandler] = {}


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
    return tuple(sorted(_HANDLERS))


__all__ = [
    "SemanticTileOpHandler",
    "get_semantic_tileop_handler",
    "register_semantic_tileop_handler",
    "registered_semantic_tileop_names",
]
