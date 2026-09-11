"""Extensible registry for TileLang primitive semantic handlers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from tilesight_for_tilelang.contracts.semantics.registration import SemanticHandlerRegistration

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
    return tuple(item.call_identity for item in registered_semantic_tileop_handlers())


def registered_semantic_tileop_handlers() -> tuple[SemanticHandlerRegistration, ...]:
    """Return public implementation identities from the live handler table.

    Built-in symbols retain their published compatibility path after relocation;
    the actual callable module and inspectable source are not rewritten.
    Third-party handler identities remain their own module-qualified names.
    """

    return tuple(
        SemanticHandlerRegistration(
            call_identity,
            f"{_public_handler_module(handler.__module__)}.{handler.__qualname__}",
        )
        for call_identity, handler in sorted(_HANDLERS.items())
    )


def _public_handler_module(module: str) -> str:
    if module == "tilesight_for_tilelang.model.semantics.extract":
        return "tilesight_for_tilelang.semantic_extractor"
    return module


__all__ = [
    "SemanticHandlerRegistration",
    "SemanticTileOpHandler",
    "get_semantic_tileop_handler",
    "register_semantic_tileop_handler",
    "registered_semantic_tileop_handlers",
    "registered_semantic_tileop_names",
]
