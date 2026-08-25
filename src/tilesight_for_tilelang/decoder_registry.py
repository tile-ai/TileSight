"""Extensible registry for semantic TileLang tile-op decoders."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .models import OperationPlan


@dataclass(frozen=True)
class TileOpDecodeContext:
    operation_id: str
    stable_id: str
    source_path: str
    loop_ids: tuple[str, ...]
    add_buffer: Callable[[Any, str], str]


TileOpDecoder = Callable[[Any, TileOpDecodeContext], OperationPlan]
_DECODERS: dict[str, TileOpDecoder] = {}


def register_tileop_decoder(op_name: str) -> Callable[[TileOpDecoder], TileOpDecoder]:
    """Register one structural decoder without coupling it to the IR walker."""

    def decorator(decoder: TileOpDecoder) -> TileOpDecoder:
        if op_name in _DECODERS:
            raise ValueError(f"A decoder is already registered for {op_name}")
        _DECODERS[op_name] = decoder
        return decoder

    return decorator


def get_registered_tileop_decoder(op_name: str) -> TileOpDecoder | None:
    return _DECODERS.get(op_name)


def registered_tileop_names() -> tuple[str, ...]:
    return tuple(sorted(_DECODERS))
