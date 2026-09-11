"""Atomic report/document publication independent of CLI control."""
from __future__ import annotations
import os
import tempfile
from pathlib import Path
from typing import Any
from tilesight_for_tilelang.contracts.codec.documents import canonical_document_json as canonical_json

def atomic_write_json(path: str | Path, value: Any) -> None:
    atomic_write_bytes(path, canonical_json(value).encode("utf-8"))


def atomic_write_bytes(path: str | Path, value: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
