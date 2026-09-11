"""Canonical contracts identity kernel definitions."""
from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.identity.common import COVERAGE_IDENTITY_SCHEMA_VERSION
from tilesight_for_tilelang.contracts.identity.common import _require_digest
from tilesight_for_tilelang.contracts.identity.common import _require_text
from tilesight_for_tilelang.contracts.identity.common import _wire_value


@dataclass(frozen=True)
class EntryAttemptKey:
    tileops_revision: str
    entry_surface_id: str
    kernel_class: str
    specialization_digest: str

    def __post_init__(self) -> None:
        _require_text("tileops_revision", self.tileops_revision)
        _require_text("entry_surface_id", self.entry_surface_id)
        _require_text("kernel_class", self.kernel_class)
        if "." not in self.kernel_class:
            raise ValueError("kernel_class must be a fully-qualified Python symbol")
        _require_digest("specialization_digest", self.specialization_digest)

    @property
    def digest(self) -> str:
        return content_digest(
            _wire_value(
                {"schema_version": COVERAGE_IDENTITY_SCHEMA_VERSION, **asdict(self)}
            )
        )


@dataclass(frozen=True)
class CompiledKernelKey:
    entry_attempt: EntryAttemptKey
    primfunc_symbol: str
    primfunc_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.entry_attempt, EntryAttemptKey):
            raise TypeError("entry_attempt must be an EntryAttemptKey")
        _require_text("primfunc_symbol", self.primfunc_symbol)
        _require_digest("primfunc_digest", self.primfunc_digest)

    @property
    def digest(self) -> str:
        return content_digest(
            _wire_value(
                {"schema_version": COVERAGE_IDENTITY_SCHEMA_VERSION, **asdict(self)}
            )
        )
