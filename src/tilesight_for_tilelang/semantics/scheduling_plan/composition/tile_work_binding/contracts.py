"""Detached contracts for post-P3 primitive binding."""
from dataclasses import dataclass

from ..program_table.contracts import AnalysisPolicy, PrimitiveOperation


@dataclass(frozen=True)
class TileWorkRequirement:
    instance_id: str
    code: str
    missing_fields: tuple[str, ...] = ()

    @property
    def record(self):
        return (self.instance_id, self.code)


@dataclass(frozen=True)
class TileWorkLedgerEntry:
    instance_id: str
    workload_ref: str
    rule: str
    scale: float = 1.0
    assumptions: tuple = ()


@dataclass(frozen=True)
class TileWorkBindingResult:
    operations: tuple[PrimitiveOperation, ...]
    requirements: tuple[TileWorkRequirement, ...] = ()
    ledger: tuple[TileWorkLedgerEntry, ...] = ()
    assumptions: tuple = ()
    policy: AnalysisPolicy = AnalysisPolicy()
    input_digest: str = ''


def validate_binding(result, expected_rows):
    """Prove the exact partition of the normalized operation inventory."""
    rows = tuple(expected_rows)
    semantic = ({row.instance_id: row for row in rows}
                if rows and hasattr(rows[0], 'instance_id') else None)
    expected = set(semantic) if semantic is not None else set(rows)
    bound = [row.instance_id for row in result.operations]
    pending = [row.instance_id for row in result.requirements]
    if len(bound) != len(set(bound)):
        raise ValueError('duplicate tile-work binding')
    if len(pending) != len(set(pending)):
        raise ValueError('duplicate tile-work requirement')
    if set(bound) & set(pending):
        raise ValueError('operation is both tile-work bound and unresolved')
    if set(bound) | set(pending) != expected:
        raise ValueError('tile-work result does not partition normalized operations')
    if semantic is not None:
        for row in result.operations:
            source = semantic[row.instance_id]
            if row.source_id != source.source_id or row.actor != source.actor:
                raise ValueError('tile-work binding identity differs from semantic operation')
    if any(entry.scale != 1.0 for entry in result.ledger):
        raise ValueError('tile-work binding cannot rescale projected work')
