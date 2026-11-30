"""Detached program contracts on the P3-to-analyze boundary.

V1 is a reportable semantic draft. V2 is closed and contains only public
backend-neutral primitives. The analyze boundary accepts V2 only.
"""
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import json

from ....model_facts import (Quantity, Access, Operation, Launch, Pipeline,
                             Dependency, ParticipantCountFact)


def _plain(value, path='table'):
    if value is None or type(value) is bool:
        return value
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, int):
        return int.__int__(value)
    if isinstance(value, float):
        return float.__float__(value)
    if isinstance(value, (tuple, list)):
        return [_plain(v, path + '[' + str(i) + ']') for i, v in enumerate(value)]
    if is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name), path + '.' + f.name) for f in fields(value)}
    raise TypeError('non-detached program table field: ' + path + ': ' + type(value).__name__)


def _digest(table):
    return hashlib.sha256(json.dumps(table.payload(), sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _tuples(value):
    return tuple(_tuples(x) for x in value) if isinstance(value, list) else value


@dataclass(frozen=True)
class Region:
    region_id: str
    kind: str
    children: tuple = ()
    pipeline: str | None = None
    trip_count: int | None = None
    coordinate_ref: str | None = None


def _region(value):
    return Region(**{**value, 'children': tuple(_region(c) for c in value['children'])})


def _pipelines(payload):
    return tuple(Pipeline(p['pipeline_id'], tuple(p['operations']),
                          tuple(Dependency(**e) for e in p['dependencies']),
                          p['stages'], p.get('serial', False)) for p in payload)


def _launch(payload):
    from ....resource_facts import from_payload
    return Launch(**{**payload, 'grid': _tuples(payload['grid']),
                     'resources': from_payload(payload.get('resources'))}) if payload else None


@dataclass(frozen=True)
class ProgramTable:
    """Reportable V1 draft; semantic fields may still be incomplete."""
    input_identity: str
    root: Region
    pipelines: tuple[Pipeline, ...]
    operations: tuple[Operation, ...]
    launch: Launch | None = None
    requirements: tuple = ()
    ledger: tuple = ()
    assumptions: tuple = ()
    schema: str = 'tilesight-program-table/v1'

    def payload(self):
        return _plain(self)

    @property
    def digest(self):
        return _digest(self)

    @classmethod
    def from_payload(cls, payload):
        if payload['schema'] != 'tilesight-program-table/v1':
            raise ValueError('unsupported draft program table schema')
        operations = []
        for row in payload['operations']:
            participant = row.get('participant_count')
            operations.append(Operation(**{**{k: _tuples(v) for k, v in row.items()
                                               if k != 'participant_count'},
                'quantities': tuple(Quantity(**{k: _tuples(v) for k, v in q.items()})
                                    for q in row['quantities']),
                'accesses': tuple(Access(**{k: _tuples(v) for k, v in a.items()})
                                  for a in row['accesses']),
                'participant_count': (ParticipantCountFact(**{k: _tuples(v) for k, v in participant.items()})
                                      if participant is not None else None)}))
        return cls(payload['input_identity'], _region(payload['root']), _pipelines(payload['pipelines']),
                   tuple(operations), _launch(payload['launch']), _tuples(payload['requirements']),
                   _tuples(payload['ledger']), _tuples(payload.get('assumptions', ())))


ProgramDraftTable = ProgramTable


@dataclass(frozen=True)
class LaunchCoordinate:
    axis: str
    kind: str = 'launch'


@dataclass(frozen=True)
class LoopCoordinate:
    region_id: str
    kind: str = 'loop'


@dataclass(frozen=True)
class CacheAccessSpec:
    tensor: str
    projection: tuple
    extents: tuple
    element_bytes: float
    tensor_shape: tuple


@dataclass(frozen=True)
class ScalarComputeSpec:
    op_class: str
    engine: str
    input_dtype: str
    compute_dtype: str
    result_dtype: str
    count: float
    semantic_flops_per_op: float
    issue_units: float
    kind: str = 'scalar'
    constant_divisor: int | None = None
    nonnegative_dividend: bool = False
    instruction_form: str | None = None


@dataclass(frozen=True)
class GemmComputeSpec:
    m: int
    n: int
    k: int
    batch: int
    a_dtype: str
    b_dtype: str
    result_dtype: str
    compute_dtype: str
    accumulation_dtype: str
    engine: str = 'tensor'
    kind: str = 'gemm'
    assigned_flops: float | None = None


@dataclass(frozen=True)
class ReductionComputeSpec:
    reducer: str
    axis: int
    input_shape: tuple
    output_shape: tuple
    input_dtype: str
    output_dtype: str
    compute_dtype: str
    accumulation_dtype: str
    combine_class: str
    combine_count: float
    engine: str
    semantic_flops_per_op: float
    issue_units: float
    tile_step: int
    kind: str = 'reduction'


@dataclass(frozen=True)
class TransferSpec:
    constructor: str
    src_storage: str
    dst_storage: str
    engine: str
    bytes: float | None = None
    access: CacheAccessSpec | None = None
    kind: str = 'transfer'
    shared_read_service_bytes: float | None = None
    memory_completion_class: str | None = None


@dataclass(frozen=True)
class SyncSpec:
    timing_seconds: float = 0.
    kind: str = 'sync'


PrimitiveSpec = ScalarComputeSpec | GemmComputeSpec | ReductionComputeSpec | TransferSpec | SyncSpec


@dataclass(frozen=True)
class PrimitiveOperation:
    instance_id: str
    source_id: str
    actor: str
    primitive: PrimitiveSpec


@dataclass(frozen=True)
class AnalysisPolicy:
    missing_traffic_policy: str | None = None


def _coordinate(value):
    if value['kind'] == 'launch':
        return LaunchCoordinate(value['axis'])
    if value['kind'] == 'loop':
        return LoopCoordinate(value['region_id'])
    raise ValueError('unknown coordinate kind: ' + str(value.get('kind')))


def _primitive(value):
    kind = value['kind']
    values = {k: _tuples(v) for k, v in value.items() if k != 'kind'}
    if kind == 'scalar':
        return ScalarComputeSpec(**values)
    if kind == 'gemm':
        return GemmComputeSpec(**values)
    if kind == 'reduction':
        return ReductionComputeSpec(**values)
    if kind == 'sync':
        return SyncSpec(**values)
    if kind == 'transfer':
        access = values.get('access')
        if access is not None:
            values['access'] = CacheAccessSpec(access['tensor'], tuple(_coordinate(v) for v in access['projection']),
                                               tuple(access['extents']), access['element_bytes'],
                                               tuple(access['tensor_shape']))
        return TransferSpec(**values)
    raise ValueError('unknown primitive kind: ' + str(kind))


@dataclass(frozen=True)
class AnalyzableProgramTable:
    """Closed V2 table. No compiler-semantic inference is legal downstream."""
    input_identity: str
    root: Region
    pipelines: tuple[Pipeline, ...]
    operations: tuple[PrimitiveOperation, ...]
    launch: Launch
    policy: AnalysisPolicy = AnalysisPolicy()
    assumptions: tuple = ()
    ledger: tuple = ()
    requirements: tuple = ()
    schema: str = 'tilesight-program-table/v2'

    def payload(self):
        return _plain(self)

    @property
    def digest(self):
        return _digest(self)

    @classmethod
    def from_payload(cls, payload):
        if payload['schema'] != 'tilesight-program-table/v2':
            raise ValueError('unsupported analyzable program table schema')
        operations = tuple(PrimitiveOperation(row['instance_id'], row['source_id'], row['actor'],
                                              _primitive(row['primitive'])) for row in payload['operations'])
        return cls(payload['input_identity'], _region(payload['root']), _pipelines(payload['pipelines']),
                   operations, _launch(payload['launch']), AnalysisPolicy(**payload['policy']),
                   _tuples(payload['assumptions']), _tuples(payload['ledger']),
                   _tuples(payload['requirements']))
