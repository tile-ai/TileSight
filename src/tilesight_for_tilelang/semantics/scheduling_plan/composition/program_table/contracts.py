"""Detached P3 handoff. Numeric work is final; no compiler objects belong here."""
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import json


from ....model_facts import Quantity, Access, Operation, Launch


@dataclass(frozen=True)
class Dependency:
    source: str
    source_event: str
    target: str
    target_event: str
    distance: int


@dataclass(frozen=True)
class Pipeline:
    pipeline_id: str
    operations: tuple[str, ...]
    dependencies: tuple[Dependency, ...]
    stages: int | None = None


@dataclass(frozen=True)
class Region:
    region_id: str
    kind: str  # sequence | loop | pipeline | deferred
    children: tuple = ()
    pipeline: str | None = None
    trip_count: int | None = None
    coordinate_ref: str | None = None


@dataclass(frozen=True)
class ProgramTable:
    input_identity: str
    root: Region
    pipelines: tuple[Pipeline, ...]
    operations: tuple[Operation, ...]
    launch: Launch | None = None
    requirements: tuple = ()
    ledger: tuple = ()  # (category, JSON text); no retained upstream objects
    schema: str = 'tilesight-program-table/v1'

    def payload(self):
        # Native FFI strings may subclass str and own handles. asdict deep-copies
        # subclasses; explicitly detach scalar values without invoking deepcopy.
        def plain(value, path='table'):
            if value is None or type(value) is bool:
                return value
            if isinstance(value, str):
                return str.__str__(value)
            if isinstance(value, int):
                return int.__int__(value)
            if isinstance(value, float):
                return float.__float__(value)
            if isinstance(value, (tuple, list)):
                return [plain(v, path + '[' + str(i) + ']') for i, v in enumerate(value)]
            if is_dataclass(value):
                return {f.name: plain(getattr(value, f.name), path + '.' + f.name) for f in fields(value)}
            raise TypeError('non-detached program table field: ' + path + ': ' + type(value).__name__)
        return plain(self)

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(self.payload(), sort_keys=True, separators=(',', ':'),
                                        allow_nan=False).encode()).hexdigest()

    @classmethod
    def from_payload(cls, payload):
        if payload['schema'] != 'tilesight-program-table/v1':
            raise ValueError('unsupported program table schema')
        def tuples(value):
            return tuple(tuples(x) for x in value) if isinstance(value, list) else value
        def region(value):
            return Region(**{**value, 'children': tuple(region(c) for c in value['children'])})
        operations = []
        for row in payload['operations']:
            operations.append(Operation(**{**{k: tuples(v) for k, v in row.items()},
                'quantities': tuple(Quantity(**q) for q in row['quantities']),
                'accesses': tuple(Access(**{k: tuples(v) for k, v in a.items()}) for a in row['accesses'])}))
        pipelines = tuple(Pipeline(p['pipeline_id'], tuple(p['operations']),
                                   tuple(Dependency(**e) for e in p['dependencies']), p['stages'])
                          for p in payload['pipelines'])
        launch = payload['launch']
        return cls(payload['input_identity'], region(payload['root']), pipelines, tuple(operations),
                   Launch(**{**launch, 'grid': tuples(launch['grid'])}) if launch else None,
                   tuples(payload['requirements']), tuples(payload['ledger']))
