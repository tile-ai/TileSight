"""P1-owned coordinate and weight projection; no workload evaluation."""
from dataclasses import dataclass


@dataclass(frozen=True)
class InstanceInput:
    instance_id: str
    source_id: str
    bindings: tuple
    weight: tuple | None
    participants: object = None
    scope_key: str = ''


def common_bindings(execution):
    symbols = {s.symbol_id: s.variable for s in execution.selected.queries.index.symbols}
    cta = execution.representative_cta
    coordinates = dict(getattr(cta, 'coordinate_bindings', ()))
    return {symbols[k]: value for k, value in coordinates.items() if k in symbols}


def instance_inputs(execution):
    common = common_bindings(execution)
    return tuple(InstanceInput(i.instance_id, i.source_operation_id,
        tuple({**common, **{b.variable: b.actual_value for b in i.bindings if b.actual_value is not None}}.items()),
        i.cost_weight, i.participants, i.instance_id[len(i.source_operation_id):]) for i in execution.instances)
