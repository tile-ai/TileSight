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
    current_operation_id: str = ''
    logical_count: object = None
    logical_count_status: str = 'not_applicable'
    activation: str = 'active'
    charging_relation: str = 'owner'
    charge_ref: str | None = None
    lineage_ref: str | None = None
    diagnostics: tuple = ()


def common_bindings(execution):
    symbols = {s.symbol_id: s.variable for s in execution.selected.queries.index.symbols}
    cta = execution.representative_cta
    coordinates = dict(getattr(cta, 'coordinate_bindings', ()))
    return {symbols[k]: value for k, value in coordinates.items() if k in symbols}


def instance_inputs(execution, work_projection):
    common = common_bindings(execution)
    rows = {row.instance_id: row for row in work_projection}
    if set(rows) != {instance.instance_id for instance in execution.instances}:
        raise ValueError('instance-work projection differs from P1 inventory')
    return tuple(InstanceInput(instance.instance_id, rows[instance.instance_id].workload_ref or '',
        tuple({**common, **{b.variable: b.actual_value for b in instance.bindings
                           if b.actual_value is not None}}.items()),
        instance.cost_weight, rows[instance.instance_id].participant_domain,
        rows[instance.instance_id].work_scope_ref, rows[instance.instance_id].current_operation_id,
        rows[instance.instance_id].logical_count, rows[instance.instance_id].logical_count_status,
        rows[instance.instance_id].activation, rows[instance.instance_id].charging_relation,
        rows[instance.instance_id].charge_ref, rows[instance.instance_id].lineage_ref,
        rows[instance.instance_id].diagnostics) for instance in execution.instances)
