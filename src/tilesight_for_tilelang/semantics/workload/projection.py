"""Specialize prepared work using explicit P1 inputs; no structure traversal."""
from dataclasses import dataclass
from fractions import Fraction
from math import prod
from ..contracts import LocalWorkFormula
from ..model_facts import Quantity
from ..value_binding import number, storage
from .binding import physical_count, product


@dataclass(frozen=True)
class InstanceWork:
    instance_id: str
    source_id: str
    family: str
    name: str
    quantities: tuple
    multiplicity: tuple
    attributes: tuple
    issues: tuple = ()
    disposition: str = 'costed'


def evaluate(formula, bindings):
    if isinstance(formula, LocalWorkFormula):
        if formula.operator == 'if_then_else':
            condition = evaluate(formula.operands[0], bindings)
            return (None if condition is None else
                    evaluate(formula.operands[1 if condition else 2], bindings))
        values = [evaluate(v, bindings) for v in formula.operands]
        if any(v is None for v in values):
            return None
        if formula.operator == 'product':
            return prod(values)
        if formula.operator == 'fresh_combines':
            return max(values[0] - 1, 0)
        return None
    return number(formula, bindings)


def project_quantities(source, instance):
    """Bind declared quantities only; source reuse references remain upstream."""
    issues = [*source.issues, *getattr(instance, 'diagnostics', ())]
    weight = Fraction(*instance.weight) if instance.weight else None
    if weight is None:
        issues.append('instance_weight_unresolved')
    quantities = []
    for q, formula in zip(source.fact.quantities, source.formulas):
        local_value = evaluate(q.formula, dict(instance.bindings))
        counting_kind = ('collective' if q.basis == 'collective_invocation' else
                         'collective_group' if q.basis == 'collective_group' else
                         source.scalar_domain if q.basis == 'scalar_invocation' else
                         'unresolved')
        domain_count = (evaluate(source.scalar_count, dict(instance.bindings))
                        if counting_kind == 'logical_elements' else
                        evaluate(dict(source.fact.attributes).get('collective_group_count'), dict(instance.bindings))
                        if counting_kind == 'collective_group' else
                        1 if counting_kind == 'collective' else None)
        selected_count = getattr(instance, 'logical_count', None)
        selected_status = getattr(instance, 'logical_count_status', 'not_applicable')
        if (q.basis == 'scalar_invocation' and source.scalar_domain == 'logical_elements'
                and selected_status in ('exact', 'symbolic', 'inactive')):
            formula = product(q.formula, selected_count)
            domain_count = evaluate(selected_count, dict(instance.bindings))
        elif (q.basis == 'scalar_invocation' and source.scalar_domain == 'logical_elements'
              and selected_status == 'unresolved'):
            formula, domain_count = None, None
            issues.append('logical_element_selection_unresolved')
        elif q.basis == 'scalar_invocation' and source.scalar_domain == 'physical_threads' and instance.participants is not None:
            formula = product(q.formula, physical_count(instance.participants))
        elif q.basis == 'scalar_invocation' and source.scalar_domain == 'logical_elements' and (source.logical_participants is not None or instance.participants is not None and not instance.participants.all_threads):
            from .counting_domains import participant_domain_key
            source_resolution_failed = any(issue in source.issues for issue in (
                'logical_participant_membership_unresolved',
                'logical_loop_entry_missing',
                'logical_loop_participant_mismatch'))
            basis = participant_domain_key(source.logical_participants)
            instance_basis = participant_domain_key(instance.participants)
            if source_resolution_failed:
                formula = None
                counting_kind = 'unresolved'
            elif basis is None or basis != instance_basis:
                formula = None
                counting_kind = 'unresolved'
                issues.append('logical_instance_participant_membership_unresolved' if instance_basis is None else
                              'logical_instance_participant_mismatch')
                issues.append('logical_elements_with_partial_participants')
        local = evaluate(formula, dict(instance.bindings))
        value = float(local * weight) if local is not None and weight is not None else None
        if value is None:
            issues.append('numeric_quantity_unresolved:' + q.metric)
        quantities.append(Quantity(q.metric, q.unit, value, q.basis,
            storage(q.memory_scope) if q.memory_scope else None, q.buffer_ref,
            float(local_value) if type(local_value) in (int, float) else None,
            counting_kind,
            float(domain_count) if type(domain_count) in (int, float) else None,
            instance.weight))
    return tuple(quantities), tuple(dict.fromkeys(issues))


def project_instance_work(workload, inputs):
    sources = {o.source_id: o for o in workload.operations}
    grouped = {}
    for item in inputs:
        if getattr(item, 'charging_relation', 'owner') == 'owner':
            grouped.setdefault((item.source_id, item.scope_key), []).append(item.instance_id)
    instances = {key: values[0] for key, values in grouped.items() if len(values) == 1}
    rows = []
    for instance in inputs:
        source = sources.get(instance.source_id)
        if source is None:
            rows.append(InstanceWork(instance.instance_id, instance.source_id, 'unknown', '', (),
                                     instance.weight or (), (), tuple(dict.fromkeys((
                                         *getattr(instance, 'diagnostics', ()), 'workload_fact_missing')))))
            continue
        if source.activation == 'inactive' or getattr(instance, 'activation', 'active') == 'inactive':
            rows.append(InstanceWork(instance.instance_id, instance.source_id, source.fact.family,
                source.fact.name, (), instance.weight or (), (('activation', 'inactive'),),
                disposition='inactive'))
            continue
        work = source.fact
        quantities, quantity_issues = project_quantities(source, instance)
        issues = list(quantity_issues)
        attributes = list(work.attributes)
        reuse = dict(attributes).get('reuse_source')
        if reuse:
            candidates = grouped.get((reuse, instance.scope_key), ())
            target = instances.get((reuse, instance.scope_key))
            if len(candidates) > 1:
                issues.append('reused_value_instance_ambiguous')
            elif target is None:
                issues.append('reused_value_instance_missing')
            else:
                attributes.append(('reuse_instance', target))
        rows.append(InstanceWork(instance.instance_id, instance.source_id, work.family, work.name,
            tuple(quantities), instance.weight or (), tuple((k, str(v)) for k, v in attributes),
            tuple(dict.fromkeys(issues))))
    return tuple(rows)
