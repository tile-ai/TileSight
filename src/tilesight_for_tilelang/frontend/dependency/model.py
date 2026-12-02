"""Seal S6 model facts. No source-module or query back-reference escapes."""
from dataclasses import dataclass, field, fields, is_dataclass
from .layout import index_layout
from .work import IntegralCache, quantities


def snapshot(value):
    """Copy mutable records while preserving immutable native IR identities.

    TVM deepcopy recreates Vars and breaks the relationship between launch
    geometry and symbol_objects. Native expressions are immutable shared facts.
    """
    if is_dataclass(value):
        return type(value)(**{f.name:snapshot(getattr(value,f.name)) for f in fields(value)})
    if isinstance(value,dict):
        return {k:snapshot(v) for k,v in value.items()}
    if isinstance(value,tuple):
        return tuple(snapshot(v) for v in value)
    if isinstance(value,list):
        return [snapshot(v) for v in value]
    return value


@dataclass(frozen=True)
class ModelOperation:
    semantics: dict
    result_specs: tuple
    operands: tuple
    work: dict
    compiler_evidence: dict | None = None


@dataclass(frozen=True)
class EventFacts:
    operation_ref: str
    quantities: tuple
    issues: tuple
    normalization: dict


@dataclass
class Model:
    schema: str = 's6-model/v1'
    operations: dict = field(default_factory=dict)
    event_facts: dict = field(default_factory=dict)
    storages: dict = field(default_factory=dict)
    symbol_objects: dict = field(default_factory=dict)
    layout: object = None
    decisions: tuple = ()
    source_differences: tuple = ()


def seal(module, plan, views=None):
    """Views are S6-local inputs; only closed descriptors/quantities survive."""
    views = views or {}
    model = Model(storages=snapshot(module.storages), symbol_objects=dict(module.symbol_objects),
                  layout=index_layout(plan.structure, plan.regions))
    caches, view_ids, compiler_evidence = {}, {}, {}
    from ..compiler_cost.evidence import EvidenceBuilder
    specs = {id(spec): spec for r in plan.regions.values()
             if (spec := r.boundary.get('persistent_average'))}
    model.decisions = tuple(d for spec in specs.values() for d in spec.get('model_decisions', ()))
    model.source_differences = tuple(d for spec in specs.values() for d in spec.get('source_differences', ()))
    for eid, rid in model.layout.event_regions.items():
        view = views.get(rid, module)
        vid = view_ids.setdefault(id(view), len(view_ids))
        evidence = compiler_evidence.setdefault(vid, EvidenceBuilder(view))
        cache = caches.setdefault(vid, IntegralCache(view))
        event = plan.regions[rid].events[eid]
        source = view.operations[event.operation_ref]
        ref = 'model:' + str(vid) + ':' + event.operation_ref
        if ref not in model.operations:
            model.operations[ref] = ModelOperation(snapshot(source.semantics),
                tuple(snapshot(source.result_specs)), tuple(snapshot(source.operands)),
                dict(disposition=source.work['disposition']), evidence.operation(source))
        if source.work['disposition'] == 'dependency_only' or event.work_allocation.get('work_owner') is False:
            bound, issues = (), ()
        else:
            bound, issues = quantities(view, event, model.layout.enclosing_axes[eid], integrals=cache)
            issues = tuple(dict.fromkeys((*source.work.get('unresolved_fields', ()), *issues)))
        model.event_facts[eid] = EventFacts(ref, snapshot(bound), issues, snapshot(event.work_allocation))
    plan.model = model
    plan.policy['work_profiles'] = 'sealed_model_quantities'
    return model
