"""Experimental S1–S5 entries, stage products and contract checks."""
import hashlib
import time
from collections import Counter
from .contracts import Module, payload
from .extraction import extract
from .selection import select
from .context import build_contexts


def validate(module):
    errors = []
    if module.dependency_plan is not None:
        from .dependency.ws.contracts import validate_inputs
        for ref, prepared in module.dependency_plan.preparations.items():
            errors.extend((ref, code) for code in validate_inputs(module, prepared))
        for link in module.dependency_plan.async_protocol.get('links', ()):
            for side in ('source', 'target'):
                endpoint = link[side]
                region = module.dependency_plan.regions.get(endpoint['region'])
                if region is None or endpoint['event'] not in region.events:
                    errors.append((endpoint['event'], 'async_composition_endpoint_missing'))
            if link['source_event'] not in ('start', 'done') or link['target_event'] != 'start':
                errors.append((link['source']['event'], 'async_composition_event_invalid'))
        for region in module.dependency_plan.regions.values():
            for event in region.events.values():
                model = module.dependency_plan.model
                if model is None:
                    errors.append((event.event_id, 'dependency_model_missing'))
                elif event.event_id in model.layout.event_regions:
                    record = model.event_facts.get(event.event_id)
                    if record is None or record.operation_ref not in model.operations:
                        errors.append((event.event_id, 'dependency_model_operation_missing'))
            for edge in region.constraints:
                if edge.source not in region.events or edge.target not in region.events:
                    errors.append((region.region_id, 'dependency_endpoint_missing'))
                if type(edge.distance) is not int or (edge.distance and region.kind != 'pipeline'):
                    errors.append((region.region_id, 'dependency_distance_invalid'))
                if edge.source_event not in ('start', 'done') or edge.target_event != 'start':
                    errors.append((region.region_id, 'dependency_event_invalid'))
    for normalization in module.normalizations:
        branch = module.nodes.get(normalization['branch_ref'])
        if branch is None or branch.kind != 'branch':
            errors.append((normalization['source_expression_path'], 'normalized_branch_missing'))
        if normalization.get('result_symbol_ref') not in module.symbols:
            errors.append((normalization['source_expression_path'], 'normalized_result_missing'))
    for oid, op in module.operations.items():
        if op.source_id not in module.source_operations:
            errors.append((oid, 'source_identity_missing'))
        if op.active and op.execution_context_ref not in module.contexts:
            errors.append((oid, 'execution_context_missing'))
        if 'S5' not in module.stages and op.work != {'disposition': 'unvisited'}:
            errors.append((oid, 'premature_work_binding'))
        if 'S5' in module.stages:
            if op.work.get('disposition') == 'unvisited':
                errors.append((oid, 'work_not_visited'))
            for ref in op.work.get('profile_refs', ()):
                profile = module.work_profiles.get(ref)
                if profile is None or profile['source_operation_ref'] != op.source_id:
                    errors.append((oid, 'work_profile_source_missing'))
                elif profile['context_revision'] != module.contexts[op.execution_context_ref].revision:
                    errors.append((oid, 'work_profile_context_stale'))
        for operand in op.operands:
            if operand.expr_ref not in module.expressions:
                errors.append((oid, 'operand_expression_missing'))
            if op.active and any(d not in module.definitions for d in operand.definition_refs):
                errors.append((oid, 'operand_definition_missing'))
    while_models = {n.attributes['axis_id']: n for n in module.nodes.values()
                    if n.kind == 'while' and not n.ws_scope and n.attributes.get('extent_model')}
    for ctx in module.contexts.values():
        if not module.model_revision and ctx.source_reachability != ctx.effective_model_guards:
            errors.append((ctx.context_id, 'premature_representative_selection'))
        if module.model_revision:
            permitted = {(s['condition_ref'], s['edge'] == 'then') for s in module.selections.values()
                         if s['certainty'] == 'modeled' and not s.get('model_predicate_ref')}
            for axis in ctx.axes:
                node = while_models.get(axis['axis_id'])
                model = node.attributes['extent_model'] if node else {}
                if (model.get('policy') == 'while_two_rounds' and model.get('count') == 2
                        and model.get('is_upper_bound') is False
                        and model.get('source_condition_ref') == node.expr_refs['condition']
                        and axis.get('extent_model') == model
                        and axis['extent'].state == 'known' and axis['extent'].certainty == 'modeled'
                        and int(axis['extent'].value) == 2):
                    permitted.add((model['source_condition_ref'], True))
            for s in module.selections.values():
                if s.get('model_predicate_ref'):
                    for polarity in (True, False):
                        if (s['model_predicate_ref'], polarity) in ctx.effective_model_guards:
                            permitted.add((s['condition_ref'], polarity))
            if set(ctx.source_reachability) - set(ctx.effective_model_guards) - permitted:
                errors.append((ctx.context_id, 'model_guard_removed_without_selection'))
            if ctx.revision != module.model_revision or ctx.definition_view != 'model':
                errors.append((ctx.context_id, 'stale_model_context'))
    if module.model_revision:
        cta_axes = {a['axis_id'] for c in module.source_contexts.values() for a in c.axes if a['kind'] == 'CTA'}
        if set(module.coordinate_bindings) - cta_axes:
            errors.append((module.root_ref, 'representative_iteration_leaked_into_coordinates'))
        for r, s in module.selections.items():
            if module.nodes[r].ws_scope and s['certainty'] == 'modeled' and s['policy'] != 's4_timeout_coarse_serial/v1':
                policy = module.nodes[r].attributes.get('ws_branch_policy', {})
                numerical = (s['policy'] in ('modeled_first', 'modeled_conjuncts')
                             and policy.get('policy') == s['policy']
                             and not s.get('selection_bindings')
                             and all(t.get('policy') in ('proved', 'modeled_first')
                                     and not t.get('selection_bindings') for t in s.get('terms', ())))
                if not numerical:
                    errors.append((r, 'ws_representative_branch_selected'))
            from .scenario_evidence import iteration_choices
            evidence = [s]
            ancestor = module.nodes.get(module.nodes[r].parent_ref)
            while ancestor:
                evidence.append(module.selections.get(ancestor.node_id, {}))
                ancestor = module.nodes.get(ancestor.parent_ref)
            _, conflicts = iteration_choices(evidence)
            if conflicts:
                errors.append((r, 'representative_selection_bindings_conflict'))
        for op in module.operations.values():
            if op.active and op.participants.value['derived_from_context_revision'] != module.model_revision:
                errors.append((op.instance_id, 'stale_participant_domain'))
    return errors


def analyze_s3(prim, *, bindings=None, device=None, source_digest=None, shared_read_layouts=(), global_read_engines=()):
    digest = source_digest or hashlib.sha256(prim.script().encode()).hexdigest()
    module = Module(digest, bindings=dict(bindings or {}), device=device,
                    shared_read_layouts=tuple(shared_read_layouts), global_read_engines=tuple(global_read_engines))
    from .normalization import normalize
    start = time.perf_counter()
    normalized, module.normalizations = normalize(prim)
    module.stages['S0'] = dict(status='completed', seconds=time.perf_counter() - start,
                             expression_branches=len(module.normalizations))
    for name, fn in (('S1', lambda: extract(module, prim, normalized=normalized)), ('S2', lambda: select(module)),
                     ('S3', lambda: build_contexts(module))):
        start = time.perf_counter()
        fn()
        module.stages[name] = dict(status='completed', seconds=time.perf_counter() - start,
            operation_count=len(module.operations), node_count=len(module.nodes))
    for owner, code in validate(module):
        module.finding('S3', code, owner)
    return module


def analyze_s4(prim, *, bindings=None, device=None, source_digest=None, selection_budget=65536, s4_timeout_seconds=None):
    from .scenarios import select_scenarios
    source = analyze_s3(prim, bindings=bindings, device=device, source_digest=source_digest)
    start = time.perf_counter()
    module = select_scenarios(source, budget=selection_budget, s4_timeout_seconds=s4_timeout_seconds)
    module.stages['S4'] = dict(status=module.stages.get('S4', {}).get('status', 'completed'), seconds=time.perf_counter() - start,
        operation_count=len(module.operations), node_count=len(module.nodes), model_revision=module.model_revision)
    for owner, code in validate(module):
        module.finding('S4', code, owner)
    return module


def analyze_s5(prim, *, bindings=None, device=None, source_digest=None,
               selection_budget=65536, integration_budget=65536, s4_timeout_seconds=None):
    from .work import bind_work
    source = analyze_s4(prim, bindings=bindings, device=device, source_digest=source_digest,
                        selection_budget=selection_budget, s4_timeout_seconds=s4_timeout_seconds)
    start = time.perf_counter()
    module = bind_work(source, budget=integration_budget)
    module.stages['S5'] = dict(status='completed', seconds=time.perf_counter() - start,
        operation_count=len(module.operations), profile_count=len(module.work_profiles))
    for owner, code in validate(module):
        module.finding('S5', code, owner)
    return module


def analyze_s6(prim, *, inner_loop_mode='cap16', inner_instance_budget=4096, **kwargs):
    from .dependency import analyze_dependencies
    source = analyze_s5(prim, **kwargs)
    start = time.perf_counter()
    module = analyze_dependencies(source, inner_loop_mode=inner_loop_mode, inner_instance_budget=inner_instance_budget)
    module.stages['S6'] = dict(status='completed', seconds=time.perf_counter() - start,
                             **module.dependency_plan.coverage)
    return module


def report(module, *, details=True):
    active = [op for op in module.operations.values() if op.active]
    scenario = module.scenarios.get('scenario:0', {})
    approximation = {k: scenario[k] for k in ('analysis_mode', 'trigger', 's4_timeout_seconds', 's4_elapsed_seconds', 'approximations') if k in scenario}
    return dict(schema='tilesight-operation-frontend/v1', stop_after='S7' if 'S7' in module.stages else 'S6' if 'S6' in module.stages else 'S5' if 'S5' in module.stages else 'S4' if module.model_revision else 'S3',
        approximation=approximation if scenario.get('analysis_mode') else None,
        source_digest=module.source_digest, stages=module.stages,
        model_abstractions=(dict(decisions=payload(module.dependency_plan.model.decisions),
            source_differences=payload(module.dependency_plan.model.source_differences))
            if module.dependency_plan is not None and module.dependency_plan.model is not None else None),
        summary=dict(operations=len(module.operations), active_operations=len(active),
            contexts=len(module.contexts), loops=sum(n.kind in ('loop', 'while') for n in module.nodes.values()),
            ws_nodes=sum(n.ws_scope for n in module.nodes.values()),
            semantics=dict(Counter(op.semantics['kind'] for op in active)),
            work_dispositions=dict(Counter(op.work['disposition'] for op in active)),
            work_cost_policies=dict(Counter(policy for op in active
                for policy in {row['policy_ref'] for row in op.work.get('policy_dispositions', ())})),
            work_profiles=len(module.work_profiles),
            publication_witnesses_by_assumption=dict(Counter(
                row['assumption'] for row in module.publication_evidence)),
            dependency=(module.dependency_plan.coverage if module.dependency_plan is not None else None),
            operand_values=dict(Counter(o.resolved_value.state for op in active for o in op.operands)),
            operand_addresses=dict(Counter(o.address.state for op in active for o in op.operands)),
            unresolved_reasons=dict(Counter(f.reason for op in active for o in op.operands
                for f in (o.resolved_value, o.address) if f.state == 'unresolved')),
            contract_errors=validate(module)), findings=module.findings,
        module=payload(module) if details else None)
