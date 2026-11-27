"""Scoped task-path activation projection over immutable S5 formulas."""
from collections import defaultdict
from dataclasses import replace
from copy import copy
from ...query import Query
from ...contracts import Fact
from ...extraction import key
from ...work.integrate import Integrator, number
from .normalize import variables


def source_graph(module, prepared):
    """One versioned def/use slice, including guards on out-of-branch values."""
    deps = defaultdict(set)
    for ref, expression in module.expressions.items():
        deps[ref].update(r for _, r in expression.children)
        ctx = module.contexts.get(module.expression_contexts.get(ref))
        if ctx:
            deps[ref].update(g for g,_ in (*ctx.effective_model_guards,*ctx.local_guards) if g != ref)
        if ctx and expression.opcode in ('Var', 'SizeVar'):
            definition = ctx.lexical_env.get(expression.symbol_ref)
            if definition:
                deps[ref].add(definition)
        if ctx and expression.opcode == 'BufferLoad':
            definition = ctx.memory_env.get(expression.storage_ref)
            if definition:
                deps[ref].add(definition)
    for ref, definition in module.definitions.items():
        deps[ref].update(d for d in (definition.rhs_ref, *definition.input_refs) if d)
        for guards, alternate in definition.alternatives:
            deps[ref].update(g for g, _ in guards)
            if alternate:
                deps[ref].add(alternate)
        ctx = module.contexts.get(definition.context_ref)
        if ctx:
            deps[ref].update(g for g, _ in (*ctx.effective_model_guards, *ctx.local_guards))
            if definition.kind in ('store', 'effect'):
                prior = ctx.memory_env.get(definition.symbol_ref)
                if prior and prior != ref:
                    deps[ref].add(prior)
    roots = set()
    loop_domains = {n.attributes['axis_id']: tuple(n.expr_refs[f] for f in ('lower','extent') if f in n.expr_refs)
                    for n in module.nodes.values() if n.kind in ('loop','while') and n.attributes.get('axis_id')}
    protocol_events = {p['event_ref'] for p in prepared.protocol_inputs}
    for event in prepared.events.values():
        op = module.operations[event.operation_ref]
        for operand in op.operands:
            deps[operand.expr_ref].update(operand.definition_refs)
        if event.event_id in protocol_events:
            ctx = module.contexts[op.execution_context_ref]
            roots.update(g for g, _ in (*ctx.effective_model_guards, *ctx.local_guards))
            # An enclosing interval controls the number of protocol effects,
            # just as an explicit activation predicate does. Its path-derived
            # inputs must retain protocol semantics before interval averaging.
            roots.update(r for axis in ctx.axes for r in loop_domains.get(axis['axis_id'], ()))
            # Data-transfer addresses are model geometry; protocol resource and
            # scalar parameters (phase, count, queue group, etc.) are identities.
            roots.update(p.expr_ref for p in op.operands if p.role != 'address')
    return deps, roots


def protocol_slice(module, prepared):
    deps, roots = source_graph(module, prepared)
    seen, pending = set(), list(roots)
    while pending:
        ref = pending.pop()
        if ref in seen:
            continue
        seen.add(ref)
        pending.extend(deps.get(ref, ()))
    return seen


def decisions_for(facts, prepared, bindings):
    source = facts.m
    tasks = {source.symbol_objects[s] for s in bindings}
    protected = protocol_slice(source, prepared)
    guards = set()
    for event in prepared.events.values():
        ctx = source.contexts[event.context_ref]
        guards.update(r for r, _ in (*ctx.effective_model_guards, *ctx.local_guards))
    result = []
    for ref in sorted(guards):
        cid = source.expression_contexts.get(ref)
        if cid is None:
            continue
        origin = source.contexts[cid]
        value = facts.q.resolve(ref, origin, 'structure')
        if value.state != 'known' or not hasattr(value.value, 'dtype'):
            continue
        free = variables(facts, value.value)
        if not free or not free <= tasks:
            continue
        bound = facts.q.session.bound_context(origin, bindings)
        n = number(facts.q.simplify(value.value, bound))
        if n is None:
            continue
        result.append(dict(decision_ref='task-path:' + prepared.source_node_ref + ':' + ref,
            source_guard_ref=ref, source_context_ref=cid, definition_view=origin.definition_view,
            selected_polarity=bool(n), role='protocol_activation' if ref in protected else 'representative_task_path',
            affected_operation_refs=(), affected_profile_refs=()))
    return tuple(result)


class TaskQuery(Query):
    """A scoped path view; task coordinates remain symbolic for integration."""
    def __init__(self, module, decisions, prepared):
        self.source_contexts = module.contexts
        self.decisions = {d['source_guard_ref']:d for d in decisions if d['role']=='representative_task_path'}
        deps, _ = source_graph(module, prepared)
        parents = defaultdict(set)
        for ref, children in deps.items():
            for child in children:
                parents[child].add(ref)
        self.affected_by = {r:{d['decision_ref']} for r,d in self.decisions.items()}
        pending = list(self.affected_by)
        while pending:
            child = pending.pop()
            for ref in parents.get(child, ()):
                evidence = self.affected_by.setdefault(ref,set())
                extra = self.affected_by[child] - evidence
                if extra:
                    evidence.update(extra); pending.append(ref)
        self.affected = set(self.affected_by)
        # A chosen path is not a numerical assertion that its old predicate
        # holds at every averaged task. Remove its inherited arithmetic facts.
        absorbed = {cid for cid,ctx in module.contexts.items()
                    if any(g in self.decisions for g,_ in (*ctx.effective_model_guards,*ctx.local_guards))}
        view = copy(module)
        view.contexts = {}
        for cid,ctx in module.contexts.items():
            removed = {k for k,origin in ctx.condition_origins if origin in absorbed}
            view.contexts[cid] = replace(ctx,
                condition_facts=tuple(f for f in ctx.condition_facts if key(f) not in removed),
                condition_origins=tuple((k,o) for k,o in ctx.condition_origins if k not in removed),
                effective_model_guards=tuple(g for g in ctx.effective_model_guards if g[0] not in self.decisions),
                local_guards=tuple(g for g in ctx.local_guards if g[0] not in self.decisions))
        super().__init__(view)
        # Update analyzer domains from the same scoped formulas, outer first.
        # This changes the query view only, never the source contexts.
        for node in module.nodes.values():
            if node.kind!='loop' or not node.attributes.get('axis_id'):
                continue
            refs = {f:r for f,r in node.expr_refs.items() if f in ('lower','extent') and r in self.affected}
            if not refs:
                continue
            changes = {f:self.resolve(r,view.contexts[node.entry_context_ref],'work_domain') for f,r in refs.items()}
            sid = node.attributes['axis_id']
            for cid,ctx in tuple(view.contexts.items()):
                if any(a['axis_id']==sid for a in ctx.axes):
                    view.contexts[cid] = replace(ctx,axes=tuple(dict(a,**changes) if a['axis_id']==sid else a for a in ctx.axes))
            self.invalidate()

    def resolve(self, ref, ctx, purpose='value_dependency'):
        # Redirect source snapshots only. Request-local views may deliberately
        # retain an ID while changing a recurrence frame or writer bindings.
        if ctx is self.source_contexts.get(ctx.context_id):
            ctx = self.m.contexts[ctx.context_id]
        return super().resolve(ref,ctx,purpose)

    def decision(self, ref):
        row = self.decisions.get(ref)
        if row is None:
            return None
        origin = self.m.contexts.get(self.expression_contexts.get(ref))
        if origin and (origin.context_id,origin.definition_view)==(row['source_context_ref'],row['definition_view']):
            return row
        return None

    def _resolve(self, ref, ctx, purpose):
        row = self.decision(ref)
        if row:
            return Fact('known',self.t.const(row['selected_polarity'],'bool'),'modeled',ctx.context_id,
                        origins=(row['decision_ref'],))
        return super()._resolve(ref,ctx,purpose)

    def truth(self, ref, polarity, ctx):
        row = self.decision(ref)
        return row['selected_polarity']==polarity if row else super().truth(ref,polarity,ctx)

    def domain_value(self, ref, context, original):
        if ref not in self.affected:
            return original
        value = self.resolve(ref,self.m.contexts[context],'work_domain')
        return value.value if value.state=='known' else None


def project_profiles(facts, prepared, spec, view):
    """Bind stored formulas in one scoped model view, then close model totals."""
    source, t = facts.m, facts.t
    decisions = spec.get('model_decisions')
    if decisions is None:
        decisions = decisions_for(facts,prepared,spec['task_bindings'])
    query = TaskQuery(source,decisions,prepared)
    by_key = {(d['source_guard_ref'],d['source_context_ref'],d['definition_view']):d for d in decisions}
    applications = defaultdict(set)
    profiles = dict(source.work_profiles)
    for oid in sorted({e.operation_ref for e in prepared.events.values()}):
        op = source.operations[oid]
        operands = {p.operand_id:p for p in op.operands}
        for ref in op.work.get('profile_refs', ()):
            profile = source.work_profiles[ref]
            projected, applied = [], []
            issues = list(profile['unresolved_fields'])
            for term in profile.get('activation_terms', ()):
                row = by_key.get((term['guard_ref'],term['context_ref'],term['definition_view']))
                if row and row['role']=='representative_task_path' and term['rule']=='resolved_guard':
                    projected.append(t.const(row['selected_polarity']==term['polarity'],'bool'))
                    applied.append(row['decision_ref'])
                elif term['rule']=='resolved_guard' and term['guard_ref'] in query.affected:
                    value = query.resolve(term['guard_ref'],source.contexts[term['context_ref']],'work_guard')
                    applied.extend(query.affected_by[term['guard_ref']])
                    if value.state=='known':
                        projected.append(value.value if term['polarity'] else t.Not(value.value))
                    else:
                        issues.append('model_work_activation_unresolved')
                        projected.append(term['expression'])
                else:
                    projected.append(term['expression'])
            domains = [dict(d) for d in profile['domains']]
            changed = bool(applied)
            for item in profile['quantity'].get('rule_choice_inputs', ()):
                if item['expression_ref'] not in query.affected:
                    continue
                rebound = query.resolve(item['expression_ref'],source.contexts[op.execution_context_ref],'work_choice')
                original = item['source_value']
                equal = (rebound.state==original.state=='known' and
                         query.tvm.ir.structural_equal(rebound.value,original.value))
                if not equal:
                    changed = True
                    issues.append('model_work_rule_choice_rebind_unresolved:' + item['choice'])
            for domain in domains:
                for field, expr_ref in domain.get('formula_refs', {}).items():
                    if expr_ref in query.affected:
                        changed = True
                        applied.extend(query.affected_by[expr_ref])
                        domain[field] = query.domain_value(expr_ref,domain['formula_context_ref'],domain[field])
                        if domain[field] is None:
                            issues.append('model_work_domain_unresolved')
            formula = profile.get('work_formula')
            value = profile.get('work_value_expr',profile['integrand'])
            formula_rows = tuple(a for i in formula['inputs'] for a in (i,*i.get('aliases',()))) if formula else ()
            if formula and any(i['expression_ref'] in query.affected for i in formula_rows):
                changed = True
                applied.extend(d for i in formula_rows for d in query.affected_by.get(i['expression_ref'],()))
                slots = {}
                def input_value(item):
                    if item['expression_ref'] not in query.affected:
                        return item['source_value']
                    operand = operands[item['operand_ref']]
                    ctx = source.contexts[op.execution_context_ref]
                    if item['field']=='value':
                        f = query.resolve(operand.expr_ref,ctx,'work_value')
                        return f.value if f.state=='known' else None
                    from ...queries.descriptors import operand_address
                    address = operand_address(query,op,operand,ctx)
                    data = address.value if address.state=='known' else {}
                    values = data.get(item['field'],())
                    return values[item['index']] if len(values)>item['index'] else None
                for item in formula['inputs']:
                    v = input_value(item)
                    aliases = [input_value(a) for a in item.get('aliases',())]
                    if v is None or any(a is None or not query.tvm.ir.structural_equal(a,v) for a in aliases):
                        issues.append('model_work_formula_input_unresolved')
                    else:
                        slots[item['slot']] = v
                if len(slots)==len(formula['inputs']) and formula['expression'] is not None:
                    value = t.stmt_functor.substitute(formula['expression'],slots)
                    cardinality = profile.get('election_cardinality')
                    if cardinality is not None:
                        value *= cardinality
            if not changed:
                continue
            predicate = t.const(True,'bool')
            for expr in projected:
                predicate = t.And(predicate,expr)
            updated = dict(profile, model_profile_ref='average-model:' + ref,
                           model_decision_refs=tuple(dict.fromkeys(applied)),domains=domains,
                           unresolved_fields=tuple(dict.fromkeys(issues)))
            trait = profile['quantity'].get('integer_division')
            if trait:
                # Pricing hints are not gates. A changed operand cannot borrow
                # a range proof from the earlier S5 scenario. Changed guards
                # and domains can also invalidate a proof of nonnegativity.
                updated['quantity'] = dict(profile['quantity'])
                updated['quantity'].pop('integer_division')
            if value is not None:
                updated['integrand'] = query.tvm.arith.Analyzer().simplify(
                    t.if_then_else(predicate,value,t.const(0,str(value.dtype))))
                from ...work.grid_average import discard_changed_model
                updated = discard_changed_model(updated)
                from ...work.shared_service import discard_changed_model as discard_layout
                updated = discard_layout(updated)
                from ...work.materialization import project as project_materialization
                updated = project_materialization(updated, source.symbol_objects,
                                                   changed_operands=query.affected)
                updated['total'] = Integrator(source.symbol_objects).run(updated['integrand'],domains)
            profiles[ref] = updated
            for decision in applied:
                applications[decision].add((oid,ref))
    view.work_profiles = profiles
    spec['model_decisions'] = tuple(dict(d,
        affected_operation_refs=tuple(sorted({o for o,_ in applications[d['decision_ref']]})),
        affected_profile_refs=tuple(sorted({p for _,p in applications[d['decision_ref']]}))) for d in decisions)
    return view
