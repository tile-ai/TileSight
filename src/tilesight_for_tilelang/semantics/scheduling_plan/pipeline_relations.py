"""Forward same-round orchestration of P1 instances, not the old source visitor."""
from dataclasses import dataclass, replace

from ..call_descriptions import CALL_DESCRIPTIONS
from ..operations import TILE_FAMILIES, REGISTER_CONTROL, _SYNC_CALLS, pure_value_call
from .pipeline_participants import IssueFrontier, integer
from .access_regions.projection import project_pipeline_accesses
from .pipeline_state import EventEdges, ForwardMemoryState
from .conservative.contracts import ModelAssumption, SourceCertainty, Treatment
from .conservative.policy import decide_dependency
from .pipeline_protocols import capture_protocol, analyze_protocols
from .pipeline_calls import describe_collective, operand_conflicts


@dataclass(frozen=True)
class SameRoundResult:
    projection: object
    relations: tuple
    frontier: object
    issue_first: tuple
    issue_last: tuple
    synchronizations: tuple
    scalar_inputs: tuple
    diagnostics: tuple
    rendezvous_frontier: object = None
    cross_round_status: str = 'not_run'
    source_findings: tuple = ()
    treatments: tuple = ()
    protocol_events: tuple = ()
    protocols: object = None
    collectives: tuple = ()


class _State:
    def __init__(self, edges, symbols):
        self.memory = ForwardMemoryState(edges, equal_symbols=symbols)
        self.issue = IssueFrontier(edges)
        self.sync_memory, self.releases = set(), set()
        self.sync_first, self.sync_prefix = set(), set()

    def fork(self):
        child = _State(self.memory.edges, self.memory.equal_symbols)
        child.memory, child.issue = self.memory.fork(), self.issue.fork()
        child.sync_memory, child.releases = set(self.sync_memory), set(self.releases)
        child.sync_first, child.sync_prefix = set(self.sync_first), set(self.sync_prefix)
        return child

    def join(self, branches):
        self.memory.join([s.memory for s in branches])
        self.issue.join([s.issue for s in branches])
        self.sync_memory = set().union(*(s.sync_memory for s in branches))
        self.releases = set().union(*(s.releases for s in branches))
        self.sync_first = set().union(*(s.sync_first for s in branches))
        self.sync_prefix = set().union(*(s.sync_prefix for s in branches))


def expression_tree(items):
    """Expression paths identify consumers; tuple order does not identify issue order."""
    groups = {}
    for item in items:
        key = (item.endpoint.operation.site.source,
               tuple(getattr(item.endpoint.operation.site, 'occurrence', ())),
               repr(item.endpoint.instance.bindings))
        groups.setdefault(key, []).append(item)
    children, parents = {}, {}
    for group in groups.values():
        paths = {item.endpoint.operation.site.expression_path: item.endpoint.endpoint_id for item in group}
        children.update({identity: set() for identity in paths.values()})
        for path, identity in paths.items():
            candidates = [p for p in paths if len(p) < len(path) and path[:len(p)] == p]
            parent = paths[max(candidates, key=len)] if candidates else (
                paths.get(('store',)) if path == ('value',) else None)
            if parent is not None:
                children[parent].add(identity)
                parents[identity] = parent
    return {identity: tuple(sorted(values)) for identity, values in children.items()}, parents


def analyze_same_round(execution, plan):
    projection = project_pipeline_accesses(execution, plan)
    operations = {item.endpoint.endpoint_id: item for item in projection.operations}
    conditions = {f.instance_id: f for f in execution.conditional_values}
    edges = EventEdges()
    state = _State(edges, projection.equal_symbols)
    diagnostics = set((item.endpoint.endpoint_id, reason) for item in projection.operations for reason in item.pending_findings)
    source_findings = set((item.endpoint.endpoint_id, reason) for item in projection.operations for reason in item.findings)
    treatments = []
    sync_records, scalar_inputs, protocol_events, collectives = [], [], [], []
    visited = set()

    def statement(node, current, optional, protocol_conditional, route):
        items = [operations[i] for i in node.operations if i in operations and operations[i].active]
        if not items:
            return
        visited.update(i.endpoint.endpoint_id for i in items)
        children, parents = expression_tree(items)
        for source, target in parents.items():
            edges.add(source, target, kind='expression_value', evidence='original expression operand path',
                decision=decide_dependency(SourceCertainty(not (
                    source in conditions and not conditions[source].source_definite or
                    any(not u.definite for u in (*operations[source].reads, *operations[source].writes))),
                    'expression source occurrence or access certainty')))
        entries = tuple(identity for identity, values in children.items() if not values)
        exits = tuple(item.endpoint.endpoint_id for item in items
                                         if item.endpoint.endpoint_id not in parents)
        diagnostics.update(operand_conflicts(execution, operations, children, exits))
        domain = replace(items[0].domain, source_definite=all(item.source_definite for item in items))
        if optional:
            domain = replace(domain, definite=False, full_cta=False)
        current.issue.statement(entries, exits, domain)
        if not current.sync_first:
            current.sync_prefix.update(entries)
        for release in sorted(current.releases):
            for target in entries:
                edges.add(release, target, kind='synchronization', evidence='CTA rendezvous release')

        def operation(identity, local, unordered=False):
            item = operations[identity]
            site = item.endpoint.operation.site
            protocol = capture_protocol(item, conditional=protocol_conditional, unordered=unordered, route=route)
            ordinary_supported = False
            reads, writes = item.reads, item.writes
            if optional:
                reads = tuple(replace(use, definite=False, modeled_occurrence=False) for use in reads)
                writes = tuple(replace(use, definite=False, modeled_occurrence=False) for use in writes)
            local.memory.process(identity, reads=reads, writes=writes)
            if (site.kind in ('load', 'store') or site.name == 'tl.tileop.fill') and (reads or writes):
                local.sync_memory.add(identity)
            if protocol.kind != 'ordinary':
                pass  # Mechanism/domain ledger is interpreted after the forward inventory.
            elif site.name in REGISTER_CONTROL:
                args = tuple(getattr(site.expression, 'args', ()))
                noop = site.name == 'tl.no_set_max_nreg'
                valid = not args if noop else (len(args) == 2 and integer(args[0]) is not None
                    and integer(args[1]) in (0, 1))
                reason = ('' if noop else 'register_pool_wait_and_sync_cost_unmodeled') if valid else 'register_control_arguments_unresolved'
                sync_records.append(dict(endpoint=identity, name=site.name,
                    mechanism='register_control', participants=item.domain,
                    arguments=tuple(str(a) for a in args),
                    action=('unknown' if not valid else 'noop' if noop else 'allocate' if integer(args[1]) else 'deallocate'),
                    status=('noop' if noop else 'recognized_unmodeled') if valid else 'pending', reason=reason))
                if not valid:
                    diagnostics.add((identity, reason))
                elif not noop:
                    source_findings.add((identity, reason))
            elif site.name in _SYNC_CALLS or (CALL_DESCRIPTIONS.get(site.name) is not None and
                                         CALL_DESCRIPTIONS[site.name].category == 'synchronization'):
                args = tuple(getattr(site.expression, 'args', ()))
                ordinary = (site.name == 'tirx.tvm_storage_sync' and len(args) == 1 and
                            getattr(args[0], 'value', None) in ('shared', 'shared.dyn'))
                supported = ordinary and item.domain.full_cta and item.definite and not optional and not site.guards and not unordered
                sync_records.append(dict(endpoint=identity, name=site.name, arguments=tuple(str(a) for a in args),
                    participants=item.domain, status='interpreted' if supported else 'pending',
                    reason='' if supported else 'synchronization_mechanism_or_participants_pending'))
                if supported:
                    if not local.sync_first:
                        local.sync_first = {identity}
                    for source in sorted(local.sync_memory):
                        edges.add(source, identity, kind='synchronization',
                                  decision=decide_dependency(ModelAssumption('ordinary memory completes before CTA release')),
                                  evidence='ordinary memory completes before CTA release')
                    local.sync_memory.clear()
                    local.releases = {identity}
                else:
                    diagnostics.add((identity, 'synchronization_mechanism_or_participants_pending'))
            elif (collective := describe_collective(execution, item, operations, children)) is not None:
                collectives.append(collective)
                if collective['status'] != 'interpreted':
                    diagnostics.add((identity, collective['reason']))
            elif (site.kind == 'call' and site.name not in TILE_FAMILIES and
                  site.name not in CALL_DESCRIPTIONS and not pure_value_call(site.name)):
                diagnostics.add((identity, 'operation_completion_semantics_uninterpreted'))
            else:
                ordinary_supported = True
            protocol_events.append(replace(protocol, ordinary_supported=ordinary_supported))

        def evaluate(identity, local, unordered=False):
            operands = children[identity]
            if len(operands) == 1:
                evaluate(operands[0], local, unordered)
            elif operands:
                branches = [local.fork() for _ in operands]
                for child, branch in zip(operands, branches):
                    evaluate(child, branch, True)
                local.join(branches)
            operation(identity, local, unordered)

        if len(exits) == 1:
            evaluate(exits[0], current)
        else:
            branches = [current.fork() for _ in exits]
            for identity, branch in zip(exits, branches):
                evaluate(identity, branch, True)
            if branches:
                current.join(branches)

    def roots(ids):
        items = [operations[i] for i in ids if i in operations and operations[i].active]
        _, parents = expression_tree(items)
        return tuple(i.endpoint.endpoint_id for i in items if i.endpoint.endpoint_id not in parents)

    def control(sources, targets):
        for source in sources:
            for target in targets:
                edges.add(source, target, kind='control_value', evidence='captured condition controls child execution')

    def participant_conflicts(branch_ids):
        from .access_regions.geometry import intersect_regions
        effects = []
        for identities in branch_ids:
            table = {}
            for identity in identities:
                op = operations[identity]
                if op.active and not op.domain.empty:
                    for mode, uses in (('read', op.reads), ('write', op.writes)):
                        for use in uses:
                            table.setdefault(use.region.storage, []).append((identity,mode,use))
            effects.append(table)
        for n, left in enumerate(effects):
            for right in effects[n+1:]:
                for storage, records in left.items():
                    candidates = ([e for values in right.values() for e in values] if storage is None
                                  else [*right.get(storage,()), *right.get(None,())])
                    for a_id, a_mode, a in records:
                        for b_id, b_mode, b in candidates:
                            if 'write' in (a_mode,b_mode) and intersect_regions(a.region,b.region,
                                    equal_symbols=projection.equal_symbols).status != 'empty':
                                diagnostics.add((a_id,b_id,'participant_effect_direction_unresolved'))

    def visit(node, current, optional=False, protocol_conditional=False, route=()):
        if node.kind in ('deferred_region', 'excluded'):
            return
        if node.kind == 'pipeline_loop' and node.node_id != plan.scope_id:
            return
        statement(node, current, optional, protocol_conditional, route)
        initial = set(visited)
        if node.kind in ('participant_group', 'guarded_group'):
            branches, owned = [], []
            for ordinal, (_, child) in enumerate(node.children):
                before = set(visited)
                branch = current.fork()
                visit(child, branch, True, protocol_conditional or node.kind == 'guarded_group',
                      (*route, (node.node_id, ordinal)))
                branches.append(branch); owned.append(visited - before)
            if branches:
                current.join(branches)
            if node.kind == 'guarded_group':
                source_findings.add((node.node_id, 'retained_guard_has_possible_exit_union'))
                treatments.append(Treatment(node.node_id, 'branch_memory_exit', 'assumed',
                    'possible_exit_union', ('retained_guard_has_possible_exit_union',), (node.node_id,)))
            else:
                participant_conflicts(owned)
            control(roots(node.operations), visited - initial)
        else:
            controls = ()
            for role, child in node.children:
                before = set(visited)
                visit(child, current, optional, protocol_conditional, route)
                if role == 'condition':
                    controls = roots(visited - before)
                elif role == 'domains':
                    control(controls, visited - before)

    visit(plan.node, state)
    _scalar_relations(execution, plan, operations, edges, scalar_inputs, diagnostics)
    protocols = analyze_protocols(tuple(protocol_events))
    edges.extend(protocols.relations)
    diagnostics.update(protocols.diagnostics)
    source_findings.update((target, reason) for _, target, reason in state.memory.snapshot().findings)
    diagnostics.update((identity, reason) for reason, ids in state.issue.findings for identity in ids)
    return SameRoundResult(projection, edges.snapshot(), state.memory.snapshot(), tuple(state.issue.first),
        tuple(state.issue.records), tuple(sync_records), tuple(scalar_inputs), tuple(sorted(diagnostics)),
        dict(first=tuple(sorted(state.sync_first)), last=tuple(sorted(state.releases)),
                             prefix=tuple(sorted(state.sync_prefix - state.sync_first)), tail=tuple(sorted(state.sync_memory))),
                           source_findings=tuple(sorted(source_findings)), treatments=tuple(treatments),
                           protocol_events=tuple(protocol_events), protocols=protocols,
                           collectives=tuple(collectives))


def _scalar_relations(execution, plan, operations, edges, inputs, diagnostics):
    """Resolve indexed scalar definitions to their value producers, not names."""
    log = execution.selected.queries
    if log is None:
        return
    index = log.index
    definitions = {d.definition_id: d for d in index.definitions}
    uses = {u.use_id: u for u in index.uses}
    by_source = {}
    for item in operations.values():
        by_source.setdefault(item.endpoint.operation.site.source, []).append(item)

    def binding_key(binding):
        return (binding.source_loop, binding.occurrence, binding.representative_index, binding.actual_value)

    def producers(definition_id, target, seen=frozenset()):
        if definition_id in seen:
            diagnostics.add((target.endpoint.endpoint_id, 'scalar_definition_cycle_pending'))
            return ()
        definition = definitions.get(definition_id)
        if definition is None or definition.kind == 'coordinate':
            return ()
        if definition.kind != 'binding':
            inputs.append(dict(target=target.endpoint.endpoint_id, definition=definition_id,
                               kind=definition.kind, status='external_or_state_binding'))
            return ()
        source_items = [item for item in by_source.get(definition.source, ()) if item.active and
                        item.endpoint.operation.site.expression_path == ('value',)]
        target_keys = {binding_key(b) for b in target.endpoint.instance.bindings}
        matched = [item for item in source_items if all(binding_key(b) in target_keys
                                                      for b in item.endpoint.instance.bindings)]
        if len(matched) == 1:
            return (matched[0].endpoint.endpoint_id,)
        if len(matched) > 1:
            diagnostics.add((target.endpoint.endpoint_id, 'scalar_instance_binding_ambiguous'))
            return ()
        if source_items:
            diagnostics.add((target.endpoint.endpoint_id, 'scalar_instance_binding_unresolved'))
            return ()
        value_use = uses.get(definition.value_use)
        if value_use is not None and (integer(value_use.expression) is not None or
                                      type(value_use.expression).__name__ == 'FloatImm'):
            return ()
        if value_use is not None and type(value_use.expression).__name__ == 'Var':
            return tuple(source for reference in value_use.references
                         for source in producers(reference.definition_id, target, seen | {definition_id}))
        inputs.append(dict(target=target.endpoint.endpoint_id, definition=definition_id,
                           kind='binding', status='pipeline_entry_value'))
        return ()

    for use in index.uses:
        consumers = [item for item in by_source.get(use.source, ()) if item.active]
        if not consumers:
            continue
        for reference in use.references:
            if reference.kind != 'variable' or str(reference.expression.dtype) == 'handle':
                continue
            if any(p.startswith('annotation') for p in reference.path):
                continue
            path = (use.operand, *reference.path)
            matches = [item for item in consumers if
                path[:len(item.endpoint.operation.site.expression_path)] == item.endpoint.operation.site.expression_path]
            if not matches and (use.operand in ('value', 'predicate') or use.operand.startswith('index:')):
                matches = [item for item in consumers if item.endpoint.operation.site.kind == 'store']
            if not matches:
                continue
            depth = max(len(item.endpoint.operation.site.expression_path) for item in matches)
            for target in (item for item in matches if len(item.endpoint.operation.site.expression_path) == depth):
                for source in producers(reference.definition_id, target):
                    edges.add(source, target.endpoint.endpoint_id, kind='scalar_value', evidence=reference.reference_id)
