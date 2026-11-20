"""Query witnesses from closed mbarrier generations, without scheduling.

The only approximation here lifts a scalar metadata store to a subsequent
full-warp election's selected arrival. The generation, address, writer version
and consumer order must still be proved. The immutable witness table is built
after operation facts are materialized; queries only read it.
"""
from ..contracts import Fact


ASSUMPTION = 'warp_metadata_publication_assumed'


def bind_publications(module):
    from ..dependency.facts import Facts
    from ..dependency.ws.prepare import prepare
    from ..dependency.ws.normalize import normalize
    from ..dependency.ws.ledger import analyze
    from ..dependency.election import cohorts
    from ..elections import identity
    module.publication_evidence = ()
    if not any(o.active and o.semantics.get('thread_election') for o in module.operations.values()):
        return False
    facts = Facts(module)
    rows = []
    roots = [n for n in module.nodes.values() if n.ws_scope and
             not any(p.ws_scope for p in ancestors(module, n))]
    for root in roots:
        prepared = prepare(facts, root, select_loops=False)
        # Query only channels with an elected release. Preserve every effect
        # on those hardware channels, including non-elected contributors and
        # transactions; unrelated compute/protocol channels are not consumers
        # of this metadata-publication query.
        channels = {(p.get('resource') or {}).get('storage_ref') for p in prepared.protocol_inputs
                    if p['mechanism'] == 'mbarrier' and p['action'] in ('arrive', 'arrive_expect_tx')
                    and identity(prepared.events[p['event_ref']].participants.value or {}) is not None}
        channels.discard(None)
        if not channels:
            continue
        prepared.protocol_inputs = tuple(p for p in prepared.protocol_inputs
            if p['mechanism'] == 'mbarrier' and (p.get('resource') or {}).get('storage_ref') in channels)
        prepared.external_protocol_refs = tuple(p for p in prepared.external_protocol_refs
            if (p['protocol'].get('resource') or {}).get('storage_ref') in channels)
        result = analyze(facts, prepared, normalize(facts, prepared))
        events, positions = prepared.events, prepared.event_placements
        definitions = {module.contexts[d.context_ref].scope_ref: d
                       for d in module.definitions.values() if d.kind == 'store' and d.address_ref}
        elections = {module.source_operations[e.operation_ref]['expr_ref']: e
                     for e in events.values() if module.operations[e.operation_ref].semantics.get('thread_election')}
        for relation in coalesce(result['relations']):
            # The ledger emits a relation only after proving its generation
            # basis, transactions and this wait strand. Another wait strand's
            # unresolved status must not discard that established proof.
            arrive, wait = events.get(relation['source']), events.get(relation['target'])
            if arrive is None or wait is None or relation.get('generation_batch'):
                continue
            domain = arrive.participants.value or {}
            if identity(domain) is None:
                continue
            selection = domain['selection']
            election = elections.get(selection['condition_ref'])
            if election is None or not cohorts(facts, election):
                continue
            selected = [c for c in selection['cohorts'] if c['selected_count']]
            if len(selected) != 1 or selected[0]['selected_count'] != 1:
                continue
            ap, ep = positions[arrive.event_id], positions[election.event_id]
            if ap['loop_refs'] != ep['loop_refs'] or ep['source_ordinal'] >= ap['source_ordinal']:
                continue
            # Nested source coordinates are supplied by the generation proof;
            # do not reject a complete map merely because the source is nested.
            inner = dict(relation.get('source_inner_bindings', ()))
            if (set(ap['loop_refs']) - {relation['source_loop_ref']} - set(inner)
                    or len(positions[wait.event_id]['loop_refs']) > 1):
                continue
            for event in events.values():
                p = positions[event.event_id]
                d = definitions.get(p['node_ref'])
                if d is None or p['loop_refs'] != ap['loop_refs'] or p['source_ordinal'] >= ep['source_ordinal']:
                    continue
                expression = module.expressions[d.address_ref]
                storage = module.storages.get(expression.storage_ref, {})
                if (not storage.get('scope', '').startswith('shared')
                        or not expression.dtype.startswith(('int', 'uint')) or 'x' in expression.dtype):
                    continue
                if not any(a.storage_ref == expression.storage_ref and a.mode == 'write' for a in event.accesses):
                    continue
                writer = event.participants.value or {}
                points = writer.get('exact_points')
                if (not writer.get('exact_membership_when_active') or writer.get('joint_guards')
                        or points is None or len(points) != 1
                        or writer.get('frame') != domain.get('frame')
                        or points[0] not in selected[0]['candidate_points']):
                    continue
                # Numerical activation must already follow from the arrival.
                remaining = set(writer.get('activation_guards', ())) - set(domain.get('activation_guards', ()))
                if remaining:
                    bindings = {module.nodes[n].attributes['axis_id']: v for n, v in inner.items()}
                    assumptions = facts.q.session.bound_context(module.contexts[arrive.context_ref], bindings)
                    proved = True
                    for ref, polarity in remaining:
                        guard = facts.q.resolve(ref, assumptions, 'publication_activation')
                        truth = facts.q.simplify(guard.value, assumptions) if guard.state == 'known' else None
                        if type(truth).__name__ != 'IntImm' or bool(int(truth)) != polarity:
                            proved = False
                            break
                    if not proved:
                        continue
                rows.append(dict(assumption=ASSUMPTION, revision=module.model_revision,
                    definition_ref=d.definition_id, writer_event=event.event_id,
                    writer_bindings=tuple(zip(writer['frame'], points[0])),
                    source_bindings=tuple((module.nodes[n].attributes['axis_id'], v) for n, v in inner.items()),
                    election_event=election.event_id, membermask=selection['membermask'],
                    relation=dict(relation), wait_context_ref=wait.context_ref,
                    wait_node_ref=positions[wait.event_id]['node_ref'],
                    wait_order=positions[wait.event_id]['source_ordinal'],
                    writer_order=p['source_ordinal'],
                    reader_actor=wait.participants))
    module.publication_evidence = tuple(rows)
    return bool(rows)


def ancestors(module, node):
    while node.parent_ref:
        node = module.nodes[node.parent_ref]
        yield node


def coalesce(relations):
    """Join already-proved affine maps; never infer missing observations."""
    from collections import defaultdict
    from ..dependency.ws.series import lattice
    groups, other = defaultdict(list), []
    for r in relations:
        a, b = r['source_coordinates'], r['target_coordinates']
        if (r.get('generation_batch') or not r['source_loop_ref'] or not r['target_loop_ref']
                or a['count'] != b['count'] or a['count'] > 1 and a['step'] != b['step']):
            other.append(r)
            continue
        key = (r['source'], r['target'], r['storage_ref'], r['slot'], r['reason'],
               tuple(r.get('source_inner_bindings', ())), tuple(r.get('target_inner_bindings', ())),
               b['first']-a['first'])
        groups[key].append(r)
    for key, rows in groups.items():
        union = lattice([r['target_coordinates'] for r in rows])
        if union is None:
            other.extend(rows)
        else:
            other.append(dict(rows[0], source_coordinates=dict(union, kind='iteration', first=union['first']-key[-1]),
                              target_coordinates=dict(union, kind='iteration'), generation_relations=tuple(rows)))
    return other


def project(q, did, read, ctx, purpose):
    """Resolve only a read dominated by a matching, closed wait occurrence."""
    if not q.m.publication_evidence:
        return None
    expression = q.m.expressions[read]
    if expression.opcode != 'BufferLoad':
        return None
    origin = q.m.contexts.get(q.expression_contexts.get(read), ctx)
    # Locate the owning operation without using the reader's speculative lane.
    from ..dependency.facts import Facts
    from ..dependency.ws.boundaries import source_order
    if not hasattr(q, '_protocol_publications'):
        facts = Facts(q.m)
        facts.q = q
        owners = {}
        for op in q.m.operations.values():
            if op.active:
                owners.setdefault(op.owner_node_ref, []).append(op)
        q._protocol_publications = facts, source_order(facts), owners
    facts, order, owners = q._protocol_publications
    candidates = owners.get(origin.scope_ref, ())
    if not candidates:
        return None
    reader = facts.event(candidates[-1].instance_id, {}, '')
    reader_order = order[reader.event_id]
    loops = tuple(reversed([n.node_id for n in ancestors(q.m, q.m.nodes[origin.scope_ref])
                            if n.kind == 'loop' and n.attributes.get('axis_kind') == 'temporal_loop']))
    address = q.address(read, ctx)
    if address.state != 'known':
        return None
    # All reaching effects must be explained; unknown writes are never waived.
    pending = [did] + [d.definition_id for d in q.m.definitions.values()
                      if d.symbol_ref == expression.storage_ref and d.kind == 'store']
    seen, stores = set(), []
    while pending:
        ref = pending.pop()
        if ref in seen or ref is None:
            continue
        seen.add(ref)
        d = q.m.definitions[ref]
        if d.kind == 'store':
            stores.append(d)
            pending.append(q.m.contexts[d.context_ref].memory_env.get(d.symbol_ref))
        elif d.kind in ('guarded_merge', 'loop_header', 'loop_exit'):
            pending.extend(d.input_refs)
            pending.extend(r for _, r in d.alternatives)
        elif d.kind not in ('input', 'allocation', 'uninitialized'):
            return None
        if len(seen) > q.session.budget.definitions:
            return None
    values = {}
    for row in q.m.publication_evidence:
        if row['revision'] != q.m.model_revision or row['definition_ref'] not in seen:
            continue
        d = q.m.definitions[row['definition_ref']]
        if q.m.expressions[d.address_ref].storage_ref != expression.storage_ref:
            continue
        r = row['relation']
        if loops != (() if r['target_loop_ref'] is None else (r['target_loop_ref'],)) or reader_order <= row['wait_order']:
            continue
        wait = facts.event(r['target'], {}, '')
        if not facts.actor_covers(wait, reader):
            continue
        target, source = r['target_coordinates'], r['source_coordinates']
        mapping = {q.m.symbol_objects[s]: q.t.const(v, q.m.symbol_objects[s].dtype)
                   for s, v in row['writer_bindings']}
        condition = q.t.const(True, 'bool')
        if r['target_loop_ref']:
            axis = q.m.symbol_objects[q.m.nodes[r['target_loop_ref']].attributes['axis_id']]
            if target['step'] <= 0:
                continue
            ordinal = q.t.floordiv(axis-target['first'], target['step'])
            condition = q.t.And(q.t.And(axis >= target['first'], ordinal < target['count']),
                                 q.t.floormod(axis-target['first'], target['step']) == 0)
        else:
            ordinal = q.t.const(0, 'int32')
        if r['source_loop_ref']:
            axis = q.m.symbol_objects[q.m.nodes[r['source_loop_ref']].attributes['axis_id']]
            if r['target_loop_ref'] and source['step'] == target['step']:
                target_axis = q.m.symbol_objects[q.m.nodes[r['target_loop_ref']].attributes['axis_id']]
                mapped = target_axis + source['first'] - target['first']
            else:
                mapped = source['first']+ordinal*source['step']
            mapping[axis] = q.t.Cast(axis.dtype, mapped)
        writer_ctx = q.session.bound_context(q.m.contexts[d.context_ref], row['source_bindings'])
        wa = q.address(d.address_ref, writer_ctx)
        if wa.state != 'known' or not q.same_layout(q.m.views[wa.value['view_ref']], q.m.views[address.value['view_ref']]):
            continue
        def subst(x):
            return q.simplify(q.t.stmt_functor.substitute(x, mapping), ctx)
        if len(wa.value['offsets']) != len(address.value['offsets']):
            continue
        if not all(q.analyzer(ctx).can_prove(x == subst(y)) for x, y in zip(address.value['offsets'], wa.value['offsets'])):
            continue
        # A different physical writer for this storage invalidates the small
        # metadata contract, even if a nominal barrier relation exists.
        writer_points = row['writer_bindings']
        eligible = {e['definition_ref'] for e in q.m.publication_evidence
                    if e['writer_bindings'] == writer_points}
        from .access import match
        if any(s.definition_id not in eligible and match(q, read, ctx, s.address_ref,
                   q.m.contexts[s.context_ref], independent_threads=True) is not False for s in stores):
            continue
        result = q.resolve(d.rhs_ref, writer_ctx, purpose)
        if result.state != 'known':
            continue
        # Several stores by the same writer can precede this release. Source
        # order selects the last matching version, rather than merging values.
        key = (r['source'], r['target'], source['first'], source['step'],
               target['first'], target['step'], target['count'])
        previous = values.get(key)
        if previous is None or row['writer_order'] > previous[3]:
            values[key] = (condition, subst(result.value), row['definition_ref'], row['writer_order'])
    if not values:
        return None
    values = [v[:3] for v in values.values()]
    coverage = values[0][0]
    for condition, _, _ in values[1:]:
        coverage = q.t.Or(coverage, condition)
    if not q.analyzer(ctx).can_prove(q.simplify(coverage, ctx)):
        return None
    value = values[-1][1]
    for condition, current, _ in reversed(values[:-1]):
        value = q.t.Select(condition, current, value)
    return Fact('known', q.simplify(value, ctx), 'assumed', ctx.context_id,
                origins=(ASSUMPTION,)+tuple(dict.fromkeys(r for _, _, r in values)))
