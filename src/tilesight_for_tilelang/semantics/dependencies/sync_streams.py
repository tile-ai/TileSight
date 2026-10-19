"""Recursively ranked symbolic event streams; no parity/generation inference."""

from dataclasses import replace

from ..contracts import (SyncEventFamily, SyncChannelCount, SyncStreamSummary,
                         SyncStreams)
from .domains import constant, domain_gaps, resolve
from .participants import _bounds, select_participants
from .regions import _same
from .sequence import _gap
from .sync_arithmetic import contribution, slot_visits, visit_count

LIMIT = 2**63 - 1
ADDRESSED = ('arrive', 'arrive_wait', 'wait', 'expect_transaction',
             'transaction_complete')


def _key(family):
    return id(family.effect.identity), family.slot, family.channel


def _member(axis, axes):
    return any(axis is original for original in axes)


def _raw_slot(effect):
    if effect.identity.kind == 'named':
        return 0
    handle = (dict(effect.annotations).get('barrier') if
              effect.call == 'tl.tileop.tma_copy' else effect.operands[0])
    return handle.indices[0] if hasattr(handle, 'indices') and len(handle.indices) == 1 else None


def _count(terms, fixed, prefix=None):
    """Integrate independent inner axes; outer axes remain guarded coordinates."""
    from tilelang import tvm
    t = tvm.tirx
    integer = lambda n: t.IntImm('int64', n)
    total, upper = integer(0), 0
    for term in terms:
        value, bound = integer(1), 1
        for axis in term.domain.axes:
            if axis.execution == 'thread':
                continue
            lo, hi = _bounds(term.domain, axis)
            visit = term.visit if term.visit is not None and term.visit.axis is axis else None
            integrated = axis.execution == 'temporal' and not _member(axis, fixed)
            if axis is prefix:
                x = t.Cast('int64', axis.variable)
                stop = t.Min(t.Max(x, integer(lo)), integer(hi))
                if visit is None:
                    factor, maximum = stop-integer(lo), hi-lo
                else:
                    factor = (t.floordiv(stop-integer(1+visit.residue), visit.period) -
                              integer((lo-1-visit.residue)//visit.period))
                    maximum = visit_count(visit)
            elif integrated:
                maximum = visit_count(visit) if visit is not None else hi-lo
                factor = integer(maximum)
            else:
                x = t.Cast('int64', axis.variable)
                condition = (t.const(True,'bool') if (lo,hi)==(axis.start,axis.start+axis.extent)
                             else t.And(x >= integer(lo), x < integer(hi)))
                if visit is not None:
                    condition = t.And(condition, t.floormod(x, visit.period) == visit.residue)
                factor, maximum = t.Select(condition, integer(1), integer(0)), 1
            bound *= maximum
            if bound > LIMIT:
                raise OverflowError('sync_stream_count_exceeds_int64')
            value = value * factor
        upper += bound
        if upper > LIMIT:
            raise OverflowError('sync_stream_count_exceeds_int64')
        total = total + value
    # Never use an event's restricted analyzer here: it would erase guards that
    # must still be evaluated in another branch/iteration's context.
    return tvm.arith.Analyzer().simplify(total), upper


def rank_sync_streams(inventory, participants):
    from tilelang import tvm
    t = tvm.tirx
    if inventory.root is not participants.root:
        raise ValueError('sync inventory and participant tree must share identity')
    declarations = {id(d.identity): d for d in inventory.declarations}
    epochs = {key: tuple(a for a in d.domain.axes if a.execution == 'temporal')
              if d.identity.kind == 'mbarrier' else ()
              for key, d in declarations.items()}
    events, seen = {}, set()
    global_gaps = list(inventory.gaps)
    for effect in inventory.effects:
        if id(effect) in seen:
            continue
        seen.add(id(effect))
        if effect.kind in ADDRESSED:
            events.setdefault((effect.source, id(effect.domain)), []).append(effect)
    for items in events.values():
        items.sort(key=lambda e:e.effect_index)
        if len({e.effect_index for e in items}) != len(items):
            global_gaps.append(_gap(items[0].source,'duplicate_sync_effect_identity'))
    if events and not participants.cells:
        global_gaps.append(_gap(inventory.root.source,'sync_participant_cells_unavailable'))
    summaries = []
    visited = set()

    for cell in participants.cells:
        box = cell.participants
        gaps = []
        def gap(source, reason):
            gaps.append(_gap(source, reason))

        def families(effect, domain):
            if not box.axes or not any(a.execution == 'thread' for a in domain.axes):
                gap(effect.source, 'sync_physical_stream_not_interpreted')
                return ()
            if effect.identity is None or id(effect.identity) not in declarations:
                gap(effect.source, 'sync_stream_identity_not_interpreted')
                return ()
            reasons = domain_gaps(domain)
            if reasons:
                for reason in reasons: gap(effect.source, reason)
                return ()
            for axis in domain.axes:
                if axis.execution not in ('thread','temporal','coherent_parameter'):
                    gap(effect.source,'sync_element_axis_unranked')
                    return ()
                bounds = _bounds(domain, axis)
                if (bounds is None or not -LIMIT <= axis.start <= axis.start+axis.extent <= LIMIT
                        or not -LIMIT <= bounds[0] <= bounds[1] <= LIMIT
                        or bounds[1]-bounds[0] > LIMIT):
                    gap(effect.source,'sync_stream_coordinate_width_not_interpreted')
                    return ()
            if effect.kind in ('arrive','arrive_wait') and effect.contribution != 'each_participating_thread':
                gap(effect.source,'elected_arrival_stream_not_interpreted')
                return ()
            if effect.kind in ('expect_transaction','transaction_complete') and effect.origin == 'tile_implicit':
                issuer = contribution(effect, inventory)
                if issuer.gaps:
                    for reason in issuer.gaps: gap(effect.source,reason)
                    return ()
                if issuer.count is None:
                    gap(effect.source,'transaction_issuer_count_not_interpreted')
                    return ()
                if issuer.count == 0:
                    # Source fact remains in inventory, but no elected thread
                    # issued a transaction and there is no completion obligation.
                    return ()
            channel = 'wait' if effect.kind == 'wait' else 'arrival'
            advances = effect.kind in ('arrive','arrive_wait','wait')
            declaration = declarations[id(effect.identity)]
            epoch = epochs[id(effect.identity)]
            if any(not _member(a, domain.axes) for a in epoch):
                gap(effect.source, 'sync_initialization_epoch_out_of_scope')
                return ()
            slots = 1 if effect.identity.kind == 'named' else len(declaration.counts)
            raw = _raw_slot(effect)
            if raw is None or slots == 0 or (effect.identity.kind != 'named' and effect.slot is None):
                gap(effect.source,'sync_stream_slot_not_interpreted')
                return ()
            fixed = constant(raw, domain)
            if fixed is not None:
                if not 0 <= fixed < slots:
                    gap(effect.source,'slot_allocation_range_not_interpreted')
                    return ()
                return (SyncEventFamily(effect,box,domain,fixed,channel,advances,
                                        epoch_axes=epoch),)
            value, reason = resolve(raw,domain)
            if reason:
                gap(effect.source,'sync_stream_slot_expression_not_interpreted')
                return ()
            variables=[]
            t.stmt_functor.post_order_visit(value,
                lambda v:variables.append(v) if isinstance(v,t.Var) else None)
            axes=tuple(a for a in domain.axes if a.execution=='temporal' and
                       any(_same(a.variable,v) for v in variables))
            if len(axes)!=1:
                gap(effect.source,'sync_stream_slot_axis_not_interpreted')
                return ()
            visits=slot_visits(raw,axes[0],domain,slots)
            if visits.gaps:
                for reason in visits.gaps: gap(effect.source,reason)
                return ()
            return tuple(SyncEventFamily(effect,box,domain,v.slot,channel,advances,v,
                                         epoch_axes=epoch)
                         for v in visits.visits if not v.empty and visit_count(v))

        def counts(terms, fixed, prefix=None):
            result={}
            for term in terms:
                result.setdefault(_key(term), []).append(term)
            values = {}
            for key, items in result.items():
                epoch = items[0].epoch_axes
                if prefix is not None and _member(prefix, epoch):
                    # This loop executes a fresh initialization, not another
                    # generation in an already-live barrier.
                    continue
                kept = fixed + tuple(a for a in epoch if not _member(a, fixed))
                values[key] = _count(items, kept, prefix)
            return values

        def offset(rows, additions):
            result=[]
            for row in rows:
                value, bound = additions.get(_key(row),(0,0))
                if row.rank_bound+bound > LIMIT:
                    raise OverflowError('sync_stream_rank_exceeds_int64')
                result.append(replace(row,rank=row.rank+value,rank_bound=row.rank_bound+bound))
            return result

        def walk(node):
            domain=select_participants(node.domain,box)
            if domain.empty:
                return [],[]
            local=events.get((node.source,id(node.domain)),())
            rows,terms=[],[]
            # Within one source call, D1 effect_index is defined semantic order.
            for effect in local:
                visited.add(id(effect))
                current=families(effect,domain)
                rows.extend(offset(current,counts(terms,domain.axes)))
                terms.extend(f for f in current if f.advances)
            children=[walk(child) for _,child in node.children]
            if node.kind=='branch':
                # Alternatives carry disjoint source guards, never sibling order.
                for child_rows,child_terms in children:
                    rows.extend(child_rows);terms.extend(child_terms)
            elif node.kind=='loop':
                axes=tuple(a for _,child in node.children for a in child.domain.axes
                           if a.source==node.source and a.execution=='temporal')
                axes=tuple({id(a):a for a in axes}.values())
                if axes:
                    if len(axes)!=1 or len(children)!=1:
                        gap(node.source,'sync_loop_axis_not_identified')
                    else:
                        child_rows,child_terms=children[0]
                        rows.extend(offset(child_rows,counts(child_terms,domain.axes,axes[0])))
                        terms.extend(child_terms)
                else:
                    # Physical wrappers do not add a temporal repetition.
                    for child_rows,child_terms in children:
                        rows.extend(offset(child_rows,counts(terms,domain.axes)))
                        terms.extend(child_terms)
            else:
                for child_rows,child_terms in children:
                    rows.extend(offset(child_rows,counts(terms,domain.axes)))
                    terms.extend(child_terms)
            return rows,terms

        try:
            rows,terms=walk(inventory.root)
            totals=[]
            for key,(value,upper) in counts(terms,inventory.root.domain.axes).items():
                sample=next(f for f in terms if _key(f)==key)
                totals.append(SyncChannelCount(sample.effect.identity,sample.slot,
                                               sample.channel,value,upper,sample.epoch_axes))
        except OverflowError as error:
            gap(inventory.root.source,str(error))
            rows,totals=[],[]
        summaries.append(SyncStreamSummary(box,tuple(rows),tuple(totals),tuple(dict.fromkeys(gaps))))
    for items in events.values():
        for effect in items:
            if id(effect) not in visited and not effect.domain.empty:
                global_gaps.append(_gap(effect.source,'sync_event_not_ranked'))
    return SyncStreams(inventory,participants,tuple(summaries),tuple(dict.fromkeys(global_gaps)))
