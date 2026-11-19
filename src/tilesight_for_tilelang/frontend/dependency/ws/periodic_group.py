"""Exact residue grouping for a single averaged WS model.

Different source statements on alternate slots need not be equivalent. Keep
each statement, and make one cycle contain all residue positions. This is a
finite protocol period, never cap16 or expansion over task/main-loop counts.
"""
from copy import copy
from dataclasses import replace
from math import lcm
from .projection import clip
from .series import intersection, last


def ranks(pair, domain):
    if pair['step'] == 0:
        x = pair['first']
        return (dict(first=0, step=1, count=pair['count'])
                if domain['first'] <= x <= last(domain) and (x-domain['first']) % domain['step'] == 0 else None)
    hit = intersection(pair, domain)
    if hit is None:
        return None
    return dict(first=(hit['first']-pair['first'])//pair['step'],
                step=hit['step']//pair['step'], count=hit['count'])


def group(prepared):
    if getattr(prepared, 'task_analysis', {}).get('averaging', {}).get('status') != 'ready':
        return prepared
    projection, graph = prepared.projection_analysis, prepared.graph_analysis
    core = projection.get('candidate_core')
    if not core or projection.get('requirements') or graph.get('requirements'):
        return prepared
    period = lcm(*(v['coordinates']['step'] for ref, v in graph['domains'].items()
                   if v['coordinates']['count'] > 1 and any(
                       p['part'] == 'core' for p in projection['domains'][ref])))
    if period <= 1 or period > 256 or core['upper']-core['lower'] < period:
        return prepared
    lower = core['lower']
    count = (core['upper']-lower)//period
    upper = lower+count*period
    domains, events, partitions, aliases = {}, {}, {}, {}
    main = set(projection['main_loop_refs'])
    for ref, view in graph['domains'].items():
        source = view['coordinates']
        parts = projection['domains'][ref]
        if view['loop_ref'] in main:
            parts = []
            for part, a, b in (('prefix', source['first'], lower), ('core', lower, upper),
                                ('suffix', upper, last(source)+1)):
                if span := clip(source, a, b):
                    parts.append(dict(part=part, coordinates=span))
        copies = []
        for part in parts:
            if part['part'] == 'core':
                slices = [(phase, intersection(part['coordinates'],
                           dict(first=lower+phase, step=period, count=count))) for phase in range(period)]
            else:
                span = part['coordinates']
                # Trimming to full periods leaves at most one period plus
                # the original finite boundary. Keep those occurrences
                # distinct: folding two tail rounds into one event would
                # turn a valid tail-to-next-tail edge into a finite cycle.
                if view['loop_ref'] in main and 1 < span['count'] <= period + 1:
                    slices = [(None, dict(span, first=span['first']+i*span['step'], count=1))
                              for i in range(span['count'])]
                else:
                    slices = [(None, span)]
            for phase, span in slices:
                if span is None:
                    continue
                rid = ref + '/cycle:' + (str(phase) if phase is not None else part['part']+':'+str(span['first']))
                normalized = (dict(first=(span['first']-lower-phase)//period,
                                   step=span['step']//period if span['count']>1 else 1, count=span['count'])
                              if phase is not None else span)
                domains[rid] = dict(view, coordinates=normalized, core_phase=phase,
                                    source_cycle_coordinates=span)
                events[rid] = replace(graph['events'][ref], event_id=rid)
                partitions[rid] = (dict(part, coordinates=normalized),)
                copies.append(dict(ref=rid, source=span, phase=phase, part=part['part']))
        aliases[ref] = copies
    rows, relations = [], []
    for original in graph['relations']:
        covered = 0
        for a in aliases[original['source_domain_ref']]:
            ar = ranks(original['source_coordinates'], a['source'])
            if ar is None:
                continue
            for b in aliases[original['target_domain_ref']]:
                br = ranks(original['target_coordinates'], b['source'])
                hit = intersection(ar, br) if br is not None else None
                if hit is None:
                    continue
                covered += hit['count']
                def endpoint(side, view):
                    value = original[side+'_coordinates']
                    first = value['first'] + value['step']*hit['first']
                    step = value['step']*hit['step']
                    if view['phase'] is not None:
                        first = (first-lower-view['phase'])//period
                        step = step//period if hit['count']>1 else 0
                    return dict(value, first=first, step=step, count=hit['count'])
                source, target = endpoint('source', a), endpoint('target', b)
                index = len(rows)
                rows.append(dict(original, source_domain_ref=a['ref'], target_domain_ref=b['ref'],
                                 source_coordinates=source, target_coordinates=target))
                relations.append(dict(relation_ref=index, source_domain_ref=a['ref'], target_domain_ref=b['ref'],
                    source_partition=a['part'], target_partition=b['part'],
                    source_coordinates=source, target_coordinates=target,
                    source_event=original['source_event'], target_event=original['target_event'],
                    source_loop_ref=original['source_loop_ref'], target_loop_ref=original['target_loop_ref'],
                    scope='candidate_core' if a['part']==b['part']=='core' else 'finite_boundary'))
        if covered != original['source_coordinates']['count']:
            raise AssertionError('residue grouping lost or duplicated a dependency occurrence')
    result = copy(prepared)
    result.graph_analysis = dict(graph, domains=domains, events=events, relations=tuple(rows),
        actor_cells=tuple(dict(cell, domain_refs=tuple(c['ref'] for ref in cell['domain_refs'] for c in aliases[ref]))
                          for cell in graph['actor_cells']))
    result.projection_analysis = dict(projection, domains=partitions, relations=tuple(relations),
        candidate_core=dict(lower=0, upper=count),
        independent_sections=tuple(dict(s, domain_refs=tuple(c['ref'] for ref in s['domain_refs']
                                                             for c in aliases[ref]))
                                   for s in projection.get('independent_sections', ())),
        residue_group=dict(period=period, source_lower=lower, source_upper=upper,
                           source_operations_preserved=True, main_loop_expansion=False))
    prepared.projection_analysis['residue_group'] = result.projection_analysis['residue_group']
    return result
