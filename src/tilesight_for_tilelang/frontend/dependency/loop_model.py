"""S6 scheduling counts, weighted over frozen enclosing execution domains.

Source axes, addresses, and S5 profiles are never rewritten. Internal pipeline
replicas belong to inner_loops; this adapter only models retained Loop axes.
"""
from dataclasses import replace
from fractions import Fraction

from ..work.integrate import Integrator, number
from .facts import integer


class LoopModels:
    def __init__(self, facts):
        self.facts = facts
        self.cache = {}

    def axis(self, node):
        if node.node_id not in self.cache:
            self.cache[node.node_id] = self._axis(node)
        return self.cache[node.node_id]

    def _axis(self, node):
        facts = self.facts
        axis = facts.axis(node)
        # Called by common composition, including independent loops inside a
        # source WS scope. Coupled WS carrier axes never enter this adapter.
        if axis is None or integer(axis['extent'].value) is not None:
            return axis
        extent = axis['extent']
        # An exact symbolic formula is different from a missing runtime value.
        if extent.state != 'known' or not hasattr(extent.value, 'dtype'):
            return axis
        context = facts.m.contexts[node.entry_context_ref]
        parents = [a for a in context.axes if a['kind'] == 'temporal_loop']
        if not parents:
            return axis
        domains = [dict(axis_id=a['axis_id'], kind=a['kind'],
                        lower=a['lower'].value if a['lower'].state == 'known' else None,
                        extent=a['extent'].value if a['extent'].state == 'known' else None,
                        step=a.get('step', 1)) for a in parents]
        if any(d['step'] != 1 for d in domains):
            return axis
        t = facts.t
        calls = Integrator(facts.m.symbol_objects).run(t.const(1, 'int64'), domains)
        rounds = Integrator(facts.m.symbol_objects).run(
            t.max(t.Cast('int64', extent.value), 0), domains)
        c = number(calls.value) if calls.state == 'known' else None
        r = number(rounds.value) if rounds.state == 'known' else None
        if type(c) is not int or type(r) is not int or c < 0 or r < 0:
            return axis
        # Empty enclosing domains have no invocations, hence no work or edges.
        mean = Fraction(r, c) if c else Fraction(0)
        evidence = dict(policy='outer_execution_weighted_mean',
                        source_extent=extent, source_domains=tuple(domains),
                        invocation_count=c, total_round_count=r,
                        mean_numerator=mean.numerator, mean_denominator=mean.denominator)
        if mean.denominator != 1:
            evidence['requirement'] = 'loop_mean_nonintegral'
            return dict(axis, count_model=evidence)
        return dict(axis, source_extent=extent, count_model=evidence,
                    extent=replace(extent, value=mean.numerator, certainty='modeled',
                                   reason='outer_execution_weighted_mean'))

    def record(self, region):
        model = (region.axis or {}).get('count_model')
        if not model:
            return
        region.boundary['loop_count_model'] = model
        region.assumptions = sorted(set(region.assumptions) | {'outer_execution_weighted_mean'})
        if model.get('requirement'):
            region.requirements.append(dict(code=model['requirement'], owner=region.source_node_ref,
                                            numerator=model['mean_numerator'],
                                            denominator=model['mean_denominator']))
