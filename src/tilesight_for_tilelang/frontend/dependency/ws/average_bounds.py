"""Scalar aliases of modeled task interval boundaries, not averaged protocols.

A bound can also be read by a finite drain (e.g. wait at N-1). Resolving
that read to the first source task's N would mix two coordinate frames.
Only source-proved aliases of task-only interval cuts are replaced here.
Arbitrary data values, contributions and transaction sizes are not means.
"""
from dataclasses import replace
from ...contracts import Fact
from ..facts import integer
from .normalize import variables
from ...work.integrate import Integrator, number


class BoundAliases:
    def __init__(self, facts, prepared, spec):
        self.facts, self.spec = facts, spec
        self.cache, self.evidence, self.invariants = {}, {}, {}
        self.tasks = {facts.m.symbol_objects[s] for s in spec['task_bindings']}
        self.bounds = []
        for row in spec['means']:
            loop = prepared.loops[row['loop_ref']]
            task = loop['parent_loop_ref']
            lower, extent = row['source_lower'].value, row['source_extent'].value
            self.bounds.extend((task, expr, value, row['loop_ref'], side)
                for expr, value, side in ((lower, row['modeled_lower'], 'lower'),
                    (lower + extent, row['modeled_upper'], 'upper'))
                if variables(facts, expr) & self.tasks)

    def lookup(self, ref, ctx):
        f, m = self.facts, self.facts.m
        expression = m.expressions[ref]
        if ref not in m.expression_contexts:
            return None
        if expression.opcode == 'Var' and expression.symbol_ref in self.spec['task_bindings']:
            # Task identity is not an averaged boundary, even if its numeric
            # formula happens to equal a boundary minus one.
            return None
        # Lowering may inline a bound in a carried counter update instead of
        # loading its temporary. Both forms denote the same coordinate cut.
        # Constants and general calls are deliberately outside this rule.
        dtype = str(expression.dtype)
        if not (dtype == 'bool' or dtype.startswith('int') and dtype[3:].isdigit()):
            return None
        if expression.opcode not in ('BufferLoad', 'Var', 'Add', 'Sub', 'Mul',
                'Div', 'FloorDiv', 'FloorMod', 'Mod', 'Min', 'Max', 'Cast', 'Select'):
            return None
        if (self.spec.get('protocol_task_domain') != 'repeated_average_task'
                and any(ctx.coordinate_bindings.get(s) != v for s,v in self.spec['task_bindings'].items())):
            return None
        if ref not in self.cache:
            self.cache[ref] = self._prove(ref)
        value = self.cache[ref]
        return replace(value, context_ref=ctx.context_id) if value else None

    def _prove(self, ref):
        f, m = self.facts, self.facts.m
        origin = m.contexts[m.expression_contexts[ref]]
        value = f.q.resolve(ref, origin, 'structure')
        if value.state != 'known' or not hasattr(value.value, 'dtype'):
            return None
        free = variables(f, value.value)
        if str(m.expressions[ref].dtype)=='bool':
            # A source-uniform task flag (e.g. the partial-tile variant) is
            # not recomputed with one bound averaged and another unchanged.
            # Retain it only after proving the same truth for every task.
            if free <= self.tasks:
                truth=self._offset(value.value,f.t.const(False,'bool'),origin,boolean=True)
                if truth in (0,1):
                    self.invariants[ref]=dict(source_value=value,value=bool(truth))
                    return replace(value,value=f.t.const(bool(truth),'bool'))
            return None
        if not free or not free <= self.tasks:
            return None
        axes = {a['axis_id'] for a in origin.axes}
        candidates=[]
        for task, bound, modeled, loop, side in self.bounds:
            task_axis=m.nodes[task].attributes['axis_id'] if task else None
            if task_axis not in axes:
                continue
            delta=self._offset(value.value, bound, origin)
            if delta in (-1,0,1):
                candidates.append((modeled+delta,loop,side,delta))
        if not candidates or len({r[0] for r in candidates}) != 1:
            return None
        modeled,loop,side,delta=candidates[0]
        self.evidence[ref]=dict(loop_ref=loop,boundary=side,offset=delta,
                               source_value=value,modeled_value=modeled)
        return Fact('known', f.t.const(modeled,m.expressions[ref].dtype),
                    certainty='modeled', origins=value.origins)

    def _offset(self, value, bound, origin, *, boolean=False):
        f=self.facts
        delta=f.q.simplify(f.t.Cast('int32',value) if boolean else value-bound,origin)
        constant=integer(delta)
        if constant is not None:
            return constant
        # Piecewise metadata can hide an invariant N == split+1 from local
        # algebra. Prove it over the finite source task domain, using only a
        # scalar predicate sum. This never instantiates task operations and
        # never infers equality from a matching average or a sampled task.
        axes=[a for a in origin.axes if f.m.symbol_objects[a['axis_id']] in self.tasks]
        if not axes or any(a['lower'].state!='known' or a['extent'].state!='known' for a in axes):
            return None
        bindings={a['axis_id']:integer(a['lower'].value) for a in axes}
        if any(v is None for v in bindings.values()):
            return None
        candidate=integer(Integrator(f.m.symbol_objects).substitute(delta,bindings))
        if candidate not in (-1,0,1):
            return None
        domains=[dict(axis_id=a['axis_id'],kind='temporal_loop',lower=a['lower'].value,
                      extent=a['extent'].value,step=a.get('step',1)) for a in axes]
        failures=Integrator(f.m.symbol_objects).run(
            f.t.Select(f.t.EQ(delta,candidate),0,1),domains)
        return candidate if failures.state=='known' and number(failures.value)==0 else None
