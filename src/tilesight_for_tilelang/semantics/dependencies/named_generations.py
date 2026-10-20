"""Finite symbolic named-barrier progression over source-qualified relations.

Arrival and count-completion endpoints stay distinct. No round/CTA expansion,
hardware scheduling, asynchronous completion or global admission decision.
"""
from ..contracts import (SyncGenerationAssignment, NamedNoOvertakeWitness,
                         NamedProgressionCertificate, NamedGenerations)
from ..context import ExpressionContext
from .participants import _bounds
from .sequence import _gap
from .sync_occurrences import _Index, _Unknown, _tir, _int, _and, _or


def _at(expression, variable, value):
    return _tir()[1].stmt_functor.substitute(expression, {variable: value})


class _Graph:
    def __init__(self, sources):
        tvm, t = _tir()
        self.sources = sources
        self.index = _Index(sources.candidates, kinds=('named',))
        self.cohorts = {id(c): c for c in sources.candidates.cohorts if c.identity.kind == 'named'}
        self.incoming = {key: [] for key in self.cohorts}
        self.family_edges = {}
        for edge in sources.relations:
            self.incoming[id(edge.target_cohort)].append(edge)
            self.family_edges.setdefault(id(edge.target), []).append(edge)
        self.q = t.Var('named_generation', 'int64')
        self.context = ExpressionContext({})
        self.frames = {}
        self.bad = {id(f): 'named_source_relation_unresolved' for f in sources.unresolved}
        ranges = {}
        maximum = 0
        for cohort in self.cohorts.values():
            for contribution in cohort.contributions:
                summary = self.index.summary(contribution)
                for family in contribution.families:
                    try:
                        frame = self.index.frame(summary, family)
                        self.frames[id(family)] = frame
                        maximum = max(maximum, frame.view.bounds[1])
                        for axis in frame.parameters():
                            lo, hi = _bounds(family.domain, axis)
                            previous = ranges.get(axis.variable, (lo, hi))
                            ranges[axis.variable] = (min(lo,previous[0]),max(hi,previous[1]))
                    except _Unknown as error:
                        self.bad[id(family)] = 'named_generation_frame:' + str(error)
        self.context.bind_range(self.q, tvm.ir.Range.from_min_extent(_int(0), _int(maximum+1)))
        for variable, (lo, hi) in ranges.items():
            self.context.bind_range(variable, tvm.ir.Range.from_min_extent(
                t.IntImm(variable.dtype,lo), _int(hi-lo)))
        self.allowed = [self.q] + list(ranges)

    def scoped(self, expression):
        """Never merge independent physical-thread coordinates as parameters."""
        _, t = _tir()
        variables = []
        t.stmt_functor.post_order_visit(expression,
            lambda node: variables.append(node) if isinstance(node,t.Var) else None)
        if any(not any(v.same_as(a) for a in self.allowed) for v in variables):
            raise _Unknown('named_graph_retains_local_coordinate')
        return expression

    def condition(self, edge, shift=0):
        return self.scoped(_at(edge.domain, edge.ordinal, self.q-shift))

    def count(self, key, shift=0):
        cohort = self.cohorts[key]
        return self.scoped(_at(cohort.count_satisfied, cohort.ordinal, self.q-shift))

    def closure(self, root):
        members, todo = set(), [root]
        while todo:
            key = todo.pop()
            if key in members:
                continue
            members.add(key)
            todo.extend(id(e.source_cohort) for e in self.incoming[key])
        return members

    def check_sources(self, members):
        for key in members:
            cohort = self.cohorts[key]
            if cohort.ordinal_gaps:
                raise _Unknown('named_cohort_ordinal_unresolved')
            for contribution in cohort.contributions:
                for family in contribution.families:
                    if id(family) in self.bad:
                        raise _Unknown(self.bad[id(family)])
                    frame = self.frames[id(family)]
                    if not frame.proves(cohort.aligned):
                        raise _Unknown('named_cohort_not_count_aligned')
                    self.scoped(_at(frame.shared_domain(),frame.q,self.q))
            for edge in self.incoming[key]:
                if edge.distance is None:
                    raise _Unknown('named_source_distance_unresolved')
                self.condition(edge)
                # Do not silently clip a required release to count support.
                frame = self.frames[id(edge.target)]
                if not frame.proves(edge.count_supported, edge.domain):
                    raise _Unknown('named_required_release_unavailable')

    def check_cycles(self, members):
        """All simultaneously active zero-distance source prerequisites count."""
        _, t = _tir()
        analyzer = self.context.analyzer
        adjacency = {key: [] for key in members}
        for target in members:
            for edge in self.incoming[target]:
                if edge.distance == 0:
                    source = id(edge.source_cohort)
                    guard = _and((self.condition(edge), self.count(source), self.count(target)))
                    adjacency[source].append((target, guard))

        def visit(root, current, seen, guard):
            for target, condition in adjacency[current]:
                active = analyzer.simplify(t.And(guard, condition))
                if analyzer.can_prove(t.Not(active)):
                    continue
                if target == root:
                    raise _Unknown('named_initial_or_interior_cycle')
                if target not in seen:
                    visit(root,target,seen | {target},active)

        for root in members:
            visit(root,root,{root},t.const(True,'bool'))

    def no_overtake(self, key, family):
        """Backward exact-distance-one paths on finite (cohort, shift) states."""
        _, t = _tir()
        analyzer = self.context.analyzer
        frame = self.frames[id(family)]
        domain = self.scoped(_at(frame.shared_domain(),frame.q,self.q))
        obligation = t.And(domain,self.q>0)
        routes = []

        def follow(edge, shift, seen, guard):
            next_shift = shift + edge.distance
            if next_shift > 1:
                return
            source = id(edge.source_cohort)
            active = analyzer.simplify(_and((guard,self.condition(edge,shift),
                                             self.count(source,next_shift))))
            if analyzer.can_prove(t.Not(active)):
                return
            if source == key and next_shift == 1:
                routes.append(active)
                return
            state = (source,next_shift)
            if state in seen:
                return
            # Every contributing arrival is required for this count-completion;
            # one such arrival's prerequisite is enough to establish precedence.
            for previous in self.incoming[source]:
                follow(previous,next_shift,seen | {state},active)

        for edge in self.family_edges.get(id(family),()):
            follow(edge,0,set(),obligation)
        condition = analyzer.simplify(_or(routes))
        with analyzer.constraint_scope(obligation):
            if not analyzer.can_prove(condition):
                # An empty positive-generation obligation is vacuous.
                if not analyzer.can_prove(t.Not(obligation)):
                    raise _Unknown('named_next_arrival_without_prior_completion')
        return NamedNoOvertakeWitness(family,self.cohorts[key],self.q,obligation,condition)


def resolve_named_generations(sources):
    """Associate closed named components; retain independent unresolved parts."""
    graph = _Graph(sources)
    certificates, failures, seen = [], {}, set()
    for root in graph.cohorts:
        members = graph.closure(root)
        signature = frozenset(members)
        if signature in seen:
            continue
        seen.add(signature)
        try:
            graph.check_sources(members)
            graph.check_cycles(members)
            witnesses, assignments = [], []
            for key in graph.cohorts:
                if key not in members:
                    continue
                cohort = graph.cohorts[key]
                for contribution in cohort.contributions:
                    for family in contribution.families:
                        witnesses.append(graph.no_overtake(key,family))
                        assignments.append(SyncGenerationAssignment(
                            family,cohort,family.rank,'named_source_progression'))
            certificates.append(NamedProgressionCertificate(
                tuple(c for key,c in graph.cohorts.items() if key in members),
                tuple(assignments),tuple(e for e in sources.relations
                                        if id(e.target_cohort) in members),tuple(witnesses)))
        except _Unknown as error:
            # The failure applies to this root's dependency closure. A source
            # component may still independently close in another root's pass.
            failures[root] = str(error)
    assigned = {id(a.family):a for c in certificates for a in c.assignments}
    missing = tuple(f for s in sources.candidates.streams.summaries for f in s.families
                    if f.effect.identity.kind=='named' and f.advances and id(f) not in assigned)
    by_identity = {id(c.identity):id(c) for c in graph.cohorts.values()}
    gaps = tuple(_gap(f.effect.source,failures.get(by_identity.get(id(f.effect.identity)),
                      'named_generation_not_associated')) for f in missing)
    return NamedGenerations(sources,tuple(certificates),tuple(assigned.values()),missing,gaps)
