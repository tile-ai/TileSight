"""Bind one P1 scope to relative memory, issue and ordinary rendezvous closure."""
from dataclasses import dataclass, replace

from ..contracts import ExpressionQuery
from ..expression_query import ExpressionResolver
from ..structure_queries import query_reference
from .pipeline_participants import integer
from .pipeline_recurrence import close_memory_recurrence
from .pipeline_state import EventEdges
from .conservative.contracts import IssueRelation, ModelAssumption, SourceCertainty
from .conservative.policy import decide_dependency, adopt_iteration_upper_bound
from .pipeline_domain import participation_context, simplify_participation


@dataclass(frozen=True)
class CyclicOrdering:
    relations: tuple = ()
    diagnostics: tuple = ()
    execution_status: str = 'completed'

    @property
    def coverage_status(self):
        assumed = any(edge.decisions for edge in self.relations)
        return 'limited' if self.diagnostics else 'complete_with_assumptions' if assumed else 'complete'


@dataclass(frozen=True)
class PipelineClosure:
    axis_ref: str | None
    minimum: object
    extent: object
    trip_count: int | None
    memory: object
    issue: CyclicOrdering
    synchronization: CyclicOrdering
    relations: tuple
    diagnostics: tuple = ()
    participant_queries: tuple = ()
    invariant_endpoints: tuple = ()
    coordinate_bindings: tuple = ()
    scalar_recurrence: str = 'not_run'
    iteration_domain: str = '0 <= i and i + distance < trip_count; coordinate = minimum + i'
    participation_findings: tuple = ()
    iteration_treatment: object = None
    iteration_bound: object = None
    protocols: object = None


def close_issue_order(first, last, stable_endpoints, *, trip_count=None, source_findings=()):
    edges = EventEdges()
    if trip_count is not None and trip_count < 2:
        return CyclicOrdering(execution_status='not_applicable')
    stable = set(stable_endpoints)
    reasons = {}
    for endpoint, reason in source_findings:
        reasons.setdefault(endpoint, set()).add(reason)
    for sources, before in last:
        for targets, after in first:
            for source in sources:
                for target in targets:
                    established = source in stable and target in stable
                    notes = sorted(reasons.get(source, set()) | reasons.get(target, set()))
                    decision = decide_dependency(IssueRelation(before, after,
                        stable_domains=established, occurrence_certain=established,
                        reason='source(k) -> target(k+1); ' + '; '.join(notes or ['participant facts recorded'])))
                    if decision.disposition == 'emit':
                        edges.add(source, target, distance=1, source_event='start', kind='issue_order',
                                  evidence='consecutive-round issuer candidate', decision=decision)
    return CyclicOrdering(edges.snapshot())


def close_rendezvous(frontier, records, invariant_endpoints, *, trip_count=None):
    edges, diagnostics = EventEdges(), set()
    if trip_count is not None and trip_count < 2:
        return CyclicOrdering(execution_status='not_applicable')
    for record in records:
        if record['status'] != 'interpreted':
            diagnostics.add((record['endpoint'], record['reason']))
    first, last = frontier['first'], frontier['last']
    if not first and not last:
        return CyclicOrdering(diagnostics=tuple(sorted(diagnostics)))
    if len(first) != 1 or len(last) != 1 or not set((*first, *last)) <= set(invariant_endpoints):
        diagnostics.add(('rendezvous_protocol', 'cyclic_rendezvous_protocol_not_invariant'))
        return CyclicOrdering(diagnostics=tuple(sorted(diagnostics)))
    def add(source, target, evidence):
        edges.add(source, target, distance=1, kind='synchronization',
                  decision=decide_dependency(ModelAssumption(evidence)), evidence=evidence)
    for source in frontier['tail']:
        add(source, first[0], 'ordinary memory completes at next-round first CTA rendezvous')
    for target in frontier['prefix']:
        add(last[0], target, 'previous-round last CTA rendezvous releases prefix')
    add(last[0], first[0], 'ordered full-CTA rendezvous protocol across rounds')
    return CyclicOrdering(edges.snapshot(), tuple(sorted(diagnostics)))


def collect_participation_facts(execution, plan, axis):
    """Check original participation expressions, not a box proved under a branch."""
    from tilelang import tvm
    t = tvm.tirx
    log = execution.selected.queries
    resolver = ExpressionResolver(log.index) if log else None
    uses = {(u.source, u.operand): u for u in log.index.uses} if log else {}
    captured = {query_reference(r.request): r.request for r in log.results} if log else {}
    chosen = dict(execution.selected.coordinate_bindings)
    cta_ids = {c.symbol_id for c in log.index.coordinates if c.kind == 'cta'} if log else set()
    cta_values = {s.variable: t.IntImm(s.dtype, chosen[s.symbol_id]) for s in log.index.symbols
                  if s.symbol_id in chosen and s.symbol_id in cta_ids} if log else {}

    def selected_cta_fact(expression):
        # P1 adds derived coordinate constraints without an original query use.
        # Evaluate only those coordinates from P1's explicit selected bindings,
        # with an independent analyzer (never branch-local range assumptions).
        if isinstance(expression, t.expr.EqualOp):
            expression = expression.asobject()
        if not isinstance(expression, t.PrimExpr):
            return False
        nodes = []
        t.stmt_functor.post_order_visit(expression, nodes.append)
        allowed = {'IntImm', 'Var', 'Add', 'Sub', 'Mul', 'EQ', 'NE', 'LT', 'LE', 'GT', 'GE', 'And', 'Or', 'Not', 'Cast'}
        if any(type(n).__name__ not in allowed or isinstance(n, t.Var) and n not in cta_values for n in nodes):
            return False
        value = tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(expression, cta_values))
        return integer(value) == 1
    conditions = {f.instance_id: f for f in execution.conditional_values}
    invariant, results, findings = [], [], []
    for item in plan.same_round.projection.operations:
        node, site = item.endpoint.operation.context, item.endpoint.operation.site
        identity = item.endpoint.endpoint_id
        if not item.active:
            continue
        context, bindings = participation_context(execution, plan, item.endpoint)
        protected = tuple(a.variable for a in node.context.axes)
        safe = True
        fields = [('predicate', f) for f in node.context.predicates]
        for a in node.context.axes:
            if a.execution == 'thread':
                fields.extend((('thread_bound', a.minimum), ('thread_bound', a.extent)))
        requests = []
        for kind, field in fields:
            if type(field.original) in (int, bool) or isinstance(field.original, t.IntImm):
                continue
            request = captured.get(field.query_ref)
            if request is None:
                if field.query_ref is None and selected_cta_fact(field.original):
                    continue
                safe = False
                findings.append((identity, 'participant_source_query_unavailable'))
            else:
                requests.append((kind, replace(request, stage='pipeline-analysis', occurrence=site.occurrence)))
        condition = conditions.get(identity)
        for guard in site.guards:
            if condition and condition.modeled_occurrence and (
                condition.value_only and guard.kind in ('lazy_branch', 'access_predicate') or
                site.kind == 'store' and guard.kind == 'access_predicate'):
                continue
            use = uses.get((site.source, guard.operand))
            if use is None:
                safe = False
                findings.append((identity, 'participant_guard_query_unavailable'))
            else:
                requests.append(('predicate', ExpressionQuery(use.use_id, 'pipeline-analysis', site.occurrence, child_path=guard.path)))
        for kind, request in dict.fromkeys(requests):
            if resolver is None or request.use_id not in resolver.uses:
                safe = False
                findings.append((identity, 'participant_source_query_unavailable'))
                continue
            result = resolver.resolve(request, context, protected_coordinates=protected)
            results.append(result)
            value = simplify_participation(result.value, context, bindings, plan)
            if kind == 'predicate' and integer(value) == 0:
                safe = False
            if not result.attribution_complete or result.status not in ('constant', 'symbolic'):
                safe = False
                findings.append((identity, 'participant_attribution_unresolved'))
            elif integer(value) is None and axis in result.coordinate_ids:
                safe = False
                findings.append((identity, 'participant_depends_on_pipeline_axis'))
        if safe and item.definite and item.domain.definite:
            invariant.append(identity)
    return tuple(invariant), tuple(results), tuple(dict.fromkeys(findings))


def analyze_cross_round(execution, plan):
    loop, segment = plan.node.original.loop, plan.node.effective_domain
    minimum = segment.minimum if segment is not None else loop.minimum.value
    extent = segment.extent if segment is not None else loop.extent.value
    treatment, bound = None, None
    if extent is None and segment is None:
        bound = loop.extent.upper_bound
        extent, treatment = adopt_iteration_upper_bound(plan.scope_id, bound)
    count = integer(extent)
    log = execution.selected.queries
    axes = [s.symbol_id for s in log.index.symbols if s.variable.same_as(loop.variable)] if log else []
    axis = axes[0] if len(axes) == 1 else None
    diagnostics = []
    if axis is None:
        diagnostics.append((plan.scope_id, 'pipeline_axis_identity_unresolved'))
    if extent is None or minimum is None or count is not None and count < 0:
        diagnostics.append((plan.scope_id, 'pipeline_iteration_domain_unresolved'))
    if diagnostics:
        pending = CyclicOrdering(diagnostics=tuple(diagnostics), execution_status='not_run')
        return PipelineClosure(axis, minimum, extent, count, None, pending, pending, (), tuple(diagnostics),
                               iteration_treatment=treatment, iteration_bound=bound)
    same = plan.same_round
    memory = close_memory_recurrence(same.frontier, axis, trip_count=count,
                                    equal_symbols=same.projection.equal_symbols, unknown_distance_policy='one')
    invariant, queries, findings = (collect_participation_facts(execution, plan, axis)
                                   if count is None or count >= 2 else ((), (), ()))
    issue = close_issue_order(same.issue_first, same.issue_last, invariant, trip_count=count,
                             source_findings=findings)
    sync = close_rendezvous(same.rendezvous_frontier, same.synchronizations, invariant, trip_count=count)
    from .pipeline_protocols import analyze_protocols
    protocols = analyze_protocols(same.protocol_events, cross_round=True,
                                 invariant_endpoints=invariant, trip_count=count)
    edges = EventEdges()
    for relations in (memory.relations, issue.relations, sync.relations, protocols.relations):
        edges.extend(relations)
    return PipelineClosure(axis, minimum, extent, count, memory, issue, sync, edges.snapshot(),
                           protocols.diagnostics, queries, invariant, execution.selected.coordinate_bindings,
                           participation_findings=findings, iteration_treatment=treatment, iteration_bound=bound,
                           protocols=protocols)
