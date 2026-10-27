"""Bind one P1 scope to relative memory, issue and ordinary rendezvous closure."""
from dataclasses import dataclass, replace

from ..contracts import ExpressionQuery
from ..dependency_pass.geometry import intersection
from ..expression_query import ExpressionResolver
from ..structure_queries import query_reference
from .pipeline_participants import integer
from .pipeline_recurrence import close_memory_recurrence
from .pipeline_state import EventEdges
from .conservative.contracts import IssueOccurrence, ModelAssumption, SourceCertainty
from .conservative.policy import decide_dependency
from .pipeline_domain import participation_context, simplify_participation


@dataclass(frozen=True)
class CyclicOrdering:
    relations: tuple = ()
    diagnostics: tuple = ()
    execution_status: str = 'completed'

    @property
    def coverage_status(self):
        assumed = any(d.rule_id == 'issue_occurrence_every_round'
                      for edge in self.relations for d in edge.decisions)
        return 'limited' if self.diagnostics or assumed else 'complete'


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
    issue_occurrence_assumptions: tuple = ()


def close_issue_order(first, last, invariant_endpoints, *, trip_count=None, occurrence_assumptions=()):
    edges, diagnostics = EventEdges(), set()
    if trip_count is not None and trip_count < 2:
        return CyclicOrdering(execution_status='not_applicable')
    invariant = set(invariant_endpoints)
    assumed = dict(occurrence_assumptions)
    eligible = invariant | set(assumed)
    for sources, before in last:
        for targets, after in first:
            if before.frame != after.frame or before.box is None or after.box is None:
                diagnostics.add(('issue_participant_frame_unresolved', sources, targets))
                continue
            if intersection(before.box, after.box) is None:
                continue
            if not (set((*sources, *targets)) <= eligible
                    and (before.definite or set(sources) <= set(assumed))
                    and (after.definite or set(targets) <= set(assumed))):
                diagnostics.add(('cyclic_issue_participation_not_invariant', sources, targets))
                continue
            for source in sources:
                for target in targets:
                    assumptions = tuple(dict.fromkeys(assumed[e] for e in (source, target) if e in assumed))
                    decisions = assumptions or (decide_dependency(SourceCertainty(
                        before.source_definite and after.source_definite, 'cyclic issuer source certainty')),)
                    for decision in decisions:
                        edges.add(source, target, distance=1, source_event='start', kind='issue_order',
                                  evidence=('issue-only every-round occurrence assumption' if assumptions else
                                            'invariant physical issuer frontier across consecutive rounds'),
                                  decision=decision)
    return CyclicOrdering(edges.snapshot(), tuple(sorted(diagnostics)))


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


def _invariant_endpoints(execution, plan, axis):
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
    invariant, results, findings, assumed = [], [], [], []
    varying_ids = {c.symbol_id for c in log.index.coordinates
                   if c.kind != 'cta' or c.symbol_id not in chosen} if log else set()
    for item in plan.same_round.projection.operations:
        node, site = item.endpoint.operation.context, item.endpoint.operation.site
        identity = item.endpoint.endpoint_id
        if not item.active:
            continue
        context, bindings = participation_context(execution, plan, item.endpoint)
        protected = tuple(a.variable for a in node.context.axes)
        safe, assumption_eligible, needs_assumption = True, True, False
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
                assumption_eligible = False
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
                assumption_eligible = False
                findings.append((identity, 'participant_guard_query_unavailable'))
            else:
                requests.append(('predicate', ExpressionQuery(use.use_id, 'pipeline-analysis', site.occurrence, child_path=guard.path)))
        for kind, request in dict.fromkeys(requests):
            if resolver is None or request.use_id not in resolver.uses:
                safe = False
                assumption_eligible = False
                findings.append((identity, 'participant_source_query_unavailable'))
                continue
            result = resolver.resolve(request, context, protected_coordinates=protected)
            results.append(result)
            value = simplify_participation(result.value, context, bindings, plan)
            unknown_occurrence = (kind == 'predicate' and integer(value) is None
                                  and result.attribution_complete
                                  and not varying_ids.intersection(result.coordinate_ids))
            needs_assumption |= unknown_occurrence
            if integer(value) is None and varying_ids.intersection(result.coordinate_ids):
                assumption_eligible = False
            if unknown_occurrence:
                safe = False
            if kind == 'predicate' and integer(value) == 0:
                safe = assumption_eligible = False
            if not result.attribution_complete or (
                result.status not in ('constant', 'symbolic') and not unknown_occurrence):
                assumption_eligible = False
            if not result.attribution_complete or result.status not in ('constant', 'symbolic'):
                safe = False
                findings.append((identity, 'participant_attribution_unresolved'))
            elif integer(value) is None and axis in result.coordinate_ids:
                safe = False
                assumption_eligible = False
                findings.append((identity, 'participant_depends_on_pipeline_axis'))
        if safe and item.definite and item.domain.definite:
            invariant.append(identity)
        elif assumption_eligible and needs_assumption:
            # Only a declaration-sized physical box is admitted initially. A
            # branch-narrowed box must not become a new issuer proof.
            axes = sorted((a for a in node.context.axes if a.execution == 'thread'),
                          key=lambda a: a.physical_tag or '')
            expected = tuple((a.numeric_minimum, a.numeric_minimum + a.numeric_extent)
                             for a in axes if a.numeric_minimum is not None and a.numeric_extent is not None)
            expected = expected if axes else ((0, 1),)
            known = (item.domain.box is not None and len(expected) == (len(axes) if axes else 1)
                     and item.domain.box.bounds == expected and node.status != 'unknown_context')
            decision = decide_dependency(IssueOccurrence(known, True, False,
                'unknown coordinate-independent occurrence; issue ordering only: ' + identity))
            if decision.disposition == 'emit':
                assumed.append((identity, decision))
    return tuple(invariant), tuple(results), tuple(dict.fromkeys(findings)), tuple(assumed)


def analyze_cross_round(execution, plan):
    loop, segment = plan.node.original.loop, plan.node.effective_domain
    minimum = segment.minimum if segment is not None else loop.minimum.value
    extent = segment.extent if segment is not None else loop.extent.value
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
        return PipelineClosure(axis, minimum, extent, count, None, pending, pending, (), tuple(diagnostics))
    same = plan.same_round
    memory = close_memory_recurrence(same.frontier, axis, trip_count=count,
                                    equal_symbols=same.projection.equal_symbols, unknown_distance_policy='one')
    invariant, queries, findings, assumed = (_invariant_endpoints(execution, plan, axis)
                                   if count is None or count >= 2 else ((), (), (), ()))
    issue = close_issue_order(same.issue_first, same.issue_last, invariant, trip_count=count,
                             occurrence_assumptions=assumed)
    sync = close_rendezvous(same.rendezvous_frontier, same.synchronizations, invariant, trip_count=count)
    edges = EventEdges()
    for relations in (memory.relations, issue.relations, sync.relations):
        edges.extend(relations)
    return PipelineClosure(axis, minimum, extent, count, memory, issue, sync, edges.snapshot(),
                           findings, queries, invariant, execution.selected.coordinate_bindings,
                           issue_occurrence_assumptions=assumed)
