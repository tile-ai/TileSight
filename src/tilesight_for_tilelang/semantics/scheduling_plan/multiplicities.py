"""P1 finite-domain execution counts; source work remains a separate product.

Counts are joint sums over lexical loop domains. They are not the product of
independently averaged loop lengths. Native expressions and variable identities
remain attached for later work-valued summation and dependency analysis.
"""
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any


@dataclass(frozen=True)
class LoopExtentSummary:
    source: str
    minimum_extent: int
    maximum_extent: int


@dataclass(frozen=True)
class OperationMultiplicity:
    status: str
    reason: str
    pipeline_domain: Any = field(repr=False, compare=False)
    domains: tuple = ()
    guards: tuple = ()
    pipeline_minimum: Any = field(default=None, repr=False, compare=False)
    pipeline_extent: Any = field(default=None, repr=False, compare=False)
    mean_occurrences: tuple | None = None
    minimum_occurrences: int | None = None
    maximum_occurrences: int | None = None
    total_occurrences: int | None = None
    loop_extents: tuple = ()
    nonuniform: bool | None = None
    aggregation: str = 'joint_sum_over_serial_domains_then_mean_over_pipeline'
    cost_binding: str = 'not_run; apply ordered domains to each source workload metric'
    evaluations: int = 0


class _Unresolved(Exception):
    pass


def _same(left, right):
    return left is right or hasattr(left, 'same_as') and left.same_as(right)


def _value(expression):
    # ScopedExpr must not fall back to its unresolved original expression.
    if hasattr(expression, 'status') and hasattr(expression, 'value'):
        return expression.value
    return expression


def _source(domain):
    return domain.source.node_id


def operation_domains(context_node, pipeline_node):
    """Temporal domains inside this Pipeline, ordered outermost to innermost."""
    pipeline = pipeline_node.loop
    found, domains = False, []
    for domain in context_node.context.axes:
        if _same(domain.variable, pipeline.variable):
            found = True
        elif found and domain.execution == 'temporal':
            domains.append(domain)
    return tuple(domains) if found else None


def analyze_operation(context_node, pipeline_node, *, minimum=None, extent=None,
                      guards=(), evaluation_limit=200_000):
    """Plan per-operation multiplicity, without calculating any workload metric.

    The caller supplies remaining structural guards. Participant masks and source
    predicates already discharged by branch selection must not be passed here.
    """
    domains = operation_domains(context_node, pipeline_node)
    if domains is None:
        return OperationMultiplicity('unresolved', 'pipeline_domain_not_in_operation_context',
                                     pipeline_node.loop, guards=tuple(guards))
    return analyze_domains(pipeline_node.loop, domains, minimum=minimum, extent=extent,
                           guards=guards, evaluation_limit=evaluation_limit)


def analyze_domains(pipeline, domains, *, minimum=None, extent=None, guards=(),
                    evaluation_limit=200_000):
    """Joint occurrence counts and reachable header extents for cap16 planning.

    Symbolic or runtime domains remain a plan requiring binding. A finite numeric
    evaluator has a reported budget; reaching it never publishes a partial mean.
    No source execution coordinate is replaced by a representative index.
    """
    from tilelang import tvm
    t = tvm.tirx
    domains, guards = tuple(domains), tuple(guards)
    start_expr = _value(pipeline.minimum) if minimum is None else _value(minimum)
    count_expr = _value(pipeline.extent) if extent is None else _value(extent)
    analyzer = tvm.arith.Analyzer()
    evaluations = 0
    bounds = [[None, None] for _ in domains]

    def integer(expression, env):
        nonlocal evaluations
        evaluations += 1
        if evaluations > evaluation_limit:
            raise _Unresolved('finite_domain_evaluation_limit')
        expression = _value(expression)
        if expression is None:
            raise _Unresolved('unresolved_domain_expression')
        if type(expression) in (int, bool):
            return int(expression)
        value = analyzer.simplify(t.stmt_functor.substitute(expression, env))
        if isinstance(value, t.IntImm):
            return int(value.value)
        raise _Unresolved('contextual_binding_required')

    def contains(expression, variable):
        expression = _value(expression)
        if expression is None or type(expression) in (int, bool):
            return False
        found = []
        t.stmt_functor.post_order_visit(expression,
            lambda node: found.append(True) if isinstance(node, t.Var) and _same(node, variable) else None)
        return bool(found)

    def literal(variable, value):
        return t.IntImm(variable.dtype, value)

    def guard_value(env):
        try:
            return all(integer(g, env) != 0 for g in guards)
        except _Unresolved as error:
            if str(error) == 'contextual_binding_required':
                raise _Unresolved('structural_guard_unresolved') from error
            raise

    def count_at(depth, env):
        if depth == len(domains):
            return int(guard_value(env))
        domain = domains[depth]
        start = integer(domain.minimum, env)
        count = max(0, integer(domain.extent, env))
        low, high = bounds[depth]
        bounds[depth] = [count if low is None else min(low, count),
                         count if high is None else max(high, count)]
        if count == 0:
            return 0
        # A final loop without coordinate-sensitive guards needs no enumeration.
        if depth + 1 == len(domains) and not any(contains(g, domain.variable) for g in guards):
            return count if guard_value(env) else 0
        total = 0
        for value in range(start, start + count):
            total += count_at(depth + 1, {**env, domain.variable: literal(domain.variable, value)})
        return total

    common = dict(pipeline_domain=pipeline, domains=domains, guards=guards,
                  pipeline_minimum=start_expr, pipeline_extent=count_expr)
    try:
        sensitive = any(contains(e, pipeline.variable)
                        for d in domains for e in (d.minimum, d.extent)) or any(
                            contains(g, pipeline.variable) for g in guards)
        if not sensitive:
            # Per-round multiplicity does not require a concrete trip count
            # when every inner domain and guard is invariant to the Pipeline
            # coordinate.  Keep total_occurrences unknown in that case; the
            # enclosing loop remains responsible for its own trip count.
            try:
                count = max(0, integer(count_expr, {}))
            except _Unresolved as error:
                if str(error) != 'contextual_binding_required':
                    raise
                count = None
            if count == 0:
                return OperationMultiplicity('empty', '', **common, mean_occurrences=(0, 1),
                    minimum_occurrences=0, maximum_occurrences=0, total_occurrences=0,
                    nonuniform=False, evaluations=evaluations)
            per_round = count_at(0, {})
            total, smallest, largest = (None if count is None else per_round * count), per_round, per_round
        else:
            start, count = integer(start_expr, {}), max(0, integer(count_expr, {}))
            if count == 0:
                return OperationMultiplicity('empty', '', **common, mean_occurrences=(0, 1),
                    minimum_occurrences=0, maximum_occurrences=0, total_occurrences=0,
                    nonuniform=False, evaluations=evaluations)
            total, smallest, largest = 0, None, None
            for value in range(start, start + count):
                current = count_at(0, {pipeline.variable: literal(pipeline.variable, value)})
                total += current
                smallest = current if smallest is None else min(smallest, current)
                largest = current if largest is None else max(largest, current)
        mean = Fraction(per_round) if not sensitive else Fraction(total, count)
        extents = tuple(LoopExtentSummary(_source(d), low, high)
                        for d, (low, high) in zip(domains, bounds) if low is not None)
        return OperationMultiplicity('resolved', '', **common,
            mean_occurrences=(mean.numerator, mean.denominator),
            minimum_occurrences=smallest, maximum_occurrences=largest,
            total_occurrences=total, loop_extents=extents,
            nonuniform=smallest != largest, evaluations=evaluations)
    except _Unresolved as error:
        return OperationMultiplicity('unresolved', str(error), **common, evaluations=evaluations)


def representative_count(summary):
    """cap16 layout width for one reachable loop header, not an address value."""
    return min(16, summary.maximum_extent)
