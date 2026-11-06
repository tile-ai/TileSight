"""Numeric integration domains over P1 products; no dependency interpretation."""
from dataclasses import dataclass
from ..projection import evaluate


@dataclass(frozen=True)
class WorkDomain:
    spans: tuple = ()  # (first, count), step one
    possible_value_work: bool = False
    issues: tuple = ()

    @property
    def count(self):
        return None if self.issues else sum(n for _, n in self.spans)


def bound_environment(operation, common):
    env = dict(common)
    env.update((b.variable, b.actual_value) for b in operation.bindings if b.actual_value is not None)
    return env


def select_rounds(operation, loop, common, *, limit=65536, occurrence_predicates=None):
    from tilelang import tvm
    t = tvm.tirx
    env = bound_environment(operation, common)
    if operation.activation == 'inactive':
        return WorkDomain()
    if operation.activation != 'active':
        return WorkDomain(issues=('workload_operation_activation_unresolved',))
    lo = evaluate(loop.effective_minimum, env) if loop else 0
    count = evaluate(loop.effective_extent, env) if loop else 1
    if type(lo) is not int or type(count) is not int or count < 0:
        return WorkDomain(issues=('workload_loop_domain_unresolved',))
    if not count:
        return WorkDomain()
    variable = getattr(loop.header, 'variable', None) if loop else None
    if loop and variable is None:
        return WorkDomain(issues=('workload_loop_coordinate_missing',))
    substitutions = {v: t.const(n, v.dtype) for v, n in env.items()}

    def truth(expression, start, length):
        if type(expression) in (int, bool):
            return bool(expression)
        if not isinstance(expression, t.PrimExpr):
            return None
        analyzer = tvm.arith.Analyzer()
        value = t.stmt_functor.substitute(expression, substitutions)
        domain = operation.participants
        physical = dict(zip(domain.frame, domain.box.bounds)) if domain and domain.box else {}
        for axis in getattr(getattr(operation.context, 'context', None), 'axes', ()):
            bounds = physical.get(getattr(axis, 'physical_tag', None))
            if bounds and axis.variable not in env:
                analyzer.bind(axis.variable, tvm.ir.Range.from_min_extent(bounds[0], bounds[1]-bounds[0]))
        if variable is not None:
            analyzer.bind(variable, tvm.ir.Range.from_min_extent(start, length))
        value = analyzer.simplify(value)
        if isinstance(value, t.IntImm):
            return bool(int(value))
        if analyzer.can_prove(value):
            return True
        if analyzer.can_prove(t.Not(value)):
            return False
        return None

    def selection(start, length):
        unknown = False
        for expression, polarity, _, _ in (operation.predicates if occurrence_predicates is None else occurrence_predicates):
            selected = truth(expression, start, length)
            if selected is not None and selected != bool(polarity):
                return False, False
            unknown |= selected is None
        possible = False
        loop_sensitive = False
        for guard in operation.operand_guards:
            selected = truth(guard.effective_expression, start, length)
            if selected is not None and guard.polarity is not None and selected != guard.polarity:
                return False, False
            if selected is None:
                if guard.kind != 'lazy_branch':
                    unknown = True
                    continue
                possible = True
                if variable is not None and isinstance(guard.effective_expression, t.PrimExpr):
                    dependencies = []
                    t.stmt_functor.post_order_visit(guard.effective_expression,
                        lambda x: dependencies.append(x) if isinstance(x, t.Var) else None)
                    loop_sensitive |= any(v.same_as(variable) for v in dependencies)
        return (None if unknown or length > 1 and loop_sensitive else True), possible

    active, possible = selection(lo, count)
    if active is not None:
        return WorkDomain(((lo, count),) if active else (), possible if active else False)
    if count > limit:
        return WorkDomain(issues=('workload_round_integration_budget',))
    spans = []
    possible = False
    for k in range(lo, lo+count):
        active, approximated = selection(k, 1)
        if active is None:
            return WorkDomain(issues=('workload_structural_condition_unresolved',))
        if not active:
            continue
        possible |= approximated
        if spans and spans[-1][0]+spans[-1][1] == k:
            spans[-1] = (spans[-1][0], spans[-1][1]+1)
        else:
            spans.append((k, 1))
    return WorkDomain(tuple(spans), possible)
