"""Occurrence-level lazy evaluation and finite one-lane interval proofs.

This module neither emits operations nor evaluates tensor data. It retains
eager reads and computes domains before any arithmetic simplification or CSE.
"""

from .contracts import ExpressionOccurrence, LaneIntervals, DefinitionConsumption
from ..errors import Refusal


class DefinitionConsumers:
    """Conservative ownership gate for new guarded substitution only.

    Legacy-only consumers are observed but neither domain-parsed nor rejected.
    Binding aliases are parent links, not separate consumers.
    """
    def __init__(self):
        self.records = {}

    def observe(self, definitions, *, guarded=False, external=False):
        from tilelang import tvm
        t = tvm.tirx
        seen = set()

        def visit(definition):
            if definition is None or id(definition) in seen:
                return
            key = id(definition)
            seen.add(key)
            if not isinstance(definition.value, (t.Var, t.IntImm, t.FloatImm, t.StringImm)):
                record = self.records.setdefault(key, DefinitionConsumption(definition))
                if (guarded and (record.element_consumers or record.external or external)) or record.guarded:
                    raise Refusal('EXPRESSION_DEFINITION_UNSUPPORTED',
                                  'guarded definition has multiple or non-elementwise consumers')
                record.guarded |= guarded
                record.external |= external
                record.element_consumers += not external
            for parent in definition.parents:
                visit(parent)
        for definition in definitions:
            visit(definition)


class ExpressionDomains:
    def __init__(self, value, lanes, env):
        from tilelang import tvm
        self.tvm, self.t = tvm, tvm.tirx
        self.value, self.lanes, self.env = value, tuple(lanes), env
        self.occurrences = []
        self._walk(value, ())

    def _walk(self, expr, guards, address=False):
        t = self.t
        if isinstance(expr, (t.IntImm, t.FloatImm, t.StringImm, t.Var)):
            return
        if isinstance(expr, t.BufferLoad):
            predicate = getattr(expr, 'predicate', None)
            if predicate is not None and not (isinstance(predicate, t.IntImm) and bool(predicate)):
                raise Refusal('EXPRESSION_DOMAIN_UNSUPPORTED',
                              'explicit load predicates require separate evaluation proof')
            self.occurrences.append(ExpressionOccurrence(expr, guards))
            for index in expr.indices:
                self._walk(index, guards, True)
            return
        if not address:
            self.occurrences.append(ExpressionOccurrence(expr, guards))
        if isinstance(expr, t.Call):
            if str(getattr(expr.op, 'name', '')) == 'tirx.if_then_else':
                condition, yes, no = expr.args
                self._walk(condition, guards, address)
                resolved = self.env.subst(condition)
                if isinstance(resolved, t.IntImm):
                    self._walk(yes if bool(resolved) else no, guards, address)
                else:
                    self._walk(yes, guards + (condition,), address)
                    self._walk(no, guards + (t.Not(condition),), address)
            else:
                for child in expr.args:
                    self._walk(child, guards, address)
        elif isinstance(expr, t.Select):
            for child in (expr.condition, expr.true_value, expr.false_value):
                self._walk(child, guards, address)
        elif isinstance(expr, t.Cast):
            self._walk(expr.value, guards, address)
        elif hasattr(expr, 'a'):
            self._walk(expr.a, guards, address)
            if hasattr(expr, 'b'):
                self._walk(expr.b, guards, address)
        else:
            raise Refusal('EXPRESSION_DOMAIN_UNSUPPORTED', 'no evaluation-domain rule for %s' % type(expr).__name__)

    def unique(self, *, reads=False):
        result = []
        for occurrence in self.occurrences:
            expr = occurrence.expression
            if reads and not isinstance(expr, self.t.BufferLoad):
                continue
            if not any(self.tvm.ir.structural_equal(expr, previous) for previous in result):
                result.append(expr)
        return result

    def _box(self, guards):
        t = self.t
        box = [[0, n] for _v, n, _kind in self.lanes]
        def constrain(raw, inverted=False):
            value = self.env.subst(raw)
            if isinstance(value, t.IntImm):
                if bool(value) == inverted:
                    return False
                return True
            if isinstance(value, t.Not):
                return constrain(value.a, not inverted)
            if isinstance(value, t.And) and not inverted:
                return constrain(value.a) and constrain(value.b)
            relations = {t.LT: '<', t.LE: '<=', t.GT: '>', t.GE: '>='}
            relation = relations.get(type(value))
            if relation is None:
                raise Refusal('EXPRESSION_DOMAIN_UNSUPPORTED', 'guard is not a finite lane interval: %s' % value)
            left, right = value.a, value.b
            if isinstance(left, t.IntImm) and isinstance(right, t.Var):
                left, right = right, left
                relation = {'<': '>', '<=': '>=', '>': '<', '>=': '<='}[relation]
            axis = next((i for i, (var, _n, _k) in enumerate(self.lanes)
                         if isinstance(left, t.Var) and left.same_as(var)), None)
            if axis is None or not isinstance(right, t.IntImm):
                raise Refusal('EXPRESSION_DOMAIN_UNSUPPORTED', 'guard is not a lane/constant comparison: %s' % value)
            if inverted:
                relation = {'<': '>=', '<=': '>', '>': '<=', '>=': '<'}[relation]
            bound = int(right)
            if relation in ('<', '<='):
                box[axis][1] = min(box[axis][1], bound + (relation == '<='))
            else:
                box[axis][0] = max(box[axis][0], bound + (relation == '>'))
            return box[axis][0] < box[axis][1]
        if not all(constrain(g) for g in guards):
            return None
        changed = [i for i, ((_v, n, _k), (lo, hi)) in enumerate(zip(self.lanes, box)) if lo != 0 or hi != n]
        if len(changed) > 1:
            raise Refusal('EXPRESSION_DOMAIN_UNSUPPORTED', 'guards narrow multiple logical lanes')
        return tuple(tuple(interval) for interval in box)

    def domain(self, expression):
        boxes = [self._box(o.guards) for o in self.occurrences
                 if self.tvm.ir.structural_equal(o.expression, expression)]
        boxes = [box for box in boxes if box is not None]
        if not boxes:
            return LaneIntervals(-1, ())
        full = tuple((0, n) for _v, n, _k in self.lanes)
        if full in boxes:
            return LaneIntervals(-1, ((0, 1),))
        axes = {i for box in boxes for i, (a, b) in enumerate(zip(box, full)) if a != b}
        if len(axes) != 1:
            raise Refusal('EXPRESSION_DOMAIN_UNSUPPORTED', 'domain union spans different logical lanes')
        axis = axes.pop()
        merged = []
        for lo, hi in sorted(box[axis] for box in boxes):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
            else:
                merged.append((lo, hi))
        if merged == [full[axis]]:
            return LaneIntervals(-1, ((0, 1),))
        return LaneIntervals(axis, tuple(merged))

    def weight(self, expression):
        domain = self.domain(expression)
        return (float(bool(domain.intervals)) if domain.axis == -1 else
                sum(hi-lo for lo, hi in domain.intervals) / self.lanes[domain.axis][1])

    def reachable_children(self, expression, children):
        """Keep an operand edge only if an occurrence actually evaluates it.

        A child can be live elsewhere yet dead in this parent. Its global
        expression weight alone cannot establish this edge's reachability.
        """
        t = self.t
        if not (isinstance(expression, t.Call)
                and str(getattr(expression.op, 'name', '')) == 'tirx.if_then_else'):
            return children
        condition = expression.args[0]
        resolved = self.env.subst(condition)
        if isinstance(resolved, t.IntImm):
            return [children[0], children[1 if bool(resolved) else 2]]
        occurrences = [o for o in self.occurrences
                       if self.tvm.ir.structural_equal(o.expression, expression)]
        result = [children[0]]
        for index, guard in ((1, condition), (2, t.Not(condition))):
            child = children[index]
            # Leaves add neither arithmetic nor graph-use edges; their read
            # domains have already been validated by the source-access path.
            if isinstance(child, (t.IntImm, t.FloatImm, t.StringImm, t.Var, t.BufferLoad)):
                result.append(child)
            elif any(self._box(o.guards + (guard,)) is not None for o in occurrences):
                result.append(child)
        return result

    def read_projection(self, load):
        domain = self.domain(load)
        if domain.axis == -1:
            if not domain.intervals:
                raise Refusal('EXPRESSION_DOMAIN_UNSUPPORTED', 'empty access projection')
            return list(self.lanes), self.env, None
        if len(domain.intervals) != 1 or domain.intervals[0][0] != 0:
            raise Refusal('TARGET_ACCESS_PREDICATE_UNSUPPORTED', 'only zero-origin guarded prefixes are projected')
        stop = domain.intervals[0][1]
        lanes = list(self.lanes)
        var, _extent, kind = lanes[domain.axis]
        lanes[domain.axis] = (var, stop, kind)
        child = self.env.fork(range_overrides={var: self.tvm.ir.Range.from_min_extent(0, stop)})
        return lanes, child, var < stop

    def validate_definitions(self, definitions, scope):
        seen = set()
        def check(definition):
            if definition is None:
                raise Refusal('EXPRESSION_DEFINITION_UNSUPPORTED', 'missing evaluation definition provenance')
            if id(definition) in seen:
                return
            seen.add(id(definition))
            original = ExpressionDomains(definition.value, self.lanes, self.env)
            if original.occurrences:
                if definition.scope is None or definition.scope != scope:
                    raise Refusal('EXPRESSION_DEFINITION_UNSUPPORTED', 'definition and use have different execution scopes')
                ranges = dict(definition.ranges)
                for var, _n, _kind in self.lanes:
                    if var not in ranges or var not in self.env.ranges or not self.tvm.ir.structural_equal(ranges[var], self.env.ranges[var]):
                        raise Refusal('EXPRESSION_DEFINITION_UNSUPPORTED', 'definition and use have different lane ranges')
                for expr in original.unique():
                    if original.domain(expr) != self.domain(expr):
                        raise Refusal('EXPRESSION_DEFINITION_UNSUPPORTED', 'substitution changes a definition evaluation domain')
            for parent in definition.parents:
                check(parent)
        for definition in definitions:
            check(definition)
