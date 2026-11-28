"""S5 formula integration. No Module, Query, definitions, IR walk or scheduling.

Domains are ordered outermost first. Retained expressions may reference outer
parameters. Enumeration substitutes coordinates into the prepared formula only.
"""
from fractions import Fraction
from .types import Integral


def number(value):
    if type(value).__name__ in ('int', 'IntImm', 'bool'):
        return int(value)
    if type(value).__name__ in ('float', 'FloatImm'):
        return float(value)
    return None


class Integrator:
    def __init__(self, symbols, budget=65536, node_budget=4096):
        from tilelang import tvm
        self.t, self.analyzer = tvm.tirx, tvm.arith.Analyzer()
        self.symbols, self.budget, self.node_budget = symbols, budget, node_budget
        self.visits, self.closed_sums, self.nodes = 0, 0, 0

    def substitute(self, expr, bindings):
        if number(expr) is not None and not hasattr(expr, 'dtype'):
            return self.t.const(expr, 'int64' if isinstance(expr, int) else 'float64')
        mapping = {self.symbols[s]: self.t.const(v, str(self.symbols[s].dtype)) for s, v in bindings.items()}
        expr = self.t.stmt_functor.substitute(expr, mapping)
        # TIR can spell scalar Boolean conjunctions as bitwise intrinsics.
        # Analyzer does not fold even bitwise_and(True, True) on this input.
        # Normalize only Boolean scalars, never integer bits or vector masks.
        def boolean_call(node):
            if type(node).__name__ != 'Call' or str(node.dtype) != 'bool':
                return None
            name = str(getattr(node.op, 'name', ''))
            if name not in ('tirx.bitwise_and', 'tir.bitwise_and',
                            'tirx.bitwise_or', 'tir.bitwise_or',
                            'tirx.bitwise_xor', 'tir.bitwise_xor',
                            'tirx.bitwise_not', 'tir.bitwise_not'):
                return None
            if any(str(arg.dtype) != 'bool' for arg in node.args):
                return None
            op = name.rsplit('.', 1)[-1]
            if op == 'bitwise_not' and len(node.args) == 1:
                return self.t.Not(node.args[0])
            if len(node.args) == 2:
                a, b = node.args
                return {'bitwise_and': self.t.And, 'bitwise_or': self.t.Or,
                        'bitwise_xor': self.t.NE}.get(op, lambda *_: None)(a, b)
            return None
        expr = self.t.stmt_functor.ir_transform(self.t.Evaluate(expr), None, boolean_call).value
        return self.analyzer.simplify(expr)

    def uses(self, expr, axis):
        found = []
        self.t.stmt_functor.post_order_visit(self.t.Evaluate(expr),
            lambda x: found.append(x) if type(x).__name__ in ('Var', 'SizeVar') and x.same_as(axis) else None)
        return bool(found)

    def polynomial(self, expr, var):
        self.nodes += 1
        if self.nodes > self.node_budget:
            return None
        if not self.uses(expr, var):
            return [expr]
        name = type(expr).__name__
        if name in ('Var', 'SizeVar') and expr.same_as(var):
            return [0, 1]
        if name == 'Cast' and str(expr.dtype).startswith('int') and str(expr.value.dtype).startswith('int'):
            # Widening only; narrow casts can wrap and are not polynomials.
            if int(str(expr.dtype)[3:]) >= int(str(expr.value.dtype)[3:]):
                return self.polynomial(expr.value, var)
        if name not in ('Add', 'Sub', 'Mul'):
            return None
        left, right = self.polynomial(expr.a, var), self.polynomial(expr.b, var)
        if left is None or right is None:
            return None
        if name == 'Mul':
            if len(left) + len(right) > 4:
                return None
            result = [0] * (len(left) + len(right) - 1)
            for i, a in enumerate(left):
                for j, b in enumerate(right):
                    result[i + j] += a * b
            return result
        result = [0] * max(len(left), len(right))
        for i, value in enumerate(left):
            result[i] += value
        for i, value in enumerate(right):
            result[i] += value if name == 'Add' else -value
        return result

    def sum_axis(self, expr, domain):
        lower, extent = domain['lower'], domain['extent']
        if lower is None or extent is None:
            return None
        low_number, count_number = number(self.analyzer.simplify(lower)), number(self.analyzer.simplify(extent))
        if type(expr) in (int, float):
            if type(count_number) is int:
                self.closed_sums += 1
                return expr * max(count_number, 0)
            if type(expr) is int and not -(2**63) <= expr < 2**63:
                return None
            expr = self.t.const(expr, 'int64' if type(expr) is int else 'float64')
        n = self.analyzer.simplify(self.t.max(self.t.Cast('int64', extent), 0))
        lo = self.t.Cast('int64', lower)
        var = self.symbols[domain['axis_id']]
        name = type(expr).__name__
        if name == 'Mul' and str(expr.dtype) == 'float64':
            # Work-pricing weights do not turn a closed masked count into a
            # Cartesian enumeration. Factor only a term independent of this
            # integration coordinate; outer-coordinate weights stay symbolic.
            for factor, value in ((expr.a, expr.b), (expr.b, expr.a)):
                if not self.uses(factor, var):
                    subtotal = self.sum_axis(value, domain)
                    if subtotal is not None:
                        return factor * subtotal
        if name == 'Cast' and str(expr.dtype) == 'float64':
            value = expr.value
            if type(value).__name__ == 'Select':
                branches = (value.condition, value.true_value, value.false_value)
            elif (type(value).__name__ == 'Call' and str(getattr(value.op, 'name', ''))
                  in ('tirx.if_then_else', 'tir.if_then_else')):
                branches = tuple(value.args)
            else:
                branches = None
            if branches:
                # Push a cast into each branch, never through the sum itself:
                # narrowing/rounding still occurs on every original value.
                condition, yes, no = branches
                return self.sum_axis(self.t.if_then_else(condition,
                    self.analyzer.simplify(self.t.Cast(expr.dtype, yes)),
                    self.analyzer.simplify(self.t.Cast(expr.dtype, no))), domain)
        if name == 'Select':
            conditional = (expr.condition, expr.true_value, expr.false_value)
        elif name == 'Call' and str(getattr(expr.op, 'name', '')) in ('tirx.if_then_else', 'tir.if_then_else'):
            conditional = tuple(expr.args)
        else:
            conditional = None
        if conditional:
            condition, yes, no = conditional
            if number(yes) is not None and number(no) is not None and number(no) != 0:
                # Use a baseline plus a guarded delta. In particular, a
                # skip-first counter is Select(k == 0, 0, 1), not a runtime
                # recurrence requiring body replay.
                baseline = self.sum_axis(no, domain)
                delta = self.analyzer.simplify(yes - no)
                if baseline is not None and number(delta) == 0:
                    return baseline
                correction = self.sum_axis(self.t.Select(condition, delta,
                    self.t.const(0, str(delta.dtype))), domain)
                if baseline is not None and correction is not None:
                    return baseline + correction
            if not self.uses(condition, var):
                a, b = self.sum_axis(yes, domain), self.sum_axis(no, domain)
                if a is not None and b is not None:
                    return self.conditional(condition, a, b)
            if number(no) == 0:
                bounds = self.restrict(condition, var, lo, lo + n)
                if bounds is not None:
                    low, high, residual = bounds
                    result = self.sum_axis(yes, dict(domain, lower=low, extent=self.t.max(high - low, 0)))
                    if result is not None:
                        return self.conditional(residual, result, 0)
        coefficients = self.polynomial(expr, self.symbols[domain['axis_id']])
        if coefficients is None:
            return None
        numeric_coefficients = [number(self.substitute(c, {})) for c in coefficients]
        numeric_bounds = type(low_number) is type(count_number) is int
        if numeric_bounds:
            # Evaluate exact integer sums in Python before constructing any int64
            # intermediate. The Faulhaber numerator can overflow even when the
            # final result fits int64.
            n0, l0 = max(count_number, 0), low_number
            def square_sum(x):
                return x * (x + 1) * (2 * x + 1) // 6
            powers = (n0, n0 * (2 * l0 + n0 - 1) // 2,
                      square_sum(l0 + n0 - 1) - square_sum(l0 - 1))
            if all(c is not None for c in numeric_coefficients):
                self.closed_sums += 1
                return sum(c * p for c, p in zip(numeric_coefficients, powers))
            if any(not -(2**63) <= p < 2**63 for p in powers[:len(coefficients)]):
                return None
            powers = [self.t.const(p, 'int64') for p in powers[:len(coefficients)]]
        else:
            # Context-aware query clients may supply bounds on the symbolic
            # prefix count. Prove the integer numerator fits before forming a
            # linear prefix sum; unbounded/higher-degree formulas still defer.
            if len(coefficients) > 2:
                return None
            powers = [n]
            if len(coefficients) == 2:
                nb, lb = self.analyzer.const_int_bound(n), self.analyzer.const_int_bound(lo)
                maximum_n = int(nb.max_value)
                maximum_l = max(abs(int(lb.min_value)), abs(int(lb.max_value)))
                bound = maximum_n * (2 * maximum_l + maximum_n + 1)
                if maximum_n < 0 or bound >= 2**63:
                    return None
                powers.append(n * (2 * lo + n - 1) // 2)
        total = self.t.const(0, 'int64')
        for c, p in zip(coefficients, powers):
            # Counts use wide integer intermediates, never source int32 loops.
            c = self.t.const(c, 'int64') if type(c) is int else c
            c = self.t.Cast('int64', c) if str(c.dtype).startswith(('int', 'uint', 'bool')) else c
            total = total + c * p
        self.closed_sums += 1
        return self.analyzer.simplify(total)

    def conditional(self, condition, yes, no):
        known = number(self.analyzer.simplify(condition))
        if known is not None:
            return yes if known else no
        if any(type(v) is int and not -(2**63) <= v < 2**63 for v in (yes, no)):
            return None
        # Fractional work formulas can finish a sub-sum as a Python float.
        # Normalize both branches before constructing a symbolic condition.
        if type(yes) is float or type(no) is float:
            yes, no = (self.t.const(v, 'float64') if type(v) in (int, float)
                       else self.t.Cast('float64', v) for v in (yes, no))
        yes = self.t.const(yes, 'int64') if type(yes) is int else yes
        no = self.t.const(no, str(yes.dtype)) if type(no) is int else no
        return self.analyzer.simplify(self.t.if_then_else(condition, yes, no))

    def restrict(self, condition, var, lo, hi):
        name = type(condition).__name__
        if not self.uses(condition, var):
            return lo, hi, condition
        if name == 'And':
            a = self.restrict(condition.a, var, lo, hi)
            if a is None:
                return None
            b = self.restrict(condition.b, var, a[0], a[1])
            return (b[0], b[1], self.t.And(a[2], b[2])) if b is not None else None
        if name not in ('LT', 'LE', 'GT', 'GE', 'EQ'):
            return None
        poly = self.polynomial(self.analyzer.simplify(condition.a - condition.b), var)
        if poly is None or len(poly) != 2:
            return None
        a = number(self.analyzer.simplify(self.substitute(poly[1], {})))
        if type(a) is not int or not a:
            return None
        b = self.t.Cast('int64', self.substitute(poly[0], {}))
        if a < 0:
            a, b = -a, -b
            name = {'LT': 'GT', 'LE': 'GE', 'GT': 'LT', 'GE': 'LE', 'EQ': 'EQ'}[name]
        if name == 'EQ':
            point = -b // a
            return self.t.max(lo, point), self.t.min(hi, point + 1), (-b % a) == 0
        if name == 'LT':
            hi = self.t.min(hi, (-b - 1) // a + 1)
        elif name == 'LE':
            hi = self.t.min(hi, -b // a + 1)
        elif name == 'GT':
            lo = self.t.max(lo, -b // a + 1)
        else:
            lo = self.t.max(lo, (-b + a - 1) // a)
        return lo, hi, self.t.const(True, 'bool')

    def run(self, expr, domains, bindings=None):
        bindings = dict(bindings or {})
        expr = self.substitute(expr, bindings)
        domains = [dict(d, lower=self.substitute(d['lower'], bindings) if d['lower'] is not None else None,
                        extent=self.substitute(d['extent'], bindings) if d['extent'] is not None else None)
                   for d in domains]
        reduced = expr
        remaining = list(domains)
        for i in range(len(domains) - 1, -1, -1):
            axis = self.symbols[domains[i]['axis_id']]
            # A failed task-axis sum must not force enumeration of independent
            # physical/logical coordinates. Only commute a domain when no
            # remaining bound depends on its coordinate.
            if any(d is not domains[i] and any(d[k] is not None and self.uses(d[k], axis)
                    for k in ('lower', 'extent')) for d in remaining):
                continue
            candidate = self.sum_axis(reduced, domains[i])
            if candidate is None:
                continue
            reduced = candidate
            remaining = [d for d in remaining if d is not domains[i]]
        if not remaining:
            return Integral('known', reduced, stats=self.stats())
        try:
            # Do not redo inner sums already closed symbolically.
            result = self.enumerate(reduced, remaining, bindings)
            return Integral('known', result, stats=self.stats())
        except UnresolvedIntegral as error:
            return Integral('unresolved', reason=str(error), stats=self.stats())

    def enumerate(self, expr, domains, bindings):
        self.visits += 1
        if self.visits > self.budget:
            raise UnresolvedIntegral('integration_coordinate_budget')
        reduced = self.substitute(expr, bindings)
        if number(reduced) == 0:
            return 0
        if not domains:
            result = number(reduced)
            if result is None:
                raise UnresolvedIntegral('integrand_not_numeric')
            return result
        axis = domains[0]
        if axis['lower'] is None or axis['extent'] is None:
            raise UnresolvedIntegral('count_domain_unresolved')
        lo = number(self.substitute(axis['lower'], bindings))
        n = number(self.substitute(axis['extent'], bindings))
        if type(lo) is not int or type(n) is not int:
            raise UnresolvedIntegral('count_domain_not_numeric')
        if n <= 0:
            return 0
        # Uniform coordinate: one evaluation suffices, even for 10**12 rounds.
        var = self.symbols[axis['axis_id']]
        dependent = self.uses(reduced, var) or any(
            d[k] is not None and self.uses(d[k], var) for d in domains[1:] for k in ('lower', 'extent'))
        if not dependent:
            return n * self.specialized_sum(expr, domains[1:], dict(bindings, **{axis['axis_id']: lo}))
        if n > self.budget - self.visits:
            raise UnresolvedIntegral('integration_coordinate_budget')
        total = 0
        for value in range(lo, lo + n):
            total += self.specialized_sum(expr, domains[1:], dict(bindings, **{axis['axis_id']: value}))
        return total

    def specialized_sum(self, expr, domains, bindings):
        # Binding an outer coordinate can turn a variable inner domain into a
        # closed sum. Retry formula integration before enumerating its points.
        # Reuse this integrator so specialization cannot reset either budget.
        self.visits += 1
        if self.visits > self.budget:
            raise UnresolvedIntegral('integration_coordinate_budget')
        result = self.run(expr, domains, bindings)
        if result.state != 'known':
            raise UnresolvedIntegral(result.reason)
        value = number(self.substitute(result.value, {}))
        if value is None:
            raise UnresolvedIntegral('integrand_not_numeric')
        return value

    def stats(self):
        return dict(coordinate_visits=self.visits, closed_sums=self.closed_sums,
                    formula_nodes=self.nodes, coordinate_budget=self.budget, formula_node_budget=self.node_budget)


class UnresolvedIntegral(Exception):
    pass


def mean(total, count):
    a, b = number(total), number(count)
    if b == 0:
        return dict(state='empty', value=None, denominator=0)
    if a is not None and b is not None and b > 0:
        value = Fraction(a, b) if type(a) is type(b) is int else a / b
        return dict(state='known', value=(dict(numerator=value.numerator, denominator=value.denominator)
                    if isinstance(value, Fraction) else value), denominator=count)
    return dict(state='conditional', numerator=total, denominator=count, requires='denominator > 0')
