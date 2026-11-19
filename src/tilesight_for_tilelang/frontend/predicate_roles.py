"""S4 predicate roles, separate from transitive coordinate provenance.

Reading data at tx is not the same as comparing tx with a range boundary.
No model choices are made here, and incomplete semantic attribution is never
turned into a numerical leaf. Ordinary and WS selection policies consume these
same roles; WS separately protects protocol control and temporal conditions.
"""


class PredicateRoles:
    def __init__(self, query, attribution):
        self.q, self.a, self.m = query, attribution, query.m

    def value(self, ref, ctx):
        attr = self.a.get(ref, ctx)
        if attr.get('thread_election_refs') and self.a.payload(ref, ctx).get('thread_election_refs'):
            return 'coordinate'
        if not attr['complete']:
            from .predicate_payload import payload_kinds
            kinds = payload_kinds(self.q, ref, ctx)
            if kinds & {'data', 'aggregate'} and kinds <= {'data', 'aggregate', 'constant', 'no_write'}:
                return 'data'
            return 'unknown'
        if not attr['data_refs']:
            return 'coordinate' if attr['value_axis_ids'] else 'constant'
        e = self.m.expressions[ref]
        # Known scalar aliases have already reduced to coordinates. Unknown
        # loads whose definitions are numerical remain data, even when their
        # recurrence/selection graph mentions loop or thread coordinates.
        if e.opcode == 'BufferLoad':
            if self.a.payload(ref, ctx)['value_axis_ids']:
                from .predicate_payload import payload_kinds
                kinds = payload_kinds(self.q, ref, ctx)
                if 'aggregate' in kinds and kinds <= {'data', 'aggregate', 'constant', 'no_write'}:
                    return 'data'
                return 'mixed'
            return 'data'
        if e.symbol_ref:
            origin = self.m.contexts.get(self.q.expression_contexts.get(ref), ctx)
            did = origin.lexical_env.get(e.symbol_ref)
            if did and self.m.definitions[did].kind == 'bind':
                d = self.m.definitions[did]
                return self.value(d.rhs_ref, self.m.contexts[d.context_ref])
        if e.opcode == 'Call' and e.raw is not None:
            from .semantics import describe
            semantic, _ = describe(e.raw)
            if semantic.get('result_read_argument') is not None:
                return 'data'
            if semantic.get('result_value_arguments') is not None:
                children = dict(e.children)
                kinds = [self.value(children['arg:' + str(p)], ctx)
                         for p in semantic['result_value_arguments']]
                return 'data' if 'data' in kinds and set(kinds) <= {'data', 'constant'} else 'mixed'
        kinds = [self.value(child, ctx) for _, child in e.children]
        if 'unknown' in kinds:
            return 'unknown'
        if 'coordinate' in kinds or 'mixed' in kinds:
            return 'mixed'
        return 'data'

    def numerical(self, ref, ctx):
        e = self.m.expressions[ref]
        children = dict(e.children)
        if e.opcode in ('And', 'Or'):
            if e.opcode == 'Or' and self.lexicographic(ref, ctx):
                return True
            return all(self.numerical(c, ctx) for _, c in e.children)
        if e.opcode == 'Not':
            return all(self.numerical(c, ctx) for _, c in e.children)
        if e.opcode in ('LT', 'LE', 'GT', 'GE', 'EQ', 'NE'):
            kinds = [self.value(children[k], ctx) for k in ('a', 'b')]
            return 'data' in kinds and set(kinds) <= {'data', 'constant'}
        return str(e.dtype) == 'bool' and self.value(ref, ctx) == 'data'

    def lexicographic(self, ref, ctx):
        """Recognize value ordering with an equal-value index tie breaker.

        This is an expression pattern, not an ArgMax/kernel-name exception.
        The equality must compare the same values as the primary ordering.
        """
        children = dict(self.m.expressions[ref].children)
        for primary, tie in ((children['a'], children['b']), (children['b'], children['a'])):
            p, t = self.m.expressions[primary], self.m.expressions[tie]
            if p.opcode not in ('LT', 'GT') or t.opcode != 'And' or not self.numerical(primary, ctx):
                continue
            pc, tc = dict(p.children), dict(t.children)
            for equality, order in ((tc['a'], tc['b']), (tc['b'], tc['a'])):
                eq, idx = self.m.expressions[equality], self.m.expressions[order]
                if eq.opcode != 'EQ' or idx.opcode not in ('LT', 'LE', 'GT', 'GE'):
                    continue
                ec = dict(eq.children)
                same = self.q.tvm.ir.structural_equal
                raw = lambda r: self.m.expressions[r].raw
                if any(all(same(raw(pc[x]), raw(ec[y])) for x, y in pairs) for pairs in (
                        (('a', 'a'), ('b', 'b')), (('a', 'b'), ('b', 'a')))):
                    return self.a.get(order, ctx)['complete']
        return False

    def evidence(self, ref, ctx):
        if self.numerical(ref, ctx):
            return dict(role='numerical_selection', rule='predicate_value_flow/v1', predicate_ref=ref)
        return None
