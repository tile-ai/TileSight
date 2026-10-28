"""Statement-local pure-expression cost normalization.

Keep every source endpoint. Reused values carry an explicit completion source;
fused multiply endpoints retain their input dependencies at zero own cost.
These are compiler cost assumptions, not measured instruction counts.
"""
from dataclasses import replace
from collections import Counter
from ..expression_index import expression_children
from ..value_binding import operation_identity


def normalize_expression_costs(structure, workload):
    from tilelang import tvm
    t = tvm.tirx
    from ..operations import _SFU, _CUDA_CALLS, _op_name
    from ..expression_identity import value_equal
    sites = {}
    for site in structure.operation_sites:
        sites.setdefault(site.occurrence, []).append(site)
    facts = {operation_identity(w): w for w in workload.operations}
    updates = {}

    def pure(expr):
        if isinstance(expr, (t.Var, t.IntImm, t.FloatImm, t.StringImm)):
            return True
        if isinstance(expr, t.BufferLoad):
            return (expr.buffer.scope().startswith('local') and getattr(expr, 'predicate', None) is None
                    and all(pure(index) for index in expr.indices))
        if isinstance(expr, t.Call):
            name = _op_name(expr)
            if name not in _SFU and name not in _CUDA_CALLS:
                return False
            if _CUDA_CALLS.get(name) == 'shfl' or name == 'tirx.if_then_else':
                return False
        elif type(expr).__name__ not in ('Add', 'Sub', 'Mul', 'Div', 'FloorDiv', 'FloorMod', 'Mod',
                'Min', 'Max', 'Cast', 'Select', 'EQ', 'NE', 'LT', 'LE', 'GT', 'GE', 'And', 'Or', 'Not'):
            return False
        return all(pure(child) for _, child in expression_children(expr))

    def zero(work, attribute):
        return replace(work, quantities=tuple(replace(q, formula=0) for q in work.quantities),
                       attributes=work.attributes + (attribute,))

    for group in sites.values():
        # No CSE across statements, mutations, lazy branches or thread domains.
        if any(s.guards or not pure(s.expression) for s in group):
            continue
        candidates = [s for s in group if s.kind != 'store' and
                      (w := facts.get(operation_identity(s))) is not None and w.family == 'scalar' and
                      any(q.metric == 'operation_count' for q in w.quantities)]
        buckets, canonical, unique = {}, {}, []
        for site in candidates:
            key = int(tvm.ir.structural_hash(site.expression))
            first = next((s for s in buckets.get(key, ()) if value_equal(s.expression, site.expression)), None)
            if first is None:
                buckets.setdefault(key, []).append(site)
                unique.append(site)
                first = site
            canonical[site.expression_path] = first
            if first is not site:
                identity = operation_identity(site)
                updates[identity] = zero(facts[identity], ('reuse_source', operation_identity(first)))
        uses = Counter()
        children = {}
        for site in unique:
            refs = [canonical[site.expression_path + (label,)] for label, _ in expression_children(site.expression)
                    if site.expression_path + (label,) in canonical]
            children[site.expression_path] = refs
            uses.update(operation_identity(s) for s in refs)
        fused = set()
        for site in unique:
            expr = site.expression
            if type(expr).__name__ not in ('Add', 'Sub') or not str(expr.dtype).startswith('float'):
                continue
            mul = next((s for s in children[site.expression_path] if isinstance(s.expression, t.Mul)
                        and str(s.expression.dtype) == str(expr.dtype) and uses[operation_identity(s)] == 1
                        and operation_identity(s) not in fused), None)
            if mul is None:
                continue
            identity, mid = operation_identity(site), operation_identity(mul)
            fused.add(mid)
            work = facts[identity]
            updates[identity] = replace(work, name='fma', quantities=tuple(
                replace(q, formula=2 * q.formula) if q.metric == 'flops' else q for q in work.quantities),
                attributes=work.attributes + (('cost_assumption', 'contract_single_use_multiply_add'),))
            updates[mid] = zero(facts[mid], ('fused_into', identity))
    return replace(workload, operations=tuple(updates.get(operation_identity(w), w) for w in workload.operations))
