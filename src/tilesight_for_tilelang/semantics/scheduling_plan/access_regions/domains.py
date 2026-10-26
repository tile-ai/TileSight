"""Read coordinate domains from P1 target ancestry and instance ownership."""
from .footprints import CoordinateDomain
from ..pipeline_participants import integer


def element_ancestry(plan):
    result = {}
    def visit(node, axes=(), complete=True):
        if node.kind in ('deferred_region', 'excluded'):
            return
        if node.kind == 'pipeline_loop' and node.node_id != plan.scope_id:
            return
        complete = complete and node.kind not in ('guarded_group', 'participant_group')
        if node.kind == 'element_domain' and node.original.loop is not None:
            axes = (*axes, node.original.loop)
        for identity in node.operations:
            result[identity] = (axes, complete)
        for _, child in node.children:
            visit(child, axes, complete)
    visit(plan.node)
    return result


def instance_domains(item, index, ancestry, participants, *, unguarded):
    from tilelang import tvm
    t = tvm.tirx
    symbols = {s.variable: s.symbol_id for s in index.symbols}
    exact = {b.variable: t.IntImm(str(b.variable.dtype), b.actual_value)
             for b in item.instance.bindings if b.actual_value is not None}
    # An independent analyzer cannot prove a header constant using a branch's
    # narrowed variable range. Only actual P1 instance values are substituted.
    analyzer = tvm.arith.Analyzer()
    def bound(field):
        value = field.value
        return integer(analyzer.simplify(t.stmt_functor.substitute(value, exact))) if isinstance(value, t.PrimExpr) else integer(value)
    elements, complete = ancestry.get(item.endpoint_id, ((), False))
    domains = []
    for axis in elements:
        symbol = symbols.get(axis.variable)
        if symbol is None:
            continue
        lo, size = bound(axis.minimum), bound(axis.extent)
        hi = lo + size if lo is not None and size is not None and size >= 0 else None
        domains.append(CoordinateDomain(symbol, 'element', lo, hi, axis.source.node_id, complete and unguarded))
    physical = {a.physical_tag: a for a in item.operation.context.context.axes if a.execution == 'thread'}
    for n, tag in enumerate(participants.frame):
        axis = physical.get(tag)
        if axis is None or axis.variable not in symbols:
            continue
        lo, hi = participants.box.bounds[n] if participants.box is not None else (None, None)
        domains.append(CoordinateDomain(symbols[axis.variable], 'thread', lo, hi, axis.source.node_id, False))
    return tuple(domains)
