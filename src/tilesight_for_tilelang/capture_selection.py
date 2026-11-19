"""Explicit device-kernel selection at the lowering boundary, before S1.

Match sequential planned launches to final host launches, never module map order
or a kernel-name heuristic. Keep the enclosing declarations and source operands.
"""
from .errors import Refusal


def select_planned_kernel(prim, artifact, symbol, kernels):
    from tilelang import tvm
    t = tvm.tirx
    names = [str(f.attrs.get('global_symbol', gv.name_hint)) for gv, f in kernels]
    if not isinstance(symbol, str) or symbol not in names:
        raise Refusal('DEVICE_KERNEL_NOT_FOUND', 'requested device kernel %r; available: %s' % (symbol, names))
    host = getattr(artifact, 'host_mod', None)
    order = []
    if host is not None:
        def visit(expr):
            if isinstance(expr, t.Call) and str(getattr(expr.op, 'name', '')) in ('tirx.tvm_call_packed', 'tir.tvm_call_packed') and expr.args:
                name = str(getattr(expr.args[0], 'value', ''))
                if name in names:
                    order.append(name)
        for func in host.functions.values():
            t.stmt_functor.post_order_visit(func.body, visit)
    if len(order) != len(names) or len(set(order)) != len(names):
        raise Refusal('KERNEL_SELECTION_MAPPING_UNRESOLVED', 'expected one sequential host launch per device kernel')
    roots = []
    def collect(node):
        if isinstance(node, t.AttrStmt) and node.attr_key == 'thread_extent':
            roots.append(node)
            return node  # Do not collect nested block/thread dimensions.
        if isinstance(node, (t.For, t.IfThenElse)):
            # Conditional/repeated host launches need a separate contract.
            raise Refusal('KERNEL_SELECTION_MAPPING_UNRESOLVED', 'planned launch is inside host control flow')
        return None
    t.stmt_functor.ir_transform(prim.body, collect, None)
    if len(roots) != len(order):
        raise Refusal('KERNEL_SELECTION_MAPPING_UNRESOLVED', 'planned and final launch counts differ')
    index = order.index(symbol)
    selected = roots[index]
    final = next(f for gv, f in kernels if str(f.attrs.get('global_symbol', gv.name_hint)) == symbol)
    extents = {}
    def extent(node):
        if isinstance(node, t.AttrStmt) and node.attr_key == 'thread_extent':
            extents[str(node.node.thread_tag)] = node.value
    t.stmt_functor.post_order_visit(selected, extent)
    analyzer = tvm.arith.Analyzer()
    for tag, value in dict(final.attrs['thread_extent']).items():
        if str(tag) not in extents or not analyzer.can_prove_equal(extents[str(tag)], value):
            raise Refusal('KERNEL_SELECTION_MAPPING_UNRESOLVED', 'selected planned/final launch extent differs: ' + str(tag))
    def prune(node):
        if isinstance(node, t.AttrStmt) and node.attr_key == 'thread_extent':
            return node if node.same_as(selected) else t.Evaluate(0)
        return None
    body = t.stmt_functor.ir_transform(prim.body, prune, None)
    receipt = dict(scope='selected_device_kernel', selected_symbol=symbol,
                   planned_launch_index=index, launch_symbols=order,
                   omitted_symbols=[name for name in order if name != symbol],
                   intermediate_inputs='treated_as_inputs_without_executing_omitted_kernels')
    return prim.with_body(body), receipt


def device_source(source, symbol):
    """Mechanism detection must not inherit instructions from sibling kernels."""
    import re
    match = re.search(r'\bvoid\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?' + re.escape(symbol) + r'\s*\([^;]*?\)\s*\{', source, re.S)
    if not match:
        raise Refusal('KERNEL_SELECTION_SOURCE_UNRESOLVED', 'device function body not found: ' + symbol)
    start = match.end() - 1
    depth = 0
    for pos in range(start, len(source)):
        if source[pos] == '{':
            depth += 1
        elif source[pos] == '}':
            depth -= 1
            if depth == 0:
                return source[match.start():pos + 1]
    raise Refusal('KERNEL_SELECTION_SOURCE_UNRESOLVED', 'unterminated device function body: ' + symbol)
