"""Forward layout metadata from the existing compilation, before tile expansion.

Only exact Buffer objects can carry these facts to the planned structure. No
buffer-name matching, storage-alias inference or device-operation matching.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True, eq=False)
class SharedLayoutFact:
    buffer: object = field(compare=False, repr=False)
    layout: object = field(compare=False, repr=False)
    origin: str = 'LayoutInference'


def shared_layout_facts(module):
    from tilelang import tvm
    t = tvm.tirx
    buffers, maps = [], []

    def visit(node):
        if isinstance(node, t.SBlock):
            buffers.extend(node.alloc_buffers)
            layout_map = dict(node.annotations or {}).get('layout_map')
            if layout_map is not None:
                maps.extend(layout_map.items())
        if isinstance(node, (t.BufferLoad, t.BufferStore)):
            buffers.append(node.buffer)

    for function in module.functions.values():
        if isinstance(function, t.PrimFunc):
            tvm.tirx.stmt_functor.post_order_visit(function.body, visit)
    unique = []
    for buffer in buffers:
        if buffer.scope() in ('shared', 'shared.dyn') and not any(buffer.same_as(b) for b in unique):
            unique.append(buffer)
    result = []
    for handle, layout in maps:
        candidates = ([handle] if isinstance(handle, t.Buffer) else
                      [b for b in unique if b.data.same_as(handle)] if isinstance(handle, t.Var) else [])
        # A storage handle identifying several distinct views is ambiguous.
        if len(candidates) != 1 or candidates[0].scope() not in ('shared', 'shared.dyn'):
            continue
        buffer = candidates[0]
        if not any(buffer.same_as(f.buffer) and tvm.ir.structural_equal(layout, f.layout) for f in result):
            result.append(SharedLayoutFact(buffer, layout))
    return tuple(result)


def layout_fact_report(facts):
    return [dict(buffer=str(f.buffer.name), shape=[str(s) for s in f.buffer.shape],
                 dtype=str(f.buffer.dtype), layout=str(f.layout), origin=f.origin,
                 binding='exact_buffer_identity') for f in facts]
