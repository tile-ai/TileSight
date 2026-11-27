"""Compiler-owned parallel read schedules, captured in the same lowering.

These are optional cost facts, not dependencies. Buffer identity is the only
cross-checkpoint key. S5 must still prove correspondence to its selected access.
"""
from dataclasses import dataclass


@dataclass(frozen=True, eq=False)
class SharedReadLayout:
    buffer: object
    indices: tuple
    axes: tuple
    thread: object
    slot: object
    physical_indices: tuple
    physical_shape: tuple
    origin: str = 'LayoutInference'


def shared_read_layouts(module):
    from tilelang import tvm
    t = tvm.tirx
    result = []

    def visit(n, schedule=None, axes=(), layouts=()):
        if isinstance(n, t.For):
            fragment = n.annotations.get('parallel_loop_layout')
            if fragment is not None:
                schedule, axes = fragment, ()
            if schedule is not None and n.kind == t.ForKind.PARALLEL:
                axes += ((n.loop_var, n.min, n.extent),)
            visit(n.body, schedule, axes, layouts)
        elif isinstance(n, t.SeqStmt):
            for child in n.seq:
                visit(child, schedule, axes, layouts)
        elif isinstance(n, t.IfThenElse):
            visit(n.then_case, schedule, axes, layouts)
            if n.else_case is not None:
                visit(n.else_case, schedule, axes, layouts)
        elif isinstance(n, t.SBlockRealize):
            visit(n.block, schedule, axes, layouts)
        elif isinstance(n, t.SBlock):
            local = tuple(dict(n.annotations or {}).get('layout_map', {}).items())
            visit(n.body, schedule, axes, layouts + local)
        elif hasattr(n, 'body'):
            visit(n.body, schedule, axes, layouts)
        elif isinstance(n, t.BufferStore) and schedule is not None:
            def load(e):
                if not isinstance(e, t.BufferLoad) or not e.buffer.scope().startswith('shared'):
                    return
                matches = [v for k, v in layouts if
                    (isinstance(k, t.Buffer) and k.same_as(e.buffer)) or
                    (isinstance(k, t.Var) and k.same_as(e.buffer.data))]
                if len(matches) > 1:
                    return
                variables = [v for v, _, _ in axes]
                if len(variables) != len(schedule.get_input_shape()) or int(schedule.replicate_size) != 1:
                    return
                threads = schedule.map_forward_thread(variables)
                slots = schedule.map_forward_index(variables)
                if len(threads) != 1 or len(slots) != 1:
                    return
                physical = (tuple(matches[0].map_forward_index(list(e.indices))) if matches
                            else tuple(e.indices))
                shape = tuple(matches[0].get_output_shape()) if matches else tuple(e.buffer.shape)
                # Freeze the forward expressions now. Reconstructing Fragment
                # helper variables after JSON transport is not an identity map.
                result.append(SharedReadLayout(e.buffer, tuple(e.indices), axes,
                    threads[0] + schedule.thread_range.min, slots[0], physical, shape))
            t.stmt_functor.post_order_visit(n.value, load)

    for f in module.functions.values():
        if isinstance(f, t.PrimFunc):
            visit(f.body)
    return tuple(result)
