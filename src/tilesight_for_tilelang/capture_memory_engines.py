"""Read-engine facts from actual tile lowering, keyed by native storage identity.

The parallel async preference is not proof: injection can decline a copy.
Only a storage whose every explicit read is a cp.async source is classified.
Unknown pointer escapes decline the optional cost fact.
"""
from dataclasses import dataclass


@dataclass(frozen=True, eq=False)
class GlobalReadEngine:
    storage: object
    engine: str = 'cp_async'
    origin: str = 'LowerTileOp'


def global_read_engines(module):
    from tilelang import tvm
    t = tvm.tirx
    def key(obj):
        native = getattr(obj, 'id_', None)
        return int(native) if native is not None else int(obj.handle.value)
    loads, async_loads, escaped = [], set(), set()

    def inspect(node):
        if isinstance(node, t.BufferLoad) and node.buffer.scope() == 'global':
            loads.append(node)
        if not isinstance(node, t.Call):
            return
        name = str(getattr(node.op, 'name', '')).rsplit('.', 1)[-1]
        if name == 'ptx_cp_async' and len(node.args) >= 3:
            pointer = node.args[1]
            if (isinstance(pointer, t.Call) and
                    str(getattr(pointer.op, 'name', '')).rsplit('.', 1)[-1] == 'access_ptr' and
                    len(pointer.args) == 3 and isinstance(pointer.args[0], t.BufferLoad) and
                    isinstance(pointer.args[2], t.IntImm) and int(pointer.args[2]) == 1):
                async_loads.add(key(pointer.args[0]))
        # Buffer data passed to an opaque pointer consumer cannot be classified
        # by the BufferLoad inventory. This also rejects old-style access_ptr
        # representations until their read masks are explicitly decoded.
        for arg in node.args:
            if isinstance(arg, t.Var) and str(arg.dtype) == 'handle':
                escaped.add(key(arg))

    for f in module.functions.values():
        if isinstance(f, t.PrimFunc):
            t.stmt_functor.post_order_visit(f.body, inspect)
    by_storage = {}
    for load in loads:
        by_storage.setdefault(key(load.buffer.data), []).append(load)
    return tuple(GlobalReadEngine(reads[0].buffer.data) for storage, reads in by_storage.items()
        if storage not in escaped and all(key(read) in async_loads for read in reads))
