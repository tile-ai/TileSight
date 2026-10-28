"""Detach capture-owned launch facts before program composition."""
from .model_facts import Launch
from .value_binding import number


def project_launch(device, input_bindings=None):
    from tilelang import tvm
    supplied = {name: value for name, value in (input_bindings or {}).items() if type(value) is int}
    symbols = {}
    for extent in device.grid:
        if type(extent) is int:
            continue
        def visit(node):
            if isinstance(node, tvm.tirx.Var) and str(node.dtype).startswith(('int', 'uint')):
                symbols.setdefault(str(node.name), set()).add(node)
        tvm.tirx.stmt_functor.post_order_visit(extent, visit)
    bindings = {next(iter(variables)): supplied[name] for name, variables in symbols.items()
                if name in supplied and len(variables) == 1}
    grid = tuple((axis, number(extent, bindings)) for axis, extent in zip(
        ('blockIdx.x', 'blockIdx.y', 'blockIdx.z'), device.grid))
    issues = tuple((axis, 'launch_extent_unresolved') for axis, n in grid if type(n) is not int or n <= 0)
    return Launch('main', grid, device.thread_count, device.dynamic_shared_bytes), issues
