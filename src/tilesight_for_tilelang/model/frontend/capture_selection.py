"""Position-based middle scope and optional host/device association, no cost."""
from dataclasses import dataclass
from collections.abc import Mapping, Sequence

from tilesight_for_tilelang.contracts import canonical_json
from .occurrence import OccurrenceIndex


def _inside(path, parent):
    return path == parent or path.startswith(parent + ".stmt[")


def _has_effectful_references(index, path):
    """Check expression uses, not nested executable statement positions."""
    from tilelang import tvm
    objects = {record.path: record.node for record in index.records}
    seen = set()
    pending = list(index.references[path])
    while pending:
        reference = pending.pop()
        if reference in seen:
            continue
        seen.add(reference)
        if isinstance(objects[reference], (tvm.tirx.Call, tvm.tirx.BufferLoad)):
            return True
        pending.extend(index.references[reference])
    return False


def _outer_block_has_effectful_metadata(block):
    """Access-region declarations are not executed host loads.

    Keep all other metadata in a same-kind probe. Original body/init statements
    remain checked at their original positions by ``middle_launch_path``.
    Do not subtract expression identities: a load shared with a real allocation
    or binding must still be rejected at that use.
    """
    from tilelang import tvm
    probe = tvm.tirx.SBlock(
        block.iter_vars, [], [], block.name_hint, tvm.tirx.Evaluate(0),
        init=None, alloc_buffers=block.alloc_buffers,
        match_buffers=block.match_buffers, annotations=block.annotations,
    )
    index = OccurrenceIndex(probe)
    index.require_bounded_expression_uses()
    if _has_effectful_references(index, "body"):
        return True
    # The fixed TVM statement visitor deliberately skips annotations. Check
    # explicit expression values in their containers, not opaque layout objects.
    def annotation_has_effect(value):
        if isinstance(value, tvm.ir.PrimExpr):
            expressions = OccurrenceIndex(tvm.tirx.Evaluate(value))
            expressions.require_bounded_expression_uses()
            return _has_effectful_references(expressions, "body")
        if isinstance(value, Mapping):
            return any(annotation_has_effect(item) for item in value.values())
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return any(annotation_has_effect(item) for item in value)
        return False
    return annotation_has_effect(block.annotations)


def middle_launch_path(prim):
    from tilelang import tvm
    from .capture import CaptureError
    index = OccurrenceIndex(prim.body)
    index.require_bounded_expression_uses()
    markers = {"target", "thread_extent", "pipeline_exec_scope", "device_scope"}
    roots = []
    for path, node in index.statements.items():
        if isinstance(node, tvm.tirx.AttrStmt) and str(node.attr_key) in markers:
            if not any(_inside(path, root) for root in roots):
                roots.append(path)
    if len(roots) != 1:
        raise CaptureError("MIDDLE_LAUNCH_SCOPE_UNSUPPORTED", f"expected one middle device region, found {len(roots)}: {roots}")
    root = roots[0]
    wrappers = {"SBlockRealize", "SBlock", "SeqStmt", "AttrStmt", "DeclBuffer", "AllocBuffer",
                "Allocate", "LetStmt", "Bind", "AssertStmt"}
    for path, node in index.statements.items():
        if _inside(path, root):
            continue
        kind = type(node).__name__
        if kind in {"For", "While", "IfThenElse"} and _inside(root, path):
            raise CaptureError("MIDDLE_LAUNCH_CONTROL_UNSUPPORTED", f"{kind} controls launch at {path}")
        if kind in wrappers:
            effectful = (_outer_block_has_effectful_metadata(node)
                         if isinstance(node, tvm.tirx.SBlock)
                         else _has_effectful_references(index, path))
            if effectful:
                raise CaptureError("MIDDLE_OUTSIDE_EXECUTION_UNSUPPORTED", f"call/load in outer {kind} at {path}")
            continue
        if isinstance(node, tvm.tirx.Evaluate) and isinstance(node.value, tvm.tirx.IntImm) and node.value.value == 0:
            continue
        raise CaptureError("MIDDLE_OUTSIDE_EXECUTION_UNSUPPORTED", f"{kind} outside middle launch at {path}")
    return root


def calls_by_position(prim):
    """Do not deduplicate a Call shared by two executing statement positions."""
    from tilelang import tvm
    index = OccurrenceIndex(prim.body)
    index.require_bounded_expression_uses()
    objects = {record.path: record.node for record in index.records}
    def visit(path, slots):
        node = objects[path]
        if isinstance(node, tvm.tirx.Call):
            yield slots, node
        for slot, child in enumerate(index.references[path]):
            yield from visit(child, (*slots, slot))
    for statement in index.statements:
        for slots, call in visit(statement, ()):
            yield statement, slots, call


@dataclass(frozen=True)
class DeviceSelection:
    host_global: str
    device_global: str
    symbol: str
    statement_path: str
    expression_slots: tuple[int, ...]


def optional_device_selection(host, device):
    from tilelang import tvm
    from .capture import CaptureError, plain_text
    inventory = {"host_functions": len(host.functions), "device_functions": len(device.functions)}
    def unavailable(code, reason):
        return None, canonical_json({"reason_code": code, "reason": reason, **inventory})
    if len(host.functions) != 1 or len(device.functions) != 1:
        return unavailable("DEVICE_KERNEL_AMBIGUOUS", "unique host/device association is not proved")
    host_key, host_func = next(iter(host.functions.items()))
    device_key, device_func = next(iter(device.functions.items()))
    if not isinstance(host_func, tvm.tirx.PrimFunc) or not isinstance(device_func, tvm.tirx.PrimFunc):
        return unavailable("DEVICE_KERNEL_FORM_UNSUPPORTED", "non-PrimFunc host/device definition")
    attrs = device_func.attrs or {}
    symbol = plain_text(attrs.get("global_symbol", ""))
    if not symbol or int(attrs.get("calling_conv", -1)) != 2:
        return unavailable("DEVICE_KERNEL_METADATA_UNSUPPORTED", "device symbol/calling convention not established")
    launches = []
    # Fixed compiler host helpers initialize the device/descriptor; they do not
    # launch this or another kernel. Unknown packed/external calls are not guessed.
    setup_calls = {"__tvm_set_device", "__tvm_tensormap_create_tiled", "__tvm_tensormap_create_im2col"}
    abi_intrinsics = {"tvm_struct_get", "handle_add_byte_offset", "isnullptr", "if_then_else", "ret", "tvm_stack_alloca"}
    for statement, slots, call in calls_by_position(host_func):
        name = getattr(call.op, "name", "").split(".")[-1]
        if (name == "tvm_call_packed" and call.args
                and isinstance(call.args[0], tvm.tirx.StringImm) and call.args[0].value == symbol):
            launches.append((statement, slots, call))
        elif name == "tvm_call_packed" and call.args and isinstance(call.args[0], tvm.tirx.StringImm) and call.args[0].value in setup_calls:
            continue
        elif name not in abi_intrinsics:
            return unavailable("HOST_CALL_FORM_UNSUPPORTED", f"unproved host helper/launch call at {statement}: {name}")
    if len(launches) != 1:
        return unavailable("DEVICE_LAUNCH_AMBIGUOUS", f"expected one exact-symbol launch position, found {len(launches)}")
    statement, slots, launch = launches[0]
    host_index = OccurrenceIndex(host_func.body)
    ordered_statements = list(host_index.statements)
    launch_order = ordered_statements.index(statement)
    for path, _, call in calls_by_position(host_func):
        if getattr(call.op, "name", "").split(".")[-1] == "ret" and ordered_statements.index(path) < launch_order:
            return unavailable("HOST_LAUNCH_CONTROL_UNSUPPORTED", "host return can precede the selected launch")
    for path, node in host_index.statements.items():
        if _inside(statement, path) and type(node).__name__ in {"For", "While", "IfThenElse"}:
            return unavailable("HOST_LAUNCH_CONTROL_UNSUPPORTED", f"{type(node).__name__} controls launch at {path}")
    launch_stmt = host_index.statements[statement]
    if not isinstance(launch_stmt, tvm.tirx.Evaluate) or not launch_stmt.value.same_as(launch):
        return unavailable("HOST_LAUNCH_FORM_UNSUPPORTED", "launch must be a direct Evaluate, not a nested expression")
    tags = tuple(map(plain_text, attrs.get("tirx.kernel_launch_params", ())))
    if not tags:
        return unavailable("DEVICE_LAUNCH_METADATA_UNSUPPORTED", "missing launch ABI tags")
    if len(set(tags)) != len(tags) or len(launches[0][2].args) != 1 + len(device_func.params) + len(tags):
        raise CaptureError("DEVICE_LAUNCH_ABI_CONFLICT", "packed argument count or launch tags conflict")
    statement, slots, _ = launches[0]
    selection = DeviceSelection(plain_text(host_key.name_hint), plain_text(device_key.name_hint), symbol, statement, slots)
    return selection, canonical_json({"reason_code": "DEVICE_ASSOCIATION_PROVED", "reason": "one exact host/device launch position", **inventory})


def selected_function(module, name):
    return module[module.get_global_var(name)]


def selected_launch(host, selection):
    prim = selected_function(host, selection.host_global)
    for statement, slots, call in calls_by_position(prim):
        if statement == selection.statement_path and slots == selection.expression_slots:
            return call
    from .capture import CaptureError
    raise CaptureError("CAPTURE_OBJECT_MISMATCH", "saved host launch position no longer exists")
