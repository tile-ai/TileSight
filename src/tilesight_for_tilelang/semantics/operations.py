"""Central call vocabulary and arithmetic work rules for planned TIR."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..errors import Refusal
from .context import ExpressionContext as _Env
from .contracts import CallFacts, EffectRecord, InitialWrite


def _tvm():
    from tilelang import tvm
    return tvm


def _tirx():
    return _tvm().tirx


_DTYPES = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32", "float64": "fp64", "int8": "int8",
           "int32": "int32", "uint8": "uint8", "float8_e4m3": "fp8_e4m3", "float8_e4m3fn": "fp8_e4m3",
           "float8_e5m2": "fp8_e5m2", "int64": "int64"}

# Recognized effects. Recognition alone is not proof of official inference coverage.
_SYNC_CALLS = {
    "tirx.ptx_arrive_barrier_expect_tx",
    "tl.mbarrier_wait_parity", "tl.mbarrier_expect_tx", "tl.mbarrier_arrive", "tirx.ptx_arrive_barrier",
    "tl.ptx_arrive_barrier", "tl.named_barrier_arrive", "tl.named_barrier_sync", "tirx.tvm_storage_sync",
    "tl.wait_wgmma", "tl.warpgroup_fence_operand", "tl.set_max_nreg", "tl.no_set_max_nreg", "tl.fence_proxy_async",
    "tl.sync_threads", "tl.sync_thread_partial", "tl.barrier_wait", "tl.barrier_arrive", "tirx.ptx_commit_group",
    "tirx.ptx_wait_group", "tl.cp_async_wait", "tl.cp_async_commit", "tl.warpgroup_arrive", "tl.warpgroup_commit_batch",
    "tl.warpgroup_wait",
}
_REGION_CALLS = {"tl.tileop.region", "tl.region"}  # TileLang 0.1.12, 0.1.14
_ROLE_BARRIERS = {"tl.named_barrier_arrive", "tl.named_barrier_sync", "tirx.tvm_storage_sync"}
_SFU = {"tirx.exp2": "exp2", "tirx.exp": "exp", "tirx.log": "log", "tirx.log2": "log2", "tirx.sqrt": "sqrt",
        "tirx.rsqrt": "rsqrt", "tirx.tanh": "tanh", "tirx.sin": "sin", "tirx.cos": "cos", "tirx.tan": "tan",
        "tirx.erf": "erf", "tirx.sigmoid": "sigmoid", "tl.exp2": "exp2", "tirx.exp10": "exp10", "tirx.log10": "log10",
        "tirx.log1p": "log1p", "tirx.expm1": "expm1", "tirx.atan": "atan", "tirx.atan2": "atan2", "tirx.asin": "asin",
        "tirx.acos": "acos", "tirx.sinh": "sinh", "tirx.cosh": "cosh", "tirx.asinh": "asinh", "tirx.acosh": "acosh",
        "tirx.atanh": "atanh", "tirx.pow": "pow", "tl.__exp": "exp", "tl.__exp10": "exp10", "tl.__log": "log",
        "tl.__log2": "log2", "tl.__log10": "log10", "tl.__sin": "sin", "tl.__cos": "cos", "tl.__tan": "tan",
        "tl.rsqrt": "rsqrt"}
_CUDA_CALLS = {"tirx.fabs": "abs", "tirx.if_then_else": "select", "tirx.floor": "floor", "tirx.ceil": "ceil",
               "tirx.round": "round", "tirx.nearbyint": "round", "tirx.trunc": "trunc", "tirx.fmod": "fmod",
               "tirx.bitwise_and": "bitwise", "tirx.bitwise_or": "bitwise", "tirx.bitwise_xor": "bitwise",
               "tirx.bitwise_not": "bitwise", "tirx.shift_left": "shift", "tirx.shift_right": "shift",
               "tirx.isnan": "cmp", "tirx.isinf": "cmp", "tirx.isfinite": "cmp", "tirx.copysign": "copysign",
               "tirx.popcount": "popc", "tirx.clz": "clz", "tl.min_nan": "min", "tl.max_nan": "max",
               "tirx.reinterpret": "mov", "tl.shfl_up_sync": "shfl", "tl.shfl_down_sync": "shfl",
               "tl.shfl_xor_sync": "shfl", "tl.shfl_sync": "shfl", "tirx.tvm_warp_shuffle": "shfl",
               "tirx.tvm_warp_shuffle_up": "shfl", "tirx.tvm_warp_shuffle_down": "shfl",
               "tirx.tvm_warp_shuffle_xor": "shfl"}
_LEAF_CALLS = {"tl.infinity", "tirx.infinity"}

TILE_FAMILIES = {
    "tl.tileop.copy": ("copy", 2), "tl.tileop.tma_copy": ("copy", 2),
    "tl.tileop.async_copy": ("copy", 2), "tl.tileop.gemm": ("gemm", 10),
    "tl.tileop.wgmma_gemm": ("gemm", 10), "tl.tileop.gemm_py": ("gemm", 10),
    "tl.tileop.fill": ("fill", 2), "tl.tileop.reduce": ("reduce", 5),
}
REGISTER_CONTROL = {"tl.set_max_nreg", "tl.no_set_max_nreg"}
ASYNC_GROUP = {"tirx.ptx_commit_group", "tirx.ptx_wait_group", "tl.cp_async_wait", "tl.cp_async_commit",
               "tl.warpgroup_commit_batch", "tl.warpgroup_wait", "tl.wait_wgmma"}
FENCES = {"tl.warpgroup_fence_operand", "tl.fence_proxy_async", "tl.warpgroup_arrive"}
COLLECTIVES = {name for name, work in _CUDA_CALLS.items() if work == "shfl"}
ADDRESS_CALLS = _REGION_CALLS | {"tirx.address_of", "tirx.tvm_access_ptr"}


def pure_value_call(name):
    """Scalar value-only calls from the central vocabulary, not collectives."""
    return name in _SFU or name in _LEAF_CALLS or (name in _CUDA_CALLS and name not in COLLECTIVES)

# These schemas describe the actual 0.1.12 Python/C++ call contract, not
# Op.num_inputs (stale for copy and reduce). Unverified legacy spellings refuse.
EFFECT_ARITY = {
    "tirx.ptx_arrive_barrier_expect_tx": (2,),
    "tl.mbarrier_wait_parity": (2,), "tl.mbarrier_expect_tx": (2,),
    "tirx.ptx_arrive_barrier": (1,), "tl.named_barrier_arrive": (2,),
    "tirx.tvm_storage_sync": (1, 2, 3), "tirx.ptx_commit_group": (0,),
    "tirx.ptx_wait_group": (1,), "tl.warpgroup_arrive": (0,),
    "tl.warpgroup_commit_batch": (0,), "tl.warpgroup_wait": (1,), "tl.wait_wgmma": (1,),
    "tl.fence_proxy_async": (0,), "tl.no_set_max_nreg": (0,), "tl.set_max_nreg": (2,),
    "tl.warpgroup_fence_operand": (4,),
    **{n: (4,) for n in ("tl.shfl_sync", "tl.shfl_up_sync", "tl.shfl_down_sync", "tl.shfl_xor_sync")},
    **{n: (5,) for n in ("tirx.tvm_warp_shuffle", "tirx.tvm_warp_shuffle_up", "tirx.tvm_warp_shuffle_down")},
}


def capture_operand(value, env, address=False):
    """Capture lexical values while retaining active iteration coordinates."""
    t = _tirx()
    if address and isinstance(value, t.BufferLoad):
        predicate = getattr(value, "predicate", None)
        return t.BufferLoad(value.buffer, [env.subst(i, capture=True, symbolic=True) for i in value.indices],
                            predicate=env.subst(predicate, capture=True, symbolic=True) if predicate is not None else None)
    if address and isinstance(value, t.Call) and _op_name(value) in ADDRESS_CALLS:
        positions = {1} if _op_name(value) == "tirx.tvm_access_ptr" else {0}
        return t.Call(value.dtype, value.op,
                      [capture_operand(a, env, i in positions) for i, a in enumerate(value.args)],
                      annotations=getattr(value, "annotations", None))
    return env.subst(value, capture=True, symbolic=True) if isinstance(value, t.PrimExpr) else value


def call_facts(call, env):
    name = _op_name(call)
    family = TILE_FAMILIES.get(name, (None,))[0]
    address_positions = {"copy": {0, 1}, "gemm": {0, 1, 2, 16}, "fill": {0}, "reduce": {0, 1}}.get(family, set())
    return CallFacts(name, tuple(str(a) for a in call.args),
                     tuple(capture_operand(a, env, i in address_positions) for i, a in enumerate(call.args)),
                     tuple((str(k), capture_operand(v, env, str(k) == "barrier"))
                           for k, v in (getattr(call, "annotations", None) or {}).items()))


def capture_effect_operands(call, env):
    """One address/value capture convention for effect evidence and consumers."""
    name = _op_name(call)
    addresses = {0} if name in ("tl.mbarrier_wait_parity", "tl.mbarrier_expect_tx", "tirx.ptx_arrive_barrier") else (
        {1} if name == "tl.warpgroup_fence_operand" else set())
    return tuple(capture_operand(arg, env, i in addresses) for i, arg in enumerate(call.args))


def validate_schema(call, env):
    t = _tirx()
    name, args = _op_name(call), call.args

    def reject(message):
        raise Refusal("CALL_ARGUMENTS_UNSUPPORTED", "%s: %s" % (name, message))

    def integer(index):
        dtype = str(getattr(args[index], "dtype", ""))
        if not dtype.startswith(("int", "uint", "bool")) or "x" in dtype:
            reject("argument %d must be an integer scalar" % index)

    if name in _SYNC_CALLS or name in COLLECTIVES:
        arity = EFFECT_ARITY.get(name)
        if arity is None:
            reject("no verified call schema for this compiler spelling")
        if len(args) not in arity:
            reject("expected argument count %s, got %d" % (arity, len(args)))
        controls = tuple(range(len(args)))
        if name in COLLECTIVES:
            controls = (0, 2, 3) + ((4,) if len(args) == 5 else ())
        elif name in ("tl.mbarrier_wait_parity", "tl.mbarrier_expect_tx", "tirx.ptx_arrive_barrier",
                      "tirx.ptx_arrive_barrier_expect_tx"):
            if not isinstance(args[0], t.BufferLoad):
                reject("barrier operand must be a buffer load")
            controls = tuple(range(1, len(args)))
        elif name == "tirx.tvm_storage_sync":
            if not isinstance(args[0], t.StringImm) or str(args[0].value) not in ("shared", "shared.dyn"):
                reject("only shared-memory storage synchronization is supported")
            controls = tuple(range(1, len(args)))
        elif name == "tl.warpgroup_fence_operand":
            if not isinstance(args[0], t.StringImm) or str(getattr(args[1], "dtype", "")) != "handle":
                reject("fence requires dtype string and data pointer")
            controls = (2, 3)
        for index in controls:
            integer(index)
    elif name in TILE_FAMILIES:
        family = TILE_FAMILIES[name][0]
        arity = {"copy": 2, "gemm": 19, "fill": 2, "reduce": 5}[family]
        if len(args) != arity:
            reject("expected %d arguments, got %d; other variants require separate semantics" % (arity, len(args)))
        if family == "reduce":
            if not isinstance(args[2], t.StringImm):
                reject("reducer kind must be a string")
            integer(3)
            integer(4)
        elif family == "gemm":
            for index in (*range(3, 16), 17, 18):
                integer(index)
    elif name in _REGION_CALLS:
        if len(args) < 2 or not isinstance(args[0], t.BufferLoad) or len(args) != len(args[0].indices) + 2:
            reject("region needs BufferLoad, access mask and one extent per dimension")
        for index in range(1, len(args)):
            integer(index)
    elif name == "tirx.address_of":
        if len(args) != 1 or not isinstance(args[0], t.BufferLoad):
            reject("address_of needs one BufferLoad")
    elif name == "tirx.tvm_access_ptr":
        if len(args) != 5 or str(getattr(args[1], "dtype", "")) != "handle":
            reject("access_ptr needs dtype, data pointer, offset, extent and mask")
        for index in (2, 3, 4):
            integer(index)


def effect_category(name):
    if name in REGISTER_CONTROL:
        return "register_control"
    if name in ASYNC_GROUP:
        return "async_group"
    if name in FENCES:
        return "fence"
    if name in COLLECTIVES:
        return "warp_collective"
    if name in _SYNC_CALLS:
        return "barrier"
    return None


def validate_expression(expr, env, *, source=None, loops=(), loop_sources=(), threads=None, predicate=None,
                        statement_call=False):
    """Check reachable calls before simplification, independently of arithmetic pricing.

    Select is eager. if_then_else is conditional and may prune a proven inactive
    arm. Unknown expression classes are not priced here, but every nested call
    is still checked; the work/index interpreter retains its capability checks.
    """
    t = _tirx()
    effects = []

    def conjunction(parent, child):
        return "(%s) && (%s)" % (parent, child) if parent else str(child)

    def visit(node, top=False, guard=predicate):
        if isinstance(node, (bool, int, float, str, t.IntImm, t.FloatImm, t.StringImm, t.Var)) or node is None:
            return
        if isinstance(node, t.Call):
            name = _op_name(node)
            if name == "tirx.if_then_else":
                if len(node.args) != 3:
                    raise Refusal("CALL_ARGUMENTS_UNSUPPORTED", "%s needs three arguments" % name)
                visit(node.args[0], guard=guard)
                condition = env.subst(node.args[0])
                if isinstance(condition, t.IntImm):
                    visit(node.args[1] if int(condition) else node.args[2], guard=guard)
                else:
                    visit(node.args[1], guard=conjunction(guard, condition))
                    visit(node.args[2], guard=conjunction(guard, t.Not(condition)))
                return
            recognized = name in _SFU or name in _CUDA_CALLS or name in _LEAF_CALLS or name in ADDRESS_CALLS
            if name in TILE_FAMILIES or name in _SYNC_CALLS:
                if not (statement_call and top):
                    raise Refusal("EFFECT_POSITION_UNSUPPORTED", "%s is only supported as a statement" % name)
                recognized = True
            if not recognized:
                raise Refusal("CALL_EFFECT_UNSUPPORTED", "unknown call %s at %s" %
                              (name, source.node_id if source else "unattributed expression"))
            validate_schema(node, env)
            for arg in node.args:
                visit(arg, guard=guard)
            for value in (getattr(node, "annotations", None) or {}).values():
                if isinstance(value, t.PrimExpr):
                    visit(value, guard=guard)
            category = effect_category(name)
            if category:
                # Capture definition-time state without requiring runtime data to
                # be concrete. Opaque TIR operands retain object/storage identity.
                operands = capture_effect_operands(node, env)
                effects.append(EffectRecord(name, category, tuple(str(a) for a in node.args), source,
                                            tuple(loops), threads, guard, loop_sources=tuple(loop_sources),
                                            resolved_arguments=tuple(str(a) for a in operands), operands=operands,
                                            occurrence="statement_root" if statement_call and top else "expression"))
            return
        if isinstance(node, t.BufferLoad):
            for index in node.indices:
                visit(index, guard=guard)
            visit(getattr(node, "predicate", None), guard=guard)
            return
        if isinstance(node, t.Select):
            for child in (node.condition, node.true_value, node.false_value):
                visit(child, guard=guard)
            return
        if isinstance(node, t.Cast):
            visit(node.value, guard=guard)
            return
        if hasattr(node, "a"):
            visit(node.a, guard=guard)
            if hasattr(node, "b"):
                visit(node.b, guard=guard)
            return
        # Vector/address expression containers may not have scalar a/b fields.
        # Locate their direct call roots, then use the conditional-aware visitor.
        calls = []
        t.stmt_functor.post_order_visit(node, lambda child: calls.append(child) if isinstance(child, t.Call) else None)
        contained = set()
        for call in calls:
            for arg in call.args:
                t.stmt_functor.post_order_visit(arg, lambda child: contained.add(child) if isinstance(child, t.Call) else None)
        for call in calls:
            if call not in contained:
                visit(call, guard=guard)

    visit(expr, True)
    return tuple(effects)


def boolean_flag(value, env, what):
    if isinstance(value, (bool, int)):
        resolved = int(value)
    else:
        value = env.subst(value)
        if not isinstance(value, _tirx().IntImm):
            raise Refusal("OPERATION_FLAG_UNRESOLVED", "%s is not a resolved boolean: %s" % (what, value))
        resolved = int(value)
    if resolved not in (0, 1):
        raise Refusal("OPERATION_FLAG_UNRESOLVED", "%s is not a boolean: %s" % (what, resolved))
    return bool(resolved)


def gemm_clear(value, env, loop_site=None):
    """Return accumulation and an optional proved per-operation first-write fact."""
    t = _tirx()
    value = value if isinstance(value, (bool, int)) else env.subst(value)
    if isinstance(value, (bool, int, t.IntImm)):
        return not boolean_flag(value, env, "GEMM clear"), None
    if loop_site is not None and isinstance(value, t.EQ):
        tree, start = loop_site
        loop = tree.statement
        if loop.kind in (t.ForKind.SERIAL, t.ForKind.UNROLLED):
            for variable, constant in ((value.a, value.b), (value.b, value.a)):
                if isinstance(variable, t.Var) and variable.same_as(loop.loop_var) \
                        and isinstance(constant, t.IntImm) and int(constant) == start:
                    return True, InitialWrite(tree.source, str(value))
    raise Refusal("OPERATION_FLAG_UNRESOLVED", "GEMM clear is neither constant nor a proved first-iteration write: %s" % value)


def _dtype(dtype: Any) -> str:
    name = str(dtype)
    if name not in _DTYPES:
        raise Refusal("DTYPE_UNSUPPORTED", "dtype %s has no TileSight mapping" % name)
    return _DTYPES[name]


def _op_name(call: Any) -> str:
    op = call.op
    return str(getattr(op, "name", op))


def _elements(shape: Sequence[int]) -> int:
    result = 1
    for extent in shape:
        result *= int(extent)
    return result




def _count_ops(value: Any, env: _Env, *, evaluation=None) -> Tuple[Tuple[Tuple[str, float, str], ...], str]:
    """Per-element work of ``value``: unique sub-expressions, multiply-add fused.

    Index arithmetic inside buffer loads is address computation, not data work.
    Identical pure sub-expressions are counted once, as the compiler evaluates
    them once; a multiply whose only use is an add or subtract fuses into an FMA.
    """

    from .expression_identity import value_equal
    tirx = _tirx()
    tvm = _tvm()
    nodes: List[Tuple[Any, str, str, Tuple[int, ...]]] = []
    index: Dict[int, List[int]] = {}

    def visit(expr: Any) -> Optional[int]:
        if isinstance(expr, (tirx.IntImm, tirx.FloatImm, tirx.StringImm, tirx.Var, tirx.BufferLoad)):
            return None
        if evaluation is not None and evaluation.weight(expr) == 0:
            return None
        if isinstance(expr, tirx.Call) and _op_name(expr) in _LEAF_CALLS:
            return None
        key = int(tvm.ir.structural_hash(expr))
        for candidate in index.get(key, ()):
            if value_equal(nodes[candidate][0], expr):
                return candidate
        if isinstance(expr, tirx.Cast):
            cls, engine, children = "convert", "cuda", [expr.value]
        elif isinstance(expr, (tirx.Add, tirx.Sub, tirx.Mul, tirx.Div, tirx.Min, tirx.Max, tirx.FloorDiv,
                               tirx.FloorMod, tirx.Mod)):
            cls = {tirx.Add: "add", tirx.Sub: "sub", tirx.Mul: "mul", tirx.Div: "div", tirx.Min: "min",
                   tirx.Max: "max", tirx.FloorDiv: "div", tirx.FloorMod: "mod", tirx.Mod: "mod"}[type(expr)]
            engine, children = "cuda", [expr.a, expr.b]
        elif isinstance(expr, (tirx.LT, tirx.LE, tirx.GT, tirx.GE, tirx.EQ, tirx.NE)):
            cls, engine, children = "cmp", "cuda", [expr.a, expr.b]
        elif isinstance(expr, (tirx.And, tirx.Or)):
            cls, engine, children = "logic", "cuda", [expr.a, expr.b]
        elif isinstance(expr, tirx.Not):
            cls, engine, children = "logic", "cuda", [expr.a]
        elif isinstance(expr, tirx.Select):
            cls, engine, children = "select", "cuda", [expr.condition, expr.true_value, expr.false_value]
        elif isinstance(expr, tirx.Call):
            name = _op_name(expr)
            if name in _SFU:
                cls, engine = _SFU[name], "sfu"
            elif name in _CUDA_CALLS:
                cls, engine = _CUDA_CALLS[name], "cuda"
            else:
                raise Refusal("MATH_CALL_UNSUPPORTED", "no work class for %s" % name)
            children = list(expr.args)
        else:
            raise Refusal("EXPRESSION_UNSUPPORTED", "no work class for %s" % type(expr).__name__)
        if evaluation is not None:
            children = evaluation.reachable_children(expr, children)
        child_ids = tuple(c for c in (visit(child) for child in children) if c is not None)
        nodes.append((expr, cls, engine, child_ids))
        index.setdefault(key, []).append(len(nodes) - 1)
        return len(nodes) - 1

    visit(env.subst(value, preserve_evaluation=evaluation is not None))
    weights = [evaluation.weight(expr) if evaluation is not None else 1.0 for expr, _c, _e, _k in nodes]
    uses: Dict[int, int] = {}
    for _expr, _cls, _engine, children in nodes:
        for child in children:
            uses[child] = uses.get(child, 0) + 1
    fused = set()
    counts: Dict[Tuple[str, str], float] = {}
    for number, (_expr, cls, engine, children) in enumerate(nodes):
        if cls in ("add", "sub"):
            muls = [c for c in children if nodes[c][1] == "mul" and uses.get(c) == 1 and c not in fused
                    and weights[c] == weights[number]]
            if muls:
                fused.add(muls[0])
                cls = "fma"
        counts[(cls, engine)] = counts.get((cls, engine), 0.0) + weights[number]
    if fused:
        counts[("mul", "cuda")] -= sum(weights[c] for c in fused)
    float_dtypes = [str(e.dtype) for e, _c, _g, _k in nodes if str(e.dtype).startswith(("float", "bfloat"))]
    compute = _dtype(max(set(float_dtypes), key=float_dtypes.count)) if float_dtypes else "fp32"
    ops = tuple((cls, count, engine) for (cls, engine), count in sorted(counts.items()) if count > 0)
    return ops, compute

