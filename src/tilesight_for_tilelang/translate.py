"""Planned TileLang IR -> TileSight ``KernelBuilder`` program.

Translation only: every number written here is read from the IR, the bindings
or the device facts. Work is described (copies, GEMMs, element-wise operation
counts, reductions); pricing, cache traffic, residency and scheduling are left
to TileSight. Structures outside the supported contract are refused with a code
instead of being approximated.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .capture import Capture
from .errors import Refusal

# --------------------------------------------------------------------------- TVM access

def _tvm():
    from tilelang import tvm
    return tvm


def _tirx():
    return _tvm().tirx


_DTYPES = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32", "float64": "fp64", "int8": "int8",
           "int32": "int32", "uint8": "uint8", "float8_e4m3": "fp8_e4m3", "float8_e4m3fn": "fp8_e4m3",
           "float8_e5m2": "fp8_e5m2", "int64": "int64"}

# Calls that order or fence execution; the builder derives the same ordering from buffer use.
_SYNC_CALLS = {
    "tl.mbarrier_wait_parity", "tl.mbarrier_expect_tx", "tl.mbarrier_arrive", "tirx.ptx_arrive_barrier",
    "tl.ptx_arrive_barrier", "tl.named_barrier_arrive", "tl.named_barrier_sync", "tirx.tvm_storage_sync",
    "tl.wait_wgmma", "tl.warpgroup_fence_operand", "tl.set_max_nreg", "tl.no_set_max_nreg", "tl.fence_proxy_async",
    "tl.sync_threads", "tl.sync_thread_partial", "tl.barrier_wait", "tl.barrier_arrive", "tirx.ptx_commit_group",
    "tirx.ptx_wait_group", "tl.cp_async_wait", "tl.cp_async_commit", "tl.warpgroup_arrive", "tl.warpgroup_commit_batch",
    "tl.warpgroup_wait",
}
_SFU = {"tirx.exp2": "exp2", "tirx.exp": "exp", "tirx.log": "log", "tirx.log2": "log2", "tirx.sqrt": "sqrt",
        "tirx.rsqrt": "rsqrt", "tirx.tanh": "tanh", "tirx.sin": "sin", "tirx.cos": "cos", "tirx.erf": "erf",
        "tirx.sigmoid": "sigmoid", "tl.exp2": "exp2", "tirx.exp10": "exp10", "tirx.log10": "log10"}
_CUDA_CALLS = {"tirx.fabs": "abs", "tirx.if_then_else": "select", "tirx.floor": "floor", "tirx.ceil": "ceil",
               "tirx.round": "round", "tirx.trunc": "trunc", "tirx.fmod": "fmod"}
_LEAF_CALLS = {"tl.infinity", "tirx.infinity"}


def _dtype(dtype: Any) -> str:
    name = str(dtype)
    if name not in _DTYPES:
        raise Refusal("DTYPE_UNSUPPORTED", "dtype %s has no TileSight mapping" % name)
    return _DTYPES[name]


def _op_name(call: Any) -> str:
    op = call.op
    return str(getattr(op, "name", op))


# --------------------------------------------------------------------------- neutral program

@dataclass
class Tensor:
    name: str
    shape: Tuple[int, ...]
    dtype: str
    squeeze: Tuple[int, ...] = ()   # source dims of extent 1 dropped from the declaration


@dataclass
class Buf:
    name: str
    storage: str                    # smem | register
    shape: Tuple[int, ...]          # logical shape (ring dimension removed, unit dims dropped)
    dtype: str
    slots: Optional[int] = None     # ring depth when the IR indexes a leading stage dimension
    carried: bool = False


@dataclass
class Slice:
    """A global tensor access in builder terms: one item per declared tensor dimension."""

    tensor: str
    items: Tuple[Any, ...]          # ("tile", axis) | ("pick", (axes...)) | ("full",)


@dataclass
class Op:
    kind: str                       # load | store | move | gemm | elementwise | reduce
    name: str
    actor: Optional[str] = None
    src: Any = None                 # buffer name or Slice
    dst: Any = None
    engine: Optional[str] = None
    inputs: Tuple[str, ...] = ()
    output: Optional[str] = None
    ops: Tuple[Tuple[str, float, str], ...] = ()
    compute_dtype: str = "fp32"
    axis: int = 0
    reducer: str = "sum"
    accumulate: bool = False        # reads its own output (gemm without clear, reduce without clear)
    transpose_b: bool = False


@dataclass
class LoopN:
    name: str
    trips: int
    stages: Optional[int]
    body: List[Any] = field(default_factory=list)
    prologue: List[Any] = field(default_factory=list)
    epilogue: List[Any] = field(default_factory=list)


@dataclass
class Program:
    grid: "OrderedDict[str, int]"
    threads: int
    tensors: Dict[str, Tensor]
    buffers: Dict[str, Buf]
    items: List[Any]
    actors: Tuple[str, ...]
    warp_specialized: bool
    notes: List[str] = field(default_factory=list)
    bindings: Tuple[Tuple[str, int], ...] = ()


# --------------------------------------------------------------------------- expressions

class _Env:
    """Substitutions for shape variables, let-bound names, loop counters and grid splits."""

    def __init__(self, bindings: Mapping[Any, int]) -> None:
        tvm = _tvm()
        self.analyzer = tvm.arith.Analyzer()
        self.vmap: Dict[Any, Any] = {var: tvm.tirx.IntImm("int32", value) for var, value in bindings.items()}
        self.loads: Dict[Any, Any] = {}   # local.var buffer data var -> expression of its current value

    def subst(self, expr: Any) -> Any:
        tirx = _tirx()

        def post(node):
            if isinstance(node, tirx.BufferLoad) and node.buffer.data in self.loads:
                return self.loads[node.buffer.data]
            return None

        for _ in range(8):  # let chains and loop counters may refer to each other
            new = expr
            if self.loads:
                new = tirx.stmt_functor.ir_transform(tirx.Evaluate(new), None, post, ["tirx.BufferLoad"]).value
            if self.vmap:
                new = tirx.stmt_functor.substitute(new, self.vmap)
            if new.same_as(expr):
                break
            expr = new
        return self.analyzer.simplify(expr)

    def const(self, expr: Any, what: str) -> int:
        tirx = _tirx()
        value = self.subst(expr) if not isinstance(expr, int) else expr
        if isinstance(value, int):
            return value
        if isinstance(value, tirx.IntImm):
            return int(value.value)
        raise Refusal("UNBOUND_SYMBOL", "%s is not constant: %s (bind the symbols it uses)" % (what, value))


def _affine(expr: Any, variables: Sequence[Any]) -> Optional[Tuple[Dict[Any, int], int]]:
    """``expr`` as sum(coeff * var) + const over ``variables``; None if not affine."""

    tirx = _tirx()
    if isinstance(expr, tirx.IntImm):
        return {}, int(expr.value)
    if isinstance(expr, tirx.Var):
        for var in variables:
            if var.same_as(expr):
                return {var: 1}, 0
        return None
    if isinstance(expr, (tirx.Add, tirx.Sub)):
        left, right = _affine(expr.a, variables), _affine(expr.b, variables)
        if left is None or right is None:
            return None
        sign = 1 if isinstance(expr, tirx.Add) else -1
        terms = dict(left[0])
        for var, coeff in right[0].items():
            terms[var] = terms.get(var, 0) + sign * coeff
        return {v: c for v, c in terms.items() if c}, left[1] + sign * right[1]
    if isinstance(expr, tirx.Mul):
        for a, b in ((expr.a, expr.b), (expr.b, expr.a)):
            if isinstance(b, tirx.IntImm):
                inner = _affine(a, variables)
                if inner is None:
                    return None
                k = int(b.value)
                return {v: c * k for v, c in inner[0].items()}, inner[1] * k
        return None
    return None


# --------------------------------------------------------------------------- operation counting

def _count_ops(value: Any, env: _Env) -> Tuple[Tuple[Tuple[str, float, str], ...], str]:
    """Per-element work of ``value``: unique sub-expressions, multiply-add fused.

    Index arithmetic inside buffer loads is address computation, not data work,
    and is skipped. Identical pure sub-expressions are counted once, as the
    compiler evaluates them once.
    """

    tirx = _tirx()
    tvm = _tvm()
    nodes: List[Tuple[Any, str, str, Tuple[int, ...]]] = []   # (expr, class, engine, child ids)
    index: Dict[int, List[int]] = {}

    def key(expr: Any) -> int:
        return int(tvm.ir.structural_hash(expr))

    def visit(expr: Any) -> Optional[int]:
        if isinstance(expr, (tirx.IntImm, tirx.FloatImm, tirx.StringImm, tirx.Var, tirx.BufferLoad)):
            return None
        if isinstance(expr, tirx.Call) and _op_name(expr) in _LEAF_CALLS:
            return None
        h = key(expr)
        for candidate in index.get(h, ()):
            if tvm.ir.structural_equal(nodes[candidate][0], expr):
                return candidate
        children: List[Any] = []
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
        child_ids = tuple(c for c in (visit(child) for child in children) if c is not None)
        nodes.append((expr, cls, engine, child_ids))
        index.setdefault(h, []).append(len(nodes) - 1)
        return len(nodes) - 1

    visit(env.subst(value))
    uses: Dict[int, int] = {}
    for _expr, _cls, _engine, children in nodes:
        for child in children:
            uses[child] = uses.get(child, 0) + 1
    fused = set()
    counts: Dict[Tuple[str, str], float] = {}
    for position, (_expr, cls, engine, children) in enumerate(nodes):
        if cls in ("add", "sub"):
            muls = [c for c in children if nodes[c][1] == "mul" and uses.get(c) == 1 and c not in fused]
            if muls:
                fused.add(muls[0])
                cls = "fma"
        counts[(cls, engine)] = counts.get((cls, engine), 0.0) + 1.0
    for position in fused:
        counts[("mul", "cuda")] -= 1.0
    float_dtypes = [str(e.dtype) for e, cls, _eng, _c in nodes if str(e.dtype).startswith(("float", "bfloat"))]
    compute = _dtype(max(set(float_dtypes), key=float_dtypes.count)) if float_dtypes else "fp32"
    ops = tuple((cls, count, engine) for (cls, engine), count in sorted(counts.items()) if count > 0)
    return ops, compute


# --------------------------------------------------------------------------- walker

@dataclass
class _Region:
    buffer: Any
    mins: Tuple[Any, ...]
    extents: Tuple[int, ...]


class _Walker:
    def __init__(self, func: Any, capture: Capture, bindings: Mapping[str, int]) -> None:
        tirx = _tirx()
        self.func = func
        self.capture = capture
        self.tirx = tirx
        free = self._free_vars(func)
        unbound = sorted(name for name in free if name not in bindings)
        if unbound:
            raise Refusal("UNBOUND_SYMBOL", "bind the shape symbols %s" % ", ".join(unbound))
        self.env = _Env({var: int(bindings[var.name]) for var in free.values()})
        self.bindings = tuple(sorted((name, int(bindings[name])) for name in free))
        self.grid: List[Tuple[Any, str, int]] = []      # (var, axis name, extent) in blockIdx x, y, z order
        self.splits: Dict[str, Tuple[str, str, int]] = {}  # grid axis -> (hi axis, lo axis, factor)
        self.thread_var: Any = None
        self.thread_extent: Optional[int] = None
        self.buffers: Dict[Any, Any] = {}               # data var -> tirx.Buffer
        self.tensors: Dict[str, Tensor] = {}
        self.bufs: Dict[str, Buf] = {}
        self.loop_vars: Dict[Any, str] = {}
        self.ws = False
        self.notes: List[str] = []
        self.counter = 0
        self._grid_tags: Dict[Any, str] = {}
        self._initial: Dict[Any, Any] = {}
        for param in func.params:
            buffer = func.buffer_map.get(param)
            if buffer is not None:
                self._tensor(buffer)

    # -- discovery -------------------------------------------------------------

    def _free_vars(self, func: Any) -> Dict[str, Any]:
        tirx = self.tirx
        found: Dict[str, Any] = {}
        for buffer in func.buffer_map.values():
            for dim in list(buffer.shape) + list(buffer.strides):
                def visit(node):
                    if isinstance(node, tirx.Var) and str(node.dtype).startswith("int"):
                        found.setdefault(node.name, node)
                tirx.stmt_functor.post_order_visit(tirx.Evaluate(dim) if not isinstance(dim, int) else tirx.Evaluate(0), visit)
        return found

    def _tensor(self, buffer: Any) -> Tensor:
        name = buffer.name
        if name not in self.tensors:
            shape = tuple(self.env.const(dim, "shape of %s" % name) for dim in buffer.shape)
            squeeze = tuple(d for d, extent in enumerate(shape) if extent == 1 and len(shape) > 1)
            kept = tuple(extent for d, extent in enumerate(shape) if d not in squeeze)
            self.tensors[name] = Tensor(name, kept, _dtype(buffer.dtype), squeeze)
            self.buffers[buffer.data] = buffer
        return self.tensors[name]

    def _scope(self, buffer: Any) -> str:
        return str(buffer.scope()) if hasattr(buffer, "scope") else "global"

    def _register(self, buffer: Any) -> None:
        self.buffers[buffer.data] = buffer

    def _buf(self, buffer: Any, slots: Optional[int] = None) -> Buf:
        """Logical on-chip buffer for ``buffer`` (ring dimension removed when ``slots`` is given)."""

        scope = self._scope(buffer)
        storage = "smem" if scope.startswith("shared") else "register"
        shape = tuple(self.env.const(dim, "shape of %s" % buffer.name) for dim in buffer.shape)
        if slots:
            shape = shape[1:]
        shape = tuple(extent for extent in shape if extent != 1) or (1,)
        name = buffer.name
        existing = self.bufs.get(name)
        if existing is not None:
            if existing.shape != shape or (slots or None) != existing.slots:
                raise Refusal("BUFFER_VIEW_CONFLICT", "buffer %s is used both as %r/%s and %r/%s"
                              % (name, existing.shape, existing.slots, shape, slots))
            return existing
        record = Buf(name, storage, shape, _dtype(buffer.dtype), slots or None)
        self.bufs[name] = record
        return record

    def _unique(self, base: str) -> str:
        self.counter += 1
        return "%s_%d" % (base, self.counter)

    # -- regions ------------------------------------------------------------------

    def _region(self, expr: Any) -> _Region:
        tirx = self.tirx
        if isinstance(expr, tirx.Call) and _op_name(expr) == "tl.tileop.region":
            load = expr.args[0]
            extents = tuple(self.env.const(e, "region extent") for e in expr.args[2:])
            return _Region(load.buffer, tuple(load.indices), extents)
        if isinstance(expr, tirx.BufferLoad):
            return _Region(expr.buffer, tuple(expr.indices), tuple(1 for _ in expr.indices))
        raise Refusal("REGION_UNSUPPORTED", "operand %s is not a buffer region" % type(expr).__name__)

    def _axis_vars(self) -> List[Any]:
        return [var for var, _name, _extent in self.grid] + list(self.loop_vars)

    def _axis_name(self, var: Any) -> str:
        for gvar, name, _extent in self.grid:
            if gvar.same_as(var):
                return name
        for lvar, name in self.loop_vars.items():
            if lvar.same_as(var):
                return name
        raise Refusal("INDEX_UNSUPPORTED", "index variable %s is neither a grid nor a loop axis" % var)

    def _grid_entry(self, var: Any) -> Optional[Tuple[Any, str, int]]:
        for entry in self.grid:
            if entry[0].same_as(var):
                return entry
        return None

    def _pick(self, index: Any, what: str) -> Tuple[str, ...]:
        """Axes a single-element index varies with; ``by // 4`` splits grid axis ``by``."""

        tirx = self.tirx
        index = self.env.subst(index)
        if isinstance(index, (tirx.FloorDiv, tirx.FloorMod)) and isinstance(index.b, tirx.IntImm) \
                and isinstance(index.a, tirx.Var) and self._grid_entry(index.a) is not None:
            var, name, extent = self._grid_entry(index.a)
            factor = int(index.b.value)
            if extent % factor:
                raise Refusal("INDEX_UNSUPPORTED", "%s: %s does not divide grid axis %s" % (what, factor, name))
            hi, lo = self._split(name, factor)
            return (hi,) if isinstance(index, tirx.FloorDiv) else (lo,)
        terms = _affine(index, self._axis_vars())
        if terms is None or terms[1] != 0 or not terms[0]:
            raise Refusal("INDEX_UNSUPPORTED", "%s: index %s is not an axis pick" % (what, index))
        axes: List[str] = []
        for var in terms[0]:
            name = self._axis_name(var)
            axes.extend(self.splits_of(name))
        return tuple(axes)

    def _split(self, name: str, factor: int) -> Tuple[str, str]:
        existing = self.splits.get(name)
        if existing is not None:
            if existing[2] != factor:
                raise Refusal("INDEX_UNSUPPORTED", "grid axis %s is split by %d and %d" % (name, existing[2], factor))
            return existing[0], existing[1]
        hi, lo = "%s_div%d" % (name, factor), "%s_mod%d" % (name, factor)
        self.splits[name] = (hi, lo, factor)
        return hi, lo

    def splits_of(self, name: str) -> Tuple[str, ...]:
        split = self.splits.get(name)
        return (split[0], split[1]) if split else (name,)

    def _slice(self, region: _Region, tile_shape: Tuple[int, ...], what: str) -> Slice:
        """Map a global region to tiled / picked / full tensor dimensions."""

        tensor = self._tensor(region.buffer)
        items: List[Any] = []
        tiled: List[int] = []
        for dim, (start, extent) in enumerate(zip(region.mins, region.extents)):
            if dim in tensor.squeeze:
                if extent != 1 or self.env.const(start, "index") != 0:
                    raise Refusal("INDEX_UNSUPPORTED", "%s: unit dimension %d of %s is not at 0" % (what, dim, tensor.name))
                continue
            full = self.env.const(region.buffer.shape[dim], "shape")
            start = self.env.subst(start)
            if extent == full and isinstance(start, self.tirx.IntImm) and int(start.value) == 0:
                items.append(("full",))
                tiled.append(extent)
                continue
            if extent == 1:
                items.append(("pick", self._pick(start, what)))
                continue
            terms = _affine(start, self._axis_vars())
            if terms is None or terms[1] != 0 or len(terms[0]) != 1:
                raise Refusal("INDEX_UNSUPPORTED", "%s: %s[dim %d] starts at %s, not a whole tile" % (what, tensor.name, dim, start))
            (var, coeff), = terms[0].items()
            if coeff != extent:
                raise Refusal("INDEX_UNSUPPORTED", "%s: %s[dim %d] steps %d with tile %d" % (what, tensor.name, dim, coeff, extent))
            items.append(("tile", self._axis_name(var)))
            tiled.append(extent)
        if tuple(tiled) != tuple(e for e in tile_shape):
            if tuple(e for e in tiled if e != 1) != tuple(e for e in tile_shape if e != 1):
                raise Refusal("INDEX_UNSUPPORTED", "%s: global tile %r does not match buffer %r" % (what, tuple(tiled), tile_shape))
        return Slice(tensor.name, tuple(items))

    # -- statements -----------------------------------------------------------------

    def walk(self) -> List[Tuple[Optional[Tuple[int, int]], Any]]:
        out: List[Tuple[Optional[Tuple[int, int]], Any]] = []
        self._stmt(self.func.body, None, out)
        return out

    def _thread_interval(self, cond: Any) -> Optional[Tuple[int, int]]:
        """[lo, hi) of threadIdx.x selected by ``cond``; None if ``cond`` is not a pure thread predicate."""

        tirx = self.tirx
        if self.thread_var is None:
            return None
        lo, hi = 0, self.thread_extent

        def bound(expr: Any) -> Optional[Tuple[int, int]]:
            if isinstance(expr, tirx.And):
                a, b = bound(expr.a), bound(expr.b)
                if a is None or b is None:
                    return None
                return max(a[0], b[0]), min(a[1], b[1])
            if isinstance(expr, (tirx.LT, tirx.LE, tirx.GE, tirx.GT)):
                a, b = expr.a, expr.b
                if isinstance(a, tirx.Var) and a.same_as(self.thread_var) and isinstance(b, tirx.IntImm):
                    v = int(b.value)
                    return {tirx.LT: (lo, v), tirx.LE: (lo, v + 1), tirx.GE: (v, hi), tirx.GT: (v + 1, hi)}[type(expr)]
                if isinstance(b, tirx.Var) and b.same_as(self.thread_var) and isinstance(a, tirx.IntImm):
                    v = int(a.value)
                    return {tirx.LT: (v + 1, hi), tirx.LE: (v, hi), tirx.GE: (lo, v + 1), tirx.GT: (lo, v)}[type(expr)]
            return None

        return bound(cond)

    def _stmt(self, stmt: Any, actor: Optional[Tuple[int, int]], out: List[Any]) -> None:
        tirx = self.tirx
        if isinstance(stmt, tirx.SeqStmt):
            for child in stmt.seq:
                self._stmt(child, actor, out)
        elif isinstance(stmt, tirx.SBlockRealize):
            self._stmt(stmt.block, actor, out)
        elif isinstance(stmt, tirx.SBlock):
            for buffer in stmt.alloc_buffers:
                self._register(buffer)
            self._stmt(stmt.body, actor, out)
        elif hasattr(tirx, "AllocBuffer") and isinstance(stmt, tirx.AllocBuffer):
            self._register(stmt.buffer)
            if getattr(stmt, "body", None) is not None:
                self._stmt(stmt.body, actor, out)
        elif isinstance(stmt, tirx.DeclBuffer):
            self._register(stmt.buffer)
            if getattr(stmt, "body", None) is not None:
                self._stmt(stmt.body, actor, out)
        elif isinstance(stmt, tirx.AttrStmt):
            self._attr(stmt, actor, out)
        elif isinstance(stmt, tirx.For):
            self._for(stmt, actor, out)
        elif isinstance(stmt, tirx.IfThenElse):
            self._if(stmt, actor, out)
        elif type(stmt).__name__ in ("LetStmt", "Bind", "Let"):
            self.env.vmap[stmt.var] = stmt.value
            if getattr(stmt, "body", None) is not None:
                self._stmt(stmt.body, actor, out)
        elif isinstance(stmt, tirx.Evaluate):
            self._evaluate(stmt.value, actor, out)
        elif isinstance(stmt, tirx.BufferStore):
            self._store(stmt, actor, out)
        elif isinstance(stmt, tirx.AssertStmt):
            if getattr(stmt, "body", None) is not None:
                self._stmt(stmt.body, actor, out)
        else:
            raise Refusal("STATEMENT_UNSUPPORTED", "no translation for %s" % type(stmt).__name__)

    def _bind_launch(self, tag: str, var: Any, extent: Any) -> None:
        if tag.startswith("blockIdx"):
            value = self.env.const(extent, "grid extent %s" % tag)
            name = var.name
            if any(n == name for _v, n, _e in self.grid):
                name = "%s_%s" % (name, tag[-1])
            self.grid.append((var, name, value))
        elif tag == "threadIdx.x":
            self.thread_var = var
            self.thread_extent = self.env.const(extent, "thread extent")

    def _attr(self, stmt: Any, actor: Any, out: List[Any]) -> None:
        key = str(stmt.attr_key)
        if key == "thread_extent":
            iv = stmt.node
            tag = str(iv.thread_tag)
            self._bind_launch(tag, iv.var, stmt.value)
            self._grid_tags[iv.var] = tag
        elif key == "kWarpSpecializationScope":
            self.ws = True
        self._stmt(stmt.body, actor, out)

    def _for(self, loop: Any, actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        kind = loop.kind
        if kind == tirx.ForKind.THREAD_BINDING:
            tag = str(loop.thread_binding.thread_tag)
            self._bind_launch(tag, loop.loop_var, loop.extent)
            self._grid_tags[loop.loop_var] = tag
            self._stmt(loop.body, actor, out)
            return
        if kind == tirx.ForKind.PARALLEL:
            self._parallel(loop, actor, out)
            return
        extent = self.env.const(loop.extent, "loop extent of %s" % loop.loop_var.name)
        start = self.env.const(loop.min, "loop start of %s" % loop.loop_var.name)
        if self._slot_select(loop, actor, out):
            return
        if self._pointwise(loop.body):
            self._parallel(loop, actor, out)
            return
        annotations = {str(k): v for k, v in (loop.annotations or {}).items()}
        stages = annotations.get("tl_pipelined_num_stages")
        name = loop.loop_var.name
        if name in self.loop_vars.values():
            name = "%s_%d" % (name, self.counter + 1)
        self.loop_vars[loop.loop_var] = name
        counters = self._counters(loop, start)
        node = LoopN(name, extent, int(stages) if stages is not None else None)
        body: List[Any] = []
        self._stmt(loop.body, actor, body)
        for var in counters:
            self.env.loads.pop(var, None)
        node.body = [item for _a, item in body]
        if any(a != actor for a, _item in body):
            raise Refusal("THREAD_PARTITION_UNSUPPORTED", "loop %s contains a role branch" % name)
        out.append((actor, node))

    def _counters(self, loop: Any, start: int) -> List[Any]:
        """``x[0] = x[0] + 1`` at the end of the body: x equals init + (iteration index) inside the loop."""

        tirx = self.tirx
        stmts = list(loop.body.seq) if isinstance(loop.body, tirx.SeqStmt) else [loop.body]
        found = []
        for stmt in stmts:
            if isinstance(stmt, tirx.BufferStore) and self._scope(stmt.buffer) == "local.var":
                value = stmt.value
                if isinstance(value, tirx.Add) and isinstance(value.a, tirx.BufferLoad) \
                        and value.a.buffer.same_as(stmt.buffer) and isinstance(value.b, tirx.IntImm) and int(value.b.value) == 1:
                    init = self._initial.get(stmt.buffer.data)
                    if init is None:
                        raise Refusal("COUNTER_UNSUPPORTED", "counter %s has no known initial value" % stmt.buffer.name)
                    self.env.loads[stmt.buffer.data] = init + (loop.loop_var - start)
                    found.append(stmt.buffer.data)
        return found

    def _slot_select(self, loop: Any, actor: Any, out: List[Any]) -> bool:
        """``for s in range(S): if stage == s: X`` executes X once with ``s := stage``."""

        tirx = self.tirx
        body = list(loop.body.seq) if isinstance(loop.body, tirx.SeqStmt) else [loop.body]
        var = loop.loop_var
        guarded = []
        for stmt in body:
            if not isinstance(stmt, tirx.IfThenElse) or stmt.else_case is not None:
                return False
            cond = stmt.condition
            if not isinstance(cond, tirx.EQ):
                return False
            if isinstance(cond.b, tirx.Var) and cond.b.same_as(var):
                selector = cond.a
            elif isinstance(cond.a, tirx.Var) and cond.a.same_as(var):
                selector = cond.b
            else:
                return False
            guarded.append((selector, stmt.then_case))
        if not guarded:
            return False
        self.env.vmap[var] = guarded[0][0]
        for _selector, stmt in guarded:
            self._stmt(stmt, actor, out)
        del self.env.vmap[var]
        return True

    def _if(self, stmt: Any, actor: Any, out: List[Any]) -> None:
        interval = self._thread_interval(stmt.condition)
        if interval is not None:
            self.ws = True
            self._stmt(stmt.then_case, interval, out)
            if stmt.else_case is not None:
                lo, hi = interval
                rest = (hi, self.thread_extent) if lo == 0 else ((0, lo) if hi == self.thread_extent else None)
                if rest is None:
                    raise Refusal("THREAD_PARTITION_UNSUPPORTED", "else branch of a two-sided thread range")
                self._stmt(stmt.else_case, rest, out)
            return
        cond = self.env.subst(stmt.condition)
        if isinstance(cond, self.tirx.IntImm):
            branch = stmt.then_case if int(cond.value) else stmt.else_case
            if branch is not None:
                self._stmt(branch, actor, out)
            return
        raise Refusal("BRANCH_UNSUPPORTED", "condition %s is neither a thread range nor constant" % cond)

    # -- operations ----------------------------------------------------------------

    def _evaluate(self, call: Any, actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        if not isinstance(call, tirx.Call):
            return
        name = _op_name(call)
        if name in _SYNC_CALLS:
            return
        if name in ("tl.tileop.copy", "tl.tileop.tma_copy", "tl.tileop.async_copy"):
            self._copy(call, name, actor, out)
        elif name in ("tl.tileop.gemm", "tl.tileop.wgmma_gemm", "tl.tileop.gemm_py"):
            self._gemm(call, actor, out)
        elif name == "tl.tileop.fill":
            region = self._region(call.args[0])
            buf = self._on_chip(region, "fill")
            out.append((actor, Op("elementwise", self._unique("fill_" + buf.name), output=buf.name,
                                  ops=(("fill", 1.0, "cuda"),), compute_dtype=buf.dtype if buf.dtype.startswith(("fp", "bf")) else "fp32")))
        elif name == "tl.tileop.reduce":
            src, dst = self._region(call.args[0]), self._region(call.args[1])
            kind, dim, clear = str(call.args[2].value), int(call.args[3]), bool(call.args[4])
            a, b = self._on_chip(src, "reduce input"), self._on_chip(dst, "reduce output")
            axis = self._logical_axis(src, dim)
            reducer_op = {"sum": "add", "max": "max", "min": "min", "abssum": "add", "absmax": "max"}.get(kind)
            if reducer_op is None:
                raise Refusal("REDUCE_UNSUPPORTED", "reducer %s" % kind)
            out.append((actor, Op("reduce", self._unique("reduce_%s_%s" % (kind, b.name)), inputs=(a.name,), output=b.name,
                                  axis=axis, reducer=kind if kind in ("sum", "max", "min") else "sum",
                                  ops=((reducer_op, 1.0, "cuda"),), accumulate=not clear)))
        else:
            raise Refusal("OPERATION_UNSUPPORTED", "no translation for call %s" % name)

    def _logical_axis(self, region: _Region, dim: int) -> int:
        shape = [self.env.const(d, "shape") for d in region.buffer.shape]
        kept = [d for d, extent in enumerate(shape) if extent != 1]
        if dim not in kept:
            raise Refusal("REDUCE_UNSUPPORTED", "reduction over a unit dimension")
        return kept.index(dim)

    def _ring_slots(self, region: _Region) -> Optional[int]:
        """Slots if the region's leading index selects a ring slot by ``(loop + c) % S``."""

        tirx = self.tirx
        buffer = region.buffer
        if len(buffer.shape) < 2 or region.extents[0] != 1:
            return None
        slots = self.env.const(buffer.shape[0], "shape")
        if slots < 2:
            return None
        index = self.env.subst(region.mins[0])
        if isinstance(index, tirx.FloorMod) and isinstance(index.b, tirx.IntImm) and int(index.b.value) == slots:
            terms = _affine(index.a, list(self.loop_vars))
            if terms is not None and len(terms[0]) == 1 and list(terms[0].values())[0] == 1:
                if terms[1] % slots:
                    raise Refusal("RING_OFFSET_UNSUPPORTED", "%s slot index %s reads another iteration" % (buffer.name, index))
                return slots
        if isinstance(index, tirx.IntImm):
            raise Refusal("STAGE_VIEW_UNSUPPORTED", "%s is indexed by the constant stage %s" % (buffer.name, index))
        return None

    def _on_chip(self, region: _Region, what: str) -> Buf:
        scope = self._scope(region.buffer)
        if scope.startswith("shared") or scope.startswith("local"):
            slots = self._ring_slots(region) if scope.startswith("shared") else None
            return self._buf(region.buffer, slots)
        raise Refusal("OPERAND_UNSUPPORTED", "%s operand %s is in %s" % (what, region.buffer.name, scope))

    def _copy(self, call: Any, name: str, actor: Any, out: List[Any]) -> None:
        src, dst = self._region(call.args[0]), self._region(call.args[1])
        src_global = self._scope(src.buffer) == "global"
        dst_global = self._scope(dst.buffer) == "global"
        engine = "tma" if name == "tl.tileop.tma_copy" else ("cp_async" if name == "tl.tileop.async_copy" else None)
        if src_global and not dst_global:
            buf = self._on_chip(dst, "copy destination")
            sl = self._slice(src, buf.shape, "copy %s -> %s" % (src.buffer.name, buf.name))
            out.append((actor, Op("load", self._unique("load_" + src.buffer.name), src=sl, dst=buf.name, engine=engine)))
        elif dst_global and not src_global:
            buf = self._on_chip(src, "copy source")
            sl = self._slice(dst, buf.shape, "copy %s -> %s" % (buf.name, dst.buffer.name))
            out.append((actor, Op("store", self._unique("store_" + dst.buffer.name), src=buf.name, dst=sl, engine=engine)))
        elif not src_global and not dst_global:
            a, b = self._on_chip(src, "copy source"), self._on_chip(dst, "copy destination")
            out.append((actor, Op("move", self._unique("copy_%s_%s" % (a.name, b.name)), src=a.name, dst=b.name, engine=engine)))
        else:
            raise Refusal("OPERATION_UNSUPPORTED", "global-to-global copy")

    def _gemm(self, call: Any, actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        a, b, c = (self._region(call.args[i]) for i in range(3))
        trans_a, trans_b = bool(call.args[3]), bool(call.args[4])
        if trans_a:
            raise Refusal("GEMM_LAYOUT_UNSUPPORTED", "transposed A operand")
        clear = call.args[9]
        if isinstance(clear, (bool, int)):
            accumulate = not bool(clear)
        else:
            clear = self.env.subst(clear)
            # a constant clear overwrites; a condition such as ``k == 0`` clears only the first iteration
            accumulate = not (isinstance(clear, tirx.IntImm) and int(clear.value))
        ba, bb, bc = self._on_chip(a, "gemm A"), self._on_chip(b, "gemm B"), self._on_chip(c, "gemm C")
        out.append((actor, Op("gemm", self._unique("gemm_%s_%s" % (ba.name, bb.name)), inputs=(ba.name, bb.name),
                              output=bc.name, accumulate=accumulate, transpose_b=trans_b)))

    def _store(self, stmt: Any, actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        if self._scope(stmt.buffer) == "local.var":
            value = stmt.value
            increment = isinstance(value, tirx.Add) and isinstance(value.a, tirx.BufferLoad) and value.a.buffer.same_as(stmt.buffer)
            if not increment:
                self._initial[stmt.buffer.data] = self.env.subst(value)
            return
        raise Refusal("STATEMENT_UNSUPPORTED", "scalar store to %s outside a parallel loop" % stmt.buffer.name)

    def _pointwise(self, stmt: Any) -> bool:
        """A loop body made only of parallel loops and element stores (no tile operations)."""

        tirx = self.tirx
        if isinstance(stmt, tirx.For):
            return stmt.kind in (tirx.ForKind.PARALLEL, tirx.ForKind.SERIAL) and self._pointwise(stmt.body) \
                and self._has_parallel(stmt)
        if isinstance(stmt, tirx.SeqStmt):
            return all(isinstance(s, tirx.BufferStore) for s in stmt.seq)
        return isinstance(stmt, tirx.BufferStore)

    def _has_parallel(self, stmt: Any) -> bool:
        tirx = self.tirx
        while isinstance(stmt, tirx.For):
            if stmt.kind == tirx.ForKind.PARALLEL:
                return True
            stmt = stmt.body
        return False

    def _parallel(self, loop: Any, actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        nest = [loop]
        body = loop.body
        while isinstance(body, tirx.For) and body.kind in (tirx.ForKind.PARALLEL, tirx.ForKind.SERIAL):
            nest.append(body)
            body = body.body
        extents = [self.env.const(item.extent, "parallel extent") for item in nest]
        elements = _elements(extents)
        stores = list(body.seq) if isinstance(body, tirx.SeqStmt) else [body]
        for store in stores:
            if not isinstance(store, tirx.BufferStore):
                raise Refusal("PARALLEL_UNSUPPORTED", "parallel body contains %s" % type(store).__name__)
            self._elementwise(store, [n.loop_var for n in nest], extents, actor, out)

    def _elementwise(self, store: Any, pvars: List[Any], extents: List[int], actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        elements = _elements(extents)
        inputs: "OrderedDict[str, Any]" = OrderedDict()

        def collect(node):
            if isinstance(node, tirx.BufferLoad):
                inputs.setdefault(node.buffer.name, node)
        tirx.stmt_functor.post_order_visit(tirx.Evaluate(store.value), collect)
        ops, compute = _count_ops(store.value, self.env)
        if not ops:
            ops = (("mov", 1.0, "cuda"),)
        reads: List[str] = []
        for name, load in inputs.items():
            if self._scope(load.buffer) == "global":
                raise Refusal("PARALLEL_UNSUPPORTED", "element-wise read of global %s" % name)
            if self._scope(load.buffer) == "local.var":
                continue
            reads.append(self._buf(load.buffer).name)
        if self._scope(store.buffer) == "global":
            hidden = self._hidden(store, extents)
            out.append((actor, Op("elementwise", self._unique("ew_" + hidden.name), inputs=tuple(reads), output=hidden.name,
                                  ops=ops, compute_dtype=compute)))
            sl = self._pointwise_slice(store, pvars)
            out.append((actor, Op("store", self._unique("store_" + store.buffer.name), src=hidden.name, dst=sl, engine="ldst")))
            return
        target = self._buf(store.buffer)
        if _elements(target.shape) != elements:
            raise Refusal("PARALLEL_UNSUPPORTED", "parallel loop of %d elements writes %s%r" % (elements, target.name, target.shape))
        out.append((actor, Op("elementwise", self._unique("ew_" + target.name), inputs=tuple(reads), output=target.name,
                              ops=ops, compute_dtype=compute)))

    def _hidden(self, store: Any, extents: List[int]) -> Buf:
        name = "%s__reg" % store.buffer.name
        record = Buf(name, "register", tuple(e for e in extents if e != 1) or (1,), _dtype(store.buffer.dtype))
        self.bufs.setdefault(name, record)
        return self.bufs[name]

    def _pointwise_slice(self, store: Any, pvars: List[Any]) -> Slice:
        tensor = self._tensor(store.buffer)
        items: List[Any] = []
        for dim, index in enumerate(store.indices):
            if dim in tensor.squeeze:
                continue
            index = self.env.subst(index)
            terms = _affine(index, self._axis_vars() + pvars)
            if terms is None or terms[1] != 0:
                raise Refusal("INDEX_UNSUPPORTED", "store index %s is not a tile of %s" % (index, tensor.name))
            axis_terms = {v: c for v, c in terms[0].items() if not any(v.same_as(p) for p in pvars)}
            par_terms = {v: c for v, c in terms[0].items() if any(v.same_as(p) for p in pvars)}
            if len(axis_terms) != 1 or len(par_terms) != 1 or list(par_terms.values())[0] != 1:
                raise Refusal("INDEX_UNSUPPORTED", "store index %s is not axis*tile + lane" % index)
            (var, _coeff), = axis_terms.items()
            items.append(("tile", self._axis_name(var)))
        return Slice(tensor.name, tuple(items))


def _elements(shape: Sequence[int]) -> int:
    result = 1
    for extent in shape:
        result *= extent
    return result


# --------------------------------------------------------------------------- structuring

def _actor_names(items: List[Tuple[Optional[Tuple[int, int]], Any]]) -> Dict[Tuple[int, int], str]:
    intervals: List[Tuple[int, int]] = []
    for actor, _item in items:
        if actor is not None and actor not in intervals:
            intervals.append(actor)
    names: Dict[Tuple[int, int], str] = {}
    consumers = 0
    for interval in sorted(intervals):
        ops = [item for actor, item in items if actor == interval]
        flat: List[Op] = []
        for item in ops:
            flat.extend(item.body if isinstance(item, LoopN) else [item])
        if flat and all(op.kind == "load" for op in flat if isinstance(op, Op)):
            names[interval] = "producer" if "producer" not in names.values() else "producer%d" % len(names)
        else:
            names[interval] = "consumer" if consumers == 0 else "consumer%d" % consumers
            consumers += 1
    return names


def _tag(item: Any, actor: Optional[str]) -> Any:
    if isinstance(item, Op):
        return replace(item, actor=actor) if actor is not None else item
    for attr in ("body", "prologue", "epilogue"):
        setattr(item, attr, [_tag(x, actor) for x in getattr(item, attr)])
    return item


def _structure(walked: List[Tuple[Optional[Tuple[int, int]], Any]], walker: _Walker) -> Tuple[List[Any], Tuple[str, ...]]:
    """Merge the per-role streams of a warp-specialized kernel into one statement tree."""

    actors = {actor for actor, _ in walked if actor is not None}
    if not actors:
        return [item for _a, item in walked], ()
    names = _actor_names(walked)
    shared = [item for actor, item in walked if actor is None]
    if any(isinstance(item, Op) for item in shared):
        raise Refusal("THREAD_PARTITION_UNSUPPORTED", "work outside every role of a warp-specialized kernel")
    streams: Dict[str, List[Any]] = OrderedDict()
    for actor, item in walked:
        if actor is not None:
            streams.setdefault(names[actor], []).append(_tag(item, names[actor]))
    loops = {name: [x for x in items if isinstance(x, LoopN)] for name, items in streams.items()}
    if any(len(v) > 1 for v in loops.values()):
        raise Refusal("WS_LOOP_STRUCTURE_UNSUPPORTED", "a role runs more than one loop: %s"
                      % {k: [l.name for l in v] for k, v in loops.items() if len(v) > 1})
    with_loop = [name for name, v in loops.items() if v]
    if not with_loop:
        return [x for items in streams.values() for x in items], tuple(streams)
    trips = {loops[name][0].trips for name in with_loop}
    if len(trips) != 1:
        raise Refusal("WS_LOOP_STRUCTURE_UNSUPPORTED", "role loops have different trip counts %s" % sorted(trips))
    first = loops[with_loop[0]][0]
    merged = LoopN(first.name, first.trips, None)
    for name, items in streams.items():
        position = next((i for i, x in enumerate(items) if isinstance(x, LoopN)), None)
        if position is None:
            merged.prologue.extend(items)
            continue
        loop = items[position]
        if loop.stages is not None:
            merged.stages = max(merged.stages or 0, loop.stages)
        merged.prologue.extend(items[:position])
        merged.body.extend(loop.body)
        merged.epilogue.extend(items[position + 1:])
        if loop.name != merged.name:
            walker.loop_vars = {v: (merged.name if n == loop.name else n) for v, n in walker.loop_vars.items()}
            _rename_axis(merged, loop.name, merged.name)
    ring = [walker.bufs[name].slots for name in _written(merged.body) if walker.bufs[name].slots]
    merged.stages = max([merged.stages or 0] + ring) or 1
    return [merged], tuple(streams)


def _rename_axis(loop: LoopN, old: str, new: str) -> None:
    for op in loop.body:
        if isinstance(op, Op):
            for attr in ("src", "dst"):
                value = getattr(op, attr)
                if isinstance(value, Slice):
                    setattr(op, attr, Slice(value.tensor, tuple(
                        ("tile", new) if item == ("tile", old) else item for item in value.items)))


def _written(items: List[Any]) -> List[str]:
    names: List[str] = []
    for item in items:
        if isinstance(item, Op):
            target = item.output if item.kind in ("gemm", "elementwise", "reduce") else (item.dst if isinstance(item.dst, str) else None)
            if target and target not in names:
                names.append(target)
    return names


def _mark_carried(items: List[Any], bufs: Dict[str, Buf]) -> None:
    """Register buffers whose value flows from one iteration of a loop into the next."""

    for item in items:
        if not isinstance(item, LoopN):
            continue
        _mark_carried(item.body, bufs)
        seen: set = set()
        for op in item.body:
            if not isinstance(op, Op):
                continue
            reads = list(op.inputs) + ([op.src] if isinstance(op.src, str) else [])
            if op.accumulate and op.output:
                reads.append(op.output)
            for name in reads:
                if name not in seen and bufs[name].storage == "register" and name in _written(item.body):
                    bufs[name].carried = True
            for name in _written([op]):
                seen.add(name)


# --------------------------------------------------------------------------- entry

def translate(capture: Capture, bindings: Mapping[str, int]) -> Program:
    walker = _Walker(capture.planned, capture, bindings)
    walked = walker.walk()
    if walker.thread_extent is None:
        raise Refusal("LAUNCH_UNSUPPORTED", "no threadIdx.x binding in the planned kernel")
    if walker.thread_extent != capture.device.threads[0]:
        walker.notes.append("planned threadIdx.x=%d, device kernel threadIdx.x=%d; the device value is used"
                            % (walker.thread_extent, capture.device.threads[0]))
    items, actors = _structure(walked, walker)
    _mark_carried(items, walker.bufs)
    order = {"blockIdx.x": 0, "blockIdx.y": 1, "blockIdx.z": 2}
    grid_entries = sorted(walker.grid, key=lambda e: order.get(walker._grid_tags.get(e[0], ""), 9))
    grid: "OrderedDict[str, int]" = OrderedDict()
    for _var, name, extent in grid_entries:
        split = walker.splits.get(name)
        if split:
            hi, lo, factor = split
            grid[lo] = factor
            grid[hi] = extent // factor
        else:
            grid[name] = extent
    return Program(grid, capture.device.thread_count, walker.tensors, walker.bufs, items, actors,
                   walker.ws or bool(actors), walker.notes, walker.bindings)
