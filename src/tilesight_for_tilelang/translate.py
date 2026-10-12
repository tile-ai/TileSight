"""Planned TileLang IR -> neutral tile program for TileSight's ``KernelBuilder``.

Translation only: every number written here is read from the IR, the shape
bindings or the device facts. Work is described (copies, GEMMs, element-wise
operation counts, reductions); pricing, cache traffic and scheduling are left
to TileSight. A structure outside the supported contract is refused with a
code instead of being approximated.

Main steps:

* thread predicates partition the CTA into warp-specialized roles; each role
  issues its operations in program order (one TileSight actor per role);
* shared buffers with a leading stage dimension are rings when indexed by
  ``(loop + c) % S`` and are split into separate buffers when only indexed by
  constants;
* the iteration an operation works on follows from its ring slot (reads look
  back, writes look ahead) and from data flow; a software pipeline written by
  hand (first iteration peeled, last iteration drained) is re-rolled into
  uniform iterations with window offsets after the peeled GEMMs are checked to
  be exactly the loop's GEMMs;
* role loops over the same iterations are merged into one pipelined loop.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .capture import Capture
from .errors import Refusal


def _tvm():
    from tilelang import tvm
    return tvm


def _tirx():
    return _tvm().tirx


_DTYPES = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32", "float64": "fp64", "int8": "int8",
           "int32": "int32", "uint8": "uint8", "float8_e4m3": "fp8_e4m3", "float8_e4m3fn": "fp8_e4m3",
           "float8_e5m2": "fp8_e5m2", "int64": "int64"}

# Calls that order or fence execution. The builder derives ordering from buffer use and slots;
# barriers between roles that carry no data are recorded in the notes.
_SYNC_CALLS = {
    "tl.mbarrier_wait_parity", "tl.mbarrier_expect_tx", "tl.mbarrier_arrive", "tirx.ptx_arrive_barrier",
    "tl.ptx_arrive_barrier", "tl.named_barrier_arrive", "tl.named_barrier_sync", "tirx.tvm_storage_sync",
    "tl.wait_wgmma", "tl.warpgroup_fence_operand", "tl.set_max_nreg", "tl.no_set_max_nreg", "tl.fence_proxy_async",
    "tl.sync_threads", "tl.sync_thread_partial", "tl.barrier_wait", "tl.barrier_arrive", "tirx.ptx_commit_group",
    "tirx.ptx_wait_group", "tl.cp_async_wait", "tl.cp_async_commit", "tl.warpgroup_arrive", "tl.warpgroup_commit_batch",
    "tl.warpgroup_wait",
}
_ROLE_BARRIERS = {"tl.named_barrier_arrive", "tl.named_barrier_sync", "tirx.tvm_storage_sync"}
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


def _elements(shape: Sequence[int]) -> int:
    result = 1
    for extent in shape:
        result *= int(extent)
    return result


# --------------------------------------------------------------------------- neutral program

@dataclass
class Tensor:
    name: str
    shape: Tuple[int, ...]
    dtype: str
    squeeze: Tuple[int, ...] = ()   # source dims of extent 1 dropped from the declaration
    source: str = ""                # global buffer this declaration views
    view: Optional[Tuple[int, int, int]] = None  # (dim, blocks, block index) for a sub-tile view


@dataclass
class Buf:
    name: str
    storage: str                    # smem | register
    shape: Tuple[int, ...]          # logical shape (stage dimension removed, unit dims dropped)
    dtype: str
    slots: Optional[int] = None     # ring depth
    carried: bool = False
    base: str = ""                  # source buffer (SSA versions and stage splits keep it)


@dataclass
class Slice:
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
    row_inputs: Tuple[str, ...] = ()  # inputs holding one value per output row
    ring: Optional[Tuple[str, int]] = None  # ("read"|"write", slot offset c) of a ring access inside a loop
    window: int = 0
    barrier: Optional[Tuple[str, int]] = None  # ("arrive"|"sync", named barrier id) between roles


@dataclass
class LoopN:
    name: str
    trips: int
    stages: Optional[int]
    body: List[Any] = field(default_factory=list)
    prologue: List[Any] = field(default_factory=list)
    epilogue: List[Any] = field(default_factory=list)
    issue_order: Dict[str, List[str]] = field(default_factory=dict)  # role -> op names in program order
    hints: List[Tuple[str, str, int]] = field(default_factory=list)  # (arrive op, gated op, distance)
    meta: Dict[str, Dict[str, Any]] = field(default_factory=dict)    # role -> loop start, barrier events before it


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
    """Substitutions for shape symbols, let-bound names and scalar ``local.var`` values."""

    def __init__(self, bindings: Mapping[Any, int]) -> None:
        tvm = _tvm()
        self.analyzer = tvm.arith.Analyzer()
        self.vmap: Dict[Any, Any] = {var: tvm.tirx.IntImm("int32", value) for var, value in bindings.items()}
        self.loads: Dict[Any, Any] = {}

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
        if isinstance(expr, int):
            return expr
        value = self.subst(expr)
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


def _count_ops(value: Any, env: _Env) -> Tuple[Tuple[Tuple[str, float, str], ...], str]:
    """Per-element work of ``value``: unique sub-expressions, multiply-add fused.

    Index arithmetic inside buffer loads is address computation, not data work.
    Identical pure sub-expressions are counted once, as the compiler evaluates
    them once; a multiply whose only use is an add or subtract fuses into an FMA.
    """

    tirx = _tirx()
    tvm = _tvm()
    nodes: List[Tuple[Any, str, str, Tuple[int, ...]]] = []
    index: Dict[int, List[int]] = {}

    def visit(expr: Any) -> Optional[int]:
        if isinstance(expr, (tirx.IntImm, tirx.FloatImm, tirx.StringImm, tirx.Var, tirx.BufferLoad)):
            return None
        if isinstance(expr, tirx.Call) and _op_name(expr) in _LEAF_CALLS:
            return None
        key = int(tvm.ir.structural_hash(expr))
        for candidate in index.get(key, ()):
            if tvm.ir.structural_equal(nodes[candidate][0], expr):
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
        child_ids = tuple(c for c in (visit(child) for child in children) if c is not None)
        nodes.append((expr, cls, engine, child_ids))
        index.setdefault(key, []).append(len(nodes) - 1)
        return len(nodes) - 1

    visit(env.subst(value))
    uses: Dict[int, int] = {}
    for _expr, _cls, _engine, children in nodes:
        for child in children:
            uses[child] = uses.get(child, 0) + 1
    fused = set()
    counts: Dict[Tuple[str, str], float] = {}
    for _expr, cls, engine, children in nodes:
        if cls in ("add", "sub"):
            muls = [c for c in children if nodes[c][1] == "mul" and uses.get(c) == 1 and c not in fused]
            if muls:
                fused.add(muls[0])
                cls = "fma"
        counts[(cls, engine)] = counts.get((cls, engine), 0.0) + 1.0
    if fused:
        counts[("mul", "cuda")] -= float(len(fused))
    float_dtypes = [str(e.dtype) for e, _c, _g, _k in nodes if str(e.dtype).startswith(("float", "bfloat"))]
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
        self.tirx = _tirx()
        self.func = func
        self.capture = capture
        free = self._free_vars(func)
        unbound = sorted(name for name in free if name not in bindings)
        if unbound:
            raise Refusal("UNBOUND_SYMBOL", "bind the shape symbols %s" % ", ".join(unbound))
        self.env = _Env({var: int(bindings[var.name]) for var in free.values()})
        self.bindings = tuple(sorted((name, int(bindings[name])) for name in free))
        self.grid: List[Tuple[Any, str, int]] = []
        self.grid_tags: Dict[Any, str] = {}
        self.splits: Dict[str, Tuple[str, str, int]] = {}
        self.thread_var: Any = None
        self.thread_extent: Optional[int] = None
        self.tensors: Dict[str, Tensor] = {}
        self.views: Dict[Tuple[str, int], Tuple[int, int]] = {}   # (tensor, dim) -> (blocks, block extent)
        self.bufs: Dict[str, Buf] = {}
        self.loop_vars: Dict[Any, str] = {}
        self.loop_stack: List[Any] = []
        self.ws = False
        self.notes: List[str] = []
        self.counter = 0
        self.role_barriers = 0
        self.names: Dict[Any, str] = {}
        self.stage_kind = self._prescan(func)
        for param in func.params:
            buffer = func.buffer_map.get(param)
            if buffer is not None:
                self._declared_tensor(buffer)

    # -- discovery ---------------------------------------------------------------

    def _free_vars(self, func: Any) -> Dict[str, Any]:
        tirx = self.tirx
        found: Dict[str, Any] = {}

        def visit(node):
            if isinstance(node, tirx.Var) and str(node.dtype).startswith("int"):
                found.setdefault(node.name, node)

        for buffer in func.buffer_map.values():
            for dim in list(buffer.shape) + list(buffer.strides):
                if not isinstance(dim, int):
                    tirx.stmt_functor.post_order_visit(tirx.Evaluate(dim), visit)
        return found

    def _prescan(self, func: Any) -> Dict[str, str]:
        """Shared buffers with a stage dimension: ``ring`` (some loop-indexed slot) or ``split`` (constants only)."""

        tirx = self.tirx
        seen: Dict[str, List[bool]] = {}
        whole: set = set()

        def visit(node):
            if not (isinstance(node, tirx.Call) and _op_name(node) == "tl.tileop.region"):
                return
            buffer = node.args[0].buffer
            if not str(buffer.scope()).startswith("shared") or len(buffer.shape) < 2:
                return
            leading = node.args[2]
            if isinstance(leading, tirx.IntImm) and int(leading.value) == 1 and not (
                    isinstance(buffer.shape[0], tirx.IntImm) and int(buffer.shape[0]) == 1):
                seen.setdefault(self._name(buffer), []).append(isinstance(node.args[0].indices[0], tirx.IntImm))
            else:
                whole.add(self._name(buffer))

        tirx.stmt_functor.post_order_visit(func.body, visit)
        kinds: Dict[str, str] = {}
        for name, constant in seen.items():
            if name in whole:
                continue            # also accessed across its leading dimension: data, not stages
            kinds[name] = "split" if all(constant) else "ring"
        return kinds

    def _declared_tensor(self, buffer: Any) -> Tensor:
        name = buffer.name
        if name not in self.tensors:
            shape = tuple(self.env.const(dim, "shape of %s" % name) for dim in buffer.shape)
            squeeze = tuple(d for d, extent in enumerate(shape) if extent == 1 and len(shape) > 1)
            kept = tuple(extent for d, extent in enumerate(shape) if d not in squeeze)
            self.tensors[name] = Tensor(name, kept, _dtype(buffer.dtype), squeeze, name)
        return self.tensors[name]

    def _name(self, buffer: Any) -> str:
        """Unique name per buffer object: TVMScript prints same-named buffers as ``x``, ``x_1``, ..."""

        name = self.names.get(buffer.data)
        if name is None:
            taken = set(self.names.values())
            name, n = buffer.name, 0
            while name in taken:
                n += 1
                name = "%s_%d" % (buffer.name, n)
            self.names[buffer.data] = name
        return name

    def _scope(self, buffer: Any) -> str:
        return str(buffer.scope()) if hasattr(buffer, "scope") else "global"

    def _buf(self, buffer: Any, part: Optional[int] = None) -> Buf:
        """Logical on-chip buffer; a ring drops its stage dimension, a split names one stage."""

        scope = self._scope(buffer)
        storage = "smem" if scope.startswith("shared") else "register"
        shape = tuple(self.env.const(dim, "shape of %s" % buffer.name) for dim in buffer.shape)
        unique = self._name(buffer)
        kind = self.stage_kind.get(unique)
        slots, name = None, unique
        if kind == "ring":
            slots, shape = shape[0], shape[1:]
        elif kind == "split":
            if part is None:
                raise Refusal("STAGE_VIEW_UNSUPPORTED", "%s is used without a stage index" % unique)
            name, shape = "%s@%d" % (unique, part), shape[1:]
        shape = tuple(extent for extent in shape if extent != 1) or (1,)
        existing = self.bufs.get(name)
        if existing is not None:
            if existing.shape != shape:
                raise Refusal("BUFFER_VIEW_CONFLICT", "%s is used as %r and %r" % (name, existing.shape, shape))
            return existing
        record = Buf(name, storage, shape, _dtype(buffer.dtype), slots, base=unique)
        self.bufs[name] = record
        return record

    def _unique(self, base: str) -> str:
        self.counter += 1
        return "%s_%d" % (base, self.counter)

    # -- regions and indices -----------------------------------------------------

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

    def _split(self, name: str, factor: int) -> Tuple[str, str]:
        existing = self.splits.get(name)
        if existing is not None:
            if existing[2] != factor:
                raise Refusal("INDEX_UNSUPPORTED", "grid axis %s is split by %d and %d" % (name, existing[2], factor))
            return existing[0], existing[1]
        hi, lo = "%s_div%d" % (name, factor), "%s_mod%d" % (name, factor)
        self.splits[name] = (hi, lo, factor)
        return hi, lo

    def _pick(self, index: Any, what: str) -> Tuple[str, ...]:
        """Axes a single-element index varies with; ``by // 4`` splits grid axis ``by``."""

        tirx = self.tirx
        index = self.env.subst(index)
        if isinstance(index, (tirx.FloorDiv, tirx.FloorMod)) and isinstance(index.b, tirx.IntImm) \
                and isinstance(index.a, tirx.Var) and self._grid_entry(index.a) is not None:
            _var, name, extent = self._grid_entry(index.a)
            factor = int(index.b.value)
            if extent % factor:
                raise Refusal("INDEX_UNSUPPORTED", "%s: %d does not divide grid axis %s" % (what, factor, name))
            hi, lo = self._split(name, factor)
            return (hi,) if isinstance(index, tirx.FloorDiv) else (lo,)
        terms = _affine(index, self._axis_vars())
        if terms is None or terms[1] != 0 or not terms[0]:
            raise Refusal("INDEX_UNSUPPORTED", "%s: index %s is not an axis pick" % (what, index))
        axes: List[str] = []
        for var in terms[0]:
            name = self._axis_name(var)
            split = self.splits.get(name)
            axes.extend((split[0], split[1]) if split else (name,))
        return tuple(axes)

    def _slice(self, region: _Region, tile_shape: Tuple[int, ...], what: str) -> Slice:
        """Global region -> tiled / picked / full dimensions of a tensor declaration.

        A region that covers block ``h`` of ``m`` equal blocks of each tile step
        (``start = c*axis + h*e`` with ``c = m*e``) reads its own declaration of
        that block, a bijective re-indexing of the same bytes.
        """

        base = self._declared_tensor(region.buffer)
        items: List[Any] = []
        tiled: List[int] = []
        view: Optional[Tuple[int, int, int]] = None
        for dim, (start, extent) in enumerate(zip(region.mins, region.extents)):
            if dim in base.squeeze:
                if extent != 1 or self.env.const(start, "index") != 0:
                    raise Refusal("INDEX_UNSUPPORTED", "%s: unit dimension %d of %s is not at 0" % (what, dim, base.name))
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
            if terms is None or len(terms[0]) != 1:
                raise Refusal("INDEX_UNSUPPORTED", "%s: %s[dim %d] starts at %s, not a tile" % (what, base.name, dim, start))
            (var, coeff), = terms[0].items()
            offset = terms[1]
            if coeff == extent and offset == 0:
                items.append(("tile", self._axis_name(var)))
            elif coeff % extent == 0 and offset % extent == 0 and 0 <= offset < coeff and view is None:
                blocks, block = coeff // extent, offset // extent
                key = (base.name, dim)
                if self.views.setdefault(key, (blocks, extent)) != (blocks, extent):
                    raise Refusal("INDEX_UNSUPPORTED", "%s: %s dim %d is blocked inconsistently" % (what, base.name, dim))
                view = (dim, blocks, block)
                items.append(("tile", self._axis_name(var)))
            else:
                raise Refusal("INDEX_UNSUPPORTED", "%s: %s[dim %d] steps %d with tile %d at %d"
                              % (what, base.name, dim, coeff, extent, offset))
            tiled.append(extent)
        if tuple(e for e in tiled if e != 1) != tuple(e for e in tile_shape if e != 1):
            raise Refusal("INDEX_UNSUPPORTED", "%s: global tile %r does not match buffer %r" % (what, tuple(tiled), tile_shape))
        if view is None:
            if any(key[0] == base.name for key in self.views):
                raise Refusal("INDEX_UNSUPPORTED", "%s: %s is read both whole and by blocks" % (what, base.name))
            return Slice(base.name, tuple(items))
        dim, blocks, block = view
        kept_dim = dim - sum(1 for d in base.squeeze if d < dim)
        name = "%s@%d.%d" % (base.name, kept_dim, block)
        if name not in self.tensors:
            shape = list(base.shape)
            shape[kept_dim] //= blocks
            self.tensors[name] = Tensor(name, tuple(shape), base.dtype, base.squeeze, base.name, (kept_dim, blocks, block))
        return Slice(name, tuple(items))

    # -- statements ----------------------------------------------------------------

    def walk(self) -> List[Tuple[Optional[Tuple[int, int]], Any]]:
        out: List[Tuple[Optional[Tuple[int, int]], Any]] = []
        self._stmt(self.func.body, None, out)
        return out

    def _thread_interval(self, cond: Any) -> Optional[Tuple[int, int]]:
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
            self._stmt(stmt.body, actor, out)
        elif type(stmt).__name__ in ("AllocBuffer", "DeclBuffer", "AssertStmt"):
            if getattr(stmt, "body", None) is not None:
                self._stmt(stmt.body, actor, out)
        elif isinstance(stmt, tirx.AttrStmt):
            self._attr(stmt, actor, out)
        elif isinstance(stmt, tirx.For):
            self._for(stmt, actor, out)
        elif isinstance(stmt, tirx.IfThenElse):
            self._if(stmt, actor, out)
        elif type(stmt).__name__ in ("LetStmt", "Bind"):
            self.env.vmap[stmt.var] = stmt.value
            if getattr(stmt, "body", None) is not None:
                self._stmt(stmt.body, actor, out)
        elif isinstance(stmt, tirx.Evaluate):
            self._evaluate(stmt.value, actor, out)
        elif isinstance(stmt, tirx.BufferStore):
            self._store(stmt, actor, out)
        else:
            raise Refusal("STATEMENT_UNSUPPORTED", "no translation for %s" % type(stmt).__name__)

    def _bind_launch(self, tag: str, var: Any, extent: Any) -> None:
        if tag.startswith("blockIdx"):
            value = self.env.const(extent, "grid extent %s" % tag)
            name = var.name
            if any(n == name for _v, n, _e in self.grid):
                name = "%s_%s" % (name, tag[-1])
            self.grid.append((var, name, value))
            self.grid_tags[var] = tag
        elif tag == "threadIdx.x":
            self.thread_var = var
            self.thread_extent = self.env.const(extent, "thread extent")

    def _attr(self, stmt: Any, actor: Any, out: List[Any]) -> None:
        key = str(stmt.attr_key)
        if key == "thread_extent":
            self._bind_launch(str(stmt.node.thread_tag), stmt.node.var, stmt.value)
        elif key == "kWarpSpecializationScope":
            self.ws = True
        self._stmt(stmt.body, actor, out)

    def _for(self, loop: Any, actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        if loop.kind == tirx.ForKind.THREAD_BINDING:
            self._bind_launch(str(loop.thread_binding.thread_tag), loop.loop_var, loop.extent)
            self._stmt(loop.body, actor, out)
            return
        if loop.kind == tirx.ForKind.PARALLEL or self._pointwise(loop):
            self._parallel(loop, actor, out)
            return
        extent = self.env.const(loop.extent, "loop extent of %s" % loop.loop_var.name)
        start = self.env.const(loop.min, "loop start of %s" % loop.loop_var.name)
        if extent <= 0:
            return
        if self._slot_select(loop, actor, out):
            return
        annotations = {str(k): v for k, v in (loop.annotations or {}).items()}
        stages = annotations.get("tl_pipelined_num_stages")
        name = loop.loop_var.name
        if name in self.loop_vars.values():
            name = "%s_%d" % (name, self.counter + 1)
        self.loop_vars[loop.loop_var] = name
        self.loop_stack.append(loop.loop_var)
        counters = self._counters(loop, start)
        node = LoopN(name, extent, int(stages) if stages is not None else None)
        body: List[Any] = []
        self._stmt(loop.body, actor, body)
        for var in counters:
            self.env.loads.pop(var, None)
        self.loop_stack.pop()
        if any(a != actor for a, _item in body):
            raise Refusal("THREAD_PARTITION_UNSUPPORTED", "loop %s contains a role branch" % name)
        node.body = [item for _a, item in body]
        node._start = start  # type: ignore[attr-defined]
        out.append((actor, node))

    def _counters(self, loop: Any, start: int) -> List[Any]:
        """``x[0] = x[0] + 1`` in the body: ``x`` equals its initial value plus the iteration index."""

        tirx = self.tirx
        stmts = list(loop.body.seq) if isinstance(loop.body, tirx.SeqStmt) else [loop.body]
        found = []
        for stmt in stmts:
            if isinstance(stmt, tirx.BufferStore) and self._scope(stmt.buffer) == "local.var":
                value = stmt.value
                if isinstance(value, tirx.Add) and isinstance(value.a, tirx.BufferLoad) \
                        and value.a.buffer.same_as(stmt.buffer) and isinstance(value.b, tirx.IntImm) and int(value.b.value) == 1:
                    init = self.env.loads.get(stmt.buffer.data)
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
            if not isinstance(stmt, tirx.IfThenElse) or stmt.else_case is not None or not isinstance(stmt.condition, tirx.EQ):
                return False
            cond = stmt.condition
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

    # -- operations ------------------------------------------------------------------

    def _evaluate(self, call: Any, actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        if not isinstance(call, tirx.Call):
            return
        name = _op_name(call)
        if actor is not None and name == "tl.named_barrier_arrive":
            out.append((actor, Op("barrier", self._unique("arrive_bar%d" % int(call.args[0])),
                                  barrier=("arrive", int(call.args[0])))))
            return
        if actor is not None and name == "tirx.tvm_storage_sync" and len(call.args) == 3:
            out.append((actor, Op("barrier", self._unique("sync_bar%d" % int(call.args[1])),
                                  barrier=("sync", int(call.args[1])))))
            return
        if name in _SYNC_CALLS:
            return
        if name in ("tl.tileop.copy", "tl.tileop.tma_copy", "tl.tileop.async_copy"):
            self._copy(call, name, actor, out)
        elif name in ("tl.tileop.gemm", "tl.tileop.wgmma_gemm", "tl.tileop.gemm_py"):
            self._gemm(call, actor, out)
        elif name == "tl.tileop.fill":
            buf, _ring = self._on_chip(self._region(call.args[0]), "fill", write=True)
            out.append((actor, Op("elementwise", self._unique("fill_" + buf.name), output=buf.name,
                                  ops=(("fill", 1.0, "cuda"),),
                                  compute_dtype=buf.dtype if buf.dtype.startswith(("fp", "bf")) else "fp32")))
        elif name == "tl.tileop.reduce":
            src, dst = self._region(call.args[0]), self._region(call.args[1])
            kind, dim, clear = str(call.args[2].value), int(call.args[3]), bool(call.args[4])
            a, _ra = self._on_chip(src, "reduce input")
            b, _rb = self._on_chip(dst, "reduce output", write=True)
            reducer_op = {"sum": "add", "max": "max", "min": "min", "abssum": "add", "absmax": "max"}.get(kind)
            if reducer_op is None:
                raise Refusal("REDUCE_UNSUPPORTED", "reducer %s" % kind)
            out.append((actor, Op("reduce", self._unique("reduce_%s_%s" % (kind, b.name)), inputs=(a.name,),
                                  output=b.name, axis=self._logical_axis(src, dim),
                                  reducer=kind if kind in ("sum", "max", "min") else "sum",
                                  ops=((reducer_op, 1.0, "cuda"),), accumulate=not clear)))
        else:
            raise Refusal("OPERATION_UNSUPPORTED", "no translation for call %s" % name)

    def _logical_axis(self, region: _Region, dim: int) -> int:
        shape = [self.env.const(d, "shape") for d in region.buffer.shape]
        kept = [d for d, extent in enumerate(shape) if extent != 1]
        if self.stage_kind.get(self._name(region.buffer)):
            kept = [d for d in kept if d != 0]
        if dim not in kept:
            raise Refusal("REDUCE_UNSUPPORTED", "reduction over a unit dimension")
        return kept.index(dim)

    def _on_chip(self, region: _Region, what: str, write: bool = False) -> Tuple[Buf, Optional[Tuple[str, int]]]:
        """Buffer of an on-chip operand and, for a ring slot inside a loop, (access, slot offset)."""

        tirx = self.tirx
        scope = self._scope(region.buffer)
        if not (scope.startswith("shared") or scope.startswith("local")):
            raise Refusal("OPERAND_UNSUPPORTED", "%s operand %s is in %s" % (what, region.buffer.name, scope))
        kind = self.stage_kind.get(self._name(region.buffer))
        if kind is None:
            return self._buf(region.buffer), None
        index = self.env.subst(region.mins[0])
        if kind == "split":
            if not isinstance(index, tirx.IntImm):
                raise Refusal("STAGE_VIEW_UNSUPPORTED", "%s stage index %s" % (region.buffer.name, index))
            return self._buf(region.buffer, int(index.value)), None
        buf = self._buf(region.buffer)
        if isinstance(index, tirx.IntImm):
            return buf, None                       # a peeled iteration outside the loop
        slots = buf.slots or 1
        if isinstance(index, tirx.FloorMod) and isinstance(index.b, tirx.IntImm) and int(index.b.value) == slots:
            terms = _affine(index.a, list(self.loop_stack))
            if terms is not None and len(terms[0]) == 1 and list(terms[0].values())[0] == 1 \
                    and list(terms[0])[0].same_as(self.loop_stack[-1]):
                return buf, ("write" if write else "read", terms[1] % slots)
        raise Refusal("RING_INDEX_UNSUPPORTED", "%s slot index %s is not (loop + c) %% %d" % (buf.name, index, slots))

    def _copy(self, call: Any, name: str, actor: Any, out: List[Any]) -> None:
        src, dst = self._region(call.args[0]), self._region(call.args[1])
        src_global, dst_global = self._scope(src.buffer) == "global", self._scope(dst.buffer) == "global"
        engine = "tma" if name == "tl.tileop.tma_copy" else ("cp_async" if name == "tl.tileop.async_copy" else None)
        if src_global and not dst_global:
            buf, ring = self._on_chip(dst, "copy destination", write=True)
            sl = self._slice(src, buf.shape, "copy %s -> %s" % (src.buffer.name, buf.name))
            out.append((actor, Op("load", self._unique("load_" + src.buffer.name), src=sl, dst=buf.name, engine=engine, ring=ring)))
        elif dst_global and not src_global:
            buf, ring = self._on_chip(src, "copy source")
            sl = self._slice(dst, buf.shape, "copy %s -> %s" % (buf.name, dst.buffer.name))
            out.append((actor, Op("store", self._unique("store_" + dst.buffer.name), src=buf.name, dst=sl, engine=engine, ring=ring)))
        elif not src_global and not dst_global:
            a, ring_a = self._on_chip(src, "copy source")
            b, ring_b = self._on_chip(dst, "copy destination", write=True)
            out.append((actor, Op("move", self._unique("copy_%s_%s" % (a.name, b.name)), src=a.name, dst=b.name,
                                  engine=engine, ring=ring_a or ring_b)))
        else:
            raise Refusal("OPERATION_UNSUPPORTED", "global-to-global copy")

    def _gemm(self, call: Any, actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        a, b, c = (self._region(call.args[i]) for i in range(3))
        if bool(call.args[3]):
            raise Refusal("GEMM_LAYOUT_UNSUPPORTED", "transposed A operand")
        clear = call.args[9]
        if isinstance(clear, (bool, int)):
            accumulate = not bool(clear)
        else:
            clear = self.env.subst(clear)
            # a constant clear overwrites; a condition such as ``k == 0`` clears only the first iteration
            accumulate = not (isinstance(clear, tirx.IntImm) and int(clear.value))
        (ba, ra), (bb, rb) = self._on_chip(a, "gemm A"), self._on_chip(b, "gemm B")
        bc, _rc = self._on_chip(c, "gemm C", write=True)
        out.append((actor, Op("gemm", self._unique("gemm_%s_%s" % (ba.name, bb.name)), inputs=(ba.name, bb.name),
                              output=bc.name, accumulate=accumulate, transpose_b=bool(call.args[4]),
                              ring=_merge_ring(ra, rb))))

    def _store(self, stmt: Any, actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        if self._scope(stmt.buffer) == "local.var":
            value = stmt.value
            increment = isinstance(value, tirx.Add) and isinstance(value.a, tirx.BufferLoad) \
                and value.a.buffer.same_as(stmt.buffer)
            if not increment:
                self.env.loads[stmt.buffer.data] = self.env.subst(value)
            return
        raise Refusal("STATEMENT_UNSUPPORTED", "scalar store to %s outside a parallel loop" % stmt.buffer.name)

    def _pointwise(self, loop: Any) -> bool:
        """A loop whose body is only parallel loops and element stores."""

        tirx = self.tirx

        def ok(stmt: Any) -> bool:
            if isinstance(stmt, tirx.For):
                return stmt.kind in (tirx.ForKind.PARALLEL, tirx.ForKind.SERIAL) and ok(stmt.body)
            if isinstance(stmt, tirx.SeqStmt):
                return all(isinstance(s, tirx.BufferStore) for s in stmt.seq)
            return isinstance(stmt, tirx.BufferStore)

        has_parallel = False
        node = loop
        while isinstance(node, tirx.For):
            has_parallel = has_parallel or node.kind == tirx.ForKind.PARALLEL
            node = node.body
        return has_parallel and ok(loop)

    def _parallel(self, loop: Any, actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        nest = [loop]
        body = loop.body
        while isinstance(body, tirx.For) and body.kind in (tirx.ForKind.PARALLEL, tirx.ForKind.SERIAL):
            nest.append(body)
            body = body.body
        extents = [self.env.const(item.extent, "parallel extent") for item in nest]
        stores = list(body.seq) if isinstance(body, tirx.SeqStmt) else [body]
        for store in stores:
            if not isinstance(store, tirx.BufferStore):
                raise Refusal("PARALLEL_UNSUPPORTED", "parallel body contains %s" % type(store).__name__)
            self._elementwise(store, [n.loop_var for n in nest], extents, actor, out)

    def _elementwise(self, store: Any, pvars: List[Any], extents: List[int], actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        loads: "OrderedDict[str, Any]" = OrderedDict()

        def collect(node):
            if isinstance(node, tirx.BufferLoad):
                loads.setdefault(self._name(node.buffer), node)
        tirx.stmt_functor.post_order_visit(tirx.Evaluate(store.value), collect)
        ops, compute = _count_ops(store.value, self.env)
        if not ops:
            ops = (("mov", 1.0, "cuda"),)
        reads: List[str] = []
        rows: List[str] = []
        for name, load in loads.items():
            scope = self._scope(load.buffer)
            if scope == "global":
                raise Refusal("PARALLEL_UNSUPPORTED", "element-wise read of global %s" % name)
            if scope == "local.var":
                continue
            buf = self._buf(load.buffer)
            reads.append(buf.name)
            if len(load.indices) == 1 and len(pvars) >= 2 and isinstance(load.indices[0], tirx.Var) \
                    and load.indices[0].same_as(pvars[0]):
                rows.append(buf.name)
        if self._scope(store.buffer) == "global":
            hidden = Buf("%s__reg" % store.buffer.name, "register", tuple(e for e in extents if e != 1) or (1,),
                         _dtype(store.buffer.dtype), base="%s__reg" % store.buffer.name)
            self.bufs.setdefault(hidden.name, hidden)
            out.append((actor, Op("elementwise", self._unique("ew_" + hidden.name), inputs=tuple(reads),
                                  output=hidden.name, ops=ops, compute_dtype=compute, row_inputs=tuple(rows))))
            sl = self._pointwise_slice(store, pvars)
            out.append((actor, Op("store", self._unique("store_" + store.buffer.name), src=hidden.name, dst=sl, engine="ldst")))
            return
        target = self._buf(store.buffer)
        if _elements(target.shape) != _elements(extents):
            raise Refusal("PARALLEL_UNSUPPORTED", "parallel loop of %d elements writes %s%r"
                          % (_elements(extents), target.name, target.shape))
        out.append((actor, Op("elementwise", self._unique("ew_" + target.name), inputs=tuple(reads), output=target.name,
                              ops=ops, compute_dtype=compute, row_inputs=tuple(rows))))

    def _pointwise_slice(self, store: Any, pvars: List[Any]) -> Slice:
        tensor = self._declared_tensor(store.buffer)
        items: List[Any] = []
        for dim, index in enumerate(store.indices):
            if dim in tensor.squeeze:
                continue
            index = self.env.subst(index)
            terms = _affine(index, self._axis_vars() + pvars)
            if terms is None or terms[1] != 0:
                raise Refusal("INDEX_UNSUPPORTED", "store index %s is not a tile of %s" % (index, tensor.name))
            axis_terms = {v: c for v, c in terms[0].items() if not any(v.same_as(p) for p in pvars)}
            lane_terms = {v: c for v, c in terms[0].items() if any(v.same_as(p) for p in pvars)}
            if len(axis_terms) != 1 or len(lane_terms) != 1 or list(lane_terms.values())[0] != 1:
                raise Refusal("INDEX_UNSUPPORTED", "store index %s is not axis*tile + lane" % index)
            (var, _coeff), = axis_terms.items()
            items.append(("tile", self._axis_name(var)))
        return Slice(tensor.name, tuple(items))


def _merge_ring(*rings: Optional[Tuple[str, int]]) -> Optional[Tuple[str, int]]:
    present = [r for r in rings if r is not None]
    if not present:
        return None
    offsets = {r[1] for r in present}
    if len(offsets) > 1:
        raise Refusal("RING_INDEX_UNSUPPORTED", "one operation reads ring slots of different iterations")
    return present[0]


# --------------------------------------------------------------------------- iteration offsets

def _ring_offset(ring: Tuple[str, int], slots: int) -> int:
    """Iteration of a ring access: a read sees the latest earlier write, a write fills a slot ahead."""

    access, c = ring
    r = c % slots
    if access == "write":
        return r
    return r - slots if r else 0


def _reads(op: Op) -> List[str]:
    names = list(op.inputs)
    if isinstance(op.src, str):
        names.append(op.src)
    if op.accumulate and op.output:
        names.append(op.output)
    return names


def _writes(op: Op) -> List[str]:
    if op.kind in ("gemm", "elementwise", "reduce"):
        return [op.output] if op.output else []
    return [op.dst] if isinstance(op.dst, str) else []


def _offsets(body: List[Op], bufs: Dict[str, Buf]) -> List[int]:
    """Iteration offset of every body operation relative to the loop variable."""

    written_anywhere = {name for op in body for name in _writes(op)}
    offsets: List[Optional[int]] = []
    last_writer: Dict[str, int] = {}
    for position, op in enumerate(body):
        known: List[int] = []
        if op.ring is not None:
            ring_buffer = next((n for n in _reads(op) + _writes(op) if bufs[n].slots), None)
            known.append(_ring_offset(op.ring, bufs[ring_buffer].slots if ring_buffer else 1))
        for name in _reads(op):
            writer = last_writer.get(name)
            if writer is not None and offsets[writer] is not None:
                known.append(offsets[writer])
        offsets.append(max(known) if known else None)
        for name in _writes(op):
            last_writer[name] = position
    for position, op in enumerate(body):
        if offsets[position] is not None:
            continue
        outputs = set(_writes(op))
        consumer = next((offsets[j] for j in range(position + 1, len(body))
                         if outputs & set(_reads(body[j])) and offsets[j] is not None), None)
        offsets[position] = consumer if consumer is not None else 0
    return [int(o) for o in offsets]


def _by_name(ops: List[Op], names: List[str]) -> List[Op]:
    table = {op.name: op for op in ops}
    return [table[name] for name in names]


def _signature(op: Op, bufs: Dict[str, Buf]) -> Tuple[Any, ...]:
    return (op.kind, tuple(bufs[n].base or n for n in op.inputs), bufs[op.output].base if op.output else None)


def _reroll(items: List[Any], role: str, bufs: Dict[str, Buf], notes: List[str]) -> List[Any]:
    """Re-roll a hand-pipelined role loop (peeled first iteration, drained last) into uniform iterations."""

    loops = [i for i, x in enumerate(items) if isinstance(x, LoopN)]
    if len(loops) != 1:
        return [x for x in items if not (isinstance(x, Op) and x.kind == "barrier")]
    position = loops[0]
    loop: LoopN = items[position]
    if any(isinstance(x, LoopN) for x in loop.body):
        return items
    issued = list(loop.body)
    real = [op for op in issued if op.kind != "barrier"]
    offsets = _offsets(real, bufs)
    low, high = min(offsets), max(offsets)
    for op, offset in zip(real, offsets):
        op.window = offset              # role-local; normalized once roles are merged
    pre_counts: Dict[Tuple[str, int], int] = {}
    for x in items[:position]:
        if isinstance(x, Op) and x.kind == "barrier":
            pre_counts[x.barrier] = pre_counts.get(x.barrier, 0) + 1
    loop.meta[role] = {"start": getattr(loop, "_start", 0), "pre": pre_counts}
    # Markers: an arrive follows the operation issued before it; a sync gates the next one.
    statements = [op for _o, _i, op in sorted(((-o, i, op) for i, (op, o) in enumerate(zip(real, offsets))),
                                              key=lambda e: (e[0], e[1]))]
    for i, op in enumerate(issued):
        if op.kind != "barrier":
            continue
        if op.barrier[0] == "arrive":
            before = next((x for x in reversed(issued[:i]) if x.kind != "barrier"), None)
            if before is None:
                raise Refusal("BARRIER_UNSUPPORTED", "%s: arrive before any operation of the iteration" % role)
            op.window = before.window
            statements.insert(statements.index(before) + 1, op)
        else:
            gated = next((x for x in issued[i + 1:] if x.kind != "barrier"), None)
            if gated is None:
                raise Refusal("BARRIER_UNSUPPORTED", "%s: sync after every operation of the iteration" % role)
            op.output = gated.name   # the operation this wait releases
    loop.issue_order[role] = [op.name for op in issued if not (op.kind == "barrier" and op.barrier[0] == "sync")]
    loop.body = [op for op in statements]
    loop._syncs = [op for op in issued if op.kind == "barrier" and op.barrier[0] == "sync"]  # type: ignore[attr-defined]
    items = [x for x in items[:position] if not (isinstance(x, Op) and x.kind == "barrier")] + [loop] + \
        [x for x in items[position + 1:] if not (isinstance(x, Op) and x.kind == "barrier")]
    position = items.index(loop)
    if high == low:
        return items
    if high - low != 1:
        raise Refusal("PIPELINE_DEPTH_UNSUPPORTED", "%s: operations span %d iterations" % (role, high - low + 1))
    ahead = [_signature(op, bufs) for op in real if op.window == high and op.kind == "gemm"]
    behind = [_signature(op, bufs) for op in real if op.window == low and op.kind == "gemm"]
    pre, post = items[:position], items[position + 1:]
    pre_gemms = [i for i, x in enumerate(pre) if isinstance(x, Op) and x.kind == "gemm"]
    if not ahead or not pre_gemms:
        raise Refusal("PIPELINE_PEEL_UNSUPPORTED", "%s: no peeled first iteration to match" % role)
    peel = pre[pre_gemms[0]:]
    if [_signature(x, bufs) for x in peel if isinstance(x, Op) and x.kind == "gemm"] != ahead \
            or any(isinstance(x, LoopN) or x.kind in ("load", "store") for x in peel):
        raise Refusal("PIPELINE_PEEL_UNSUPPORTED", "%s: the operations before the loop are not its first iteration" % role)
    post_gemms = [i for i, x in enumerate(post) if isinstance(x, Op) and x.kind == "gemm"]
    if not behind or not post_gemms:
        raise Refusal("PIPELINE_PEEL_UNSUPPORTED", "%s: no drained last iteration to match" % role)
    drain = post[:post_gemms[len(behind) - 1] + 1]
    if [_signature(x, bufs) for x in drain if isinstance(x, Op) and x.kind == "gemm"] != behind \
            or any(isinstance(x, LoopN) or x.kind in ("load", "store") for x in drain):
        raise Refusal("PIPELINE_PEEL_UNSUPPORTED", "%s: the operations after the loop are not its last iteration" % role)
    folded = len(peel) + len(drain) - sum(1 for o in offsets if o in (high, low))
    notes.append("%s: first iteration peeled and last drained in the source; translated as %d uniform iterations "
                 "(%d peeled operations folded%s)" % (role, loop.trips + 1, len(peel) + len(drain),
                                                   "" if not folded else ", %+d against the loop body" % folded))
    loop.trips += 1
    return pre[:pre_gemms[0]] + [loop] + post[len(drain):]


# --------------------------------------------------------------------------- structuring

def _actor_names(walked: List[Tuple[Optional[Tuple[int, int]], Any]]) -> Dict[Tuple[int, int], str]:
    intervals: List[Tuple[int, int]] = []
    for actor, _item in walked:
        if actor is not None and actor not in intervals:
            intervals.append(actor)
    names: Dict[Tuple[int, int], str] = {}
    consumers = 0
    for interval in sorted(intervals):
        flat: List[Op] = []
        for actor, item in walked:
            if actor == interval:
                flat.extend(item.body if isinstance(item, LoopN) else [item])
        if flat and all(op.kind == "load" for op in flat if isinstance(op, Op)):
            names[interval] = "producer" if "producer" not in names.values() else "producer%d" % len(names)
        else:
            names[interval] = "consumer" if consumers == 0 else "consumer%d" % consumers
            consumers += 1
    return names


def _tag(item: Any, actor: str) -> Any:
    if isinstance(item, Op):
        item.actor = actor
        return item
    for attr in ("body", "prologue", "epilogue"):
        for x in getattr(item, attr):
            _tag(x, actor)
    return item


def _rename_axis(items: List[Any], old: str, new: str) -> None:
    for op in items:
        if isinstance(op, LoopN):
            _rename_axis(op.body + op.prologue + op.epilogue, old, new)
            continue
        for attr in ("src", "dst"):
            value = getattr(op, attr)
            if isinstance(value, Slice):
                setattr(op, attr, Slice(value.tensor, tuple(
                    ("tile", new) if item == ("tile", old) else
                    (("pick", tuple(new if a == old else a for a in item[1])) if item[0] == "pick" else item)
                    for item in value.items)))


def _structure(walked: List[Tuple[Optional[Tuple[int, int]], Any]], walker: _Walker) -> Tuple[List[Any], Tuple[str, ...]]:
    actors = {actor for actor, _ in walked if actor is not None}
    if not actors:
        items = [item for _a, item in walked]
        for item in items:
            if isinstance(item, LoopN):
                _offsets_into_windows(item, walker.bufs)
        return items, ()
    names = _actor_names(walked)
    shared = [item for actor, item in walked if actor is None]
    if shared:
        raise Refusal("THREAD_PARTITION_UNSUPPORTED", "work outside every role of a warp-specialized kernel")
    streams: "OrderedDict[str, List[Any]]" = OrderedDict()
    for actor, item in walked:
        streams.setdefault(names[actor], []).append(_tag(item, names[actor]))
    for role in list(streams):
        streams[role] = _reroll(streams[role], role, walker.bufs, walker.notes)
    loops = {role: [x for x in items if isinstance(x, LoopN)] for role, items in streams.items()}
    if any(len(v) > 1 for v in loops.values()):
        raise Refusal("WS_LOOP_STRUCTURE_UNSUPPORTED", "a role runs more than one loop: %s"
                      % {k: [l.name for l in v] for k, v in loops.items() if len(v) > 1})
    with_loop = [role for role, v in loops.items() if v]
    if not with_loop:
        return [x for items in streams.values() for x in items], tuple(streams)
    trips = {loops[role][0].trips for role in with_loop}
    if len(trips) != 1:
        raise Refusal("WS_LOOP_STRUCTURE_UNSUPPORTED", "role loops run different iteration counts %s" % sorted(trips))
    first = loops[with_loop[0]][0]
    merged = LoopN(first.name, first.trips, None)
    syncs: List[Op] = []
    for role, items in streams.items():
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
        merged.issue_order.update(loop.issue_order)
        merged.meta.update(loop.meta)
        syncs.extend(getattr(loop, "_syncs", []))
        if loop.name != merged.name:
            _rename_axis(loop.body, loop.name, merged.name)
    body_ops = [op for op in merged.body if isinstance(op, Op)]
    if body_ops:
        low = min(op.window for op in body_ops)
        for op in body_ops:
            op.window -= low
    _pair_barriers(merged, syncs, walker.notes)
    rings = [walker.bufs[n].slots for op in merged.body if isinstance(op, Op) for n in _writes(op) if walker.bufs[n].slots]
    merged.stages = max([merged.stages or 0] + rings) or 1
    return [merged], tuple(streams)


def _pair_barriers(loop: LoopN, syncs: List[Op], notes: List[str]) -> None:
    """Each named-barrier generation pairs one arrive with one sync of the same barrier.

    Counting the events a role issues before its loop aligns the generations; the
    resulting ``after`` constraint releases the gated operation ``distance`` logical
    iterations after the arrive.
    """

    arrives = [op for op in loop.body if isinstance(op, Op) and op.kind == "barrier"]
    by_name = {op.name: op for op in loop.body if isinstance(op, Op)}
    ids = sorted({op.barrier[1] for op in arrives} | {op.barrier[1] for op in syncs})
    for barrier in ids:
        a = [op for op in arrives if op.barrier[1] == barrier]
        s = [op for op in syncs if op.barrier[1] == barrier]
        if len(a) != 1 or len(s) != 1 or a[0].actor == s[0].actor:
            raise Refusal("BARRIER_UNSUPPORTED", "named barrier %d: %d arrives and %d syncs per iteration"
                          % (barrier, len(a), len(s)))
        arrive, sync = a[0], s[0]
        meta_a, meta_s = loop.meta[arrive.actor], loop.meta[sync.actor]
        shift = (meta_a["pre"].get(("arrive", barrier), 0) - meta_a["start"]) \
            - (meta_s["pre"].get(("sync", barrier), 0) - meta_s["start"])
        gated = by_name[sync.output]
        distance = shift + gated.window - arrive.window
        if distance < 0:
            raise Refusal("BARRIER_UNSUPPORTED", "named barrier %d releases an earlier iteration" % barrier)
        loop.hints.append((arrive.name, gated.name, distance))
        notes.append("named barrier %d: %s waits for %s's arrive (%d iteration%s later)"
                     % (barrier, gated.name, arrive.actor, distance, "" if distance == 1 else "s"))


def _offsets_into_windows(loop: LoopN, bufs: Dict[str, Buf]) -> None:
    body = [op for op in loop.body if isinstance(op, Op)]
    if len(body) != len(loop.body):
        return
    offsets = _offsets(body, bufs)
    low = min(offsets) if offsets else 0
    for op, offset in zip(body, offsets):
        op.window = offset - low


def _mark_carried(items: List[Any], bufs: Dict[str, Buf]) -> None:
    """Register buffers whose value flows from one iteration of a loop into the next."""

    for item in items:
        if not isinstance(item, LoopN):
            continue
        _mark_carried(item.body, bufs)
        written = {n for op in item.body if isinstance(op, Op) for n in _writes(op)}
        seen: set = set()
        for op in item.body:
            if not isinstance(op, Op):
                continue
            for name in _reads(op):
                if name not in seen and name in written and bufs[name].storage == "register":
                    bufs[name].carried = True
            seen.update(_writes(op))


def _ssa(items: List[Any], bufs: Dict[str, Buf]) -> None:
    """Give every extra write of a non-carried register buffer in a loop body its own version."""

    for item in items:
        if not isinstance(item, LoopN):
            continue
        _ssa(item.body, bufs)
        current: Dict[str, str] = {}
        count: Dict[str, int] = {}
        for op in item.body:
            if not isinstance(op, Op):
                continue
            rename = lambda n: current.get(n, n)
            op.inputs = tuple(rename(n) for n in op.inputs)
            op.row_inputs = tuple(rename(n) for n in op.row_inputs)
            if isinstance(op.src, str):
                op.src = rename(op.src)
            for name in _writes(op):
                base = bufs[name]
                if base.carried or base.storage != "register":
                    continue
                count[name] = count.get(name, 0) + 1
                if count[name] == 1:
                    continue
                version = "%s__v%d" % (name, count[name] - 1)
                bufs.setdefault(version, replace(base, name=version))
                if op.output == name:
                    op.output = version
                elif op.dst == name:
                    op.dst = version
                current[name] = version


def _apply_splits(items: List[Any], splits: Dict[str, Tuple[str, str, int]]) -> None:
    """Picks recorded before a grid axis was split refer to both of its parts."""

    if not splits:
        return
    for op in items:
        if isinstance(op, LoopN):
            _apply_splits(op.body + op.prologue + op.epilogue, splits)
            continue
        for attr in ("src", "dst"):
            value = getattr(op, attr)
            if not isinstance(value, Slice):
                continue
            new_items = []
            for item in value.items:
                if item[0] == "tile" and item[1] in splits:
                    raise Refusal("INDEX_UNSUPPORTED", "%s tiles grid axis %s, which is also split" % (op.name, item[1]))
                if item[0] == "pick":
                    axes: List[str] = []
                    for axis in item[1]:
                        axes.extend((splits[axis][0], splits[axis][1]) if axis in splits else (axis,))
                    item = ("pick", tuple(axes))
                new_items.append(item)
            setattr(op, attr, Slice(value.tensor, tuple(new_items)))


def translate(capture: Capture, bindings: Mapping[str, int]) -> Program:
    walker = _Walker(capture.planned, capture, bindings)
    walked = walker.walk()
    if walker.thread_extent is None:
        raise Refusal("LAUNCH_UNSUPPORTED", "no threadIdx.x binding in the planned kernel")
    if walker.thread_extent != capture.device.threads[0]:
        walker.notes.append("planned threadIdx.x=%d, device kernel threadIdx.x=%d; the device value is used"
                            % (walker.thread_extent, capture.device.threads[0]))
    items, actors = _structure(walked, walker)
    _apply_splits(items, walker.splits)
    _mark_carried(items, walker.bufs)
    _ssa(items, walker.bufs)
    order = {"blockIdx.x": 0, "blockIdx.y": 1, "blockIdx.z": 2}
    grid: "OrderedDict[str, int]" = OrderedDict()
    for _var, name, extent in sorted(walker.grid, key=lambda e: order.get(walker.grid_tags.get(e[0], ""), 9)):
        split = walker.splits.get(name)
        if split:
            hi, lo, factor = split
            grid[lo] = factor
            grid[hi] = extent // factor
        else:
            grid[name] = extent
    for name, tensor in walker.tensors.items():
        if tensor.view is not None:
            walker.notes.append("%s reads block %d of %d of %s dim %d (re-indexed declaration of the same bytes)"
                                % (name, tensor.view[2], tensor.view[1], tensor.source, tensor.view[0]))
    return Program(grid, capture.device.thread_count, walker.tensors, walker.bufs, items, actors,
                   walker.ws or bool(actors), walker.notes, walker.bindings)
