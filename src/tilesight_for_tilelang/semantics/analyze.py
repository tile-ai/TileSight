"""Interpret the planned statement tree in scoped semantic contexts."""

from __future__ import annotations
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from ..capture import Capture
from ..errors import Refusal
from .contracts import Buf, CtaTrips, LoopN, Op, Slice, Tensor
from .contracts import ElementDefinition, ElementStatement, StatementNode, ThreadDomain, SourceBuffer, ParticipationDomain, AccessFact, ValueProjection
from .accesses import bind_accesses, access_mode, require_full_region, full_element_coverage, require_element_bounds, linear_footprint, storage_compatible, freeze_slice
from .context import ExpressionContext as _Env
from .expression_domains import ExpressionDomains, DefinitionConsumers
from .loops import LoopState, escaped_scalars, refers, scalar_writes
from .structure import extract_structure
from .provenance import stamp_outputs
from .collector import EventCollector, freeze
from .contracts import LoopOccurrence, BarrierDeclaration
from .operations import _SYNC_CALLS, _REGION_CALLS, _dtype, _elements, _op_name, _count_ops, TILE_FAMILIES, validate_expression, boolean_flag, gemm_clear, call_facts
from .source_loops import source_loop


def _tvm():
    from tilelang import tvm
    return tvm


def _tirx():
    return _tvm().tirx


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


@dataclass
class _Region:
    buffer: Any
    mins: Tuple[Any, ...]
    extents: Tuple[int, ...]


class _Walker:
    def __init__(self, func: Any, capture: Capture, bindings: Mapping[str, Any], *, progress=None) -> None:
        self.tirx = _tirx()
        self.func = func
        self.structure = extract_structure(func.body)
        self.progress = progress
        if progress is not None:
            progress.source_tree(self.structure)
        self.capture = capture
        contents = {name: value for name, value in bindings.items() if not isinstance(value, int)}
        bindings = {name: value for name, value in bindings.items() if isinstance(value, int)}
        free = self._free_vars(func)
        unbound = sorted(name for name in free if name not in bindings)
        if unbound:
            raise Refusal("UNBOUND_SYMBOL", "bind the shape symbols %s" % ", ".join(unbound))
        scalars = {p.name: p for p in func.params if p not in func.buffer_map and str(p.dtype).startswith("int")
                   and p.name in bindings and p.name not in free}
        free.update(scalars)
        self.env = _Env({var: int(bindings[var.name]) for var in free.values()})
        self.bindings = tuple(sorted((name, int(bindings[name])) for name in free))
        for param in func.params:
            buffer = func.buffer_map.get(param)
            if buffer is None or buffer.name not in contents:
                continue
            shape = tuple(self.env.const(d, "shape of %s" % buffer.name) for d in buffer.shape)
            value = contents[buffer.name]
            if isinstance(value, Mapping) and set(value) == {"fill"}:
                self.env.contents[buffer.data] = (shape, ("fill", value["fill"]))
            elif isinstance(value, (list, tuple)) and len(value) == _elements(shape):
                self.env.contents[buffer.data] = (shape, tuple(value))
            else:
                raise Refusal("BINDING_INVALID", "contents of %s must be %d values or {'fill': v}"
                              % (buffer.name, _elements(shape)))
            self.bindings += (("%s[...]" % buffer.name, "declared contents"),)
        self.grid: List[Tuple[Any, str, int]] = []
        self.grid_tags: Dict[Any, str] = {}
        self.splits: Dict[str, Tuple[str, str, int]] = {}
        self.thread_var: Any = None
        self.thread_extent: Optional[int] = None
        self.tensors: Dict[str, Tensor] = {}
        self.views: Dict[str, List[Any]] = {}       # tensor -> boxes read through view declarations
        self.whole: set = set()                      # tensors read through their own declaration
        self.loop_extents: Dict[Any, int] = {}
        self.bufs: Dict[str, Buf] = {}
        self.loop_vars: Dict[Any, str] = {}
        self.loop_stack: List[Any] = []
        self.ws = False
        self.notes: List[str] = []
        self.counter = 0
        self.split_vars: Dict[str, Any] = {}
        self.thread_select: Optional[Tuple[int, int, int]] = None   # threads chosen by a predicate: first, step, count
        self.lane_origin: Dict[Any, Tuple[Any, int, str]] = {}      # split lane -> the lane it was split from
        self.data_vars = self._data_vars(func)
        self.env.data_buffers = set(self.data_vars)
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
            if not (isinstance(node, tirx.Call) and _op_name(node) in _REGION_CALLS):
                return
            # Discovery visits syntactically dead branches too. Leave malformed
            # candidates to the reachable schema validator, not Python indexing.
            if len(node.args) < 3 or not isinstance(node.args[0], tirx.BufferLoad) \
                    or len(node.args) != len(node.args[0].indices) + 2:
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
        name = self._name(buffer)
        if name not in self.tensors:
            shape = tuple(self.env.const(dim, "shape of %s" % name) for dim in buffer.shape)
            squeeze = tuple(d for d, extent in enumerate(shape) if extent == 1 and len(shape) > 1)
            kept = tuple(extent for d, extent in enumerate(shape) if d not in squeeze)
            self.tensors[name] = Tensor(name, kept, _dtype(buffer.dtype), squeeze, name, origin=self._source_buffer(buffer))
        elif not storage_compatible(self.tensors[name].origin, self._source_buffer(buffer)):
            raise Refusal("ACCESS_ALIAS_UNSUPPORTED", "%s has incompatible global storage declarations" % name)
        return self.tensors[name]

    def _name(self, buffer: Any) -> str:
        """Unique name per buffer object: TVMScript prints same-named buffers as ``x``, ``x_1``, ..."""

        if not hasattr(self, "names"):
            self.names = {}
        name = self.names.get(buffer.data)
        if name is None:
            taken = set(self.names.values()) | set(getattr(self, "bufs", {})) | set(getattr(self, "tensors", {}))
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
            if existing.origin is not None and not storage_compatible(existing.origin, self._source_buffer(buffer)):
                raise Refusal("ACCESS_ALIAS_UNSUPPORTED", "%s has incompatible declarations of the same physical storage" % name)
            return existing
        record = Buf(name, storage, shape, _dtype(buffer.dtype), slots, base=unique, origin=self._source_buffer(buffer))
        self.bufs[name] = record
        return record

    def _source_buffer(self, buffer: Any) -> SourceBuffer:
        return SourceBuffer("buffer:" + self._name(buffer), self._scope(buffer), _dtype(buffer.dtype),
                            tuple(self.env.const(d, "source buffer shape") for d in buffer.shape),
                            tuple(str(self.env.subst(d)) for d in buffer.strides),
                            str(self.env.subst(buffer.elem_offset)), data=buffer.data)

    def _check_storage_layout(self, buffer):
        shape = tuple(self.env.const(d, "storage shape") for d in buffer.shape)
        stride, expected = 1, []
        for size in reversed(shape):
            expected.insert(0, stride)
            stride *= size
        declared = tuple(self.env.const(d, "storage stride") for d in buffer.strides)
        if declared and declared != tuple(expected):
            raise Refusal("ACCESS_LAYOUT_UNSUPPORTED", "%s has non-contiguous declared strides" % buffer.name)
        self.env.const(buffer.elem_offset, "storage element offset")

    def _participation(self, actor, lanes=()) -> ParticipationDomain:
        predicates = tuple(getattr(self, "path_predicates", ()))
        predicate = getattr(self, "_access_predicate", None)
        if predicate is not None:
            predicates += (predicate,)
        guards = tuple(getattr(self, "_access_guards", ()))
        original_guards = tuple(original for original, _resolved in guards)
        resolved_guards = tuple(resolved for _original, resolved in guards)
        return ParticipationDomain(
            tuple(tree.source.node_id for tree, _start in getattr(self, "loop_sites", ())),
            tuple((name, size) for _var, name, size in getattr(self, "grid", ())),
            tuple((str(var), size, kind) for var, size, kind in lanes),
            actor or (0, getattr(self, "thread_extent", None) or 1),
            getattr(self, "thread_select", None), tuple(str(p) for p in predicates + original_guards),
            tuple(lanes), tuple(getattr(self, "grid", ())), predicates + resolved_guards,
            guards + tuple(getattr(self, "_source_guards", ())),
            getattr(self, "thread_var", None),
            tuple(getattr(self, "_lane_coordinates", ())))

    def _evaluation_scope(self, actor):
        """Definition/use scope identity, without statement identity."""
        if hasattr(self, "_invocation_evaluation_scope"):
            return self._invocation_evaluation_scope
        return (tuple(tree.source.node_id for tree, _start in getattr(self, 'loop_sites', ())),
                actor or (0, getattr(self, 'thread_extent', None) or 1),
                getattr(self, 'thread_select', None),
                tuple(str(p) for p in getattr(self, 'path_predicates', ())),
                tuple(str(g[1]) for g in getattr(self, '_element_guards',
                                               getattr(self, '_access_guards', ()))))

    def _definition_consumers(self):
        if not hasattr(self, '_definition_ownership'):
            self._definition_ownership = DefinitionConsumers()
        return self._definition_ownership

    def _external_definition_use(self, expression):
        if expression is not None:
            self._definition_consumers().observe(self.env.definition_refs(expression), external=True)

    def _access(self, buffer, value, mode, indices, extents, actor, lanes=(), *, proof="full_region",
                executed=None, footprint=None, coverage="full", original_indices=None, predicate=None):
        source = getattr(self, "_source", None)
        size = _elements(extents)
        original = tuple(indices if original_indices is None else original_indices)
        normalized = tuple(self.env.symbolic(i) for i in indices)
        domain = self._participation(actor, lanes)
        if predicate is not None:
            domain = replace(domain, predicates=domain.predicates + (str(predicate),),
                             predicate_expressions=domain.predicate_expressions + (self.env.subst(predicate),),
                             guard_facts=domain.guard_facts + ((predicate, self.env.subst(predicate)),))
        return AccessFact(self._source_buffer(buffer), value, mode, tuple(str(i) for i in original),
                          tuple(str(i) for i in normalized), tuple(extents), domain, coverage, proof,
                          size if executed is None else executed, size if footprint is None else footprint,
                          (source,) if source is not None else (), " && ".join(domain.predicates) or None,
                          original, normalized, domain.predicate_expressions)

    def _region_access(self, region, value, mode, actor):
        stage = getattr(self, "stage_kind", {}).get(self._name(region.buffer))
        return self._access(region.buffer, value, mode, region.mins, region.extents, actor,
                            proof="global_tile_projection" if self._scope(region.buffer) == "global" else
                                  ("single_slot_full_region" if stage else "full_region"))

    def _logical_access(self, buf, mode, actor, lanes=()):
        source = getattr(self, "_source", None)
        origin = buf.origin or SourceBuffer("synthetic:" + buf.base, buf.storage, buf.dtype, buf.shape, synthetic=True)
        domain = self._participation(actor, lanes)
        return AccessFact(origin, buf.name, mode, tuple("0" for _ in buf.shape),
                          tuple("0" for _ in buf.shape), buf.shape, domain,
                          "full", "synthetic_full_tile" if origin.synthetic else "logical_full_tile",
                          _elements(buf.shape), _elements(buf.shape), (source,) if source is not None else (),
                          " && ".join(domain.predicates) or None, predicate_expressions=domain.predicate_expressions)

    def _unique(self, base: str) -> str:
        self.counter += 1
        return "%s_%d" % (base, self.counter)

    # -- regions and indices -----------------------------------------------------

    def _region(self, expr: Any) -> _Region:
        tirx = self.tirx
        if isinstance(expr, tirx.Call) and _op_name(expr) in _REGION_CALLS:
            load = expr.args[0]
            extents = tuple(self.env.const(e, "region extent") for e in expr.args[2:])
            return _Region(load.buffer, tuple(load.indices), extents)
        if isinstance(expr, tirx.BufferLoad):
            return _Region(expr.buffer, tuple(expr.indices), tuple(1 for _ in expr.indices))
        raise Refusal("REGION_UNSUPPORTED", "operand %s is not a buffer region" % type(expr).__name__)

    def _axis_vars(self) -> List[Any]:
        return [var for var, _name, _extent in self.grid] + list(self.loop_vars) + list(self.split_vars.values())

    def _axis_name(self, var: Any) -> str:
        for gvar, name, _extent in self.grid:
            if gvar.same_as(var):
                return name
        for lvar, name in self.loop_vars.items():
            if lvar.same_as(var):
                return name
        for name, svar in self.split_vars.items():
            if svar.same_as(var):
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

    def _split_axes(self, expr: Any) -> Any:
        """``by // c`` and ``by % c`` of a grid axis become the two axes of its split."""

        tirx = self.tirx
        problems: List[Refusal] = []

        def post(node):
            if isinstance(node, (tirx.FloorDiv, tirx.FloorMod)) and isinstance(node.b, tirx.IntImm) \
                    and isinstance(node.a, tirx.Var) and self._grid_entry(node.a) is not None:
                _var, name, extent = self._grid_entry(node.a)
                factor = int(node.b.value)
                try:
                    if factor <= 1 or extent % factor:
                        raise Refusal("INDEX_UNSUPPORTED", "%d does not divide grid axis %s" % (factor, name))
                    hi, lo = self._split(name, factor)
                except Refusal as refusal:       # raising inside a TVM callback would surface as RuntimeError
                    problems.append(refusal)
                    return None
                key = hi if isinstance(node, tirx.FloorDiv) else lo
                if key not in self.split_vars:
                    self.split_vars[key] = tirx.Var(key, node.a.dtype)
                return self.split_vars[key]
            return None

        result = tirx.stmt_functor.ir_transform(tirx.Evaluate(expr), None, post,
                                                ["tirx.FloorDiv", "tirx.FloorMod"]).value
        if problems:
            raise problems[0]
        return result

    def _view(self, base: Tensor, box: List[Optional[Tuple[str, int, int]]], what: str) -> str:
        """Re-declaration of part of ``base``, the same bytes re-indexed. ``box`` has one entry per source
        dimension: None (whole), ``("range", start, length)`` or ``("blocks", m, h)`` (block ``h`` of every
        ``m`` equal blocks). The cache model sees each view as its own tensor, so views of one tensor
        must be identical or disjoint, and the tensor is not also read whole."""

        source = self._source_shape(base)
        box = tuple(box)
        boxes = self.views.setdefault(base.name, [])
        if box not in boxes:
            if base.name in self.whole or "flat" in boxes or any(
                    not any(_disjoint(a, b, self.env.const(source[d], "shape")) for d, (a, b) in enumerate(zip(box, other)))
                    for other in boxes if other != "flat"):
                self._overlap(base.name)
            boxes.append(box)
        parts, shape, squeeze = [], [], list(base.squeeze)
        for dim, extent in enumerate(source):
            spec = box[dim] if dim < len(box) else None
            if dim in base.squeeze:
                continue
            kept = dim - sum(1 for d in base.squeeze if d < dim)
            full = self.env.const(extent, "shape")
            if spec is None:
                shape.append(full)
            elif spec[0] == "blocks":
                parts.append("%d.%d" % (kept, spec[2]))
                shape.append(full // spec[1])
            elif spec[0] == "cell":
                parts.append("%d[%d]" % (kept, spec[1]))
                shape.append(1)
            elif spec[2] == 1:
                parts.append("%d[%d]" % (kept, spec[1]))
                squeeze.append(dim)
            else:
                parts.append("%d[%d:%d]" % (kept, spec[1], spec[1] + spec[2]))
                shape.append(spec[2])
        name = "%s@%s" % (base.name, ",".join(parts))
        if name not in self.tensors:
            self.tensors[name] = Tensor(name, tuple(shape) or (1,), base.dtype, tuple(sorted(squeeze)), base.name,
                                        ("box", box), base.origin)
        return name

    def _flat(self, base: Tensor, what: str) -> Tensor:
        """``base`` as one dimension of all its elements (row-major): the same bytes, re-indexed."""

        boxes = self.views.setdefault(base.name, [])
        if "flat" not in boxes:
            if base.name in self.whole or boxes:
                self._overlap(base.name)
            boxes.append("flat")
        name = base.name + "@flat"
        if name not in self.tensors:
            self.tensors[name] = Tensor(name, (_elements(base.shape),), base.dtype, (), base.name, ("flat",), base.origin)
        return self.tensors[name]

    def _pick_range(self, index: Any, what: str) -> Tuple[Tuple[str, ...], int, int]:
        """Axes of a single-element index and the contiguous index range they cover (start, length)."""

        index = self._split_axes(self.env.symbolic(index))
        terms = _affine(index, self._axis_vars())
        if terms is None or not terms[0]:
            raise Refusal("INDEX_UNSUPPORTED", "%s: index %s is not an axis pick" % (what, index))
        extents = []
        for var, coeff in terms[0].items():
            extent = self._axis_extent(var)
            if extent is None:
                raise Refusal("INDEX_UNSUPPORTED", "%s: pick by %s, whose extent varies by CTA" % (what, var))
            extents.append((coeff, extent, var))
        extents.sort(key=lambda e: e[0])
        stride = 1
        for coeff, extent, _var in extents:
            if coeff != stride:
                raise Refusal("INDEX_UNSUPPORTED", "%s: index %s is not a contiguous pick" % (what, index))
            stride *= extent
        axes: List[str] = []
        for _coeff, _extent, var in reversed(extents):
            name = self._axis_name(var)
            split = self.splits.get(name)
            axes.extend((split[0], split[1]) if split else (name,))
        return tuple(axes), terms[1], stride

    def _axis_extent(self, var: Any) -> Optional[int]:
        entry = self._grid_entry(var)
        if entry is not None:
            return entry[2]
        for name, svar in self.split_vars.items():
            if svar.same_as(var):
                for hi, lo, factor in self.splits.values():
                    if name == lo:
                        return factor
                    if name == hi:
                        return next(e for _v, n, e in self.grid if self.splits.get(n, (None,))[0] == hi) // factor
        for lvar, extent in self.loop_extents.items():
            if lvar.same_as(var):
                return extent
        return None                                  # a CTA-dependent loop: its tiles follow the work groups

    def _source_shape(self, tensor: Tensor) -> Tuple[int, ...]:
        shape = list(tensor.shape)
        for d in tensor.squeeze:
            shape.insert(d, 1)
        return tuple(shape)

    def _whole(self, base: Tensor, what: str) -> None:
        if self.views.get(base.name) and base.name not in self.whole:
            self._overlap(base.name)
        self.whole.add(base.name)

    def _overlap(self, tensor: str) -> None:
        note = ("%s is read through overlapping declarations (whole, views or flat); the cache model treats them as "
                "separate tensors, so reuse between them is not modeled and DRAM traffic may be overestimated" % tensor)
        if note not in self.notes:
            self.notes.append(note)

    def _slice(self, region: _Region, tile_shape: Tuple[int, ...], what: str) -> Slice:
        """Global region -> tiled / picked / full dimensions of a tensor declaration.

        A region that covers block ``h`` of ``m`` equal blocks of each tile step
        (``start = c*axis + h*e`` with ``c = m*e``), or one fixed block
        (``start = h*e``), reads its own declaration of that block, a bijective
        re-indexing of the same bytes. A tile walked backwards
        (``start = (n-1)*e - e*axis``) covers the same tiles in reverse order.
        """

        self._check_storage_layout(region.buffer)
        base = self._declared_tensor(region.buffer)
        items: List[Any] = []
        tiled: List[int] = []
        box: List[Optional[Tuple[str, int, int]]] = [None] * len(region.mins)
        for dim, (start, extent) in enumerate(zip(region.mins, region.extents)):
            if dim in base.squeeze:
                if extent != 1 or self.env.const(start, "index") != 0:
                    raise Refusal("INDEX_UNSUPPORTED", "%s: unit dimension %d of %s is not at 0" % (what, dim, base.name))
                continue
            full = self.env.const(region.buffer.shape[dim], "shape")
            start = self._split_axes(self.env.symbolic(start))
            if extent == full and isinstance(start, self.tirx.IntImm) and int(start.value) == 0:
                items.append(("full",))
                tiled.append(extent)
                continue
            if extent == 1:
                axes, first, count = self._pick_range(start, what)
                if (first, count) != (0, full):
                    if first < 0 or first + count > full:
                        raise Refusal("INDEX_UNSUPPORTED", "%s: %s[dim %d] picks %d of %d at %d" % (what, base.name, dim, count, full, first))
                    box[dim] = ("range", first, count)
                items.append(("pick", axes))
                continue
            terms = _affine(start, self._axis_vars())
            if terms is not None and not terms[0] and 0 <= terms[1] and terms[1] + extent <= full:
                box[dim] = ("range", terms[1], extent)                  # one fixed range
                items.append(("full",))
                tiled.append(extent)
                continue
            if terms is None or len(terms[0]) != 1:
                raise Refusal("INDEX_UNSUPPORTED", "%s: %s[dim %d] starts at %s, not a tile" % (what, base.name, dim, start))
            (var, coeff), = terms[0].items()
            offset = terms[1]
            if coeff == extent:
                box[dim] = _tile_cover(offset, extent, self._axis_extent(var), full)
                items.append(("tile", self._axis_name(var)))
            elif coeff == -extent and offset == full - extent:
                items.append(("tile", self._axis_name(var)))
                note = "%s walks %s dim %d backwards; the same tiles are modeled in forward order" % (what, base.name, dim)
                if note not in self.notes:
                    self.notes.append(note)
            elif coeff % extent == 0 and offset % extent == 0 and 0 <= offset < coeff:
                box[dim] = ("blocks", coeff // extent, offset // extent)
                items.append(("tile", self._axis_name(var)))
            else:
                raise Refusal("INDEX_UNSUPPORTED", "%s: %s[dim %d] steps %d with tile %d at %d"
                              % (what, base.name, dim, coeff, extent, offset))
            tiled.append(extent)
        if tuple(e for e in tiled if e != 1) != tuple(e for e in tile_shape if e != 1):
            raise Refusal("INDEX_UNSUPPORTED", "%s: global tile %r does not match buffer %r" % (what, tuple(tiled), tile_shape))
        if not any(box):
            self._whole(base, what)
            return Slice(base.name, tuple(items))
        return Slice(self._view(base, box, what), tuple(items))

    # -- statements ----------------------------------------------------------------

    @contextmanager
    def _environment(self, context: _Env):
        parent = self.env
        self.env = context
        try:
            yield
        finally:
            self.env = parent

    def _branch(self, node: StatementNode, actor: Any, out: List[Any], parent: _Env, predicate=None) -> _Env:
        child = parent.fork()
        predicates = getattr(self, "path_predicates", ())
        self.path_predicates = predicates + ((predicate,) if predicate is not None else ())
        with self._environment(child), child.lexical_scope():
            try:
                self._stmt(node, actor, out)
            finally:
                self.path_predicates = predicates
        return child

    def walk(self) -> List[Tuple[Optional[Tuple[int, int]], Any]]:
        out: List[Tuple[Optional[Tuple[int, int]], Any]] = []
        self._stmt(self.structure, None, out)
        return out

    def _thread_domain(self, actor: Optional[Tuple[int, int]]) -> ThreadDomain:
        return ThreadDomain(*(actor if actor is not None else (0, self.thread_extent)))

    def _thread_interval(self, cond: Any, parent: ThreadDomain) -> Optional[ThreadDomain]:
        tirx = self.tirx
        if self.thread_var is None:
            return None
        lo, hi = parent.start, parent.stop

        def bound(expr: Any) -> Optional[ThreadDomain]:
            if isinstance(expr, tirx.And):
                a, b = bound(expr.a), bound(expr.b)
                if a is None or b is None:
                    return None
                return a.intersect(b.start, b.stop)
            if isinstance(expr, (tirx.LT, tirx.LE, tirx.GE, tirx.GT)):
                a, b = expr.a, expr.b
                if isinstance(a, tirx.Var) and a.same_as(self.thread_var) and isinstance(b, tirx.IntImm):
                    v = int(b.value)
                    limits = {tirx.LT: (lo, v), tirx.LE: (lo, v + 1), tirx.GE: (v, hi), tirx.GT: (v + 1, hi)}[type(expr)]
                    return parent.intersect(*limits)
                if isinstance(b, tirx.Var) and b.same_as(self.thread_var) and isinstance(a, tirx.IntImm):
                    v = int(a.value)
                    limits = {tirx.LT: (v + 1, hi), tirx.LE: (v, hi), tirx.GE: (lo, v + 1), tirx.GT: (lo, v)}[type(expr)]
                    return parent.intersect(*limits)
            return None

        return bound(self.env.subst(cond))

    def _events(self):
        if not hasattr(self, "event_collector"):
            self.event_collector = EventCollector()
        return self.event_collector

    def _event_domain(self, actor, lanes=(), predicate=None):
        domain = self._participation(actor, lanes)
        guards = tuple(getattr(self, "_element_guards", ()))
        if guards:
            domain = replace(domain, predicates=domain.predicates + tuple(str(raw) for raw, _value in guards),
                             predicate_expressions=domain.predicate_expressions + tuple(value for _raw, value in guards),
                             guard_facts=domain.guard_facts + guards)
        if predicate is not None:
            domain = replace(domain, predicates=domain.predicates + (str(predicate),),
                             predicate_expressions=domain.predicate_expressions + (predicate,))
        return domain

    @contextmanager
    def _evidence_loop(self, tree, start, extent, execution="temporal", selector=None):
        previous = getattr(self, "source_loop_context", ())
        extent = extent.expr if isinstance(extent, CtaTrips) else extent
        owner = source_loop(tree, start, extent, execution, selector)
        self.source_loop_context = previous + (owner,)
        try:
            yield owner
        finally:
            self.source_loop_context = previous

    @contextmanager
    def _event(self, node, actor, lanes=(), predicate=None, *, binding=False, force=False):
        previous = getattr(self, "current_source_event", None)
        index = None
        if force or node.kind in ("store", "evaluate") or binding and node.kind == "binding":
            index = self._events().reserve(node.source, node.kind, self._event_domain(actor, lanes, predicate),
                getattr(self, "source_loop_context", ()))
            self.current_source_event = (index, node.source)
        try:
            yield index
        finally:
            self.current_source_event = previous

    @contextmanager
    def _collection_site(self, node, actor, out, *, lanes=(), force=False):
        """Shared validation/event lifecycle, without structural dispatch."""
        start = len(out)
        previous = getattr(self, "_source", None)
        self._source = node.source
        progress = getattr(self, "progress", None)
        if progress is not None:
            progress.visit(node.source, "entered")
        try:
            with self._event(node, actor, lanes, force=force) as event_id:
                self._validate_site(node, actor, lanes)
                facts = None
                if node.kind == "evaluate" and isinstance(node.statement.value, self.tirx.Call) \
                        and _op_name(node.statement.value) in TILE_FAMILIES:
                    facts = replace(call_facts(node.statement.value, self.env),
                                    participation=self._participation(actor, lanes),
                                    owning_loops=tuple(getattr(self, "source_loop_context", ())))
                    if not hasattr(self, "call_sites"):
                        self.call_sites = []
                    self.call_sites.append((node.source, facts))
                    collector = self._events()
                    collector.events[event_id] = replace(collector.events[event_id], call=facts)
                yield event_id
                if facts is not None:
                    for _actor, item in out[start:]:
                        if isinstance(item, Op):
                            item.call_facts = facts
                if event_id is not None:
                    stamp_outputs(out[start:], node.source)
                    self._events().finish(event_id, out[start:])
        except Refusal as error:
            if progress is not None:
                progress.visit(node.source, "interrupted")
                progress.interrupt(error.payload(), node.source)
            raise
        else:
            if progress is not None:
                progress.visit(node.source, "completed")
        finally:
            self._source = previous
        stamp_outputs(out[start:], node.source)

    def _stmt(self, node: StatementNode, actor: Optional[Tuple[int, int]], out: List[Any]) -> None:
        with self._collection_site(node, actor, out):
            self._interpret_stmt(node, actor, out)

    def _check_expr(self, expression: Any, actor: Any, *, source=None, statement_call=False,
                    lanes=(), predicate=None) -> None:
        conditions = getattr(self, "path_predicates", ()) + ((predicate,) if predicate is not None else ())
        records = validate_expression(expression, self.env, source=source or getattr(self, "_source", None),
            loops=tuple(getattr(self, "loop_vars", {}).get(v, v.name) for v in getattr(self, "loop_stack", ())),
            loop_sources=tuple(tree.source for tree, _start in getattr(self, "loop_sites", ())),
            threads=actor, predicate=" && ".join(str(c) for c in conditions) or None, statement_call=statement_call)
        if records:
            if not hasattr(self, "effects"):
                self.effects = []
            records = tuple(replace(record, logical_lanes=tuple((str(v), n, kind) for v, n, kind in lanes),
                                    thread_selection=getattr(self, "thread_select", None)) for record in records)
            self.effects.extend(records)
            event = getattr(self, "current_source_event", None)
            current_source = source or getattr(self, "_source", None)
            if event is None or event[1] != current_source:
                event_id = self._events().reserve(current_source, "expression", self._event_domain(actor, lanes, predicate),
                                                  getattr(self, "source_loop_context", ()))
            else:
                event_id = event[0]
            self._events().effects(event_id, records)

    def _validate_site(self, node: StatementNode, actor: Any, lanes=(), predicate=None) -> None:
        stmt = node.statement
        fields = {"loop": ("min", "extent"), "branch": ("condition",), "binding": ("value",),
                  "assertion": ("condition",)}.get(node.kind, ())
        for field in fields:
            if node.kind != "binding":
                self._external_definition_use(getattr(stmt, field, None))
            self._check_expr(getattr(stmt, field, None), actor, source=node.source, lanes=lanes, predicate=predicate)
        if node.kind == "evaluate":
            self._external_definition_use(stmt.value)
            self._check_expr(stmt.value, actor, source=node.source, statement_call=True, lanes=lanes, predicate=predicate)
        if node.kind == "attribute" and str(stmt.attr_key) == "thread_extent":
            self._external_definition_use(stmt.value)
            self._check_expr(stmt.value, actor, source=node.source)

    def _check_store(self, stmt: Any, actor: Any, source=None, lanes=(), predicate=None) -> None:
        addresses = [getattr(stmt, "predicate", None), *stmt.indices]
        loads = []
        self.tirx.stmt_functor.post_order_visit(stmt.value, lambda n: loads.append(n)
            if isinstance(n, self.tirx.BufferLoad) else None)
        for load in loads:
            addresses.extend([*load.indices, getattr(load, "predicate", None)])
        for address in addresses:
            self._external_definition_use(address)
        for value in (stmt.value, getattr(stmt, "predicate", None), *stmt.indices):
            self._check_expr(value, actor, source=source, lanes=lanes, predicate=predicate)

    def _block_realize(self, node: StatementNode, actor: Any, out: List[Any]) -> None:
        stmt = node.statement
        block = stmt.block
        values = []
        for value in stmt.iter_values:
            self._external_definition_use(value)
            self._check_expr(value, actor)
            values.append(self.env.symbolic(value))
        if len(values) != len(block.iter_vars):
            raise Refusal("BLOCK_BINDING_UNSUPPORTED", "block axis/value count mismatch")
        with self.env.lexical_scope():
            for axis, value in zip(block.iter_vars, values):
                if int(axis.iter_type) != 0:  # TVM IterVar.DataPar
                    raise Refusal("BLOCK_BINDING_UNSUPPORTED", "only spatial block axes are supported")
                self.env.bind_value(axis.var, value)
            self._block_predicate(node, actor)
            predicate = self.env.subst(stmt.predicate)
            if not isinstance(predicate, self.tirx.IntImm):
                raise Refusal("BLOCK_PREDICATE_UNSUPPORTED", "unresolved block predicate: %s" % predicate)
            if bool(predicate):
                self._stmt(node.child("block"), actor, out)

    def _block_predicate(self, node, actor):
        self._external_definition_use(node.statement.predicate)
        self._check_expr(node.statement.predicate, actor, source=node.source)

    def _barrier_declaration(self, source, data, counts, actor):
        collector = self._events()
        if not isinstance(data, self.tirx.Var) or not hasattr(counts, "__iter__") \
                or isinstance(counts, (str, bytes)) or hasattr(counts, "items"):
            collector.declarations.append(BarrierDeclaration(source, data, (), self._participation(actor),
                tuple(getattr(self, "source_loop_context", ())), raw_annotation=freeze(counts),
                declaration_reason="barrier_declaration_shape_unresolved"))
            return
        storage_id = collector.barrier_storage_ids.get(data)
        if storage_id is None:
            # Reuse existing identities without allocating a new tile-buffer name.
            origins = [getattr(buffer, "origin", None) for buffers in
                       (getattr(self, "bufs", {}), getattr(self, "tensors", {})) for buffer in buffers.values()]
            origin = next((origin for origin in origins if origin is not None and origin.data is not None
                           and origin.data.same_as(data)), None)
            storage_id = origin.storage_id if origin is not None else \
                "barrier:%s:%d" % (source.node_id, len(collector.barrier_storage_ids))
            collector.barrier_storage_ids[data] = storage_id
        captured, values, reasons = [], [], []
        frozen_env = self.env.fork()
        for count in counts:
            try:
                resolved = frozen_env.subst(count, capture=True) if isinstance(count, self.tirx.PrimExpr) else count
                integer = int(resolved) if isinstance(resolved, (int, self.tirx.IntImm)) else None
                reason = "" if integer is not None else "not_constant_at_declaration"
            except Refusal as error:
                resolved, integer, reason = None, None, error.code
            captured.append(resolved)
            values.append(integer)
            reasons.append(reason)
        collector.declarations.append(BarrierDeclaration(source, data, tuple(counts), self._participation(actor),
            tuple(getattr(self, "source_loop_context", ())), storage_id, len(counts), tuple(captured),
            tuple(values), tuple(reasons)))

    def _interpret_stmt(self, node: StatementNode, actor: Optional[Tuple[int, int]], out: List[Any]) -> None:
        stmt = node.statement
        if node.kind == "sequence":
            with self.env.lexical_scope():
                for _role, child in node.children:
                    self._stmt(child, actor, out)
        elif node.kind == "block_realize":
            self._block_realize(node, actor, out)
        elif node.kind == "block":
            if getattr(stmt, "init", None) is not None:
                raise Refusal("BLOCK_INIT_UNSUPPORTED", "block initialization requires reduction-domain semantics")
            if getattr(stmt, "match_buffers", ()):
                raise Refusal("BLOCK_ALIAS_UNSUPPORTED", "block match-buffer aliases are not represented")
            self._block_declarations(node, actor)
            self._stmt(node.child("body"), actor, out)
        elif node.kind in ("declaration", "assertion"):
            if node.children:
                self._stmt(node.child("body"), actor, out)
        elif node.kind == "attribute":
            self._attr(node, actor, out)
        elif node.kind == "loop":
            self._for(node, actor, out)
        elif node.kind == "branch":
            self._if(node, actor, out)
        elif node.kind == "binding":
            if node.children:
                with self.env.lexical_scope():
                    self.env.bind_value(stmt.var, stmt.value, evaluation_scope=self._evaluation_scope(actor))
                    self._stmt(node.child("body"), actor, out)
            else:
                self.env.bind_value(stmt.var, stmt.value, evaluation_scope=self._evaluation_scope(actor))
        elif node.kind == "evaluate":
            self._evaluate(stmt.value, actor, out)
        elif node.kind == "store":
            self._store(stmt, actor, out)
        else:
            raise Refusal("STATEMENT_UNSUPPORTED", "no translation for %s" % type(stmt).__name__)

    def _block_declarations(self, node, actor):
        # Exact source annotation, deliberately not interpreted as a protocol.
        for key, value in (node.attribute("annotations", {}) or {}).items():
            if str(key) == "barrier_init":
                if hasattr(value, "items"):
                    for data, counts in value.items():
                        self._barrier_declaration(node.source, data, counts, actor)
                else:
                    self._events().declarations.append(BarrierDeclaration(node.source, None, (),
                        self._participation(actor), tuple(getattr(self, "source_loop_context", ())),
                        raw_annotation=freeze(value), declaration_reason="barrier_init_not_mapping"))

    def _bind_launch(self, tag: str, var: Any, extent: Any) -> None:
        if tag.startswith(("blockIdx", "threadIdx")):
            bound = self.env.const(extent, "launch extent %s" % tag)
            self.env.bind_range(var, _tvm().ir.Range.from_min_extent(0, bound))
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

    def _attr(self, node: StatementNode, actor: Any, out: List[Any]) -> None:
        stmt = node.statement
        key = str(stmt.attr_key)
        if key == "thread_extent":
            self._bind_launch(str(stmt.node.thread_tag), stmt.node.var, stmt.value)
        elif key == "kWarpSpecializationScope":
            self.ws = True
        self._stmt(node.child("body"), actor, out)

    def _for(self, tree: StatementNode, actor: Any, out: List[Any]) -> None:
        loop = tree.statement
        tirx = self.tirx
        if loop.kind == tirx.ForKind.THREAD_BINDING:
            self._bind_launch(str(loop.thread_binding.thread_tag), loop.loop_var, loop.extent)
            self._stmt(tree.child("body"), actor, out)
            return
        if self._element_nest(loop):
            self._parallel(tree, actor, out, validated=True)
            return
        start = self.env.const(loop.min, "loop start of %s" % loop.loop_var.name)
        extent = self._trips(loop)
        if isinstance(extent, int) and extent <= 0:
            return
        if loop.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED) \
                and scalar_writes(tree.child("body"), self.data_vars):
            raise Refusal("PARALLEL_STATE_UNSUPPORTED", "control-scalar state in a non-temporal loop is unsupported")
        if self._slot_select(tree, actor, out, start, extent):
            return
        annotations = {str(k): v for k, v in (loop.annotations or {}).items()}
        stages = annotations.get("tl_pipelined_num_stages")
        name = loop.loop_var.name
        if name in self.loop_vars.values():
            name = "%s_%d" % (name, self.counter + 1)
        self.loop_vars[loop.loop_var] = name
        if isinstance(extent, int):
            self.loop_extents[loop.loop_var] = extent
        state = LoopState(self.env, tree, start, extent)
        node = LoopN(name, extent, int(stages) if stages is not None else None, sources=(tree.source,))
        body: List[Any] = []
        self.loop_stack.append(loop.loop_var)
        if not hasattr(self, "loop_sites"):
            self.loop_sites = []
        self.loop_sites.append((tree, start))
        try:
            with self._environment(state.begin()), self._evidence_loop(tree, start, extent) as source_loop:
                if not hasattr(self, "loop_occurrences"):
                    self.loop_occurrences = []
                self.loop_occurrences.append(LoopOccurrence(source_loop, node))
                self._stmt(tree.child("body"), actor, body)
        finally:
            self.loop_stack.pop()
            self.loop_sites.pop()
        if any(a != actor for a, _item in body):
            raise Refusal("THREAD_PARTITION_UNSUPPORTED", "loop %s contains a role branch" % name)
        state.finish()
        node.body = [item for _a, item in body]
        node._start = start  # type: ignore[attr-defined]
        out.append((actor, node))

    def _trips(self, loop: Any) -> Any:
        """Constant trips, or trips that vary with the CTA index only (evaluated per CTA later)."""

        tirx = self.tirx
        extent = self.env.subst(loop.extent)
        if isinstance(extent, tirx.IntImm):
            return int(extent.value)
        free: List[Any] = []
        tirx.stmt_functor.post_order_visit(tirx.Evaluate(extent), lambda n: free.append(n) if isinstance(n, tirx.Var) else None)
        if free and all(self._grid_entry(v) is not None for v in free):
            return CtaTrips(extent)
        raise Refusal("UNBOUND_SYMBOL", "loop extent of %s is not constant: %s (bind the symbols it uses)"
                      % (loop.loop_var.name, extent))

    def work_units(self, loops: List["LoopN"]) -> Tuple[Tuple[Any, ...], Tuple[Tuple[str, int], ...]]:
        """Group CTAs by the trip counts of CTA-dependent loops; runs follow the linear block id (x fastest)."""

        tirx = self.tirx
        order = {"blockIdx.x": 0, "blockIdx.y": 1, "blockIdx.z": 2}
        axes = sorted(self.grid, key=lambda e: order.get(self.grid_tags.get(e[0], ""), 9))
        total = _elements(tuple(e for _v, _n, e in axes))
        if total > 1 << 22:
            raise Refusal("WORK_GROUPS_UNSUPPORTED", "%d CTAs with CTA-dependent trip counts" % total)
        tables = []
        for loop in loops:
            used = [i for i, (var, _n, _e) in enumerate(axes) if self._refers([loop.trips.expr], var)]
            cache: Dict[Tuple[int, ...], int] = {}
            tables.append((loop.name, loop.trips.expr, used, cache))
        groups: "OrderedDict[Tuple[int, ...], str]" = OrderedDict()
        runs: List[List[Any]] = []
        index = [0] * len(axes)
        for _ in range(total):
            key = []
            for _name, expr, used, cache in tables:
                coords = tuple(index[i] for i in used)
                if coords not in cache:
                    value = self.env.analyzer.simplify(tirx.stmt_functor.substitute(
                        expr, {axes[i][0]: tirx.IntImm(axes[i][0].dtype, c) for i, c in zip(used, coords)}))
                    if not isinstance(value, tirx.IntImm):
                        raise Refusal("UNBOUND_SYMBOL", "trip count %s is not constant per CTA" % expr)
                    cache[coords] = max(0, int(value.value))
                key.append(cache[coords])
            gid = groups.setdefault(tuple(key), "g%d" % len(groups))
            if runs and runs[-1][0] == gid:
                runs[-1][1] += 1
            else:
                runs.append([gid, 1])
            for i in range(len(axes)):              # x fastest
                index[i] += 1
                if index[i] < axes[i][2]:
                    break
                index[i] = 0
        work_groups = tuple((gid, tuple((name, n) for (name, _e, _u, _c), n in zip(tables, key)))
                            for key, gid in groups.items())
        return work_groups, tuple((gid, count) for gid, count in runs)

    def _slot_select(self, tree: StatementNode, actor: Any, out: List[Any], start: int, extent: Any) -> bool:
        """Collapse only a proven invariant selector that matches exactly one slot."""

        tirx = self.tirx
        loop = tree.statement
        if not isinstance(extent, int):
            return False
        body_tree = tree.child("body")
        body = [child for _role, child in body_tree.children] if body_tree.kind == "sequence" else [body_tree]
        var = loop.loop_var
        guarded = []
        for node in body:
            stmt = node.statement
            if not isinstance(stmt, tirx.IfThenElse) or stmt.else_case is not None or not isinstance(stmt.condition, tirx.EQ):
                return False
            # This is a speculative rewrite, not an execution traversal. Do not
            # append effects before the owning loop context exists or twice when
            # the rewrite fails. An effectful selector cannot be folded away.
            if validate_expression(stmt.condition, self.env, source=node.source):
                return False
            cond = stmt.condition
            if isinstance(cond.b, tirx.Var) and cond.b.same_as(var):
                selector = cond.a
            elif isinstance(cond.a, tirx.Var) and cond.a.same_as(var):
                selector = cond.b
            else:
                return False
            guarded.append((selector, node.child("then")))
        if not guarded:
            return False
        writes = scalar_writes(body_tree, self.data_vars)
        normalized = []
        for raw, _node in guarded:
            raw = tirx.stmt_functor.substitute(raw, self.env.vmap)
            if refers(raw, var):
                return False
            loads = []
            tirx.stmt_functor.post_order_visit(raw, lambda node: loads.append(node)
                if isinstance(node, tirx.BufferLoad) else None)
            if any(self._scope(load.buffer) != "local.var" or load.buffer.data in writes for load in loads):
                return False
            buffers = {load.buffer.data: load.buffer for load in loads}
            if escaped_scalars(body_tree, buffers, self.env.vmap):
                return False
            selector = self.env.subst(raw)
            if not (self.env.analyzer.can_prove(selector >= start)
                    and self.env.analyzer.can_prove(selector < start + extent)):
                return False
            normalized.append(selector)
        if any(not _tvm().ir.structural_equal(normalized[0], selector) for selector in normalized[1:]):
            return False
        entry, child = self.env, self.env.fork()
        with self._environment(child), child.lexical_scope(), \
                self._evidence_loop(tree, start, extent, "selected_slot", normalized[0]):
            child.bind_value(var, normalized[0])
            for _selector, stmt in guarded:
                self._stmt(stmt, actor, out)
        entry.merge_branches(tirx.const(True, "bool"), child, None)
        return True

    def _if(self, node: StatementNode, actor: Any, out: List[Any]) -> None:
        stmt = node.statement
        entry = self.env
        condition = entry.subst(stmt.condition)
        if self.thread_var is not None and self._refers([self.env.subst(stmt.condition)], self.thread_var) \
                and self._element_body(stmt.then_case) \
                and (stmt.else_case is None or self._element_body(stmt.else_case)):
            self._predicated(node, actor, out)
            return
        parent = self._thread_domain(actor) if self.thread_var is not None else None
        interval = self._thread_interval(stmt.condition, parent) if parent is not None else None
        if interval is not None:
            self.ws = True
            remaining = parent.without(interval)
            if stmt.else_case is not None and len(remaining) > 1:
                raise Refusal("THREAD_PARTITION_UNSUPPORTED", "else branch of a two-sided thread range")
            yes, no = None, entry if remaining else None
            if not interval.empty:
                yes = self._branch(node.child("then"), (interval.start, interval.stop), out, entry, condition)
            if stmt.else_case is not None and remaining:
                rest = remaining[0]
                no = self._branch(node.child("else"), (rest.start, rest.stop), out, entry, self.tirx.Not(condition))
            entry.merge_branches(condition, yes, no)
            return
        cond = condition
        if isinstance(cond, self.tirx.IntImm):
            branch = stmt.then_case if int(cond.value) else stmt.else_case
            if branch is not None:
                child = self._branch(node.child("then" if int(cond.value) else "else"), actor, out, entry,
                                     cond if int(cond.value) else self.tirx.Not(cond))
                entry.merge_branches(cond, child, None)
            return
        raise Refusal("BRANCH_UNSUPPORTED", "condition %s is neither a thread range nor constant" % cond)

    def _predicated(self, node: StatementNode, actor: Any, out: List[Any]) -> None:
        """Element statements under a thread predicate run on the selected threads; the selection
        must be an arithmetic progression (``tx == 0``, ``tx % 32 == 31``, ``tx < 64``)."""

        tirx = self.tirx
        stmt = node.statement
        domain = self._thread_domain(actor)
        base = self.thread_select
        candidates = range(domain.start, domain.stop) if base is None else [
            t for k in range(base[2]) if domain.start <= (t := base[0] + base[1] * k) < domain.stop]
        cond = self.env.subst(stmt.condition)
        entry = self.env
        chosen, rest = [], []
        for t in candidates:
            value = self.env.analyzer.simplify(tirx.stmt_functor.substitute(cond, {self.thread_var: tirx.IntImm(self.thread_var.dtype, t)}))
            if not isinstance(value, tirx.IntImm):
                raise Refusal("BRANCH_UNSUPPORTED", "condition %s depends on more than the thread index" % cond)
            (chosen if int(value.value) else rest).append(t)
        exits = {"then": entry if chosen else None, "else": entry if rest else None}
        for selection, role in ((chosen, "then"), (rest, "else")):
            if (role == "else" and stmt.else_case is None) or not selection:
                continue
            step = selection[1] - selection[0] if len(selection) > 1 else 1
            if any(t != selection[0] + k * step for k, t in enumerate(selection)):
                raise Refusal("BRANCH_UNSUPPORTED", "threads selected by %s are not evenly spaced" % cond)
            self.thread_select = (selection[0], step, len(selection))
            try:
                exits[role] = self._branch(node.child(role), actor, out, entry,
                                          cond if role == "then" else tirx.Not(cond))
            finally:
                self.thread_select = base
        entry.merge_branches(cond, exits["then"], exits["else"])

    # -- operations ------------------------------------------------------------------

    def _evaluate(self, call: Any, actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        if not isinstance(call, tirx.Call):
            nested = []
            tirx.stmt_functor.post_order_visit(call, lambda node: nested.append(node)
                                             if isinstance(node, tirx.Call) else None)
            if nested:
                raise Refusal("OPERATION_UNSUPPORTED", "calls nested in an evaluated expression require explicit effect semantics")
            return
        name = _op_name(call)
        if actor is not None and name == "tl.named_barrier_arrive":
            barrier_id = self.env.const(call.args[0], "named barrier identity")
            out.append((actor, Op("barrier", self._unique("arrive_bar%d" % barrier_id),
                                  barrier=("arrive", barrier_id))))
            return
        if actor is not None and name == "tirx.tvm_storage_sync" and len(call.args) == 3:
            barrier_id = self.env.const(call.args[1], "named barrier identity")
            out.append((actor, Op("barrier", self._unique("sync_bar%d" % barrier_id),
                                  barrier=("sync", barrier_id))))
            return
        if name in _SYNC_CALLS:
            return
        family = TILE_FAMILIES.get(name, (None, 0))[0]
        if family == "copy":
            self._copy(call, name, actor, out)
        elif family == "gemm":
            self._gemm(call, actor, out)
        elif family == "fill":
            region = self._region(call.args[0])
            buf, _ring = self._on_chip(region, "fill", write=True)
            out.append((actor, bind_accesses(Op("elementwise", self._unique("fill_" + buf.name), output=buf.name,
                                  ops=(("fill", 1.0, "cuda"),),
                                  compute_dtype=buf.dtype if buf.dtype.startswith(("fp", "bf")) else "fp32"),
                                  self._region_access(region, buf.name, "write", actor))))
        elif family == "reduce":
            src, dst = self._region(call.args[0]), self._region(call.args[1])
            kind, dim = str(call.args[2].value), self.env.const(call.args[3], "reduction dimension")
            clear = boolean_flag(call.args[4], self.env, "reduction clear")
            a, _ra = self._on_chip(src, "reduce input")
            b, _rb = self._on_chip(dst, "reduce output", write=True)
            reducer_op = {"sum": "add", "max": "max", "min": "min", "abssum": "add", "absmax": "max"}.get(kind)
            if reducer_op is None:
                raise Refusal("REDUCE_UNSUPPORTED", "reducer %s" % kind)
            read = self._region_access(src, a.name, "read", actor)
            write = self._region_access(dst, b.name, "write", actor)
            if kind in ("abssum", "absmax"):
                absolute = self._hidden(a.name + "__absolute", a.shape, src.buffer.dtype)
                out.append((actor, bind_accesses(Op("elementwise", self._unique("abs_" + a.name), inputs=(a.name,),
                                      output=absolute.name, ops=(("abs", 1.0, "cuda"),), compute_dtype=a.dtype),
                                      read, self._logical_access(absolute, "write", actor))))
                a = absolute
                read = self._logical_access(absolute, "read", actor)
            out.append((actor, bind_accesses(Op("reduce", self._unique("reduce_%s_%s" % (kind, b.name)), inputs=(a.name,),
                                  output=b.name, axis=self._logical_axis(src, dim),
                                  reducer={"abssum": "sum", "absmax": "max"}.get(kind, kind),
                                  ops=((reducer_op, 1.0, "cuda"),), accumulate=not clear),
                                  read, *((access_mode(write, "read"),) if not clear else ()), write)))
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
        self._check_storage_layout(region.buffer)
        require_full_region(region.mins, region.extents,
                            tuple(self.env.const(d, "on-chip shape") for d in region.buffer.shape),
                            self.env, stage=kind is not None, what=what)
        if kind is None:
            return self._buf(region.buffer), None
        if kind != "split":
            from .contracts import EffectiveDomain
            from .dependencies.domains import expand_preserving_evaluation
            from .dependencies.regions import _safe
            # Validate before symbolic normalization can cancel an overflowing
            # intermediate or erase a lossy cast. Keep source access facts intact.
            original_index, reason = expand_preserving_evaluation(
                region.mins[0], EffectiveDomain(self.env))
            if reason or (type(original_index) is not int and not _safe(original_index, self.env)):
                raise Refusal("RING_INDEX_UNSUPPORTED", "%s slot arithmetic is not value-preserving" % region.buffer.name)
        index = self.env.subst(region.mins[0]) if kind == "split" else self.env.symbolic(region.mins[0])
        if kind == "split":
            if not isinstance(index, tirx.IntImm):
                raise Refusal("STAGE_VIEW_UNSUPPORTED", "%s stage index %s" % (region.buffer.name, index))
            return self._buf(region.buffer, int(index.value)), None
        buf = self._buf(region.buffer)
        if isinstance(index, tirx.IntImm):
            return buf, None                       # a peeled iteration outside the loop
        slots = buf.slots or 1
        candidate = None
        if isinstance(index, tirx.FloorMod) and isinstance(index.b, tirx.IntImm) and int(index.b.value) == slots:
            candidate = index.a
        elif self.env.analyzer.can_prove(index >= 0) and self.env.analyzer.can_prove(index < slots):
            # Range simplification may remove the modulo (e.g. k % 2 for
            # k in [0, 2)). This is the same finite-domain slot expression.
            candidate = index
        if candidate is not None and self.loop_stack:
            from .dependencies.temporal import _affine as coordinate_affine
            terms = coordinate_affine(candidate, self.loop_stack[-1], self.env)
            if terms is not None and terms[0] == 1:
                return buf, ("write" if write else "read", terms[1] % slots)
        raise Refusal("RING_INDEX_UNSUPPORTED", "%s slot index %s is not (loop + c) %% %d" % (buf.name, index, slots))

    def _copy(self, call: Any, name: str, actor: Any, out: List[Any]) -> None:
        src, dst = self._region(call.args[0]), self._region(call.args[1])
        src_global, dst_global = self._scope(src.buffer) == "global", self._scope(dst.buffer) == "global"
        engine = "tma" if name == "tl.tileop.tma_copy" else ("cp_async" if name == "tl.tileop.async_copy" else None)
        if src_global and not dst_global:
            buf, ring = self._on_chip(dst, "copy destination", write=True)
            sl = self._slice(src, buf.shape, "copy %s -> %s" % (src.buffer.name, buf.name))
            out.append((actor, bind_accesses(Op("load", self._unique("load_" + src.buffer.name), src=sl, dst=buf.name, engine=engine, ring=ring),
                        self._region_access(src, sl.tensor, "read", actor), self._region_access(dst, buf.name, "write", actor))))
        elif dst_global and not src_global:
            buf, ring = self._on_chip(src, "copy source")
            sl = self._slice(dst, buf.shape, "copy %s -> %s" % (buf.name, dst.buffer.name))
            out.append((actor, bind_accesses(Op("store", self._unique("store_" + dst.buffer.name), src=buf.name, dst=sl, engine=engine, ring=ring),
                        self._region_access(src, buf.name, "read", actor), self._region_access(dst, sl.tensor, "write", actor))))
        elif not src_global and not dst_global:
            a, ring_a = self._on_chip(src, "copy source")
            b, ring_b = self._on_chip(dst, "copy destination", write=True)
            out.append((actor, bind_accesses(Op("move", self._unique("copy_%s_%s" % (a.name, b.name)), src=a.name, dst=b.name,
                                  engine=engine, ring=ring_a or ring_b), self._region_access(src, a.name, "read", actor),
                                  self._region_access(dst, b.name, "write", actor))))
        else:
            raise Refusal("OPERATION_UNSUPPORTED", "global-to-global copy")

    def _gemm(self, call: Any, actor: Any, out: List[Any]) -> None:
        tirx = self.tirx
        a, b, c = (self._region(call.args[i]) for i in range(3))
        if boolean_flag(call.args[3], self.env, "GEMM transpose A"):
            raise Refusal("GEMM_LAYOUT_UNSUPPORTED", "transposed A operand")
        sites = getattr(self, "loop_sites", ())
        accumulate, initialization = gemm_clear(call.args[9], self.env, sites[-1] if sites else None)
        (ba, ra), (bb, rb) = self._on_chip(a, "gemm A"), self._on_chip(b, "gemm B")
        bc, _rc = self._on_chip(c, "gemm C", write=True)
        write = self._region_access(c, bc.name, "write", actor)
        read_c = access_mode(write, "read")
        if initialization is not None:
            condition = "not (%s)" % initialization.predicate
            read_c = replace(read_c, predicate=("(%s) && " % read_c.predicate if read_c.predicate else "") + condition,
                             initialization_excluded=initialization)
        out.append((actor, bind_accesses(Op("gemm", self._unique("gemm_%s_%s" % (ba.name, bb.name)), inputs=(ba.name, bb.name),
                              output=bc.name, accumulate=accumulate,
                              transpose_b=boolean_flag(call.args[4], self.env, "GEMM transpose B"),
                              ring=_merge_ring(ra, rb), initialization=initialization),
                              self._region_access(a, ba.name, "read", actor), self._region_access(b, bb.name, "read", actor),
                              *((read_c,) if accumulate else ()), write)))

    # -- element-wise statements -----------------------------------------------------
    #
    # An element statement ``t[idx] = f(...)`` runs once per point of its lane space:
    # the enclosing T.Parallel lanes (distributed over the CTA), element loops written
    # per thread (vectorized, unrolled or serial loops of stores) and, in code outside
    # T.Parallel that indexes by threadIdx.x or writes thread-private storage, the
    # threads themselves. Thread-private ``local`` arrays are per-thread arrays and a
    # ``local.var`` that carries data is one value per lane (or per thread).

    def _data_vars(self, func: Any) -> set:
        """``local.var`` buffers that hold data (float, or computed from a non-scalar buffer), not indices."""

        tirx = self.tirx
        found: set = set()

        def visit(node):
            if isinstance(node, tirx.BufferStore) and self._scope(node.buffer) == "local.var":
                reads: List[Any] = []
                tirx.stmt_functor.post_order_visit(
                    tirx.Evaluate(node.value),
                    lambda n: reads.append(n) if isinstance(n, tirx.BufferLoad) and self._scope(n.buffer) != "local.var" else None)
                if not str(node.buffer.dtype).startswith(("int", "uint", "bool")) or reads:
                    found.add(node.buffer.data)

        tirx.stmt_functor.post_order_visit(func.body, visit)
        return found

    def _control_store(self, stmt: Any) -> bool:
        """Existing scalar/data classification, independent of state updates."""
        return self._scope(stmt.buffer) == "local.var" and stmt.buffer.data not in self.data_vars

    def _store_work(self, stmt: Any, actor: Any, out: List[Any], *, lanes=()) -> None:
        """Extract data work after caller-owned validation; never assign control state.

        The element vocabulary retains its address/predicate/use checks.
        This is not an alternative public parsing entry.
        """
        if not self._control_store(stmt):
            self._elementwise(stmt, stmt.value, list(lanes), actor, out)

    def _store(self, stmt: Any, actor: Any, out: List[Any]) -> None:
        self._check_store(stmt, actor)
        if self._control_store(stmt):
            if not self.env.scalar_store_enabled(stmt):
                return
            value = stmt.value
            self.env.assign_scalar(stmt.buffer, value, evaluation_scope=self._evaluation_scope(actor))
            return
        self._store_work(stmt, actor, out)

    def _element_body(self, stmt: Any) -> bool:
        """Only element statements: stores, bindings, predicates, fences and loops over them."""

        tirx = self.tirx
        kinds = (tirx.ForKind.PARALLEL, tirx.ForKind.SERIAL, tirx.ForKind.VECTORIZED, tirx.ForKind.UNROLLED)
        if isinstance(stmt, tirx.For):
            return stmt.kind in kinds and self._element_body(stmt.body)
        if isinstance(stmt, tirx.SeqStmt):
            return all(self._element_body(x) for x in stmt.seq)
        if type(stmt).__name__ in ("LetStmt", "Bind"):
            return getattr(stmt, "body", None) is None or self._element_body(stmt.body)
        if isinstance(stmt, tirx.IfThenElse):
            return self._element_body(stmt.then_case) and (stmt.else_case is None or self._element_body(stmt.else_case))
        if isinstance(stmt, tirx.Evaluate):
            return isinstance(stmt.value, tirx.Call) and _op_name(stmt.value) in _SYNC_CALLS
        if isinstance(stmt, tirx.BufferStore):
            return not self._control_store(stmt)
        return False

    def _element_nest(self, loop: Any) -> bool:
        """A loop nest that only distributes element statements over lanes: every serial loop in it
        has independent iterations, apart from accumulations ``t = t (+|max|min) f``."""

        tirx = self.tirx
        if not self._element_body(loop):
            return False
        serial: List[Any] = []
        tirx.stmt_functor.post_order_visit(loop, lambda n: serial.append(n) if isinstance(n, tirx.For) and n.kind in (
            tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED) else None)
        return not any(self._carried(item) for item in serial)

    def _carried(self, loop: Any) -> bool:
        """Iterations of ``loop`` depend on each other (a scan or recurrence), other than by accumulation."""

        tirx = self.tirx
        binds: Dict[Any, Any] = {}
        stores: List[Any] = []

        def visit(node):
            if type(node).__name__ in ("LetStmt", "Bind"):
                binds[node.var] = node.value
            elif isinstance(node, tirx.BufferStore):
                stores.append(node)

        tirx.stmt_functor.post_order_visit(loop.body, visit)

        def expand(expr: Any) -> Any:
            for _ in range(8):
                new = tirx.stmt_functor.substitute(expr, binds) if binds else expr
                if new.same_as(expr):
                    break
                expr = new
            return expr

        accumulated = set()
        for store in stores:
            value = expand(store.value)
            indices = [expand(i) for i in store.indices]
            if self._refers(indices, loop.loop_var):
                if self._reads_other(store.buffer, indices, value):
                    return True
                continue
            try:
                self._combiner(store, value)
            except Refusal:
                return True
            accumulated.add(store.buffer.data)
        for store in stores:
            if store.buffer.data in accumulated:
                continue
            reads: List[Any] = []
            tirx.stmt_functor.post_order_visit(tirx.Evaluate(expand(store.value)), lambda n: reads.append(n) if isinstance(
                n, tirx.BufferLoad) and n.buffer.data in accumulated else None)
            if reads:
                return True                              # it observes partial sums: a scan
        return False

    def _reads_other(self, buffer: Any, indices: List[Any], value: Any) -> bool:
        tirx = self.tirx
        found: List[Any] = []

        def visit(node):
            if isinstance(node, tirx.BufferLoad) and node.buffer.same_as(buffer):
                if len(node.indices) != len(indices) or not all(
                        _tvm().ir.structural_equal(self.env.analyzer.simplify(a), self.env.analyzer.simplify(b))
                        for a, b in zip(node.indices, indices)):
                    found.append(node)

        tirx.stmt_functor.post_order_visit(tirx.Evaluate(value), visit)
        return bool(found)

    def _parallel(self, loop: StatementNode, actor: Any, out: List[Any], *, validated=False) -> None:
        stores: List[Any] = []
        with self._environment(self.env.fork()):
            self._flatten(loop, None, [], stores, actor, validated=validated)
        for store in stores:
            start = len(out)
            previous = getattr(self, "_source", None)
            previous_predicate = getattr(self, "_access_predicate", None)
            previous_guards = getattr(self, "_access_guards", ())
            self._source = store.source
            self._access_predicate = store.predicate
            self._access_guards = store.guards
            try:
                with self._environment(store.context):
                    self._require_access_predicate(store.predicate)
                    self._elementwise(store.statement, store.value, store.lanes, actor, out)
            finally:
                self._source = previous
                self._access_predicate = previous_predicate
                self._access_guards = previous_guards
            stamp_outputs(out[start:], store.source)
            if store.event_id is not None:
                self._events().finish(store.event_id, out[start:])

    def _flatten(self, node: StatementNode, cond: Any, lanes: List[Tuple[Any, int, str]],
                 stores: List[Any], actor=None, *, validated=False, definitions=None) -> None:
        with self._event(node, actor, lanes, cond, binding=definitions is not None):
            self._flatten_impl(node, cond, lanes, stores, actor, validated=validated, definitions=definitions)

    def _flatten_impl(self, node: StatementNode, cond: Any, lanes: List[Tuple[Any, int, str]],
                      stores: List[Any], actor=None, *, validated=False, definitions=None) -> None:
        """Element stores with their lanes; ``if`` becomes a predicated store (both paths issue in SIMT)."""

        tirx = self.tirx
        stmt = node.statement
        if not validated:
            self._validate_site(node, actor, lanes, cond)
        if isinstance(stmt, tirx.For):
            extent = self.env.const(stmt.extent, "element loop extent of %s" % stmt.loop_var.name)
            if extent <= 0:
                return
            start = self.env.const(stmt.min, "element loop start")
            with self._environment(self.env.fork()):
                lane = tirx.Var(stmt.loop_var.name + "_lane", stmt.loop_var.dtype) if start else stmt.loop_var
                self.env.bind_range(lane, _tvm().ir.Range.from_min_extent(0, extent))
                if start:
                    self.env.bind_value(stmt.loop_var, lane + start)
                kind = "parallel" if stmt.kind == tirx.ForKind.PARALLEL else "serial"
                with self._evidence_loop(node, start, extent, "element_" + kind):
                    self._flatten(node.child("body"), cond, lanes + [(lane, extent, kind)], stores, actor,
                                  definitions=definitions)
        elif isinstance(stmt, tirx.SeqStmt):
            with self.env.lexical_scope():
                for _role, child in node.children:
                    self._flatten(child, cond, lanes, stores, actor, definitions=definitions)
        elif type(stmt).__name__ in ("LetStmt", "Bind"):
            def bind():
                scope = self._evaluation_scope(actor)
                self.env.bind_value(stmt.var, stmt.value, evaluation_scope=scope)
                if definitions is not None:
                    definitions.append(ElementDefinition(stmt, self.env.fork(), self.env.definitions[stmt.var],
                          tuple(lanes), node.source, self._event_domain(actor, lanes, cond), scope,
                          self.current_source_event[0]))
            if getattr(stmt, "body", None) is not None:
                with self.env.lexical_scope():
                    bind()
                    self._flatten(node.child("body"), cond, lanes, stores, actor, definitions=definitions)
            else:
                bind()
        elif isinstance(stmt, tirx.IfThenElse):
            condition = self.env.subst(stmt.condition)
            def branch(role, original_guard, resolved_guard, effective):
                previous = getattr(self, "_element_guards", ())
                self._element_guards = previous + ((original_guard, resolved_guard),)
                try:
                    self._flatten(node.child(role), effective, lanes, stores, actor, definitions=definitions)
                finally:
                    self._element_guards = previous
            if isinstance(condition, tirx.IntImm):
                if bool(condition):
                    branch("then", stmt.condition, condition, cond)
                elif stmt.else_case is not None:
                    branch("else", tirx.Not(stmt.condition), tirx.Not(condition), cond)
                return
            c = condition if cond is None else tirx.And(cond, condition)
            with self._environment(self.env.fork()):
                branch("then", stmt.condition, condition, c)
            if stmt.else_case is not None:
                n = tirx.Not(condition)
                with self._environment(self.env.fork()):
                    branch("else", tirx.Not(stmt.condition), n, n if cond is None else tirx.And(cond, n))
        elif isinstance(stmt, tirx.BufferStore):
            self._check_store(stmt, actor, source=node.source, lanes=lanes, predicate=cond)
            stores.append(ElementStatement(stmt, stmt.value, list(lanes), self.env.fork(), node.source, cond,
                                           tuple(getattr(self, "_element_guards", ())),
                                           self.current_source_event[0], self._event_domain(actor, lanes, cond),
                                           self._evaluation_scope(actor)))
        elif isinstance(stmt, tirx.Evaluate):
            if isinstance(stmt.value, tirx.Call) and _op_name(stmt.value) not in _SYNC_CALLS:
                raise Refusal("PARALLEL_EFFECT_UNSUPPORTED", "non-fence statement inside an element loop")
            return  # Recognized effect has been recorded by the shared site validator.
        else:
            raise Refusal("PARALLEL_UNSUPPORTED", "element loop body contains %s" % type(stmt).__name__)

    def _thread_lane(self, actor: Any) -> Tuple[Any, int, Any]:
        """A lane over the threads that run a statement and the expression threadIdx.x takes on it."""

        lo, hi = actor if actor is not None else (0, self.thread_extent or 1)
        var = self.tirx.Var("tx_lane", self.thread_var.dtype if self.thread_var is not None else "int32")
        if self.thread_select is not None:
            first, step, count = self.thread_select
            return var, count, var * step + first
        return var, hi - lo, var + lo

    def _threads(self, actor: Any) -> int:
        lo, hi = actor if actor is not None else (0, self.thread_extent or 1)
        return hi - lo

    def _refers(self, exprs: Sequence[Any], var: Any) -> bool:
        found = []
        for expr in exprs:
            self.tirx.stmt_functor.post_order_visit(
                self.tirx.Evaluate(expr), lambda n: found.append(n) if isinstance(n, self.tirx.Var) and n.same_as(var) else None)
        return bool(found)

    def _elementwise(self, store: Any, value: Any, lanes: List[Tuple[Any, int, str]], actor: Any,
                     out: List[Any]) -> None:
        """One element statement -> loads of global reads, element work (and a reduce for an
        accumulation ``t = t + f`` / ``max`` / ``min`` over lanes ``t`` is not indexed by), and a
        store for a global target."""

        tirx = self.tirx
        store_predicate = getattr(store, "predicate", None)
        if store_predicate is not None:
            resolved_predicate = self.env.subst(store_predicate)
            if isinstance(resolved_predicate, tirx.IntImm) and not bool(resolved_predicate):
                return
        self._require_access_predicate(store_predicate)
        definitions = self.env.definition_refs(value)
        captured_value = self.env.subst(value, capture=True, preserve_evaluation=True, symbolic=True)
        original_loads = []
        tirx.stmt_functor.post_order_visit(tirx.Evaluate(value), lambda node: original_loads.append(node)
                                         if isinstance(node, tirx.BufferLoad) else None)
        indices = [self.env.symbolic(i) for i in store.indices]
        value = self.env.symbolic(value)
        parallel = [l for l in lanes if l[2] == "parallel"]
        scope = self._scope(store.buffer)
        is_data_var = scope == "local.var"
        thread_sub = {}
        if not parallel and self.thread_var is not None:
            per_thread = scope == "local" or is_data_var or self._refers(indices + [value], self.thread_var)
            if per_thread:
                var, extent, expr = self._thread_lane(actor)
                sub = {self.thread_var: expr}
                thread_sub = sub
                indices = [self.env.symbolic(tirx.stmt_functor.substitute(i, sub)) for i in indices]
                value = tirx.stmt_functor.substitute(value, sub)
                captured_value = tirx.stmt_functor.substitute(captured_value, sub)
                self.env.bind_range(var, _tvm().ir.Range.from_min_extent(0, extent))
                lanes = [(var, extent, "thread")] + lanes
        active = [l for l in lanes if l[1] > 1]
        space = tuple(l[1] for l in active) or (1,)

        evaluation = None
        conditionals = []
        tirx.stmt_functor.post_order_visit(captured_value, lambda n: conditionals.append(n)
            if isinstance(n, tirx.Select) or isinstance(n, tirx.Call) and _op_name(n) == 'tirx.if_then_else' else None)
        if conditionals:
            candidate = ExpressionDomains(captured_value, lanes, self.env)
            for load in candidate.unique(reads=True):
                if self._scope(load.buffer) != 'global':
                    continue
                try:
                    require_element_bounds(load.indices, tuple(self.env.const(d, 'shape') for d in load.buffer.shape),
                                           self.env, what=load.buffer.name)
                except Refusal:
                    if candidate.domain(load).axis == -1:
                        raise
                    narrowed, child, _guard = candidate.read_projection(load)
                    require_element_bounds(load.indices, tuple(child.const(d, 'shape') for d in load.buffer.shape),
                                           child, what=load.buffer.name)
                    evaluation = candidate
            if evaluation is not None:
                evaluation.validate_definitions(definitions, self._evaluation_scope(actor))
                for load in evaluation.unique(reads=True):
                    if self._scope(load.buffer) != 'global' and evaluation.domain(load).axis != -1:
                        raise Refusal('TARGET_ACCESS_PREDICATE_UNSUPPORTED', 'guarded on-chip reads require a separate target contract')
                value = captured_value

        self._definition_consumers().observe(definitions, guarded=evaluation is not None)

        # the target and the lanes that index it
        target_kind, target, target_lanes = self._element_target(store, indices, lanes, actor)
        reduced = [l for l in active if not any(l[0].same_as(v[0]) for v in target_lanes)]
        combine = None
        if reduced:
            combine = self._combiner(store, value, unchanged_only=evaluation is not None)
            value = combine[1]
            if evaluation is not None:
                terms = ExpressionDomains(value, lanes, self.env)
                if any(terms.domain(expr) != evaluation.domain(expr) for expr in terms.unique()):
                    raise Refusal("EXPRESSION_DOMAIN_UNSUPPORTED", "accumulation changes terms evaluation domains")
                evaluation = terms
        elif self._reads_other_element(store, indices, value, lanes):
            raise Refusal("PARALLEL_UNSUPPORTED", "%s reads another element of itself across lanes "
                          "(a recurrence)" % store.buffer.name)
        loads: List[Any] = []
        raw_loads: List[Any] = []

        def collect(node):
            if isinstance(node, tirx.BufferLoad) and not (
                    self._scope(node.buffer) == "local.var" and node.buffer.data not in self.data_vars):
                raw_loads.append(node)
        if evaluation is not None:
            raw_loads.extend(evaluation.unique(reads=True))
        else:
            tirx.stmt_functor.post_order_visit(tirx.Evaluate(value), collect)
        # Do not raise Python semantic refusals inside TVM's FFI callback: TVM
        # wraps them as generic RuntimeError and loses our typed refusal boundary.
        for node in raw_loads:
            self._check_storage_layout(node.buffer)
            if self._scope(node.buffer) == "global":
                self._declared_tensor(node.buffer)
            if not any(node.buffer.data.same_as(previous.buffer.data)
                       and storage_compatible(self._source_buffer(node.buffer), self._source_buffer(previous.buffer))
                       and len(node.indices) == len(previous.indices)
                       and all(_tvm().ir.structural_equal(a, b) for a, b in zip(node.indices, previous.indices))
                       and _tvm().ir.structural_equal(getattr(node, "predicate", None), getattr(previous, "predicate", None))
                       for previous in loads):
                loads.append(node)
        ops, compute = _count_ops(value, self.env, evaluation=evaluation)
        if not ops:
            ops = (("mov", 1.0, "cuda"),)
        out_shape = target[1].shape if target_kind == "global" else target.shape
        reads: List[str] = []
        read_accesses = []
        read_temporaries = set()
        rows: List[str] = []
        for load in loads:
            original = next((node.indices for node in original_loads if node.buffer.data.same_as(load.buffer.data)
                             and len(node.indices) == len(load.indices)
                             and all(_tvm().ir.structural_equal(self.env.symbolic(
                                         tirx.stmt_functor.substitute(self.env.symbolic(a), thread_sub)), b)
                                     for a, b in zip(node.indices, load.indices))), load.indices)
            if evaluation is not None and self._scope(load.buffer) == 'global':
                read_lanes, read_env, guard = evaluation.read_projection(load)
                with self._environment(read_env):
                    name, shape, by_first, access = self._element_operand(
                        load, read_lanes, actor, out, read_temporaries, original, proved_guard=guard)
            else:
                name, shape, by_first, access = self._element_operand(load, lanes, actor, out, read_temporaries, original)
            read_accesses.append(access)
            if name in reads:
                continue
            reads.append(name)
            if by_first and not reduced and len(out_shape) >= 2 and shape[0] == out_shape[0]:
                rows.append(name)

        def mapped_for(shape: Tuple[int, ...]) -> Tuple[str, ...]:
            return tuple(r for r in reads if r not in rows and not _broadcasts(self.bufs[r].shape, shape))

        if reduced:
            if target_kind == "global":
                raise Refusal("PARALLEL_UNSUPPORTED", "accumulation into global %s" % store.buffer.name)
            red = _elements(tuple(l[1] for l in reduced))
            kept = _elements(tuple(l[1] for l in active if l not in reduced) or (1,))
            if kept != _elements(target.shape):
                raise Refusal("PARALLEL_UNSUPPORTED", "%d lanes accumulate into %s%r" % (kept, target.name, target.shape))
            partial = self._hidden(target.name + "__terms", (red,) + target.shape, "float32" if compute == "fp32" else store.buffer.dtype)
            write = self._element_access(store.buffer, target.name, "write", indices, lanes, actor, target,
                                         proof_lanes=target_lanes, original_indices=store.indices, predicate=store_predicate)
            out.append((actor, bind_accesses(Op("elementwise", self._unique("ew_" + partial.name), inputs=tuple(reads), output=partial.name,
                                  ops=ops, compute_dtype=compute, mapped_inputs=mapped_for(partial.shape)),
                                  *read_accesses, self._logical_access(partial, "write", actor, lanes))))
            reducer = combine[0]
            out.append((actor, bind_accesses(Op("reduce", self._unique("reduce_%s_%s" % (reducer, target.name)), inputs=(partial.name,),
                                  output=target.name, axis=0, reducer=reducer,
                                  ops=(({"sum": "add"}.get(reducer, reducer), 1.0, "cuda"),), accumulate=True),
                                  self._logical_access(partial, "read", actor, lanes), access_mode(write, "read"), write)))
            return
        if target_kind == "global":
            sl, hidden = target
            out.append((actor, bind_accesses(Op("elementwise", self._unique("ew_" + hidden.name), inputs=tuple(reads), output=hidden.name,
                                  ops=ops, compute_dtype=compute, row_inputs=tuple(rows),
                                  mapped_inputs=mapped_for(hidden.shape)), *read_accesses,
                                  self._logical_access(hidden, "write", actor, lanes))))
            out.append((actor, bind_accesses(Op("store", self._unique("store_" + store.buffer.name), src=hidden.name, dst=sl, engine="ldst"),
                                  self._logical_access(hidden, "read", actor, lanes),
                                  self._element_access(store.buffer, sl.tensor, "write", indices, lanes, actor, hidden,
                                                       original_indices=store.indices, predicate=store_predicate))))
            return
        elements, written = _elements(target.shape), _elements(space)
        if written > elements:
            raise Refusal("PARALLEL_UNSUPPORTED", "%d lanes write %s%r" % (written, target.name, target.shape))
        write = self._element_access(store.buffer, target.name, "write", indices, lanes, actor, target,
                                     original_indices=store.indices, predicate=store_predicate)
        out.append((actor, bind_accesses(Op("elementwise", self._unique("ew_" + target.name), inputs=tuple(reads), output=target.name,
                              ops=ops, compute_dtype=compute, row_inputs=tuple(rows),
                              mapped_inputs=mapped_for(target.shape)), *read_accesses, write)))

    def _require_access_predicate(self, predicate):
        if predicate is None:
            return
        value = self.env.subst(predicate)
        if isinstance(value, self.tirx.IntImm) and bool(value):
            return
        raise Refusal("TARGET_ACCESS_PREDICATE_UNSUPPORTED", "access predicate %s has no proved complete-domain projection" % value)

    def _element_access(self, buffer, value, mode, indices, lanes, actor, logical, *, proof_lanes=None,
                        original_indices=None, predicate=None):
        shape = tuple(self.env.const(d, "element access shape") for d in buffer.shape)
        scope = self._scope(buffer)
        self._check_storage_layout(buffer)
        projection_indices, projection_shape = list(indices), shape
        if scope == "local.var":
            if _elements(shape) != 1 or any(self.env.const(index, "private scalar index") != 0 for index in indices):
                raise Refusal("ACCESS_REGION_UNSUPPORTED", "%s is not a single private lane value" % buffer.name)
            proof = "private_lane_value"
        else:
            if scope == "local":
                thread = [lane for lane in lanes if lane[2] == "thread"]
                projection_indices = [lane[0] for lane in thread] + projection_indices
                projection_shape = tuple(lane[1] for lane in thread) + shape
            if scope != "global" and not full_element_coverage(projection_indices, projection_shape,
                    lanes if proof_lanes is None else proof_lanes, self.env, allow_repeated=mode == "read"):
                raise Refusal("ACCESS_REGION_UNSUPPORTED", "%s does not prove full on-chip address coverage" % buffer.name)
            if scope == "global":
                require_element_bounds(indices, shape, self.env, what=buffer.name)
                footprint = linear_footprint(indices, shape, lanes, self.env)
                if footprint != _elements(logical.shape):
                    raise Refusal("ACCESS_REGION_UNSUPPORTED", "%s lane image does not prove the projected tile footprint" % buffer.name)
                if mode == "write" and footprint != _elements(tuple(n for _var, n, _kind in lanes)):
                    raise Refusal("ACCESS_REGION_UNSUPPORTED", "%s has repeated global writes in its execution domain" % buffer.name)
            proof = "global_element_projection" if scope == "global" else "contiguous_address_coverage"
        execution_lanes = proof_lanes if mode == "write" and proof_lanes is not None else lanes
        execution = _elements(tuple(n for _var, n, _kind in execution_lanes))
        return self._access(buffer, value, mode, indices, tuple(1 for _ in indices), actor, execution_lanes,
                            proof=proof, executed=execution, footprint=_elements(logical.shape),
                            original_indices=original_indices, predicate=predicate)

    def _element_target(self, store: Any, indices: List[Any], lanes: List[Tuple[Any, int, str]], actor: Any):
        """(kind, buffer or (slice, register tile), lanes that index the target)."""

        scope = self._scope(store.buffer)
        if scope == "global":
            sl, shape, used = self._pointwise_slice(store.buffer, indices, lanes)
            return "global", (sl, self._hidden("%s__reg" % store.buffer.name, shape, store.buffer.dtype)), used
        return "local", self._lane_buffer(store.buffer, lanes, actor), self._index_lanes(store.buffer, indices, lanes)

    def _lane_buffer(self, buffer: Any, lanes: List[Tuple[Any, int, str]], actor: Any = None) -> Buf:
        """Logical buffer of an element access: thread-private arrays gain a thread dimension, a data
        ``local.var`` is one value per lane of its T.Parallel nest (or per thread)."""

        scope = self._scope(buffer)
        if scope == "local.var":
            parallel = tuple(l[1] for l in lanes if l[2] == "parallel" and l[1] > 1)
            threads = (self._threads(actor),) if any(l[2] == "thread" for l in lanes) else ()
            if not hasattr(self, "lane_values"):
                self.lane_values = {}
                self.lane_domains = {}
            shape = parallel or threads or (1,)
            domain = (shape, "parallel" if parallel else "thread" if threads else "scalar",
                      actor, getattr(self, "thread_select", None))
            if buffer.data in self.lane_values:
                if self.lane_domains[buffer.data] != domain:
                    raise Refusal("ACCESS_PARTICIPATION_UNSUPPORTED", "%s private lane value is reused in a different domain" % buffer.name)
                return self.lane_values[buffer.data]
            result = self._hidden(self._name(buffer) + "__lanes", shape, buffer.dtype)
            result.origin = self._source_buffer(buffer)
            self.lane_values[buffer.data] = result
            self.lane_domains[buffer.data] = domain
            return result
        buf = self._buf(buffer)
        if scope == "local":
            if not any(l[2] == "thread" for l in lanes):
                raise Refusal("PARALLEL_UNSUPPORTED", "thread-private %s used outside per-thread code" % buffer.name)
            name = buf.name + "__threads"
            shape = (self._threads(actor),) + tuple(e for e in buf.shape if e != 1)
            if name not in self.bufs:
                self.bufs[name] = Buf(name, "register", shape, buf.dtype, base=name, origin=buf.origin)
            elif self.bufs[name].shape != shape:
                raise Refusal("BUFFER_VIEW_CONFLICT", "%s is used by %d and %d threads" % (buffer.name, self.bufs[name].shape[0], shape[0]))
            return self.bufs[name]
        return buf

    def _index_lanes(self, buffer: Any, indices: List[Any], lanes: List[Tuple[Any, int, str]]) -> List[Tuple[Any, int, str]]:
        scope = self._scope(buffer)
        if scope == "local.var":
            parallel = [l for l in lanes if l[2] == "parallel"]
            return parallel or [l for l in lanes if l[2] == "thread"]
        used = [l for l in lanes if self._refers(indices, l[0])]
        if scope == "local":
            used = [l for l in lanes if l[2] == "thread"] + [l for l in used if l[2] != "thread"]
        return used

    def _element_operand(self, load: Any, lanes: List[Tuple[Any, int, str]], actor: Any,
                         out: List[Any], read_temporaries=None, original_indices=None, *, proved_guard=None) -> Tuple[str, Tuple[int, ...], bool, AccessFact]:
        """Register or on-chip tile an element statement reads; a global read becomes a load."""

        indices = [self.env.symbolic(i) for i in load.indices]
        self._require_access_predicate(getattr(load, "predicate", None))
        scope = self._scope(load.buffer)
        if scope == "global":
            sl, shape, _used = self._pointwise_slice(load.buffer, indices, lanes)
            hidden = self._hidden("%s__reg" % load.buffer.name, shape, load.buffer.dtype)
            if read_temporaries is not None:
                base, number = hidden.name, 1
                while hidden.name in read_temporaries:
                    hidden = self._hidden("%s__operand%d" % (base, number), shape, load.buffer.dtype)
                    number += 1
                read_temporaries.add(hidden.name)
            source = self._element_access(load.buffer, sl.tensor, "read", indices, lanes, actor, hidden,
                                          original_indices=original_indices, predicate=proved_guard if proved_guard is not None else getattr(load, "predicate", None))
            producer = bind_accesses(Op("load", self._unique("load_" + load.buffer.name), src=sl, dst=hidden.name, engine="ldst"),
                                    source, self._logical_access(hidden, "write", actor, lanes))
            out.append((actor, producer))
            read = replace(self._logical_access(hidden, "read", actor, lanes),
                           executed_elements=source.executed_elements, participation=source.participation,
                           predicate=source.predicate, predicate_expressions=source.predicate_expressions,
                           projection=ValueProjection(producer.name, source, freeze_slice(sl), hidden.shape))
            return hidden.name, hidden.shape, False, read
        buf = self._lane_buffer(load.buffer, lanes, actor)
        active = [l for l in lanes if l[1] > 1]
        by_first = scope not in ("local", "local.var") and len(indices) == 1 and bool(active) \
            and isinstance(indices[0], self.tirx.Var) and indices[0].same_as(active[0][0])
        return buf.name, buf.shape, by_first, self._element_access(load.buffer, buf.name, "read", indices, lanes, actor, buf,
                                                                  original_indices=original_indices, predicate=getattr(load, "predicate", None))

    def _reads_other_element(self, store: Any, indices: List[Any], value: Any,
                             lanes: List[Tuple[Any, int, str]]) -> bool:
        """The value reads an element of the target that another lane writes (a recurrence across lanes).
        Another element in a dimension that no lane indexes belongs to another loop iteration: carried."""

        tirx = self.tirx
        found = []
        lane_vars = [l[0] for l in lanes if l[1] > 1]

        def visit(node):
            if isinstance(node, tirx.BufferLoad) and node.buffer.same_as(store.buffer) and len(node.indices) == len(indices):
                for a, b in zip(node.indices, indices):
                    a, b = self.env.analyzer.simplify(self.env.subst(a)), self.env.analyzer.simplify(b)
                    if not _tvm().ir.structural_equal(a, b) and any(self._refers([b], v) for v in lane_vars):
                        found.append(node)

        tirx.stmt_functor.post_order_visit(tirx.Evaluate(value), visit)
        if self._scope(store.buffer) == "shared.dyn" or self._scope(store.buffer).startswith("shared"):
            carried = []
            tirx.stmt_functor.post_order_visit(tirx.Evaluate(value), lambda n: carried.append(n) if isinstance(
                n, tirx.BufferLoad) and n.buffer.same_as(store.buffer) else None)
            if carried and self.loop_stack:
                note = ("%s carries values between iterations of loop %s through shared memory; TileSight orders "
                        "operations within an iteration, so that chain's latency is not priced"
                        % (store.buffer.name, self.loop_vars.get(self.loop_stack[-1], "?")))
                if note not in self.notes:
                    self.notes.append(note)
        return bool(found) and self._scope(store.buffer) != "local.var"

    def _combiner(self, store: Any, value: Any, *, unchanged_only=False) -> Tuple[str, Any]:
        """``t = t + f`` / ``max(t, f)`` / ``min(t, f)`` -> (reducer, f)."""

        tirx = self.tirx

        if unchanged_only:
            # Guarded conversion may extract an existing subtree, never use
            # the conditional rewrites below without a new domain proof.
            reducer = {tirx.Add: "sum", tirx.Min: "min", tirx.Max: "max"}.get(type(value))
            operands = (value.a, value.b) if reducer is not None else ()
            if isinstance(value, tirx.Call) and _op_name(value) in ("tl.min_nan", "tl.max_nan") and len(value.args) == 2:
                reducer = "min" if _op_name(value) == "tl.min_nan" else "max"
                operands = tuple(value.args)
            for index, mine in enumerate(operands):
                if not (isinstance(mine, tirx.BufferLoad) and mine.buffer.data.same_as(store.buffer.data)
                        and len(mine.indices) == len(store.indices)
                        and all(_tvm().ir.structural_equal(self.env.subst(a), self.env.subst(b))
                                for a, b in zip(mine.indices, store.indices))):
                    continue
                self._check_storage_layout(mine.buffer)
                if not storage_compatible(self._source_buffer(mine.buffer), self._source_buffer(store.buffer)):
                    continue
                other = operands[1-index]
                target_reads = []
                tirx.stmt_functor.post_order_visit(other, lambda n: target_reads.append(n)
                    if isinstance(n, tirx.BufferLoad) and n.buffer.data.same_as(store.buffer.data) else None)
                if not target_reads:
                    return reducer, other
            raise Refusal("EXPRESSION_DOMAIN_UNSUPPORTED",
                          "guarded implicit accumulation needs an unchanged target-free terms subtree")

        def is_target(node: Any) -> bool:
            return isinstance(node, tirx.BufferLoad) and node.buffer.same_as(store.buffer)

        def mentions_target(expr: Any) -> bool:
            hits: List[Any] = []
            tirx.stmt_functor.post_order_visit(tirx.Evaluate(expr), lambda n: hits.append(n) if is_target(n) else None)
            return bool(hits)

        select = value if isinstance(value, tirx.Select) else (
            tirx.Select(*value.args) if isinstance(value, tirx.Call) and _op_name(value) == "tirx.if_then_else" else None)
        if select is not None and is_target(select.false_value):
            if not mentions_target(select.true_value) and mentions_target(select.condition):
                # t = c(t, f) ? f : t keeps a running extremum (max, min, argmax with NaN rules)
                return "max", tirx.Select(select.condition, select.true_value, select.true_value)
            if not mentions_target(select.condition):                     # if c: t = t (+) f
                reducer, term = self._combiner(store, select.true_value)
                return reducer, tirx.Select(select.condition, term, tirx.const(0, term.dtype))
        for kind, reducer in ((tirx.Add, "sum"), (tirx.Max, "max"), (tirx.Min, "min")):
            if isinstance(value, kind):
                for mine, other in ((value.a, value.b), (value.b, value.a)):
                    if is_target(mine):
                        return reducer, other
        if isinstance(value, tirx.Call) and _op_name(value) in ("tl.max_nan", "tl.min_nan") and len(value.args) == 2:
            for mine, other in ((value.args[0], value.args[1]), (value.args[1], value.args[0])):
                if is_target(mine):
                    return ("max" if "max" in _op_name(value) else "min"), other
        raise Refusal("PARALLEL_UNSUPPORTED", "%s is written by fewer lanes than run and is not an "
                      "accumulation (t = t + f, max or min)" % store.buffer.name)

    def _hidden(self, base: str, shape: Tuple[int, ...], dtype: Any) -> Buf:
        """A register tile the IR keeps implicit (element-wise global access, accumulation terms, lane scalars)."""

        shape = tuple(e for e in shape if e != 1) or (1,)
        name, n = base, 0
        while name in self.bufs and (self.bufs[name].shape != shape or self.bufs[name].dtype != _dtype(dtype)
                                    or self.bufs[name].origin is None or not self.bufs[name].origin.synthetic) \
                or name in set(getattr(self, "names", {}).values()):
            n += 1
            name = "%s%d" % (base, n)
        self.bufs.setdefault(name, Buf(name, "register", shape, _dtype(dtype), base=name,
                            origin=SourceBuffer("synthetic:" + name, "register", _dtype(dtype), shape, synthetic=True)))
        return self.bufs[name]

    def _pointwise_slice(self, buffer: Any, indices: Sequence[Any], lanes: List[Tuple[Any, int, str]]
                         ) -> Tuple[Slice, Tuple[int, ...], List[Tuple[Any, int, str]]]:
        """Global element access -> tensor slice, the tile shape it covers and the lanes that index it.

        Per dimension the index is ``axis*n + lanes`` (a tile), ``lanes`` (the whole
        dimension; lanes beyond it are masked), ``axis`` (a pick), or a constant
        range. Several lanes in one dimension must form one contiguous range
        (``i*8 + j`` with ``j < 8``). An index that is affine only as a flat
        row-major offset (``x[e // c, e % c]``) reads the tensor as one dimension.
        """

        tirx = self.tirx
        self._check_storage_layout(buffer)
        require_element_bounds(indices, tuple(self.env.const(d, "shape") for d in buffer.shape), self.env, what=buffer.name)
        tensor = self._declared_tensor(buffer)
        unit = {l[0]: tirx.IntImm(l[0].dtype, 0) for l in lanes if l[1] == 1}
        indices = [self._split_axes(self.env.symbolic(tirx.stmt_functor.substitute(i, unit) if unit else i)) for i in indices]
        shape = [self.env.const(d, "shape") for d in buffer.shape]
        try:
            return self._element_slice(tensor, shape, indices, lanes)
        except Refusal as refusal:
            if refusal.code != "INDEX_UNSUPPORTED" or len(indices) < 2:
                raise
            strides = [1] * len(shape)
            for d in range(len(shape) - 2, -1, -1):
                strides[d] = strides[d + 1] * shape[d + 1]
            declared = [self.env.const(x, "stride") for x in buffer.strides] if len(buffer.strides) else strides
            if declared != strides:
                raise
            flat = self.env.symbolic(sum((i * k for i, k in zip(indices, strides)), tirx.IntImm(indices[0].dtype, 0)))
            try:
                return self._element_slice(self._flat(tensor, "%s element access" % tensor.name), [_elements(shape)], [flat], lanes)
            except Refusal:
                raise refusal

    def _split_lanes(self, indices: List[Any], lanes: List[Tuple[Any, int, str]]
                     ) -> Tuple[List[Any], List[Tuple[Any, int, str]]]:
        """``i // c`` and ``i % c`` of a lane ``i`` (c dividing its extent) become two lanes of extents
        n/c and c; several lanes then read one element (``i // 2``) or one lane walks a row (``tx // 32``)."""

        tirx = self.tirx
        derived: Dict[Tuple[int, int, bool], Tuple[Any, int, str]] = {}
        extra: List[Tuple[Any, int, str]] = []

        def post(node):
            if isinstance(node, (tirx.FloorDiv, tirx.FloorMod)) and isinstance(node.b, tirx.IntImm) and isinstance(node.a, tirx.Var):
                lane = next((l for l in lanes if l[0].same_as(node.a) and l[1] > 1), None)
                c = int(node.b.value)
                if lane is None or c <= 1 or lane[1] % c:
                    return None
                is_div = isinstance(node, tirx.FloorDiv)
                key = (id(lane[0]), c, is_div)
                if key not in derived:
                    var = tirx.Var("%s_%s%d" % (lane[0].name, "div" if is_div else "mod", c), lane[0].dtype)
                    derived[key] = (var, lane[1] // c if is_div else c, lane[2])
                    extra.append(derived[key])
                    self.lane_origin[var] = lane
                return derived[key][0]
            return None

        out = [tirx.stmt_functor.ir_transform(tirx.Evaluate(i), None, post, ["tirx.FloorDiv", "tirx.FloorMod"]).value
               for i in indices]
        return out, extra

    def _element_slice(self, tensor: Tensor, shape: List[int], indices: List[Any], lanes: List[Tuple[Any, int, str]]
                       ) -> Tuple[Slice, Tuple[int, ...], List[Tuple[Any, int, str]]]:
        indices, extra = self._split_lanes(list(indices), lanes)
        active = [l for l in lanes if l[1] > 1] + extra
        lane_vars = [l[0] for l in active]
        items: List[Any] = []
        tile: List[int] = []
        used: List[Tuple[Any, int, str]] = []
        box: List[Optional[Tuple[str, int, int]]] = [None] * len(indices)
        what = "%s element access" % tensor.name
        for dim, index in enumerate(indices):
            if dim in tensor.squeeze:
                continue
            terms = _affine(index, self._axis_vars() + lane_vars)
            if terms is None:
                raise Refusal("INDEX_UNSUPPORTED", "%s index %s is not affine" % (tensor.name, index))
            full = shape[dim]
            lane_terms = sorted(((next(l for l in active if l[0].same_as(v)), c) for v, c in terms[0].items()
                                 if any(v.same_as(x) for x in lane_vars)), key=lambda e: e[1])
            axis = {v: c for v, c in terms[0].items() if not any(v.same_as(x) for x in lane_vars)}
            offset = terms[1]
            if not lane_terms:
                if not axis:
                    if not 0 <= offset < full:
                        raise Refusal("INDEX_UNSUPPORTED", "%s[dim %d] is the constant %s" % (tensor.name, dim, offset))
                    box[dim] = ("range", offset, 1)          # the view drops this dimension...
                    items.append(("const", dim))             # ...unless nothing else spans the register tile
                    continue
                axes, first, count = self._pick_range(index, what)
                if (first, count) != (0, full):
                    if first < 0 or first + count > full:
                        raise Refusal("INDEX_UNSUPPORTED", "%s[dim %d] picks %d of %d at %d" % (tensor.name, dim, count, full, first))
                    box[dim] = ("range", first, count)
                items.append(("pick", axes))
                continue
            stride = 1
            for lane, coeff in lane_terms:
                if coeff != stride:
                    raise Refusal("INDEX_UNSUPPORTED", "%s index %s is not one contiguous lane range" % (tensor.name, index))
                stride *= lane[1]
            for lane, _c in lane_terms:
                origin = next((o for v, o in self.lane_origin.items() if v.same_as(lane[0])), lane)
                if not any(origin[0].same_as(u[0]) for u in used):
                    used.append(origin)
            if not axis:
                if offset == 0 and stride >= full:
                    if stride > full:
                        raise Refusal("TARGET_ACCESS_PREDICATE_UNSUPPORTED", "%s: excess lanes require an explicit proved tail predicate" % what)
                    items.append(("full",))
                    tile.append(full)
                elif 0 <= offset and offset + stride <= full:
                    box[dim] = ("range", offset, stride)
                    items.append(("full",))
                    tile.append(stride)
                else:
                    raise Refusal("INDEX_UNSUPPORTED", "%s[dim %d] covers %d of %d at %d" % (tensor.name, dim, stride, full, offset))
                continue
            if len(axis) != 1:
                raise Refusal("INDEX_UNSUPPORTED", "%s index %s is not axis*tile + lanes" % (tensor.name, index))
            (var, coeff), = axis.items()
            if coeff == stride:
                box[dim] = _tile_cover(offset, stride, self._axis_extent(var), full)
                items.append(("tile", self._axis_name(var)))
            elif coeff % stride == 0 and offset % stride == 0 and 0 <= offset < coeff:
                box[dim] = ("blocks", coeff // stride, offset // stride)
                items.append(("tile", self._axis_name(var)))
            else:
                raise Refusal("INDEX_UNSUPPORTED", "%s index %s is not axis*tile + lanes" % (tensor.name, index))
            tile.append(stride)
        if not any(box):
            if not tensor.name.endswith("@flat"):
                self._whole(tensor, what)
            return Slice(tensor.name, tuple(i for i in items if i[0] != "const")), tuple(tile) or (1,), used
        if tensor.name.endswith("@flat"):
            raise Refusal("INDEX_UNSUPPORTED", "%s: a part of the flat view" % what)
        consts = [i for i, item in enumerate(items) if item[0] == "const"]
        if consts and all(item[0] in ("pick", "const") for item in items):
            keep = consts[-1]                            # one element: keep a dimension of extent 1
            box[items[keep][1]] = ("cell", box[items[keep][1]][1], 1)
            items[keep] = ("full",)
            tile = [1] + tile
        items = [item for item in items if item[0] != "const"]
        return Slice(self._view(tensor, box, what), tuple(items)), tuple(tile) or (1,), used


def _tile_cover(offset: int, tile: int, count: Optional[int], full: int) -> Optional[Tuple[str, int, int]]:
    """None for tiles of the whole dimension, a range view for tiles of part of it; raises if neither."""

    if count is None or (offset == 0 and full <= count * tile < full + tile):
        return None
    if offset % tile == 0 and 0 <= offset and offset + count * tile <= full:
        return ("range", offset, count * tile)
    raise Refusal("INDEX_UNSUPPORTED", "%d tiles of %d at %d do not fit a dimension of %d" % (count, tile, offset, full))


def _disjoint(a: Optional[Tuple[str, int, int]], b: Optional[Tuple[str, int, int]], full: int) -> bool:
    """Two view specs of one dimension select disjoint elements."""

    a = None if a is None else (("range",) + tuple(a[1:]) if a[0] == "cell" else a)
    b = None if b is None else (("range",) + tuple(b[1:]) if b[0] == "cell" else b)
    if a is None or b is None or a[0] != b[0]:
        return False
    if a[0] == "range":
        return a[1] + a[2] <= b[1] or b[1] + b[2] <= a[1]
    return a[1] == b[1] and a[2] != b[2]


def _broadcasts(shape: Tuple[int, ...], target: Tuple[int, ...]) -> bool:
    if tuple(shape) == tuple(target) or _elements(shape) == 1:
        return True
    if len(shape) > len(target):
        return False
    return all(a == b or a == 1 for a, b in zip(reversed(shape), reversed(target)))


def _merge_ring(*rings: Optional[Tuple[str, int]]) -> Optional[Tuple[str, int]]:
    present = [r for r in rings if r is not None]
    if not present:
        return None
    offsets = {r[1] for r in present}
    if len(offsets) > 1:
        raise Refusal("RING_INDEX_UNSUPPORTED", "one operation reads ring slots of different iterations")
    return present[0]
