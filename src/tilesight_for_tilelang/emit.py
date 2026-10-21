"""Neutral tile program -> TileSight ``KernelBuilder`` calls."""

from __future__ import annotations
from dataclasses import replace

from typing import Any, Dict, List, Optional, Tuple

from .errors import Refusal
from .semantics.contracts import (Buf, CtaTrips, Op, Program, Slice, EmittedProgram,
                                 LoopEmission, RelationEndpoint, TypedRelation)
from .semantics.emission import inject_relations, source_map
from .semantics.target import copy_mechanisms, mapped_input_descriptor


def build(program: Program, sight: Any, *, residency: Any = "auto", mechanisms: Tuple[str, ...] = (),
          metadata: Optional[Dict[str, Any]] = None) -> Any:
    """Compatibility entry returning only the official Program."""
    return emit_program(program, sight, residency=residency, mechanisms=mechanisms, metadata=metadata).program


def emit_program(program: Program, sight: Any, *, residency: Any = "auto", mechanisms: Tuple[str, ...] = (),
                 metadata: Optional[Dict[str, Any]] = None, progress=None) -> EmittedProgram:
    if progress is not None:
        progress.enter("target_emission")
    choices = copy_mechanisms(program, mechanisms)
    dispatch = (sight.ExplicitOrder(program.cta_dispatch.order, label="tilelang_cta_swizzle")
                if program.cta_dispatch is not None else "linear_block_id")
    kb = sight.KernelBuilder("main", grid=dict(program.grid), threads=program.threads, residency=residency,
                             dispatch_order=dispatch, metadata=dict(metadata or {}))
    tiles = sight.tiles
    tensors = {name: kb.tensor(name, t.shape, t.dtype) for name, t in program.tensors.items()}
    refs: Dict[str, Any] = {}
    products: Dict[str, Any] = {}
    by_adapter: Dict[str, List[Any]] = {}
    pending_relations: List[Any] = []
    loop_emissions: List[LoopEmission] = []
    temporary: Dict[str, Any] = {}
    operand_delegations: Dict[int, tuple] = {}
    delegated: List[Any] = []

    def temp(name, shape, dtype):
        if name in temporary:
            existing = temporary[name]
            if existing.shape != shape or existing.dtype != dtype:
                raise Refusal("DTYPE_CONVERSION_UNSUPPORTED", "conversion temporary has incompatible declarations")
            return existing
        candidate = name
        while candidate in program.buffers or candidate in program.tensors or candidate in refs:
            candidate += "_generated"
        temporary[name] = kb.fragment(candidate, shape, dtype)
        refs[candidate] = temporary[name]
        return temporary[name]

    def ref(name: str) -> Any:
        if name not in refs:
            buf: Buf = program.buffers[name]
            if buf.storage == "smem":
                refs[name] = kb.shared(name, buf.shape, buf.dtype, stages=buf.slots)
            else:
                refs[name] = kb.fragment(name, buf.shape, buf.dtype, carried=buf.carried)
        delegated.append(refs[name])
        return refs[name]

    def view(sl: Slice) -> Any:
        items = []
        for item in sl.items:
            if item[0] == "tile":
                items.append(tiles(item[1]))
            elif item[0] == "pick":
                items.append(tuple(item[1]))
            else:
                items.append(slice(None))
        if all(isinstance(item, tuple) for item in items):
            # one element per CTA: walking the last single-axis pick in tiles of 1 reads the same element
            last = next((i for i in range(len(items) - 1, -1, -1) if len(items[i]) == 1), None)
            if last is None:
                raise Refusal("INDEX_UNSUPPORTED", "one element of %s picked only by composite axes" % sl.tensor)
            items[last] = tiles(items[last][0])
        result = tensors[sl.tensor][tuple(items)]
        delegated.append(tensors[sl.tensor])
        return result

    def kwargs(op: Op) -> Dict[str, Any]:
        out: Dict[str, Any] = {"window_offset": op.window} if op.window else {}
        if op.actor:
            out["actor"] = op.actor
        return out

    def operand(name: str, op: Op) -> Any:
        if name in op.row_inputs:
            return kb.row_state(ref(name))
        if name in op.mapped_inputs:
            value = ref(name)
            return kb.mapped(value, mapped_input_descriptor(op, name, operand_shape=value.shape))
        return ref(name)

    def emit(op: Op) -> None:
        delegated.clear()
        def add(method, *args, origin="tile_operation", **options):
            result = method(*args, **options)
            if result.op_id in products:
                raise Refusal("EMITTED_SOURCE_AMBIGUOUS", "Builder returned a duplicate operation ID")
            products[result.op_id] = (op, origin)
            by_adapter.setdefault(op.name, []).append(result)
            return result

        if op.kind == "load":
            dst = program.buffers[op.dst]
            tensor = program.tensors[op.src.tensor]
            engine = choices[op.name].engine
            if tensor.dtype != dst.dtype:
                if dst.storage != "register":
                    raise Refusal("DTYPE_CONVERSION_UNSUPPORTED", "%s converts %s to %s into shared memory"
                                  % (op.name, tensor.dtype, dst.dtype))
                raw = temp(op.dst + "__as_" + tensor.dtype, dst.shape, tensor.dtype)
                add(kb.copy, view(op.src), raw, engine=engine, name=op.name, **kwargs(op))
                add(kb.cast, raw, ref(op.dst), name=op.name + "_convert", origin="representation_conversion", **kwargs(op))
            else:
                add(kb.copy, view(op.src), ref(op.dst), engine=engine, name=op.name, **kwargs(op))
        elif op.kind == "store":
            src = program.buffers[op.src]
            tensor = program.tensors[op.dst.tensor]
            if tensor.dtype != src.dtype:
                if src.storage != "register":
                    raise Refusal("DTYPE_CONVERSION_UNSUPPORTED", "%s converts %s to %s out of shared memory"
                                  % (op.name, src.dtype, tensor.dtype))
                converted = temp(op.src + "__as_" + tensor.dtype, src.shape, tensor.dtype)
                add(kb.cast, ref(op.src), converted, name=op.name + "_convert", origin="representation_conversion", **kwargs(op))
                add(kb.copy, converted, view(op.dst), engine=choices[op.name].engine,
                        name=op.name, **kwargs(op))
            else:
                add(kb.copy, ref(op.src), view(op.dst), engine=choices[op.name].engine,
                        name=op.name, **kwargs(op))
        elif op.kind == "move":
            src, dst = program.buffers[op.src], program.buffers[op.dst]
            if src.storage == "register" and dst.storage == "register":
                cls = "convert" if src.dtype != dst.dtype else "mov"
                add(kb.elementwise, op.name, [ref(op.src)], ref(op.dst), ((cls, 1.0, "cuda"),),
                               compute_dtype="fp32", **kwargs(op))
            elif src.dtype != dst.dtype and dst.storage == "register":
                raw = temp(op.dst + "__raw", dst.shape, src.dtype)
                add(kb.copy, ref(op.src), raw, engine=choices[op.name].engine, name=op.name, **kwargs(op))
                add(kb.cast, raw, ref(op.dst), name=op.name + "_convert", origin="representation_conversion", **kwargs(op))
            elif src.dtype != dst.dtype and src.storage == "register":
                converted = temp(op.src + "__as_" + dst.dtype, src.shape, dst.dtype)
                add(kb.cast, ref(op.src), converted, name=op.name + "_convert", origin="representation_conversion", **kwargs(op))
                add(kb.copy, converted, ref(op.dst), engine=choices[op.name].engine, name=op.name, **kwargs(op))
            else:
                add(kb.copy, ref(op.src), ref(op.dst), engine=choices[op.name].engine, name=op.name, **kwargs(op))
        elif op.kind == "gemm":
            a, b = op.inputs
            add(kb.gemm, ref(a), ref(b), ref(op.output), transpose_b=op.transpose_b, name=op.name, **kwargs(op))
        elif op.kind == "elementwise":
            output = program.buffers[op.output]
            inputs = [operand(name, op) for name in op.inputs if name != op.output or not output.carried]
            add(kb.elementwise, op.name, inputs, ref(op.output), op.ops, compute_dtype=op.compute_dtype,
                           **kwargs(op))
        elif op.kind == "reduce":
            (source,) = op.inputs
            add(kb.reduce, op.name, ref(source), ref(op.output), axis=op.axis, reducer=op.reducer, ops=op.ops,
                      **kwargs(op))
        elif op.kind == "barrier":
            add(kb.sync, op.name, "barrier", actor=op.actor)
        else:
            raise Refusal("OPERATION_UNSUPPORTED", "cannot emit %s" % op.kind)
        # References are recorded where actual Builder arguments are constructed;
        # declarations alone do not establish this product's operand ownership.
        # row_state/mapped wrappers retain the base reference captured by ref().
        operand_delegations[id(op)] = tuple(delegated)

    def walk(items: List[Any], chain=()) -> None:
        for item in items:
            if isinstance(item, Op):
                emit(item)
                continue
            trips = kb.from_work_group() if isinstance(item.trips, CtaTrips) else item.trips
            loop_emissions.append(LoopEmission(item, "main", item.name, chain))
            with kb.loop(item.name, trips, stages=item.stages) as loop:
                if item.prologue:
                    with loop.prologue():
                        walk(item.prologue, chain + ((item.name, "prologue"),))
                scope = chain + ((item.name, "body"),)
                walk(item.body, scope)
                windows = {op.name: op.window for op in item.body if isinstance(op, Op)}
                for role, names in item.issue_order.items():
                    loop.actor_order(role, [(product.op_id, windows[name]) for name in names for product in by_adapter[name]])
                for source, target, distance in item.hints:
                    pending_relations.append((source, target, distance, scope))
                if item.epilogue:
                    with loop.epilogue():
                        walk(item.epilogue, chain + ((item.name, "epilogue"),))

    walk(program.items)
    units = None
    if program.work_groups:
        units = sight.WorkUnits(groups=tuple((gid, sight.WorkGroup(loop_trip_counts=trips)) for gid, trips in program.work_groups),
                                order=tuple(sight.WorkRun(gid, count) for gid, count in program.work_order))
    official = kb.program(name="kernel", work_units=units)
    if progress is not None:
        progress.target_snapshot(
            sites=[{"launch": s.launch, "operation": s.op.op_id, "kind": type(s.op).__name__}
                   for s in official.op_sites()], emission_finished=False)
        progress.enter("target_attribution")
    # Capture Builder-derived reader attribution before adding adapter gates.
    sources = source_map(official, products, sight)
    relations = []
    for source, target, distance, scope in pending_relations:
        first, last = by_adapter[target][0], by_adapter[source][-1]
        origin = products[last.op_id][0]
        relations.append(TypedRelation(RelationEndpoint(last.op_id, "done"), RelationEndpoint(first.op_id, "start"),
                                        scope, distance, rule="normalized_named_barrier_hint", sources=origin.sources,
                                        name="hint:%s->%s" % (last.op_id, first.op_id)))
    official = inject_relations(official, relations, sight)
    emitted = EmittedProgram(official, sources, tuple(relations), tuple(choices.items()),
                             loop_emissions=tuple(loop_emissions))
    if progress is not None:
        from .semantics.emission import emitted_payload
        progress.target_snapshot(attribution=emitted_payload(emitted))
        progress.enter("protocol_supplementation")
    from .semantics.protocols import supplement
    emitted = supplement(program, emitted, sight)
    if progress is not None:
        progress.target_snapshot(attribution=emitted_payload(emitted))
    if program.pending_source_effects is not None:
        from .semantics.recursive_program import effect_coverage_gaps
        emitted = replace(emitted, source_limitations=effect_coverage_gaps(
            program.pending_source_effects, emitted.protocol))
    if progress is not None:
        progress.enter("ordinary_projection")
    from .semantics.dependencies.ordinary_projection import project_ordinary
    from .semantics.product_bindings import product_sites, bind_operands
    bindings = product_sites(program, emitted, products)
    emitted = replace(emitted,
        operand_bindings=bind_operands(bindings, refs, tensors, operand_delegations),
        ordinary=project_ordinary(program, emitted, sight, products, bindings=bindings))
    if progress is not None:
        progress.target_snapshot(attribution=emitted_payload(emitted), emission_finished=True)
        progress.enter("target_ready")
    return emitted
