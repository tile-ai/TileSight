"""Ordered single evaluation of proved same-domain lexical definitions.

This target gate handles full, coordinate-identical global operands and shared
destinations only. Source contexts remain the address authority; projected
contexts are used exclusively for value work. No selected reads or synchronization
are inferred here.
"""

from dataclasses import replace

from .accesses import access_mode, bind_accesses, full_element_coverage
from .contracts import (DefinitionMaterializationPlan, DefinitionMaterializationStep,
                        ElementDefinition, MaterializedValue, Op)
from .definitions import DefinitionProjection
from .operations import _count_ops, _elements, _dtype
from .provenance import stamp_outputs
from ..errors import Refusal


def _reject(message):
    raise Refusal("DEFINITION_MATERIALIZATION_UNSUPPORTED", message)


def prepare_materialization(walker, inventory, ownership, definitions, stores, actor):
    """Preflight all products before publishing any to the caller's program.

    Buffer declarations may be reserved during preflight. Failure aborts the
    analysis; callers must not reuse this walker to fall back to duplicated work.
    """
    from tilelang import tvm
    t = tvm.tirx
    projection = DefinitionProjection(ownership)
    selected = {record.statement.var for record in ownership.definitions}
    first = ownership.definitions[0]
    canonical_shape = canonical_indices = None
    prepared = {}

    def same_map(shape, indices, env):
        return shape == canonical_shape and len(indices) == len(canonical_indices) and all(
            env.analyzer.can_prove_equal(a, b) for a, b in zip(indices, canonical_indices))

    def logical_map(buffer, indices, env):
        shape = tuple(env.const(dim, "materialized value shape") for dim in buffer.shape)
        kept = [index for index, n in enumerate(shape) if n != 1]
        return (tuple(shape[index] for index in kept) or (1,),
                tuple(indices[index] for index in kept) or (t.IntImm("int32", 0),))

    # Prove actual coordinate identity, independently of the work projection.
    for store in stores:
        if str(store.statement.buffer.scope()) not in ("shared", "shared.dyn"):
            _reject("materialized consumers require shared destinations")
        indices = tuple(store.context.subst(i) for i in store.statement.indices)
        lanes, env, indices = inventory._physical_lanes(first, store.context, indices)
        shape, coords = logical_map(store.statement.buffer, indices, env)
        if canonical_shape is None:
            canonical_shape, canonical_indices = shape, coords
        if not same_map(shape, coords, env):
            _reject("destinations do not share the same canonical coordinate map")
        if not full_element_coverage(coords, shape, lanes, env):
            _reject("canonical coordinates do not cover the execution domain bijectively")
        prepared[store.source] = (env, tuple(lanes), tuple(indices))

    ordered = sorted((*definitions, *stores), key=lambda record: inventory.order[record.source])
    for record in definitions:
        if record.statement.var not in selected:
            # Do not move an unrelated single-consumer computation to its store.
            raw = record.statement.value
            scalar = isinstance(raw, (t.Var, t.IntImm, t.FloatImm)) and isinstance(
                    record.context.subst(raw, preserve_evaluation=True), (t.Var, t.IntImm, t.FloatImm)) \
                    and inventory.memory_free_binding(record.statement.var)
            if not scalar and not inventory.pure_address_binding(record.statement.var):
                _reject("unowned nontrivial binding requires its own evaluation plan")
        else:
            inventory._same_lanes(first, record)
        lanes, env, _indices = inventory._physical_lanes(first, record.context, ())
        prepared[record.source] = (env, tuple(lanes), ())

    values = {}
    steps = []
    read_temporaries = set()

    def coordinate_access(buf, mode, lanes):
        access = walker._logical_access(buf, mode, actor, lanes)
        count = _elements(canonical_shape)
        return replace(access, indices=tuple(map(str, canonical_indices)),
                       normalized_indices=tuple(map(str, canonical_indices)),
                       index_expressions=canonical_indices, normalized_expressions=canonical_indices,
                       extents=tuple(1 for _ in canonical_shape),
                       proof="definition_canonical_full_map", executed_elements=count,
                       footprint_elements=count)

    def expression(raw, env):
        work_env = env.with_value_operands(projection)
        # Input contents can prove addresses, but cannot erase an actual load
        # or the arithmetic that consumes it from the workload description.
        work_env.contents = {}
        value = work_env.subst(raw, preserve_evaluation=True)
        inline = {symbol: binding.scalar for symbol, binding in values.items() if binding.scalar is not None}
        if inline:
            value = t.stmt_functor.substitute(value, inline)
        return value, work_env

    def compute(raw, env, lanes, products):
        value, work_env = expression(raw, env)
        # Preserve original-leaf identity rather than creating an unproduced
        # tile for arbitrary expressions that happen to simplify to zero work.
        if isinstance(value, t.Var) and value in values:
            return values[value], "alias"
        if isinstance(raw, (t.Var, t.IntImm, t.FloatImm)) and isinstance(value, (t.Var, t.IntImm, t.FloatImm)):
            return MaterializedValue(scalar=value), "inline"
        loads, symbols = [], []
        original_loads = []
        t.stmt_functor.post_order_visit(raw, lambda node: original_loads.append(node)
                                       if isinstance(node, t.BufferLoad) else None)
        def collect(node):
            if isinstance(node, t.BufferLoad):
                if not any(node.buffer.data.same_as(previous.buffer.data)
                           and tvm.ir.structural_equal(node, previous) for previous in loads):
                    loads.append(node)
            elif isinstance(node, t.Var) and node in values and node not in symbols:
                symbols.append(node)
        t.stmt_functor.post_order_visit(value, collect)
        # TVM structural equality can alpha-rename Buffer.data even when two
        # loads refer to different physical inputs. Counting works on value
        # operands, never structural BufferLoad equality. Reuse one opaque
        # typed leaf only for the exact physical load identity proved above.
        read_symbols = [t.Var("loaded_value", load.dtype) for load in loads]
        def work_leaf(node):
            if isinstance(node, t.BufferLoad):
                for load, symbol in zip(loads, read_symbols):
                    if node.buffer.data.same_as(load.buffer.data) and tvm.ir.structural_equal(node, load):
                        return symbol
            return None
        counted = t.stmt_functor.ir_transform(t.Evaluate(value), None, work_leaf, ["tirx.BufferLoad"]).value
        work, dtype = _count_ops(counted, work_env)
        if not work and not isinstance(value, t.BufferLoad):
            _reject("zero-work expression has no proved materialized operand")
        read_values = []
        for load in loads:
            indices = tuple(env.subst(i) for i in load.indices)
            shape, coords = logical_map(load.buffer, indices, env)
            walker._check_storage_layout(load.buffer)
            if str(load.buffer.scope()) != "global" or not same_map(shape, coords, env):
                _reject("global operand requires a full canonical coordinate map")
            # Only the original address environment is installed here. The
            # opaque work symbols never participate in access validation.
            begin = len(products)
            original = next((node for node in original_loads if node.buffer.data.same_as(load.buffer.data)
                and len(node.indices) == len(indices) and all(env.analyzer.can_prove_equal(env.subst(a), b)
                    for a, b in zip(node.indices, indices))), None)
            if original is None:
                _reject("resolved global load has no original source occurrence")
            name, shape, _row, access = walker._element_operand(load, list(lanes), actor, products,
                          read_temporaries=read_temporaries, original_indices=original.indices)
            if shape != canonical_shape:
                _reject("global operand projection changes canonical shape")
            buf = walker.bufs[name]
            if len(products) != begin + 1 or products[-1][1].kind != "load":
                _reject("expected one unconverted global load")
            producer = products[-1][1]
            producer.accesses = (producer.accesses[0], coordinate_access(buf, "write", lanes))
            # Retain the exact physical load projection and its participation.
            access = replace(access, indices=tuple(map(str, coords)), normalized_indices=tuple(map(str, coords)),
                             index_expressions=coords, normalized_expressions=coords)
            read_values.append(MaterializedValue(buf, access))
        for symbol in symbols:
            binding = values[symbol]
            if binding.buffer is not None and not any(item.buffer.name == binding.buffer.name for item in read_values):
                read_values.append(binding)
        if not work:
            if len(read_values) != 1 or not isinstance(value, t.BufferLoad):
                _reject("pure load has ambiguous value producers")
            return read_values[0], "load"
        buf = walker._hidden(walker._unique("defined_value"), canonical_shape, value.dtype)
        write = coordinate_access(buf, "write", lanes)
        inputs = tuple(binding.buffer.name for binding in read_values)
        accesses = tuple(replace(binding.access, mode="read", sources=(walker._source,)) for binding in read_values)
        products.append((actor, bind_accesses(Op("elementwise", walker._unique("define"), inputs=inputs,
                         output=buf.name, ops=work, compute_dtype=dtype), *accesses, write)))
        return MaterializedValue(buf, access_mode(write, "read")), "compute"

    previous_source = getattr(walker, "_source", None)
    try:
        for record in ordered:
            env, lanes, indices = prepared[record.source]
            products = []
            walker._source = record.source
            with walker._environment(env):
                if isinstance(record, ElementDefinition):
                    var = record.statement.var
                    if var not in selected:
                        treatment = "inline"
                    else:
                        binding, treatment = compute(record.statement.value, env, lanes, products)
                        operand = next(o for o in projection.for_context(env) if o.variable.same_as(var))
                        # An original alias shares the exact parent symbol.
                        if operand.symbol in values and values[operand.symbol] is not binding:
                            old = values[operand.symbol]
                            if old.scalar is None or binding.scalar is None or not tvm.ir.structural_equal(old.scalar, binding.scalar):
                                _reject("alias changes an existing materialized value")
                        values[operand.symbol] = binding
                else:
                    binding, treatment = compute(record.value, env, lanes, products)
                    if binding.buffer is None:
                        _reject("shared assignment has no produced register value")
                    target = walker._buf(record.statement.buffer)
                    if binding.buffer.dtype != target.dtype or _dtype(record.value.dtype) != target.dtype:
                        _reject("shared assignment requires an explicit source conversion")
                    write = walker._element_access(record.statement.buffer, target.name, "write", indices,
                                list(lanes), actor, target, original_indices=record.statement.indices)
                    products.append((actor, bind_accesses(Op("move", walker._unique("store_defined"),
                                          src=binding.buffer.name, dst=target.name, engine="ldst"),
                                          replace(binding.access, sources=(record.source,)), write)))
                    treatment += "_store"
            stamp_outputs(products, record.source)
            steps.append(DefinitionMaterializationStep(record, treatment, lanes, tuple(products)))
    finally:
        walker._source = previous_source
    return DefinitionMaterializationPlan(ownership, canonical_shape, canonical_indices, tuple(steps))


def publish_materialization(walker, plan, out):
    """Publish only a complete preflight, preserving source-event ownership."""
    for step in plan.steps:
        out.extend(step.products)
        if step.record.event_id is not None:
            walker._events().finish(step.record.event_id, step.products)
