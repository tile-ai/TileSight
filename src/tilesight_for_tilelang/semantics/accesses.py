"""Access proofs and projections shared by semantic operation consumers."""

from dataclasses import replace
from math import gcd, prod

from ..errors import Refusal


def bind_accesses(op, *accesses):
    """Bind only the operands of this generated operation."""
    if any(access.mode not in ("read", "write") for access in accesses):
        raise ValueError("access mode must be read or write; RMW is two facts")
    op.accesses = tuple(accesses)
    return op


def access_mode(access, mode):
    return replace(access, mode=mode)


def operation_values(op, mode):
    """Logical on-chip operands, projected from actual access facts only."""
    if not op.accesses and op.kind != "barrier":
        raise Refusal("ACCESS_FACTS_MISSING", "%s has no operation-local access facts" % op.name)
    return list(dict.fromkeys(access.value for access in op.accesses
                             if access.mode == mode and access.storage.scope != "global"))


def freeze_slice(value):
    """Freeze an existing, proved Slice; do not interpret its indices again."""
    def freeze(item):
        return tuple(freeze(v) for v in item) if isinstance(item, (list, tuple)) else item
    return (value.tensor, freeze(value.items))


def validate_load_projection(access, producers):
    projection = access.projection
    producer = producers.get(projection.producer_op) if producers is not None else None
    failure = "%s lacks a consistent producing load projection" % access.value
    if producer is None or producer.kind != "load" or not hasattr(producer.src, "tensor"):
        raise Refusal("TARGET_ACCESS_PROJECTION_UNSUPPORTED", failure)
    source = projection.source_access
    source_reads = [a for a in producer.accesses if a.mode == "read" and a.storage.scope == "global"]
    writes = [a for a in producer.accesses if a.mode == "write"]
    if (len(source_reads) != 1 or source is not source_reads[0]
            or len(writes) != 1 or not writes[0].storage.synthetic
            or projection.source_slice != freeze_slice(producer.src)
            or projection.logical_shape != writes[0].storage.shape
            or access.storage != writes[0].storage or access.value != writes[0].value
            or access.mode != "read" or access.coverage != "full"
            or access.footprint_elements != prod(projection.logical_shape)
            or access.executed_elements != source.executed_elements
            or access.participation is not source.participation
            or access.predicate_expressions is not source.predicate_expressions
            or access.predicate != source.predicate):
        raise Refusal("TARGET_ACCESS_PROJECTION_UNSUPPORTED", failure)


def validate_value_projection(op, producers=None, *, verify_producers=True):
    """Legacy target fields are a projection, never a second access authority."""
    reads, writes = set(operation_values(op, "read")), set(operation_values(op, "write"))
    if op.kind == "barrier":
        if reads or writes:
            raise Refusal("ACCESS_FACTS_INCONSISTENT", "a control marker cannot own buffer accesses")
        return
    fields_read = set(op.inputs)
    if isinstance(op.src, str):
        fields_read.add(op.src)
    if op.accumulate and op.output:
        fields_read.add(op.output)
    fields_write = {op.output} if op.output else {op.dst} if isinstance(op.dst, str) else set()
    if fields_read != reads or fields_write != writes:
        raise Refusal("ACCESS_FACTS_INCONSISTENT", "%s target operands disagree with access facts" % op.name)
    if not set(op.row_inputs + op.mapped_inputs) <= reads:
        raise Refusal("ACCESS_FACTS_INCONSISTENT", "%s mapped operands are not proved reads" % op.name)
    for name in op.mapped_inputs:
        mapped = [a for a in op.accesses if a.mode == "read" and a.value == name]
        for access in mapped:
            require_mapped_read(access)
    if verify_producers:
        for access in op.accesses:
            if access.projection is not None:
                validate_load_projection(access, producers)


def require_mapped_read(access):
    """Consume retained address facts, without rebuilding their source context.

    Selected reads describe an image inside the original allocation. They are
    not producing-load projections, full writes, or new physical buffers.
    """
    valid = (access.mode == "read" and
             (bool(access.normalized_expressions) or access.projection is not None))
    if access.coverage == "selected":
        storage, domain = access.storage, access.participation
        rank = len(storage.shape)
        valid = valid and (
            (storage.scope.startswith("shared") or storage.scope == "local.fragment")
            and access.projection is None
            and len(access.normalized_expressions) == rank
            and len(access.index_expressions) == rank
            and access.extents == (1,) * rank
            and access.footprint_elements is not None
            and 0 < access.footprint_elements <= prod(storage.shape)
            and access.footprint_elements <= access.executed_elements
            and access.executed_elements == prod(n for _v, n, _kind in domain.lane_bindings)
            and domain.logical_lanes == tuple((str(v), n, kind) for v, n, kind in domain.lane_bindings))
    else:
        valid = valid and access.coverage == "full"
    if not valid:
        raise Refusal("TARGET_ACCESS_PROJECTION_UNSUPPORTED",
                      "%s lacks a consistent indexed read representation" % access.value)


def validate_program_accesses(operations):
    producers = {}
    for op in operations:
        if op.name in producers:
            raise Refusal("ACCESS_IDENTITY_UNSUPPORTED", "duplicate operation identity %s" % op.name)
        producers[op.name] = op
    for op in operations:
        validate_value_projection(op, producers)


def storage_compatible(left, right):
    """Compare effective layouts while retaining each original declaration."""
    def layout(source):
        strides = source.strides
        if not strides:
            value, effective = 1, []
            for extent in reversed(source.shape):
                effective.insert(0, str(value))
                value *= extent
            strides = tuple(effective)
        return (source.storage_id, source.scope, source.dtype, source.shape,
                strides, source.element_offset, source.synthetic)
    return layout(left) == layout(right)


def full_write_satisfies(reader, read, writer, write):
    """Only a compatible whole physical value proves an ordered read satisfied.

    Logical broadcast lanes may differ. Physical participation and effective
    predicates may not be inferred from a buffer name or body-list position.
    """
    if (reader.actor != writer.actor or read.coverage != "full" or write.coverage != "full"
            or not storage_compatible(read.storage, write.storage)
            or read.footprint_elements is None or read.footprint_elements != write.footprint_elements
            or read.participation.physical_threads != write.participation.physical_threads
            or read.participation.thread_selection != write.participation.thread_selection):
        return False
    def same(a, b):
        if a is b:
            return True
        if isinstance(a, (str, int, float, bool)) and isinstance(b, type(a)):
            return a == b
        if hasattr(a, "same_as") and hasattr(b, "same_as"):
            from tilelang import tvm
            return bool(tvm.ir.structural_equal(a, b))
        return False
    def true_guard(guard):
        if guard is True:
            return True
        if hasattr(guard, "same_as"):
            from tilelang import tvm
            return isinstance(guard, tvm.tirx.IntImm) and str(guard.dtype) == "bool" and int(guard) == 1
        return False
    if any(not true_guard(guard) and not any(same(guard, candidate) for candidate in read.predicate_expressions)
           for guard in write.predicate_expressions):
        return False
    # Legacy/hand-built facts without opaque guards must not gain a proof from
    # omitted expression metadata.
    if write.predicate and not write.predicate_expressions and write.predicate != read.predicate:
        return False
    return True


def require_full_region(mins, extents, shape, env, *, stage=False, what="operand"):
    """Only a proved single stage may be removed from a whole on-chip region."""
    from tilelang import tvm
    t = tvm.tirx
    if len(mins) != len(shape) or len(extents) != len(shape):
        raise Refusal("ACCESS_REGION_UNSUPPORTED", "%s has incompatible region rank" % what)
    for dim, (start, extent, full) in enumerate(zip(mins, extents, shape)):
        start = env.subst(start)
        if dim == 0 and stage:
            if extent != 1:
                raise Refusal("ACCESS_REGION_UNSUPPORTED", "%s spans multiple stage slots" % what)
            bound = env.analyzer.const_int_bound(start)
            if bound.min_value < 0 or bound.max_value >= full:
                raise Refusal("ACCESS_REGION_UNSUPPORTED", "%s stage slot is not proved in bounds" % what)
        elif extent != full or not isinstance(start, t.IntImm) or int(start) != 0:
            raise Refusal("ACCESS_REGION_UNSUPPORTED", "%s is a partial on-chip region; whole-buffer composition is not proved" % what)
    return "single_slot_full_region" if stage else "full_region"


def full_element_coverage(indices, shape, lanes, env, *, allow_repeated=False):
    """Prove a contiguous address bijection, including flattened div/mod reshapes.

    Arithmetic normalization retains correlations in the original lane variables;
    derived i//c and i%c are never independent Cartesian dimensions.
    """
    if len(indices) != len(shape):
        return False
    for index, extent in zip(indices, shape):
        bounds = env.analyzer.const_int_bound(index)
        if bounds.min_value < 0 or bounds.max_value >= extent:
            return False
    # Bounds prove the image is a subset of this buffer. Equal exact image
    # cardinality then proves full coverage, even for correlated broadcast reads.
    unique = linear_footprint(indices, shape, lanes, env)
    return unique == prod(shape) and (allow_repeated or unique == prod(n for _v, n, _k in lanes))


def require_element_bounds(indices, shape, env, *, what):
    """Validate original axes before unit-axis removal or flattened projection."""
    if len(indices) != len(shape):
        raise Refusal("ACCESS_REGION_UNSUPPORTED", "%s has inconsistent index rank" % what)
    for dim, (index, extent) in enumerate(zip(indices, shape)):
        bounds = env.analyzer.const_int_bound(env.subst(index))
        if bounds.min_value < 0 or bounds.max_value >= extent:
            raise Refusal("TARGET_ACCESS_PREDICATE_UNSUPPORTED",
                          "%s axis %d is not proved in bounds; an access guard is required" % (what, dim))


def _digit_image(indices, lanes, env):
    """A proof-only bijective subdivision of the original lane domains.

    Every quotient/remainder of one source lane shares the same digits. This
    deliberately accepts only a divisibility chain, not arbitrary residue sets.
    Neither the operation's source expressions nor its execution count changes.
    """
    from tilelang import tvm
    t = tvm.tirx
    active = [(v, n) for v, n, _ in lanes if n > 1]
    cuts = {v: {1, n} for v, n in active}
    zero = {v: t.IntImm(v.dtype, 0) for v, _ in active}
    valid = True

    def visit(node):
        nonlocal valid
        if not isinstance(node, (t.FloorDiv, t.FloorMod)):
            return
        if not isinstance(node.b, t.IntImm) or int(node.b) <= 0:
            valid = False
            return
        divisor = int(node.b)
        numerator = env.analyzer.simplify(node.a)
        origin = env.analyzer.simplify(t.stmt_functor.substitute(numerator, zero))
        linear = origin
        for var, extent in active:
            point = dict(zero)
            point[var] = t.IntImm(var.dtype, 1)
            coefficient = env.analyzer.simplify(t.stmt_functor.substitute(numerator, point) - origin)
            if not isinstance(coefficient, t.IntImm):
                valid = False
                return
            coefficient = int(coefficient)
            linear += var * coefficient
            if coefficient:
                period = divisor // gcd(abs(coefficient), divisor)
                if 1 < period < extent:
                    cuts[var].add(period)
        remainder = env.analyzer.simplify(numerator - linear)
        if not isinstance(remainder, t.IntImm) or int(remainder):
            valid = False

    for index in indices:
        t.stmt_functor.post_order_visit(index, visit)
    if not valid:
        return None
    child, replacements, digits = env.fork(), {}, []
    for var, extent in active:
        chain = sorted(cuts[var])
        if any(hi % lo for lo, hi in zip(chain, chain[1:])):
            return None
        value = t.IntImm(var.dtype, 0)
        for number, (lo, hi) in enumerate(zip(chain, chain[1:])):
            digit = t.Var("access_digit_%s_%s" % (var.name, number), var.dtype)
            size = hi // lo
            child.bind_range(digit, tvm.ir.Range.from_min_extent(0, size))
            digits.append((digit, size, "proof_digit"))
            value += digit * lo
        replacements[var] = value
    result = tuple(child.analyzer.simplify(t.stmt_functor.substitute(index, replacements)) for index in indices)
    return result, digits, child


def linear_footprint(indices, shape, lanes, env):
    """Prove the image using original lanes, then a finite shared-digit proof."""
    count = _affine_footprint(indices, shape, lanes, env)
    if count is not None:
        return count
    image = _digit_image(indices, lanes, env)
    if image is None:
        return None
    indices, lanes, env = image
    return _affine_footprint(indices, shape, lanes, env)


def _affine_footprint(indices, shape, lanes, env):
    """Unique addresses of a proved injective affine lane map; None if unproved.

    CTA/temporal coordinates remain symbolic constants for one operation. Gaps
    between rows are permitted; repeated or correlated dimensions cannot inflate
    the image into an independent rectangular Cartesian product.
    """
    from tilelang import tvm
    t = tvm.tirx
    flat = t.IntImm("int32", 0)
    for index, extent in zip(indices, shape):
        flat = flat * extent + index
    flat = env.analyzer.simplify(flat)
    active = [(v, n) for v, n, _ in lanes if n > 1]
    zero = {v: t.IntImm(v.dtype, 0) for v, _ in active}
    origin = env.analyzer.simplify(t.stmt_functor.substitute(flat, zero))
    linear, coefficients = origin, []
    for var, extent in active:
        point = dict(zero)
        point[var] = t.IntImm(var.dtype, 1)
        coefficient = env.analyzer.simplify(t.stmt_functor.substitute(flat, point) - origin)
        if not isinstance(coefficient, t.IntImm):
            return None
        coefficient = int(coefficient)
        if coefficient:
            coefficients.append((coefficient, extent))
            linear = linear + var * coefficient
    rest = env.analyzer.simplify(flat - linear)
    if not isinstance(rest, t.IntImm) or int(rest):
        return None
    span, count = 1, 1
    for coefficient, extent in sorted(coefficients):
        if coefficient < span:
            return None
        span += coefficient * (extent - 1)
        count *= extent
    return count


def participation_payload(domain):
    return {"temporal": list(domain.temporal), "work_coordinates": list(domain.work_coordinates),
            "logical_lanes": list(domain.logical_lanes), "physical_threads": domain.physical_threads,
            "thread_selection": domain.thread_selection, "predicates": list(domain.predicates)}


def access_payload(access):
    storage, domain = access.storage, access.participation
    return {"storage_id": storage.storage_id, "scope": storage.scope, "dtype": storage.dtype,
            "storage_shape": list(storage.shape), "strides": list(storage.strides),
            "element_offset": storage.element_offset, "synthetic": storage.synthetic,
            "value": access.value, "mode": access.mode, "indices": list(access.indices),
            "normalized_indices": list(access.normalized_indices), "extents": list(access.extents),
            "coverage": access.coverage, "proof": access.proof,
            "executed_elements": access.executed_elements, "footprint_elements": access.footprint_elements,
            "predicate": access.predicate, "sources": [source.node_id for source in access.sources],
            "initialization_excluded": None if access.initialization_excluded is None else {
                "loop": access.initialization_excluded.loop.node_id,
                "predicate": access.initialization_excluded.predicate,
                "rule": access.initialization_excluded.rule},
            "projection": None if access.projection is None else {
                "producer_op": access.projection.producer_op,
                "source_access": access_payload(access.projection.source_access),
                "source_slice": access.projection.source_slice,
                "logical_shape": access.projection.logical_shape,
                "proof": access.projection.proof},
            "participation": participation_payload(domain)}
