"""Coordinate-view equivalence, not arbitrary layout/address remapping."""


def dense_strides(shape):
    """Default row-major element strides for an already concrete shape."""
    value, result = 1, []
    for extent in reversed(shape):
        result.insert(0, value)
        value *= extent
    return tuple(result)


def same_coordinate_view(source, target):
    """Can declaration-coordinate input values be read with target indices?

    A recipe belongs to a declaration's logical coordinates, not physical bytes.
    No string comparison, symbolic rewriting or mutable storage state lives here.
    """
    if source is None:
        return False
    if source.same_as(target):
        return True
    from tilelang import tvm
    t = tvm.tirx
    if (not source.data.same_as(target.data) or source.scope() != target.scope()
            or str(source.dtype) != str(target.dtype)):
        return False
    if not all(tvm.ir.structural_equal(getattr(source, field), getattr(target, field))
               for field in ('shape', 'elem_offset', 'axis_separators')):
        return False
    if tvm.ir.structural_equal(source.strides, target.strides):
        return True
    # Separated output axes have independent flattening. A dense stride over
    # the whole shape would describe a different coordinate map.
    if source.axis_separators:
        return False
    # Normalize only constant metadata. Symbolic layouts must already match
    # structurally; default strides do not license a new expression solver.
    if not all(isinstance(dim, t.IntImm) for dim in source.shape):
        return False
    default = dense_strides(tuple(int(dim) for dim in source.shape))
    def concrete(buffer):
        if not buffer.strides:
            return default
        if all(isinstance(value, t.IntImm) for value in buffer.strides):
            return tuple(int(value) for value in buffer.strides)
        return None
    left, right = concrete(source), concrete(target)
    return left is not None and right is not None and left == right
