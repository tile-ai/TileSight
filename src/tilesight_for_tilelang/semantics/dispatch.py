"""Exact noncluster TileLang CTA permutations; no structural interpretation.

Mirrors src/tl_templates/cuda/threadblock_swizzle.h. Coordinates here are
physical-tag ordered XYZ, before normalized grid splits or builder reversal.
The caller still owns lexical scope, final device-grid agreement and cluster
classification. These helpers alone cannot authorize a public launch mapper.
"""
from typing import Iterator, Tuple

from .contracts import CtaSwizzle


ROW = "rasterization2DRow"
COLUMN = "rasterization2DColumn"
_UINT_MAX = (1 << 32) - 1
_INT_MAX = (1 << 31) - 1
Coordinate = Tuple[int, int, int]
SWIZZLE_ATTRIBUTE = "threadblock_swizzle_pattern"


def decode_swizzle(node):
    """Decode the compiler tuple once; the recursive node retains the result."""
    from tilelang import tvm
    t = tvm.tirx
    value = node.attribute("value")
    if (not isinstance(value, t.Call) or
            getattr(value.op, "name", "") not in ("tir.tvm_tuple", "tirx.tvm_tuple") or
            len(value.args) < 2 or not isinstance(value.args[0], t.StringImm) or
            not isinstance(value.args[1], t.IntImm)):
        return None, ("cta_swizzle_tuple_not_interpreted",)
    spec = CtaSwizzle(str(value.args[0].value), int(value.args[1]), node.source)
    # Geometry-independent checks share the exact same mechanism/panel rules.
    gap = swizzle_gap(spec, (1, 1, 1))
    return spec, (gap,) if gap else ()


def swizzle_gap(spec: CtaSwizzle, grid: Coordinate) -> str | None:
    """Return an explicit local interpretation gap, not a kernel diagnosis.

    CUDA uses unsigned-32 intermediate arithmetic. Unbounded Python arithmetic
    represents that template only when all relevant intermediates fit. Panel
    width is the signed-int template parameter emitted by codegen.
    """
    if spec.mechanism not in (ROW, COLUMN):
        return "cta_swizzle_mechanism_not_interpreted"
    if type(spec.panel_width) is not int or not 0 < spec.panel_width <= _INT_MAX:
        return "cta_swizzle_panel_not_representable"
    if (not isinstance(grid, (tuple, list)) or len(grid) != 3 or
            any(type(n) is not int or not 0 < n <= _UINT_MAX for n in grid)):
        return "cta_swizzle_physical_grid_not_resolved"
    x, y, _z = grid
    total = x * y
    size = spec.panel_width * (x if spec.mechanism == ROW else y)
    # ceil_div is (grid_size + panel_size - 1) in unsigned arithmetic.
    # The C++ addition happens before subtraction: require total+size to fit,
    # not merely the final mathematical total+size-1.
    if total > _UINT_MAX or size > _UINT_MAX or total + size > _UINT_MAX:
        return "cta_swizzle_unsigned_arithmetic_not_representable"
    return None


def _geometry(spec: CtaSwizzle, grid: Coordinate):
    gap = swizzle_gap(spec, grid)
    if gap:
        # Programming precondition, not an admission rule: projection callers
        # use swizzle_gap first and retain its result in local diagnostics.
        raise ValueError(gap)
    x, y, _z = grid
    dimension = x if spec.mechanism == ROW else y
    size = spec.panel_width * dimension
    return dimension, size, (x * y + size - 1) // size


def _coordinate(spec, grid, coordinate, geometry):
    x, y, z = coordinate
    gx, gy, _gz = grid
    dimension, size, panels = geometry
    linear = x + y * gx
    panel, offset = divmod(linear, size)
    stride = (spec.panel_width if panel + 1 < panels
              else (gx * gy - panel * size) // dimension)
    cross, along = divmod(offset, stride)
    if spec.mechanism == ROW:
        return (gx - 1 - cross if panel & 1 else cross,
                along + panel * spec.panel_width, z)
    return (along + panel * spec.panel_width,
            gy - 1 - cross if panel & 1 else cross, z)


def swizzle_coordinate(spec: CtaSwizzle, grid: Coordinate,
                       coordinate: Coordinate) -> Coordinate:
    """One original physical CTA -> its logical XYZ, without enumeration."""
    geometry = _geometry(spec, grid)
    if (not isinstance(coordinate, (tuple, list)) or len(coordinate) != 3 or
            any(type(c) is not int or not 0 <= c < n for c, n in zip(coordinate, grid))):
        raise ValueError("CTA coordinate is outside the resolved physical grid")
    return _coordinate(spec, grid, coordinate, geometry)


def swizzle_coordinates(spec: CtaSwizzle, grid: Coordinate) -> Iterator[Coordinate]:
    """Logical XYZ in physical X-fastest dispatch order, streamed once.

    Work-group evaluation must use these original-axis logical coordinates;
    normalized split/axis-order conversion happens only afterward.
    """
    geometry = _geometry(spec, grid)
    gx, gy, gz = grid
    for z in range(gz):
        for y in range(gy):
            for x in range(gx):
                yield _coordinate(spec, grid, (x, y, z), geometry)


def dispatch_payload(dispatch):
    """Compact, public evidence; full permutations remain in the target IR."""
    if dispatch is None:
        return None
    return {"mapper": "explicit_order", "mechanism": dispatch.swizzle.mechanism,
            "panel_width": dispatch.swizzle.panel_width,
            "source": dispatch.swizzle.source.node_id, "scope": "launch",
            "physical_grid": list(dispatch.physical_grid),
            "original_axes": dict(dispatch.original_axes), "work_axes": list(dispatch.work_axes),
            "splits": {name: list(parts) for name, parts in dispatch.splits},
            "coordinate_count": len(dispatch.order)}
