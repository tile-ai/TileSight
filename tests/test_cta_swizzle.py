"""TileLang geometry obligations, independent of parser or target admission."""
from dataclasses import asdict
from itertools import islice, product

import pytest

from tilesight_for_tilelang.semantics.contracts import CtaSwizzle, SourceRef
from tilesight_for_tilelang.semantics.dispatch import (
    COLUMN, ROW, swizzle_coordinate, swizzle_coordinates, swizzle_gap,
)


def spec(mechanism=ROW, width=2):
    return CtaSwizzle(mechanism, width, SourceRef(("root", "dispatch")))


def test_row_partial_tail_and_serpentine_panel_have_independent_expected_order():
    expected = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1),
                (2, 2), (2, 3), (1, 2), (1, 3), (0, 2), (0, 3),
                (0, 4), (1, 4), (2, 4))
    assert tuple(swizzle_coordinates(spec(), (3, 5, 1))) == tuple((x, y, 0) for x, y in expected)


def test_column_partial_tail_and_serpentine_panel_have_independent_expected_order():
    expected = ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2),
                (2, 2), (3, 2), (2, 1), (3, 1), (2, 0), (3, 0),
                (4, 0), (4, 1), (4, 2))
    assert tuple(swizzle_coordinates(spec(COLUMN), (5, 3, 1))) == tuple((x, y, 0) for x, y in expected)


@pytest.mark.parametrize("mechanism", [ROW, COLUMN])
@pytest.mark.parametrize("grid", [(1, 1, 1), (1, 5, 2), (5, 1, 2), (3, 5, 3), (5, 3, 2)])
@pytest.mark.parametrize("width", [1, 2, 4, 10])
def test_permutation_preserves_grid_batches_and_coordinate_lookup(mechanism, grid, width):
    mapping = spec(mechanism, width)
    coords = tuple(swizzle_coordinates(mapping, grid))
    expected = set(product(*(range(n) for n in grid)))
    assert len(coords) == len(expected) and set(coords) == expected
    physical = ((x, y, z) for z in range(grid[2]) for y in range(grid[1]) for x in range(grid[0]))
    assert coords == tuple(swizzle_coordinate(mapping, grid, c) for c in physical)
    plane = grid[0] * grid[1]
    assert all(c[2] == i // plane for i, c in enumerate(coords))


@pytest.mark.parametrize("mechanism,grid,expected", [
    (ROW, (2, 3, 1), ((0, 0, 0), (0, 1, 0), (0, 2, 0), (1, 0, 0), (1, 1, 0), (1, 2, 0))),
    (COLUMN, (2, 3, 1), ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 2, 0), (1, 2, 0))),
])
def test_wide_panel_uses_actual_tail_stride(mechanism, grid, expected):
    assert tuple(swizzle_coordinates(spec(mechanism, 10), grid)) == expected


@pytest.mark.parametrize("width", [0, -1, 1 << 31, True, 2.0, "2"])
def test_panel_gap_is_explicit(width):
    assert swizzle_gap(spec(width=width), (2, 3, 1)) == "cta_swizzle_panel_not_representable"


@pytest.mark.parametrize("grid", [(0, 2, 1), (-1, 2, 1), (2, 3), (True, 2, 1),
                                  (1 << 32, 1, 1), (2, "n", 1), (2, 3, 0), None])
def test_unresolved_or_nonrepresentable_physical_grid_is_local_gap(grid):
    assert swizzle_gap(spec(), grid) == "cta_swizzle_physical_grid_not_resolved"


@pytest.mark.parametrize("mapping,grid", [
    (spec(), (65536, 65536, 1)),                 # XY multiplication
    (spec(width=(1 << 31) - 1), (3, 1, 1)),     # panel multiplication
    (spec(width=1), ((1 << 31), 1, 1)),         # ceil-div intermediate addition
    (spec(COLUMN, 1), (1, (1 << 31), 1)),
])
def test_unsigned_intermediate_overflow_is_not_python_integer_geometry(mapping, grid):
    gap = "cta_swizzle_unsigned_arithmetic_not_representable"
    assert swizzle_gap(mapping, grid) == gap
    with pytest.raises(ValueError, match=gap):
        next(swizzle_coordinates(mapping, grid))


def test_large_accepted_grid_does_not_require_materializing_all_ctas():
    mapping = spec(width=1)
    grid = ((1 << 31) - 1, 1, 1)
    assert swizzle_gap(mapping, grid) is None
    assert tuple(islice(swizzle_coordinates(mapping, grid), 2)) == ((0, 0, 0), (1, 0, 0))
    assert swizzle_coordinate(mapping, grid, (grid[0] - 1, 0, 0)) == (grid[0] - 1, 0, 0)


def test_unknown_mechanism_and_out_of_grid_lookup_are_not_guessed():
    assert swizzle_gap(spec("unrecognized"), (2, 3, 1)) == "cta_swizzle_mechanism_not_interpreted"
    for coord in ((2, 0, 0), (0, 3, 0), (0, 0, 1), (-1, 0, 0), (True, 0, 0), (0, 0)):
        with pytest.raises(ValueError, match="outside"):
            swizzle_coordinate(spec(), (2, 3, 1), coord)


def test_scope_provenance_remains_a_fact_not_launch_admission():
    mapping = spec()
    assert asdict(mapping) == {"mechanism": ROW, "panel_width": 2,
                               "source": {"path": ("root", "dispatch"), "span": None}}
    assert mapping.source.node_id == "stmt:root/dispatch"
