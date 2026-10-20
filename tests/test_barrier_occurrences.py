"""Finite progression union does not confuse evidence with extra occurrences."""
import pytest

from tilesight_for_tilelang.semantics.dependencies.barrier_occurrences import progression_union_covers


@pytest.mark.parametrize("pieces,begin,end,expected", [
    (((2, 0, 6, 4), (2, 1, 7, 4)), 0, 8, True),
    (((2, 0, 0, 1), (2, 2, 6, 3), (2, 1, 7, 4)), 0, 8, True),
    (((1, 0, 0, 1), (2, 2, 6, 3), (2, 1, 7, 4)), 0, 8, True),
    (((1, 0, 0, 1), (1, 1, 1, 1)), 0, 2, True),
    (((1, 0, 0, 1), (2, 2, 6, 3), (3, 1, 7, 3)), 0, 8, False),
    (((2, 0, 4, 3), (2, 2, 6, 3), (2, 1, 7, 4)), 0, 8, True),
    (((2, 0, 6, 4), (2, 0, 6, 4)), 0, 8, False),
    (((2, 0, 0, 1), (2, 4, 6, 2), (2, 1, 7, 4)), 0, 8, False),
    (((2, 0, 0, 1),), 0, 8, False),
    (((2, 0, 0, 1),), 0, 1, True),
    (((2, 2, 6, 3), (2, 3, 7, 3)), 2, 8, True),
    (((2, -2, 6, 5), (2, 1, 7, 4)), 0, 8, False),
    (((2, 0, 5, 3), (2, 1, 7, 4)), 0, 8, False),
    (((2, 0, 6, 8),), 0, 8, False),
    (((0, 0, 0, 1),), 0, 1, False),
    ((), 0, 0, True),
    ((), 0, 1, False),
    (((1, 0, 10**12-1, 10**12),), 0, 10**12, True),
])
def test_union(pieces, begin, end, expected):
    assert progression_union_covers(pieces, begin, end) is expected
