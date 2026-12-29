"""Tile orders of kernels that communicate, as lists of (row, column) for ExplicitOrder."""
from __future__ import annotations

from typing import List, Tuple

from tilesight.tilesight_new_api.program.contract import ExplicitOrder

Tiles = List[Tuple[int, int]]


def panels(rows: int, cols: int, group: int) -> Tiles:
    """Panels of group rows. Inside a panel, columns are the outer loop."""
    return [(r, c) for i in range(0, rows, group) for c in range(cols) for r in range(i, min(rows, i + group))]


def _shard(rows: int, ranks: int, rank: int) -> int:
    if rows % ranks or not 0 <= rank < ranks:
        raise ValueError("expected equal shards of whole tiles and a rank inside the group")
    return rows // ranks


def local_first(rows: int, cols: int, ranks: int, *, group: int, rank: int = 0) -> ExplicitOrder:
    """The rank's own shard in panels, then the peers: row by row within the shard, all peers per row."""
    shard = _shard(rows, ranks, rank)
    order = [(rank * shard + r, c) for r, c in panels(shard, cols, group)]
    order += [(peer * shard + r, c) for r in range(shard) for c in range(cols) for peer in range(ranks) if peer != rank]
    return ExplicitOrder(tuple(order), "local_first")


def rotated_panels(rows: int, cols: int, ranks: int, *, group: int, rank: int = 0) -> ExplicitOrder:
    """Panels that start after the rank's own shard, so that the ranks write to different peers."""
    order = panels(rows, cols, group)
    shift = (rank + 1) * (len(order) // ranks) % len(order)
    return ExplicitOrder(tuple(order[shift:] + order[:shift]), "rotated_panels")
