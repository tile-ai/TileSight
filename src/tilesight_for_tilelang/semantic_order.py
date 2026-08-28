"""Shared structural order proofs over a typed semantic region tree."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol


class SemanticRegionLike(Protocol):
    id: str
    kind: str
    parent_id: str | None
    child_ids: tuple[str, ...]


def direct_phase_semantic_ids(bundle: object, phase: object) -> frozenset[str]:
    """Return phase origins only; never include shared relevance context."""

    actions = {item.id: item for item in bundle.candidate_actions}
    return frozenset(
        {
            *phase.semantic_region_ids,
            *(
                fact_id
                for action_id in phase.candidate_action_ids
                if action_id in actions
                for fact_id in (
                    *actions[action_id].semantic_region_ids,
                    *actions[action_id].operation_ids,
                    *actions[action_id].access_ids,
                    *actions[action_id].control_ids,
                )
            ),
        }
    )


def semantic_region_ancestors(
    regions: Iterable[SemanticRegionLike], region_id: str
) -> tuple[str, ...]:
    by_id = {item.id: item for item in regions}
    result: list[str] = []
    current: str | None = region_id
    seen: set[str] = set()
    while current is not None and current not in seen:
        seen.add(current)
        result.append(current)
        region = by_id.get(current)
        current = None if region is None else region.parent_id
    return tuple(result)


def semantic_region_preorder(
    regions: Iterable[SemanticRegionLike], root_region_id: str
) -> dict[str, int]:
    by_id = {item.id: item for item in regions}
    result: dict[str, int] = {}

    def visit(region_id: str) -> None:
        if region_id in result or region_id not in by_id:
            return
        result[region_id] = len(result)
        for child_id in by_id[region_id].child_ids:
            visit(child_id)

    visit(root_region_id)
    return result


def semantic_region_precedes(
    regions: Iterable[SemanticRegionLike],
    left_region_id: str,
    right_region_id: str,
) -> bool:
    """Prove order only through one sequential region's child ordering."""

    by_id = {item.id: item for item in regions}
    if (
        left_region_id == right_region_id
        or left_region_id not in by_id
        or right_region_id not in by_id
    ):
        return False
    left_path = semantic_region_ancestors(by_id.values(), left_region_id)
    right_path = semantic_region_ancestors(by_id.values(), right_region_id)
    if left_region_id in right_path or right_region_id in left_path:
        return False
    common = set(left_path).intersection(right_path)
    lca = next((item for item in left_path if item in common), None)
    if lca is None:
        return False
    lca_region = by_id[lca]
    if lca_region.kind not in {
        "kernel",
        "sequence",
        "loop",
        "pipelined_loop",
        "persistent_loop",
        "actor",
        "native",
    }:
        return False

    def child_below(path: tuple[str, ...]) -> str | None:
        try:
            index = path.index(lca)
        except ValueError:
            return None
        return None if index == 0 else path[index - 1]

    left_child = child_below(left_path)
    right_child = child_below(right_path)
    if left_child is None or right_child is None or left_child == right_child:
        return False
    child_order = {item: index for index, item in enumerate(lca_region.child_ids)}
    return (
        left_child in child_order
        and right_child in child_order
        and child_order[left_child] < child_order[right_child]
    )


__all__ = [
    "SemanticRegionLike",
    "direct_phase_semantic_ids",
    "semantic_region_ancestors",
    "semantic_region_precedes",
    "semantic_region_preorder",
]
