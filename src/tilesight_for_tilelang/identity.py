"""Stable identities for adapter-owned plan nodes.

Display IDs may remain compact and human-friendly.  ``stable_plan_id`` is the
canonical cross-pass identity and must depend on semantic content, not visitor
order or a TileLang/TileSight Python object identity.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
from typing import Any


def _canonical(value: Any) -> Any:
    if is_dataclass(value):
        return _canonical(asdict(value))
    if isinstance(value, dict):
        return {
            str(key): _canonical(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical(item) for item in value), key=repr)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def stable_plan_id(
    namespace: str,
    semantic_fingerprint: Any,
    *,
    parent_ids: tuple[str, ...] = (),
    output_index: int | None = None,
) -> str:
    """Return a deterministic ID independent of traversal order.

    Identical operations in the same parent region intentionally receive the
    same base identity.  The decoder records an explicit duplicate suffix only
    when the IR contains indistinguishable repeated nodes; reordering those
    indistinguishable nodes does not change their semantic identity set.
    """

    payload = {
        "namespace": namespace,
        "parents": parent_ids,
        "fingerprint": _canonical(semantic_fingerprint),
        "output_index": output_index,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    return f"{namespace}:{digest}"
