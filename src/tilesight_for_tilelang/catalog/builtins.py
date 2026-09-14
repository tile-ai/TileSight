"""Construction of the accepted Stage-A catalog baseline."""

from __future__ import annotations

from .components import STAGE_A_COMPONENTS
from .fields import STAGE_A_FIELDS
from .registry import CatalogBuilder, CatalogRegistry
from .rules import STAGE_A_RULE_FAMILIES, STAGE_A_RULES, STAGE_A_TESTS
from .tilelang.v0_1_12 import STAGE_A_TILELANG_SURFACES


def build_stage_a_catalog() -> CatalogRegistry:
    # Importing the producer registers the six real handler identities.  The
    # catalog does not install or replace handlers.
    from .. import semantic_extractor as _semantic_extractor  # noqa: F401

    builder = CatalogBuilder()
    for group in (
        STAGE_A_FIELDS,
        STAGE_A_COMPONENTS,
        STAGE_A_TILELANG_SURFACES,
        STAGE_A_RULE_FAMILIES,
        STAGE_A_TESTS,
        STAGE_A_RULES,
    ):
        builder.extend(group)
    return builder.freeze()


__all__ = ["build_stage_a_catalog"]
