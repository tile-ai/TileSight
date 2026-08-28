from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


class SemanticOrderTest(unittest.TestCase):
    def test_region_order_table_is_independent_of_resolver_and_validator(self):
        from tests.test_vnext_phase0_contracts import _source
        from tilesight_for_tilelang.semantic_order import (
            semantic_region_ancestors,
            semantic_region_precedes,
            semantic_region_preorder,
        )
        from tilesight_for_tilelang.vnext_schema import SemanticRegionFact

        def region(
            region_id: str,
            kind: str,
            parent_id: str | None,
            child_ids: tuple[str, ...] = (),
        ) -> SemanticRegionFact:
            return SemanticRegionFact(
                region_id,
                region_id,
                _source(),
                (f"occ:{region_id}",),
                kind,
                parent_id,
                child_ids,
            )

        regions = (
            region("root", "sequence", None, ("before", "branch", "after")),
            region("before", "operation", "root"),
            region("branch", "branch", "root", ("true", "false")),
            region("true", "sequence", "branch", ("true_leaf",)),
            region("true_leaf", "operation", "true"),
            region("false", "operation", "branch"),
            region("after", "operation", "root"),
        )
        expected = {
            ("before", "true_leaf"): True,
            ("true_leaf", "after"): True,
            ("false", "after"): True,
            ("after", "false"): False,
            ("true_leaf", "false"): False,
            ("false", "true_leaf"): False,
            ("branch", "true_leaf"): False,
            ("true_leaf", "branch"): False,
            ("after", "after"): False,
        }
        self.assertEqual(
            {pair: semantic_region_precedes(regions, *pair) for pair in expected},
            expected,
        )
        self.assertEqual(
            semantic_region_ancestors(regions, "true_leaf"),
            ("true_leaf", "true", "branch", "root"),
        )
        preorder = semantic_region_preorder(regions, "root")
        self.assertLess(preorder["before"], preorder["true_leaf"])
        self.assertLess(preorder["false"], preorder["after"])


if __name__ == "__main__":
    unittest.main()
