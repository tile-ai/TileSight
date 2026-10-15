"""Temporary checks for the Step 1 contract move; not semantic acceptance tests."""

import ast
import hashlib
from pathlib import Path

from tilesight_for_tilelang import translate
from tilesight_for_tilelang.semantics import contracts


EXPECTED = {
    "Slice": "94cdc6c60821012354ed1549da6ea6c50caa22df465a844f89b66592935790a8",
    "CtaTrips": "75a32b7d8f43c1673b8b2435e69193685fc385a293a5a156224c3a6014f4f135",
}


def test_dev_guard_contract_definitions_unchanged():
    """Protect Step 1 against accidental edits to f491431 contract definitions.

    Step 2c deliberately adds provenance to Op, LoopN and Program; their hashes
    are retired and permanent provenance tests cover the new fields. Step 3b1
    adds source storage to Tensor and Buf; permanent access tests replace their
    hashes. The two remaining contracts retain the Step 1 parity guard.
    """
    source = Path(contracts.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    actual = {
        node.name: hashlib.sha256(
            dev_guard_class_source(source, node).encode()
        ).hexdigest()
        for node in tree.body if isinstance(node, ast.ClassDef) and node.name in EXPECTED
    }
    assert actual == EXPECTED


def dev_guard_class_source(source, node):
    """Extract Step 1 class text including decorators, independent of AST version.

    Retire together with the temporary contract-definition parity check.
    """
    start = min([node.lineno] + [item.lineno for item in node.decorator_list])
    return "\n".join(source.splitlines()[start - 1:node.end_lineno])


def test_dev_guard_legacy_contract_imports_are_aliases():
    """Protect Step 1 callers while contracts move to their central module.

    Remove after all internal callers migrate and the independent review
    confirms that no supported caller requires these compatibility aliases.
    """
    for name in (*EXPECTED, "Tensor", "Buf", "Op", "LoopN", "Program"):
        assert getattr(translate, name) is getattr(contracts, name)
