"""Temporary checks for the Step 1 contract move; not semantic acceptance tests."""

import ast
import hashlib
from pathlib import Path

from tilesight_for_tilelang import translate
from tilesight_for_tilelang.semantics import contracts


EXPECTED = {
    "Tensor": "540eb798c05b468103d35049a3858dcc2000ff7a836461b3f35394119cf0547d",
    "Buf": "4e22c6cc10bc3c50a8b4a65156d17732731112030da8e18c2456d0a0ce56bd01",
    "Slice": "94cdc6c60821012354ed1549da6ea6c50caa22df465a844f89b66592935790a8",
    "Op": "2b354cc65c74085757d36cd7f023ac26afc234ae4d7e359430ababc5df6a3f5d",
    "CtaTrips": "75a32b7d8f43c1673b8b2435e69193685fc385a293a5a156224c3a6014f4f135",
    "LoopN": "cb4c8135fd6b3ae707806de75b9253e0e24ed11c82af3e018a6e936d6b67bc3b",
    "Program": "de7a6ff165b5d3db477733c508dd59f94e8b1777129f475d05093d902ce421b3"
}


def test_dev_guard_contract_definitions_unchanged():
    """Protect Step 1 against accidental edits to f491431 contract definitions.

    Retained through Step 2 while the seven migrated classes remain unchanged.
    New structural contracts have separate permanent tests. Retire before
    deliberate evolution of the migrated fields or methods.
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
    for name in EXPECTED:
        assert getattr(translate, name) is getattr(contracts, name)
