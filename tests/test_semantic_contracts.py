"""Persistent invariants of the shared neutral-program contracts."""

from collections import OrderedDict
from dataclasses import asdict, replace

from tilesight_for_tilelang.semantics.contracts import (
    Buf, CtaTrips, LoopN, Op, Program, Slice,
)


def test_mutable_defaults_are_owned_by_each_instance():
    first, second = LoopN("a", 2, 1), LoopN("b", 2, 1)
    first.body.append(Op("load", "load_a"))
    first.issue_order["producer"] = ["load_a"]
    assert second.body == []
    assert second.issue_order == {}
    left = Program(OrderedDict(x=1), 32, {}, {}, [], (), False)
    right = Program(OrderedDict(x=1), 32, {}, {}, [], (), False)
    left.notes.append("assumption")
    assert right.notes == []


def test_contracts_preserve_access_and_storage_metadata():
    access = Slice("A", (("tile", "x"),))
    op = Op("load", "load_a", src=access, dst="shared", engine="tma")
    changed = replace(op, name="load_b")
    assert changed.src == access
    assert changed.engine == "tma"
    assert op.name == "load_a"
    buffer = Buf("shared", "smem", (128, 64), "fp16", slots=3, base="source")
    assert asdict(buffer)["slots"] == 3
    assert asdict(buffer)["base"] == "source"


def test_symbolic_trip_identity_without_tilelang():
    first, same, different = CtaTrips("x + 1"), CtaTrips("x + 1"), CtaTrips("x")
    assert first == same
    assert first != different
    assert hash(first) == hash(same)
    assert str(first) == "x + 1"
