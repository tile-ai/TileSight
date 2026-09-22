"""Only structurally relevant writers need recursive branch evaluation."""
from tests.test_workload_values import fixture
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver


def source(*, shared_loop=False, preceding=False):
    f = fixture()
    f.expr("zero", "intimm", literal=0)
    f.expr("seven", "intimm", literal=7)
    parent = f.region("loop", kind="loop") if shared_loop else "root"
    if preceding:
        f.memory("write", f.region("writer", parent), "write", "zero", "seven")
    read = f.memory("read", f.region("reader", parent), "read", "zero")
    if not preceding:
        f.memory("write", f.region("writer", parent), "write", "zero", "seven")
    return f, read


def test_future_nonloop_writer_never_evaluates_its_condition(monkeypatch):
    f, read = source()
    resolver = WorkloadValueResolver(f.semantic())
    monkeypatch.setattr(resolver, "region_disabled",
                        lambda *a: (_ for _ in ()).throw(AssertionError("irrelevant guard queried")))
    assert resolver.evaluate(read, "reader").reason == "missing_tensor_contents"


def test_future_writer_in_different_loop_is_not_previous_iteration(monkeypatch):
    f = fixture()
    f.expr("zero", "intimm", literal=0)
    read = f.memory("read", f.region("reader", f.region("loop1", kind="loop")), "read", "zero")
    f.memory("write", f.region("writer", f.region("loop2", kind="loop")), "write", "zero", "zero")
    resolver = WorkloadValueResolver(f.semantic())
    monkeypatch.setattr(resolver, "region_disabled",
                        lambda *a: (_ for _ in ()).throw(AssertionError("unrelated loop guard queried")))
    assert resolver.evaluate(read, "reader").reason == "missing_tensor_contents"


def test_same_loop_future_writer_remains_loop_carried(monkeypatch):
    f, read = source(shared_loop=True)
    resolver = WorkloadValueResolver(f.semantic())
    checked = []
    monkeypatch.setattr(resolver, "region_disabled", lambda r, *a: checked.append(r) or False)
    assert resolver.evaluate(read, "reader").reason == "loop_carried_state"
    assert checked == ["writer"]


def test_disabled_same_loop_future_writer_is_still_filtered(monkeypatch):
    f, read = source(shared_loop=True)
    resolver = WorkloadValueResolver(f.semantic())
    checked = []
    monkeypatch.setattr(resolver, "region_disabled", lambda r, *a: checked.append(r) or True)
    assert resolver.evaluate(read, "reader").reason == "missing_tensor_contents"
    assert checked == ["writer"]


def test_preceding_writer_condition_is_still_checked(monkeypatch):
    f, read = source(preceding=True)
    resolver = WorkloadValueResolver(f.semantic())
    assert resolver.evaluate(read, "reader").exact == 7
    monkeypatch.setattr(resolver, "region_disabled", lambda *a: True)
    assert resolver.evaluate(read, "reader").reason == "missing_tensor_contents"
