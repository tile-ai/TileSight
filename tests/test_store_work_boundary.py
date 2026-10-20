"""Operation vocabulary must not own a second control-scalar transition."""

from types import SimpleNamespace

import pytest

from tilesight_for_tilelang.semantics.analyze import _Walker


def fixture(scope, *, data=False, enabled=True):
    walker = object.__new__(_Walker)
    buffer = SimpleNamespace(data=object(), scope=lambda: scope)
    stmt = SimpleNamespace(buffer=buffer, value=object())
    walker.data_vars = {buffer.data} if data else set()
    log = []
    walker._check_store = lambda statement, actor: log.append(("validate", statement, actor))
    walker._elementwise = lambda statement, value, lanes, actor, out: (
        log.append(("work", statement, value, lanes, actor)), out.append("product"))
    walker._evaluation_scope = lambda actor: ("scope", actor)
    walker.env = SimpleNamespace(
        scalar_store_enabled=lambda statement: (log.append(("enabled", statement)), enabled)[1],
        assign_scalar=lambda buf, value, **kwargs: log.append(("assign", buf, value, kwargs)))
    return walker, stmt, log


@pytest.mark.parametrize("scope,data,control", [
    ("local.var", False, True), ("local.var", True, False),
    ("local", False, False), ("shared", False, False)])
def test_existing_identity_based_classification_is_preserved(scope, data, control):
    walker, stmt, log = fixture(scope, data=data)
    assert walker._control_store(stmt) is control
    assert not log


@pytest.mark.parametrize("enabled", [False, True])
def test_control_store_work_neither_checks_effects_nor_changes_scalar_state(enabled):
    walker, stmt, log = fixture("local.var", enabled=enabled)
    out = []
    walker._store_work(stmt, "actor", out)
    assert log == []
    assert out == []


@pytest.mark.parametrize("scope,data", [("local.var", True), ("local", False), ("shared", False)])
def test_data_store_work_calls_the_existing_vocabulary_once(scope, data):
    walker, stmt, log = fixture(scope, data=data)
    out = []
    walker._store_work(stmt, "actor", out)
    assert log == [("work", stmt, stmt.value, [], "actor")]
    assert out == ["product"]


@pytest.mark.parametrize("enabled", [False, True])
def test_old_wrapper_validates_even_a_disabled_scalar_and_updates_only_once(enabled):
    walker, stmt, log = fixture("local.var", enabled=enabled)
    out = []
    walker._store(stmt, "actor", out)
    expected = [("validate", stmt, "actor"), ("enabled", stmt)]
    if enabled:
        expected.append(("assign", stmt.buffer, stmt.value, {"evaluation_scope": ("scope", "actor")}))
    assert log == expected
    assert out == []


def test_old_data_wrapper_validates_before_the_single_work_extraction():
    walker, stmt, log = fixture("local.var", data=True)
    out = []
    walker._store(stmt, "actor", out)
    assert log == [("validate", stmt, "actor"), ("work", stmt, stmt.value, [], "actor")]
    assert out == ["product"]
