"""Integer truncation ranges feed exact contextual counts, not repeated maxima."""

from dataclasses import replace

import pytest

from tilesight_for_tilelang.model.values.resolver import QuantityValue, WorkloadValueResolver
from tilesight_for_tilelang.model.values.iteration import ContextualLoopBounds


@pytest.mark.parametrize("lo,hi,divisor,expected", [
    (0, 127, 4, (0, 31)), (-7, -1, 4, (-1, 0)),
    (-7, 7, 4, (-1, 1)), (-3, -1, 4, (0, 0)),
    (2**63 - 9, 2**63 - 1, 3, ((2**63 - 9)//3, (2**63 - 1)//3)),
])
def test_integer_div_range_truncates_without_float(lo, hi, divisor, expected):
    result = WorkloadValueResolver._operation("div", "int64", (
        QuantityValue(lo, hi, facts=("numerator",), inputs=("n",)),
        QuantityValue.constant(divisor),
    ))
    assert (result.lower, result.upper) == expected
    assert result.facts == ("numerator",)
    assert result.inputs == ("n",)


@pytest.mark.parametrize("dtype,a,b", [
    ("float32", QuantityValue(0, 127), QuantityValue.constant(4)),
    ("int32x4", QuantityValue(0, 127), QuantityValue.constant(4)),
    ("int128", QuantityValue(0, 127), QuantityValue.constant(4)),
    ("bool", QuantityValue(0, 1), QuantityValue.constant(1)),
    ("int32", QuantityValue(0.0, 127.0), QuantityValue.constant(4)),
    ("int32", QuantityValue(0, 127), QuantityValue.constant(4.0)),
    ("int32", QuantityValue(0, 127), QuantityValue.constant(-4)),
    ("int32", QuantityValue(0, 127), QuantityValue.constant(0)),
    ("int32", QuantityValue(0, 127), QuantityValue(2, 4)),
    ("int32", QuantityValue(0, 127), QuantityValue(-1, 1)),
    ("int32", QuantityValue(None, 127), QuantityValue.constant(4)),
    ("int8", QuantityValue(0, 128), QuantityValue.constant(4)),
    ("uint32", QuantityValue(-1, 127), QuantityValue.constant(4)),
])
def test_new_interval_rule_keeps_unsupported_domains(dtype, a, b):
    result = WorkloadValueResolver._operation("div", dtype, (a, b))
    assert result.lower is result.upper is None
    assert result.reason == "unsupported_expression:div"


def test_unsigned_and_exact_integer_rules_remain_separate():
    result = WorkloadValueResolver._operation("div", "uint64", (
        QuantityValue(2**64 - 8, 2**64 - 1), QuantityValue.constant(3)))
    assert (result.lower, result.upper) == ((2**64 - 8)//3, (2**64 - 1)//3)
    values = (QuantityValue.constant(-7), QuantityValue.constant(-4))
    assert WorkloadValueResolver._operation("div", "int32", values).exact == 1
    values = (QuantityValue(-7, -1), QuantityValue.constant(4))
    floored = WorkloadValueResolver._operation("floordiv", "int32", values)
    assert (floored.lower, floored.upper) == (-2, -1)


def test_prepared_count_keeps_correlated_root_for_contextual_consumer(monkeypatch):
    from tests.test_source_pipeline_quantity_context import _quantity_fixture, _prepare_quantities, _source
    from tilesight_for_tilelang.vnext_schema import SemanticAxisFact

    # Focus on real quantity normalization and its existing contextual consumer;
    # this fixture intentionally does not model a complete kernel/timing graph.
    monkeypatch.setattr("tilesight_for_tilelang.vnext_codec.require_valid_vnext_bundle", lambda b: None)
    f, raw = _quantity_fixture()
    f.axes[0] = replace(f.axes[0], extent=132)
    for name, extent in (("w", 4), ("sub_idx", 2)):
        f.axes.append(SemanticAxisFact(name, name,
            replace(f.source, details={"axis_min": 0}), f.occurrence,
            name, extent, "serial"))
        f.expr(name, "var:" + name, details={"bound_axis_fact_id": name})
    for name, value in (("four", 4), ("modulus", 128), ("grid", 132), ("two", 2), ("sixty_three", 63)):
        f.expr(name, "literal", literal=value)
    f.expr("base", "mul", ("w", "grid"))
    f.expr("linear", "add", ("base", "bx"))
    f.expr("modulo", "floormod", ("linear", "modulus"))
    f.expr("q", "div", ("modulo", "four"))
    f.expr("twice_q", "mul", ("two", "q"))
    f.expr("reverse", "sub", ("sixty_three", "twice_q"))
    f.expr("extra", "mul", ("sub_idx", "reverse"))
    f.expr("offset", "add", ("q", "extra"))
    f.expressions[:] = [e for e in f.expressions if e.id != "count"]
    f.expr("count", "add", ("offset", "one"))
    source = _source(replace(f.semantic(), loops=raw.bundle.semantic.loops, domains=()))
    prepared, _, evidence = _prepare_quantities(source, monkeypatch)
    record = next(r for r in evidence.resolutions if r.fact_id == "work_axis")
    assert (record.selected_value, record.selection_policy) == (95, "maximum_workload")
    bounds = ContextualLoopBounds(prepared)
    query = WorkloadValueResolver(prepared.bundle.semantic)
    region = next(r for r in prepared.bundle.semantic.regions if r.id == "loop")
    for bx, expected in ((0, [1, 64]), (124, [32, 33])):
        counts = [bounds.resolve(region, query.at_axis_values({"cta": bx, "w": 0, "sub_idx": i}))[2]
                  for i in range(2)]
        assert counts == expected
        assert sum(counts) == 65  # Never replicate the loose 95 bound twice.
    with pytest.raises(ValueError, match="extent_record_missing"):
        ContextualLoopBounds(replace(prepared, quantity_context=replace(evidence,
            resolutions=tuple(r for r in evidence.resolutions if r is not record))))
    with pytest.raises(ValueError, match="extent_record_mismatch"):
        ContextualLoopBounds(replace(prepared, quantity_context=replace(evidence,
            resolutions=tuple(replace(r, expression_id="one") if r is record else r
                              for r in evidence.resolutions))))
    with pytest.raises(ValueError, match="context_stale"):
        ContextualLoopBounds(replace(prepared, quantity_context=replace(evidence, model_digest="old")))
