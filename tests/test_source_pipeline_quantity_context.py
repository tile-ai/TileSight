"""Independent regressions for exact source quantities before CTA replication."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_vnext_phase0_contracts import _valid_bundle
from tests.test_workload_values import fixture
from tilesight_for_tilelang.backends.tilesight_h200.source_pipeline_costs import (
    NonuniformCTAPipelineBranch,
    _require_uniform_time_counts,
)
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.source_dag import SourceDAG
from tilesight_for_tilelang.source_value_analysis import prepare_source_values
from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle
from tilesight_for_tilelang.vnext_schema import (
    ControlFact,
    SemanticAxisFact,
    SemanticLoopFact,
)


@pytest.fixture(autouse=True)
def quantity_only_bundle_validation(monkeypatch):
    # Only source quantity semantics are populated here. The formal entry
    # matrix exercises complete bundle validation; keep real serialization
    # and digest computation for these focused stale-context regressions.
    monkeypatch.setattr(
        "tilesight_for_tilelang.vnext_codec.require_valid_vnext_bundle", lambda b: None
    )


def _source(semantic):
    bundle = replace(_valid_bundle(), semantic=semantic)
    assessment = SimpleNamespace(
        bundle_digest=content_digest(encode_analysis_plan_bundle(bundle))
    )
    return SourceDAG(bundle, assessment, None, None, None)


def _quantity_fixture(kind="serial", constant=False):
    f = fixture()
    f.axes.append(
        SemanticAxisFact(
            "cta",
            "cta",
            replace(f.source, details={"axis_min": 0}),
            f.occurrence,
            "bx",
            2,
            "block_binding",
            binding_tag="blockIdx.x",
        )
    )
    f.expr("bx", "var:bx", details={"bound_axis_fact_id": "cta"})
    f.expr("one", "literal", literal=1)
    f.expr("count", "add", ("one" if constant else "bx", "one"))
    f.region("loop", kind="loop")
    f.regions[-1] = replace(f.regions[-1], loop_axis_id="work_axis")
    f.axes.append(
        SemanticAxisFact(
            "work_axis",
            "work_axis",
            replace(f.source, details={"axis_min": 0, "extent_expr_id": "count"}),
            f.occurrence,
            "k",
            "count",
            kind,
        )
    )
    loop = SemanticLoopFact(
        "L",
        "L",
        f.source,
        f.occurrence,
        "loop",
        "work_axis",
        "finite",
        None,
        trip_count_expr_id="count",
    )
    return f, _source(replace(f.semantic(), loops=(loop,), domains=()))


def _prepare_quantities(source, monkeypatch):
    # These fixtures intentionally contain quantities only. Isolate downstream
    # graph rebuilding, while executing the real parser, range resolver,
    # normalization and quantity_context construction without substitutes.
    monkeypatch.setattr(
        "tilesight_for_tilelang.schedule_resolver.resolve_schedule", lambda b: b
    )
    monkeypatch.setattr(
        "tilesight_for_tilelang.source_value_analysis.assess_source_dag",
        lambda b: SimpleNamespace(
            bundle_digest=content_digest(encode_analysis_plan_bundle(b))
        ),
    )
    monkeypatch.setattr(
        "tilesight_for_tilelang.source_value_analysis.assess_periodic_readiness",
        lambda b: None,
    )
    return prepare_source_values(source, {})


@pytest.mark.parametrize("kind", ["serial", "parallel"])
def test_normalized_maximum_cannot_be_replicated_as_uniform_cta(kind, monkeypatch):
    _, raw = _quantity_fixture(kind)
    with pytest.raises(ValueError, match="nonuniform"):
        _require_uniform_time_counts(raw)
    bound, _, evidence = _prepare_quantities(raw, monkeypatch)
    assert bound.bundle.semantic.loops[0].trip_count == 2
    assert bound.bundle.semantic.loops[0].trip_count_expr_id is None
    assert any(
        r.selection_policy == "maximum_workload" and (r.lower, r.upper) == (1, 2)
        for r in evidence.resolutions
    )
    assert bound.quantity_context is evidence
    with pytest.raises(ValueError, match="nonuniform_source_pipeline_quantity"):
        _require_uniform_time_counts(bound)


def test_exact_bound_context_is_required_and_bound_to_current_bundle(monkeypatch):
    _, raw = _quantity_fixture(constant=True)
    bound, _, evidence = _prepare_quantities(raw, monkeypatch)
    assert _require_uniform_time_counts(bound) == evidence.payload()
    with pytest.raises(ValueError, match="quantity_context_missing"):
        _require_uniform_time_counts(replace(bound, quantity_context=None))
    changed = replace(bound.bundle.semantic, kernel_id="changed_source_identity")
    with pytest.raises(ValueError, match="quantity_context_stale"):
        _require_uniform_time_counts(
            replace(bound, bundle=replace(bound.bundle, semantic=changed))
        )


def test_normalized_access_upper_bound_is_not_a_fixed_tile(monkeypatch):
    f, _ = _quantity_fixture()
    f.expr("zero", "literal", literal=0)
    f.memory("read", f.region("read_region"), "read", "zero")
    f.accesses[-1] = replace(
        f.accesses[-1],
        region_shape=("count",),
        source=replace(f.source, details={"region_shape_expr_ids": ("count",)}),
    )
    semantic = replace(f.semantic(), axes=(f.axes[0],), domains=(), loops=())
    raw = _source(semantic)
    with pytest.raises(ValueError, match="nonuniform_source_pipeline_quantity:read"):
        _require_uniform_time_counts(raw)
    bound, _, evidence = _prepare_quantities(raw, monkeypatch)
    assert bound.bundle.semantic.accesses[0].region_shape == (2,)
    assert any(
        r.fact_id == "read" and r.selection_policy == "maximum_workload"
        for r in evidence.resolutions
    )
    with pytest.raises(ValueError, match="nonuniform_source_pipeline_quantity:read"):
        _require_uniform_time_counts(bound)


def test_temporal_deferral_does_not_bypass_later_access_shape_failure(monkeypatch):
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_costs import ContextualCTAExecutionRequired

    f, original = _quantity_fixture()
    f.expr("zero", "literal", literal=0)
    f.memory("read", f.region("read_region"), "read", "zero")
    f.accesses[-1] = replace(f.accesses[-1], region_shape=("count",),
        source=replace(f.source, details={"region_shape_expr_ids": ("count",)}))
    raw = _source(replace(f.semantic(), loops=original.bundle.semantic.loops, domains=()))
    for source in (raw, _prepare_quantities(raw, monkeypatch)[0]):
        with pytest.raises(ValueError, match="nonuniform_source_pipeline_quantity:read") as caught:
            _require_uniform_time_counts(source)
        assert not isinstance(caught.value, ContextualCTAExecutionRequired)


@pytest.mark.parametrize("constant", [False, True])
def test_cta_predicate_must_be_constant_across_grid(constant):
    f, _ = _quantity_fixture()
    f.expr("limit", "literal", literal=2 if constant else 1)
    f.expr("predicate", "lt", ("bx", "limit"))
    branch = ControlFact(
        "branch",
        "branch",
        f.source,
        f.occurrence,
        "conditional_branch",
        "root",
        condition_expr_id="predicate",
        true_region_id="loop",
    )
    source = _source(
        replace(
            f.semantic(),
            axes=(f.axes[0],),
            loops=(),
            domains=(),
            controls=(branch,),
        )
    )
    if constant:
        assert _require_uniform_time_counts(source) is None
    else:
        with pytest.raises(NonuniformCTAPipelineBranch, match="nonuniform_cta_pipeline_branch") as caught:
            _require_uniform_time_counts(source)
        assert caught.value.control_id == branch.id
