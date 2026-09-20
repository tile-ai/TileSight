"""Source accounting checks real projected Work, without TileLang or costs."""

from dataclasses import replace

import pytest

from tests.test_atomic_execution_counts import atomic_fixture
from tests.test_cache_projection_contracts import _real_gemm_bundle
from tests.test_source_work_counts import source
from tests.test_vnext_phase3_schedule import _unresolved_fixture
from tilesight_for_tilelang.contracts.work import MultiplicityLedger
from tilesight_for_tilelang.schedule_resolver import resolve_schedule
from tilesight_for_tilelang.source_work import (
    build_source_multiplicity_ledger,
    build_source_work_domain_ownership,
    project_source_work,
    validate_source_work_accounting,
)
from tilesight_for_tilelang.vnext_schema import (
    OccurrenceDisposition,
    SemanticLoopFact,
)


def _atomic_source(*, predicate=None, threads=128, tile=None):
    """Give the existing semantic atomic fixture complete schedule ownership.

    No Work or validation output is fabricated: resolve_schedule validates the
    bundle, then project_source_work invokes the production interpreter.
    """
    semantic, operation = atomic_fixture(
        predicate=predicate, threads=threads, tile=tile
    )
    src, occ = operation.source, operation.occurrence_ids
    regions = []
    for region in semantic.regions:
        if region.id == operation.region_id:
            region = replace(region, operation_id=operation.id)
        if region.id == "thread" and predicate:
            branch = replace(
                region,
                id="guard_region",
                stable_id="guard_region",
                kind="branch",
                parent_id="thread",
                loop_axis_id=None,
                control_id="guard",
            )
            region = replace(region, child_ids=(branch.id,))
            regions.append(branch)
        if region.id in {"yes", "no"}:
            region = replace(region, parent_id="guard_region")
        regions.append(region)
    loop = SemanticLoopFact(
        "loop:tx", "loop:tx", src, occ, "thread", "tx", "finite", threads
    )
    semantic = replace(
        semantic,
        launch=replace(semantic.launch, occurrence_ids=occ, block=(threads, 1, 1)),
        layouts=(),
        loops=(loop,),
        regions=tuple(regions),
        expressions=tuple(
            replace(expr, root_kind="address")
            if expr.id == "zero"
            else replace(expr, root_kind="predicate")
            if expr.id == "cond"
            else expr
            for expr in semantic.expressions
        ),
        controls=tuple(replace(c, region_id="guard_region") for c in semantic.controls),
    )
    facts = tuple(
        fact.id
        for group in (
            (semantic.launch,),
            semantic.axes,
            semantic.buffers,
            semantic.expressions,
            semantic.accesses,
            semantic.operations,
            semantic.controls,
            semantic.regions,
            semantic.loops,
            semantic.domains,
        )
        for fact in group
    )
    semantic = replace(
        semantic,
        census_occurrence_ids=occ,
        dispositions=(
            OccurrenceDisposition(occ[0], "body", "decoded_operation", facts),
        ),
    )
    bundle = _unresolved_fixture()
    action = replace(
        bundle.candidate_actions[0],
        semantic_region_ids=(
            operation.region_id,
            *(c.region_id for c in semantic.controls),
        ),
        operation_ids=(operation.id,),
        access_ids=operation.access_ids,
        control_ids=tuple(control.id for control in semantic.controls),
    )
    return source(
        resolve_schedule(
            replace(
                bundle,
                semantic=semantic,
                candidate_actions=(action,),
                physical_overlay=None,
            )
        )
    )


def _replace_work(projection, old, new):
    """Mutate every copy, so a numeric negative cannot pass on a stale mirror."""
    return replace(
        projection,
        interpreted_operations=tuple(
            new if item.operation_id == old.operation_id else item
            for item in projection.interpreted_operations
        ),
        phases=tuple(
            replace(
                phase,
                operations=tuple(
                    new if item.operation_id == old.operation_id else item
                    for item in phase.operations
                ),
            )
            for phase in projection.phases
        ),
    )


@pytest.fixture
def gemm():
    return source(_real_gemm_bundle())


def test_fixed_loop_has_one_owner_and_is_not_multiplied_twice(gemm):
    temporal = tuple(
        loop.axis_id for loop in gemm.bundle.semantic.loops if loop.trip_count == 16
    )
    assert len(temporal) == 2  # Producer and consumer loops, each K/64 = 16.
    once = project_source_work(gemm)
    folded = project_source_work(gemm, lift_periodic_axes=False)
    external = project_source_work(
        gemm, externally_iterated_axis_ids=temporal, lift_periodic_axes=False
    )
    for projection, options in (
        (once, {}),
        (folded, {"lift_periodic_axes": False}),
        (
            external,
            {"externally_iterated_axis_ids": temporal, "lift_periodic_axes": False},
        ),
    ):
        assert validate_source_work_accounting(gemm, projection, **options) == ()
    selected = [
        item
        for item in once.interpreted_operations
        if item.work is not None and item.work.kind in {"transfer", "contraction"}
    ]
    assert len(selected) == 3
    folded_by_id = {item.operation_id: item for item in folded.interpreted_operations}
    external_by_id = {
        item.operation_id: item for item in external.interpreted_operations
    }
    for item in selected:
        repeated = folded_by_id[item.operation_id]
        assert external_by_id[item.operation_id].work == item.work
        assert repeated.work.flops == 16 * item.work.flops
        assert repeated.work.bytes == 16 * item.work.bytes
        assert repeated.access.value.read_bytes == 16 * item.access.value.read_bytes
        assert repeated.access.value.write_bytes == 16 * item.access.value.write_bytes
        if item.work.kind == "contraction":
            assert item.work.flops == 2 * 128 * 128 * 64
            assert dict(repeated.work.attrs)["tl.work.official_repetitions"] == 16
        else:
            assert item.work.bytes == 128 * 64 * 2
    owners = {
        entry.axis_fact_id: entry.applied_multiplier_owner
        for entry in external.multiplicity.entries
    }
    assert all(owners[axis] == "persistent_assignment" for axis in temporal)
    assert all(axis in external.domain_ownership.lifted_axis_ids for axis in temporal)


@pytest.mark.parametrize(
    "builder",
    [
        build_source_work_domain_ownership,
        build_source_multiplicity_ledger,
        project_source_work,
    ],
)
def test_finite_external_owner_conflict_is_rejected(gemm, builder):
    axis = next(
        loop.axis_id for loop in gemm.bundle.semantic.loops if loop.trip_count == 16
    )
    with pytest.raises(ValueError, match="external.*finite|finite.*external"):
        builder(
            gemm, externally_iterated_axis_ids=(axis,), finite_region_axis_ids=(axis,)
        )


@pytest.mark.parametrize("mutation", ["owner", "missing", "mirror"])
def test_axis_owner_and_mirror_mutations_are_rejected(gemm, mutation):
    projection = project_source_work(gemm)
    first, *rest = projection.multiplicity.entries
    if mutation == "owner":
        entries = (replace(first, applied_multiplier_owner="work"), *rest)
    elif mutation == "missing":
        entries = tuple(rest)
    else:
        entries = (replace(first, representational_mirrors=()), *rest)
    invalid = replace(projection, multiplicity=MultiplicityLedger(tuple(entries)))
    assert validate_source_work_accounting(gemm, invalid)


def test_duplicate_axis_owner_is_rejected_by_contract(gemm):
    projection = project_source_work(gemm)
    first = projection.multiplicity.entries[0]
    duplicate = replace(first, entry_id="duplicate", representational_mirrors=())
    with pytest.raises(ValueError, match="exactly one owner"):
        MultiplicityLedger((*projection.multiplicity.entries, duplicate))


@pytest.mark.parametrize("mutation", ["domain", "payload", "grid"])
def test_old_work_is_rejected_against_changed_source_facts(gemm, mutation):
    projection = project_source_work(gemm)
    semantic = gemm.bundle.semantic
    if mutation == "domain":
        operation = next(op for op in semantic.operations if op.kind == "fill")
        semantic = replace(
            semantic,
            domains=tuple(
                replace(domain, shape=(64, 128))
                if domain.id == operation.domain_id
                else domain
                for domain in semantic.domains
            ),
        )
    elif mutation == "payload":
        semantic = _real_gemm_bundle(contraction_m=64).semantic
    else:
        semantic = replace(semantic, launch=replace(semantic.launch, grid=(4, 8, 1)))
    changed = replace(gemm, bundle=replace(gemm.bundle, semantic=semantic))
    assert validate_source_work_accounting(changed, projection)


@pytest.mark.parametrize("participants", [0, 1, 32, 128])
def test_scalar_atomic_uses_effective_participants_not_thread_product(participants):
    dag = _atomic_source(predicate=("lt", participants))
    projection = project_source_work(dag)
    (item,) = projection.interpreted_operations
    attrs = dict(item.work.attrs)
    assert item.work.flops == participants
    assert attrs["tl.work.execution_multiplier"] == participants
    assert attrs["tl.work.participating_threads"] == participants
    assert attrs["tl.work.thread_domain_size"] == 128
    assert attrs["tl.work.execution_factors"] == (("tx", 128, "thread_scalar"),)
    assert item.access.value.read_bytes == participants * 4
    assert item.access.value.write_bytes == participants * 4
    assert validate_source_work_accounting(dag, projection) == ()
    if participants == 0:
        # tx < 0 is provably false over the source thread domain, so predicate
        # exclusion takes precedence over the additionally zero-valued Work.
        assert projection.accounting_dispositions[0].disposition == "predicate_disabled"
        assert all(not phase.operations for phase in projection.phases)
    else:
        invalid = replace(
            item,
            compute=replace(
                item.compute,
                value=replace(
                    item.work, attrs={**attrs, "tl.work.execution_multiplier": 129}
                ),
            ),
        )
        assert validate_source_work_accounting(
            dag, _replace_work(projection, item, invalid)
        )


def test_tile_atomic_does_not_gain_a_thread_multiplier():
    dag = _atomic_source(tile=256)
    projection = project_source_work(dag)
    (item,) = projection.interpreted_operations
    assert item.work.flops == 256
    assert dict(item.work.attrs)["tl.work.logical_elements"] == 256
    assert "tl.work.execution_factors" not in dict(item.work.attrs)
    assert validate_source_work_accounting(dag, projection) == ()


def test_unknown_domain_stays_symbolic_instead_of_complete_or_zero():
    dag = _atomic_source(tile="N")
    projection = project_source_work(dag)
    (item,) = projection.interpreted_operations
    assert item.compute.status == "symbolic"
    assert item.work is None
    assert projection.accounting_dispositions[0].disposition == "work"
    assert validate_source_work_accounting(dag, projection) == ()
    assert item.compute.status == "symbolic"


def test_parameter_bound_domain_is_checked_in_the_same_context():
    dag = _atomic_source(tile="N")
    projection = project_source_work(dag, parameter_bindings={"N": 16})
    (item,) = projection.interpreted_operations
    assert item.compute.status == "complete"
    assert item.work.flops == 16
    assert (
        validate_source_work_accounting(dag, projection, parameter_bindings={"N": 16})
        == ()
    )
    assert validate_source_work_accounting(
        dag, projection, parameter_bindings={"N": 32}
    )


def test_internally_consistent_work_cannot_change_its_source_domain():
    dag = _atomic_source(tile=256)
    projection = project_source_work(dag)
    (item,) = projection.interpreted_operations
    attrs = dict(item.work.attrs)
    attrs.update(
        {
            "tl.work.domain_shape": (128,),
            "tl.work.logical_elements": 128,
            "tl.work.operation_histogram": (("arithmetic", 128),),
        }
    )
    invalid = replace(
        item,
        compute=replace(item.compute, value=replace(item.work, flops=128, attrs=attrs)),
    )
    errors = validate_source_work_accounting(
        dag, _replace_work(projection, item, invalid)
    )
    assert any("domain shape" in error for error in errors)


def test_zero_axis_is_retained_as_zero_not_identity():
    dag = _atomic_source()
    semantic = dag.bundle.semantic
    semantic = replace(
        semantic,
        axes=(replace(semantic.axes[0], extent=0, kind="serial", binding_tag=None),),
        loops=(replace(semantic.loops[0], trip_count=0),),
    )
    dag = source(
        resolve_schedule(replace(dag.bundle, semantic=semantic, resolved_schedule=None))
    )
    projection = project_source_work(dag)
    (entry,) = projection.multiplicity.entries
    assert entry.extent == "zero:tx"
    assert entry.applied_multiplier_owner == "work"
    (item,) = projection.interpreted_operations
    assert item.work.flops == 0
    assert validate_source_work_accounting(dag, projection) == ()


def test_logical_access_totals_must_equal_footprints(gemm):
    projection = project_source_work(gemm)
    item = next(
        item
        for item in projection.interpreted_operations
        if item.work is not None and item.work.kind == "transfer"
    )
    # The existing facet contract rejects this before source validation runs.
    with pytest.raises(ValueError, match="footprint sums"):
        replace(item.access.value, read_bytes=item.access.value.read_bytes + 2)


@pytest.mark.parametrize(
    "mutation", ["multiplier", "duplicate_factor", "external_factor"]
)
def test_folded_work_execution_factors_cannot_be_reassigned(gemm, mutation):
    projection = project_source_work(gemm, lift_periodic_axes=False)
    item = next(
        item
        for item in projection.interpreted_operations
        if item.work is not None and item.work.kind == "contraction"
    )
    attrs = dict(item.work.attrs)
    assert attrs["tl.work.execution_multiplier"] == 16
    factors = attrs["tl.work.execution_factors"]
    options = {"lift_periodic_axes": False}
    if mutation == "multiplier":
        attrs["tl.work.execution_multiplier"] = 32
    elif mutation == "duplicate_factor":
        attrs["tl.work.execution_factors"] = (*factors, factors[0])
    else:
        # Updating both ownership projections still cannot make already-folded
        # Work valid when the same temporal factor is now externally consumed.
        options["externally_iterated_axis_ids"] = (factors[0][0],)
        projection = replace(
            projection,
            domain_ownership=build_source_work_domain_ownership(gemm, **options),
            multiplicity=build_source_multiplicity_ledger(gemm, **options),
        )
    invalid = replace(
        item, compute=replace(item.compute, value=replace(item.work, attrs=attrs))
    )
    errors = validate_source_work_accounting(
        gemm, _replace_work(projection, item, invalid), **options
    )
    assert errors
    assert any("execution" in error for error in errors)


@pytest.mark.parametrize(
    "mutation", ["duplicate_interpreted", "duplicate_phase", "missing_disposition"]
)
def test_operation_phase_and_disposition_coverage_is_unique(gemm, mutation):
    projection = project_source_work(gemm)
    if mutation == "duplicate_interpreted":
        projection = replace(
            projection,
            interpreted_operations=(
                *projection.interpreted_operations,
                projection.interpreted_operations[0],
            ),
        )
    elif mutation == "duplicate_phase":
        projection = replace(
            projection, phases=(*projection.phases, projection.phases[0])
        )
    else:
        projection = replace(
            projection, accounting_dispositions=projection.accounting_dispositions[1:]
        )
    assert validate_source_work_accounting(gemm, projection)


def test_folded_gemm_cannot_erase_its_source_execution_factor(gemm):
    projection = project_source_work(gemm, lift_periodic_axes=False)
    item = next(
        item
        for item in projection.interpreted_operations
        if item.work is not None and item.work.kind == "contraction"
    )
    attrs = dict(item.work.attrs)
    assert attrs.pop("tl.work.execution_multiplier") == 16
    assert attrs.pop("tl.work.execution_factors")
    attrs.pop("tl.work.base_flops")
    attrs["tl.work.official_repetitions"] = 1
    invalid = replace(
        item,
        compute=replace(
            item.compute,
            value=replace(item.work, flops=2 * 128 * 128 * 64, attrs=attrs),
        ),
    )
    # Every Work mirror agrees and 2MNK is internally correct. The source still
    # owns a 16-iteration enclosing loop, so the missing execution factor must
    # be detected independently of the surviving Work metadata.
    errors = validate_source_work_accounting(
        gemm, _replace_work(projection, item, invalid), lift_periodic_axes=False
    )
    assert any("execution" in error for error in errors)
