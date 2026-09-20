"""Former legacy ledger responsibilities, checked against formal source Work.

GEMM is a committed real high-level TIR capture; scalar is one observable
rank-zero integer addition. Neither fixture requires TileLang or TileSight.
"""

from dataclasses import replace

import pytest

from tests.test_cache_projection_contracts import _real_gemm_bundle
from tests.test_source_work_counts import source
from tests.test_vnext_phase0_contracts import _valid_bundle
from tilesight_for_tilelang.contracts.work import MultiplicityLedger
from tilesight_for_tilelang.model.work.source import project_source_work
from tilesight_for_tilelang.schedule_resolver import resolve_schedule


def _validate(dag, work, **options):
    from tilesight_for_tilelang.model.work.source import validate_source_work_accounting

    return validate_source_work_accounting(dag, work, **options)


def _changed_semantic(dag, **changes):
    return replace(
        dag,
        bundle=replace(dag.bundle, semantic=replace(dag.bundle.semantic, **changes)),
    )


def _scalar_source():
    """One global element is incremented once, with no axis multiplication."""
    bundle = _valid_bundle()
    sem = bundle.semantic
    prototype = sem.expressions[0]
    zero = replace(
        prototype,
        id="scalar:zero",
        stable_id="scalar:zero",
        opcode="intimm",
        expression_class="literal",
        literal=0,
    )
    one = replace(
        zero, id="scalar:one", stable_id="scalar:one", root_kind="value", literal=1
    )
    load = replace(
        prototype,
        id="scalar:load",
        stable_id="scalar:load",
        root_kind="value",
        opcode="buffer.load",
        expression_class="load",
        access_leaf_id=sem.accesses[0].id,
    )
    add = replace(
        prototype,
        id="scalar:add",
        stable_id="scalar:add",
        root_kind="value",
        opcode="add",
        expression_class="compute",
        operand_ids=(load.id, one.id),
    )
    read = replace(sem.accesses[0], index_root_ids=(zero.id,), enclosing_axis_ids=())
    write = replace(
        read,
        id="scalar:write",
        stable_id="scalar:write",
        access_kind="write",
        value_root_id=add.id,
    )
    domain = replace(sem.domains[0], axis_ids=(), shape=(), fact_refs=())
    operation = replace(
        sem.operations[0],
        access_ids=(read.id, write.id),
        value_root_ids=(add.id,),
        side_effect_status="write",
    )
    sem = replace(
        sem,
        axes=(),
        expressions=(zero, one, load, add),
        domains=(domain,),
        accesses=(read, write),
        layouts=(),
        operations=(operation,),
        buffers=tuple(replace(b, dtype="int32") for b in sem.buffers),
        dispositions=tuple(
            replace(
                d,
                fact_ids=(
                    zero.id,
                    one.id,
                    load.id,
                    add.id,
                    read.id,
                    write.id,
                    domain.id,
                    operation.id,
                    operation.region_id,
                ),
            )
            if d.occurrence_id == "occ:op"
            else d
            for d in sem.dispositions
        ),
    )
    bundle = replace(
        bundle,
        semantic=sem,
        physical_overlay=None,
        compiled_constraints=None,
        resolved_schedule=None,
        realized_trace=None,
        candidate_actions=tuple(
            replace(a, access_ids=(read.id, write.id)) for a in bundle.candidate_actions
        ),
    )
    return source(resolve_schedule(bundle))


def test_scalar_identity_has_real_work_and_missing_or_changed_root_is_rejected():
    dag = _scalar_source()
    work = project_source_work(dag)
    assert _validate(dag, work) == ()
    (item,) = work.interpreted_operations
    assert item.status == "complete"
    assert item.work.flops == 1
    assert item.access.value.read_bytes == item.access.value.write_bytes == 4
    (entry,) = work.multiplicity.entries
    assert entry.axis_fact_id == dag.bundle.semantic.root_region_id
    assert entry.extent == 1 and dict(entry.slice_spec) == {"kind": "identity"}
    # The central nonempty contract already rejects deleting the only entry.
    with pytest.raises(ValueError):
        MultiplicityLedger(())
    for changed in (
        replace(entry, axis_fact_id="not:root"),
        replace(entry, extent=2),
        replace(entry, slice_spec={"kind": "whole_axis"}),
    ):
        assert _validate(
            dag, replace(work, multiplicity=MultiplicityLedger((changed,)))
        )


@pytest.fixture
def gemm():
    dag = source(_real_gemm_bundle())
    work = project_source_work(dag)
    assert _validate(dag, work) == ()
    return dag, work


def test_real_gemm_single_and_folded_work_preserve_independent_formula(gemm):
    dag, single = gemm
    folded = project_source_work(dag, lift_periodic_axes=False)
    assert _validate(dag, folded, lift_periodic_axes=False) == ()
    single_mma = next(
        x for x in single.interpreted_operations if x.work.kind == "contraction"
    )
    folded_mma = next(
        x for x in folded.interpreted_operations if x.work.kind == "contraction"
    )
    # Frozen capture: one 128x128x64 MMA per iteration; K=1024 gives 16 iterations.
    assert single_mma.work.flops == 2 * 128 * 128 * 64
    assert folded_mma.work.flops == 16 * 2 * 128 * 128 * 64
    assert dict(folded_mma.work.attrs)["tl.work.execution_multiplier"] == 16
    assert len(single.multiplicity.entries) == len(
        {x.axis_fact_id for x in single.multiplicity.entries}
    )
    assert {x.axis_fact_id for x in single.multiplicity.entries} == {
        x.id for x in dag.bundle.semantic.axes
    }


@pytest.mark.parametrize(
    "owner", ["work", "periodic_iteration", "work_grid", "non_work_mapping"]
)
def test_every_axis_role_requires_its_exact_mirror_and_owner(gemm, owner):
    dag, work = gemm
    entry = next(
        e for e in work.multiplicity.entries if e.applied_multiplier_owner == owner
    )
    (mirror,) = entry.representational_mirrors
    with pytest.raises(ValueError, match="mirror value differs"):
        replace(
            entry, representational_mirrors=(replace(mirror, value=entry.extent + 1),)
        )
    mutations = (
        replace(entry, representational_mirrors=()),
        replace(
            entry,
            representational_mirrors=(replace(mirror, target_path="source.missing"),),
        ),
        replace(
            entry,
            extent=entry.extent + 1,
            representational_mirrors=(replace(mirror, value=entry.extent + 1),),
        ),
        replace(
            entry,
            representational_mirrors=(
                replace(mirror, source_fact_ids=("wrong:axis",)),
            ),
        ),
        replace(entry, applied_multiplier_owner="predicate"),
        replace(entry, axis_fact_id="wrong:axis"),
    )
    for changed in mutations:
        ledger = MultiplicityLedger(
            tuple(changed if e is entry else e for e in work.multiplicity.entries)
        )
        assert _validate(dag, replace(work, multiplicity=ledger)), (owner, changed)
    missing = MultiplicityLedger(
        tuple(e for e in work.multiplicity.entries if e is not entry)
    )
    assert _validate(dag, replace(work, multiplicity=missing))
    # Stealing a mirror onto an unrelated entry cannot satisfy the real axis.
    stolen = replace(
        entry,
        entry_id="stolen",
        axis_fact_id="unrelated",
        applied_multiplier_owner="predicate",
    )
    moved = MultiplicityLedger(
        (
            *tuple(
                replace(e, representational_mirrors=()) if e is entry else e
                for e in work.multiplicity.entries
            ),
            stolen,
        )
    )
    assert _validate(dag, replace(work, multiplicity=moved))


def test_changed_intrinsic_domain_rejects_old_work(gemm):
    dag, work = gemm
    operation = next(
        o for o in dag.bundle.semantic.operations if o.kind == "contraction"
    )
    domain = next(d for d in dag.bundle.semantic.domains if d.id == operation.domain_id)
    changed = _changed_semantic(
        dag,
        domains=tuple(
            replace(d, shape=(d.shape[0] + 1, *d.shape[1:])) if d.id == domain.id else d
            for d in dag.bundle.semantic.domains
        ),
    )
    assert _validate(changed, work)


def test_every_operation_has_one_phase_and_one_accounting_owner(gemm):
    dag, work = gemm
    expected = {op.id for op in dag.bundle.semantic.operations}
    phase_operations = [op for phase in work.phases for op in phase.operation_ids]
    accounted = [item.semantic_operation_id for item in work.accounting_dispositions]
    assert len(phase_operations) == len(set(phase_operations))
    assert set(phase_operations) == expected
    assert len(accounted) == len(set(accounted))
    assert set(accounted) == expected
    for changed in (
        replace(work, phases=work.phases[1:]),
        replace(work, phases=(*work.phases, work.phases[0])),
        replace(work, accounting_dispositions=work.accounting_dispositions[1:]),
        replace(
            work,
            accounting_dispositions=(
                *work.accounting_dispositions,
                work.accounting_dispositions[0],
            ),
        ),
    ):
        assert _validate(dag, changed)


def test_changed_loop_count_and_axis_extent_reject_old_periodic_ownership(gemm):
    dag, work = gemm
    axis_id = next(
        e.axis_fact_id
        for e in work.multiplicity.entries
        if e.applied_multiplier_owner == "periodic_iteration"
    )
    for changed in (
        _changed_semantic(
            dag,
            axes=tuple(
                replace(a, extent=a.extent + 1) if a.id == axis_id else a
                for a in dag.bundle.semantic.axes
            ),
        ),
        _changed_semantic(
            dag,
            loops=tuple(
                replace(loop, trip_count=loop.trip_count + 1)
                if loop.axis_id == axis_id
                else loop
                for loop in dag.bundle.semantic.loops
            ),
        ),
    ):
        assert _validate(changed, work)


def test_consistent_accounting_cannot_move_work_to_another_source_phase(gemm):
    dag, work = gemm
    origin = next(phase for phase in work.phases if phase.operations)
    target = next(phase for phase in work.phases if phase.phase_id != origin.phase_id)
    item = origin.operations[0]
    moved = replace(
        work,
        phases=tuple(
            replace(
                phase,
                operation_ids=phase.operation_ids[1:],
                operations=phase.operations[1:],
            )
            if phase is origin
            else replace(
                phase,
                operation_ids=(*phase.operation_ids, item.operation_id),
                operations=(*phase.operations, item),
            )
            if phase is target
            else phase
            for phase in work.phases
        ),
        accounting_dispositions=tuple(
            replace(record, phase_id=target.phase_id)
            if record.semantic_operation_id == item.operation_id
            else record
            for record in work.accounting_dispositions
        ),
    )
    errors = _validate(dag, moved)
    assert any("phase owner disagrees with source graph" in error for error in errors)


@pytest.mark.parametrize("field", ["grid", "block"])
def test_launch_and_binding_axes_must_agree(gemm, field):
    dag, work = gemm
    launch = dag.bundle.semantic.launch
    dimensions = getattr(launch, field)
    changed = _changed_semantic(
        dag, launch=replace(launch, **{field: (dimensions[0] + 1, *dimensions[1:])})
    )
    assert _validate(changed, work)


def test_old_public_helpers_are_really_removed_not_redirected():
    import tilesight_for_tilelang.lowering as compatibility
    import tilesight_for_tilelang.model.lowering as canonical
    import tilesight_for_tilelang.model.lowering.work as work

    for module in (compatibility, canonical, work):
        assert not hasattr(module, "build_work_multiplicity")
        assert not hasattr(module, "validate_work_multiplicity")
    assert canonical.TileLangSemanticInterpreter is work.TileLangSemanticInterpreter
