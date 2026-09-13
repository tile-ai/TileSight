"""Real high-level IR -> shared Work selection -> official cost, without nvcc."""

import json
from dataclasses import replace

import pytest

pytest.importorskip("tilelang")
import tilelang.language as T

from tilesight_for_tilelang.model.analysis import build_source_dag
from tilesight_for_tilelang.model.backends.tilesight.memory_costs import (
    _phase_access_work,
    bind_source_memory_costs,
)
from tilesight_for_tilelang.model.backends.tilesight.operation_costs import (
    bind_source_operation_costs,
)
from tilesight_for_tilelang.model.queries.observable_work import analyze_observable_work
from tilesight_for_tilelang.model.work.source import project_source_work


def source(use_b=False, chain=False):
    @T.prim_func
    def arbitrary(
        A: T.Tensor((256,), "float32"),
        B: T.Tensor((256,), "float32"),
        Y: T.Tensor((256,), "float32"),
    ):
        with T.Kernel(8, threads=32) as bx:
            a = T.alloc_fragment((32,), "float32")
            b = T.alloc_fragment((32,), "float32")
            c = T.alloc_fragment((32,), "float32")
            y = T.alloc_fragment((32,), "float32")
            T.copy(A[bx * 32 : (bx + 1) * 32], a)
            T.copy(B[bx * 32 : (bx + 1) * 32], b)
            if chain:
                T.copy(b, c)
                for i in T.Parallel(32):
                    c[i] = b[i] + 2
            for i in T.Parallel(32):
                y[i] = a[i] + b[i] if use_b else a[i]
            T.copy(y, Y[bx * 32 : (bx + 1) * 32])

    return build_source_dag(arbitrary, kernel_id="arbitrary")


def copy_from(dag, buffer_name):
    s = dag.bundle.semantic
    ids = {b.id for b in s.buffers if b.name == buffer_name}
    reads = {a.id for a in s.accesses if a.buffer_id in ids and a.access_kind == "read"}
    return next(
        o for o in s.operations if o.kind == "copy" and reads.intersection(o.access_ids)
    )


def test_private_chain_is_unused_without_deleting_graph():
    dag = source(chain=True)
    before = dag.assessment
    result = dag.observable_work
    assert result is dag.observable_work
    assert result.blocked_reason is None
    assert copy_from(dag, "B").id in result.excluded_operation_ids
    assert copy_from(dag, "A").id not in result.excluded_operation_ids
    local_excluded = [
        o for o in result.operations if o.disposition == "unused_local_work"
    ]
    assert len(local_excluded) == 3  # B->b, b->c, c=b+2
    work = project_source_work(dag)
    active = {o for p in work.phases for o in p.operation_ids}
    assert not active.intersection(result.excluded_operation_ids)
    assert len(work.accounting_dispositions) == len(dag.bundle.semantic.operations)
    assert len(work.phases) == before.phase_count
    assert dag.assessment == before
    changed = replace(dag, bundle=replace(dag.bundle, semantic=dag.bundle.semantic))
    assert changed.observable_work is not result
    assert changed.observable_work.payload() == result.payload()


def test_real_consumer_and_storage_names_do_not_change_decision():
    dag = source(use_b=True)
    assert copy_from(dag, "B").id not in dag.observable_work.excluded_operation_ids
    semantic = source().bundle.semantic
    renamed = replace(
        semantic, buffers=tuple(replace(b, name="same_name") for b in semantic.buffers)
    )
    assert (
        analyze_observable_work(semantic).excluded_operation_ids
        == analyze_observable_work(renamed).excluded_operation_ids
    )
    storages = [b.source.details["storage_identity"] for b in semantic.buffers]
    assert len(set(storages)) == len(storages)


@pytest.mark.parametrize(
    "reason",
    ["missing", "alias", "parameter", "shared", "tma", "atomic", "unknown", "volatile"],
)
def test_unproved_or_effectful_write_is_retained(reason):
    dag = source()
    semantic = dag.bundle.semantic
    op = copy_from(dag, "B")
    write = next(
        a
        for a in semantic.accesses
        if a.id in op.access_ids and a.access_kind == "write"
    )
    b = next(b for b in semantic.buffers if b.id == write.buffer_id)
    if reason == "missing":
        replacement = replace(b, source=replace(b.source, details={}))
    elif reason == "parameter":
        replacement = replace(
            b,
            source=replace(
                b.source,
                details={**dict(b.source.details), "allocation_origin": "parameter"},
            ),
        )
    elif reason == "shared":
        replacement = replace(b, scope="shared")
    else:
        replacement = b
    semantic = replace(
        semantic,
        buffers=tuple(replacement if x.id == b.id else x for x in semantic.buffers),
    )
    if reason == "alias":
        semantic = replace(
            semantic, buffers=(*semantic.buffers, replace(b, id="alias", shape=(16, 2)))
        )
    if reason in {"tma", "atomic"}:
        a = replace(
            write,
            **(
                {"requested_transport": "tma"}
                if reason == "tma"
                else {"access_kind": "atomic"}
            ),
        )
        semantic = replace(
            semantic,
            accesses=tuple(a if x.id == a.id else x for x in semantic.accesses),
        )
    if reason == "unknown":
        semantic = replace(
            semantic,
            operations=(
                *semantic.operations,
                replace(op, id="unknown", access_ids=(), side_effect_status="unknown"),
            ),
        )
    if reason == "volatile":
        from tilesight_for_tilelang.contracts.schema.semantic import (
            SemanticAnnotationFact,
        )

        annotation = SemanticAnnotationFact(
            "volatile",
            "volatile",
            b.source,
            b.occurrence_ids,
            "volatile_scope",
            literal=1,
        )
        semantic = replace(semantic, annotations=(*semantic.annotations, annotation))
    assert op.id not in analyze_observable_work(semantic).excluded_operation_ids


@pytest.mark.parametrize("policy", ["auto", "no_reuse_streaming"])
def test_cost_paths_share_active_work_and_keep_access_accounting(policy):
    dag = source(chain=True)
    work = project_source_work(dag)
    excluded = dag.observable_work.excluded_operation_ids
    phase_bytes = _phase_access_work(dag, work)
    assert all(
        a.bytes_per_phase_occurrence == 0
        for a in phase_bytes
        if a.operation_id in excluded
    )
    memory = bind_source_memory_costs(dag, source_work=work, cache_policy=policy)
    compute = bind_source_operation_costs(dag, source_work=work)
    dead_phases = {
        d.phase_id
        for d in work.accounting_dispositions
        if d.disposition == "unused_local_work"
    }
    for p in memory.phases:
        if p.phase_id in dead_phases:
            assert not p.cache_accesses and not p.resources
    for p in compute.phases:
        if p.phase_id in dead_phases:
            assert not p.resources
    payload = memory.payload()
    assert json.loads(json.dumps(payload))["cache_status"] == memory.cache_status
    # Accounting covers the original unused global read, but assigns no cost owner.
    op = copy_from(dag, "B")
    serialized = json.dumps(payload)
    assert "unused_local_work" in serialized
    assert all(a in serialized for a in op.access_ids)


@pytest.mark.parametrize("consumer", ["condition", "address", "branch", "loop"])
def test_structural_and_branch_consumers_keep_input(consumer):
    @T.prim_func
    def arbitrary(A: T.Tensor((256,), "int32"), Y: T.Tensor((256,), "int32")):
        with T.Kernel(8, threads=32) as bx:
            tmp = T.alloc_fragment((32,), "int32")
            T.copy(A[bx * 32 : (bx + 1) * 32], tmp)
            if consumer == "condition":
                if tmp[0] > 0:
                    Y[bx] = 1
            elif consumer == "address":
                Y[tmp[0] % 256] = 1
            elif consumer == "branch":
                if bx > 3:
                    for i in T.Parallel(32):
                        Y[bx * 32 + i] = tmp[i]
            else:
                for k in T.serial(2):
                    for i in T.Parallel(32):
                        tmp[i] = tmp[i] + 1
                T.copy(tmp, Y[bx * 32 : (bx + 1) * 32])

    dag = build_source_dag(arbitrary, kernel_id="arbitrary")
    assert copy_from(dag, "A").id not in dag.observable_work.excluded_operation_ids


def test_unused_fill_and_effectful_output_survive_as_facts():
    @T.prim_func
    def arbitrary(Y: T.Tensor((256,), "float32")):
        with T.Kernel(8, threads=32) as bx:
            tmp = T.alloc_fragment((32,), "float32")
            T.fill(tmp, 0)
            for i in T.Parallel(32):
                Y[bx * 32 + i] = 1

    dag = build_source_dag(arbitrary, kernel_id="arbitrary")
    fill = next(o for o in dag.bundle.semantic.operations if o.kind == "fill")
    assert fill.id in dag.observable_work.excluded_operation_ids
    assert all(
        o.id not in dag.observable_work.excluded_operation_ids
        for o in dag.bundle.semantic.operations
        if o.kind == "elementwise"
    )


def test_official_entry_public_explanation_and_zero_timing_agree():
    from tilesight_for_tilelang.contracts.results.source import (
        validate_source_report_payload,
    )
    from tilesight_for_tilelang.model.api import profile_source_primfunc

    dag = source()
    profile = profile_source_primfunc(
        dag.snapshot.prim_func, kernel_id="arbitrary", model_parameters={}
    )
    payload = profile.payload()
    assert profile.status == "complete"
    assert payload["work_observability"] == profile.source_dag.observable_work.payload()
    assert (
        validate_source_report_payload(payload)["work_observability"]
        == payload["work_observability"]
    )
