"""Real TLOpBuilder tile atomic regions and occurrence-owned workload."""

from itertools import pairwise

import pytest


def tile_atomic_source(
    *, scalar=False, repeats=1, threads=128, use_tma=False, memory_order=None
):
    pytest.importorskip("tilelang")
    import tilelang.language as T

    from tilesight_for_tilelang.model.analysis import build_source_dag

    @T.prim_func
    def kernel(X: T.Tensor((8, 16), "float32"), Y: T.Tensor((8, 16), "float32")):
        with T.Kernel(1, threads=threads):
            for iteration in T.serial(repeats):
                if scalar:
                    T.atomic_add(
                        Y[3:5, 4:7],
                        T.float32(2),
                        use_tma=use_tma,
                        memory_order=memory_order,
                    )
                else:
                    T.atomic_add(
                        Y[3:5, 4:7],
                        X[1:3, 2:5],
                        use_tma=use_tma,
                        memory_order=memory_order,
                    )

    return build_source_dag(kernel, kernel_id="tile_atomic_contract")


@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("threads", [32, 128])
@pytest.mark.parametrize("repeats", [1, 3])
def test_tile_atomic_regions_and_counts(scalar, threads, repeats):
    from tilesight_for_tilelang.contracts.work import (
        WorkAxisOwnership,
        WorkDomainOwnership,
    )
    from tilesight_for_tilelang.model.codec import (
        decode_analysis_plan_bundle,
        encode_analysis_plan_bundle,
    )
    from tilesight_for_tilelang.model.lowering.work import TileLangSemanticInterpreter
    from tilesight_for_tilelang.model.work.source import _SemanticWorkFacts

    source = tile_atomic_source(scalar=scalar, repeats=repeats, threads=threads)
    semantic = source.bundle.semantic
    assert semantic.coverage_state == "complete"
    assert (
        decode_analysis_plan_bundle(encode_analysis_plan_bundle(source.bundle)).semantic
        == semantic
    )
    atomic = next(o for o in semantic.operations if o.kind == "atomic")
    assert atomic.call_identity == "tl.tileop.atomicadd"
    call = next(c for c in semantic.calls if c.id == atomic.call_occurrence_id)
    assert call.resolution == "exact" and "atomic" in call.effect_set
    facts = _SemanticWorkFacts(semantic, {})
    accesses = [facts.accesses[a] for a in atomic.access_ids]
    target = next(a for a in accesses if a.access_kind == "atomic")
    assert facts.buffers[target.buffer_id].name == "Y"
    assert target.region_shape == (2, 3)
    assert [facts.expressions[e].literal for e in target.index_root_ids] == [3, 4]
    reads = [a for a in accesses if a.access_kind == "read"]
    assert len(reads) == (0 if scalar else 1)
    if reads:
        assert facts.buffers[reads[0].buffer_id].name == "X"
        assert reads[0].region_shape == (2, 3)
    interpreter = TileLangSemanticInterpreter()
    whole = interpreter.interpret(
        operation=atomic, facts=facts, domain_ownership=WorkDomainOwnership(())
    )
    assert whole.work.flops == 6 * repeats
    assert whole.access.value.read_bytes == (24 if scalar else 48) * repeats
    assert whole.access.value.write_bytes == 24 * repeats
    # Once the loop is owned by scheduling, it must not be charged in Work again.
    time_axes = tuple(
        WorkAxisOwnership(
            a.id, {"kind": "whole_axis"}, a.extent, "finite_region", (a.id,)
        )
        for a in semantic.axes
        if a.kind == "serial"
    )
    local = interpreter.interpret(
        operation=atomic,
        facts=facts,
        domain_ownership=WorkDomainOwnership(tuple(time_axes)),
    )
    assert local.work.flops == 6
    assert local.access.value.write_bytes == 24


@pytest.mark.parametrize(
    "options",
    [
        {"use_tma": True},
        {"memory_order": "acquire"},
        {"memory_order": "release"},
        {"memory_order": "seq_cst"},
    ],
)
def test_tile_atomic_unmodeled_options_are_explicitly_unsupported(options):
    source = tile_atomic_source(**options)
    assert source.bundle.semantic.coverage_state != "complete"
    assert any(
        o.kind == "opaque" and o.call_identity == "tl.tileop.atomicadd"
        for o in source.bundle.semantic.operations
    )
    assert any(
        "unsupported tile atomic option" in d.message
        for d in source.bundle.semantic.diagnostics
    )


def test_tile_atomic_explicit_relaxed_order_supported():
    source = tile_atomic_source(memory_order="relaxed")
    assert source.bundle.semantic.coverage_state == "complete"


def test_tile_atomic_preserves_producer_and_consumer_dependencies():
    pytest.importorskip("tilelang")
    import tilelang.language as T

    from tilesight_for_tilelang.model.analysis import build_source_dag

    @T.prim_func
    def kernel(X: T.Tensor((2, 3), "float32"), Y: T.Tensor((2, 3), "float32")):
        with T.Kernel(1, threads=32):
            target = T.alloc_shared((2, 3), "float32")
            T.fill(target, 0)
            T.atomic_add(target, X)
            T.copy(target, Y)

    source = build_source_dag(kernel, kernel_id="atomic_dependencies")
    assert source.bundle.semantic.coverage_state == "complete"
    operations = {o.kind: o for o in source.bundle.semantic.operations}
    phases = {rid: p.id for p in source.graph.phases for rid in p.semantic_region_ids}
    chain = [phases[operations[kind].region_id] for kind in ("fill", "atomic", "copy")]
    assert len(set(chain)) == 3
    for start, target in pairwise(chain):
        pending, seen = [start], set()
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(
                    d.target_phase_id
                    for d in source.graph.dependencies
                    if d.source_phase_id == node and d.iteration_distance == 0
                )
        assert target in seen
