"""A fixed actor's wait never publishes copies to another actor by itself."""
from dataclasses import replace
import json

import pytest

from tilesight_for_tilelang.contracts.source.synchronization import (
    ActorThreadDomain, SourceSynchronizationPlan, is_warp_aligned_actor_domain,
)
from tilesight_for_tilelang.contracts.source.transfer_modeling import (
    PARTITION_WAIT_PUBLICATION_RULE, TransferModelingPlan,
)


@pytest.mark.parametrize('points,accepted', [
    (tuple((i, 0, 0) for i in range(128, 256)), True),
    (tuple((i, 0, 0) for i in range(127)), False),
    (tuple((i, 0, 0) for i in range(1, 129)), False),
    (tuple((i, 0, 0) for i in range(0, 256, 2)), False),
    (tuple((i, 1, 0) for i in range(128)), False),
])
def test_group_domain_is_exact_warp_aligned_interval(points, accepted):
    domain = ActorThreadDomain('actor', ('x', 'y', 'z'), points, ())
    assert is_warp_aligned_actor_domain(domain, 'x') is accepted


def source_fixture(*, commit=True, wait=0, cutoff=128, sparse=False, partial=False):
    pytest.importorskip('tilelang')
    import tilelang.language as T
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tests.test_compiler_wait_publication import bind_compiler

    @T.prim_func
    def kernel(X: T.Tensor((128,), 'float32'), Y: T.Tensor((128,), 'float32'), Z: T.Tensor((128,), 'float32')):
        with T.Kernel(1, threads=256):
            S = T.alloc_shared((128,), 'float32')
            tx = T.get_thread_binding()
            if (tx % 2 == 0) if sparse else (tx < cutoff):
                if partial:
                    if tx < 64:
                        T.copy(X, S, annotations={'no_implicit_async_commit_wait': 1})
                else:
                    T.copy(X, S, annotations={'no_implicit_async_commit_wait': 1})
                if commit:
                    T.ptx_commit_group()
                T.ptx_wait_group(wait)
                T.copy(S, Y)
            else:
                # Cross-group shared flow establishes the actor partition.
                # Its missing publication is deliberately tested separately:
                # completion within the producer must not prove this read.
                T.copy(S, Z)

    return bind_compiler(build_source_dag(kernel, kernel_id='partition-copy'))


@pytest.mark.parametrize('options,accepted', [
    ({}, True), ({'commit': False}, False), ({'wait': 1}, False),
    ({'cutoff': 127}, False), ({'sparse': True}, False), ({'partial': True}, False),
])
def test_fixed_actor_commit_wait_publication(options, accepted):
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    sync = build_source_synchronization_plan(source_fixture(**options))
    assert (sync.synchronization_status == 'complete') is accepted, sync.unresolved
    if accepted:
        assert sync.transfer_modeling.wait_publication_policy.rule_id == PARTITION_WAIT_PUBLICATION_RULE
        assert any(c.reason == 'compiler_actor_wait_publication' for c in sync.constraints)
        assert SourceSynchronizationPlan.from_payload(json.loads(json.dumps(sync.payload()))) == sync
        assert TransferModelingPlan.from_payload(json.loads(json.dumps(sync.transfer_modeling.payload()))) == sync.transfer_modeling


@pytest.mark.parametrize('change', ['identity', 'disabled'])
def test_unregistered_or_disabled_compiler_does_not_publish_group(change):
    from tests.test_compiler_wait_publication import bind_compiler
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    changes = ({'compiler': {'installed_tilelang_digest': '0' * 64}} if change == 'identity'
               else {'pass_configs': {'tl.disable_thread_storage_sync': True}})
    sync = build_source_synchronization_plan(bind_compiler(source_fixture(), **changes))
    assert sync.synchronization_status == 'incomplete'
    assert not any(c.reason == 'compiler_actor_wait_publication' for c in sync.constraints)


def test_group_publication_does_not_prove_other_actor_reads():
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    from tilesight_for_tilelang.model.graph.pipeline import project_source_event_phases, complete_source_phase_instances
    from tilesight_for_tilelang.model.graph.pipeline_data import prove_source_pipeline_data
    source = source_fixture()
    sync = build_source_synchronization_plan(source)
    assert sync.synchronization_status == 'complete', sync.unresolved
    projection, coverage = complete_source_phase_instances(source, sync, project_source_event_phases(source, sync))
    proof = prove_source_pipeline_data(source, sync, projection, coverage)
    assert proof.status == 'incomplete'


@pytest.mark.parametrize('tamper', ['policy', 'axis', 'cross_actor', 'full_cta'])
def test_group_publication_payload_rejects_inconsistent_evidence(tamper):
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    sync = build_source_synchronization_plan(source_fixture())
    edge = next(e for e in sync.constraints if e.reason == 'compiler_actor_wait_publication')
    if tamper == 'policy':
        sync = replace(sync, transfer_modeling=None)
    elif tamper in {'axis', 'full_cta'}:
        sync = replace(sync, actions=tuple(replace(a, evidence_ids=tuple(
            e for e in a.evidence_ids if not e.startswith('compiler-publication-thread-axis:')))
            if a.id + '.release' == edge.target_event_id else a for a in sync.actions))
        if tamper == 'full_cta':
            sync = replace(sync, constraints=tuple(replace(e, reason='compiler_full_cta_wait_publication')
                                                  if e == edge else e for e in sync.constraints))
    else:
        other = next(e for e in sync.events if e.actor_id != next(
            a.actor_id for a in sync.actions if a.id + '.release' == edge.target_event_id)
            and e.endpoint == 'completion')
        sync = replace(sync, constraints=tuple(replace(e, source_event_id=other.event_id) if e == edge else e
                                              for e in sync.constraints))
    with pytest.raises(ValueError):
        SourceSynchronizationPlan.from_payload(json.loads(json.dumps(sync.payload())))
