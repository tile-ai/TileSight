"""Actual recursive occurrences, not empty-event filtering, bind a compiler plan."""
from copy import copy
from dataclasses import replace

import pytest

from conftest import needs_tilesight
from test_protocols import catalog_profile
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.contracts import SourceRef
from tilesight_for_tilelang.semantics.protocols import ProtocolIndex, compiler_plan_events, temporal_loop

pytestmark = needs_tilesight


@pytest.fixture(scope='module')
def actual_plan():
    profile = catalog_profile('bmm-f16-b2-8192')
    assert profile.status == 'complete', profile.refusal
    index = ProtocolIndex(profile.program, profile.emitted, profile.tilesight.sight)
    owner = next(temporal_loop(e) for e in profile.program.source_events
                 if temporal_loop(e) is not None and temporal_loop(e).pipeline_schedule is not None)
    events = tuple(e for e in profile.program.source_events
                   if temporal_loop(e) is not None and temporal_loop(e).source == owner.source)
    return index, owner, events


def root_of(index):
    return index.neutral.queue_interpretation.requirements.completions.streams.inventory.root


def with_root(index, root):
    result = copy(index)
    result.neutral = copy(index.neutral)
    qi = index.neutral.queue_interpretation
    req = qi.requirements
    completions = req.completions
    streams = completions.streams
    result.neutral.queue_interpretation = replace(qi, requirements=replace(req,
        completions=replace(completions, streams=replace(streams,
            inventory=replace(streams.inventory, root=root)))))
    return result


def rewrite(root, source, change):
    if root.source == source:
        return change(root)
    return replace(root, children=tuple((role, rewrite(child, source, change))
                                        for role, child in root.children))


def test_actual_container_is_retained_and_plan_order_is_identity_based(actual_plan):
    index, owner, events = actual_plan
    before = index.neutral.source_events
    ordered = compiler_plan_events(index, owner, tuple(reversed(events)))
    assert tuple(e.source for e in ordered) == owner.pipeline_schedule.statements
    assert len(events) == len(ordered) + 1
    extra, = [e for e in events if e.source not in owner.pipeline_schedule.statements]
    assert extra.kind == 'sequence' and not extra.products and not extra.effects
    assert index.neutral.source_events is before and extra in before
    # A fully bound direct list needs no synthetic container occurrence.
    assert compiler_plan_events(index, owner, ordered) == ordered


@pytest.mark.parametrize('mutation', [
    'duplicate_statement', 'missing_statement', 'duplicate_event_id', 'duplicate_plan_statement',
    'extra_leaf', 'container_effect', 'container_call', 'container_snapshot', 'container_kind',
    'container_target', 'missing_tree', 'missing_owner', 'duplicate_owner', 'duplicate_body',
    'body_gap', 'body_status', 'body_kind', 'body_products', 'body_product_keys',
    'body_event_id', 'body_child_order',
])
def test_unbound_or_effectful_occurrences_are_not_empty_containers(actual_plan, mutation):
    original, owner, original_events = actual_plan
    index, events = copy(original), list(original_events)
    index.neutral = copy(original.neutral)
    index.by_event = dict(original.by_event)
    planned = owner.pipeline_schedule.statements
    statement = next(e for e in events if e.source == planned[0])
    container = next(e for e in events if e.source not in planned)
    extra_id = max(original.events) + 1
    if mutation == 'duplicate_statement':
        events.append(replace(statement, event_id=extra_id))
    elif mutation == 'missing_statement':
        events.remove(statement)
    elif mutation == 'duplicate_event_id':
        events.append(statement)
    elif mutation == 'duplicate_plan_statement':
        owner = replace(owner, pipeline_schedule=replace(owner.pipeline_schedule, statements=planned + planned[:1]))
    elif mutation == 'extra_leaf':
        events.append(replace(container, event_id=extra_id, kind='evaluate', source=SourceRef(('extra',))))
    elif mutation in ('container_effect', 'container_call', 'container_snapshot', 'container_kind'):
        changes = {'container_effect': {'effects': (object(),)}, 'container_call': {'call': object()},
                   'container_snapshot': {'products': (object(),)}, 'container_kind': {'kind': 'evaluate'}}[mutation]
        events[events.index(container)] = replace(container, **changes)
    elif mutation == 'container_target':
        index.by_event[container.event_id] = (object(),)
    elif mutation == 'missing_tree':
        index.neutral.queue_interpretation = None
    elif mutation in ('missing_owner', 'duplicate_owner', 'duplicate_body'):
        def change(node):
            if mutation == 'missing_owner':
                return replace(node, source=SourceRef(('other_loop',)))
            if mutation == 'duplicate_owner':
                return replace(node, source=SourceRef(('wrapper',)), kind='sequence',
                               children=(('first', node), ('second', node)))
            return replace(node, children=node.children + node.children)
        index = with_root(index, rewrite(root_of(index), owner.source, change))
    else:
        def change(node):
            changes = {
                'body_gap': {'gaps': ('uninterpreted_container',)},
                'body_status': {'interpretation_status': 'reached_unresolved'},
                'body_kind': {'kind': 'evaluate'},
                'body_products': {'products': (object(),)},
                'body_product_keys': {'product_keys': ((container.event_id, 0),)},
                'body_event_id': {'event_ids': (extra_id,)},
                'body_child_order': {'children': tuple(reversed(node.children))},
            }[mutation]
            return replace(node, **changes)
        index = with_root(index, rewrite(root_of(index), container.source, change))
    with pytest.raises(Refusal) as error:
        compiler_plan_events(index, owner, tuple(events))
    assert error.value.code == 'SYNC_PROTOCOL_UNPROVEN'


@pytest.mark.parametrize('mutation,reason', [
    ('missing_stage', 'missing software_pipeline_stage'),
    ('length', 'arrays do not cover actual statements'),
    ('order', 'order is not a permutation'),
    ('stage', 'stage range disagrees'),
    ('producer', 'asynchronous stage membership is inconsistent'),
    ('group', 'not a direct global-to-shared copy'),
    ('async_stage', 'asynchronous stage membership is inconsistent'),
    ('conditional', 'unbound executable or repeated occurrences'),
])
def test_original_annotation_mutations_reach_their_semantic_check(monkeypatch, mutation, reason):
    import test_protocols
    actual = test_protocols.compiler_plan_variant
    failures = []
    def observed(*args):
        try:
            return actual(*args)
        except Refusal as error:
            failures.append(str(error))
            raise
    monkeypatch.setattr(test_protocols, 'compiler_plan_variant', observed)
    # Reuse the unchanged original mutation and assertion; add the exact
    # observation so an unrelated premature failure cannot satisfy the test.
    test_protocols.test_real_compiler_plan_incomplete_or_ambiguous_is_not_source_order(mutation)
    assert len(failures) == 1 and reason in failures[0], failures
