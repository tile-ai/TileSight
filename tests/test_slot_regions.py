"""Slot facts preserve physical storage and never create schedule dependencies."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import AccessDescription
from tilesight_for_tilelang.semantics.scheduling_plan.slot_regions import inspect_slot_access, identify_slot_regions


def native():
    from tilelang import tvm
    return tvm, tvm.tirx


def access(buffer, offsets, extents=None, **kwargs):
    return AccessDescription('destination', 'write', 'tile_region', buffer,
                             'storage:0', 'view:0', tuple(offsets),
                             tuple(extents or [1] * len(offsets)),
                             strides=tuple(buffer.strides), element_offset=buffer.elem_offset,
                             **kwargs)


@needs_tilelang
def test_direct_ring_preserves_raw_access_and_byte_regions():
    _, t = native(); k = t.Var('k', 'int32')
    a = t.decl_buffer((3, 8), 'float32', scope='shared')
    raw = access(a, [k % 3, 0], [1, 8])
    result = inspect_slot_access(raw, k)
    assert result.status == 'identified' and result.period == 3 and result.slot_count == 3
    assert result.access is raw
    assert [(int(r.byte_start), int(r.byte_end)) for r in result.residues] == [(0, 32), (32, 64), (64, 96)]


@needs_tilelang
def test_affine_modulo_counts_distinct_regions_not_modulus():
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((4,), 'float32', scope='shared')
    result = inspect_slot_access(access(a, [(2 * k) % 4]), k)
    assert result.status == 'identified' and result.slot_count == 2
    assert {int(r.byte_start) for r in result.residues} == {0, 8}


@needs_tilelang
def test_moving_region_is_not_cyclic_even_with_modulo_component():
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((1024,), 'float32', scope='shared')
    assert inspect_slot_access(access(a, [k]), k) is None
    result = inspect_slot_access(access(a, [k * 4 + k % 2]), k)
    assert result.status == 'noncyclic' and result.reason == 'region_does_not_repeat'


@needs_tilelang
def test_explicit_stride_and_alias_offset_use_physical_address():
    _, t = native(); k = t.Var('k', 'int32')
    a = t.decl_buffer((3, 4), 'float16', strides=[16, 1], elem_offset=7, scope='shared')
    result = inspect_slot_access(access(a, [k % 3, 0], [1, 4]), k)
    assert result.status == 'identified'
    assert [int(r.byte_start) for r in result.residues] == [14, 46, 78]
    alias = t.decl_buffer((3, 4), 'float16', data=a.data, strides=[16, 1], elem_offset=23)
    other = inspect_slot_access(replace(access(alias, [k % 3, 0], [1, 4]), view_ref='view:1'), k)
    assert other.storage_ref == result.storage_ref and other.view_ref != result.view_ref
    assert int(other.residues[0].byte_start) == int(result.residues[1].byte_start)


@needs_tilelang
def test_equal_physical_regions_merge_and_overlapping_regions_are_not_slots():
    _, t = native(); k = t.Var('k', 'int32')
    alias = t.decl_buffer((3, 4), 'float32', strides=[0, 1], scope='shared')
    result = inspect_slot_access(access(alias, [k % 3, 0], [1, 4]), k)
    assert result.status == 'single_region' and result.slot_count == 1
    overlap = t.decl_buffer((3, 4), 'float32', strides=[2, 1], scope='shared')
    result = inspect_slot_access(access(overlap, [k % 3, 0], [1, 4]), k)
    assert result.status == 'unresolved' and result.reason == 'distinct_regions_not_proven_disjoint'


@needs_tilelang
def test_period_limit_does_not_truncate_or_claim_slots():
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((257,), 'float32', scope='shared')
    result = inspect_slot_access(access(a, [k % 257]), k)
    assert result.status == 'unresolved' and result.period == 257 and result.slot_count is None
    assert result.reason == 'period_enumeration_limit'


@needs_tilelang
def test_pipeline_occurrence_filters_sibling_operations_and_retains_identity():
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((2,), 'float32', scope='shared')
    raw = access(a, [k % 2])
    pipeline = SimpleNamespace(occurrence=(0,), loop=SimpleNamespace(variable=k), source=SimpleNamespace(node_id='loop0'))
    def op(identity, occurrence, disposition='retained'):
        return SimpleNamespace(operation_id=identity, disposition=disposition,
                               site=SimpleNamespace(occurrence=occurrence, accesses=(raw,)))
    facts = identify_slot_regions(pipeline, [op('a', (0, 1)), op('b', (1, 1)), op('c', (0, 2), 'inactive')])
    assert len(facts) == 1 and facts[0].operation_id == 'a' and facts[0].pipeline_source == 'loop0'


@needs_tilelang
def test_symbolic_inner_coordinate_does_not_claim_union_disjointness():
    _, t = native(); k, j = t.Var('k', 'int32'), t.Var('j', 'int32')
    a = t.decl_buffer((3, 8), 'float32', scope='shared')
    result = inspect_slot_access(access(a, [k % 3, j]), k)
    assert result.status == 'unresolved' and result.slot_count is None
    assert result.reason == 'region_requires_other_coordinate_domain'
    assert result.access.offsets[1].same_as(j)
