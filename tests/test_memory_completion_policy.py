from types import SimpleNamespace as S
from dataclasses import replace
import pytest
from conftest import needs_tilesight
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import TransferSpec, PrimitiveOperation
from tilesight_for_tilelang.semantics.program_binding.memory_cost import completion_extra, TMA_POLICY
from tilesight_for_tilelang.semantics.program_binding.memory_cost import ASYNC_POLICY


def arch():
    return type('H200_SXM', (), {})()


def test_completion_policy_is_not_a_service_or_work_multiplier():
    p = TransferSpec('load', 'global', 'smem', 'tma', bytes=8192.)
    assert completion_extra(p, arch()) == (350e-9, TMA_POLICY)
    assert p.bytes == 8192.
    assert completion_extra(p, type('H100_SXM', (), {})()) == (None, None)
    assert completion_extra(replace(p, engine='cuda'), arch()) == (None, None)
    assert completion_extra(replace(p, src_storage='smem', dst_storage='global'), arch()) == (None, None)


def test_cp_async_completion_requires_compiler_fact_and_h200():
    p = TransferSpec('load', 'global', 'register', 'ldst', bytes=4096.)
    assert completion_extra(p, arch()) == (None, None)
    tagged = replace(p, memory_completion_class='cp_async')
    assert completion_extra(tagged, arch()) == (235e-9, ASYNC_POLICY)
    assert completion_extra(tagged, type('H100_SXM', (), {})()) == (None, None)
    assert tagged.bytes == p.bytes and tagged.engine == p.engine


@needs_tilesight
def test_public_emission_sets_only_completion_extra_and_records_policy():
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    p = TransferSpec('load', 'global', 'smem', 'tma', bytes=8192.)
    table = S(operations=(PrimitiveOperation('read', 'source', 'producer', p),))
    result = emit_operations(table, load().sight, S(), arch=arch())
    op = result.operations['read']
    assert op.bytes == 8192. and op.engine == 'tma' and op.timing is None
    assert op.latency_extra_s == 350e-9
    assert result.assumptions == (('read', TMA_POLICY),)
