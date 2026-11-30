"""Operand-based cost calibration preserves semantic counts and fallback."""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from conftest import needs_tilesight
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
    ScalarComputeSpec, PrimitiveOperation)
from tilesight_for_tilelang.semantics.program_binding.integer_cost import issue_cost, POLICY


def scalar(divisor=3, opcode='div'):
    return ScalarComputeSpec(opcode, 'cuda', 'int32', 'int32', 'int32', 4096., 0., 1.,
                             constant_divisor=divisor, nonnegative_dividend=True)


def h200():
    return type('H200_SXM', (), {})()


@pytest.mark.parametrize('divisor,division,remainder', [
    (2, 2, 2), (64, 2, 2), (3, 4, 6), (9, 4, 6), (27, 6, 8),
    # Independently measured controls, outside the original convolution set.
    (5, 4, 6), (7, 6, 8), (11, 4, 6), (13, 4, 6), (17, 4, 6), (31, 6, 8), (127, 6, 8)])
def test_independent_divisor_classes(divisor, division, remainder):
    assert issue_cost(scalar(divisor), h200()) == (division, POLICY)
    assert issue_cost(scalar(divisor, 'mod'), h200()) == (remainder, POLICY)


@pytest.mark.parametrize('change', [dict(nonnegative_dividend=False), dict(constant_divisor=None),
    dict(constant_divisor=-3), dict(constant_divisor=0), dict(constant_divisor=1),
    dict(compute_dtype='int64'), dict(op_class='add'), dict(engine='sfu')])
def test_inapplicable_facts_retain_original_cost(change):
    assert issue_cost(replace(scalar(), **change), h200()) == (1., None)


def test_other_architecture_keeps_existing_policy():
    assert issue_cost(scalar(), type('H100_SXM', (), {})()) == (1., None)
    assert issue_cost(scalar(), None) == (1., None)


@needs_tilesight
def test_emission_records_assumption_without_changing_count_or_source():
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    source = scalar(27)
    table = NS(operations=(PrimitiveOperation('a', 'source', 'actor', source),))
    result = emit_operations(table, load().sight, NS(), arch=h200())
    work = result.operations['a'].spec.work_items[0]
    assert work.count == source.count == 4096
    assert work.issue_equivalent_flops_per_op == 6
    assert source.issue_units == 1
    assert result.assumptions == (('a', POLICY),)


def test_optional_operand_facts_roundtrip():
    from dataclasses import asdict
    import json
    source = scalar(7)
    assert ScalarComputeSpec(**json.loads(json.dumps(asdict(source)))) == source


def packed_max():
    return ScalarComputeSpec('max', 'cuda', 'uint32', 'uint32', 'uint32',
                             4096., 0., 1., instruction_form='unsigned_max_16x2')


@pytest.mark.parametrize('change', [dict(instruction_form=None), dict(op_class='gt'),
    dict(compute_dtype='float16'), dict(input_dtype='float16'),
    dict(result_dtype='float16'), dict(engine='sfu')])
def test_packed_max_policy_never_halves_unrelated_work(change):
    assert issue_cost(replace(packed_max(), **change), h200()) == (1., None)


@needs_tilesight
def test_packed_max_emission_preserves_lane_work_and_roundtrips():
    from dataclasses import asdict
    import json
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    from tilesight_for_tilelang.semantics.program_binding.integer_cost import PACKED_MAX_POLICY
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import _primitive
    source = _primitive(json.loads(json.dumps(asdict(packed_max()))))
    assert source == packed_max()
    assert issue_cost(source, None) == (1., None)
    assert issue_cost(source, type('H100_SXM', (), {})()) == (1., None)
    table = NS(operations=(PrimitiveOperation('a', 'source', 'actor', source),))
    result = emit_operations(table, load().sight, NS(), arch=h200())
    work = result.operations['a'].spec.work_items[0]
    assert work.count == 4096 and work.issue_equivalent_flops_per_op == .5
    assert source.count == 4096 and source.issue_units == 1
    assert result.assumptions == (('a', PACKED_MAX_POLICY),)
