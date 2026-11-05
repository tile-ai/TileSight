"""Workload lineage is invisible to P2-output and P3."""
import ast
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import needs_tilelang


ROOT = Path(__file__).parents[1] / 'src' / 'tilesight_for_tilelang' / 'semantics' / 'scheduling_plan'


def _frozen_modules():
    result = [ROOT / 'pipeline_analysis.py']
    result.extend(path for path in ROOT.glob('pipeline_*.py')
                  if path.name not in ('pipeline_reporting.py',))
    result.extend((ROOT / 'pipeline_output').glob('*.py'))
    result.append(ROOT / 'composition' / 'reduction.py')
    result.extend((ROOT / 'composition' / 'chains').glob('*.py'))
    result.extend((ROOT / 'composition' / 'assembly').glob('*.py'))
    return tuple(dict.fromkeys(result))


def test_p2_and_p3_do_not_import_or_read_workload_lineage():
    forbidden_names = {'OperationProjection', 'InstanceWorkProjection'}
    forbidden_attributes = {'operation_projections', 'instance_work_projections', 'work_scope_ref'}
    findings = []
    for path in _frozen_modules():
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                module = getattr(node, 'module', '') or ''
                names = {alias.name for alias in node.names}
                if 'instance_projection' in module or names & forbidden_names:
                    findings.append((path.name, node.lineno, 'forbidden_import'))
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attributes:
                findings.append((path.name, node.lineno, node.attr))
            if isinstance(node, ast.Name) and node.id in forbidden_names:
                findings.append((path.name, node.lineno, node.id))
    assert not findings


def test_frozen_contracts_have_no_detached_projection_field():
    from dataclasses import fields
    from tilesight_for_tilelang.semantics.scheduling_plan.contracts import (
        ExecutionStructure, OperationInstance)
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_output.contracts import PipelineOutput
    assert 'instance_work_projections' not in {field.name for field in fields(ExecutionStructure)}
    assert 'workload_ref' not in {field.name for field in fields(OperationInstance)}
    assert 'instance_work_projections' not in {field.name for field in fields(PipelineOutput)}


def test_operand_projection_reads_current_placement_but_keeps_workload_identity(monkeypatch):
    from tilesight_for_tilelang.semantics.operand_projection import project_operands
    from tilesight_for_tilelang.semantics import scoped_context
    monkeypatch.setattr(scoped_context, 'restore_expressions', lambda _: SimpleNamespace())
    site = SimpleNamespace(accesses=(), expression=SimpleNamespace(dtype='float32'))
    source = SimpleNamespace(operation_id='placement:after-selection', site=site,
                             context=SimpleNamespace(context=SimpleNamespace(expressions=())),
                             issuer=SimpleNamespace(issuer_ref='actor:test'))
    execution = SimpleNamespace(operations=(source,))
    instance = SimpleNamespace(instance_id='instance:0', source_id='workload:original',
                               current_operation_id='placement:after-selection', bindings=())
    assert project_operands(execution, (instance,))[0].source_id == 'workload:original'


@needs_tilelang
def test_unknown_logical_element_predicate_never_becomes_an_exact_full_domain():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.contracts import SourceRef
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.scoped_context import snapshot_expressions
    from tilesight_for_tilelang.semantics.workload.instance_projection import (
        _selected_logical_count)
    t = tvm.tirx
    i = t.Var('i', 'int32')
    unknown = t.Var('unknown', 'int32')
    axis = SimpleNamespace(execution='parallel_element', variable=i,
                           numeric_minimum=0, numeric_extent=8,
                           source=SourceRef(('loop',)), physical_tag=None,
                           extent=SimpleNamespace(value=t.IntImm('int32', 8)))
    predicate = SimpleNamespace(value=None, original=i < unknown)
    node = SimpleNamespace(context=SimpleNamespace(
        axes=(axis,), predicates=(predicate,),
        expressions=snapshot_expressions(ExpressionContext({})), empty=False))
    assert _selected_logical_count(node, ()) == (
        None, 'unresolved', ('logical_element_predicate_unresolved',))


class _Poison:
    def _fail(self, *args, **kwargs):
        raise AssertionError('P2/P3 observed detached workload lineage')
    __iter__ = __len__ = __bool__ = __repr__ = __eq__ = __getitem__ = _fail

    def __getattr__(self, name):
        return self._fail()


def _snapshots(p1):
    from tilesight_for_tilelang.semantics.scheduling_plan import (
        analyze_pipeline_scopes, pipeline_analysis_report)
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_output import (
        assemble_pipeline_output, pipeline_output_report)
    from tilesight_for_tilelang.semantics.scheduling_plan.composition import (
        reduce_regions, reduction_report)
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.chains import (
        analyze_chains, chain_analysis_report)
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.assembly import (
        assemble_chains, composition_report)
    p2 = analyze_pipeline_scopes(p1)
    output = assemble_pipeline_output(p2)
    a = reduce_regions(output)
    b = analyze_chains(a)
    c = assemble_chains(a, b)
    reports = (pipeline_analysis_report(p2), pipeline_output_report(output),
               reduction_report(a), chain_analysis_report(b), composition_report(c))
    return tuple(json.dumps(report, sort_keys=True, default=str) for report in reports)


@needs_tilelang
def test_ordinary_p2_and_p3_ignore_poisoned_workload_lineage():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    t = tvm.tirx
    k = t.Var('k', 'int32')
    shared = t.decl_buffer((1,), 'float32', scope='shared')
    p1 = normalize_execution_structure(select_branches(analyze_structure(
        t.For(k, 0, 4, t.ForKind.SERIAL,
              t.BufferStore(shared, shared[0] + 1, [0])))))
    expected = _snapshots(p1)
    poisoned = replace(p1, selected=replace(p1.selected, operation_projections=_Poison()))
    assert _snapshots(poisoned) == expected


@needs_tilelang
def test_ws_p2_and_p3_ignore_poisoned_workload_lineage():
    from test_execution_structure import run
    from test_ws_structure import fixture
    p1, _ = run(fixture())
    expected = _snapshots(p1)
    poisoned = replace(p1, selected=replace(p1.selected, operation_projections=_Poison()))
    assert _snapshots(poisoned) == expected
