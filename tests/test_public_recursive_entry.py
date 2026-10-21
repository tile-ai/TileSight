"""Public entry uses one structural interpreter and preserves local gaps."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest
from conftest import needs_tilesight, needs_tilelang, example_request
from tilesight_for_tilelang import api
from tilesight_for_tilelang.errors import Refusal


@needs_tilesight
@pytest.mark.parametrize('name', ['gemm', 'gqa', 'gelu', 'sum'])
def test_public_four_examples_without_old_visitor(name, monkeypatch, tmp_path):
    from tilesight_for_tilelang.semantics.analyze import _Walker
    from tilesight_for_tilelang.report import write_bundle
    def obsolete(*args, **kwargs):
        pytest.fail('public entry invoked retired structural traversal')
    for method in ('walk', '_stmt', '_for', '_if', '_parallel', '_flatten', '_bind_launch'):
        monkeypatch.setattr(_Walker, method, obsolete, raising=False)
    profile = api.profile_request(example_request(name), residency_override=1)
    assert profile.status == 'complete', profile.refusal
    assert not profile.emitted.operand_bindings.gaps
    assert not profile.progress.interpretations['projection']['gaps']
    payload = profile.payload()
    work = {o['path']: {k: o[k] for k in ('kind', 'count', 'useful_flops', 'executed_bytes', 'traffic')}
            for o in payload['ops']}
    protocol = sorted((r.source.operation, r.source.event, r.target.operation,
                       r.target.event, r.distance) for r in profile.emitted.protocol.relations)
    digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    reference = json.loads((Path(__file__).parent / 'fixtures' / 'public-entry-baseline.json').read_text())[name]
    if name == 'gqa':
        # Keep the frozen baseline immutable. Its alpha count incorrectly
        # merged smp[i]*scale and sm[i]*scale despite distinct physical data.
        # Verify the reviewed correction explicitly, then compare every other
        # field to the historical digest. No protocol/timing tolerance changes.
        emitted = {s.op.op_id: s.op for s in profile.emitted.program.op_sites()}
        for operation in ('ew_alpha_24', 'ew_alpha_1_55'):
            counted = {w.op_class: w.count for w in emitted[operation].spec.operations}
            assert counted == {'exp2': 64, 'fma': 64, 'mul': 64}
            row = work['main/k/' + operation]
            assert row['useful_flops'] == row['count'] * 64 * 4
            # Old mul+sub+exp2 cost three semantic FLOPs per element;
            # correct mul+fma+exp2 costs four, with the same issue count.
            row['useful_flops'] -= row['count'] * 64
    assert digest(work) == reference['work_sha256']
    assert digest(protocol) == reference['protocol_sha256']
    assert profile.estimate.kernel_body_s == pytest.approx(reference['kernel_body_s'], rel=1e-10)
    paths = write_bundle(profile, tmp_path / name)
    assert {'json', 'html', 'perfetto', 'table:ops'} <= paths.keys()
    assert all(path.stat().st_size for path in paths.values())
    assert json.loads(paths['json'].read_text())['status'] == 'complete'
    trace = json.loads(paths['perfetto'].read_text())
    assert trace['adapter_operand_bindings']['observed_dag_edges'] is False
    assert trace['traceEvents']


@needs_tilelang
def test_public_unknown_leaf_preserves_interpreted_root(monkeypatch):
    from tilesight_for_tilelang.semantics.analyze import _Walker
    original, calls = _Walker._evaluate, []
    def unknown(self, *args):
        calls.append(True)
        if len(calls) == 2:
            raise Refusal('TEST_UNKNOWN_TILE', 'uninterpreted tile operands')
        return original(self, *args)
    monkeypatch.setattr(_Walker, '_evaluate', unknown)
    profile = api.profile_request(example_request('sum'))
    assert profile.status == 'partial' and profile.estimate is None and profile.emitted is None
    progress = profile.payload()['analysis_progress']
    assert progress['interruption']['source']
    assert progress['interpretations']['source']['nodes']
    assert any(e['finalized'] for e in progress['collected']['events'])
    assert any(not e['finalized'] for e in progress['collected']['events'])
    assert all('occurrence' in n and 'status' in n for n in progress['interpretations']['source']['nodes'])
    with pytest.raises(ValueError, match='actual Program'):
        api.builder(profile)


@needs_tilelang
def test_public_unprojected_structure_has_report_not_generic_exception(monkeypatch):
    from tilesight_for_tilelang.semantics import recursive_program
    original = recursive_program.lower_program
    def unprojected(*args):
        result = original(*args)
        return replace(result, construction_missing=({'kind': 'structure', 'source': 'stmt:body',
            'reason': 'conditional execution has no target representation'},))
    monkeypatch.setattr(recursive_program, 'lower_program', unprojected)
    profile = api.profile_request(example_request('sum'))
    assert profile.status == 'partial' and profile.estimate is None
    assert profile.refusal is None and profile.program is None
    assert profile.progress.interpretations['projection']['construction_missing']
    assert any('conditional execution' in row['message'] for row in profile.payload()['analysis_progress']['issues'])


@needs_tilesight
def test_public_diagnostic_only_gap_keeps_real_program(monkeypatch):
    from tilesight_for_tilelang.semantics import recursive_program
    original = recursive_program.lower_program
    def diagnosed(*args):
        result = original(*args)
        return replace(result, gaps=result.gaps + ('uninterpreted source metadata',))
    monkeypatch.setattr(recursive_program, 'lower_program', diagnosed)
    profile = api.profile_request(example_request('sum'))
    assert profile.status == 'complete' and profile.estimate is not None
    assert profile.payload()['source_coverage']['source_semantics_complete'] is False
    assert 'uninterpreted source metadata' in profile.payload()['source_coverage']['limitations']


@needs_tilesight
def test_public_unconsumed_effect_qualifies_actual_analysis(monkeypatch):
    from tilesight_for_tilelang.semantics import protocols
    original = protocols.supplement
    def incomplete(*args):
        emitted = original(*args)
        coverage = tuple(replace(c, treatment='uninterpreted') for c in emitted.protocol.coverage)
        return replace(emitted, protocol=replace(emitted.protocol, coverage=coverage))
    monkeypatch.setattr(protocols, 'supplement', incomplete)
    profile = api.profile_request(example_request('gemm'))
    assert profile.status == 'complete' and profile.emitted is not None and profile.estimate is not None
    assert profile.refusal is None
    qualification = profile.payload()['source_coverage']
    assert qualification['source_semantics_complete'] is False
    assert 'recursive_effect_coverage_uninterpreted' in qualification['limitations']
    assert profile.emitted.ordinary is not None and profile.emitted.operand_bindings is not None
    assert profile.progress.target['attribution']['protocol']['effects']


@needs_tilesight
def test_public_compiler_ws_scope_uses_recursive_body_roles(monkeypatch):
    from tilesight_for_tilelang.semantics.analyze import _Walker
    def obsolete(*args, **kwargs):
        pytest.fail('compiler WS scope invoked retired structural traversal')
    monkeypatch.setattr(_Walker, 'walk', obsolete)
    monkeypatch.setattr(_Walker, '_attr', obsolete)
    profile=api.profile_request(example_request('gemm_pipelined'),residency_override=1)
    assert profile.status=='complete', profile.refusal
    assert profile.program.actors
    assert profile.estimate.kernel_body_s > 0
    assert profile.emitted.protocol.barrier_projection.status=='not_selected'
    assert all(c.treatment!='uninterpreted' for c in profile.emitted.protocol.coverage)
    assert profile.program.barrier_declarations
    metadata=profile.progress.interpretations['projection']['metadata']
    marker=[m for m in metadata if m['name']=='kWarpSpecializationScope']
    assert len(marker)==1
    assert marker[0]['basis']=='roles_from_body_thread_domains'
    assert marker[0]['source']


@pytest.mark.parametrize('fault', ['missing','duplicate','uninterpreted','unresolved','selected_gap','none'])
def test_effect_coverage_is_a_report_not_an_admission_check(fault):
    from types import SimpleNamespace as NS
    from tilesight_for_tilelang.semantics.recursive_program import effect_coverage_gaps
    coverage=(NS(event_id=7,effect_index=0,treatment='represented_by_official_inference'),)
    projection=NS(status='not_selected',gaps=())
    if fault=='missing': coverage=()
    if fault=='duplicate': coverage=coverage*2
    if fault=='uninterpreted': coverage[0].treatment='uninterpreted'
    if fault=='unresolved': projection.status='unresolved'
    if fault=='selected_gap': projection=NS(status='recursive_consumed',gaps=('missing relation',))
    gaps=effect_coverage_gaps(((7,0),),NS(coverage=coverage,barrier_projection=projection))
    assert bool(gaps)==(fault!='none')
