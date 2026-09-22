"""The router runs whole candidates, not mixed or speculative phase results."""

from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest

from tilesight_for_tilelang.contracts.analysis import AnalysisRequest
from tilesight_for_tilelang.contracts.analysis_path import AnalysisPathAttempt
from tilesight_for_tilelang.model.frontend.capture import CaptureError
from tilesight_for_tilelang.model.routing import (
    AnalysisPathError, PreparedAnalysisCandidates, profile_candidates,
)


class Snapshot:
    def __init__(self):
        self.checked = 0

    def verify(self):
        self.checked += 1


@dataclass
class Profile:
    prepared: object
    status: str = "complete"
    code: str | None = None
    reason: str = ""
    path_selection: object = None

    @property
    def source_dag(self):
        return NS(bundle=NS(semantic={"phase": self.prepared.layer}),
                  assessment=NS(bundle_digest="a" * 64))

    @property
    def native(self):
        return NS(status=self.status, reason_code=self.code, reason=self.reason,
                  assumptions=(), payload=lambda: {"latency": 0.01, "path": self.prepared.layer})

    @property
    def selected_latency(self):
        return NS(kernel_body_s=0.01) if self.status == "complete" else None


def candidate(*, failure=None, factory=None):
    snapshot = Snapshot()
    request = AnalysisRequest.from_entry(dict(file=__file__, function="kernel", factory_args={}, analysis_path="auto"))
    middle, high = prepared("middle-ir", snapshot), prepared("high-ir", snapshot)
    return PreparedAnalysisCandidates(request, snapshot, factory or (lambda: high),
                                       middle if failure is None else None, failure)


def prepared(layer, snapshot):
    return NS(layer=layer, source_snapshot=snapshot, parameters={}, buffer_shapes={}, value_analysis={},
              source_dag=NS(bundle=NS(execution_selection=None, device_execution=None)))


def test_successful_middle_never_prepares_high():
    candidates = candidate(factory=lambda: pytest.fail("must not prepare fallback"))
    calls = []
    def profile_one(value):
        calls.append(value.layer)
        return Profile(value)
    result = profile_candidates(candidates, profile_one)
    assert calls == ["middle-ir"]
    assert result.prepared is candidates.middle_prepared
    assert result.path_selection.selected_path == "middle-ir"


def test_native_capability_failure_selects_high_from_same_snapshot():
    candidates = candidate()
    calls = []
    def profile_one(value):
        calls.append(value.layer)
        return Profile(value, "unsupported", "MIDDLE_TRANSFER_PROOF_UNRESOLVED") if value.layer == "middle-ir" else Profile(value)
    result = profile_candidates(candidates, profile_one)
    assert calls == ["middle-ir", "high-ir"]
    assert result.prepared.source_snapshot is candidates.source_snapshot
    assert result.path_selection.selected_path == "high-ir"
    assert result.path_selection.runtime_eligibility == "not_eligible"
    assert candidates.middle_prepared.layer == "middle-ir"  # no in-place rewriting


def test_prepare_failure_skips_middle_cost():
    failure = AnalysisPathAttempt("middle-ir", "unsupported", "prepare", "MIDDLE_MODULE_UNSUPPORTED")
    candidates = candidate(failure=failure)
    calls = []
    def profile_one(value):
        calls.append(value.layer)
        return Profile(value)
    result = profile_candidates(candidates, profile_one)
    assert calls == ["high-ir"]
    assert result.path_selection.attempts[0] == failure


def test_unknown_native_failure_cannot_be_classified_from_message():
    candidates = candidate(factory=lambda: pytest.fail("unknown failure must not fall back"))
    with pytest.raises(AnalysisPathError) as exc:
        profile_candidates(candidates, lambda p: Profile(p, "unsupported", reason="MIDDLE_TRANSFER_PROOF_UNRESOLVED"))
    assert len(exc.value.selection.attempts) == 1
    assert exc.value.selection.attempts[0].reason_code == "UNCLASSIFIED_MODEL_INCOMPLETE"


def test_unknown_exception_does_not_fall_back():
    candidates = candidate(factory=lambda: pytest.fail("internal error must not fall back"))
    def broken(_):
        raise RuntimeError("bad code")
    with pytest.raises(AnalysisPathError) as exc:
        profile_candidates(candidates, broken)
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert exc.value.selection.attempts[0].status == "error"


def test_high_prepare_error_preserves_both_failures():
    def broken():
        raise CaptureError("SOURCE_INPUT_REQUIRED", "provide scalar")
    candidates = candidate(failure=AnalysisPathAttempt("middle-ir", "unsupported", "prepare", "MIDDLE_MODULE_UNSUPPORTED"),
                           factory=broken)
    with pytest.raises(AnalysisPathError) as exc:
        profile_candidates(candidates, lambda _: pytest.fail("prepare failed"))
    assert exc.value.selection.selected_path is None
    assert len(exc.value.selection.attempts) == 2
    assert exc.value.selection.attempts[-1].reason_code == "SOURCE_INPUT_REQUIRED"


def test_high_cannot_substitute_a_new_snapshot():
    candidates = candidate(failure=AnalysisPathAttempt("middle-ir", "unsupported", "prepare", "MIDDLE_MODULE_UNSUPPORTED"),
                           factory=lambda: prepared("high-ir", Snapshot()))
    with pytest.raises(AnalysisPathError, match="same pre-lowering snapshot"):
        profile_candidates(candidates, lambda _: pytest.fail("wrong source must not be costed"))


def test_file_candidate_binding_executes_builder_once(monkeypatch):
    from tilesight_for_tilelang.model import api
    @dataclass
    class Artifact:
        canonical_file: str = __file__
        prim_func_name: str = "kernel"
    candidates = candidate()
    seen = []
    def resolve(_):
        seen.append("build")
        return NS(prim_func=object(), artifact=Artifact(), builder=object(), ir_module=None)
    monkeypatch.setattr(api, "resolve_kernel_entry", resolve)
    monkeypatch.setattr(api, "prepare_source_primfunc", lambda *a, **kw: candidates)
    def bind(value, request, *, entry):
        value.request, value.entry = request, entry
        return value
    monkeypatch.setattr(api, "_bind_prepared_request", bind)
    result = api.prepare_analysis(candidates.request)
    assert result.request is candidates.request
    assert seen == ["build"]
    result.prepare_high()
    assert seen == ["build"]


def test_auto_copies_pending_input_and_compile_options_before_middle(monkeypatch):
    from tilesight_for_tilelang.model import api
    from tilesight_for_tilelang.model.frontend import source_snapshot
    snapshot = Snapshot()
    snapshot.source_prim_func = object()
    monkeypatch.setattr(source_snapshot, 'snapshot_source_ir', lambda *a, **k: snapshot)
    monkeypatch.setattr(api, '_bind_prepared_request', lambda prepared, request: prepared)
    given = {'lengths': {'shape': [1], 'values': [3]}}
    params, specialization, passes = {'shape': [8]}, {'schedule': [2]}, {'cfg': [1]}
    flags = ['--flag-a']
    seen = []
    def middle(*a, **kw):
        assert kw['input_values']['lengths']['values'] == [3]
        # An attempt also must not be able to rewrite the fallback's inputs.
        kw['input_values']['lengths']['values'][0] = 7
        kw['pass_configs']['cfg'][0] = 7
        raise CaptureError('MIDDLE_MODULE_UNSUPPORTED', 'capability gap')
    def high(*a, **kw):
        seen.append(kw)
        return prepared('high-ir', snapshot)
    monkeypatch.setattr(api, 'prepare_source_primfunc', middle)
    monkeypatch.setattr(api, '_prepare_high_source_primfunc', high)
    pending = api._prepare_auto_source_primfunc(object(), kernel_id='test',
        model_parameters=params, specialization=specialization, input_values=given,
        pass_configs=passes, compile_flags=flags, opt_level=3)
    given['lengths']['values'][0] = 9
    params['shape'][0] = 16
    specialization['schedule'][0] = 4
    passes['cfg'][0] = 9
    flags.append('--other')
    pending.prepare_high()
    assert seen[0]['input_values']['lengths']['values'] == [3]
    assert seen[0]['model_parameters'] == {'shape': [8]}
    assert seen[0]['specialization'] == {'schedule': [2]}
    assert seen[0]['pass_configs'] == {'cfg': [1]}
    assert seen[0]['compile_flags'] == ['--flag-a']
    assert pending.request.payload()['input_values']['lengths']['values'] == [3]


def test_auto_live_arguments_are_rejected_before_snapshot(monkeypatch):
    from tilesight_for_tilelang.model import api
    from tilesight_for_tilelang.model.frontend import source_snapshot
    monkeypatch.setattr(source_snapshot, 'snapshot_source_ir', lambda *a, **k: pytest.fail('unexpected snapshot'))
    with pytest.raises(ValueError, match='explicit JSON'):
        api._prepare_auto_source_primfunc(object(), runtime_arguments=(object(),))


@pytest.mark.parametrize('value', [[], 0, '', [['n', 3]]])
def test_auto_does_not_coerce_invalid_input_values_into_mapping(value, monkeypatch):
    from tilesight_for_tilelang.model import api
    from tilesight_for_tilelang.model.values.resolver import SourceValueError
    from tilesight_for_tilelang.model.frontend import source_snapshot
    monkeypatch.setattr(source_snapshot, 'snapshot_source_ir', lambda *a, **k: pytest.fail('unexpected snapshot'))
    with pytest.raises(SourceValueError) as error:
        api._prepare_auto_source_primfunc(object(), input_values=value)
    assert error.value.code == 'SOURCE_INPUT_INVALID'
