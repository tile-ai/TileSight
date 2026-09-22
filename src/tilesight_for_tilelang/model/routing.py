"""Whole-model path selection; never mix graphs or use error message heuristics."""

from dataclasses import dataclass, replace
from math import isfinite
from time import perf_counter
from typing import Any, Callable

from tilesight_for_tilelang.contracts.analysis import AnalysisRequest
from tilesight_for_tilelang.contracts.analysis_path import AnalysisPathAttempt, AnalysisPathSelection
from tilesight_for_tilelang.contracts.codec.json import content_digest


@dataclass(frozen=True)
class PreparedAnalysisCandidates:
    """Pending auto selection over one captured source, not a final manifest."""

    request: AnalysisRequest
    source_snapshot: Any
    prepare_high: Callable[[], Any]
    middle_prepared: Any = None
    middle_failure: AnalysisPathAttempt | None = None

    def __post_init__(self):
        if self.request.analysis_path != "auto":
            raise ValueError("candidate container requires an auto request")
        if (self.middle_prepared is None) == (self.middle_failure is None):
            raise ValueError("candidate requires either prepared middle or its failure")
        if self.middle_failure is not None and not self.middle_failure.permits_fallback:
            raise ValueError("candidate failure does not authorize high IR")
        if not callable(self.prepare_high):
            raise ValueError("candidate requires a lazy high-level preparation")


class AnalysisPathError(ValueError):
    """Terminal selection failure preserving all attempts, without a fake result."""

    code = "ANALYSIS_PATHS_INCOMPLETE"

    def __init__(self, selection):
        self.selection = selection
        super().__init__("; ".join(f"{a.path}: {a.reason_code}: {a.reason}" for a in selection.attempts))


def exception_attempt(path, stage, error, elapsed):
    """Only known typed capture failures may request another analysis path."""
    from .frontend.capture import CaptureError
    from tilesight_for_tilelang.contracts.analysis_path import allows_high_ir_fallback
    code = error.code if isinstance(error, CaptureError) else type(error).__name__
    permitted = isinstance(error, CaptureError) and allows_high_ir_fallback(stage, code)
    return AnalysisPathAttempt(path, "unsupported" if permitted else "error", stage,
                               code, str(error), elapsed)


def profile_attempt(path, profile, elapsed):
    """Use the actual native result; an unclassified unsupported stays closed."""
    selected = profile.selected_latency
    latency = None if selected is None else selected.kernel_body_s
    complete = (profile.status == "complete" and profile.native.status == "complete"
                and type(latency) in (int, float) and isfinite(latency) and latency > 0)
    if complete:
        return AnalysisPathAttempt(path, "complete", "native", wall_seconds=elapsed,
                                   kernel_body_s=latency)
    # Most existing native rejections have only prose. Until their producer
    # adds a reviewed typed code, they must not become silent automatic fallback.
    code = getattr(profile.native, "reason_code", None)
    stage = "semantic" if code == "SEMANTIC_CAPABILITY_UNSUPPORTED" else "native"
    return AnalysisPathAttempt(path, "unsupported", stage,
        code or "UNCLASSIFIED_MODEL_INCOMPLETE", profile.native.reason or profile.status, elapsed)


def _selection(request, attempts, profile=None):
    semantic_digest = analysis_digest = None
    evidence_sources, assumptions = (), ()
    eligibility = "not_eligible"
    if profile is not None:
        from .preparation import _runtime_eligibility
        source, prepared = profile.source_dag, profile.prepared
        semantic_digest = content_digest(source.bundle.semantic)
        # Timing, effective facts, inputs and backend version define the model;
        # attempts, elapsed time and human-readable error messages do not.
        analysis_digest = content_digest({
            "bundle": source.assessment.bundle_digest,
            "quantity": prepared.value_analysis,
            "parameters": prepared.parameters, "buffer_shapes": prepared.buffer_shapes,
            "source_evidence": getattr(source, "source_evidence", None),
            "native": profile.native.payload(),
        })
        evidence_sources = (attempts[-1].path,)
        assumptions = tuple(profile.native.assumptions)
        eligibility = _runtime_eligibility(prepared)["status"]
    return AnalysisPathSelection(request.analysis_path,
        attempts[-1].path if profile is not None else None, tuple(attempts),
        semantic_digest, analysis_digest, evidence_sources, assumptions, eligibility)


def profile_candidates(candidates, profile_one):
    """Try middle once, then optionally high; the builder is never called here."""
    candidates.source_snapshot.verify()
    attempts = []
    if candidates.middle_failure is not None:
        attempts.append(candidates.middle_failure)
    else:
        started = perf_counter()
        try:
            profile = profile_one(candidates.middle_prepared)
        except Exception as error:
            attempts.append(exception_attempt("middle-ir", "native", error, perf_counter() - started))
            raise AnalysisPathError(_selection(candidates.request, attempts)) from error
        attempts.append(profile_attempt("middle-ir", profile, perf_counter() - started))
        if attempts[-1].status == "complete":
            return replace(profile, path_selection=_selection(candidates.request, attempts, profile))
        if not attempts[-1].permits_fallback:
            raise AnalysisPathError(_selection(candidates.request, attempts))
    candidates.source_snapshot.verify()
    started = perf_counter()
    stage = "prepare"
    try:
        prepared = candidates.prepare_high()
        if prepared.source_snapshot is not candidates.source_snapshot:
            raise ValueError("high preparation must use the same pre-lowering snapshot")
        stage = "native"
        profile = profile_one(prepared)
    except Exception as error:
        attempts.append(exception_attempt("high-ir", stage, error, perf_counter() - started))
        raise AnalysisPathError(_selection(candidates.request, attempts)) from error
    attempts.append(profile_attempt("high-ir", profile, perf_counter() - started))
    if attempts[-1].status != "complete":
        raise AnalysisPathError(_selection(candidates.request, attempts))
    return replace(profile, path_selection=_selection(candidates.request, attempts, profile))


def record_explicit_profile(profile, elapsed):
    """Annotate v2 explicit profiles without changing the legacy v1 payload."""
    request = profile.prepared.request
    if "analysis_path" not in request.data:
        return profile
    attempt = profile_attempt(request.analysis_path, profile, elapsed)
    selection = _selection(request, (attempt,), profile if attempt.status == "complete" else None)
    return replace(profile, path_selection=selection)
