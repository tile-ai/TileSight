"""Structured TileSight result construction for the public adapter path."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from .errors import ARTIFACT_INVALID, ArtifactValidationError, diagnostic_from_exception
from .models import (
    AnalysisPlanBundle,
    Diagnostic,
    EstimateRecord,
    OrderEnvelopeRecord,
    ProfileOutcome,
    ScheduleWitnessRecord,
)
from .plan_validation import validate_analysis_plan
from .serialization import to_jsonable
from .tilesight_new_api_bridge import lower_analysis_plan


def _positive_finite(value: Any, *, label: str, boundary: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ArtifactValidationError(
            f"{label} must be finite and positive, got {number!r}",
            boundary=boundary,
        )
    return number


def _nonnegative_finite(value: Any, *, label: str, boundary: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ArtifactValidationError(
            f"{label} must be finite and non-negative, got {number!r}",
            boundary=boundary,
        )
    return number


def _witness(value: Any) -> ScheduleWitnessRecord:
    return ScheduleWitnessRecord(
        ii_s=_positive_finite(
            value.ii,
            label="TileSight schedule II",
            boundary="tilesight.schedule",
        ),
        phase_starts_s={
            str(name): float(offset)
            for name, offset in value.phase_starts.items()
        },
        resource_orders={
            str(resource): tuple(str(phase) for phase in phases)
            for resource, phases in value.resource_orders.items()
        },
    )


def _coverage(bundle: AnalysisPlanBundle, cost_oracle: Any) -> dict[str, Any]:
    schedule = bundle.schedule
    schedule_coverage = schedule.coverage if schedule is not None else None
    phases = (
        tuple(
            phase
            for loop in schedule.periodic_loops
            for phase in loop.phases
        )
        + tuple(schedule.standalone_phases)
        if schedule is not None
        else ()
    )
    cost_coverage = None
    coverage_method = getattr(cost_oracle, "coverage", None)
    if callable(coverage_method):
        try:
            cost_coverage = coverage_method(phases)
        except Exception as error:
            cost_coverage = {"status": "context_deferred", "reason": repr(error)}
    return to_jsonable({
        "semantic": bundle.semantic.coverage,
        "schedule": schedule_coverage,
        "cost": cost_coverage,
        "physical_present": bundle.physical is not None,
        "occupancy_present": bundle.occupancy is not None,
    })


def _profile_analysis_bundle_tilesight(
    bundle: AnalysisPlanBundle,
    *,
    arch: Any,
    cost_oracle: Any,
    native_options: Any | None = None,
    search_config: Any | None = None,
    lowered_program: Any | None = None,
) -> tuple[Any | None, ProfileOutcome]:
    """Lower and solve one bundle, returning an honest best/worst envelope.

    No midpoint is produced.  ``physical_attainability_validated`` remains
    false unless a future implementation attaches independent replay evidence;
    static legality and primitive calibration alone are insufficient.
    """

    validation = validate_analysis_plan(bundle)
    common = {
        "coverage": _coverage(bundle, cost_oracle),
        "provenance": {
            "plan_schema": bundle.schema_version,
            "semantic_schema": bundle.semantic.schema_version,
            "structural_hash": bundle.semantic.provenance.structural_hash,
            "target_arch": bundle.semantic.provenance.target_arch,
        },
    }
    if not validation.valid:
        return None, ProfileOutcome(
            status="invalid",
            model_semantics="structure_only",
            physical_attainability_validated=False,
            diagnostics=validation.diagnostics,
            **common,
        )
    if bundle.schedule is None:
        return None, ProfileOutcome(
            status="incomplete",
            model_semantics="structure_only",
            physical_attainability_validated=False,
            diagnostics=validation.diagnostics
            + (
                Diagnostic(
                    "SCHEDULE_PLAN_MISSING",
                    "warning",
                    "semantic graph is available but no scheduling region was selected",
                    category="unsupported",
                    stage="model",
                    boundary="adapter.schedule_select",
                ),
            ),
            **common,
        )
    assumptions = []
    if bundle.physical is None:
        assumptions.append("physical launch falls back to semantic TIR intent")
    if bundle.occupancy is None:
        assumptions.append("resident CTA/SM is delegated to TileSight auto policy")
    try:
        from tilesight.fused_op_pipeline_wave.periodic_schedule import (
            SearchConfig,
            schedule_periodic_dag,
        )
        from tilesight.tilesight_new_api import NativeModelOptions, model_native

        program = (
            lowered_program
            if lowered_program is not None
            else lower_analysis_plan(bundle, cost_oracle)
        )
        config = search_config or SearchConfig(
            strategy="auto",
            fixed_order_solver="difference",
        )
        envelopes = []
        for loop_id in program.loop_ids:
            dag = program.kernel_ir.lower_periodic(
                loop_id,
                oracle=program.cost_oracle,
            )
            envelope = schedule_periodic_dag(dag, config)
            envelopes.append(
                OrderEnvelopeRecord(
                    loop_id=loop_id,
                    optimistic=_witness(envelope.best),
                    pessimistic=_witness(envelope.worst),
                    resource_lower_bound_s=_nonnegative_finite(
                        envelope.lower_bounds.resource_ii,
                        label="TileSight resource lower bound",
                        boundary="tilesight.schedule",
                    ),
                    recurrence_lower_bound_s=_nonnegative_finite(
                        envelope.lower_bounds.recurrence_ii,
                        label="TileSight recurrence lower bound",
                        boundary="tilesight.schedule",
                    ),
                    credit_lower_bound_s=_nonnegative_finite(
                        envelope.lower_bounds.credit_ii,
                        label="TileSight credit lower bound",
                        boundary="tilesight.schedule",
                    ),
                    search_complete=bool(envelope.search_complete),
                    orderings_explored=int(envelope.orderings_explored),
                )
            )
        if native_options is None:
            native_options = NativeModelOptions(
                launch_name=bundle.schedule.launch_name,
                multi_cta_policy="resource_bound",
                resident_ctas_per_sm=(
                    bundle.occupancy.resident_ctas_per_sm
                    if bundle.occupancy is not None
                    else None
                ),
            )
        best_options = replace(native_options, ii_mode="periodic_best")
        worst_options = replace(native_options, ii_mode="periodic_worst")
        best = model_native(
            program.kernel_ir,
            program.region_ir,
            arch,
            best_options,
            oracle=program.cost_oracle,
        )
        worst = model_native(
            program.kernel_ir,
            program.region_ir,
            arch,
            worst_options,
            oracle=program.cost_oracle,
        )
        estimates = (
            EstimateRecord("kernel_body", "model_best", _nonnegative_finite(
                best.kernel_body_s,
                label="TileSight best kernel body",
                boundary="tilesight.model",
            )),
            EstimateRecord("kernel_total", "model_best", _nonnegative_finite(
                best.total_s,
                label="TileSight best kernel total",
                boundary="tilesight.model",
            )),
            EstimateRecord("kernel_body", "model_worst", _nonnegative_finite(
                worst.kernel_body_s,
                label="TileSight worst kernel body",
                boundary="tilesight.model",
            )),
            EstimateRecord("kernel_total", "model_worst", _nonnegative_finite(
                worst.total_s,
                label="TileSight worst kernel total",
                boundary="tilesight.model",
            )),
        )
        fixed = all(
            loop.fixed_resource_orders for loop in bundle.schedule.periodic_loops
        )
        solved_common = {
            **common,
            "coverage": _coverage(bundle, program.cost_oracle),
        }
        return program, ProfileOutcome(
            status="complete",
            model_semantics=(
                "fixed_schedule_estimate"
                if fixed and all(
                    item.optimistic.ii_s == item.pessimistic.ii_s
                    for item in envelopes
                )
                else "model_feasible_order_envelope"
            ),
            physical_attainability_validated=False,
            estimates=estimates,
            order_envelopes=tuple(envelopes),
            assumptions=tuple(assumptions),
            diagnostics=validation.diagnostics,
            **solved_common,
        )
    except Exception as error:
        invalid_artifact = isinstance(error, ArtifactValidationError)
        return None, ProfileOutcome(
            status="incomplete",
            model_semantics="structure_only",
            physical_attainability_validated=False,
            assumptions=tuple(assumptions),
            diagnostics=validation.diagnostics
            + (
                diagnostic_from_exception(
                    error,
                    code=ARTIFACT_INVALID if invalid_artifact else "MODELING_INCOMPLETE",
                    boundary=getattr(error, "boundary", "tilesight.schedule"),
                    severity="error" if invalid_artifact else "warning",
                    message=(
                        "TileSight returned an invalid modeling artifact"
                        if invalid_artifact
                        else "TileSight lowering/modeling could not complete with the available facts"
                    ),
                    category="internal" if invalid_artifact else "unsupported",
                    stage="model",
                ),
            ),
            **common,
        )


def profile_analysis_bundle(
    bundle: AnalysisPlanBundle,
    *,
    arch: Any,
    cost_oracle: Any,
    native_options: Any | None = None,
    search_config: Any | None = None,
    lowered_program: Any | None = None,
    model_backend: str = "tilesight",
    backend_registry: Any | None = None,
) -> tuple[Any | None, ProfileOutcome]:
    """Resolve a model backend without coupling it to workload components."""

    if backend_registry is None:
        from .model_backends import default_model_backend_registry

        backend_registry = default_model_backend_registry()
    backend = backend_registry.resolve(model_backend)
    return backend.evaluate(
        bundle,
        arch=arch,
        cost_oracle=cost_oracle,
        native_options=native_options,
        search_config=search_config,
        lowered_program=lowered_program,
    )
