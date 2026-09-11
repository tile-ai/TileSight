"""Bind source-level compute Work to TileSight's official H200 capabilities."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, Literal

from ...lowering.contracts import InterpretedWork, LogicalWorkSpec
from ...lowering.transfer_contracts import copy_conversion
from ...source_dag import SourceDAG
from ...source_work import (
    SourceWorkPhase,
    SourceWorkProjection,
    project_source_work,
)
from .capabilities import LoadedTileSight, load_official_tilesight

OperationCostStatus = Literal["complete", "not_applicable", "unsupported"]
OPERATION_COST_SCHEMA_VERSION = "tilesight-h200-operation-cost/v2"


@dataclass(frozen=True)
class DTypeNormalizationEvidence:
    """One explicit source dtype to TileSight dtype projection."""

    source_dtype: str
    target_dtype: str
    role: str
    normalization: Literal["lexical_alias", "issue_equivalent_projection"]
    confidence: Literal["high", "low"]
    reason: str


@dataclass(frozen=True)
class ThroughputBindingEvidence:
    """Auditable projection of one official ``WorkThroughputBinding``."""

    semantic_operation_id: str
    official_op_id: str
    official_family: str
    work_index: int
    op_class: str
    engine: str
    dtype: str
    count: float
    semantic_flops: float
    issue_equivalent_flops: float
    capacity_per_s: float
    capacity_unit: str
    capacity_source: str
    fallback: str
    whole_device_service_s: float
    per_sm_scale: float
    per_sm_service_s: float
    provenance: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class ResourceServiceEvidence:
    resource: str
    service_time_s: float
    offset_s: float = 0.0


@dataclass(frozen=True)
class OperationProjectionEvidence:
    """One semantic operation and the exact official work it became."""

    semantic_operation_id: str
    source_work_kind: str
    source_flops: float
    source_bytes: float
    source_attrs: tuple[tuple[str, Any], ...]
    status: OperationCostStatus
    official_op_id: str | None = None
    official_family: str | None = None
    bindings: tuple[ThroughputBindingEvidence, ...] = ()
    dtype_normalizations: tuple[DTypeNormalizationEvidence, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class PhaseOperationTimingEvidence:
    """Serializable evidence exactly matching one submitted TileSight Timing."""

    phase_id: str
    semantic_operation_ids: tuple[str, ...]
    status: OperationCostStatus
    operations: tuple[OperationProjectionEvidence, ...]
    resources: tuple[ResourceServiceEvidence, ...] = ()
    latency_s: float | None = None
    completion_semantics: str | None = None
    official_callable: str | None = None
    confidence: Literal["high", "low", "not_applicable"] = "not_applicable"
    reason: str | None = None


@dataclass(frozen=True)
class TileSightOperationCostProjection:
    """Compute-only Phase Timing plus a deterministic audit payload."""

    upstream_revision: str
    architecture: str
    phases: tuple[PhaseOperationTimingEvidence, ...]
    _timings: tuple[tuple[str, Any], ...] = field(repr=False, compare=False)

    def timing_for(self, phase_id: str) -> Any | None:
        return next(
            (timing for item_id, timing in self._timings if item_id == phase_id),
            None,
        )

    def payload(self) -> dict[str, Any]:
        return {
            "schema_version": OPERATION_COST_SCHEMA_VERSION,
            "upstream_revision": self.upstream_revision,
            "architecture": self.architecture,
            "phases": [asdict(item) for item in self.phases],
        }

    def digest(self) -> str:
        encoded = json.dumps(
            self.payload(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def _attrs(work: LogicalWorkSpec) -> dict[str, Any]:
    return dict(work.attrs)


def _official_id(operation_id: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", ".", operation_id).strip(".")
    return f"tilelang.{token}"


class _DTypeProjector:
    """Canonicalize only through auditable, centrally defined projections."""

    _LEXICAL_ALIASES: ClassVar[dict[str, str]] = {
        "float8_e4m3fn": "fp8_e4m3",
        "float8_e4m3fnuz": "fp8_e4m3",
        "float8_e5m2": "fp8_e5m2",
        "float8_e5m2fnuz": "fp8_e5m2",
    }
    _ISSUE_EQUIVALENT: ClassVar[dict[str, str]] = {
        "int8": "int32",
        "uint8": "int32",
        "int16": "int32",
        "uint16": "int32",
        "uint32": "int32",
        "int64": "int32",
        "uint64": "int32",
    }

    def __init__(self) -> None:
        self._evidence: list[DTypeNormalizationEvidence] = []

    def canonical(
        self, value: str, *, role: str, allow_issue_equivalent: bool = True
    ) -> str:
        if value in self._LEXICAL_ALIASES:
            target = self._LEXICAL_ALIASES[value]
            self._record(
                DTypeNormalizationEvidence(
                    value,
                    target,
                    role,
                    "lexical_alias",
                    "high",
                    "TileLang and TileSight spell the same FP8 storage type differently",
                )
            )
            return target
        if allow_issue_equivalent and value in self._ISSUE_EQUIVALENT:
            target = self._ISSUE_EQUIVALENT[value]
            self._record(
                DTypeNormalizationEvidence(
                    value,
                    target,
                    role,
                    "issue_equivalent_projection",
                    "low",
                    "TileSight has no scalar capacity for this integer width; use its ideal int32 issue class",
                )
            )
            return target
        return value

    def _record(self, item: DTypeNormalizationEvidence) -> None:
        if item not in self._evidence:
            self._evidence.append(item)

    @property
    def evidence(self) -> tuple[DTypeNormalizationEvidence, ...]:
        return tuple(self._evidence)


def _source_evidence(
    item: InterpretedWork,
    *,
    status: OperationCostStatus,
    official_op_id: str | None = None,
    official_family: str | None = None,
    bindings: tuple[ThroughputBindingEvidence, ...] = (),
    dtype_normalizations: tuple[DTypeNormalizationEvidence, ...] = (),
    reason: str | None = None,
) -> OperationProjectionEvidence:
    work = item.work
    return OperationProjectionEvidence(
        semantic_operation_id=item.operation_id,
        source_work_kind="unknown" if work is None else work.kind,
        source_flops=0.0 if work is None else float(work.flops),
        source_bytes=0.0 if work is None else float(work.bytes),
        source_attrs=() if work is None else work.attrs,
        status=status,
        official_op_id=official_op_id,
        official_family=official_family,
        bindings=bindings,
        dtype_normalizations=dtype_normalizations,
        reason=reason,
    )


def _project_official_op(
    item: InterpretedWork,
    loaded: LoadedTileSight,
    dtypes: _DTypeProjector,
) -> Any | None:
    """Return an official semantic op, or None for compute-free Work."""

    if item.compute.status != "complete" or item.work is None:
        raise ValueError(
            f"semantic operation {item.operation_id} has incomplete compute Work"
        )
    work = item.work
    attrs = _attrs(work)
    registry = loaded.modules["tilesight.tilesight_new_api.ops.registry"]
    schema = loaded.modules["tilesight.tilesight_new_api.ops.schema"]
    op_id = _official_id(item.operation_id)
    if work.kind == "transfer":
        conversion = copy_conversion(attrs)
        if conversion is None or conversion.logical_elements == 0:
            return None
        if attrs.get("tl.work.official_repetitions", 1) != 1:
            raise ValueError("typed-copy conversion already owns execution repetitions")
        source_dtype = dtypes.canonical(
            conversion.source_dtype,
            role="copy.source",
            allow_issue_equivalent=False,
        )
        destination_dtype = dtypes.canonical(
            conversion.destination_dtype,
            role="copy.destination",
            allow_issue_equivalent=False,
        )
        issue_dtype = dtypes.canonical(destination_dtype, role="copy.issue")
        shape = (conversion.logical_elements,)
        return schema.ElementwiseOpSpec(
            op_id=op_id,
            operands=(schema.TensorOperandSpec("in0", shape, source_dtype),),
            result=schema.TensorResultSpec("out", shape, destination_dtype),
            operations=(
                schema.ScalarWorkSpec(
                    op_class="cast",
                    count=float(conversion.logical_elements),
                    engine="cuda",
                    dtype=issue_dtype,
                    semantic_flops_per_op=0.0,
                    issue_equivalent_flops_per_op=1.0,
                    attrs={
                        "semantic_category": "conversion",
                        "capacity_contract": "generic_cuda_cast_proxy",
                    },
                ),
            ),
            compute_dtype=issue_dtype,
            accumulation_dtype=issue_dtype,
            attrs={
                "semantic_operation_id": item.operation_id,
                "capacity_contract": "generic_cuda_cast_proxy",
            },
        )
    if work.kind == "contraction":
        shape = attrs.get("tl.work.shape")
        operand_dtypes = attrs.get("tl.work.operand_dtypes")
        if (
            type(shape) is not tuple
            or len(shape) != 3
            or any(type(value) is not int or value <= 0 for value in shape)
            or type(operand_dtypes) is not tuple
            or len(operand_dtypes) < 3
        ):
            raise ValueError("contraction requires concrete M/N/K and A/B/C dtypes")
        return registry.make_gemm(
            op_id=op_id,
            m=shape[0],
            n=shape[1],
            k=shape[2],
            a_storage_dtype=dtypes.canonical(operand_dtypes[0], role="gemm.a_storage"),
            b_storage_dtype=dtypes.canonical(operand_dtypes[1], role="gemm.b_storage"),
            result_storage_dtype=dtypes.canonical(
                operand_dtypes[-1], role="gemm.result_storage"
            ),
            compute_dtype=dtypes.canonical(operand_dtypes[0], role="gemm.compute"),
            accumulation_dtype=dtypes.canonical(
                operand_dtypes[-1], role="gemm.accumulation"
            ),
            attrs={"semantic_operation_id": item.operation_id},
        )
    if work.kind == "reduction":
        shape = attrs.get("tl.work.domain_shape")
        axis = attrs.get("tl.work.reduction_axis")
        reducer = attrs.get("tl.work.reduction_kind")
        dtype = attrs.get("tl.work.dtype")
        if (
            type(shape) is not tuple
            or not shape
            or any(type(value) is not int or value <= 0 for value in shape)
            or type(axis) is not int
            or axis < 0
            or axis >= len(shape)
            or type(reducer) is not str
            or not reducer
            or type(dtype) is not str
        ):
            raise ValueError(
                "reduction requires a concrete domain, axis, reducer, and dtype"
            )
        output_shape = shape[:axis] + shape[axis + 1 :]
        if not output_shape:
            output_shape = (1,)
        return registry.make_reduce(
            op_id=op_id,
            input_shape=shape,
            output_shape=output_shape,
            reduction_axes=((axis, shape[axis], 1),),
            reducer=reducer,
            input_storage_dtype=dtypes.canonical(dtype, role="reduction.input_storage"),
            result_storage_dtype=dtypes.canonical(
                dtype, role="reduction.result_storage"
            ),
            compute_dtype=dtypes.canonical(dtype, role="reduction.compute"),
            accumulation_dtype=dtypes.canonical(dtype, role="reduction.accumulation"),
            attrs={"semantic_operation_id": item.operation_id},
        )
    if work.kind == "pointwise":
        signature = attrs.get("tl.work.expression_signature")
        elements = attrs.get("tl.work.logical_elements")
        result_dtype = attrs.get("tl.work.dtype")
        if (
            type(signature) is not tuple
            or type(elements) is not int
            or elements <= 0
            or type(result_dtype) is not str
        ):
            raise ValueError(
                "pointwise Work requires a typed expression signature and domain"
            )
        typed_signature_dtypes = tuple(
            entry[2]
            for entry in signature
            if type(entry) is tuple
            and len(entry) == 4
            and type(entry[2]) is str
            and entry[2] != "unknown"
        )
        if result_dtype == "unknown" and typed_signature_dtypes:
            # Some effect-only operations have no result buffer.  Their
            # expression DAG still provides the exact issue dtype.
            result_dtype = typed_signature_dtypes[0]
        operations = []
        for entry in signature:
            if type(entry) is not tuple or len(entry) != 4:
                raise ValueError("pointwise expression signature is malformed")
            category, opcode, dtype, count_per_element = entry
            if category == "assignment":
                continue
            if category == "sfu":
                engine = "sfu"
            elif category in {
                "arithmetic",
                "compare",
                "conversion",
                "select_predicate",
            }:
                engine = "cuda"
            else:
                raise ValueError(f"unsupported pointwise category {category!r}")
            operations.append(
                schema.ScalarWorkSpec(
                    op_class=opcode,
                    count=float(count_per_element * elements),
                    engine=engine,
                    dtype=dtypes.canonical(dtype, role=f"pointwise.{opcode}"),
                    semantic_flops_per_op=1.0,
                    issue_equivalent_flops_per_op=1.0,
                    attrs={"semantic_category": category},
                )
            )
        if not operations:
            return None
        shape = (elements,)
        return schema.ElementwiseOpSpec(
            op_id=op_id,
            operands=(
                schema.TensorOperandSpec(
                    "in0", shape, dtypes.canonical(result_dtype, role="pointwise.input")
                ),
            ),
            result=schema.TensorResultSpec(
                "out", shape, dtypes.canonical(result_dtype, role="pointwise.result")
            ),
            operations=tuple(operations),
            compute_dtype=dtypes.canonical(result_dtype, role="pointwise.compute"),
            accumulation_dtype=dtypes.canonical(
                result_dtype, role="pointwise.accumulation"
            ),
            attrs={"semantic_operation_id": item.operation_id},
        )
    raise ValueError(f"unsupported source Work kind {work.kind!r}")


def _bind_operation(
    item: InterpretedWork,
    loaded: LoadedTileSight,
    arch: Any,
) -> tuple[OperationProjectionEvidence, Any | None]:
    dtypes = _DTypeProjector()
    try:
        official_op = _project_official_op(item, loaded, dtypes)
    except (TypeError, ValueError) as error:
        return _source_evidence(
            item,
            status="unsupported",
            dtype_normalizations=dtypes.evidence,
            reason=str(error),
        ), None
    if official_op is None:
        return _source_evidence(
            item,
            status="not_applicable",
            dtype_normalizations=dtypes.evidence,
            reason="operation has no compute-engine work",
        ), None

    throughput = loaded.modules["tilesight.tilesight_new_api.ops.throughput"]
    fallback_policy = throughput.ThroughputFallbackPolicy(
        dtype_aliases=(
            ("bool", "int32"),
            ("bf16", "fp16"),
            # TileSight exposes FP8 tensor throughput but no scalar FP8 CUDA
            # class.  Scalar FP8 conversion/arithmetic is represented as the
            # documented ideal fp16 issue-equivalent work.  Tensor GEMM keeps
            # its direct FP8 binding because direct capability wins aliases.
            ("fp8_e4m3", "fp16"),
            ("fp8_e5m2", "fp16"),
        ),
        allow_dtype_agnostic_sfu=True,
    )
    official_bindings = throughput.bind_work_throughputs(
        official_op, arch, fallback_policy
    )
    family = official_op.family
    unsupported = [
        binding.resolution.source
        for binding in official_bindings
        if not binding.resolution.supported or binding.service_time_s is None
    ]
    if unsupported:
        return _source_evidence(
            item,
            status="unsupported",
            official_op_id=official_op.op_id,
            official_family=family,
            dtype_normalizations=dtypes.evidence,
            reason="; ".join(dict.fromkeys(unsupported)),
        ), None

    overlap = loaded.modules["tilesight.fused_op_pipeline_wave.overlap_analysis"]
    default_max_util = float(
        inspect.signature(overlap.make_op_group).parameters["max_util"].default
    )
    if not math.isfinite(default_max_util) or default_max_util <= 0.0:
        raise RuntimeError("TileSight make_op_group max_util must be positive")
    per_sm_scale = float(arch.sm_count) / default_max_util
    repetitions = dict(item.work.attrs).get("tl.work.official_repetitions", 1)
    if type(repetitions) is not int or repetitions <= 0:
        raise ValueError("official workload repetitions must be a positive integer")
    conversion_proxy = (
        item.work.kind == "transfer" and copy_conversion(item.work.attrs) is not None
    )
    evidence = tuple(
        ThroughputBindingEvidence(
            semantic_operation_id=item.operation_id,
            official_op_id=official_op.op_id,
            official_family=family,
            work_index=index,
            op_class=binding.work.op_class,
            engine=binding.work.engine.name,
            dtype=binding.work.dtype.name,
            count=binding.work.count * repetitions,
            semantic_flops=binding.work.semantic_flops * repetitions,
            issue_equivalent_flops=binding.work.issue_equivalent_flops * repetitions,
            capacity_per_s=float(binding.resolution.capacity_per_s),
            capacity_unit=binding.resolution.unit,
            capacity_source=binding.resolution.source,
            fallback=binding.resolution.fallback,
            whole_device_service_s=float(binding.service_time_s) * repetitions,
            per_sm_scale=per_sm_scale,
            per_sm_service_s=float(binding.service_time_s) * per_sm_scale * repetitions,
            provenance=tuple(binding.resolution.provenance)
            + (
                (
                    ("work_repetitions", repetitions),
                    (
                        "single_workload_whole_device_service_s",
                        float(binding.service_time_s),
                    ),
                )
                if repetitions != 1
                else ()
            )
            + (
                (
                    ("capacity_contract", "generic_cuda_cast_proxy"),
                    ("issue_dtype_policy", "destination_dtype"),
                    ("dedicated_conversion_calibration", False),
                )
                if conversion_proxy
                else ()
            ),
        )
        for index, binding in enumerate(official_bindings)
    )
    return (
        _source_evidence(
            item,
            status="complete",
            official_op_id=official_op.op_id,
            official_family=family,
            bindings=evidence,
            dtype_normalizations=dtypes.evidence,
            reason=(
                "generic CUDA throughput proxy; no dedicated dtype-pair cast calibration"
                if conversion_proxy
                else None
            ),
        ),
        official_op,
    )


def _phase_timing(
    phase: SourceWorkPhase,
    loaded: LoadedTileSight,
    arch: Any,
) -> tuple[PhaseOperationTimingEvidence, Any | None]:
    if not phase.operations:
        return (
            PhaseOperationTimingEvidence(
                phase.phase_id,
                phase.operation_ids,
                "not_applicable",
                (),
                confidence="not_applicable",
                reason=("phase contains only control or synchronization bookkeeping"),
            ),
            None,
        )
    projected = tuple(_bind_operation(item, loaded, arch) for item in phase.operations)
    evidence = tuple(item[0] for item in projected)
    if any(item.status == "unsupported" for item in evidence):
        return (
            PhaseOperationTimingEvidence(
                phase.phase_id,
                phase.operation_ids,
                "unsupported",
                evidence,
                reason="at least one semantic operation has no official compute binding",
            ),
            None,
        )
    complete = tuple(item for item in evidence if item.status == "complete")
    if not complete:
        return (
            PhaseOperationTimingEvidence(
                phase.phase_id,
                phase.operation_ids,
                "not_applicable",
                evidence,
                confidence="not_applicable",
                reason="phase contains only transfer or assignment work",
            ),
            None,
        )

    services_by_resource = {"tensor": 0.0, "cuda": 0.0, "sfu": 0.0}
    all_bindings = tuple(
        binding for operation in complete for binding in operation.bindings
    )
    for binding in all_bindings:
        services_by_resource[binding.engine] += binding.per_sm_service_s
    services = tuple(
        ResourceServiceEvidence(resource, service)
        for resource, service in services_by_resource.items()
        if service > 0.0
    )
    ir_module = loaded.modules["tilesight.tilesight_new_api.ir"]
    timing = ir_module.Timing(
        latency=max(item.service_time_s for item in services),
        resources=tuple(
            ir_module.ResourceTiming(item.resource, item.service_time_s, item.offset_s)
            for item in services
        ),
    )
    confidence = (
        "low"
        if any(item.fallback != "none" for item in all_bindings)
        or any(
            dict(item.provenance).get("capacity_contract") == "generic_cuda_cast_proxy"
            for item in all_bindings
        )
        or any(
            normalization.confidence == "low"
            for operation in complete
            for normalization in operation.dtype_normalizations
        )
        else "high"
    )
    if not math.isclose(
        timing.latency,
        max(item.service_time for item in timing.resources),
        rel_tol=1e-12,
        abs_tol=1e-18,
    ):
        raise RuntimeError(
            "TileSight throughput bindings and Timing completion disagree"
        )
    return (
        PhaseOperationTimingEvidence(
            phase_id=phase.phase_id,
            semantic_operation_ids=phase.operation_ids,
            status="complete",
            operations=evidence,
            resources=services,
            latency_s=timing.latency,
            completion_semantics="full_resource_overlap_max",
            official_callable=(
                "tilesight.tilesight_new_api.ops.throughput.bind_work_throughputs"
                " + tilesight.tilesight_new_api.ir.Timing"
            ),
            confidence=confidence,
        ),
        timing,
    )


def bind_source_operation_costs(
    source_dag: SourceDAG,
    *,
    source_root: str | None = None,
    parameter_bindings: dict[str, object] | None = None,
    externally_iterated_axis_ids: tuple[str, ...] = (),
    source_work: SourceWorkProjection | None = None,
    buffer_shape_overrides: dict[str, tuple[int, ...]] | None = None,
    scalar_buffer_values: dict[str, int] | None = None,
    lift_periodic_axes: bool = True,
) -> TileSightOperationCostProjection:
    """Bind every compute-capable source phase using official TileSight only."""

    loaded = load_official_tilesight(source_root)
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    if source_work is None:
        source_work = project_source_work(
            source_dag,
            parameter_bindings=parameter_bindings,
            externally_iterated_axis_ids=externally_iterated_axis_ids,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
            lift_periodic_axes=lift_periodic_axes,
        )
    resolved = tuple(_phase_timing(phase, loaded, arch) for phase in source_work.phases)
    return TileSightOperationCostProjection(
        upstream_revision=loaded.revision,
        architecture="H200_SXM.microbench",
        phases=tuple(item[0] for item in resolved),
        _timings=tuple(
            (phase.phase_id, timing)
            for phase, (_evidence, timing) in zip(
                source_work.phases, resolved, strict=True
            )
            if timing is not None
        ),
    )


__all__ = [
    "OPERATION_COST_SCHEMA_VERSION",
    "DTypeNormalizationEvidence",
    "OperationProjectionEvidence",
    "PhaseOperationTimingEvidence",
    "ResourceServiceEvidence",
    "ThroughputBindingEvidence",
    "TileSightOperationCostProjection",
    "bind_source_operation_costs",
]
