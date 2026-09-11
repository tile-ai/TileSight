"""Versioned, package-private TileOps kernel-entry provider.

The provider resolves one already-selected TileOps ``Kernel`` instance.  It
does not dispatch an Op, execute ``forward()``, or search combinations of JIT
kwargs.  Every accepted kwarg is projected once from the builder signature and
the frozen TileOps config aliases for this provider version.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Literal

from ..models import Diagnostic

SUPPORTED_TILEOPS_REVISION = "95ba6cae78856ec2f610535fde3d44df198d39e8"
TILEOPS_REVISION_V2 = "7435f7411ec797075a9f08c3b6d08f41feb01071"
PROVIDER_ID = "tilesight_for_tilelang.tileops.entry"
PROVIDER_VERSION = "1.0"
IDENTITY_SCHEMA = "tileops.concrete_kernel_specialization.v1"
_BOUNDARY = "tileops.entry_provider.v1"

# This is the sole class-name-aware boundary in the adapter.  Each row is tied
# to the exact provider revision above and describes why no TIR object exists on
# the selected instance before ``forward``.  It affects entry disposition only;
# semantic/schedule/work/cost code never consumes these names.
_UNMATERIALIZED_ENTRY_DISPOSITIONS: Mapping[str, tuple[str, str, str]] = {
    "tileops.kernels.attention.deepseek_nsa_cmp_fwd.NSACmpFwdVarlenKernel": (
        "opaque",
        "dynamic_single_factory",
        "_nsa_cmp_fwd_varlen_kernel",
    ),
    "tileops.kernels.attention.deepseek_nsa_fwd.NSAFwdVarlenKernel": (
        "opaque",
        "dynamic_single_factory",
        "_nsa_fwd_varlen_kernel",
    ),
    "tileops.kernels.attention.deepseek_nsa_topk.NSATopkVarlenKernel": (
        "opaque",
        "dynamic_single_factory",
        "_nsa_topk_varlen_kernel",
    ),
    "tileops.kernels.attention.gqa_decode_bs1.GQADecodeBs1Kernel": (
        "opaque",
        "dynamic_single_factory",
        "_gqa_decode_bs1_ctx_kernel",
    ),
    "tileops.kernels.attention.gqa_decode_bs1_paged.GQADecodePagedBs1Kernel": (
        "opaque",
        "dynamic_single_factory",
        "_gqa_decode_paged_bs1_ctx_kernel",
    ),
    "tileops.kernels.attention.gqa_fwd.GQAPrefillPagedWithFP8KVCacheFwdKernel": (
        "opaque",
        "dynamic_single_factory",
        "_gqa_prefill_paged_with_fp8_kv_cache_fwd_kernel",
    ),
    "tileops.kernels.attention.gqa_fwd.GQAPrefillPagedWithKVCacheFwdKernel": (
        "opaque",
        "dynamic_single_factory",
        "_gqa_prefill_paged_with_kv_cache_fwd_kernel",
    ),
    "tileops.kernels.attention.gqa_fwd_fp8.GQAFwdFP8Fa3ContractPtxAccBN224WsTmaVKernel": (
        "opaque",
        "guarded_dynamic_single_factory",
        "_gqa_fwd_fp8_bn224_tma_v_kernel|_gqa_fwd_fp8_general_kernel",
    ),
    "tileops.kernels.attention.gqa_prefill_varlen_fwd.GQAPrefillVarlenFwdKernel": (
        "opaque",
        "dynamic_single_factory",
        "_gqa_prefill_varlen_fwd_kernel",
    ),
    "tileops.kernels.deltanet.deltanet_fwd.DeltaNetFwdKernel": (
        "multi_inseparable",
        "wrapped_multi_launch",
        "fused_prepare_compute_w_u_tl|_h_recurrence_tl|_output_o_tl",
    ),
    "tileops.kernels.gated_deltanet.gated_deltanet_fwd.GatedDeltaNetFwdKernel": (
        "multi_inseparable",
        "wrapped_multi_launch",
        "fused_prepare_compute_w_u_tl|_h_recurrence_tl|_output_o_tl",
    ),
    "tileops.kernels.gated_deltanet.gated_deltanet_prefill.GatedDeltaNetPrefillFwdKernel": (
        "multi_inseparable",
        "wrapped_multi_launch",
        "versioned_prefill_launch_sequence",
    ),
    "tileops.kernels.moe.moe_grouped_gemm_nopad.MoeGroupedGemmNopadKernel": (
        "multi_inseparable",
        "dynamic_multi_launch",
        "_tile_scheduler_kernel|_moe_grouped_gemm_kernel",
    ),
    "tileops.kernels.moe.moe_grouped_gemm_persistent_3wg_fused_act.MoeGroupedGemmPersistent3WGFusedActKernel": (
        "opaque",
        "dynamic_single_factory",
        "_fused_act_kernel",
    ),
    "tileops.kernels.moe.moe_grouped_gemm_separate_act.MoeGroupedGemmSeparateActKernel": (
        "multi_inseparable",
        "nested_kernel_multi_launch",
        "_gemm|_act",
    ),
    "tileops.kernels.moe.shared_expert_mlp.SharedExpertMLPKernel": (
        "multi_inseparable",
        "nested_kernel_multi_launch",
        "_gemm_gate_up|_silu_mul_fused_kernel|_gemm_down",
    ),
    "tileops.kernels.norm.rms_norm.RMSNormKernel": (
        "opaque",
        "runtime_shape_dynamic_single_factory",
        "_rms_norm_kernel",
    ),
}

EntryStatus = Literal[
    "single", "multi_separable", "multi_inseparable", "opaque", "failed"
]
EntryKind = Literal["materialized_primfunc", "jit_builder"]


@dataclass(frozen=True)
class EntryProviderDescriptor:
    """Frozen vendor-version facts, separate from structural entry discovery."""

    revision: str
    provider_version: str
    surface_version: str
    parameter_aliases: tuple[tuple[str, str], ...]
    unmaterialized: tuple[tuple[str, tuple[str, str, str]], ...] = ()
    split_selection: bool = False
    pre_discovery_rejections: tuple[tuple[str, str], ...] = ()
    require_forward_surface_proof: bool = False


_V1_DESCRIPTOR = EntryProviderDescriptor(
    SUPPORTED_TILEOPS_REVISION, PROVIDER_VERSION, "V1",
    (("threads_arg", "threads"), ("npt_arg", "num_per_thread"),
     ("num_per_thread_arg", "num_per_thread")),
    tuple(_UNMATERIALIZED_ENTRY_DISPOSITIONS.items()), True,
)
_V2_DESCRIPTOR = EntryProviderDescriptor(
    TILEOPS_REVISION_V2, "2.0", "V2",
    (("threads_arg", "threads"), ("npt_arg", "num_per_thread"),
     ("num_per_thread_arg", "num_per_thread")),
    # No V1 class-name dispositions or split/no-split selector are inherited.
    (), False,
    (("tileops.kernels.gemm.dense.GemmKernel", "forward_rebuilds_entry"),),
    True,
)
_PROVIDER_DESCRIPTORS = {
    descriptor.revision: descriptor for descriptor in (_V1_DESCRIPTOR, _V2_DESCRIPTOR)
}


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def validate_encoded_entry_candidate(
    candidate: Mapping[str, Any],
    *,
    discovering_op: str | None,
    launch_group_id: str | None,
) -> list[str]:
    """Replay the identity postconditions of one wire-format candidate.

    This is the artifact-side counterpart of :func:`validate_entry_resolution`.
    It deliberately accepts only the exact payload emitted by
    :func:`encode_entry_resolution`, then recomputes both provider identities
    from their canonical inputs.  Consumers therefore do not have to trust
    serialized ``tks1``/``tke1`` strings.
    """

    errors: list[str] = []
    expected_fields = {
        "entry_id",
        "concrete_specialization_id",
        "kind",
        "builder_kwargs",
        "source_surface_id",
        "launch_group_id",
        "execution_ordinal",
        "identity_payload",
        "evidence",
    }
    if set(candidate) != expected_fields:
        errors.append("encoded candidate field inventory drifted")
    identity = candidate.get("identity_payload")
    if not isinstance(identity, Mapping):
        return [*errors, "encoded candidate identity payload is not a mapping"]
    expected_identity_fields = {
        "identity_schema",
        "tileops_revision",
        "provider_id",
        "provider_version",
        "source_surface_id",
        "tir_global_symbol",
        "normalized_construction_parameters",
        "normalized_runtime_selection_parameters",
        "specialization_kwargs",
        "canonical_script_digest",
    }
    if set(identity) != expected_identity_fields:
        errors.append("encoded candidate specialization identity fields drifted")
    expected_stable_id = f"tks1:{_digest(identity)}"
    if candidate.get("concrete_specialization_id") != expected_stable_id:
        errors.append("encoded candidate stable specialization identity drifted")
    if identity.get("identity_schema") != IDENTITY_SCHEMA:
        errors.append("encoded candidate identity schema drifted")
    descriptor = _PROVIDER_DESCRIPTORS.get(identity.get("tileops_revision"))
    if identity.get("provider_id") != PROVIDER_ID or (
        descriptor is None or identity.get("provider_version") != descriptor.provider_version
    ):
        errors.append("encoded candidate provider identity drifted")
    if descriptor is None:
        errors.append("encoded candidate TileOps revision drifted")
    if identity.get("source_surface_id") != candidate.get("source_surface_id"):
        errors.append("encoded candidate source surface identity drifted")
    if candidate.get("launch_group_id") != launch_group_id:
        errors.append("encoded candidate launch-group identity drifted")
    ordinal = candidate.get("execution_ordinal")
    if type(ordinal) is not int or ordinal < 0:
        errors.append("encoded candidate execution ordinal is invalid")
    entry_payload = {
        "stable_specialization_id": expected_stable_id,
        "launch_group_id": launch_group_id,
        "execution_ordinal": ordinal,
        "discovering_op": discovering_op,
    }
    expected_entry_id = f"tke1:{_digest(entry_payload)}"
    if candidate.get("entry_id") != expected_entry_id:
        errors.append("encoded candidate entry identity drifted")
    evidence = candidate.get("evidence")
    if not isinstance(evidence, list):
        errors.append("encoded candidate evidence is not a list")
    elif any(
        not isinstance(item, Mapping)
        or set(item) != {"evidence_id", "kind", "source_surface_id", "details"}
        or item.get("source_surface_id") != candidate.get("source_surface_id")
        for item in evidence
    ):
        errors.append("encoded candidate evidence surface relation drifted")
    return errors


def _type_id(value: Any) -> str:
    owner = value if isinstance(value, type) else type(value)
    return f"{owner.__module__}.{owner.__qualname__}"


def _normalize_float(value: float) -> Any:
    if math.isnan(value):
        return {"kind": "float", "category": "nan"}
    if math.isinf(value):
        return {
            "kind": "float",
            "category": "positive_infinity" if value > 0 else "negative_infinity",
        }
    if value == 0.0:
        return {
            "kind": "float",
            "category": "finite",
            "value": "-0.0" if math.copysign(1.0, value) < 0 else "0.0",
        }
    return value


def normalize_runtime_value(value: Any) -> Any:
    """Project runtime values without retaining tensors or unstable reprs."""

    if value is None or type(value) in {bool, int, str}:
        return value
    if type(value) is float:
        return _normalize_float(value)
    if isinstance(value, Enum):
        return {
            "kind": "enum",
            "type": _type_id(value),
            "value": normalize_runtime_value(value.value),
        }
    if isinstance(value, Path):
        return {"kind": "path", "value": value.as_posix()}
    if isinstance(value, Mapping):
        return {
            str(key): normalize_runtime_value(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if type(value) in {tuple, list}:
        return [normalize_runtime_value(item) for item in value]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return {
            "kind": "sequence",
            "type": _type_id(value),
            "items": [normalize_runtime_value(item) for item in value],
        }
    if type(value) in {set, frozenset}:
        children = [normalize_runtime_value(item) for item in value]
        return sorted(children, key=_canonical_json)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "kind": "dataclass",
            "type": _type_id(value),
            "fields": normalize_runtime_value(asdict(value)),
        }
    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    if shape is not None and dtype is not None:
        device = getattr(value, "device", None)
        stride = getattr(value, "stride", None)
        strides = None
        if callable(stride):
            try:
                strides = [int(item) for item in stride()]
            except (TypeError, ValueError, RuntimeError):
                strides = None
        return {
            "kind": "tensor",
            "shape": [int(item) for item in shape],
            "dtype": str(dtype),
            "device": None if device is None else str(device),
            "strides": strides,
        }
    if _type_id(value) in {"torch.dtype", "torch.device"}:
        return {"kind": _type_id(value), "value": str(value)}
    return {
        "kind": "typed_value",
        "type": _type_id(value),
        "fidelity": "opaque",
    }


def _opaque_normalization_paths(value: Any, path: str = "$") -> list[str]:
    if isinstance(value, Mapping):
        found = [path] if value.get("fidelity") == "opaque" else []
        for key, child in value.items():
            found.extend(_opaque_normalization_paths(child, f"{path}.{key}"))
        return found
    if isinstance(value, (tuple, list)):
        return [
            item
            for index, child in enumerate(value)
            for item in _opaque_normalization_paths(child, f"{path}[{index}]")
        ]
    return []


@dataclass(frozen=True)
class EntryEvidence:
    evidence_id: str
    kind: str
    source_surface_id: str
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class KernelEntryCandidate:
    entry_id: str
    concrete_specialization_id: str
    kind: EntryKind
    prim_func: object | None
    builder: object | None
    builder_kwargs: Mapping[str, Any]
    source_surface_id: str
    launch_group_id: str | None
    execution_ordinal: int | None
    identity_payload: Mapping[str, Any]
    evidence: tuple[EntryEvidence, ...]


@dataclass(frozen=True)
class KernelEntryResolution:
    provider_id: str
    provider_version: str
    tileops_revision: str
    status: EntryStatus
    candidates: tuple[KernelEntryCandidate, ...]
    diagnostics: tuple[Diagnostic, ...]


def validate_entry_resolution(resolution: KernelEntryResolution) -> list[str]:
    """Validate the provider postconditions without importing TileOps."""

    errors: list[str] = []
    count = len(resolution.candidates)
    if resolution.status == "single" and count != 1:
        errors.append("single entry resolution must contain exactly one candidate")
    if resolution.status == "multi_separable" and count < 2:
        errors.append(
            "multi_separable entry resolution must contain at least two candidates"
        )
    if resolution.status in {"multi_inseparable", "opaque", "failed"} and count:
        errors.append(f"{resolution.status} entry resolution cannot expose candidates")
    stable_ids = [item.concrete_specialization_id for item in resolution.candidates]
    if len(stable_ids) != len(set(stable_ids)):
        errors.append("entry candidate stable specialization IDs are duplicated")
    entry_ids = [item.entry_id for item in resolution.candidates]
    if len(entry_ids) != len(set(entry_ids)):
        errors.append("entry candidate IDs are duplicated")
    for candidate in resolution.candidates:
        expected = f"tks1:{_digest(candidate.identity_payload)}"
        if candidate.concrete_specialization_id != expected:
            errors.append(
                f"candidate {candidate.entry_id} stable specialization identity drifted"
            )
        if candidate.prim_func is None:
            errors.append(
                f"candidate {candidate.entry_id} has no materialized PrimFunc"
            )
        if (
            candidate.identity_payload.get("source_surface_id")
            != candidate.source_surface_id
        ):
            errors.append(
                f"candidate {candidate.entry_id} source surface identity drifted"
            )
    if resolution.status in {"opaque", "failed", "multi_inseparable"} and not (
        resolution.diagnostics
    ):
        errors.append(f"{resolution.status} entry resolution requires a diagnostic")
    return errors


def encode_entry_resolution(resolution: KernelEntryResolution) -> dict[str, Any]:
    """Serialize audit facts while deliberately omitting live TIR/builder objects."""

    errors = validate_entry_resolution(resolution)
    if errors:
        raise ValueError(f"invalid TileOps entry resolution: {errors!r}")
    return {
        "schema_version": "tileops-entry-resolution/v1",
        "provider_id": resolution.provider_id,
        "provider_version": resolution.provider_version,
        "tileops_revision": resolution.tileops_revision,
        "status": resolution.status,
        "candidates": [
            {
                "entry_id": item.entry_id,
                "concrete_specialization_id": item.concrete_specialization_id,
                "kind": item.kind,
                "builder_kwargs": normalize_runtime_value(dict(item.builder_kwargs)),
                "source_surface_id": item.source_surface_id,
                "launch_group_id": item.launch_group_id,
                "execution_ordinal": item.execution_ordinal,
                "identity_payload": normalize_runtime_value(
                    dict(item.identity_payload)
                ),
                "evidence": [
                    {
                        "evidence_id": evidence.evidence_id,
                        "kind": evidence.kind,
                        "source_surface_id": evidence.source_surface_id,
                        "details": normalize_runtime_value(dict(evidence.details)),
                    }
                    for evidence in item.evidence
                ],
            }
            for item in resolution.candidates
        ],
        "diagnostics": [
            {
                "code": item.code,
                "severity": item.severity,
                "message": item.message,
                "details": normalize_runtime_value(dict(item.details)),
                "category": item.category,
                "stage": item.stage,
                "boundary": item.boundary,
            }
            for item in resolution.diagnostics
        ],
    }


@dataclass(frozen=True)
class _ProjectedSurface:
    source_surface_id: str
    kind: EntryKind
    builder: object
    kwargs: Mapping[str, Any]
    evidence: tuple[EntryEvidence, ...]


def _diagnostic(
    code: str,
    message: str,
    *,
    severity: Literal["info", "warning", "error"] = "error",
    category: Literal["unsupported", "internal", "compilation"] = "unsupported",
    details: Mapping[str, Any] | None = None,
) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity=severity,
        message=message,
        details=dict(details or {}),
        category=category,
        stage="entry",
        boundary=_BOUNDARY,
    )


def _signature(value: Any) -> inspect.Signature | None:
    declared = getattr(value, "signature", None)
    if isinstance(declared, inspect.Signature):
        return declared
    try:
        return inspect.signature(value)
    except (TypeError, ValueError):
        return None


def _is_primfunc(value: Any) -> bool:
    return type(value).__name__ == "PrimFunc"


def _is_entry_surface(value: Any) -> bool:
    return (
        _is_primfunc(value)
        or getattr(value, "functions", None) is not None
        or callable(getattr(value, "get_tir", None))
        or getattr(value, "prim_func", None) is not None
    )


def _primfuncs(value: Any) -> list[tuple[str, Any]]:
    if _is_primfunc(value):
        attrs = getattr(value, "attrs", None)
        name = "main" if attrs is None else str(attrs.get("global_symbol", "main"))
        return [(name, value)]
    functions = getattr(value, "functions", None)
    if functions is None:
        return []
    result = []
    for global_var, function in functions.items():
        if not _is_primfunc(function):
            continue
        name = getattr(global_var, "name_hint", global_var)
        result.append((str(name), function))
    return sorted(result, key=lambda item: item[0])


def _script(prim_func: Any) -> str:
    script = getattr(prim_func, "script", None)
    if not callable(script):
        raise TypeError("materialized PrimFunc does not expose script()")
    value = script()
    if not isinstance(value, str) or not value:
        raise TypeError("PrimFunc script() must return non-empty text")
    return value


class _TileOpsEntryProvider:
    """Shared structural mechanics; version facts come only from descriptor."""

    provider_id = PROVIDER_ID
    descriptor: ClassVar[EntryProviderDescriptor]

    @property
    def parameter_aliases(self) -> Mapping[str, str]:
        return dict(self.descriptor.parameter_aliases)

    def __init__(self, *, tileops_revision: str) -> None:
        self.tileops_revision = tileops_revision

    def _surface_id(self, kernel_class: str, surface: str) -> str:
        revision = self.supported_revision[:12]
        return f"TLPOPS.{revision}.{kernel_class}.{surface}.{self.descriptor.surface_version}"

    def _project_kwargs(
        self,
        builder: Any,
        config: Mapping[str, Any],
        *,
        source_surface_id: str,
    ) -> tuple[dict[str, Any] | None, tuple[EntryEvidence, ...], Diagnostic | None]:
        signature = _signature(builder)
        if signature is None:
            return (
                None,
                (),
                _diagnostic(
                    "TILEOPS_ENTRY_SIGNATURE_UNAVAILABLE",
                    "TileOps builder has no inspectable versioned signature",
                    details={"source_surface_id": source_surface_id},
                ),
            )
        kwargs: dict[str, Any] = {}
        missing: list[str] = []
        projections: dict[str, str] = {}
        for name, parameter in signature.parameters.items():
            if parameter.kind in {
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            }:
                continue
            source_name = name if name in config else self.parameter_aliases.get(name)
            if source_name is not None and source_name in config:
                kwargs[name] = config[source_name]
                projections[name] = source_name
            elif parameter.default is inspect.Parameter.empty:
                missing.append(name)
        evidence = EntryEvidence(
            evidence_id=f"ev:{_digest([source_surface_id, projections])}",
            kind="signature_config_projection",
            source_surface_id=source_surface_id,
            details={
                "signature": str(signature),
                "parameter_sources": projections,
                "ignored_config_keys": sorted(set(config) - set(projections.values())),
            },
        )
        if missing:
            return (
                None,
                (evidence,),
                _diagnostic(
                    "TILEOPS_ENTRY_SPECIALIZATION_INCOMPLETE",
                    "TileOps builder signature has required parameters absent from the "
                    "versioned config projection",
                    details={
                        "source_surface_id": source_surface_id,
                        "missing_parameters": missing,
                    },
                ),
            )
        return kwargs, (evidence,), None

    def _project_surface(
        self,
        kernel: Any,
        *,
        surface_name: str,
        builder: Any,
        pre_specialized: bool = False,
    ) -> tuple[_ProjectedSurface | None, Diagnostic | None]:
        kernel_class = _type_id(kernel)
        surface_id = self._surface_id(kernel_class, surface_name)
        if pre_specialized:
            evidence = EntryEvidence(
                evidence_id=f"ev:{_digest([surface_id, 'materialized'])}",
                kind="materialized_private_surface",
                source_surface_id=surface_id,
                details={"attribute": surface_name},
            )
            return _ProjectedSurface(
                source_surface_id=surface_id,
                kind="materialized_primfunc",
                builder=builder,
                kwargs={},
                evidence=(evidence,),
            ), None
        if _is_primfunc(builder) or getattr(builder, "functions", None) is not None:
            kwargs: dict[str, Any] | None = {}
            evidence = (
                EntryEvidence(
                    evidence_id=f"ev:{_digest([surface_id, 'materialized'])}",
                    kind="materialized_public_surface",
                    source_surface_id=surface_id,
                    details={"attribute": surface_name},
                ),
            )
            diagnostic = None
            kind: EntryKind = "materialized_primfunc"
        elif getattr(builder, "prim_func", None) is not None and not callable(
            getattr(builder, "get_tir", None)
        ):
            kwargs = {}
            evidence = (
                EntryEvidence(
                    evidence_id=f"ev:{_digest([surface_id, 'prim_func'])}",
                    kind="materialized_prim_func_attribute",
                    source_surface_id=surface_id,
                    details={"attribute": f"{surface_name}.prim_func"},
                ),
            )
            diagnostic = None
            kind = "materialized_primfunc"
        else:
            kwargs, evidence, diagnostic = self._project_kwargs(
                builder,
                dict(getattr(kernel, "config", {}) or {}),
                source_surface_id=surface_id,
            )
            kind = "jit_builder"
        if kwargs is None:
            return None, diagnostic
        return _ProjectedSurface(
            source_surface_id=surface_id,
            kind=kind,
            builder=builder,
            kwargs=kwargs,
            evidence=evidence,
        ), diagnostic

    def _forward_surface_order(
        self, kernel: Any, surface_names: set[str]
    ) -> list[str] | None:
        try:
            source = inspect.getsource(type(kernel).forward)
            tree = ast.parse(textwrap.dedent(source))
        except (AttributeError, OSError, TypeError, IndentationError, SyntaxError):
            return None
        occurrences: list[tuple[int, int, str]] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            if not (
                isinstance(function, ast.Attribute)
                and isinstance(function.value, ast.Name)
                and function.value.id == "self"
                and function.attr in surface_names
            ):
                continue
            occurrences.append((node.lineno, node.col_offset, function.attr))
        ordered = [name for _line, _column, name in sorted(occurrences)]
        if len(ordered) != len(surface_names) or set(ordered) != surface_names:
            return None
        return ordered

    def _find_surfaces(
        self,
        kernel: Any,
        *,
        call_args: Sequence[Any],
        call_kwargs: Mapping[str, Any],
    ) -> tuple[tuple[_ProjectedSurface, ...], tuple[Diagnostic, ...], bool]:
        kernel_class = _type_id(kernel)
        rejection = dict(self.descriptor.pre_discovery_rejections).get(kernel_class)
        if rejection is not None:
            return (), (_diagnostic(
                "TILEOPS_ENTRY_DYNAMIC_FACTORY_UNMATERIALIZED",
                "versioned forward rebuilds the selected entry; instance attributes are not execution proof",
                details={"kernel_class": kernel_class, "reason": rejection,
                         "tileops_revision": self.tileops_revision,
                         "provider_version": self.provider_version},
            ),), False
        compiled = getattr(kernel, "_compiled_fn", None)
        if compiled is not None and _is_entry_surface(compiled):
            if self.descriptor.require_forward_surface_proof and self._forward_surface_order(kernel, {'_compiled_fn'}) != ['_compiled_fn']:
                return self._unproved_forward_surface(kernel_class, ['_compiled_fn'])
            surface, diagnostic = self._project_surface(
                kernel,
                surface_name="_compiled_fn",
                builder=compiled,
                pre_specialized=True,
            )
            return (
                () if surface is None else (surface,),
                () if diagnostic is None else (diagnostic,),
                True,
            )
        discovered: dict[str, Any] = {}
        object_names: dict[int, str] = {}
        for name, value in vars(kernel).items():
            if _is_entry_surface(value):
                object_id = id(value)
                previous = object_names.get(object_id)
                if previous is not None:
                    if previous == "kernel" and name != "kernel":
                        discovered.pop(previous, None)
                        discovered[name] = value
                        object_names[object_id] = name
                    continue
                discovered[name] = value
                object_names[object_id] = name
        class_builder = getattr(kernel, "kernel", None)
        if _is_entry_surface(class_builder) and id(class_builder) not in object_names:
            discovered.setdefault("kernel", class_builder)
        selection_evidence: EntryEvidence | None = None
        if self.descriptor.split_selection and set(discovered) == {"no_split_jit", "split_jit"}:
            config = dict(getattr(kernel, "config", {}) or {})
            try:
                signature = inspect.signature(type(kernel).forward)
                bound = signature.bind(kernel, *call_args, **dict(call_kwargs))
                real_length = int(bound.arguments["real_seqlen_kv"])
                threshold = int(config["num_split"]) * int(config["block_N"])
            except (KeyError, TypeError, ValueError):
                pass
            else:
                selected_name = (
                    "no_split_jit" if real_length < threshold else "split_jit"
                )
                discarded_name = (
                    "split_jit" if selected_name == "no_split_jit" else "no_split_jit"
                )
                discovered.pop(discarded_name)
                source_surface_id = self._surface_id(kernel_class, selected_name)
                selection_evidence = EntryEvidence(
                    evidence_id=f"ev:{_digest([source_surface_id, real_length, threshold])}",
                    kind="versioned_runtime_surface_selection",
                    source_surface_id=source_surface_id,
                    details={
                        "rule": "real_seqlen_kv < num_split * block_N",
                        "real_seqlen_kv": real_length,
                        "threshold": threshold,
                        "selected_attribute": selected_name,
                    },
                )
        if not discovered:
            registered = dict(self.descriptor.unmaterialized).get(kernel_class)
            if registered is not None:
                status, pattern, surfaces = registered
                code = (
                    "TILEOPS_ENTRY_MULTI_INSEPARABLE"
                    if status == "multi_inseparable"
                    else "TILEOPS_ENTRY_DYNAMIC_FACTORY_UNMATERIALIZED"
                )
                return (
                    (),
                    (
                        _diagnostic(
                            code,
                            "versioned TileOps source exposes entry factories only inside "
                            "forward/wrapper execution; no independently bound TIR surface "
                            "exists at the captured kernel boundary",
                            details={
                                "kernel_class": kernel_class,
                                "catalog_rule_id": (
                                    f"TLPOPS.ENTRY.UNMATERIALIZED.{_digest(kernel_class)[:16]}"
                                ),
                                "execution_pattern": pattern,
                                "source_surfaces": surfaces.split("|"),
                            },
                        ),
                    ),
                    False,
                )
            return (
                (),
                (
                    _diagnostic(
                        "TILEOPS_ENTRY_SURFACE_OPAQUE",
                        "selected TileOps kernel exposes no registered entry surface at the "
                        "captured kernel boundary",
                        details={
                            "kernel_class": kernel_class,
                            "checked_policy": "all_instance_tir_surfaces_plus_class_kernel",
                        },
                    ),
                ),
                False,
            )
        if len(discovered) == 1:
            ordered_names = list(discovered)
            if self.descriptor.require_forward_surface_proof and self._forward_surface_order(kernel, set(discovered)) != ordered_names:
                return self._unproved_forward_surface(kernel_class, ordered_names)
            order_proved = True
        else:
            order = self._forward_surface_order(kernel, set(discovered))
            if order is None:
                return (
                    (),
                    (
                        _diagnostic(
                            "TILEOPS_ENTRY_MULTI_INSEPARABLE",
                            "multiple materialized TileOps entry surfaces exist, but their "
                            "execution order is not proved by the versioned forward surface",
                            details={
                                "kernel_class": kernel_class,
                                "surface_attributes": sorted(discovered),
                            },
                        ),
                    ),
                    False,
                )
            ordered_names = order
            order_proved = True
        surfaces: list[_ProjectedSurface] = []
        diagnostics: list[Diagnostic] = []
        for name in ordered_names:
            surface, diagnostic = self._project_surface(
                kernel, surface_name=name, builder=discovered[name]
            )
            if surface is not None:
                if selection_evidence is not None:
                    surface = _ProjectedSurface(
                        source_surface_id=surface.source_surface_id,
                        kind=surface.kind,
                        builder=surface.builder,
                        kwargs=surface.kwargs,
                        evidence=(*surface.evidence, selection_evidence),
                    )
                surfaces.append(surface)
            if diagnostic is not None:
                diagnostics.append(diagnostic)
        return tuple(surfaces), tuple(diagnostics), order_proved

    def _unproved_forward_surface(self, kernel_class, names):
        return (), (_diagnostic(
            'TILEOPS_ENTRY_SURFACE_OPAQUE',
            'instance surface is not proved to be called by forward',
            details={'kernel_class': kernel_class, 'surface_attributes': names,
                     'tileops_revision': self.tileops_revision},
        ),), False

    def _materialize(self, surface: _ProjectedSurface) -> Any:
        value = surface.builder
        if _is_primfunc(value) or getattr(value, "functions", None) is not None:
            return value
        get_tir = getattr(value, "get_tir", None)
        if callable(get_tir):
            return get_tir(**dict(surface.kwargs))
        prim_func = getattr(value, "prim_func", None)
        if prim_func is not None:
            return prim_func
        raise TypeError("projected TileOps surface cannot materialize TIR")

    def _construction_parameters(self, kernel: Any) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, value in sorted(vars(kernel).items()):
            if name.startswith("_") or name in {"config", "kernel"}:
                continue
            if callable(value) or _is_entry_surface(value):
                continue
            result[name] = normalize_runtime_value(value)
        return result

    def resolve(
        self,
        kernel: Any,
        *,
        call_args: Sequence[Any] = (),
        call_kwargs: Mapping[str, Any] | None = None,
        discovering_op: str | None = None,
        launch_group_id: str | None = None,
    ) -> KernelEntryResolution:
        """Resolve one selected kernel without executing its forward method."""

        if self.tileops_revision != self.supported_revision:
            return KernelEntryResolution(
                provider_id=self.provider_id,
                provider_version=self.provider_version,
                tileops_revision=self.tileops_revision,
                status="failed",
                candidates=(),
                diagnostics=(
                    _diagnostic(
                        "TILEOPS_ENTRY_PROVIDER_REVISION_MISMATCH",
                        "TileOps revision is not supported by this private entry provider",
                        category="internal",
                        details={
                            "expected": self.supported_revision,
                            "observed": self.tileops_revision,
                        },
                    ),
                ),
            )
        surfaces, surface_diagnostics, _order_proved = self._find_surfaces(
            kernel,
            call_args=call_args,
            call_kwargs=dict(call_kwargs or {}),
        )
        if not surfaces:
            status: EntryStatus = (
                "multi_inseparable"
                if any(
                    item.code == "TILEOPS_ENTRY_MULTI_INSEPARABLE"
                    for item in surface_diagnostics
                )
                else "opaque"
            )
            return KernelEntryResolution(
                provider_id=self.provider_id,
                provider_version=self.provider_version,
                tileops_revision=self.tileops_revision,
                status=status,
                candidates=(),
                diagnostics=surface_diagnostics,
            )
        try:
            runtime_parameters = {
                "positional": normalize_runtime_value(list(call_args)),
                "keyword": normalize_runtime_value(dict(call_kwargs or {})),
            }
            construction_parameters = self._construction_parameters(kernel)
            opaque_paths = [
                *_opaque_normalization_paths(
                    construction_parameters, "$.construction_parameters"
                ),
                *_opaque_normalization_paths(
                    runtime_parameters, "$.runtime_selection_parameters"
                ),
            ]
            normalized_specializations = [
                normalize_runtime_value(dict(surface.kwargs)) for surface in surfaces
            ]
            for surface_index, normalized in enumerate(normalized_specializations):
                opaque_paths.extend(
                    _opaque_normalization_paths(
                        normalized, f"$.surfaces[{surface_index}].specialization_kwargs"
                    )
                )
            if opaque_paths:
                return KernelEntryResolution(
                    provider_id=self.provider_id,
                    provider_version=self.provider_version,
                    tileops_revision=self.tileops_revision,
                    status="opaque",
                    candidates=(),
                    diagnostics=(
                        _diagnostic(
                            "TILEOPS_ENTRY_IDENTITY_INCOMPLETE",
                            "entry surface resolved, but specialization identity contains "
                            "opaque runtime or construction values",
                            details={
                                "source_surface_ids": [
                                    item.source_surface_id for item in surfaces
                                ],
                                "opaque_paths": sorted(set(opaque_paths)),
                            },
                        ),
                    ),
                )
            candidates: list[KernelEntryCandidate] = []
            ordinal = 0
            for surface, normalized_specialization in zip(
                surfaces, normalized_specializations, strict=True
            ):
                materialized = self._materialize(surface)
                functions = _primfuncs(materialized)
                if not functions:
                    raise TypeError("entry surface materialized no PrimFunc")
                for global_symbol, prim_func in functions:
                    script_digest = hashlib.sha256(
                        _script(prim_func).encode("utf-8")
                    ).hexdigest()
                    identity_payload = {
                        "identity_schema": IDENTITY_SCHEMA,
                        "tileops_revision": self.tileops_revision,
                        "provider_id": self.provider_id,
                        "provider_version": self.provider_version,
                        "source_surface_id": surface.source_surface_id,
                        "tir_global_symbol": global_symbol,
                        "normalized_construction_parameters": construction_parameters,
                        "normalized_runtime_selection_parameters": runtime_parameters,
                        "specialization_kwargs": normalized_specialization,
                        "canonical_script_digest": script_digest,
                    }
                    stable_id = f"tks1:{_digest(identity_payload)}"
                    entry_payload = {
                        "stable_specialization_id": stable_id,
                        "launch_group_id": launch_group_id,
                        "execution_ordinal": ordinal,
                        "discovering_op": discovering_op,
                    }
                    candidates.append(
                        KernelEntryCandidate(
                            entry_id=f"tke1:{_digest(entry_payload)}",
                            concrete_specialization_id=stable_id,
                            kind=surface.kind,
                            prim_func=prim_func,
                            builder=surface.builder,
                            builder_kwargs=dict(surface.kwargs),
                            source_surface_id=surface.source_surface_id,
                            launch_group_id=launch_group_id,
                            execution_ordinal=ordinal,
                            identity_payload=identity_payload,
                            evidence=surface.evidence,
                        )
                    )
                    ordinal += 1
            status: EntryStatus = (
                "single" if len(candidates) == 1 else "multi_separable"
            )
            return KernelEntryResolution(
                provider_id=self.provider_id,
                provider_version=self.provider_version,
                tileops_revision=self.tileops_revision,
                status=status,
                candidates=tuple(candidates),
                diagnostics=(),
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as error:  # noqa: BLE001 - typed third-party boundary
            return KernelEntryResolution(
                provider_id=self.provider_id,
                provider_version=self.provider_version,
                tileops_revision=self.tileops_revision,
                status="failed",
                candidates=(),
                diagnostics=(
                    _diagnostic(
                        "TILEOPS_ENTRY_MATERIALIZATION_FAILED",
                        "versioned TileOps entry surface failed to materialize TIR",
                        category="compilation",
                        details={
                            "source_surface_ids": [
                                item.source_surface_id for item in surfaces
                            ],
                            "exception_type": type(error).__name__,
                            "exception_module": type(error).__module__,
                            "exception_message": str(error)[:500],
                        },
                    ),
                ),
            )


class TileOpsEntryProviderV1(_TileOpsEntryProvider):
    """Compatibility entry provider for the exact original 95ba6cae checkout."""

    descriptor = _V1_DESCRIPTOR
    supported_revision = descriptor.revision
    provider_version = descriptor.provider_version


class TileOpsEntryProviderV2(_TileOpsEntryProvider):
    """Entry provider for the audited 7435f741 structural surfaces only."""

    descriptor = _V2_DESCRIPTOR
    supported_revision = descriptor.revision
    provider_version = descriptor.provider_version


def entry_provider_for_revision(revision: str) -> _TileOpsEntryProvider:
    """Select an exact registered vendor revision; never silently choose V1."""
    providers = {SUPPORTED_TILEOPS_REVISION: TileOpsEntryProviderV1,
                 TILEOPS_REVISION_V2: TileOpsEntryProviderV2}
    provider = providers.get(revision)
    if provider is None:
        raise ValueError(f"unsupported TileOps entry-provider revision: {revision}")
    return provider(tileops_revision=revision)


__all__ = [
    "IDENTITY_SCHEMA",
    "PROVIDER_ID",
    "PROVIDER_VERSION",
    "SUPPORTED_TILEOPS_REVISION",
    "EntryEvidence",
    "KernelEntryCandidate",
    "KernelEntryResolution",
    "TileOpsEntryProviderV1",
    "TileOpsEntryProviderV2",
    "EntryProviderDescriptor",
    "TILEOPS_REVISION_V2",
    "entry_provider_for_revision",
    "encode_entry_resolution",
    "normalize_runtime_value",
    "validate_encoded_entry_candidate",
    "validate_entry_resolution",
]
