"""Bind proved source-DAG subgraphs to official TileSight composite models."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

from ...source_dag import SourceDAG
from ...source_work import SourceWorkProjection, project_source_work
from .capabilities import LoadedTileSight, load_official_tilesight

COMPOSITE_PROJECTION_SCHEMA_VERSION = "tilesight-h200-composite-projection/v1"
CompositeStatus = Literal["complete", "unsupported"]


@dataclass(frozen=True)
class CompositeContractEvidence:
    contract_id: str
    matched: bool
    phase_ids: tuple[str, ...]
    semantic_operation_ids: tuple[str, ...]
    evidence: tuple[str, ...]
    reason: str | None = None


@dataclass(frozen=True)
class CompositeLatencyEvidence:
    provider_id: str
    status: CompositeStatus
    contract: CompositeContractEvidence
    inputs: tuple[tuple[str, Any], ...]
    kernel_body_s: float | None = None
    total_s: float | None = None
    launch_overhead_s: float | None = None
    official_callable: str | None = None
    assumptions: tuple[str, ...] = ()
    semantic_differences: tuple[str, ...] = ()
    breakdown: tuple[tuple[str, Any], ...] = ()
    reason: str | None = None
    _result: Any | None = field(default=None, repr=False, compare=False)

    @property
    def result(self) -> Any | None:
        return self._result


@dataclass(frozen=True)
class TileSightCompositeProjection:
    upstream_revision: str
    architecture: str
    status: CompositeStatus
    latency: CompositeLatencyEvidence

    def payload(self) -> dict[str, Any]:
        latency = asdict(replace(self.latency, _result=None))
        latency.pop("_result")
        return {
            "schema_version": COMPOSITE_PROJECTION_SCHEMA_VERSION,
            "upstream_revision": self.upstream_revision,
            "architecture": self.architecture,
            "status": self.status,
            "latency": latency,
        }

    def digest(self) -> str:
        encoded = json.dumps(
            self.payload(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def _parameters(values: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in values.items():
        normalized = str(key).strip().lower()
        if normalized in result and result[normalized] != value:
            raise ValueError(f"conflicting composite parameter {normalized!r}")
        result[normalized] = value
    return result


def _positive_int(params: Mapping[str, Any], *names: str) -> int:
    present = [params[name] for name in names if name in params]
    if not present:
        raise ValueError(f"missing Python parameter {'/'.join(names)}")
    if any(value != present[0] for value in present[1:]):
        raise ValueError(f"conflicting Python aliases {'/'.join(names)}")
    value = present[0]
    if type(value) is not int or value <= 0:
        raise ValueError(
            f"Python parameter {'/'.join(names)} must be a positive integer"
        )
    return value


def _global_shapes(source_dag: SourceDAG) -> Counter[tuple[tuple[int, ...], str]]:
    result: Counter[tuple[tuple[int, ...], str]] = Counter()
    for buffer in source_dag.bundle.semantic.buffers:
        if buffer.scope != "global" or any(
            type(value) is not int for value in buffer.shape
        ):
            continue
        result[(tuple(buffer.shape), buffer.dtype)] += 1
    return result


def _phase_operations(work: SourceWorkProjection) -> dict[str, tuple[Any, ...]]:
    return {item.phase_id: item.operations for item in work.phases}


def _periodic_phase_ids(source_dag: SourceDAG) -> tuple[str, ...]:
    from ...phase_facts import PhaseFactIndex

    result = []
    for view in PhaseFactIndex.build(source_dag.bundle).views():
        if view.periodic_annotations:
            result.append(view.phase_id)
    return tuple(result)


def _reachable(
    adjacency: Mapping[str, tuple[str, ...]], source: str, target: str
) -> bool:
    pending = deque((source,))
    seen = {source}
    while pending:
        current = pending.popleft()
        for following in adjacency.get(current, ()):
            if following == target:
                return True
            if following not in seen:
                seen.add(following)
                pending.append(following)
    return False


def _match_contract(
    source_dag: SourceDAG,
    work: SourceWorkProjection,
) -> CompositeContractEvidence:
    periodic = set(_periodic_phase_ids(source_dag))
    by_phase = _phase_operations(work)
    contractions = tuple(
        (phase_id, operation)
        for phase_id in periodic
        for operation in by_phase[phase_id]
        if operation.work is not None and operation.work.kind == "contraction"
    )
    reductions = tuple(
        (phase_id, operation)
        for phase_id in periodic
        for operation in by_phase[phase_id]
        if operation.work is not None and operation.work.kind == "reduction"
    )
    adjacency_lists: dict[str, list[str]] = {}
    for dependency in source_dag.graph.dependencies:
        if (
            dependency.iteration_distance == 0
            and dependency.source_phase_id in periodic
            and dependency.target_phase_id in periodic
        ):
            adjacency_lists.setdefault(dependency.source_phase_id, []).append(
                dependency.target_phase_id
            )
    adjacency = {
        key: tuple(dict.fromkeys(value)) for key, value in adjacency_lists.items()
    }

    if len(contractions) == 1 and not reductions:
        contraction_phase, contraction = contractions[0]
        incoming_copies = tuple(
            phase_id
            for phase_id in periodic
            if any(
                operation.work is not None and operation.work.kind == "transfer"
                for operation in by_phase[phase_id]
            )
            and _reachable(adjacency, phase_id, contraction_phase)
        )
        if len(incoming_copies) == 2:
            return CompositeContractEvidence(
                "semantic.general_gemm.v1",
                True,
                (*incoming_copies, contraction_phase),
                tuple(
                    operation.operation_id
                    for phase_id in (*incoming_copies, contraction_phase)
                    for operation in by_phase[phase_id]
                ),
                (
                    "one periodic contraction",
                    "two periodic transfer phases reach the contraction",
                    "no periodic reduction",
                ),
            )
        return CompositeContractEvidence(
            "semantic.general_gemm.v1",
            False,
            (contraction_phase,),
            (contraction.operation_id,),
            (),
            reason="single contraction does not have exactly two periodic transfer predecessors",
        )

    if len(contractions) == 2:
        ordered = None
        for left in contractions:
            for right in contractions:
                if left != right and _reachable(adjacency, left[0], right[0]):
                    ordered = (left, right)
                    break
            if ordered is not None:
                break
        if ordered is not None:
            between = tuple(
                item
                for item in reductions
                if _reachable(adjacency, ordered[0][0], item[0])
                and _reachable(adjacency, item[0], ordered[1][0])
            )
            if between:
                phases = (ordered[0][0], *(item[0] for item in between), ordered[1][0])
                return CompositeContractEvidence(
                    "semantic.flash_attention_forward.v1",
                    True,
                    phases,
                    tuple(
                        operation.operation_id
                        for phase_id in phases
                        for operation in by_phase[phase_id]
                    ),
                    (
                        "two ordered periodic contractions",
                        "a periodic reduction lies on the contraction-to-contraction path",
                        "loop-carried state remains in the source DAG",
                    ),
                )
        return CompositeContractEvidence(
            "semantic.flash_attention_forward.v1",
            False,
            tuple(item[0] for item in contractions),
            tuple(item[1].operation_id for item in contractions),
            (),
            reason="two contractions do not prove an intervening reduction chain",
        )

    return CompositeContractEvidence(
        "none",
        False,
        tuple(item[0] for item in contractions),
        tuple(item[1].operation_id for item in contractions),
        (),
        reason=f"no supported composite subgraph: found {len(contractions)} contractions",
    )


def _mma_policy(source_dag: SourceDAG, operation_id: str) -> Any:
    matches = tuple(
        item.payload
        for item in source_dag.bundle.derived_evidence
        if getattr(item.payload, "kind", None) == "mma_lowering_policy"
        and item.payload.operation_id == operation_id
    )
    if len(matches) != 1 or matches[0].status != "exact":
        raise ValueError("GEMM composite needs one exact source MMA policy")
    return matches[0]


def _gemm_model(
    source_dag: SourceDAG,
    work: SourceWorkProjection,
    contract: CompositeContractEvidence,
    params: Mapping[str, Any],
    loaded: LoadedTileSight,
) -> CompositeLatencyEvidence:
    m = _positive_int(params, "m")
    n = _positive_int(params, "n")
    k = _positive_int(params, "k")
    phase_ops = _phase_operations(work)
    contraction = next(
        operation
        for phase_id in contract.phase_ids
        for operation in phase_ops[phase_id]
        if operation.work is not None and operation.work.kind == "contraction"
    )
    attrs = dict(contraction.work.attrs)
    tile = attrs.get("tl.work.shape")
    dtypes = attrs.get("tl.work.operand_dtypes")
    if (
        type(tile) is not tuple
        or len(tile) != 3
        or any(type(value) is not int or value <= 0 for value in tile)
        or type(dtypes) is not tuple
        or len(dtypes) < 3
    ):
        raise ValueError("GEMM composite needs concrete tile and operand dtypes")
    policy = _mma_policy(source_dag, contraction.operation_id)
    if policy.thread_count != math.prod(source_dag.bundle.semantic.launch.block):
        raise ValueError("MMA policy thread count disagrees with semantic launch")
    stages = source_dag.graph.periodic_annotations[0].stages
    if stages is None:
        raise ValueError("GEMM composite needs an explicit pipeline stage count")

    global_shapes = _global_shapes(source_dag)
    expected_shapes = Counter(
        (
            ((m, k), dtypes[0]),
            ((n, k), dtypes[1]),
        )
    )
    if any(
        global_shapes[item] < count for item, count in expected_shapes.items()
    ) or not any(shape == (m, n) for shape, _dtype in global_shapes):
        raise ValueError(
            "Python GEMM dimensions/dtypes disagree with global TIR buffers"
        )

    frontend = loaded.modules["tilesight.tilesight_new_api.frontend"]
    ir_module = loaded.modules["tilesight.tilesight_new_api.ir"]
    registry = loaded.modules["tilesight.tilesight_new_api.ops.registry"]
    general = loaded.modules["tilesight.tilesight_new_api.adapters.general_gemm"]
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    output_dtypes = tuple(
        buffer.dtype
        for buffer in source_dag.bundle.semantic.buffers
        if buffer.scope == "global"
        and buffer.role == "output"
        and tuple(buffer.shape) == (m, n)
    )
    if len(output_dtypes) != 1:
        raise ValueError("GEMM composite needs one semantic global output buffer")
    output_dtype = output_dtypes[0]
    op = registry.make_gemm(
        op_id=f"tilelang.composite.{contraction.operation_id.replace(':', '.')}",
        m=m,
        n=n,
        k=k,
        a_storage_dtype=dtypes[0],
        b_storage_dtype=dtypes[1],
        result_storage_dtype=output_dtype,
        compute_dtype=dtypes[0],
        accumulation_dtype=dtypes[-1],
    )
    mem_levels = {
        "in1": (1, 1, 1, op.a_storage_dtype.storage_bytes),
        "in2": (1, 1, 1, op.b_storage_dtype.storage_bytes),
        "out1": (1, 1, 1, op.result_storage_dtype.storage_bytes),
    }
    kernel = frontend.Kernel(
        "tilelang_semantic_gemm",
        params={
            "shape": (m, n, k),
            "tile": tile,
            "warp_tile": policy.warp_tile,
            "mma_type": "wgmma"
            if "wgmma" in policy.instruction_identity.lower()
            else "wmma",
            "mem_levels": mem_levels,
            "row_panel": 1,
            "batch": 1,
            "dtype": dtypes[0],
            "accumulator_dtype": dtypes[-1],
        },
    )
    grid = (math.ceil(m / tile[0]), math.ceil(n / tile[1]), 1)
    launch = kernel.launch(
        work_grid=grid,
        physical_grid=grid,
        threads=policy.thread_count,
        residency="auto",
        scheduler="static",
    )
    loop = launch.periodic("ko", iterations=math.ceil(k / tile[2]), stages=stages)
    a_shared = loop.buffer(
        "A_shared",
        scope="smem",
        shape=(tile[0], tile[2]),
        dtype=dtypes[0],
        slots=stages,
    )
    b_shared = loop.buffer(
        "B_shared",
        scope="smem",
        shape=(tile[2], tile[1]),
        dtype=dtypes[1],
        slots=stages,
    )
    accumulator = loop.buffer(
        "C_accumulator", scope="fragment", shape=(tile[0], tile[1]), dtype=dtypes[-1]
    )
    placeholder = ir_module.Timing(
        1e-12,
        (ir_module.ResourceTiming("copy", 1e-12),),
    )
    producer = loop.actor("producer")
    load_a = producer.phase(
        "load_A",
        work=ir_module.Work.copy(tile[0] * tile[2] * op.a_storage_dtype.storage_bytes),
        timing=placeholder,
        writes=(a_shared,),
    )
    load_b = producer.phase(
        "load_B",
        work=ir_module.Work.copy(tile[2] * tile[1] * op.b_storage_dtype.storage_bytes),
        timing=placeholder,
        writes=(b_shared,),
    )
    tensor = loop.actor("tensor")
    mma = tensor.phase(
        "mma",
        work=ir_module.Work.mma(
            2 * tile[0] * tile[1] * tile[2],
            shape=tile,
            input_dtype=dtypes[0],
            accumulator_dtype=dtypes[-1],
        ),
        timing=ir_module.Timing(
            1e-12,
            (ir_module.ResourceTiming("tensor", 1e-12),),
        ),
        reads=(a_shared, b_shared),
        writes=(accumulator,),
    )
    loop.pipeline_buffer(
        a_shared, acquire=load_a.start, release=mma.done, capacity=stages
    )
    loop.pipeline_buffer(
        b_shared, acquire=load_b.start, release=mma.done, capacity=stages
    )
    state = loop.state("accumulator", storage=accumulator)
    loop.carry(state, source=mma.done, target=mma.start, distance=1)
    model_ir = kernel.build()
    options = general.GeneralGemmOptions(
        profile="legacy_calibrated",
        cache_policy="stable_shadow",
        cache_sample_budget=512,
    )
    result = general.model_general_gemm(op, model_ir, arch, options)
    return CompositeLatencyEvidence(
        provider_id="tilesight.general_gemm.legacy_calibrated",
        status="complete",
        contract=contract,
        inputs=tuple(
            sorted(
                {
                    "m": m,
                    "n": n,
                    "k": k,
                    "tile": tile,
                    "warp_tile": policy.warp_tile,
                    "threads": policy.thread_count,
                    "stages": stages,
                    "compute_dtype": dtypes[0],
                    "accumulation_dtype": dtypes[-1],
                    "output_dtype": output_dtype,
                }.items()
            )
        ),
        kernel_body_s=float(result.kernel_body_s),
        total_s=float(result.kernel_body_s),
        launch_overhead_s=0.0,
        official_callable=(
            "tilesight.tilesight_new_api.adapters.general_gemm.model_general_gemm"
        ),
        assumptions=(
            "static one-CTA-per-output-tile launch",
            "row_panel=1 is the official model default",
            "memory levels are projected from global/shared/fragment TIR storage",
            "occupancy and wave latency are owned by TileSight general_gemm",
        ),
        breakdown=tuple(sorted(asdict(result.legacy_calibrated).items())),
        _result=result,
    )


def _attention_model(
    source_dag: SourceDAG,
    work: SourceWorkProjection,
    contract: CompositeContractEvidence,
    params: Mapping[str, Any],
    loaded: LoadedTileSight,
) -> CompositeLatencyEvidence:
    batch = _positive_int(params, "batch", "b")
    heads = _positive_int(params, "heads", "h")
    kv_heads_value = params.get("kv_heads", params.get("kv_h", heads))
    if type(kv_heads_value) is not int or kv_heads_value <= 0:
        raise ValueError("Python parameter kv_heads/kv_h must be a positive integer")
    kv_heads = kv_heads_value
    seq_q = _positive_int(params, "seq_q", "s")
    seq_kv = _positive_int(params, "seq_kv", "s")
    head_dim = _positive_int(params, "head_dim", "d")
    if seq_q != seq_kv:
        raise ValueError("official FA3 composite supports equal Q/KV sequence lengths")
    if kv_heads <= 0 or heads % kv_heads:
        raise ValueError("attention heads must be divisible by kv_heads")
    causal = params.get("causal", False)
    if type(causal) is not bool:
        raise ValueError("Python parameter causal must be a boolean")
    if causal:
        raise ValueError("causal=True needs a proved causal-mask source contract")

    global_shapes = _global_shapes(source_dag)
    float16_like = tuple(
        dtype
        for dtype in {item[1] for item in global_shapes}
        if dtype in {"float16", "fp16", "bfloat16", "bf16"}
    )
    if len(float16_like) != 1:
        raise ValueError("official FA3 composite needs one FP16/BF16 global dtype")
    dtype = float16_like[0]
    expected = Counter(
        (
            ((batch, heads, seq_q, head_dim), dtype),
            ((batch, heads, seq_q, head_dim), dtype),
            ((batch, kv_heads, seq_kv, head_dim), dtype),
            ((batch, kv_heads, seq_kv, head_dim), dtype),
        )
    )
    if any(global_shapes[item] < count for item, count in expected.items()):
        raise ValueError("Python attention dimensions disagree with global TIR buffers")

    fa3 = loaded.modules["case_study.flash_atten.fa3_model"]
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    total_us, breakdown = fa3.model_fa3_us(
        batch,
        heads,
        seq_q,
        head_dim,
        arch=arch,
        kv_h=kv_heads,
        causal=causal,
        dtype_bytes=2,
        accum_bytes=4,
        scheduler_model="source",
        inner_schedule_model="resource_ii",
    )
    operation_bindings = tuple(
        binding
        for phase in work.phases
        for operation in phase.operations
        for binding in (() if operation.work is None else (operation.work,))
    )
    has_softcap = any(
        item.kind == "pointwise"
        and any(
            type(entry) is tuple and len(entry) >= 2 and entry[1] == "tirx.tanh"
            for entry in dict(item.attrs).get("tl.work.expression_signature", ())
        )
        for item in operation_bindings
    )
    differences = (
        ("source DAG contains softcap; official FA3 composite does not model softcap",)
        if has_softcap
        else ()
    )
    return CompositeLatencyEvidence(
        provider_id="tilesight.fa3.source_scoped_hopper",
        status="complete",
        contract=contract,
        inputs=tuple(
            sorted(
                {
                    "batch": batch,
                    "heads": heads,
                    "kv_heads": kv_heads,
                    "sequence_length": seq_q,
                    "head_dim": head_dim,
                    "causal": causal,
                    "dtype_bytes": 2,
                }.items()
            )
        ),
        kernel_body_s=float(breakdown["gpu_body_us"]) * 1e-6,
        total_s=float(total_us) * 1e-6,
        launch_overhead_s=float(breakdown["kernel_launch_us"]) * 1e-6,
        official_callable="case_study.flash_atten.fa3_model.model_fa3_us",
        assumptions=(
            "fixed-length self-attention",
            "official FA3 Hopper tile and persistent scheduler",
            "FP16/BF16 are represented by the official two-byte dtype contract",
            "generic source-DAG II is reported separately from FA3 internal resource II",
        ),
        semantic_differences=differences,
        breakdown=tuple(sorted(breakdown.items())),
        _result=(total_us, breakdown),
    )


def model_source_composite(
    source_dag: SourceDAG,
    *,
    model_parameters: Mapping[str, Any],
    source_root: str | None = None,
) -> TileSightCompositeProjection:
    """Select an official composite only after a source-DAG contract is proved."""

    loaded = load_official_tilesight(source_root)
    work = project_source_work(source_dag, parameter_bindings=dict(model_parameters))
    contract = _match_contract(source_dag, work)
    if not contract.matched:
        latency = CompositeLatencyEvidence(
            "none",
            "unsupported",
            contract,
            (),
            reason=contract.reason,
        )
    else:
        try:
            params = _parameters(model_parameters)
            if contract.contract_id == "semantic.general_gemm.v1":
                latency = _gemm_model(source_dag, work, contract, params, loaded)
            else:
                latency = _attention_model(source_dag, work, contract, params, loaded)
        except (KeyError, NotImplementedError, TypeError, ValueError) as error:
            latency = CompositeLatencyEvidence(
                contract.contract_id,
                "unsupported",
                contract,
                (),
                reason=str(error),
            )
    return TileSightCompositeProjection(
        loaded.revision,
        "H200_SXM.microbench",
        latency.status,
        latency,
    )


__all__ = [
    "COMPOSITE_PROJECTION_SCHEMA_VERSION",
    "CompositeContractEvidence",
    "CompositeLatencyEvidence",
    "TileSightCompositeProjection",
    "model_source_composite",
]
