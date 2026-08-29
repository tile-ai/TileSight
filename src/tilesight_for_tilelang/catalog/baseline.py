"""Stage-A relations, gates, and kernel coverage mappings."""

from __future__ import annotations

from .tilelang.v0_1_12 import TILELANG_REVISION
from .types import (
    AllOf,
    EvidenceStage,
    KernelCoverageDescriptor,
    KernelGateDescriptor,
    OriginKind,
    PredicateOperator,
    RelationKind,
    RelationPredicate,
    SourceLocator,
    SurfaceRelation,
)

_REPOSITORY = "tile-ai/tilelang"


def _source(path: str, symbol: str) -> SourceLocator:
    return SourceLocator(_REPOSITORY, TILELANG_REVISION, path, symbol)


_HOPPER_WGMMA = AllOf(
    (
        RelationPredicate(
            "FIELD.ANALYSIS.TARGET_ARCH.V1",
            PredicateOperator.EQ,
            "sm_90a",
            EvidenceStage.ANALYSIS_INPUT,
        ),
        RelationPredicate(
            "FIELD.SEMANTIC.MMA_LOWERING_POLICY.V1",
            PredicateOperator.IN,
            ("wgmma_ss", "wgmma_rs"),
            EvidenceStage.SEMANTIC_DERIVED,
        ),
    )
)


STAGE_A_GATES = (
    KernelGateDescriptor(
        "GATE.H200.GEMM.V1",
        "experiments/reproducers/gate_vnext_phase3_schedule.py::case=gemm",
        (
            "TL.SEM.COPY.V1",
            "TL.SEM.GEMM.V1",
            "TL.PHY.HOPPER.WGMMA.V1",
            "TL.PHY.HOPPER.TMA.V1",
            "TL.PHY.HOPPER.REGISTER_POLICY.V1",
            "TL.PHY.HOPPER.LAUNCH_BOUNDS.V1",
        ),
        (
            "PHY.PROVENANCE.OCCURRENCE_PARTITION.001",
            "SCH.PHASE_ORIGIN.CANONICAL.001",
            "SCH.DEPENDENCY.CONSERVATION.001",
            "SCH.COMPLETENESS.ACTION_PHYSICAL.001",
        ),
        (
            "SEM.DECODER.COPY.V1",
            "SEM.DECODER.GEMM.V1",
            "PHY.EXTRACTOR.GENERATED_CUDA.V1",
            "SCH.PROJECTOR.RESOLVER.V1",
        ),
    ),
    KernelGateDescriptor(
        "GATE.H200.ATTENTION.V1",
        "experiments/reproducers/gate_vnext_phase3_schedule.py::case=persistent_attention",
        (
            "TL.SEM.COPY.V1",
            "TL.SEM.GEMM.V1",
            "TL.SEM.WGMMA_GEMM.V1",
            "TL.PHY.HOPPER.WGMMA.V1",
            "TL.PHY.HOPPER.TMA.V1",
            "TL.PHY.HOPPER.REGISTER_POLICY.V1",
            "TL.PHY.HOPPER.LAUNCH_BOUNDS.V1",
        ),
        (
            "PHY.PROVENANCE.OCCURRENCE_PARTITION.001",
            "SCH.PHASE_ORIGIN.CANONICAL.001",
            "SCH.DEPENDENCY.CONSERVATION.001",
            "SCH.STATE_CARRY.CONSERVATION.001",
            "SCH.PERIODIC.PROJECTION.001",
            "SCH.COMPLETENESS.ACTION_PHYSICAL.001",
        ),
        (
            "SEM.DECODER.COPY.V1",
            "SEM.DECODER.GEMM.V1",
            "SEM.DECODER.WGMMA_GEMM.V1",
            "PHY.EXTRACTOR.GENERATED_CUDA.V1",
            "SCH.PROJECTOR.RESOLVER.V1",
        ),
    ),
)


STAGE_A_RELATIONS = (
    SurfaceRelation(
        "REL.TL.GEMM.WGMMA.HOPPER.V1",
        ("TL.SEM.GEMM.V1",),
        ("TL.PHY.HOPPER.WGMMA.V1",),
        RelationKind.MAY_LOWER_TO,
        OriginKind.LOWERING_SELECTED,
        _HOPPER_WGMMA,
        (
            _source("src/cuda/op/gemm.cc", "Gemm lowering"),
            _source("src/cuda/codegen/codegen_cuda.cc", "ptx_wgmma_ss/ptx_wgmma_rs"),
        ),
        ("GATE.H200.GEMM.V1", "GATE.H200.ATTENTION.V1"),
    ),
    SurfaceRelation(
        "REL.TL.WGMMA_GEMM.WGMMA.HOPPER.V1",
        ("TL.SEM.WGMMA_GEMM.V1",),
        ("TL.PHY.HOPPER.WGMMA.V1",),
        RelationKind.MAY_LOWER_TO,
        OriginKind.LOWERING_SELECTED,
        _HOPPER_WGMMA,
        (
            _source("src/cuda/op/gemm.cc", "Gemm lowering"),
            _source("src/cuda/codegen/codegen_cuda.cc", "ptx_wgmma_ss/ptx_wgmma_rs"),
        ),
        ("GATE.H200.ATTENTION.V1",),
    ),
    SurfaceRelation(
        "REL.TL.COPY.TMA.HOPPER.V1",
        ("TL.SEM.COPY.V1",),
        ("TL.PHY.HOPPER.TMA.V1",),
        RelationKind.MAY_LOWER_TO,
        OriginKind.LOWERING_SELECTED,
        RelationPredicate(
            "FIELD.ANALYSIS.TARGET_ARCH.V1",
            PredicateOperator.EQ,
            "sm_90a",
            EvidenceStage.ANALYSIS_INPUT,
        ),
        (_source("src/cuda/op/copy.cc", "Copy TMA lowering"),),
        ("GATE.H200.GEMM.V1", "GATE.H200.ATTENTION.V1"),
    ),
    SurfaceRelation(
        "REL.TL.TMA_COPY.TMA.HOPPER.V1",
        ("TL.SEM.TMA_COPY.V1",),
        ("TL.PHY.HOPPER.TMA.V1",),
        RelationKind.MAY_LOWER_TO,
        OriginKind.LOWERING_SELECTED,
        AllOf(
            (
                RelationPredicate(
                    "FIELD.ANALYSIS.TARGET_ARCH.V1",
                    PredicateOperator.EQ,
                    "sm_90a",
                    EvidenceStage.ANALYSIS_INPUT,
                ),
                RelationPredicate(
                    "FIELD.SEMANTIC.COPY_TRANSPORT_INTENT.V1",
                    PredicateOperator.EQ,
                    "tma",
                    EvidenceStage.SEMANTIC_FACT,
                ),
            )
        ),
        (_source("src/cuda/op/copy.cc", "TMA copy lowering"),),
        (),
    ),
    SurfaceRelation(
        "REL.TL.REDUCE.ALLREDUCE.HOPPER.V1",
        ("TL.SEM.REDUCE.V1",),
        ("TL.PHY.HOPPER.ALLREDUCE.V1",),
        RelationKind.MAY_LOWER_TO,
        OriginKind.LOWERING_SELECTED,
        RelationPredicate(
            "FIELD.ANALYSIS.TARGET_ARCH.V1",
            PredicateOperator.EQ,
            "sm_90a",
            EvidenceStage.ANALYSIS_INPUT,
        ),
        (
            _source("src/backend/common/op/reduce.h", "AllReduce lowering"),
            _source("src/cuda/op/reduce.cc", "AllReduce rendering"),
        ),
    ),
    SurfaceRelation(
        "REL.TL.GEMM.REGISTER_POLICY.HOPPER.V1",
        ("TL.SEM.GEMM.V1",),
        ("TL.PHY.HOPPER.REGISTER_POLICY.V1",),
        RelationKind.INTRODUCED_BY_PASS,
        OriginKind.LOWERING_INTRODUCED,
        RelationPredicate(
            "FIELD.ANALYSIS.TARGET_ARCH.V1",
            PredicateOperator.EQ,
            "sm_90a",
            EvidenceStage.ANALYSIS_INPUT,
        ),
        (
            _source(
                "src/cuda/transform/annotate_warp_group_reg_alloc.cc",
                "AnnotateWarpGroupRegAlloc",
            ),
        ),
        ("GATE.H200.GEMM.V1", "GATE.H200.ATTENTION.V1"),
    ),
    SurfaceRelation(
        "REL.TL.WGMMA_GEMM.REGISTER_POLICY.HOPPER.V1",
        ("TL.SEM.WGMMA_GEMM.V1",),
        ("TL.PHY.HOPPER.REGISTER_POLICY.V1",),
        RelationKind.INTRODUCED_BY_PASS,
        OriginKind.LOWERING_INTRODUCED,
        RelationPredicate(
            "FIELD.ANALYSIS.TARGET_ARCH.V1",
            PredicateOperator.EQ,
            "sm_90a",
            EvidenceStage.ANALYSIS_INPUT,
        ),
        (
            _source(
                "src/cuda/transform/annotate_warp_group_reg_alloc.cc",
                "AnnotateWarpGroupRegAlloc",
            ),
        ),
        ("GATE.H200.ATTENTION.V1",),
    ),
)


STAGE_A_COVERAGES = (
    KernelCoverageDescriptor(
        "COVERAGE.H200.GEMM.V1",
        "gemm",
        (
            "TL.SEM.COPY.V1",
            "TL.SEM.GEMM.V1",
            "TL.PHY.HOPPER.WGMMA.V1",
            "TL.PHY.HOPPER.TMA.V1",
            "TL.PHY.HOPPER.REGISTER_POLICY.V1",
            "TL.PHY.HOPPER.LAUNCH_BOUNDS.V1",
        ),
        (
            "REL.TL.GEMM.WGMMA.HOPPER.V1",
            "REL.TL.COPY.TMA.HOPPER.V1",
            "REL.TL.GEMM.REGISTER_POLICY.HOPPER.V1",
        ),
        (
            "SEM.DECODER.COPY.V1",
            "SEM.DECODER.GEMM.V1",
            "PHY.EXTRACTOR.GENERATED_CUDA.V1",
            "SCH.PROJECTOR.PHASE_ORIGIN.V1",
            "SCH.PROJECTOR.DEPENDENCY.V1",
            "SCH.PROJECTOR.RESOLVER.V1",
        ),
        (
            "PHY.PROVENANCE.OCCURRENCE_PARTITION.001",
            "SCH.PHASE_ORIGIN.CANONICAL.001",
            "SCH.DEPENDENCY.CONSERVATION.001",
            "SCH.COMPLETENESS.ACTION_PHYSICAL.001",
        ),
        ("GATE.H200.GEMM.V1",),
    ),
    KernelCoverageDescriptor(
        "COVERAGE.H200.PERSISTENT_ATTENTION.V1",
        "persistent_attention",
        (
            "TL.SEM.COPY.V1",
            "TL.SEM.GEMM.V1",
            "TL.SEM.WGMMA_GEMM.V1",
            "TL.PHY.HOPPER.WGMMA.V1",
            "TL.PHY.HOPPER.TMA.V1",
            "TL.PHY.HOPPER.REGISTER_POLICY.V1",
            "TL.PHY.HOPPER.LAUNCH_BOUNDS.V1",
        ),
        (
            "REL.TL.GEMM.WGMMA.HOPPER.V1",
            "REL.TL.WGMMA_GEMM.WGMMA.HOPPER.V1",
            "REL.TL.COPY.TMA.HOPPER.V1",
            "REL.TL.GEMM.REGISTER_POLICY.HOPPER.V1",
            "REL.TL.WGMMA_GEMM.REGISTER_POLICY.HOPPER.V1",
        ),
        (
            "SEM.DECODER.COPY.V1",
            "SEM.DECODER.GEMM.V1",
            "SEM.DECODER.WGMMA_GEMM.V1",
            "PHY.EXTRACTOR.GENERATED_CUDA.V1",
            "SCH.PROJECTOR.PHASE_ORIGIN.V1",
            "SCH.PROJECTOR.DEPENDENCY.V1",
            "SCH.PROJECTOR.STATE_CARRY.V1",
            "SCH.PROJECTOR.PERIODIC.V1",
            "SCH.PROJECTOR.RESOLVER.V1",
        ),
        (
            "PHY.PROVENANCE.OCCURRENCE_PARTITION.001",
            "SCH.PHASE_ORIGIN.CANONICAL.001",
            "SCH.DEPENDENCY.CONSERVATION.001",
            "SCH.STATE_CARRY.CONSERVATION.001",
            "SCH.PERIODIC.PROJECTION.001",
            "SCH.COMPLETENESS.ACTION_PHYSICAL.001",
        ),
        ("GATE.H200.ATTENTION.V1",),
    ),
)


__all__ = ["STAGE_A_COVERAGES", "STAGE_A_GATES", "STAGE_A_RELATIONS"]
