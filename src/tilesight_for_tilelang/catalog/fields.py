"""Versioned condition-field vocabulary for catalog relations."""

from __future__ import annotations

from .types import (
    EvidenceStage,
    FieldDescriptor,
    FieldValueKind,
    PredicateOperator,
)

STAGE_A_FIELDS = (
    FieldDescriptor(
        "FIELD.ANALYSIS.TARGET_ARCH.V1",
        FieldValueKind.STRING,
        (EvidenceStage.ANALYSIS_INPUT,),
        (
            PredicateOperator.EQ,
            PredicateOperator.NE,
            PredicateOperator.IN,
            PredicateOperator.EXISTS,
        ),
    ),
    FieldDescriptor(
        "FIELD.SEMANTIC.MMA_LOWERING_POLICY.V1",
        FieldValueKind.STRING,
        (EvidenceStage.SEMANTIC_DERIVED,),
        (
            PredicateOperator.EQ,
            PredicateOperator.NE,
            PredicateOperator.IN,
            PredicateOperator.EXISTS,
        ),
    ),
    FieldDescriptor(
        "FIELD.SEMANTIC.COPY_TRANSPORT_INTENT.V1",
        FieldValueKind.STRING,
        (EvidenceStage.SEMANTIC_FACT, EvidenceStage.SEMANTIC_DERIVED),
        (
            PredicateOperator.EQ,
            PredicateOperator.NE,
            PredicateOperator.IN,
            PredicateOperator.EXISTS,
        ),
    ),
)


__all__ = ["STAGE_A_FIELDS"]
