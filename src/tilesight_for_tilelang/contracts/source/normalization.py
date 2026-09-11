"""Serializable evidence from source-only TIR normalization."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SourceNormalizationEvidence:
    schema_version: str
    pass_name: str
    tvm_version: str
    original_sha256: str
    analyzed_sha256: str
    original_script: str
    analyzed_script: str
