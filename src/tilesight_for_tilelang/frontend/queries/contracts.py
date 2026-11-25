"""Immutable source nodes; graph edges keep alternatives and evaluation sites."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SourceEdge:
    kind: str  # payload, prior, alternative, control, entry, carried, publication
    ref: str | None
    context_ref: str | None = None
    expression: bool = False
    guards: tuple = ()
    bindings: tuple = ()


@dataclass(frozen=True)
class SourceNode:
    definition_ref: str | None
    kind: str
    edges: tuple = ()
    coverage: str = 'unknown'
    visibility: str = 'unknown'
    reason: str | None = None
    # Publication evidence is selected once; consumers project values/origins.
    publication_ref: str | None = None
    path_proofs: tuple = ()


@dataclass(frozen=True)
class QueryRequest:
    expression_ref: str
    evaluation_context_ref: str
    assumption_context_ref: str
    bindings: tuple = ()
    purpose: str = 'value_dependency'
    context_identity: tuple = ()
    structural: bool = False


@dataclass(frozen=True)
class QueryBudget:
    definitions: int = 4096
    coordinates: int = 16384
    expressions: int = 8192
