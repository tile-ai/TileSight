"""Source access instance and data-version proof records."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineAccessInstance:
    instance_id: str
    source_phase_id: str
    access_id: str
    buffer_id: str
    actor_id: str
    access_kind: str
    intervals: tuple[tuple[int, int], ...]
    entry_version: bool
    interval_pieces: tuple[tuple[tuple[int, int], ...], ...] = ()

    def __post_init__(self):
        if self.interval_pieces:
            access_rectangles(self)


def access_rectangles(access):
    """Exact rectangles, preserving legacy rank-zero and single rectangles.

    Sparse records are canonical disjoint strips in one varying dimension.
    An empty legacy interval tuple is a scalar, never a sparse bounding box.
    """
    pieces = access.interval_pieces
    if not pieces:
        return (access.intervals,)
    if access.intervals or len(pieces) < 2 or len(pieces) > 4096:
        raise ValueError("invalid_sparse_access_contract")
    rank = len(pieces[0])
    if not rank or any(
        len(piece) != rank or any(
            type(lo) is not int or type(hi) is not int or lo < 0 or lo >= hi
            for lo, hi in piece
        ) for piece in pieces
    ):
        raise ValueError("invalid_sparse_access_rectangle")
    varying = [d for d in range(rank) if any(p[d] != pieces[0][d] for p in pieces)]
    if len(varying) != 1:
        raise ValueError("non_strip_sparse_access")
    d = varying[0]
    if any(a[d][1] >= b[d][0] for a, b in zip(pieces, pieces[1:])):
        raise ValueError("noncanonical_sparse_access")
    return pieces


@dataclass(frozen=True)
class OrderedAsyncAccessRelation:
    """Access-specific program order; never a phase completion/issue edge."""

    source_instance_id: str
    source_access_id: str
    target_instance_id: str
    target_access_id: str
    source_operation_id: str
    actor_id: str
    buffer_id: str
    intervals: tuple[tuple[int, int], ...]
    operation_signature: str
    actor_domain_digest: str
    evidence_ids: tuple[str, ...]
    protocol: str = "cuda.wgmma.same_shape_accumulator.v1"


@dataclass(frozen=True)
class SourcePipelineDataProof:
    accesses: tuple[PipelineAccessInstance, ...]
    read_versions: tuple[tuple[str, str, tuple[str, ...]], ...]
    static_dependency_dispositions: tuple[tuple[str, str], ...]
    unresolved: tuple[str, ...]
    status: str
    projection_digest: str
    ordered_async_relations: tuple[OrderedAsyncAccessRelation, ...] = ()
