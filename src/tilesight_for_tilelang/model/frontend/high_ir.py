"""High-level semantic preparation, independent of request routing and costs."""
from dataclasses import replace

from tilesight_for_tilelang.model.analysis import build_source_dag


def prepare_high_ir_source(snapshot, *, kernel_id, specialization=None, source_ref=None):
    snapshot.verify()
    source = build_source_dag(snapshot.source_prim_func, kernel_id=kernel_id,
                             target_arch=snapshot.target_arch,
                             specialization=dict(specialization or {}), source_ref=source_ref)
    source = replace(source, source_evidence=snapshot.evidence())
    validate_high_ir_source(source, snapshot)
    return source


def validate_high_ir_source(source, snapshot):
    """Validate only source evidence; shared input/request proof has its own owner."""
    snapshot.verify()
    if source.source_evidence != snapshot.evidence():
        raise ValueError("prepared source evidence differs from high-level snapshot")
    normalization = source.normalization
    if normalization is None or normalization.original_sha256 != snapshot.source_sha256:
        raise ValueError("source normalization differs from prepared high-level snapshot")
    if source.bundle.execution_selection is not None or source.bundle.device_execution is not None:
        raise ValueError("high-level source cannot borrow compiled execution evidence")
    if source.observed_inputs is not None:
        raise ValueError("RUNTIME_ASSOCIATION_UNPROVED: high-level source has no runtime association")
