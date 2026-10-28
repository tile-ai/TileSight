"""JSON report of WS ownership and ordered source references."""
from ..participant_domains import participant_report


def ws_report(scope):
    return dict(scope_id=scope.scope_id, body_ref=list(scope.body_ref),
        recognition_basis=scope.recognition_basis,
        status='complete' if not scope.issues else 'completed_with_diagnostics',
        roles=[dict(role_id=r.role_id, participants=participant_report(r.participants),
            activation=r.activation, participant_basis='declaration' if r.activation == 'inactive' else 'effective',
            fragment_refs=[list(p) for p in r.fragment_refs], loop_refs=[list(p) for p in r.loop_refs],
            operation_refs=list(r.operation_refs), issuer_refs=list(r.issuer_refs)) for r in scope.roles],
        common_operation_refs=list(scope.common_operation_refs),
        declaration_refs=[list(p) for p in scope.declaration_refs],
        synchronization_refs=list(scope.synchronization_refs),
        barrier_references=[dict(operation_ref=b.operation_ref, occurrence=list(b.occurrence),
            storage_ref=b.storage_ref, indices=[str(i) for i in b.indices]) for b in scope.barrier_references],
        issues=list(scope.issues), origin_scope_refs=list(scope.origin_scope_refs), protocol_analysis='not_run')
