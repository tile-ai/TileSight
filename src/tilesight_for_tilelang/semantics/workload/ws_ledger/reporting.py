"""Detached ledger report; completion is not a timing-readiness claim."""
from ....progress import fact


def ledger_report(ledgers):
    return fact(dict(schema='tilesight-ws-workload-ledger/v1',
        status='partial' if any(x.status=='partial' for x in ledgers) else 'complete',
        quantity_basis='per_source_operation; existing_serial_weights_applied_once',
        protocol_policy='unchanged_integer_counts; no_protocol_scaling',
        timing_projection='not_applied',
        scopes=[dict(scope_id=x.scope_id, status=x.status, rows=x.rows, sources=x.sources,
                     external_references=x.external_references, issues=x.issues) for x in ledgers]))
