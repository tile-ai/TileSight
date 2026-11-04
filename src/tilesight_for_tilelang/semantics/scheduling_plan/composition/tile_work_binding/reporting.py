"""Report the post-P3 work-to-primitive binding without compiler objects."""
from dataclasses import asdict


def tile_work_binding_report(result):
    return {
        'schema': 'tilesight-tile-work-binding/v1',
        'input_digest': result.input_digest,
        'execution_status': 'completed_with_requirements' if result.requirements else 'completed',
        'operations': [dict(instance_id=row.instance_id, source_id=row.source_id,
                            actor=row.actor, primitive=asdict(row.primitive))
                       for row in result.operations],
        'requirements': [asdict(row) for row in result.requirements],
        'ledger': [asdict(row) for row in result.ledger],
        'assumptions': list(result.assumptions),
        'policy': asdict(result.policy),
    }
