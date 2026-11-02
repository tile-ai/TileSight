"""Detached final P2 report; representation readiness is separate from execution."""
from ....progress import fact


def pipeline_output_report(output):
    return fact(dict(schema='tilesight-pipeline-output/v1', input_identity=output.input_identity,
        summary=dict(execution_status='completed', plan_count=len(output.plans),
            constructed_body_count=sum(p.pipeline is not None for p in output.plans),
            unprojected_count=sum(p.pipeline is None for p in output.plans),
            requirement_count=sum(len(p.requirements) for p in output.plans)),
        plans=output.plans, deferred_scopes=output.deferred_scopes,
        outside_instances=tuple(i.instance_id for i in output.outside_instances)))
