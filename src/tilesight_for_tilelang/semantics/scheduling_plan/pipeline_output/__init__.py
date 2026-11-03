"""Single final P2 handoff to structural composition."""
from .contracts import (
    PipelineBoundary, PipelineFrontierEvent, PipelinePlan, PipelineOutput,
    pipeline_boundary,
)
from .assembly import assemble_pipeline_output
from .reporting import pipeline_output_report

__all__ = [
    'PipelineBoundary', 'PipelineFrontierEvent', 'PipelinePlan', 'PipelineOutput',
    'pipeline_boundary', 'assemble_pipeline_output', 'pipeline_output_report',
]
