"""Single final P2 handoff to structural composition."""
from .contracts import PipelinePlan, PipelineOutput
from .assembly import assemble_pipeline_output
from .reporting import pipeline_output_report

__all__ = ['PipelinePlan', 'PipelineOutput', 'assemble_pipeline_output', 'pipeline_output_report']
