"""Shared closed-Program result for legacy staged and S1-S7 frontends."""
from dataclasses import dataclass, field
from ...progress import fact


@dataclass
class AnalysisProfile:
    table: object = None
    binding: object = None
    stages: dict = field(default_factory=dict)
    work_report: dict = field(default_factory=dict)
    projection_report: dict = field(default_factory=dict)
    ws_workload_report: dict = field(default_factory=dict)
    ws_count_report: dict = field(default_factory=dict)
    ws_projection_report: tuple = ()
    pipeline_output_report: dict = field(default_factory=dict)
    tile_work_report: dict = field(default_factory=dict)
    failure: dict | None = None
    backend_revision: str | None = None
    identity: dict = field(default_factory=dict)
    observation: dict | None = None
    baseline_binding: object = None
    arch_name: str = ''
    arch_profile: str = ''
    backend_source_root: str | None = None
    schedule_backend: str = 'tilesight'
    model_route: str = 'staged'
    frontend_report: dict = field(default_factory=dict)
    approximation: dict | None = None
    compiler_inference: dict = field(default_factory=dict)

    def payload(self):
        result = self.binding.result if self.binding else None
        launch_name = self.table.launch.name if self.table is not None and hasattr(self.table, 'launch') else 'main'
        launch = result.launches[launch_name] if result is not None else None
        baseline = self.baseline_binding.result if self.baseline_binding else result
        cluster = self.binding.cluster_accounting if self.binding else None
        if cluster and launch is not None:
            cluster = dict(cluster, slots=launch.slots, waves=launch.waves,
                           active_sms=launch.active_sms, tail_clusters=launch.tail_work_units,
                           temporal_scope='representative_cta', quantity_scope='all_physical_ctas')
        return {'schema': 'tilesight-staged-analysis/v1', 'model_route': self.model_route,
            'frontend': self.frontend_report, 'approximation': self.approximation,
            'compiler_inference': self.compiler_inference,
            'status': 'failed' if self.failure else 'complete' if result is not None else 'pending',
            'passes': self.stages, 'failure': self.failure, 'backend_revision': self.backend_revision,
            'schedule_backend': self.schedule_backend,
            'event_timelines': self.binding.timelines if self.binding else (),
            'cluster_accounting': fact(cluster),
            'workload': self.work_report, 'instance_projection': self.projection_report,
            'ws_workload': self.ws_workload_report,
            'ws_task_counts': self.ws_count_report,
            'ws_projection': self.ws_projection_report,
            'pipeline_output': self.pipeline_output_report,
            'tile_work_binding': self.tile_work_report,
            'program_table': self.table.payload() if self.table else None,
            'table_digest': self.table.digest if self.table else None,
            'consumed_table_digest': self.binding.table_digest if self.binding else None,
            'requirements': fact(self.binding.requirements) if self.binding else [],
            'assumptions': fact(self.binding.assumptions) if self.binding else [],
            'operation_ids': dict(self.binding.operation_ids or {}) if self.binding else {},
            'identity': self.identity, 'observation': self.observation,
            'baseline_estimate': {'kernel_body_s': baseline.launches[launch_name].kernel_body_s,
                                  'residency': (self.baseline_binding or self.binding).residency} if baseline is not None else None,
            'residency_decision': fact((self.baseline_binding or self.binding).residency_decision)
                if self.binding else None,
            'scheduling': scheduling_summary(result),
            'estimate': {'kernel_body_s': launch.kernel_body_s,
                         'residency': self.binding.residency} if launch else None}


def scheduling_summary(result):
    """Expose public solver bounds without duplicating the schedule witness."""
    if result is None:
        return []
    return [dict(region=path, groups=[dict(work_group_id=g.work_group_id,
        trip_count=g.trip_count, total_s=g.total_s, estimate_scope=g.estimate_scope,
        ii={k:v for k,v in g.ii.to_dict().items() if k != 'witness'}
        if g.ii is not None else None) for g in region.groups])
        for path, region in result.regions.items()]


