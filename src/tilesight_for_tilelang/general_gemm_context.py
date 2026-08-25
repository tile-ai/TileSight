"""Active-SM rebinding for TileSight's architecture-bound GEMM costs.

TileSight's general GEMM binder expresses service at a full-wave, per-SM
scope.  The native executor already exposes ``WaveCostContext`` for repricing
an underfilled tail.  This adapter supplies that optional hook without
changing TileSight or feeding it measured kernel latency.
"""

from __future__ import annotations

from typing import Any

from .calibration import TmaStreamCalibration, WgmmaWorkloadCalibration


class ContextBoundGeneralGemmOracle:
    """Decorate a ``BoundGemmCostOracle`` with native wave context binding."""

    def __init__(
        self,
        base: Any,
        context: Any | None = None,
        tma_stream_calibration: TmaStreamCalibration | None = None,
        wgmma_workload_calibration: WgmmaWorkloadCalibration | None = None,
    ) -> None:
        self.base = base
        self.context = context
        self.tma_stream_calibration = tma_stream_calibration
        self.wgmma_workload_calibration = wgmma_workload_calibration
        # Preserve the public audit surface of the wrapped binder.
        self.op = base.op
        self.kernel = base.kernel
        self.arch = base.arch
        self.options = base.options
        self.tile_resources = base.tile_resources
        self.pipeline_arch = base.pipeline_arch
        self.breakdown = base.breakdown
        self.bound_kernel = base.bound_kernel

    def bind_context(self, context: Any) -> "ContextBoundGeneralGemmOracle":
        return ContextBoundGeneralGemmOracle(
            self.base,
            context,
            self.tma_stream_calibration,
            self.wgmma_workload_calibration,
        )

    def _tail_memory_service(self) -> float:
        service = self.breakdown.service
        if self.context is None:
            return service.memory_s
        active_ratio = (
            self.context.active_physical_sms / self.context.physical_sm_count
        )
        # DDR and L2 are device-shared resources: an underfilled wave uses only
        # its active-SM share. L1.5, SMEM, and Tensor service remain per-SM;
        # their architecture rates were converted from whole-device rates by
        # the original binder and therefore do not shrink with active SMs.
        return max(
            service.ddr_s * active_ratio,
            service.l2_s * active_ratio,
            service.l1_5_s,
            service.smem_s,
        )

    def _periodic_tma_service(self) -> float:
        calibration = self.tma_stream_calibration
        if calibration is None:
            return self._tail_memory_service()
        key = calibration.key
        active_sms = self._active_physical_sms()
        if active_sms != key.active_ctas:
            raise ValueError(
                "TMA workload calibration is exact-context only: "
                f"profile has {key.active_ctas} active CTAs, wave has {active_sms}"
            )
        return calibration.steady_service_s_per_iteration

    def _active_physical_sms(self) -> int:
        if self.context is None:
            return int(self.arch.sm_count)
        return int(self.context.active_physical_sms)

    def _resolve_boundary(self, phase: Any) -> Any:
        """Cost source-defined GEMM boundaries from resource capacities.

        This deliberately remains a coarse fallback.  It consumes semantic
        work and architecture capacities; it never consumes a measured phase
        or complete-kernel duration.
        """

        from tilesight.tilesight_new_api import ResourceTiming, Timing

        attrs = dict(phase.work.attrs)
        engine = attrs.get("engine")
        sm_count = int(self.arch.sm_count)
        active_sms = self._active_physical_sms()
        if engine == "cuda":
            duration = (
                float(phase.work.flops)
                * sm_count
                / float(self.arch.fp32_cuda_core_flops)
            )
            resource = "cuda"
        elif engine == "smem":
            duration = (
                float(phase.work.bytes)
                * sm_count
                / float(self.arch.smem_bandwidth)
            )
            resource = "smem"
        elif engine == "tma_store":
            byte_count = float(phase.work.bytes)
            duration = max(
                byte_count * active_sms / float(self.arch.ddr_bandwidth),
                byte_count * active_sms / float(self.arch.l2_bandwidth),
                byte_count * sm_count / float(self.arch.smem_bandwidth),
            )
            resource = "tma_store"
        else:
            raise KeyError(f"unsupported standalone GEMM phase {phase.name!r}")
        return Timing(
            latency=duration,
            resources=(ResourceTiming(resource, duration),),
        )

    def resolve(self, phase: Any) -> Any:
        schedule = self.breakdown.schedule
        if str(getattr(phase, "owner", "")).endswith("/standalone"):
            return self._resolve_boundary(phase)
        if phase.name == schedule.mma_phase and self.wgmma_workload_calibration is not None:
            from tilesight.tilesight_new_api import ResourceTiming, Timing

            service = self.base.resolve(phase)
            if len(service.resources) != 1:
                raise ValueError("WGMMA calibration expects one tensor resource interval")
            resource = service.resources[0]
            return Timing(
                latency=(
                    self.wgmma_workload_calibration.dependent_latency_s_per_iteration
                ),
                resources=(
                    ResourceTiming(
                        resource.resource,
                        resource.service_time,
                        offset=resource.offset,
                    ),
                ),
            )
        if phase.name not in (schedule.load_a_phase, schedule.load_b_phase):
            return self.base.resolve(phase)
        from tilesight.tilesight_new_api import ResourceTiming, Timing

        loop = self.kernel.periodic_loop(schedule.loop_name)
        phases = {item.name: item for item in loop.phases}
        copy_total = (
            phases[schedule.load_a_phase].work.bytes
            + phases[schedule.load_b_phase].work.bytes
        )
        share = phases[phase.name].work.bytes / copy_total
        duration = self._periodic_tma_service() * share
        return Timing(
            latency=duration,
            resources=(ResourceTiming(schedule.copy_resource, duration),),
        )

    def lower_periodic(self) -> Any:
        return self.bound_kernel.lower_periodic(self.breakdown.schedule.loop_name)


def bind_wave_context_to_general_gemm_oracle(
    oracle: Any,
    tma_stream_calibration: TmaStreamCalibration | None = None,
    wgmma_workload_calibration: WgmmaWorkloadCalibration | None = None,
) -> Any:
    """Return the adapter-owned context-capable view of a bound GEMM oracle."""

    if isinstance(oracle, ContextBoundGeneralGemmOracle):
        if tma_stream_calibration is not None:
            oracle.tma_stream_calibration = tma_stream_calibration
        if wgmma_workload_calibration is not None:
            oracle.wgmma_workload_calibration = wgmma_workload_calibration
        return oracle
    return ContextBoundGeneralGemmOracle(
        oracle,
        tma_stream_calibration=tma_stream_calibration,
        wgmma_workload_calibration=wgmma_workload_calibration,
    )
