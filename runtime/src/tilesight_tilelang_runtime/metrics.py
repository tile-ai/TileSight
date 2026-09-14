"""One metric registry owns units, feedback categories and counter scopes."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MetricSpec:
    name: str
    key: str
    unit: str
    category: str
    layer: str = "kernel"
    direction: str = "none"
    path: str = "all"
    denominator: str | None = None

    def payload(self):
        return asdict(self)


def _registry():
    values = []
    def add(name, key, unit, category="C", layer="kernel", direction="none", path="all", denominator=None):
        values.append(MetricSpec(name, key, unit, category, layer, direction, path, denominator))
    for shape in ("grid", "block", "cluster"):
        for axis in "xyz":
            add(f"launch__{shape}_dim_{axis}", f"{shape}_{axis}", "count", "A")
    for name in ("registers_per_thread", "registers_per_thread_allocated", "sm_count"):
        add("launch__" + name, name, "count", "A")
    add("launch__cluster_size", "cluster_size", "count", "A")
    for name in ("static", "dynamic", "driver", "allocated"):
        add("launch__shared_mem_per_block_" + name, "smem_" + name, "byte", "A")
    for name in ("blocks", "registers", "shared_mem", "warps", "barriers"):
        add("launch__occupancy_limit_" + name, "cta_limit_" + name, "count", "A")
    add("device__attribute_compute_capability_major", "cc_major", "count", "A")
    add("device__attribute_compute_capability_minor", "cc_minor", "count", "A")
    add("gpu__time_duration.sum", "duration_s", "second")
    for direction, op in (("read", "ld"), ("write", "st")):
        add(f"dram__bytes_{direction}.sum", f"dram_{direction}_bytes", "byte", "B", "ddr", direction)
        add(f"lts__t_sectors_op_{direction}.sum", f"l2_{direction}_sectors", "sector", "B", "l2", direction)
        for kind, unit in (("requests", "request"), ("sectors", "sector")):
            add(f"l1tex__t_{kind}_pipe_lsu_mem_global_op_{op}.sum", f"global_{direction}_{kind}", unit, "B", "l1tex", direction, "lsu")
        add(f"l1tex__t_sectors_pipe_lsu_mem_global_op_{op}_lookup_hit.sum", f"l1tex_{direction}_hit_sectors", "sector", "B", "l1tex", direction, "lsu", f"global_{direction}_sectors")
        add(f"lts__t_sectors_op_{direction}_lookup_hit.sum", f"l2_{direction}_hit_sectors", "sector", "B", "l2", direction, "all", f"l2_{direction}_sectors")
    add("lts__t_sector_hit_rate.pct", "l2_hit_pct", "percent", "B", "l2", denominator="l2_all_sectors")
    add("lts__t_sectors.sum", "l2_all_sectors", "sector", "B", "l2")
    add("sm__warps_active.avg.pct_of_peak_sustained_active", "achieved_occupancy_pct", "percent")
    add("sm__warps_active.avg.per_cycle_active", "active_warps", "count")
    add("sm__maximum_warps_per_active_cycle_pct", "theoretical_occupancy_pct", "percent")
    add("sm__inst_executed.avg.per_cycle_active", "ipc", "count")
    for pipe in ("tensor", "fma", "sfu"):
        add(f"sm__pipe_{pipe}_cycles_active.avg.pct_of_peak_sustained_elapsed", f"{pipe}_utilization_pct", "percent")
    for layer in ("dram", "l1tex", "lts"):
        add(f"{layer}__throughput.avg.pct_of_peak_sustained_elapsed", f"{layer}_bandwidth_pct", "percent", layer=layer)
    for stall in ("barrier", "long_scoreboard", "short_scoreboard", "wait", "not_selected"):
        add(f"smsp__warp_issue_stalled_{stall}_per_warp_active.pct", "stall_" + stall + "_pct", "percent")
    for direction, op in (("read", "ld"), ("write", "st")):
        add(f"l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{op}.sum", f"bank_conflicts_{direction}", "count", layer="shared")
        add(f"l1tex__t_sectors_pipe_lsu_mem_local_op_{op}.sum", f"local_{direction}_sectors", "sector", layer="local", direction=direction)
    add("l1tex__data_pipe_lsu_wavefronts_mem_shared.sum", "shared_wavefronts", "count", layer="shared")
    add("lts__t_sectors_op_atom.sum", "atomic_sectors", "sector", layer="l2")
    add("smsp__inst_executed.sum", "dynamic_instructions", "count")
    add("smsp__thread_inst_executed_pred_on.sum", "predicate_on_instructions", "count")
    add("smsp__sass_branch_targets_threads_divergent.sum", "divergent_branch_threads", "count")
    add("sm__cycles_elapsed.avg.per_second", "sm_frequency_hz", "hertz")
    for stat in ("min", "max", "avg"):
        add(f"sm__cycles_active.{stat}", f"sm_active_cycles_{stat}", "cycle")
    # Architecture/version dependent: query availability; never treat absence as zero.
    add("sm__inst_executed_pipe_tma.sum", "tma_instructions", "count", "B", "tma", path="tma")
    return tuple(values)


METRICS = _registry()
BY_NAME = {item.name: item for item in METRICS}
BY_KEY = {item.key: item for item in METRICS}
