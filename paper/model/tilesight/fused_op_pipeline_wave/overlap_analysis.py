from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from dataclasses import dataclass
from dataclasses import field
import itertools
import logging
import warnings

log = logging.getLogger(__name__)

_DEPRECATED_RECURSIVE_API_MESSAGE = (
    "{entry_point}() is a deprecated LoopNode-based overlap API retained for "
    "legacy case studies; use KernelIR.lower_periodic() with "
    "schedule_periodic_dag() for constructive periodic scheduling"
)


def _warn_deprecated_recursive_api(entry_point: str) -> None:
    warnings.warn(
        _DEPRECATED_RECURSIVE_API_MESSAGE.format(entry_point=entry_point),
        DeprecationWarning,
        stacklevel=3,
    )


@dataclass
class HardwareUsage:
    ddr_time: float = 0.0
    l2_time: float = 0.0
    l1_5_time: float = 0.0        # L1.5 cache (per-group passive cache)
    smem_time: float = 0.0
    tmem_time: float = 0.0        # Tensor Memory (Blackwell tcgen05 ld/st datapath)
    tensor_time: float = 0.0      # tensor core
    cuda_time: float = 0.0        # cuda core (FMA)
    sfu_time: float = 0.0         # special function unit
    network_time: float = 0.0

    @property
    def total_no_overlap(self):
        return (self.ddr_time + self.l2_time + self.l1_5_time + self.smem_time
                + self.tmem_time + self.tensor_time + self.cuda_time + self.sfu_time
                + self.network_time)

    @property
    def total_full_overlap(self):
        return max(self.ddr_time, self.l2_time, self.l1_5_time, self.smem_time,
                   self.tmem_time, self.tensor_time, self.cuda_time, self.sfu_time,
                   self.network_time)

    def __add__(self, other):
        return HardwareUsage(
            ddr_time=self.ddr_time + other.ddr_time,
            l2_time=self.l2_time + other.l2_time,
            l1_5_time=self.l1_5_time + other.l1_5_time,
            smem_time=self.smem_time + other.smem_time,
            tmem_time=self.tmem_time + other.tmem_time,
            tensor_time=self.tensor_time + other.tensor_time,
            cuda_time=self.cuda_time + other.cuda_time,
            sfu_time=self.sfu_time + other.sfu_time,
            network_time=self.network_time + other.network_time,
        )


@dataclass
class OpGroup:
    name: str
    usage: HardwareUsage
    depends_on: List['OpGroup'] = field(default_factory=list)
    is_loop: bool = False
    loop_node: Optional['LoopNode'] = None

    @property
    def latency(self):
        return self.usage.total_full_overlap


@dataclass
class LoopNode:
    name: str
    sub_groups: List[OpGroup]
    num_iters: int
    sw_pipeline_stage: int = 1
    is_inner_loop: bool = False


def _build_dag(groups: List[OpGroup]) -> Tuple[List[List[int]], List[int], bool]:
    n = len(groups)
    group_to_idx = {id(g): i for i, g in enumerate(groups)}
    adj = [[] for _ in range(n)]
    in_degree = [0] * n
    has_deps = False

    for j, g in enumerate(groups):
        for dep in g.depends_on:
            dep_id = id(dep)
            if dep_id in group_to_idx:
                i = group_to_idx[dep_id]
                adj[i].append(j)
                in_degree[j] += 1
                has_deps = True

    return adj, in_degree, has_deps


def all_topological_sorts_builtin(groups: List[OpGroup]) -> List[List[int]]:
    adj, in_degree, has_deps = _build_dag(groups)
    n = len(groups)

    if not has_deps:
        return [list(p) for p in itertools.permutations(range(n))]

    results = []
    current = []

    def dfs():
        if len(current) == n:
            results.append(list(current))
            return
        for i in range(n):
            if in_degree[i] == 0 and i not in current:
                current.append(i)
                for j in adj[i]:
                    in_degree[j] -= 1
                dfs()
                current.pop()
                for j in adj[i]:
                    in_degree[j] += 1

    dfs()
    return results


def hw_usage_from_resources(ddr_io, l2_io, smem_io, arch,
                            tensor_flops=0, cuda_flops=0, sfu_flops=0,
                            max_util=0.9, l1_5_io=0, tmem_io=0):
    sm = arch.sm_count
    ddr_t = ddr_io / arch.ddr_bandwidth * sm / max_util if arch.ddr_bandwidth > 0 else 0
    l2_t = l2_io / arch.l2_bandwidth * sm / max_util if arch.l2_bandwidth > 0 else 0
    l1_5_bw = getattr(arch, 'l1_5_bandwidth', 0)
    l1_5_t = l1_5_io / l1_5_bw * sm / max_util if l1_5_bw > 0 and l1_5_io > 0 else 0
    smem_t = smem_io / arch.smem_bandwidth * sm / max_util if arch.smem_bandwidth > 0 else 0
    tmem_bw = getattr(arch, 'tmem_bandwidth', 0)
    tmem_t = tmem_io / tmem_bw * sm / max_util if tmem_bw > 0 and tmem_io > 0 else 0

    tensor_t = tensor_flops / arch.fp16_tensor_flops * sm / max_util if arch.fp16_tensor_flops > 0 and tensor_flops > 0 else 0
    cuda_t = cuda_flops / arch.fp32_cuda_core_flops * sm / max_util if arch.fp32_cuda_core_flops > 0 and cuda_flops > 0 else 0
    sfu_t = sfu_flops / arch.sfu_flops * sm / max_util if hasattr(arch, 'sfu_flops') and arch.sfu_flops > 0 and sfu_flops > 0 else 0

    return HardwareUsage(ddr_time=ddr_t, l2_time=l2_t, l1_5_time=l1_5_t,
                         smem_time=smem_t, tmem_time=tmem_t, tensor_time=tensor_t,
                         cuda_time=cuda_t, sfu_time=sfu_t)


def _validate_schedule_order(groups: List[OpGroup], order: List[int]) -> None:
    """Validate that ``order`` is a dependency-legal permutation.

    ``model_overlap`` normally supplies a topological ordering, but
    ``simulate_schedule`` is also a public helper used directly by case studies.
    Failing loudly here avoids silently treating an unfinished predecessor as if
    it completed at time zero.
    """
    n = len(groups)
    if len(order) != n or set(order) != set(range(n)):
        raise ValueError(
            f"order must be a permutation of 0..{n - 1}; got {order!r}")

    position = {group_idx: pos for pos, group_idx in enumerate(order)}
    group_to_idx = {id(group): idx for idx, group in enumerate(groups)}
    for group_idx, group in enumerate(groups):
        for dependency in group.depends_on:
            dependency_idx = group_to_idx.get(id(dependency))
            # A dependency outside this scheduling scope is handled by the
            # enclosing loop and therefore does not constrain the local order.
            if dependency_idx is None:
                continue
            if position[dependency_idx] >= position[group_idx]:
                raise ValueError(
                    f"illegal topological order: {group.name!r} appears before "
                    f"dependency {dependency.name!r}")


def simulate_schedule(groups: List[OpGroup], stage: int,
                      order: List[int]) -> Tuple[float, Dict]:
    _validate_schedule_order(groups, order)

    total = HardwareUsage()
    for idx in order:
        total = total + groups[idx].usage

    if stage <= 1:
        lat = sum(groups[idx].latency for idx in order)
    else:
        lat = total.total_full_overlap

    return lat, {
        'ddr_time': total.ddr_time,
        'l2_time': total.l2_time,
        'l1_5_time': total.l1_5_time,
        'smem_time': total.smem_time,
        'tmem_time': total.tmem_time,
        'tensor_time': total.tensor_time,
        'cuda_time': total.cuda_time,
        'sfu_time': total.sfu_time,
        'network_time': total.network_time,
    }


def model_overlap(groups: List[OpGroup], stage: int,
                  try_all_orders: bool = False) -> Tuple[float, Dict]:
    n = len(groups)
    if n == 0:
        return 0.0, {}

    if not try_all_orders:
        return simulate_schedule(groups, stage, list(range(n)))

    legal_orders = all_topological_sorts_builtin(groups)

    if not legal_orders:
        # A recurrence is not an ordinary within-iteration dependency.  It
        # needs an explicit iteration distance in the periodic-DAG model;
        # silently falling back to source order would contradict the validator
        # above and, more importantly, hide a cyclic graph.
        raise ValueError(
            "dependency graph has no legal topological order; encode "
            "loop-carried recurrences with an iteration distance"
        )

    best_lat = float('inf')
    best_util = {}
    best_order = None
    for order in legal_orders:
        lat, util = simulate_schedule(groups, stage, order)
        if lat < best_lat:
            best_lat = lat
            best_util = util
            best_order = order

    if best_order is not None:
        order_names = [groups[i].name for i in best_order]
        log.info("Selected legal order (%d candidates): %s, lat=%.3e",
                 len(legal_orders), order_names, best_lat)

    return best_lat, best_util


def analyze_loop(node: LoopNode, stage: int) -> Tuple[float, Dict]:
    new_stage = node.sw_pipeline_stage * stage

    if node.is_inner_loop:
        lat_per_iter, util_per_iter = model_overlap(
            node.sub_groups, new_stage, try_all_orders=True)

        if new_stage <= 1:
            total = node.num_iters * lat_per_iter
        else:
            depth = new_stage - 1
            serial_per_iter = sum(g.latency for g in node.sub_groups)
            prologue = min(depth, node.num_iters) * serial_per_iter if depth > 0 else 0
            steady_iters = max(node.num_iters - depth, 0)
            steady = steady_iters * lat_per_iter
            epilogue_per_iter = sum(
                max(g.usage.tensor_time, g.usage.cuda_time, g.usage.sfu_time,
                    g.usage.tmem_time)
                for g in node.sub_groups)
            epilogue = min(depth, node.num_iters) * epilogue_per_iter if depth > 0 else 0
            total = prologue + steady + epilogue

        total_util = {k: v * node.num_iters for k, v in util_per_iter.items()}

        return total, total_util

    else:
        metrics_list = []
        for sg in node.sub_groups:
            if sg.is_loop and sg.loop_node is not None:
                lat, util = analyze_loop(sg.loop_node, new_stage)
            else:
                lat, util = model_overlap([sg], stage)
            metrics_list.append((lat, util))

        total_lat = sum(m[0] for m in metrics_list)

        merged_util = {}
        if metrics_list:
            for key in metrics_list[0][1]:
                merged_util[key] = sum(m[1].get(key, 0) for m in metrics_list)

        return total_lat * node.num_iters, merged_util


def _overlap_analysis_legacy_impl(
    root_node: LoopNode,
    tiles_per_sm: int = 1,
    num_iters_override: int = None,
) -> Tuple[float, Dict]:
    """Run the legacy implementation without emitting a nested warning."""
    if num_iters_override is not None:
        root_node.num_iters = num_iters_override

    per_tile_lat, util = analyze_loop(root_node, tiles_per_sm)
    return per_tile_lat, util


def overlap_analysis(root_node: LoopNode, tiles_per_sm: int = 1,
                     num_iters_override: int = None) -> Tuple[float, Dict]:
    _warn_deprecated_recursive_api("overlap_analysis")
    return _overlap_analysis_legacy_impl(
        root_node,
        tiles_per_sm=tiles_per_sm,
        num_iters_override=num_iters_override,
    )


def make_op_group(name: str, arch, ddr_io=0, l2_io=0, smem_io=0,
                  tensor_flops=0, cuda_flops=0, sfu_flops=0,
                  max_util=0.9, depends_on=None, l1_5_io=0, tmem_io=0) -> OpGroup:
    usage = hw_usage_from_resources(
        ddr_io, l2_io, smem_io, arch,
        tensor_flops=tensor_flops, cuda_flops=cuda_flops,
        sfu_flops=sfu_flops, max_util=max_util, l1_5_io=l1_5_io, tmem_io=tmem_io)
    return OpGroup(name=name, usage=usage,
                   depends_on=depends_on if depends_on else [])


def make_loop(name: str, sub_groups: List[OpGroup], num_iters: int,
              sw_pipeline_stage: int = 1, is_inner: bool = True) -> LoopNode:
    return LoopNode(
        name=name, sub_groups=sub_groups,
        num_iters=num_iters, sw_pipeline_stage=sw_pipeline_stage,
        is_inner_loop=is_inner)
