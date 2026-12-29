"""Kernels that compute and communicate on one NVSwitch node, described by a tile program and its communication.

    node = Node("b200", ranks=8)
    program = gemm_program(m=M, n=N, k=K, ..., mapper=local_first(M // 256, N // 256, 8, group=12))
    node.predict(program, AllGather("A", dim=0, engine=Multicast(sms=8, tile=(256, 128))), sms_per_tile=2)

The program is the tile program of one rank, as for a single GPU. Its input tensors have their size after the
communication, its output tensors the size before it. A communication names a tensor of the program, the dimension
that is split over the ranks, the engine that moves the bytes, and what a tile waits for. Everything else follows
from the program: the bytes, the tiles that need remote data, their order on each SM slot, and the number of waves.
"""
from __future__ import annotations

import copy
import heapq
import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from tilesight.power import DVFSPrediction, PowerModel, predict as predict_compute, run_times
from tilesight.program import Context, Options
from tilesight.program.contract import Launch, Load, Persistent, Program, Store, walk_ops

from .fusion import FusedPrediction, solve_fused
from .nvlink import B200_NVLINK, H200_NVLINK, NVLinkProfile, Transfer
from .pruning import ScheduleCandidate
from .row_profiles import MulticastService, row_multicast_service
from .switch_collectives import switch_collective

WAITS = ("tile", "step", "shard", "all", "stream")


# ---- how the bytes move

@dataclass(frozen=True)
class Multicast:
    """sms SMs push the rank's shard to all ranks in blocks of tile elements and signal every finished row of blocks.

    window is the number of blocks in flight per SM. calibration is "auto" (the eight-GPU measurement of this
    producer, also used for four GPUs), "two_gpu" (the bandwidth curve of the GPU profile, for other producers),
    or a MulticastService."""

    sms: int
    tile: Tuple[int, ...]
    window: int = 3
    calibration: Union[str, MulticastService] = "auto"

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.sms, self.window, *self.tile)) or not self.tile:
            raise ValueError("expected positive SMs, window and block shape")
        if not isinstance(self.calibration, MulticastService) and self.calibration not in ("auto", "two_gpu"):
            raise ValueError("calibration must be auto, two_gpu or a MulticastService")


@dataclass(frozen=True)
class CopyEngine:
    """Copy engines pull the remote shards one peer after another at the link rate. Needs no SM."""


@dataclass(frozen=True)
class RemoteAdd:
    """Every tile adds its result to the memory of the owner instead of storing it."""


# ---- what is communicated

@dataclass(frozen=True)
class AllGather:
    """Input tensor split over the ranks along dim. wait: what a tile needs before it starts.

    tile    the rows of blocks that it reads (a counter per row)
    step    every loop iteration waits for its own rows; for a tensor that is split along a loop
    shard   the complete shard of the peer that it reads from (a flag per peer)
    all     the complete tensor
    stream  no order is known: wave i of w waits for the first i/w of the bytes

    axis names the work axis or loop of the program that walks dim; it is derived when every dimension is tiled."""

    tensor: str
    dim: int = 0
    engine: Union[Multicast, CopyEngine] = CopyEngine()
    wait: str = "tile"
    axis: Optional[str] = None

    def __post_init__(self):
        if self.wait not in WAITS:
            raise ValueError("wait must be one of " + ", ".join(WAITS))
        if not isinstance(self.engine, (Multicast, CopyEngine)):
            raise ValueError("all-gather needs a Multicast or CopyEngine")


@dataclass(frozen=True)
class AllToAll(AllGather):
    """As AllGather, for a tensor whose parts all come from different ranks, one part from each."""

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.engine, CopyEngine):
            raise ValueError("all-to-all needs a CopyEngine")


@dataclass(frozen=True)
class ReduceScatter:
    """Output tensor of partial sums. The part along dim that a peer owns is added to its memory."""

    tensor: str
    dim: int = 0
    engine: RemoteAdd = RemoteAdd()
    axis: Optional[str] = None


Communication = Union[AllGather, ReduceScatter]


@dataclass(frozen=True)
class Collective:
    """A separate communication kernel in a sequence. size as in switch_collective: bytes of one rank's full tensor."""

    op: str
    size: int


# ---- the critical path of tiles and communication

@dataclass(frozen=True)
class Timeline:
    """Longest path over the SM slots, for any compute time.

    length is the work of the longest slot (tiles, or loop iterations if tiles differ). A path (ready, rest) means:
    data arrives at ready, and rest work on that slot can only follow. first_ready is the earliest start of a slot."""

    length: float
    waves: int
    paths: Tuple[Tuple[float, float], ...]
    comm_end_s: float
    first_ready_s: float = 0.
    out_link_s: float = 0.
    out_hop_s: float = 0.

    def compute_end(self, compute_s: float) -> float:
        if not math.isfinite(compute_s) or compute_s < 0:
            raise ValueError("invalid compute time")
        period = compute_s / self.length
        return max([compute_s, self.comm_end_s] + [t + n * period for t, n in self.paths])

    def duration(self, compute_s: float) -> float:
        end = self.compute_end(compute_s)
        if not self.out_link_s:
            return end
        # The last wave still sends its share. If the link is slower, it is busy from the end of the first wave.
        w = self.waves
        last = end + self.out_hop_s + self.out_link_s / w
        if w == 1:
            return last
        return max(last, self.first_ready_s + compute_s / w + 2 * self.out_hop_s + self.out_link_s)


def _pareto(paths):
    keep: List[Tuple[float, float]] = []
    for t, n in sorted(set(paths), reverse=True):
        if not keep or n > keep[-1][1]:
            keep.append((t, n))
    return tuple(reversed(keep))


@dataclass(frozen=True)
class _Input:
    """Arrival of one tensor at one rank."""

    axis: str
    wait: str
    ranks: int
    rank: int
    tiles: int                     # tiles along axis
    rows: Tuple[Tuple[int, int], ...]    # per tile: first and last (owner, row of blocks) as one index
    rows_per_shard: int
    blocks_per_row: int
    in_flight: int                 # further blocks that may still be under way when a row is signaled
    one_by_one: bool               # peers one after another, or all at once
    hop_s: float
    link_s: float

    def arrival(self, row: int) -> float:
        owner, r = divmod(row, self.rows_per_shard)
        if owner == self.rank:
            return 0.
        blocks = self.rows_per_shard * self.blocks_per_row
        if self.wait == "shard":
            done = 1.
        else:
            done = min(blocks, (r + 1) * self.blocks_per_row + self.in_flight) / blocks
        if self.one_by_one:
            done = ((owner - self.rank) % self.ranks - 1 + done) / (self.ranks - 1)
        return self.hop_s + self.link_s * done

    def ready(self, index: int) -> float:
        first, last = self.rows[index]
        if self.one_by_one:
            return max(self.arrival(r) for r in range(first, last + 1))
        ends = {first, last, *(r for r in range(first, last + 1) if (r + 1) % self.rows_per_shard == 0)}
        return max(map(self.arrival, ends))


# ---- reading the tile program

def _launch(program: Program) -> Launch:
    if len(program.launches) != 1:
        raise ValueError("expected a program with one launch; use Node.sequence for several kernels")
    return program.launches[0]


def _move(launch: Launch, comm: Communication):
    kind = Store if isinstance(comm, ReduceScatter) else Load
    found = [s for s in walk_ops(launch.body, launch.name) if isinstance(s.op, kind) and s.op.access is not None and s.op.access.tensor == comm.tensor]
    if len(found) != 1:
        raise ValueError("expected exactly one %s of tensor %r in the program, found %d" % (kind.__name__.lower(), comm.tensor, len(found)))
    return found[0]


@dataclass(frozen=True)
class _Tensor:
    axis: str
    is_loop: bool
    tiles: int          # tiles along the split dimension
    tile: int           # its tile size in elements
    extent: int         # its elements
    bytes: int          # of the whole tensor
    shape: Tuple[int, ...]       # elements per dimension
    copies: int                  # number of tiles with the same position, from indices such as batch or head


def _tensor(launch: Launch, comm: Communication) -> _Tensor:
    site, where = _move(launch, comm), "%s(%r)" % (type(comm).__name__, comm.tensor)
    access = site.op.access
    axes, shape = access.index_map.work_axes, access.tensor_shape
    if shape is None:
        raise ValueError(where + ": the program does not give the tensor shape")
    if not 0 <= comm.dim < len(shape):
        raise ValueError(where + ": dim is outside the tensor")
    trips = {a.name: a.extent for a in launch.work_axes}
    loops = set(site.loop_ids)
    for loop in loops:                    # tiles may run different numbers of iterations, as in causal attention
        trips[loop] = max(_trips(launch, loop).values())
    axis = comm.axis or (axes[comm.dim] if len(axes) == len(shape) else None)
    if axis is None or axis not in axes:
        raise ValueError(where + ": name the axis of the program that walks dim %d (one of %s)" % (comm.dim, ", ".join(axes)))
    grid = [-(-e // t) for e, t in zip(shape, access.tile_shape)]
    if trips[axis] != grid[comm.dim]:
        raise ValueError(where + ": axis %r has %d tiles, dim %d needs %d" % (axis, trips[axis], comm.dim, grid[comm.dim]))
    copies = math.prod(trips[a] for a in axes) / math.prod(grid)         # indices such as batch and head that are not tile dimensions
    size = math.prod(shape) * access.element_bytes * copies
    if copies != int(copies) or size != int(size):
        raise ValueError(where + ": the tiles of the program do not cover the tensor evenly")
    return _Tensor(axis, axis in loops, trips[axis], access.tile_shape[comm.dim], shape[comm.dim], int(size), tuple(shape), int(copies))


def _trips(launch: Launch, loop_id: str) -> Dict[str, int]:
    loop = launch.loop(loop_id)
    return {name: launch.bound_trip_count(loop, group) for name, group in launch.effective_work_units().groups}


def reserve(program: Program, slots: int) -> Program:
    """The program with persistent CTAs on slots SM slots that take the tiles in turn."""
    launch = _launch(program)
    count = launch.work_count
    slots = min(slots, count)
    if slots < 1:
        raise ValueError("no SM is left for the tiles")
    parts = tuple(tuple((i, i + 1) for i in range(s, count, slots)) for s in range(slots))
    return replace(program, launches=(replace(launch, scheduler=Persistent(parts)),))


def _weights(launch: Launch) -> List[int]:
    """Loop iterations per tile, in launch order. All ones if the tiles do not differ."""
    units = launch.effective_work_units()
    work = {name: sum(launch.bound_trip_count(loop, group) for loop in launch.loops()) or 1 for name, group in units.groups}
    if len(set(work.values())) == 1:
        return [1] * units.total_count
    return [work[g] for g in units.instance_group_ids()]


def _chains(launch: Launch, slots: int, weights: Sequence[int]) -> List[List[int]]:
    if isinstance(launch.scheduler, Persistent):
        return [[i for a, b in part for i in range(a, b)] for part in launch.scheduler.partitions]
    chains: List[List[int]] = [[] for _ in range(min(slots, len(weights)))]
    heap = [(0, s) for s in range(len(chains))]
    for i, w in enumerate(weights):
        t, s = heapq.heappop(heap)
        chains[s].append(i)
        heapq.heappush(heap, (t + w, s))
    return chains


def _timeline(launch: Launch, slots: int, inputs: Sequence[_Input], loops: Dict[str, bool], out_link_s: float, out_hop_s: float) -> Timeline:
    weights = _weights(launch)
    chains = [c for c in _chains(launch, slots, weights) if c]
    length = max(sum(weights[i] for i in c) for c in chains)
    waves = max(map(len, chains))
    end = max([0.] + [x.hop_s + x.link_s for x in inputs])
    paths, first = [], 0.
    exact = [x for x in inputs if x.wait in ("tile", "step", "shard")]
    for x in inputs:
        if x.wait == "all" or (x.wait == "stream" and waves == 1):
            paths.append((x.hop_s + x.link_s, length))
            first = max(first, x.hop_s + x.link_s)
        elif x.wait == "stream":
            # The first wave waits for its share. The last wave waits for the last byte.
            paths += [(x.hop_s + x.link_s / waves, length), (2 * x.hop_s + x.link_s, length / waves)]
            first = max(first, x.hop_s + x.link_s / waves)
    if exact:
        coords = launch.instance_coordinates()
        names = launch.work_axis_names
        groups = launch.effective_work_units().instance_group_ids()
        trips = {x.axis: _trips(launch, x.axis) for x in exact if loops[x.axis]}       # iteration j reads tile j
        cache: Dict[Tuple[int, int], float] = {}

        def ready(k, x, index):
            if (k, index) not in cache:
                cache[k, index] = x.ready(index)
            return cache[k, index]

        starts = []
        for chain in chains:
            rest = sum(weights[i] for i in chain)
            begin = 0.
            for n, i in enumerate(chain):
                for k, x in enumerate(exact):
                    if not loops[x.axis]:
                        t = ready(k, x, coords[i][names.index(x.axis)])
                        steps = ((t, rest),)
                    else:
                        count = trips[x.axis][groups[i]]
                        times = [ready(k, x, j) for j in range(count)]
                        steps = (tuple((t, rest - weights[i] * j / count) for j, t in enumerate(times)) if x.wait == "step"
                                 else ((max(times), rest),))
                    paths.extend(s for s in steps if s[0])
                    if n == 0:
                        begin = max(begin, steps[0][0])
                rest -= weights[i]
            paths = list(_pareto(paths))
            starts.append(begin)
        first = max(first, min(starts))
    return Timeline(length, waves, _pareto(paths), end, first, out_link_s, out_hop_s)


# ---- results

@dataclass(frozen=True)
class KernelPrediction:
    """Per call of one kernel. overhead_s holds the launches around it."""

    fused: FusedPrediction
    timeline: Timeline
    transfers: Tuple[Transfer, ...]
    comm_sms: int
    slots: int
    overhead_s: float
    program: Program = field(repr=False, compare=False)

    @property
    def body_s(self) -> float:
        return self.fused.solution.activity.duration_s

    @property
    def total_s(self) -> float:
        return self.body_s + self.overhead_s

    @property
    def compute_s(self) -> float:
        return self.fused.compute_s

    @property
    def clock_hz(self) -> float:
        return self.fused.solution.f_target_hz

    @property
    def power_w(self) -> float:
        return self.fused.solution.power.total_w

    @property
    def bottleneck(self) -> str:
        """pipeline (tiles and communication), hbm, l2, or link"""
        return self.fused.bottleneck

    def candidate(self, index: int, tile: Tuple[int, int, int], stages: int) -> ScheduleCandidate:
        """Entry for shortlist()."""
        return ScheduleCandidate(index, tile, stages, self.comm_sms, self.body_s, self.compute_s)


@dataclass(frozen=True)
class SequencePrediction:
    steps: Tuple[Tuple[str, float], ...]

    @property
    def total_s(self) -> float:
        return sum(t for _, t in self.steps)


# ---- the node

def _sm_pair(arch, latency):
    """Two SMs that share one tile as one logical SM: half the SMs, twice the per-SM capacities and ports."""
    a = copy.deepcopy(arch)
    a.sm_count //= 2
    a.l1_5_group_size //= 2
    for name in ("configurable_smem_capacity", "tmem_capacity_per_sm", "register_capacity_per_sm", "max_blocks_per_sm",
                 "lsu_bytes_per_cycle", "lsu_global_bytes_per_cycle", "issue_warp_instr_per_cycle", "tcgen05_max_m"):
        if getattr(a, name, None):
            setattr(a, name, getattr(a, name) * 2)
    return a, replace(latency, load_bytes_per_cycle=2 * latency.load_bytes_per_cycle, store_bytes_per_cycle=2 * latency.store_bytes_per_cycle)


@dataclass(frozen=True)
class Node:
    """ranks H200 or B200 GPUs behind one NVSwitch, one process per GPU, all with the same program.

    hop_s is the delay of one transfer, by default 2.5 us per doubling of the ranks.
    link replaces the measured NVLink of the GPU, e.g. replace(B200_NVLINK, link_gbs=1500.)."""

    gpu: str
    ranks: int = 8
    hop_s: Optional[float] = None
    launch_s: float = 10e-6
    link: Optional[NVLinkProfile] = None

    def __post_init__(self):
        if self.gpu not in ("h200", "b200") or type(self.ranks) is not int or self.ranks < 2:
            raise ValueError("expected h200 or b200 and at least two ranks")
        if self.hop_s is None:
            object.__setattr__(self, "hop_s", 2.5e-6 * math.log2(self.ranks))
        if not all(math.isfinite(x) and x >= 0 for x in (self.hop_s, self.launch_s)):
            raise ValueError("invalid hop or launch time")
        if self.link is not None and self.link.gpu != self.gpu:
            raise ValueError("the link belongs to another GPU")

    @property
    def profile(self) -> NVLinkProfile:
        return self.link or (H200_NVLINK if self.gpu == "h200" else B200_NVLINK)

    def arch(self, sms_per_tile: int = 1):
        """(architecture, latencies) of one GPU for the tile program."""
        from tilesight.arch.b200 import B200
        from tilesight.arch.h200_sxm import H200_SXM
        from tilesight.program.latency_model import B200_LATENCY, H200_SXM_LATENCY
        if sms_per_tile == 1:
            return (H200_SXM().set_to_microbench(), H200_SXM_LATENCY) if self.gpu == "h200" else (B200().set_to_microbench(), B200_LATENCY)
        if sms_per_tile == 2 and self.gpu == "b200":
            return _sm_pair(B200().set_to_microbench(), B200_LATENCY)
        raise ValueError("a tile runs on one SM, or on two SMs of a B200")

    # -- one kernel

    def place(self, program: Program, comms: Sequence[Communication], *, sms_per_tile: int = 1, persistent: Optional[bool] = None) -> Program:
        """The program on the SMs that the communication leaves. persistent=None: only if SMs are reserved."""
        sms = sum(c.engine.sms for c in comms if isinstance(c.engine, Multicast))
        slots = (self.profile.sms - sms) // sms_per_tile
        launch = _launch(program)
        if isinstance(launch.scheduler, Persistent):
            if launch.scheduler.cta_count > slots:
                raise ValueError("the program uses %d slots, the communication leaves %d" % (launch.scheduler.cta_count, slots))
            return program
        if persistent is False and sms:
            raise ValueError("SMs are reserved for communication, so the tiles need persistent CTAs")
        return reserve(program, slots) if (sms or persistent) else program

    def timeline(self, program: Program, comms: Sequence[Communication], *, sms_per_tile: int = 1, rank: int = 0) -> Tuple[Timeline, Tuple[Transfer, ...]]:
        """Critical path and transfers of a placed program, from its accesses, tile order and slots alone."""
        if not 0 <= rank < self.ranks:
            raise ValueError("rank is outside the node")
        launch, comms = _launch(program), tuple(comms)
        slots = self.profile.sms // sms_per_tile
        inputs, transfers, loops = [], [], {}
        out_link = out_hop = 0.
        for comm in comms:
            t = _tensor(launch, comm)
            if t.extent % self.ranks:
                raise ValueError("%s(%r): %d elements do not split over %d ranks" % (type(comm).__name__, comm.tensor, t.extent, self.ranks))
            shard, sms = t.extent // self.ranks, None
            if isinstance(comm, ReduceScatter):
                if out_link:
                    raise ValueError("a kernel has one output store for a remote add to replace")
                if t.is_loop:
                    raise ValueError("the output must be split along a work axis")
                transfer = Transfer(self.profile, "add", t.bytes, self.ranks, self.hop_s)
                transfers.append(transfer)
                out_link, out_hop = transfer.link_s, transfer.hop_s
                continue
            engine, row, per_row, in_flight, link = comm.engine, t.tile, 1, 0, None
            if isinstance(engine, Multicast):
                if len(engine.tile) != len(t.shape):
                    raise ValueError("%s(%r): the blocks need one size per tensor dimension" % (type(comm).__name__, comm.tensor))
                row = engine.tile[comm.dim]
                per_row = t.copies * math.prod(e // b for d, (e, b) in enumerate(zip(t.shape, engine.tile)) if d != comm.dim)
                if shard % row or any(e % b for e, b in zip(t.shape, engine.tile)):
                    raise ValueError("%s(%r): the shard is not a whole number of %s blocks" % (type(comm).__name__, comm.tensor, engine.tile))
                transfer = Transfer(self.profile, "multicast", t.bytes, self.ranks, self.hop_s, engine.sms)
                in_flight = engine.sms * engine.window - 1
                link = self._multicast_s(transfer, engine, shard // row, per_row)
            else:
                row = min(row, shard) if comm.wait != "shard" else shard
                if shard % row:
                    row = math.gcd(row, shard)
                transfer = Transfer(self.profile, "store", t.bytes, self.ranks, self.hop_s)
            transfers.append(transfer)
            rows = tuple((i * t.tile // row, (min(t.extent, (i + 1) * t.tile) - 1) // row) for i in range(t.tiles))
            if comm.wait == "step" and not t.is_loop:
                raise ValueError("wait='step' needs a tensor that is split along a loop; %r is a work axis" % t.axis)
            loops[t.axis] = t.is_loop
            inputs.append(_Input(t.axis, comm.wait, self.ranks, rank, t.tiles, rows, shard // row, per_row, in_flight,
                                 isinstance(engine, CopyEngine), self.hop_s, transfer.link_s if link is None else link))
        if len(inputs) > 1:                   # the inputs share the link and finish together
            total = sum(x.link_s for x in inputs)
            inputs = [replace(x, link_s=total) for x in inputs]
        return _timeline(launch, slots, inputs, loops, out_link, out_hop), tuple(transfers)

    def _multicast_s(self, transfer: Transfer, engine: Multicast, rows: int, per_row: int) -> float:
        if engine.calibration == "two_gpu":
            return transfer.link_s
        block = transfer.size // (self.ranks * rows * per_row)
        srv = engine.calibration
        if srv == "auto":
            srv = row_multicast_service(self.gpu, self.ranks, block, engine.window)
        elif (srv.gpu, srv.ranks, srv.block_bytes, srv.chunks) != (self.gpu, self.ranks, block, engine.window):
            raise ValueError("multicast calibration does not match this producer")
        return srv.transfer_s(transfer.size, rows, per_row, engine.sms, self.profile.link_gbs)

    def compute(self, program: Program, *, sms_per_tile: int = 1, options: Optional[Options] = None, data: str = "gaussian",
                temp_c: Optional[float] = None) -> DVFSPrediction:
        """The tiles of a placed program without communication. Reuse it for kernels that differ only in the communication."""
        arch, latency = self.arch(sms_per_tile)
        if options is None:
            persistent = isinstance(_launch(program).scheduler, Persistent)
            options = Options(cache="fast", ii_mode="resource_ii", unit_overlap="producer_prefetch" if persistent else "none")
        extra = {"sm_per_slot": sms_per_tile} if sms_per_tile > 1 else {}
        return predict_compute(program, arch, PowerModel.load(self.profile.power_calibration), full_grid=True, data=data, temp_c=temp_c,
                               context=Context(latency_model=latency), options=options, **extra)

    def predict(self, program: Program, comms: Union[Communication, Sequence[Communication]], *, sms_per_tile: int = 1,
                persistent: Optional[bool] = None, options: Optional[Options] = None, data: str = "gaussian", rank: int = 0,
                compute: Optional[DVFSPrediction] = None, clock: str = "dvfs", temp_c: Optional[float] = None,
                hbm_fraction: float = 1., launches: int = 2) -> KernelPrediction:
        """One kernel with overlapped communication, at the clock that the power limit allows.

        persistent places the tiles on persistent CTAs even if no SM is reserved. compute reuses the result of
        Node.compute for the same placed program. clock="max" ignores the power limits, clock="short" keeps only the
        limit that holds for the first tens of milliseconds after idle. launches counts the kernel
        launches around the body (by default the kernel and a barrier)."""
        comms = (comms,) if isinstance(comms, (AllGather, ReduceScatter)) else tuple(comms)
        if not comms:
            raise ValueError("no communication: use tilesight.power.predict for a single-GPU kernel")
        program = self.place(program, comms, sms_per_tile=sms_per_tile, persistent=persistent)
        line, transfers = self.timeline(program, comms, sms_per_tile=sms_per_tile, rank=rank)
        compute = compute or self.compute(program, sms_per_tile=sms_per_tile, options=options, data=data, temp_c=temp_c)
        launch = _launch(program)
        slots = (launch.scheduler.cta_count if isinstance(launch.scheduler, Persistent)
                 else min(launch.work_count, self.profile.sms // sms_per_tile))
        if compute.activity.active_sms != slots * sms_per_tile:
            raise ValueError("the program runs on %g SMs, its schedule on %d; one resident tile per SM slot is modeled"
                             % (compute.activity.active_sms, slots * sms_per_tile))
        sms = sum(c.engine.sms for c in comms if isinstance(c.engine, Multicast))
        link = line.out_link_s + (line.comm_end_s - self.hop_s if line.comm_end_s else 0.)
        end = line.comm_end_s if line.comm_end_s else line.out_link_s + line.out_hop_s
        fused = solve_fused(compute, transfers, line.duration, comm_sms=sms, comm_end_s=end, hbm_fraction=hbm_fraction,
                            temp_c=temp_c, clock=clock, link_s=link)
        return KernelPrediction(fused, line, transfers, sms, slots, launches * self.launch_s, program)

    def predict_run(self, program: Program, comms: Union[Communication, Sequence[Communication]], calls: int, warmup: int = 0,
                    **options: Any) -> float:
        """Mean seconds of ``calls`` calls of one kernel after ``warmup`` others, starting from idle GPUs: both power
        limits of tilesight/power/window.py. ``options`` go to predict."""
        short, long = (self.predict(program, comms, clock=c, **options) for c in ("short", "dvfs"))
        times = run_times(PowerModel.load(self.profile.power_calibration), short.total_s, short.power_w, long.total_s, long.power_w,
                          warmup + calls)          # both powers are averages over a call with its launch overhead
        return sum(times[warmup:]) / calls

    # -- several kernels, one after another

    def collective_s(self, collective: Collective) -> float:
        return switch_collective(self.profile, collective.op, collective.size, self.ranks, launch_s=self.launch_s, hop_s=2.5e-6)

    def sequence(self, *steps: Union[Collective, KernelPrediction, DVFSPrediction]) -> SequencePrediction:
        """Kernels without overlap: separate collectives, fused kernels, and local kernels (results of Node.compute)."""
        out = []
        for step in steps:
            if isinstance(step, Collective):
                out.append((step.op, self.collective_s(step)))
            elif isinstance(step, KernelPrediction):
                out.append(("+".join(t.primitive for t in step.transfers) + " kernel", step.total_s))
            elif isinstance(step, DVFSPrediction):
                out.append(("local kernel", step.kernel_body_s + self.launch_s))
            else:
                raise ValueError("expected a Collective, a KernelPrediction or a DVFSPrediction")
        if not out:
            raise ValueError("expected at least one step")
        return SequencePrediction(tuple(out))
