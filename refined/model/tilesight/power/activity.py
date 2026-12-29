"""Kernel activity in the power model's event classes, from a TileSight analysis.

The power model (``model.py``) charges energy per event.  Its event classes are chosen per machine so that each one
is (a) produced by the performance model for every kernel and (b) excited in isolation by one microbenchmark of
that machine's calibration library.  A calibration names its event set (``PowerModel.event_set``):

event set "h200" (microbenchmark on h200 wgmma / TMA / LSU, docs/features.md):

  tensor_bf16_flop / tensor_fp8_flop / tensor_tf32_flop   semantic FLOPs of tensor-core work, by operand dtype
  fma_lane / alu_lane / sfu_op                            CUDA-core lane operations by pipe, SFU operations
  mma_operand_byte                                        shared-memory operand reads of tensor-core instructions
                                                          (wgmma SS / RS operands): they toggle with the operand data
  smem_read_byte                                          other shared-memory reads (LDS, LDSM)
  smem_write_byte                                         shared-memory writes that are not TMA fills
  tma_l15_byte / tma_l2_byte / tma_dram_byte              global -> shared bytes over TMA, by the level that
                                                          served them (L1.5 hit, L2 hit, DRAM); include the fill
  lsu_l15_byte / lsu_l2_byte / lsu_dram_byte              the same over the LSU path (LDG, LDGSTS)
  store_byte                                              global stores (die side)
  mem_read_byte / mem_write_byte                          DRAM traffic (memory-side energy)

  Levels follow TileSight's request accounting: L1.5-served = l1_5_read_request - l2_read_request,
  L2-served = l2_read_request - ddr_read, DRAM-served = ddr_read.

event set "b200" (microbenchmark on b200 tcgen05 / TMA / LSU, docs/features.md):
  the "h200" classes with the tensor work split by instruction (B200's GT GEMMs are fp16 x fp16 with an fp16
  accumulator, the H200 reference was bf16 with fp32):

  tensor_f16h_flop     fp16 operands, fp16 accumulator (the op spec's accumulation_dtype)
  tensor_f16_flop      fp16 operands, fp32 accumulator
  tensor_bf16_flop / tensor_fp8_flop / tensor_tf32_flop   as "h200"
  every other class    as "h200" (mma_operand_byte = SMEM operand reads of tcgen05.mma)

  Tile padding (h200 / b200): tensor FLOPs a tile executes beyond the problem's useful ones (an M or N smaller than the
  MMA tile, a K tail) run on TMA's out-of-bounds zero fill.  Their energy depends on which operand is zero
  (pad_bench.py, docs/features.md): rows of A zero (M padding) with B data cost about
  half the reference energy, rows of B zero (N padding) about the zero-data energy, both zero (K tail, M and N) the
  zero-data energy.  ``tile_padding`` (default: on for "b200") splits every tensor op's executed work by the analysis
  itself: u = useful / executed FLOPs of the op, phi_A / phi_B = useful / executed bytes of the loads filling its first
  (A, M side) / second (B, N side) operand buffer, so phi_M = u / phi_B, phi_N = u / phi_A, phi_K = phi_A phi_B / u and
      "<class>"         u                            both operands carry data
      "<class>@pad_m"   (1 - phi_M) phi_N phi_K      A rows zero, B data   (model: the data class "pad_m")
      "<class>@pad_n"   phi_M (1 - phi_N) phi_K      B rows zero, A data   (model: "pad_n")
      "<class>@zero"    the rest                     both zero             (model: the zero-data factor)
  (an op whose operand loads are not found: all of its padding as "@zero").  ``useful_tensor_flops`` (the problem's
  useful tensor FLOPs, e.g. 2MNK of a GEMM; the 2026-10-12 evaluation) overrides it with one launch-wide fraction
  booked as "@zero".

  ``dram_read_bytes`` (h200 / b200): measured DRAM read bytes of the launch (e.g. ncu dram__bytes_read); bytes are
  moved between the L2 / L1.5-served and DRAM-served classes of the main load path, requested bytes unchanged.

  The GEMM pipeline (b200; kappa_bench.py, docs/features.md): a tensor mainloop fed by
  TMA through an mbarrier stage ring draws more than its tensor and TMA events cost in the calibration's kernels:
  tma_feed_byte      requested bytes of the TMA loads whose destination buffer a tensor op reads (extra energy per
                     byte of the operand stream, mem_path data factor)
  tma_feed_l15_byte  their L1.5-served part (a GEMM's L1.5 hits cost about an L2 hit, not the broadcast pattern's
                     L1.5 energy: the difference)
  mma_kblock         executions of tensor ops x sm_per_slot (one full / empty handshake and commit per stage and CTA)
  A calibration without their energies ignores them.

  ``sm_per_slot`` (b200 only): physical SMs per scheduling slot of the analysed arch, 2 for the 2-SM logical-SM arch of
  the B200 evaluations (one slot = a CTA pair), so active_sms counts physical SMs (the per-SM-cycle term).

event set "b6000" (microbenchmark on power_dvfs mma.sync / cp.async, docs/features.md):

  tensor_flop         tensor work in FLOPs of 16-bit types (fp16 / bf16; issue-equivalent FLOPs incl. padding)
  tensor_flop_f16acc  the same with fp16 accumulation (CUTLASS h-GEMMs), when the caller says so (tensor_accum)
  tensor_flop_fp8     tensor work of 8-bit types (fp8 / int8)
  ffma_flop           CUDA-core work (FMA-peak FLOP convention: instructions x 2 per lane)
  sfu_op              SFU (MUFU) operations
  smem_byte           SMEM reads + writes (cp.async / TMA fills, ldmatrix / LDS reads)
  l2cp_byte           with smem_fill="l2": SMEM fills from L2 (cp.async / TMA): bytes that are both an L2 read
                      request and an SMEM write, booked once on their own path instead of in l2_byte and smem_byte
  l2_byte             L2 requests (reads + writes; DRAM misses pass through L2 and are counted here too)
  dram_rd_byte        DRAM reads
  dram_wr_byte        DRAM writes
  issue_instr         warp instructions issued (from the issue-slot demand; informational unless calibrated)

  tensor_flop_bf16    16-bit tensor work with bf16 operands, when the program is given (its work items carry the
                      operand dtype; the analysis result alone does not tell bf16 from fp16)
  Register-file operand traffic of the MMA is not a separate event: it is proportional to tensor FLOPs for a given
  instruction shape and is part of the per-FLOP tensor energy measured with the same instruction.

event set "mi210" (microbenchmark on mi210 docs/features.md):

  tensor_fp16_flop / tensor_fp16_m16_flop  fp16 MFMA work, fp32 accumulation: 32x32x8 / 16x16x16
  valu_flop / sfu_op                       lane instruction equivalents x 2 / lane SFU operations
  lds_read_byte / lds_write_byte           separate LDS reads and register-mediated fills
  l2_byte                                 all L2 requests, including HBM transit
  mem_read_byte / mem_write_byte           HBM traffic

  MFMA shape is caller metadata. VALU uses the blended performance-model convention;
  different VALU opcodes have not been calibrated separately.
"""
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from tilesight.tilesight_new_api.program.generic_oracle import OP_LANES

TENSOR_DTYPE_CLASS = {
    "bf16": "tensor_bf16_flop", "fp16": "tensor_bf16_flop", "f16": "tensor_bf16_flop",
    "fp8": "tensor_fp8_flop", "e4m3": "tensor_fp8_flop", "e5m2": "tensor_fp8_flop",
    "fp8_e4m3": "tensor_fp8_flop", "fp8_e5m2": "tensor_fp8_flop",
    "tf32": "tensor_tf32_flop", "fp32": "tensor_tf32_flop",
    "int8": "tensor_fp8_flop",
}
EVENT_CLASSES = (
    "tensor_bf16_flop", "tensor_fp8_flop", "tensor_tf32_flop", "mma_operand_byte", "fma_lane", "alu_lane", "sfu_op",
    "smem_read_byte", "smem_write_byte", "tma_l15_byte", "tma_l2_byte", "tma_dram_byte",
    "lsu_l15_byte", "lsu_l2_byte", "lsu_dram_byte", "store_byte", "mem_read_byte", "mem_write_byte",
)
EVENT_CLASSES_B6000 = (
    "tensor_flop", "tensor_flop_f16acc", "tensor_flop_bf16", "tensor_flop_fp8", "ffma_flop", "sfu_op", "smem_byte",
    "l2cp_byte", "l2_byte", "dram_rd_byte", "dram_wr_byte", "issue_instr",
)
EVENT_CLASSES_B200 = ("tensor_f16h_flop", "tensor_f16_flop") + tuple(c for c in EVENT_CLASSES) + (
    "tma_feed_byte", "tma_feed_l15_byte", "mma_kblock")
EVENT_CLASSES_MI210 = (
    "tensor_fp16_flop", "tensor_fp16_m16_flop", "valu_flop", "sfu_op", "lds_read_byte", "lds_write_byte", "l2_byte",
    "mem_read_byte", "mem_write_byte",
)
EVENT_SETS = {"h200": EVENT_CLASSES, "b200": EVENT_CLASSES_B200, "b6000": EVENT_CLASSES_B6000,
              "mi210": EVENT_CLASSES_MI210}
# Operand-data groups: every class of a group shares one data factor per data class (reference data = 1).  Event
# sets whose calibration has a factor per class (b6000) need no group.
EVENT_GROUP = {
    "tensor_bf16_flop": "tensor", "tensor_fp8_flop": "tensor", "tensor_tf32_flop": "tensor", "mma_operand_byte": "tensor",
    "tensor_f16h_flop": "tensor", "tensor_f16_flop": "tensor",
    "fma_lane": "fma", "alu_lane": "fma", "sfu_op": "fma",
    "smem_read_byte": "smem", "smem_write_byte": "smem",
    "tma_l15_byte": "mem_path", "tma_l2_byte": "mem_path", "tma_dram_byte": "mem_path",
    "lsu_l15_byte": "mem_path", "lsu_l2_byte": "mem_path", "lsu_dram_byte": "mem_path", "store_byte": "mem_path",
    "tma_feed_byte": "mem_path", "tma_feed_l15_byte": "mem_path",
    "mem_read_byte": "hbm", "mem_write_byte": "hbm",
}


@dataclass(frozen=True)
class Activity:
    """Event counts of one launch (per launch, not per second), its duration at the clock it was analysed at,
    and the footprint the power model needs."""

    duration_s: float
    sm_clock_hz: float                      # effective SM clock the duration was computed at
    active_sms: float
    events: Tuple[Tuple[str, float], ...]
    data: str = "gaussian"                  # operand data class (tensor / memory energies depend on it)
    gap_s: float = 0.0                      # idle time between back-to-back launches
    label: str = ""
    notes: Tuple[str, ...] = field(default_factory=tuple)
    endpoint_j: float = 0.0  # GPU-side communication energy per invocation, not switch energy

    def count(self, cls: str) -> float:
        return dict(self.events).get(cls, 0.0)

    @property
    def counts(self) -> Dict[str, float]:
        return dict(self.events)

    def rates(self) -> Dict[str, float]:
        """Events per second while the kernel runs."""
        if self.duration_s <= 0:
            return {}
        return {k: v / self.duration_s for k, v in self.events if v}

    @property
    def tensor_flops(self) -> float:
        return sum(v for k, v in self.events if k.startswith("tensor_"))

    def to_dict(self) -> Dict[str, Any]:
        return {"duration_s": self.duration_s, "sm_clock_hz": self.sm_clock_hz, "active_sms": self.active_sms,
                "events": dict(self.events), "data": self.data, "gap_s": self.gap_s, "label": self.label,
                "notes": list(self.notes), **({"endpoint_j": self.endpoint_j} if self.endpoint_j else {})}


def _accumulators(program: Any) -> Dict[str, str]:
    """Accumulation dtype of every op that declares one (path -> dtype name)."""
    out = {}
    for site in program.op_sites():
        acc = getattr(getattr(site.op, "spec", None), "accumulation_dtype", None)
        if acc is not None:
            out[site.path] = acc.name
    return out


def _tensor_class_b200(dtypes: set, accumulation: str) -> str:
    dt = sorted(dtypes)[0] if dtypes else "fp16"
    if dt in ("fp16", "f16"):
        return "tensor_f16h_flop" if accumulation in ("fp16", "f16") else "tensor_f16_flop"
    return TENSOR_DTYPE_CLASS.get(dt, "tensor_bf16_flop")


def _work_items(program: Any) -> Dict[str, Tuple[Tuple[str, str, str, float], ...]]:
    out = {}
    for site in program.op_sites():
        spec = getattr(site.op, "spec", None)
        if spec is None:
            continue
        out[site.path] = tuple((w.engine.name, w.dtype.name, w.op_class, float(w.semantic_flops))
                               for w in spec.work_items)
    return out


def _pick_launch(result: Any, launch: Optional[str]) -> str:
    if launch is not None:
        return launch
    if len(result.launches) == 1:
        return next(iter(result.launches))
    return max(result.launches, key=lambda name: result.launches[name].kernel_body_s)


def _analysed_sm_clock(result: Any) -> float:
    """The SM clock the analysis used: the Context's clock override (Hz), else 0 (the arch default, unrecorded)."""
    prov = dict(getattr(getattr(result, "diagnostics", None), "provenance", ()) or ())
    for domain, value in (prov.get("context") or {}).get("clock_overrides", ()):
        if domain == "sm":
            return float(value)
    return 0.0


def activity_from_result(result: Any, program: Any = None, launch: Optional[str] = None, data: str = "gaussian",
                         gap_s: Optional[float] = None, label: str = "", sm_clock_hz: Optional[float] = None,
                         event_set: str = "h200", tensor_accum: str = "fp32", smem_fill: str = "",
                         sm_per_slot: int = 1, useful_tensor_flops: Optional[float] = None,
                         dram_read_bytes: Optional[float] = None, tile_padding: Optional[bool] = None,
                         mfma_shape: Tuple[int, int] = (32, 32)) -> Activity:
    """Event counts of one launch of ``program`` from its ``analyze`` result, in the classes of ``event_set``.

    "h200": ``program`` is the analysed Program (the result keeps no operand dtypes).  Tensor FLOPs are semantic
    FLOPs of the executed (padded) work; CUDA-core work is counted in pipe lane operations as the oracle charges it.
    ``gap_s`` (idle time between back-to-back launches) defaults to the launch's modelled launch overhead and host
    dispatch time.
    "b6000": every launch of the result summed (kernel bodies; ``launch`` is not used) and no idle gap unless
    ``gap_s`` is given -- the scope the B6000 calibration was validated in; ``program`` (optional) tells bf16 tensor
    work from fp16; ``tensor_accum="fp16"`` books fp16 tensor FLOPs as tensor_flop_f16acc (the performance model does
    not carry the accumulator type), ``smem_fill="l2"`` books SMEM fills from L2 as l2cp_byte (the calibrations that
    have that event).
    "mi210": one selected launch, fp16 MFMA with fp32 accumulators; ``mfma_shape`` is (32,32) or (16,16).
    LDS reads and writes are separate, including register-mediated fills. No idle gap unless specified.
    """
    if event_set == "mi210":
        if tensor_accum != "fp32" or smem_fill:
            raise ValueError("MI210 calibration uses fp32 MFMA accumulation and register-mediated LDS fills")
        return _activity_mi210(result, program, launch, data, gap_s, label, sm_clock_hz, mfma_shape)
    if tuple(mfma_shape) != (32, 32):
        raise ValueError("mfma_shape is an option of the mi210 event set")
    if event_set == "b6000":
        return _activity_b6000(result, program, data, gap_s, label, sm_clock_hz, tensor_accum, smem_fill)
    if event_set not in ("h200", "b200"):
        raise ValueError("unknown event set %r (known: %s)" % (event_set, ", ".join(EVENT_SETS)))
    if tensor_accum != "fp32" or smem_fill:
        raise ValueError("tensor_accum / smem_fill are options of the b6000 event set")
    if sm_per_slot != 1 and event_set != "b200":
        raise ValueError("sm_per_slot is an option of the b200 event set")
    if program is None:
        raise ValueError("the %s event set needs the analysed program (operand dtypes)" % event_set)
    accs = _accumulators(program) if event_set == "b200" else {}
    name = _pick_launch(result, launch)
    L = result.launches[name]
    if gap_s is None:
        gap_s = float(L.launch_overhead_s + L.host_dispatch_s)
    items = _work_items(program)
    ev = defaultdict(float)
    notes = []
    if tile_padding is None:
        tile_padding = event_set == "b200"
    splits = _padding_splits(result, program, name) if tile_padding and useful_tensor_flops is None else {}
    fed = _tensor_operand_loads(program, items) if event_set == "b200" else set()
    for path, op in result.ops.items():
        if op.launch != name:
            continue
        split = splits.get(path, (("", 1.0),))
        for cg in op.cost_groups:
            prov = dict(cg.provenance)
            n = float(cg.count)
            if op.kind == "compute":
                works = items.get(path, ())
                for op_class, resource, unit, amount, sem_flops in prov.get("issue_demand", ()):
                    if resource == "tensor":
                        dtypes = {d for e, d, _c, _f in works if e == "tensor"} or {"bf16"}
                        if event_set == "b200":
                            cls = _tensor_class_b200(dtypes, accs.get(path, "fp32"))
                        else:
                            cls = TENSOR_DTYPE_CLASS.get(sorted(dtypes)[0], "tensor_bf16_flop")
                        flops = n * float(sem_flops or amount)
                        for suffix, share in split:
                            ev[cls + suffix] += flops * share
                    elif resource in ("fma", "alu"):
                        ev[resource + "_lane"] += n * float(amount)
                    elif resource == "cuda":
                        # arch without per-pipe CUDA cores: the amount is already per lane (elements x operations,
                        # generic_oracle's cuda_instruction unit); lane operations as the per-pipe path books them
                        ev["fma_lane"] += n * float(amount) * OP_LANES.get(op_class, 1.0)
                    elif resource == "sfu":
                        ev["sfu_op"] += n * float(amount)
                t = cg.traffic_per_execution
                tensor_op = any(e == "tensor" for e, _d, _c, _f in items.get(path, ()))
                if tensor_op and event_set == "b200":
                    ev["mma_kblock"] += n * sm_per_slot     # one stage handshake per execution and CTA
                if tensor_op:
                    for suffix, share in split:
                        ev["mma_operand_byte" + suffix] += n * t.smem_read_bytes * share
                else:
                    ev["smem_read_byte"] += n * t.smem_read_bytes
                if len(split) > 1:
                    notes.append("tile padding of %s: %s" % (path, ", ".join("%s %.3f" % (k or "useful", v)
                                                                             for k, v in split)))
            else:
                method = (prov.get("lsu_access") or ("none",))[0]
                t = cg.traffic_per_execution
                path_cls = "tma" if method == "tma" else "lsu"
                l15, l2, dram = t.l1_5_read_request_bytes, t.l2_read_request_bytes, t.ddr_read_bytes
                if l15 or l2 or dram:
                    ev[path_cls + "_l15_byte"] += n * max(l15 - l2, 0.0)
                    ev[path_cls + "_l2_byte"] += n * max(l2 - dram, 0.0)
                    ev[path_cls + "_dram_byte"] += n * dram
                    ev["mem_read_byte"] += n * dram
                    if method == "tma" and path in fed:       # the operand stream of a pipelined tensor mainloop
                        ev["tma_feed_byte"] += n * max(l15, l2, dram)
                        ev["tma_feed_l15_byte"] += n * max(l15 - l2, 0.0)
                if t.l2_write_request_bytes or t.ddr_write_bytes:
                    ev["store_byte"] += n * max(t.l2_write_request_bytes, t.payload_write_bytes)
                    ev["mem_write_byte"] += n * t.ddr_write_bytes
                if t.smem_write_bytes and method != "tma":
                    ev["smem_write_byte"] += n * t.smem_write_bytes
                if t.smem_read_bytes:
                    ev["smem_read_byte"] += n * t.smem_read_bytes
                if method == "ldgsts":
                    notes.append("%s: cp.async (LDGSTS) bytes charged on the LSU path" % path)
    if dram_read_bytes is not None:
        # measured DRAM reads of the launch (hardware counters): the bytes TileSight served from L2 (or L1.5) but DRAM
        # served are moved to the DRAM classes; the requested bytes are unchanged
        delta = float(dram_read_bytes) - ev.get("mem_read_byte", 0.0)
        path = "tma" if ev.get("tma_l2_byte", 0.0) + ev.get("tma_dram_byte", 0.0) >= \
            ev.get("lsu_l2_byte", 0.0) + ev.get("lsu_dram_byte", 0.0) else "lsu"
        for lvl in ("l2", "l15") if delta > 0 else ():
            move = min(delta, ev.get("%s_%s_byte" % (path, lvl), 0.0))
            ev["%s_%s_byte" % (path, lvl)] -= move
            ev["%s_dram_byte" % path] += move
            delta -= move
        if delta < 0:
            ev["%s_dram_byte" % path] = max(0.0, ev.get("%s_dram_byte" % path, 0.0) + delta)
            ev["%s_l2_byte" % path] = ev.get("%s_l2_byte" % path, 0.0) - delta
        ev["mem_read_byte"] = float(dram_read_bytes)
        if "tma_feed_l15_byte" in ev:
            ev["tma_feed_l15_byte"] = min(ev["tma_feed_l15_byte"], ev.get("tma_l15_byte", 0.0))
        notes.append("DRAM reads set to the measured %.3g B" % float(dram_read_bytes))
    if useful_tensor_flops is not None:
        # tile padding (b200): executed tensor FLOPs beyond the problem's useful ones run on TMA's out-of-bounds zero
        # fill; they are booked as "<class>@zero" (the class's energy at the zero-data factor, model.py)
        total = sum(v for k, v in ev.items() if k.startswith("tensor_"))
        pad = max(0.0, 1.0 - float(useful_tensor_flops) / total) if total > 0 else 0.0
        if pad > 0:
            for k in [k for k in ev if k.startswith("tensor_") or k == "mma_operand_byte"]:
                ev[k + "@zero"] = ev[k] * pad
                ev[k] *= 1.0 - pad
            notes.append("tile padding: %.3f of the tensor work on zero operands" % pad)
    clock = sm_clock_hz if sm_clock_hz is not None else _analysed_sm_clock(result)
    return Activity(duration_s=float(L.kernel_body_s), sm_clock_hz=float(clock or 0.0),
                    active_sms=int(L.active_sms) * int(sm_per_slot),
                    events=tuple(sorted((k, v) for k, v in ev.items() if v)), data=data, gap_s=gap_s,
                    label=label or name, notes=tuple(sorted(set(notes))))


def _tensor_operand_loads(program: Any, items: Dict[str, Any]) -> set:
    """Paths of the load ops whose destination buffer a tensor op reads (the operand stream of a mainloop)."""
    tensor_reads = set()
    for site in program.op_sites():
        if any(e == "tensor" for e, _d, _c, _f in items.get(site.path, ())):
            tensor_reads.update(getattr(site.op, "reads", ()) or ())
    return {site.path for site in program.op_sites() if site.op.kind == "load"
            and set(getattr(site.op, "writes", ()) or ()) & tensor_reads}


def _padding_splits(result: Any, program: Any, launch: str) -> Dict[str, Tuple[Tuple[str, float], ...]]:
    """Tensor op path -> ((suffix, share of its executed work), ...): see "Tile padding" in the module docstring."""
    writers: Dict[str, list] = defaultdict(list)
    reads: Dict[str, Tuple[str, ...]] = {}
    for site in program.op_sites():
        reads[site.path] = tuple(getattr(site.op, "reads", ()) or ())
        if site.op.kind == "load":
            for buf in getattr(site.op, "writes", ()) or ():
                writers[buf].append(site.path)

    def phi(buf: str) -> Optional[float]:
        ex = us = 0.0
        for path in writers.get(buf, ()):
            op = result.ops.get(path)
            if op is not None and op.launch == launch:
                ex += float(getattr(op, "executed_bytes", 0.0) or 0.0)
                us += float(getattr(op, "useful_bytes", 0.0) or 0.0)
        return min(1.0, us / ex) if ex > 0 else None

    out = {}
    for path, op in result.ops.items():
        if op.launch != launch or op.kind != "compute":
            continue
        executed = float(getattr(op, "executed_flops", 0.0) or 0.0)
        if executed <= 0:
            continue
        u = min(1.0, max(0.0, float(getattr(op, "useful_flops", executed)) / executed))
        if u >= 1.0 - 1e-12:
            continue
        r = reads.get(path, ())
        pa, pb = (phi(r[0]), phi(r[1])) if len(r) >= 2 else (None, None)
        if not pa or not pb or u <= 0:
            out[path] = (("", u), ("@zero", 1.0 - u))
            continue
        f_m, f_n, f_k = min(1.0, u / pb), min(1.0, u / pa), min(1.0, pa * pb / u)
        pm, pn = (1.0 - f_m) * f_n * f_k, f_m * (1.0 - f_n) * f_k
        pz = max(0.0, 1.0 - u - pm - pn)
        out[path] = tuple((k, v) for k, v in (("", u), ("@pad_m", pm), ("@pad_n", pn), ("@zero", pz)) if v > 0)
    return out


_TENSOR_ATTR = re.compile(r"arch\.(\w+)_tensor_flops")


def _activity_b6000(result: Any, program: Any, data: str, gap_s: Optional[float], label: str,
                    sm_clock_hz: Optional[float], tensor_accum: str, smem_fill: str) -> Activity:
    items = _work_items(program) if program is not None else {}
    counts: Dict[str, float] = defaultdict(float)
    for path, op in result.ops.items():
        bf16 = {d for e, d, _c, _f in items.get(path, ()) if e == "tensor"} == {"bf16"}
        for g in op.cost_groups:
            prov = dict(g.provenance)
            demand = prov.get("issue_demand", ())
            sources = prov.get("throughput_sources", ())
            for i, (op_class, resource, unit, amount, semantic) in enumerate(demand):
                n = g.count * amount
                if resource == "tensor":
                    m = _TENSOR_ATTR.search(sources[i]) if i < len(sources) else None
                    dt = m.group(1) if m else "fp16"
                    if dt in ("fp8", "int8"):
                        counts["tensor_flop_fp8"] += n
                    elif dt == "bf16" or bf16:
                        counts["tensor_flop_bf16"] += n
                    else:
                        counts["tensor_flop_f16acc" if tensor_accum == "fp16" else "tensor_flop"] += n
                elif resource in ("cuda", "fma", "alu"):
                    # cuda: amount is CUDA instructions in the FMA-peak FLOP convention (2 FLOP / lane / FMA)
                    counts["ffma_flop"] += n * (2.0 if resource == "cuda" else 1.0)
                elif resource == "sfu":
                    counts["sfu_op"] += n
                elif resource == "issue":
                    counts["issue_instr"] += n
    time_s = 0.0
    n_sm = 0.0
    for L in result.launches.values():
        time_s += L.kernel_body_s
        cluster = dict(L.provenance).get("cluster_size", 1) or 1
        n_sm = max(n_sm, float(L.active_sms * cluster))
        T = L.traffic_total
        fill = min(T.smem_write_bytes, T.l2_read_request_bytes) if smem_fill == "l2" else 0.0
        if fill:
            counts["l2cp_byte"] += fill
        counts["smem_byte"] += T.smem_read_bytes + T.smem_write_bytes - fill
        counts["l2_byte"] += T.l2_read_request_bytes + T.l2_write_request_bytes - fill
        counts["dram_rd_byte"] += T.ddr_read_bytes
        counts["dram_wr_byte"] += T.ddr_write_bytes
    clock = sm_clock_hz if sm_clock_hz is not None else _analysed_sm_clock(result)
    return Activity(duration_s=time_s, sm_clock_hz=float(clock or 0.0), active_sms=n_sm,
                    events=tuple(sorted((k, v) for k, v in counts.items() if v)), data=data,
                    gap_s=0.0 if gap_s is None else float(gap_s), label=label or ",".join(result.launches))


def _activity_mi210(result: Any, program: Any, launch: Optional[str], data: str, gap_s: Optional[float],
                    label: str, sm_clock_hz: Optional[float], mfma_shape: Tuple[int, int]) -> Activity:
    """CDNA2: MFMA register operands, LDS loads/stores, L2 requests and HBM traffic.

    The VALU issue amount is per-lane instruction-equivalent work, NOT a count of
    wave64 instructions. A peak-equivalent FMA is two FLOPs. Global loads into VGPRs
    and subsequent LDS stores remain separate events, as in the calibration roles.
    One launch is selected; back-to-back kernel-body activity defaults to zero gap.
    The current microbenchmark calibration covers fp16 MFMA with fp32 accumulators;
    mfma_shape selects 32x32x8 or 16x16x16 (the CK instance's WaveTile).
    """
    if program is None:
        raise ValueError("the mi210 event set needs the analysed program (MFMA operand dtypes)")
    if tuple(mfma_shape) not in ((32,32), (16,16)):
        raise ValueError("MI210 calibration supports mfma_shape=(32,32) or (16,16)")
    tensor_event = "tensor_fp16_m16_flop" if tuple(mfma_shape)==(16,16) else "tensor_fp16_flop"
    accumulators = {site.path: getattr(getattr(getattr(site.op, "spec", None), "accumulation_dtype", None), "name", None)
                    for site in program.op_sites()}
    name = _pick_launch(result, launch)
    L = result.launches[name]
    items = _work_items(program)
    counts = defaultdict(float)
    for path, op in result.ops.items():
        if op.launch != name:
            continue
        for g in op.cost_groups:
            for _cls, resource, _unit, amount, _semantic in dict(g.provenance).get("issue_demand", ()):
                n = float(g.count) * float(amount)
                if resource == "tensor":
                    dtypes = {d for e, d, _c, _f in items.get(path, ()) if e == "tensor"}
                    if not dtypes or not dtypes.issubset({"fp16", "f16"}):
                        raise ValueError("MI210 power calibration supports fp16 MFMA, got %s" % sorted(dtypes))
                    if accumulators.get(path) != "fp32":
                        raise ValueError("MI210 power calibration requires fp32 MFMA accumulation")
                    counts[tensor_event] += n
                elif resource == "cuda":
                    counts["valu_flop"] += 2.0 * n
                elif resource == "sfu":
                    counts["sfu_op"] += n
                elif resource in ("fma", "alu"):
                    raise ValueError("MI210 calibration expects the blended VALU convention")
    traffic = L.traffic_total
    counts["lds_read_byte"] = traffic.smem_read_bytes
    counts["lds_write_byte"] = traffic.smem_write_bytes
    counts["l2_byte"] = traffic.l2_read_request_bytes + traffic.l2_write_request_bytes
    counts["mem_read_byte"] = traffic.ddr_read_bytes
    counts["mem_write_byte"] = traffic.ddr_write_bytes
    clock = sm_clock_hz if sm_clock_hz is not None else _analysed_sm_clock(result)
    return Activity(duration_s=float(L.kernel_body_s), sm_clock_hz=float(clock or 0.0),
                    active_sms=float(L.active_sms), events=tuple(sorted((k, float(v)) for k,v in counts.items() if v)),
                    data=data, gap_s=0.0 if gap_s is None else float(gap_s), label=label or name)
