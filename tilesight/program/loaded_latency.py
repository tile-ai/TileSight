"""Loaded load latency from a closed queueing network (MVA): opt-in, post hoc, two ``analyze()`` passes.

Nothing here is used by ``analyze()`` itself;
nothing is fitted (every input comes from pass 1, the architecture and the isolated latency model).

``Context.latency_model`` (``latency_model.py``) prices a global -> on-chip load at its *isolated* completion
latency (one load in flight, from microbenchmarks).  Under load a request also waits behind the other requests in
flight, at the shared L2 / DRAM and at the SM's load port.  This module estimates that waiting with mean value
analysis (MVA) of a closed network whose customers are the main-loop iterations in flight, and adds it to the
latency model:

  pass 1   ``analyze()`` with the isolated latency model ``lat0``
  inputs   (``mva_inputs``) from pass 1's main loop = the loop region with the most trips: per iteration and work
           unit the payload / L2-request / DRAM read bytes of the loop body's global loads and the tensor / CUDA flops
           of its compute ops; concurrency A = min(work units, slots); residency r; iterations in flight per work
           unit = SMEM ring slots of the loaded buffers / loads per iteration (``stages``).  Stations, in cycles at
           ``arch.max_freq`` (``unit_sms`` = CTAs per work unit, 2 for a cluster (2,1,1) launch, else 1):
             S_l2 = l2 * A / (L2_BW * r)     S_dram = dram * A / (DDR_BW * r)
             S_sm = (payload / unit_sms) / lat0.load_bytes_per_cycle
             S_c  = max(tensor / (tensor_rate / SM), cuda / (cuda_rate / SM)) / unit_sms
             Z    = hit + m (miss - hit) + handoffs_per_load * handoff,   m = dram / l2
  pass 2   ``analyze()`` with ``lat0.load_hit_cycles + delta`` and ``lat0.load_miss_cycles + delta``; nothing else
           changes (services, cache traffic and the periodic constraints are as in pass 1).

Variants (``variant=``):
  "W"    waiting only, chip-level sharing.  Symmetric multi-class closed network, Bard-Schweitzer approximate MVA
         (``amva_shared``): K = A / r classes (active SM groups, r = min(residency, A)), Ng = stages x r customers per
         class; shared stations l2 (D = l2 / L2_BW) and dram (D = dram / DDR_BW) at chip bandwidth; own stations
         sm (S_sm) and compute (S_c).  delta = sum over l2, dram, sm of (R - D): only the *waiting* is added, because
         analyze() already prices the bandwidth service.  K = Ng = 1 gives delta = 0 (the isolated model).
  "Wss"  W, with each work unit's fill/drain kept at the isolated latency (``steady_only_launches``).  analyze()
         charges the load latency once per work unit at its boundary (fill/drain of the top region); at a saturated
         shared station that boundary wait overlaps other units' transfers.  Bandwidth-bound kernels (reduce,
         rmsnorm) then stay at their pass-1 time.  The default of ``analyze_loaded``.
  "W1"   ablation: one per-SM network (exact MVA ``mva_exact``, N = stages x r customers, the per-SM 1/r share of
         the chip bandwidth as service), delta = waiting only, sum over l2, dram, sm of (R - S).
  "A"    NOT RECOMMENDED; kept only to reproduce the first evaluation.  The per-SM network of W1 with
         delta = (R_l2 + R_dram + R_sm + Z) - (Z + S_sm): it adds the L2/DRAM *service* shares as latency even with
         one load in flight, which double counts what analyze() already prices.
For W1 / A a non-integer N (FA4: 3 single-tile K/V slots / 2 loads = 1.5 stages) interpolates delta linearly between
floor(N) and ceil(N); W uses a real Ng as is.  Known limitation: the tail wave uses the full-wave concurrency A.

Use::

    from tilesight.program import Context, Options
    from tilesight.program.loaded_latency import analyze_loaded

    res = analyze_loaded(program, arch, options=Options(cache="fast", ii_mode="resource_ii"),
                         context=Context(latency_model="arch"), variant="Wss")
    res.kernel_body_s, res.launch_bodies, res.diagnostics["delta"], res.diagnostics["mult"]

DVFS (``tilesight.power.predict``): the loaded latency model of pass 2 goes into the context, as any latency model
does (the network is built once, from the no-DVFS pass 1 at ``arch.max_freq``; latencies stay in SM cycles)::

    from tilesight import power
    iso = power.predict(program, arch, options=options, context=res.isolated_context, **activity_options)
    mva = power.predict(program, arch, options=options, context=res.loaded_context, **activity_options)
    body_W = mva.kernel_body_s
    # Wss: rescale by the steady-only ratio against the DVFS baseline result (same clock pair)
    full = sum(l.kernel_body_s for l in mva.result.launches.values())
    body_Wss = mva.kernel_body_s * sum(steady_only_launches(iso.result, mva.result).values()) / full

For a different DVFS configuration (another program / arch / context), run ``loaded_latency_model`` on a pass 1 of
that configuration instead.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Mapping, Optional, Tuple

VARIANTS = ("W", "Wss", "W1", "A")
_TENSOR_TOKENS = ("mma", "gemm", "wgmma", "tcgen05", "umma")


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError("variant=%r: must be one of %s" % (variant, ", ".join(VARIANTS)))


# ---------------------------------------------------------------------------
# Closed-network solvers
# ---------------------------------------------------------------------------

def mva_exact(N: int, queues: Mapping[str, float], Z: float) -> Tuple[float, Dict[str, float]]:
    """Exact single-class MVA of a closed network: N customers, queueing stations ``queues`` {name: demand}, think
    time (delay) ``Z``.  R_q(n) = S_q (1 + Q_q(n-1)),  X(n) = n / (sum R + Z),  Q_q = X R_q.  -> (X, R at N)."""

    Q = {k: 0.0 for k in queues}
    X, R = 0.0, {}  # type: float, Dict[str, float]
    for n in range(1, N + 1):
        for k, S in queues.items():
            R[k] = S * (1.0 + Q[k])
        X = n / (sum(R.values()) + Z)
        for k in queues:
            Q[k] = X * R[k]
    return X, R


def amva_shared(K: float, Ng: float, shared: Mapping[str, float], own: Mapping[str, float], Z: float,
                iters: int = 20000, tol: float = 1e-10) -> Tuple[float, Dict[str, float]]:
    """Symmetric multi-class closed network (K identical classes of Ng customers), Bard-Schweitzer approximate MVA.

    ``shared``: {station: demand} visited by every class; ``own``: {station: demand} private to each class.  An
    arrival sees Q (K - 1/Ng) at a shared station and Q (Ng - 1)/Ng at its own.  -> (X per class, R)."""

    qs = list(shared) + list(own)
    Q = {q: Ng / (len(qs) + 1.0) for q in qs}
    X, R = 0.0, {}  # type: float, Dict[str, float]
    for _ in range(iters):
        for q, D in shared.items():
            R[q] = D * (1.0 + max(0.0, Q[q] * (K - 1.0 / Ng)))
        for q, D in own.items():
            R[q] = D * (1.0 + max(0.0, Q[q] * (Ng - 1.0) / Ng))
        X = Ng / (Z + sum(R.values()))
        nQ = {q: X * R[q] for q in qs}
        done = max(abs(nQ[q] - Q[q]) for q in qs) < tol * max(1.0, Ng)
        Q = nQ
        if done:
            break
    return X, dict(R)


# ---------------------------------------------------------------------------
# Network inputs from a pass-1 result
# ---------------------------------------------------------------------------

def _main_loop(result: Any, launch: Optional[str] = None) -> Any:
    loops = [result.region(x) for x in result.regions if result.region(x).kind == "loop"
             and launch in (None, result.region(x).launch)]
    if not loops:
        raise ValueError("no loop region")
    return max(loops, key=lambda g: g.trip_count or 0)


def mva_inputs(result: Any, program: Any, arch: Any, lat0: Any, launch: Optional[str] = None) -> Dict[str, Any]:
    """Station demands (cycles at ``arch.max_freq``), Z and iterations in flight from a pass-1 ``AnalysisResult``.

    Main loop = the loop region with the most trips (of ``launch`` if given).  Only global -> on-chip loads of its
    body count (not TMEM loads, not prologue loads).  Raises ``ValueError`` when there is no loop region or no
    global load in its body (a loop-free kernel such as an elementwise add: the model does not apply)."""

    reg = _main_loop(result, launch)
    lname = reg.launch or list(result.launches)[0]
    L = result.launches[lname]
    plaunch = [l for l in program.launches if l.name == lname][0]
    pops = {o.op_id: o for o in plaunch.ops()}
    unit_sms = max(1, int(plaunch.cluster_size or 1))
    site = reg.path.split("/")[-1] + ":body"
    body = [result.op(o) for o in result.ops]
    body = [op for op in body if op.region_site == site and op.path.startswith(reg.path + "/")]
    it = max(op.count for op in body)
    pay = l2 = dr = 0.0
    tens = cuda = 0.0
    gloads = []
    for op in body:
        po = pops.get(op.path.split("/")[-1])
        if op.kind == "load" and getattr(po, "source", None) == "global":
            gloads.append(po)
            t = op.traffic_total.to_dict()
            pay += t["payload_read_bytes"]; l2 += t["l2_read_request_bytes"]; dr += t["ddr_read_bytes"]
        elif op.kind == "compute" and op.count:
            f = op.executed_flops / op.count
            if any(s in op.path.split("/")[-1].lower() for s in _TENSOR_TOKENS):
                tens += f
            else:
                cuda += f
    if not gloads:
        raise ValueError("no global load in the main loop body")
    # iterations in flight per work unit = SMEM slots of the loaded buffers (a ring group counted once) / loads per
    # iteration
    bufs, groups = plaunch.allocations()
    rings = {m: g for g in groups.values() if g.kind == "ring" for m in g.members}
    slots, seen = 0, set()
    for po in gloads:
        name = po.writes[0]
        key = rings[name].name if name in rings else name
        if key not in seen:
            seen.add(key)
            slots += rings[name].slots if name in rings else bufs[name].slots
    stages = slots / len(gloads)
    pay, l2, dr = pay / it, l2 / it, dr / it
    f = arch.max_freq
    sm = arch.sm_count
    A = min(L.work_units, L.slots)
    res = max(1, L.residency)
    Sc = max(tens / (arch.fp16_tensor_flops / sm), cuda / (arch.fp32_cuda_core_flops / sm)) * f / unit_sms
    m = dr / l2 if l2 else 0.0
    Z = lat0.load_hit_cycles + m * (lat0.load_miss_cycles - lat0.load_hit_cycles) \
        + lat0.handoffs_per_load * lat0.handoff_cycles
    Ssm = pay / unit_sms / lat0.load_bytes_per_cycle
    qs = {"l2": l2 * A / arch.l2_bandwidth * f / res, "dram": dr * A / arch.ddr_bandwidth * f / res, "sm": Ssm,
          "compute": Sc}
    return dict(qs=qs, Z=Z, miss=m, A=A, res=res, unit_sms=unit_sms, it=it, pay=pay, l2=l2, dram=dr, tens=tens,
                cuda=cuda, loop=reg.path, trips=reg.trip_count, waves=L.waves, ring_stages=stages,
                loads_per_iter=len(gloads))


# ---------------------------------------------------------------------------
# Loaded latency model
# ---------------------------------------------------------------------------

def _delta_per_sm(variant: str, N: int, d: Mapping[str, Any]) -> Tuple[float, float, Dict[str, float]]:
    X, R = mva_exact(N, d["qs"], d["Z"])
    if variant == "W1":
        return sum(R[q] - d["qs"][q] for q in ("l2", "dram", "sm")), X, R
    return (R["l2"] + R["dram"] + R["sm"] + d["Z"]) - (d["Z"] + d["qs"]["sm"]), X, R   # A


def _delta_chip_shared(s: float, d: Mapping[str, Any], arch: Any):
    r = max(1.0, min(float(d["res"]), float(d["A"])))
    K = max(1.0, d["A"] / r)
    Ng = s * r
    f = arch.max_freq
    shared = {"l2": d["l2"] * f / arch.l2_bandwidth, "dram": d["dram"] * f / arch.ddr_bandwidth}
    own = {"sm": d["qs"]["sm"], "compute": d["qs"]["compute"]}
    X, R = amva_shared(K, Ng, shared, own, d["Z"])
    D = dict(shared, **own)
    return sum(R[q] - D[q] for q in ("l2", "dram", "sm")), X, R, dict(K=K, Ng=Ng, D=D)


def loaded_latency_model(result: Any, program: Any, arch: Any, lat0: Any, variant: str = "W",
                         stages: Optional[float] = None, launch: Optional[str] = None) -> Tuple[Any, Dict[str, Any]]:
    """-> (``AsyncLatencyModel`` for pass 2, diagnostics).

    ``result``: pass 1 (``analyze()`` with ``Context(latency_model=lat0)``); ``lat0``: that isolated
    ``AsyncLatencyModel``.  ``stages=None``: iterations in flight from the program's SMEM ring (``mva_inputs``).
    ``variant`` "Wss" gives the latency model of "W"; its steady-only part is applied to the pass-2 result
    (``steady_only_launches``).  Diagnostics: the ``mva_inputs`` dict plus variant, stages, N, X, R, delta (cycles
    added to load hit and miss), iso (Z + S_sm), loaded, mult = loaded / iso; for W / Wss also net (K, Ng, D)."""

    _check_variant(variant)
    d = mva_inputs(result, program, arch, lat0, launch)
    s = float(stages) if stages is not None else d["ring_stages"]
    N = s * d["res"]
    if variant in ("W", "Wss"):
        delta, X, R, net = _delta_chip_shared(s, d, arch)
        d["net"] = net
    else:
        lo, hi = int(N), -(-N // 1)
        delta, X, R = _delta_per_sm(variant, max(1, lo), d)
        if hi != lo:
            dh, X, R = _delta_per_sm(variant, int(hi), d)
            delta = delta + (N - lo) * (dh - delta)
    iso = d["Z"] + d["qs"]["sm"]
    d.update(variant=variant, stages=s, N=N, X=X, R=R, delta=delta, iso=iso, loaded=iso + delta,
             mult=(iso + delta) / iso)
    model = replace(lat0, load_hit_cycles=lat0.load_hit_cycles + delta,
                    load_miss_cycles=lat0.load_miss_cycles + delta,
                    source="%sloaded latency (MVA %s, +%.6g cycles)" % (lat0.source + " | " if lat0.source else "",
                                                                         variant, delta))
    return model, d


def _top_regions(result: Any) -> Dict[str, Any]:
    out = {}
    for x in result.regions:
        g = result.region(x)
        if g.kind == "launch_body":
            out[g.launch or g.path] = g
    return out


def steady_only_launches(r_iso: Any, r_loaded: Any, bodies: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    """{launch: body seconds} of ``r_loaded`` with its boundary (fill + drain) time replaced by ``r_iso``'s.

    Per launch, d = (first + drain)_loaded - (first + drain)_iso of the top ``launch_body`` region and
    body = body_loaded x (total_loaded - d) / total_loaded (exact when all work units are alike).  Both results must
    be at the same clock (no DVFS: pass 1 / pass 2; DVFS: the isolated and loaded ``DVFSPrediction.result``).
    ``bodies``: per-launch bodies to scale (default: ``r_loaded``'s own ``kernel_body_s``)."""

    t0, t1 = _top_regions(r_iso), _top_regions(r_loaded)
    out = {}
    for n, L in r_loaded.launches.items():
        b = (bodies or {}).get(n, L.kernel_body_s)
        a, m = t0.get(n), t1.get(n)
        if a is None or m is None or not m.total_s:
            out[n] = b
            continue
        d = (m.first_s + m.drain_s) - (a.first_s + a.drain_s)
        out[n] = b * (m.total_s - d) / m.total_s
    return out


# ---------------------------------------------------------------------------
# Two-pass convenience
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LoadedLatencyResult:
    """Both passes of ``analyze_loaded``.  ``launch_bodies`` / ``kernel_body_s`` are the loaded-latency prediction
    (steady-only recomposed for "Wss", else pass 2's own bodies)."""

    variant: str
    isolated: Any                   # pass-1 AnalysisResult (isolated latency model)
    loaded: Any                     # pass-2 AnalysisResult (loaded latency model)
    isolated_context: Any           # Context of pass 1 (latency model resolved)
    loaded_context: Any             # Context of pass 2 (pass it to tilesight.power.predict for DVFS)
    launch_bodies: Dict[str, float]
    kernel_body_s: float
    diagnostics: Dict[str, Any]


def analyze_loaded(program: Any, arch: Any, options: Any = None, context: Any = None, variant: str = "Wss",
                   stages: Optional[float] = None, launch: Optional[str] = None) -> LoadedLatencyResult:
    """Pass 1, loaded latency model, pass 2 (see the module docstring).

    ``context`` must carry an isolated latency model: an ``AsyncLatencyModel`` or ``"arch"`` (resolved as
    ``analyze()`` does, from ``arch.latency_spec`` and the program's load protocol).  Default
    ``Context(latency_model="arch")``.  Raises ``ValueError`` when the model does not apply (no loop region or no
    global load in the main loop body)."""

    from .analysis import _resolve_arch_latency, analyze
    from .options import Context, Options

    _check_variant(variant)
    options = options or Options()
    context = context if context is not None else Context(latency_model="arch")
    if context.latency_model is None:
        raise ValueError("analyze_loaded needs an isolated latency model: Context(latency_model=\"arch\" or an "
                         "AsyncLatencyModel)")
    ctx_iso = _resolve_arch_latency(program, arch, context)
    r1 = analyze(program, arch, options=options, context=ctx_iso)
    model, diagnostics = loaded_latency_model(r1, program, arch, ctx_iso.latency_model, variant, stages, launch)
    ctx_loaded = replace(ctx_iso, latency_model=model)
    r2 = analyze(program, arch, options=options, context=ctx_loaded)
    if variant == "Wss":
        bodies = steady_only_launches(r1, r2)
    else:
        bodies = {n: l.kernel_body_s for n, l in r2.launches.items()}
    return LoadedLatencyResult(variant=variant, isolated=r1, loaded=r2, isolated_context=ctx_iso,
                               loaded_context=ctx_loaded, launch_bodies=bodies, kernel_body_s=sum(bodies.values()),
                               diagnostics=diagnostics)
