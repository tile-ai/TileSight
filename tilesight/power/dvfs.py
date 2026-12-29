"""Power-capped clock of a TileSight program: the performance model and the power model in one fixed point.

    f_t -> f_eff (tensor ratio or activity-dependent clock loss) -> analyze(program, clock_overrides={"sm": f_eff})
        -> duration t(f_eff) and event counts -> power model -> controller: the largest f_t within both limits

The event counts do not depend on the clock; only the duration does.  ``predict`` therefore analyses the
program at a few clocks (by default those that the solution visits, starting at the unconstrained clock), interpolates t linearly in 1/f between them (exact for t = a + b/f, the form of a
kernel whose time splits into clock-bound and clock-free parts), solves the controller on the interpolant and
analyses once more at the solution, so the returned result is the performance model at the predicted clock.
Activity-loss calibrations refine the grid when that final evaluation violates clock or power closure.
``exact=True`` analyses at every bisection point instead.
"""
import copy
import math
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Sequence, Tuple

from .activity import Activity, activity_from_result
from .model import ClockSolution, PowerModel

ARCH_CALIB = {"H200_SXM": "h200_sxm", "B6000": "b6000", "B200": "b200_feed", "MI210": "mi210",
              "A100": "a100_pcie"}
DEFAULT_GRID_GHZ = (0.8, 1.0, 1.2, 1.4, 1.6, 1.8)


def arch_calibration(arch: Any) -> str:
    name = type(arch).__name__
    if name not in ARCH_CALIB:
        raise KeyError("no power calibration for %s (tilesight/power/calib)" % name)
    return ARCH_CALIB[name]


def _with_clock(context: Any, f_eff: float) -> Any:
    from tilesight.program.options import Context
    context = context if context is not None else Context()
    clocks = tuple((k, v) for k, v in context.clock_overrides if k != "sm") + (("sm", float(f_eff)),)
    return replace(context, clock_overrides=clocks)


def analyze_at_clock(program: Any, arch: Any, f_hz: float, options: Any = None, context: Any = None) -> Any:
    """``tilesight.analyze`` with the SM clock overridden to f_hz (other context fields kept)."""
    from tilesight.program import analyze
    return analyze(program, arch, options=options, context=_with_clock(context, f_hz))


def with_calibration_clock_tags(arch: Any, model: PowerModel) -> Any:
    """``arch`` with the SM clock tags the calibration measured (model.arch_clock_tags_hz) for the parameters the
    arch does not tag itself (a copy; the arch is returned unchanged when there is nothing to add)."""
    own = dict(getattr(arch, "sm_clock_tags_hz", None) or {})
    add = {k: v for k, v in model.arch_clock_tags_hz if k not in own}
    if not add:
        return arch
    arch = copy.copy(arch)
    arch.sm_clock_tags_hz = dict(own, **add)
    return arch


def interpolate_duration(grid: Sequence[Tuple[float, float]], f_eff: float) -> float:
    """Seconds at effective Hz on an increasing grid, linear in reciprocal clock.

    Clamp above the highest sample. Extrapolate from the lowest two below the grid.
    """
    if f_eff >= grid[-1][0]:
        return grid[-1][1]
    if len(grid) == 1:                          # all time bound to the clock: the shape with the lowest power
        return grid[0][1] * grid[0][0] / f_eff
    for (f0, t0), (f1, t1) in zip(grid, grid[1:]):
        if f_eff <= f1:
            return t0 + (t1 - t0) * ((1 / f_eff - 1 / f0) / (1 / f1 - 1 / f0))
    raise ValueError("duration interpolation needs two clock samples")


@dataclass(frozen=True)
class DVFSPrediction:
    solution: ClockSolution
    result: Any                                 # AnalysisResult at the predicted clock
    activity: Activity
    grid: Tuple[Tuple[float, float], ...]       # (f_eff, duration) samples of the performance model
    f_max_duration_s: float                     # duration at the unconstrained clock
    grid_complete: bool = True                  # False: only the clocks that the solution needed were sampled

    @property
    def kernel_body_s(self) -> float:
        return self.activity.duration_s

    @property
    def f_eff_hz(self) -> float:
        return self.solution.f_eff_hz

    def duration_at(self, f_eff_hz: float) -> float:
        """Compute body time at an effective clock, including the original solution as a knot."""
        if not self.grid_complete:
            raise ValueError("duration_at needs the full clock grid: call predict(..., full_grid=True)")
        samples = dict(self.grid)
        samples[self.f_eff_hz] = self.kernel_body_s
        if (len(samples) < 2 or not math.isfinite(f_eff_hz) or f_eff_hz <= 0
                or any(not math.isfinite(x) or x <= 0 for pair in samples.items() for x in pair)):
            raise ValueError("expected a positive clock and at least two valid grid points")
        return interpolate_duration(sorted(samples.items()), f_eff_hz)

    @property
    def power_w(self) -> float:
        """Predicted average power under the requested back-to-back launch protocol."""
        return self.solution.power.total_w

    def to_dict(self) -> Dict[str, Any]:
        return {"solution": self.solution.to_dict(), "grid": [list(g) for g in self.grid],
                "f_max_duration_s": self.f_max_duration_s, "kernel_body_s": self.kernel_body_s,
                "power_w": self.power_w, "f_eff_hz": self.f_eff_hz}


def predict(*args: Any, **kwargs: Any) -> "DVFSPrediction":
    from tilesight.program.cache_binding import reuse_cache_views
    with reuse_cache_views():
        return _predict(*args, **kwargs)


def _predict(program: Any, arch: Any, model: Optional[PowerModel] = None, options: Any = None, context: Any = None,
             launch: Optional[str] = None, data: str = "gaussian", gap_s: Optional[float] = None,
             temp_c: Optional[float] = None, grid_ghz: Optional[Sequence[float]] = None, label: str = "",
             exact: bool = False, thermal: bool = False, full_grid: bool = False,
             power_limit_w: Optional[float] = None, **activity_options: Any) -> DVFSPrediction:
    """Clock and kernel time of back-to-back launches of ``program`` on ``arch`` under its power cap.

    ``power_limit_w`` replaces the board power limit of the GPU.

    ``data`` names the operand data class (calibrated: gaussian, gaussian_fp16, smallint4, smallint2, uniform,
    zero, const, sparse50, sparse90 on H200; gaussian, zero, const, sparse50, randbits on B6000;
    gaussian, zero, const, uniform on MI210), ``gap_s`` the idle
    time between launches (default: the event set's, see activity_from_result), ``temp_c`` the GPU temperature
    (default: the calibration's), ``thermal=True`` the temperature the kernel settles at under the calibration
    protocol instead (calibrations with a thermal model).  ``activity_options`` go to activity_from_result on top of
    the calibration's own (e.g. tensor_accum="fp16" for fp16-accumulating GEMMs on B6000,
    mfma_shape=(16,16) for MI210's 16x16x16 MFMA; its default is (32,32)).

    By default the program is analysed only at the clocks that the solution needs (2 to 5 instead of 8 or more).
    ``full_grid=True`` samples the whole clock grid, which ``DVFSPrediction.duration_at`` needs."""

    model = model or PowerModel.load(arch_calibration(arch))
    if power_limit_w is not None:
        model = model.with_limit(power_limit_w)
    arch = with_calibration_clock_tags(arch, model)
    act_opts = dict(model.activity_options)
    act_opts.update(activity_options)
    cache = {}

    def analyse(f_eff: float):
        key = round(f_eff / 1e5)
        if key not in cache:
            r = analyze_at_clock(program, arch, f_eff, options, context)
            cache[key] = (r, activity_from_result(r, program, launch, data, gap_s, label, sm_clock_hz=f_eff,
                                                  event_set=model.event_set, **act_opts))
        return cache[key]

    f_top, _a = model.effective_activity(lambda f: analyse(f)[1], model.f_max_hz)
    r_top, a_top = analyse(f_top)
    pts = {f_top: a_top.duration_s}
    adaptive = not (exact or full_grid or thermal) and grid_ghz is None
    if not exact and not adaptive:
        for g in (grid_ghz or model.predict_grid_ghz or DEFAULT_GRID_GHZ):
            # The grid is in target clocks for ratio calibrations; the activity-loss
            # model samples effective clocks directly below its solved ceiling.
            f = g * 1e9 if model.has_activity_clock_loss else model.f_eff(a_top, g * 1e9)
            if f < f_top:
                pts[f] = analyse(f)[1].duration_s
    grid = tuple(sorted(pts.items()))

    def activity_at(f_eff: float) -> Activity:
        if exact:
            return analyse(f_eff)[1]
        return replace(a_top, duration_s=interpolate_duration(grid, f_eff), sm_clock_hz=f_eff)

    def solve(at):
        return model.solve_thermal(at) if thermal else model.solve(at, temp_c)

    sol = solve(activity_at)
    used_exact = exact
    for _ in range(12 if adaptive else 6):
        r_sol, a_sol = analyse(sol.f_eff_hz)
        final = model.power(a_sol, sol.f_target_hz, sol.f_eff_hz, sol.temp_c)
        if adaptive and not model.has_activity_clock_loss:
            # Stop when the interpolated time that set the clock matches the model at that clock.
            if abs(interpolate_duration(grid, sol.f_eff_hz) / a_sol.duration_s - 1) <= 5e-4:
                break
            pts[sol.f_eff_hz] = a_sol.duration_s
            grid = tuple(sorted(pts.items()))
            sol = solve(activity_at)
            continue
        if exact or not model.has_activity_clock_loss:
            break
        # A memory/compute bottleneck change can make t(1/f) piecewise linear.
        # Check the actual returned activity, not only the interpolant used by the
        # controller. Refine using model evaluations only; no measured kernel inputs.
        clock_error = sol.f_eff_hz + model.clock_loss(a_sol) - sol.f_target_hz
        power_error = abs(final.total_w - model.p_set_w) if sol.limited_by == "board" else 0.0
        if abs(clock_error) <= 2.5e5 and power_error <= 0.5:
            break
        pts[sol.f_eff_hz] = a_sol.duration_s
        grid = tuple(sorted(pts.items()))
        sol = solve(activity_at)
    else:
        # Rare sharp transitions: use the direct solver rather than return a
        # clock/power pair that violates its own controller equations.
        sol = solve(lambda f: analyse(f)[1])
        r_sol, a_sol = analyse(sol.f_eff_hz)
        final = model.power(a_sol, sol.f_target_hz, sol.f_eff_hz, sol.temp_c)
        used_exact = True
    sol = replace(sol, power=final, activity=a_sol)
    if used_exact:
        grid = tuple(sorted((a.sm_clock_hz, a.duration_s) for _r, a in cache.values()))
    return DVFSPrediction(solution=sol, result=r_sol, activity=a_sol, grid=grid, f_max_duration_s=a_top.duration_s,
                          grid_complete=used_exact or not adaptive)
