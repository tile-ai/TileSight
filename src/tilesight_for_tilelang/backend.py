"""The pinned public TileSight: loading, architecture profiles and analysis.

TileSight is imported from one clean git checkout at a pinned revision, and no
``tilesight`` module may already be loaded from elsewhere, so a result always
names the exact model that produced it.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional, Tuple

from .errors import Refusal

TILESIGHT_SOURCE_ROOT_ENV = "TILESIGHT_SOURCE_ROOT"
TILESIGHT_REVISION = "75428c41b7a1127497151a3db4316a1223d342cf"  # github.com/tile-ai/TileSight main
TILESIGHT_EVENT_REVISION = "cbb91d471e83af70fdf7509aed4638a4c2196c8f"


@dataclass(frozen=True)
class TileSight:
    root: Path
    revision: str
    sight: Any          # tilesight.modeling.program
    module: Any         # tilesight


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise Refusal("TILESIGHT_CHECKOUT_INVALID", "%s is not a git checkout: %s" % (root, error)) from error


_LOADED: Optional[TileSight] = None


def load(source_root: Optional[str] = None, *, revision: str = TILESIGHT_REVISION,
         schedule_backend: str = 'tilesight') -> TileSight:
    global _LOADED
    if schedule_backend not in ('tilesight', 'event_timeline'):
        raise ValueError('unknown schedule backend: ' + schedule_backend)
    env_name = TILESIGHT_SOURCE_ROOT_ENV
    if schedule_backend == 'event_timeline':
        revision = TILESIGHT_EVENT_REVISION
        env_name = 'TILESIGHT_EVENT_SOURCE_ROOT'
    configured = source_root or os.environ.get(env_name)
    if not configured:
        raise Refusal("TILESIGHT_SOURCE_ROOT_MISSING", "set %s to a TileSight checkout" % env_name)
    root = Path(configured).expanduser().resolve()
    if _LOADED is not None:
        if _LOADED.root != root or _LOADED.revision != revision:
            raise Refusal("TILESIGHT_ALREADY_LOADED", "TileSight was already loaded from %s" % _LOADED.root)
        return _LOADED
    if not (root / "tilesight" / "modeling" / "program").is_dir():
        raise Refusal("TILESIGHT_CHECKOUT_INVALID", "%s has no tilesight/modeling/program" % root)
    head = _git(root, "rev-parse", "HEAD")
    if head != revision:
        raise Refusal("TILESIGHT_REVISION_MISMATCH", "expected %s, found %s" % (revision, head))
    if _git(root, "status", "--porcelain", "--untracked-files=normal"):
        raise Refusal("TILESIGHT_CHECKOUT_DIRTY", "%s has local modifications" % root)
    for name, module in list(sys.modules.items()):
        if name == "tilesight" or name.startswith("tilesight."):
            path = Path(getattr(module, "__file__", "") or "").resolve()
            if root not in path.parents:
                raise Refusal("TILESIGHT_FOREIGN_IMPORT", "%s was imported from %s" % (name, path))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module("tilesight")
    sight = importlib.import_module("tilesight.modeling.program")
    if root not in Path(module.__file__).resolve().parents:
        raise Refusal("TILESIGHT_FOREIGN_IMPORT", "tilesight resolved to %s" % module.__file__)
    _LOADED = TileSight(root, head, sight, module)
    return _LOADED


def arch(ts: TileSight, name: str = "H200_SXM", profile: str = "set_to_microbench") -> Any:
    module = importlib.import_module("tilesight.arch.%s" % name.lower())
    instance = getattr(module, name)()
    result = getattr(instance, profile)()
    return result if result is not None else instance


def options(ts: TileSight, ii_mode: str = "periodic_best") -> Any:
    return ts.sight.Options(ii_mode=ii_mode, cache="fast", cache_sample_budget=None)


def analyze(ts: TileSight, program: Any, arch_obj: Any, *, context: Any = None, ii_mode: str = "periodic_best") -> Any:
    return ts.sight.analyze(program, arch_obj, options=options(ts, ii_mode), context=context)


@dataclass(frozen=True)
class Estimate:
    """Kernel body time with the rule that composed resident CTAs.

    ``single`` is TileSight's analysis of one CTA per SM at full SM rates. With
    more than one resident CTA, the point estimate composes them with TileSight's
    native per-SM resource bound (``native_executor._resident_group_bound``, as
    in ``model_native(multi_cta_policy="resource_bound")``) and dispatches work
    units with TileSight's ``list_schedule``. ``upper_s`` is the program layer's
    ``equal_share`` analysis, where resident CTAs never overlap different
    resources; the truth lies between the two.

    A launch with fewer CTAs than one wave holds is spread over the SMs first, as
    TileSight's native executor does (its ``effective_residency``):
    ``min(residency, ceil(active CTAs / active SMs))`` CTAs share an SM.
    """

    kernel_body_s: float
    upper_s: float
    residency: int
    composition: str
    single: Any
    shared: Any = None
    group_s: Tuple[Tuple[str, float], ...] = field(default=())
    effective_residency: int = 1


def estimate(ts: TileSight, build: Callable[[int], Any], arch_obj: Any, residency: int, *, context: Any = None,
             ii_mode: str = "periodic_best") -> Estimate:
    program_one = build(1)
    single = analyze(ts, program_one, arch_obj, context=context, ii_mode=ii_mode)
    launch_one = single.launches["main"]
    active = min(launch_one.work_units, launch_one.physical_ctas, launch_one.sm_count * residency)
    effective = min(residency, -(-active // min(launch_one.sm_count, active)))
    if effective <= 1:
        return Estimate(launch_one.kernel_body_s, launch_one.kernel_body_s, residency, "single_cta", single)
    shared = analyze(ts, build(effective), arch_obj, context=context, ii_mode=ii_mode)
    from tilesight.modeling.native_executor import _resident_group_bound
    from tilesight.modeling.native_policy import LaunchTopology
    from tilesight.modeling.program.spatial import list_schedule
    groups = {g.group_id: g for g in launch_one.groups}
    service: Dict[str, Dict[str, float]] = {gid: defaultdict(float) for gid in groups}
    for path in single.ops:
        op = single.ops[path]
        for cost in op.cost_groups:
            gid = cost.key.work_group_id
            if gid in groups and cost.key.wave_kind == "full" and groups[gid].count:
                for resource, seconds in cost.service_s:
                    service[gid][resource] += seconds * cost.count / groups[gid].count
    topology = LaunchTopology(kind="resident")
    per_unit = {}
    for gid, summary in groups.items():
        evaluation = SimpleNamespace(total_s=summary.per_unit_s, resource_service_s=tuple(service[gid].items()))
        per_unit[gid] = _resident_group_bound(evaluation, effective, topology, "resource_bound")[0]
    sequence = program_one.launches[0].effective_work_units().instance_group_ids()
    spatial = list_schedule(sequence, per_unit, launch_one.sm_count * effective)
    return Estimate(spatial.kernel_body_s, shared.launches["main"].kernel_body_s, residency,
                    "resident_group_resource_bound_nonconstructive", single, shared,
                    tuple(sorted(per_unit.items())), effective)
