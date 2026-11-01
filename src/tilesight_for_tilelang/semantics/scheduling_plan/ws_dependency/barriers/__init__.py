"""P1 facts -> effects -> source counters -> generations -> dependencies."""
from .normalize import normalize
from .streams import build_streams
from .generations import resolve
from .projection import project
from .contracts import BarrierResult
from .ordered_named import repair


def solve(scope, events, rounds):
    inventory=normalize(scope,events,rounds)
    streams=build_streams(inventory,events,rounds)
    plans=resolve(scope,inventory,streams,events,rounds)
    projected=project(plans)
    repaired=repair(projected[0],inventory,streams,events,rounds)
    if any(a is not b for a,b in zip(repaired,projected[0])):
        projected=project(repaired)
    plans,relations,flips,initial,actions,findings=projected
    findings=tuple(dict.fromkeys([(r.source,r.reason) for r in inventory.requirements]+list(findings)))
    return BarrierResult(inventory,streams,plans,relations,flips,initial,actions,findings)
