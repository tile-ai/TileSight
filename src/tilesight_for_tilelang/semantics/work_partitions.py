"""Detached cost-allocation certificate; no shape or actor inference."""
import json
from fractions import Fraction
from math import isfinite, isclose


def partition_marker(operation, endpoints, assigned_flops):
    attrs = dict(operation.attributes)
    try:
        dimensions = tuple(int(attrs[name]) for name in ('m', 'n', 'k'))
    except (KeyError, ValueError, TypeError):
        return None
    if min(dimensions) <= 0:
        return None
    original = 2 * dimensions[0] * dimensions[1] * dimensions[2]
    fraction = Fraction(str(assigned_flops)) / original
    return ('work_partition', json.dumps(dict(
        proof='coordinate_participant_conservation_v1', source=operation.source_id,
        endpoints=tuple(endpoints), original_flops=original, assigned_flops=assigned_flops,
        fraction=(fraction.numerator, fraction.denominator)), sort_keys=True))


def certified_flops(operation, flops, original_flops):
    try:
        marker = json.loads(dict(operation.attributes)['work_partition'])
        fraction = Fraction(*marker['fraction'])
        valid = (marker['proof'] == 'coordinate_participant_conservation_v1' and
                 marker['source'] == operation.source_id and bool(marker['endpoints']) and
                 isfinite(flops) and flops >= 0 and fraction >= 0 and
                 marker['original_flops'] == original_flops and
                 isclose(marker['assigned_flops'], flops, rel_tol=1e-9) and
                 isclose(float(fraction) * original_flops, flops, rel_tol=1e-9))
        return flops if valid else None
    except (KeyError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None
