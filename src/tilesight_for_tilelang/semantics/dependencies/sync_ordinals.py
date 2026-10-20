"""Ownership-qualified synchronization occurrence inverses."""

from dataclasses import replace

from ..contracts import SyncOrdinalMap
from .ordinal_arithmetic import invert_ordinal
from .sync_streams import lookup_sync_cursor


def build_sync_ordinal_map(streams, summary, family, channel=None):
    """Invert an owned advancing channel; preserve sparse image and lifetime."""
    from tilelang import tvm
    t = tvm.tirx
    channel = family.channel if channel is None else channel
    q = t.Var('sync_ordinal', 'int64')
    result = SyncOrdinalMap(family, channel, q, image=t.const(False, 'bool'))
    if not family.advances or not (
            channel == family.channel or
            channel == 'release' and family.effect.kind == 'arrive_wait'):
        return replace(result, gaps=('sync_ordinal_channel_not_advancing',))
    cursor, reasons = lookup_sync_cursor(streams, summary, family,
                                        family.effect.identity, family.slot, channel)
    if reasons:
        return replace(result, gaps=reasons)
    view = invert_ordinal(family.domain, cursor.value, visit=family.visit,
                          epoch_axes=cursor.epoch_axes, ordinal=q)
    # Retain existing public diagnostics; arithmetic itself has no sync identity.
    reasons = tuple('sync_' + reason if reason.startswith('ordinal_') else reason
                    for reason in view.gaps)
    return replace(result, coordinates=view.coordinates, image=view.image,
                   bounds=view.bounds, gaps=reasons)
