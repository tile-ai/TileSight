"""Observe real supplementation checkpoints without an executable fallback."""
from contextlib import contextmanager
from dataclasses import fields, replace

import pytest

from tilesight_for_tilelang import backend
from tilesight_for_tilelang.emit import emit_program
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.progress import AnalysisProgress, fact
from tilesight_for_tilelang.semantics import protocols
from tilesight_for_tilelang.semantics.emission import emitted_payload


@contextmanager
def supplementation_results(monkeypatch):
    """Keep the actual return values; never replace or bypass supplementation."""
    original = protocols.supplement
    results = []
    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        results.append(result)
        return result
    with monkeypatch.context() as patch:
        patch.setattr(protocols, 'supplement', observe)
        yield results


def emit_diagnostic(source, monkeypatch):
    """Require the real emitter's incomplete-effect boundary and its snapshot."""
    neutral, captured = source
    ts = backend.load()
    progress = AnalysisProgress()
    with supplementation_results(monkeypatch) as results:
        with pytest.raises(Refusal) as failure:
            emit_program(neutral, ts.sight, residency=1,
                         mechanisms=captured.device.mechanisms, progress=progress)
    assert failure.value.code == 'SOURCE_EFFECT_PROJECTION_INCOMPLETE'
    diagnostic, = results
    assert progress.stage == 'protocol_supplementation'
    assert progress.target['emission_finished'] is False
    assert progress.target['attribution']['protocol'] == fact(emitted_payload(diagnostic)['protocol'])
    return diagnostic


def work_snapshot(emitted, sight):
    """Compare complete work contracts at the same supplementation checkpoint.

    Sync/slot/dependency records are protocol, not work. Their assertions stay
    in the calling tests. In particular an unresolved result is never analyzed.
    """
    kinds = (sight.Compute, sight.Load, sight.Store)
    sites = tuple((site.launch, site.chain, site.in_pipeline, site.op)
                  for site in emitted.program.op_sites() if isinstance(site.op, kinds))
    loops, actors = [], []
    def visit(region, launch, chain):
        if isinstance(region, sight.Sequence):
            for child in region.children:
                visit(child, launch, chain)
        elif isinstance(region, sight.Loop):
            loops.append((launch, chain, region.loop_id, region.trip_count))
            for section in ('prologue', 'body', 'epilogue'):
                child = getattr(region, section)
                if child is not None:
                    visit(child, launch, chain + ((region.loop_id, section),))
        elif isinstance(region, sight.Pipeline):
            for actor in region.actors:
                work = tuple(op for op in actor.ops if isinstance(op, kinds))
                if work:
                    names = {op.op_id for op in work}
                    actors.append((launch, chain, replace(actor, ops=work,
                        sequence=tuple(pair for pair in actor.sequence if pair[0] in names))))
        else:
            assert isinstance(region, kinds + (sight.Sync,)), type(region)
    launch_contexts = []
    for launch in emitted.program.launches:
        # Spatial work and WorkGroup overrides affect op multiplicity/fractions
        # even when all static operations and loop bodies are unchanged.
        launch_contexts.append(tuple((field.name, getattr(launch, field.name))
                                     for field in fields(launch) if field.name != 'body'))
        visit(launch.body, launch.name, ())
    assert sites
    return sites, tuple(loops), tuple(actors), tuple(launch_contexts)
