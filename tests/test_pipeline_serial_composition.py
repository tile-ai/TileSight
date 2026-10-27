"""Pinned backend contract: serial setup/body/cleanup needs no boundary graph."""
from dataclasses import replace

import pytest
from conftest import needs_tilesight

pytestmark = needs_tilesight


@pytest.mark.parametrize('count', [0, 1, 7])
@pytest.mark.parametrize('outer_count', [1, 3])
def test_external_sequence_preserves_pipeline_and_one_time_work(count, outer_count):
    from tilesight_for_tilelang import backend
    ts = backend.load()
    s = ts.sight
    builder = s.KernelBuilder('main', grid={'x': 1}, threads=128, residency=1)
    state = builder.fragment('state', (128,), 'fp32', carried=True)
    with builder.loop('pipeline', count, stages=2) as loop:
        with loop.prologue():
            before = builder.elementwise('before', [], state, (('add', 1.0, 'cuda'),))
        body = builder.elementwise('body', [state], state, (('add', 2.0, 'cuda'),))
        with loop.epilogue():
            after = builder.elementwise('after', [state], state, (('add', 3.0, 'cuda'),))
    program = builder.program()
    launch = program.launches[0]
    original = launch.loop('pipeline')
    bare = replace(original, prologue=None, epilogue=None)
    serial = s.Sequence((original.prologue, bare, original.epilogue), name='serial_pipeline')

    def execute(region):
        # Both variants remain at precisely the same enclosing execution scope.
        root = s.Loop('outer', outer_count, region) if outer_count != 1 else region
        variant = replace(program, launches=(replace(launch, body=root),))
        return backend.analyze(ts, variant, backend.arch(ts))

    attached, external = execute(original), execute(serial)
    assert bare.body is original.body
    assert external.launch('main').kernel_body_s == pytest.approx(attached.launch('main').kernel_body_s, rel=1e-12)
    for result in (attached, external):
        counts = {op.op_id: op.count for op in result.ops.values()}
        assert (counts[before.op_id], counts[body.op_id], counts[after.op_id]) == (
            outer_count, outer_count * count, outer_count)
