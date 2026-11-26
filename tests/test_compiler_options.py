"""Compiler option detachment must preserve enum values and ordered flags."""
from enum import Enum
from types import SimpleNamespace
import pytest

from tilesight_for_tilelang.entry import KernelRequest, normalize_pass_configs, resolve


class Key(Enum):
    FAST = 'tl.enable_fast_math'


def test_pass_options_use_enum_values_and_reject_conflicts():
    assert normalize_pass_configs({Key.FAST: True}) == {'tl.enable_fast_math': True}
    with pytest.raises(ValueError, match='conflicting'):
        normalize_pass_configs({Key.FAST: True, 'tl.enable_fast_math': False})


@pytest.mark.parametrize('override, expected', [(None, ('-include', 'helper.h')), ([], ()), (['-O2'], ('-O2',))])
def test_resolve_compiler_options(monkeypatch, override, expected):
    import tilesight_for_tilelang.entry as entry
    prim = object()
    kernel = SimpleNamespace(get_tir=lambda: prim, pass_configs={Key.FAST: True},
                             compile_flags=['-include', 'helper.h'])
    monkeypatch.setattr(entry, '_load_module', lambda p: (SimpleNamespace(kernel=kernel), 'digest'))
    monkeypatch.setattr(entry, '_call_factory', lambda k, a: k)
    monkeypatch.setattr(entry, '_select', lambda p, n: p)
    result = resolve(KernelRequest('source.py', 'kernel', compile_flags=override))
    assert result.prim_func is prim
    assert dict(result.pass_configs) == {'tl.enable_fast_math': True}
    assert result.compile_flags == expected


def test_joint_rejects_different_explicit_compiler_flags():
    from tilesight_for_tilelang.runtime_identity import association_problems
    # Other missing identity fields may also be reported; flags must not be ignored.
    identity = dict(kernel_symbol='k', grid=[1]*3, block=[1]*3, dynamic_shared_bytes=0,
                    compile_flags=['-include', 'a.h'])
    obs = dict(launch={}, provenance={'driver_receipt': {'compile_flags':['-include','b.h']}})
    assert 'driver compile_flags missing or mismatched' in association_problems(identity, obs, 132)
