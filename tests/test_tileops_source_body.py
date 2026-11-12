from pathlib import Path

import pytest

from tools.tileops_cases.builders import registered_source_body


def test_original_closure_factory_uses_selected_source_without_constructor(monkeypatch):
    from tools.tileops_cases import core
    resolved = []
    registry = {}
    class Original:
        def __init__(self):
            raise AssertionError('must not run a Kernel constructor')

        def _make_op_func(self):
            alpha = self.alpha
            return lambda x: alpha * x

    source = {'owner': Original, 'registry': lambda k, fn: registry.update({k: fn}),
              'factory': lambda N, op_name: (N, registry[op_name]),
              'transform': lambda fn: lambda x: fn(x) + 1}
    root = Path('selected-snapshot')
    def resolve(ref, actual_root):
        assert actual_root == root
        resolved.append(ref['symbol'])
        return source[ref['symbol']]
    monkeypatch.setattr(core, 'resolve_symbol', resolve)
    size, fn = registered_source_body(factory={'symbol':'factory'}, body={'symbol':'owner'},
        registry={'symbol':'registry'}, arguments={'N': 1024}, source_root=root,
        body_configuration={'method':'_make_op_func','attributes':{'alpha':2},
                            'transforms':[{'symbol':'transform'}]})
    assert size == 1024 and fn(3) == 7
    assert set(resolved) == set(source)


def test_static_source_body_and_reserved_registration_key(monkeypatch):
    from tools.tileops_cases import core
    source = {'body': lambda x:x+2, 'registry':lambda *args:None,
              'factory':lambda op_name:op_name}
    monkeypatch.setattr(core,'resolve_symbol',lambda ref,root:source[ref['symbol']])
    kwargs = dict(factory={'symbol':'factory'},body={'symbol':'body'},registry={'symbol':'registry'},
                  arguments={},body_configuration={},source_root=Path('release'))
    assert registered_source_body(**kwargs).startswith('tilesight_explicit_closure:')
    with pytest.raises(ValueError,match='overwrite'):
        registered_source_body(**{**kwargs,'arguments':{'op_name':'bad'}})


def test_packed_uint32_fixture_keeps_range_checks():
    from tools.tileops_cases.fixture_values import validate_fixture
    spec = dict(dtype='uint32', recipe='uniform', shape=[8], value=2**32-1)
    validate_fixture(spec)
    for value in (-1, 2**32):
        with pytest.raises(ValueError, match='range'):
            validate_fixture({**spec, 'value':value})
