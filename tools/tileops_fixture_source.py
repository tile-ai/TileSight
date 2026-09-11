"""Portable, digest-checked references to approved scan fixture directories."""

import hashlib
from pathlib import Path


def fixture_roots(tileops_root, adapter_root):
    return {'tileops_tests': Path(tileops_root).resolve() / 'tests',
            'adapter_fixtures': Path(adapter_root).resolve() / 'tools/fixtures'}


def canonical_test_id(source, nodeid):
    prefix = {'tileops_tests': 'tests/', 'adapter_fixtures': 'tools/fixtures/'}[source['root_kind']]
    return prefix + source['relative_path'] + '::' + nodeid.split('::', 1)[1]


def describe_fixture(path, *, tileops_root, adapter_root):
    path = Path(path).resolve()
    for kind, root in fixture_roots(tileops_root, adapter_root).items():
        if path.is_relative_to(root):
            return {'path': str(path), 'root_kind': kind,
                    'relative_path': path.relative_to(root).as_posix(),
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    raise ValueError('fixture is outside approved test directories')


def resolve_fixture(source, *, tileops_root, adapter_root):
    roots = fixture_roots(tileops_root, adapter_root)
    kind = source.get('root_kind')
    if kind in roots:
        root = roots[kind]
        relative = Path(source['relative_path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('invalid relative fixture path')
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError('fixture escaped approved directory')
    elif kind is not None:
        raise ValueError('unknown fixture root')
    else:
        # Old observations are usable only inside this checkout, never guessed
        # into another clone from an arbitrary absolute-path suffix.
        path = Path(source['path']).resolve()
        if not any(path.is_relative_to(root) for root in roots.values()):
            raise ValueError('legacy fixture path is outside this checkout')
    if hashlib.sha256(path.read_bytes()).hexdigest() != source['sha256']:
        raise ValueError('fixture content differs from collected source')
    return path
