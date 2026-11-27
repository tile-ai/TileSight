"""Fixed-catalog PrimFunc adapter shared by model and NCU driver requests."""
from pathlib import Path
from dataclasses import dataclass, replace
import hashlib
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def materialize(suite, case_id):
    from tools.tileops_cases.core import load_suite, build_source
    from tools.tileops_cases.suite_registry import suite_root
    root = suite_root(suite)
    data, snapshot = load_suite(root)
    case = next(c for c in data['cases'] if c['id'] == case_id)
    jit, prim = build_source(case, root)
    return case, snapshot, jit, prim


def primfunc(suite, case_id):
    return materialize(suite, case_id)[3]


def expanded_primfunc(builder, source_root):
    """Replay one validated factory with fixed arguments, without a catalog rescan.

    Native TileLang Layout objects do not reliably round-trip through TVM JSON.
    Reconstruct them from the original pinned factory in each consumer process.
    """
    from tools.tileops_cases.core import build_source
    return build_source({'builder': builder}, Path(source_root))[1]


@dataclass(frozen=True)
class PreparedRuntime:
    request: object
    prim_func: object


def runtime_recipes(case):
    """Separate catalog buffer ownership metadata from runtime initialization.

    Keep unknown fields visible to strict recipe validation; only these explicit
    catalog identity/role fields are consumed here.
    """
    return {spec['name']: {k: v for k, v in spec.items() if k not in ('name', 'role')}
            for spec in case.get('inputs', ())}


def detached_primfunc(path, sha256):
    """NCU application replay reloads the exact frozen IR, not the whole catalog."""
    from tilelang import tvm
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError('frozen PrimFunc digest mismatch')
    prim = tvm.ir.load_json(data.decode())
    if not isinstance(prim, tvm.tirx.PrimFunc):
        raise TypeError('frozen runtime input must be one PrimFunc')
    return prim


def prepare(suite, case_id):
    from tilesight_for_tilelang.entry import (KernelRequest, resolve,
        normalize_pass_configs, normalize_compile_flags)
    if suite == 'examples':
        from examples.run import request as example_request
        from examples.run import CATALOG
        req = example_request(case_id)
        resolved = resolve(req)
        return PreparedRuntime(replace(req, pass_configs=dict(resolved.pass_configs),
            compile_flags=normalize_compile_flags(CATALOG['cases'][case_id]['compile_flags'])), resolved.prim_func)
    from tools.tileops_cases.core import bindings
    from tools.tileops_cases.suite_registry import suite_root
    case, _, jit, prim = materialize(suite, case_id)
    req = KernelRequest(str(Path(__file__).resolve()), 'expanded_primfunc',
        dict(builder=case['builder'], source_root=str(suite_root(suite).resolve())),
        {}, case['target']['architecture'],
        normalize_pass_configs(getattr(jit, 'pass_configs', None)), bindings(case, prim),
        device_kernel=case.get('device_kernel'),
        compile_flags=normalize_compile_flags(getattr(jit, 'compile_flags', None)),
        runtime_inputs=runtime_recipes(case))
    return PreparedRuntime(req, prim)


def request(suite, case_id):
    return prepare(suite, case_id).request
