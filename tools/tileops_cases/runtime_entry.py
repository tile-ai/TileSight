"""Fixed-catalog PrimFunc adapter shared by model and NCU driver requests."""
from pathlib import Path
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


def request(suite, case_id):
    if suite == 'examples':
        from examples.run import request as example_request
        return example_request(case_id)
    from tilesight_for_tilelang.entry import KernelRequest
    from tools.tileops_cases.core import bindings
    case, _, jit, prim = materialize(suite, case_id)
    return KernelRequest(str(Path(__file__).resolve()), 'primfunc',
        dict(suite=suite, case_id=case_id), {}, case['target']['architecture'],
        dict(getattr(jit, 'pass_configs', None) or {}), bindings(case, prim),
        device_kernel=case.get('device_kernel'))
