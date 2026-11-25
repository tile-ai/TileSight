"""Invocation-owned S4 deadline; native graphs cross the worker as one graph."""
import io
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time
import threading
from dataclasses import fields, is_dataclass


def dump(module, path):
    from tilelang import tvm
    from tvm_ffi import Object
    from .extraction import key
    native, ids = [], {}
    class Writer(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, Object):
                token = key(obj)
                if token not in ids:
                    ids[token] = len(native)
                    native.append(obj)
                return ('native', ids[token])
    manifest = io.BytesIO()
    Writer(manifest, protocol=5).dump(module)
    # Include native-key side indexes explicitly, never serialize pointer IDs
    # as if they were stable across processes.
    with open(path, 'wb') as stream:
        pickle.dump((manifest.getvalue(), tvm.ir.save_json(tvm.runtime.convert(native)), ids), stream, protocol=5)


def load(path):
    from tilelang import tvm
    from .extraction import key
    with open(path, 'rb') as stream:
        manifest, graph, identities = pickle.load(stream)
    native = tvm.ir.load_json(graph)
    class Reader(pickle.Unpickler):
        def persistent_load(self, identity):
            tag, index = identity
            if tag != 'native':
                raise ValueError('invalid S4 transport identity')
            return native[index]
    module = Reader(io.BytesIO(manifest)).load()
    from .contracts import ExecutionContext
    seen = set()
    def remap(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, ExecutionContext):
            value.condition_origins = tuple((key(native[identities[k]]), origin)
                                            for k, origin in value.condition_origins)
        if is_dataclass(value):
            for f in fields(value):
                remap(getattr(value, f.name))
        elif isinstance(value, dict):
            for child in value.values():
                remap(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                remap(child)
    remap(module)
    return module


def select(source, budget, seconds):
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('s4_timeout_seconds must be positive and finite, or None')
    with tempfile.TemporaryDirectory(prefix='tilesight-s4-') as directory:
        root = Path(directory)
        dump(source, root / 'input.bin')
        with (root / 'worker.log').open('w') as log:
            child = subprocess.Popen([sys.executable, '-m', __name__, directory, str(budget)],
                                     stdin=subprocess.PIPE, stdout=log, stderr=log)
            try:
                startup = time.monotonic()
                while not (root / 'started').exists() and child.poll() is None:
                    if time.monotonic() - startup > 60:
                        raise RuntimeError('S4 worker startup exceeded 60 seconds')
                    time.sleep(.01)
                if not (root / 'started').exists():
                    raise RuntimeError((root / 'worker.log').read_text())
                began = float((root / 'started').read_text())
                while child.poll() is None and not (root / 'finished').exists():
                    if time.monotonic() - began >= seconds:
                        child.kill(); child.wait()
                        from .coarse import build_model
                        return build_model(source, timeout=seconds, elapsed=time.monotonic() - began)
                    time.sleep(.01)
                child.wait(timeout=60)
                if child.returncode:
                    raise RuntimeError('S4 worker failed:\n' + (root / 'worker.log').read_text())
                elapsed = float((root / 'finished').read_text()) - began
                if elapsed > seconds:
                    from .coarse import build_model
                    return build_model(source, timeout=seconds, elapsed=elapsed)
                return load(root / 'output.bin')
            finally:
                if child.poll() is None:
                    child.kill(); child.wait()
                child.stdin.close()


def worker(directory, budget):
    # The private pipe is a parent-lifetime lease. EOF also happens when an
    # outer scan timeout kills our parent without running Python finally.
    def parent_lifetime():
        os.read(sys.stdin.fileno(), 1)
        os._exit(125)
    threading.Thread(target=parent_lifetime, daemon=True).start()
    root = Path(directory)
    source = load(root / 'input.bin')
    from .scenarios import select_scenarios
    (root / 'started.tmp').write_text(str(time.monotonic()))
    (root / 'started.tmp').replace(root / 'started')
    result = select_scenarios(source, budget=budget)
    (root / 'finished.tmp').write_text(str(time.monotonic()))
    (root / 'finished.tmp').replace(root / 'finished')
    dump(result, root / 'output.bin')


if __name__ == '__main__':
    worker(sys.argv[1], int(sys.argv[2]))
