"""Stable repository entry; implementation is tools.capture.run."""
import sys
from pathlib import Path
_root = Path(__file__).resolve().parents[1]
for _path in (_root / "tools", _root / "src", _root):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
if __name__ == "__main__":
    import runpy
    runpy.run_module("tools.capture.run", run_name="__main__")
else:
    from importlib import import_module
    _module = import_module("tools.capture.run")
    sys.modules[__name__] = _module
