"""Stable repository entry; implementation is tools.compare.scan_summary."""
import sys
from pathlib import Path
_root = Path(__file__).resolve().parents[1]
for _path in (_root / "tools", _root / "src", _root):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
if __name__ == "__main__":
    import runpy
    runpy.run_module("tools.compare.scan_summary", run_name="__main__")
else:
    from importlib import import_module
    _module = import_module("tools.compare.scan_summary")
    sys.modules[__name__] = _module
