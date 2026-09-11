"""Run pytest against production modules loaded in memory from 2357b769.

Usage: python tools/refactor/run_frozen_tests.py -- pytest -q tests/test_example.py

Tests and fixtures remain in the current worktree. This checks runtime behavior,
not tests that deliberately read production source files from the filesystem.
No checkout, fixture, production source, or bytecode is written by this loader.
"""
from __future__ import annotations

import argparse
import importlib.abc
import importlib.util
import linecache
from pathlib import Path
import subprocess
import sys

BASELINE = "2357b769"
ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "tilesight_for_tilelang"


class FrozenProduction(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self) -> None:
        paths = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", BASELINE, "src/" + PACKAGE],
            cwd=ROOT,
        ).decode("utf-8").splitlines()
        self.modules: dict[str, tuple[str, bool]] = {}
        for path in paths:
            if not path.endswith(".py"):
                continue
            name = path[len("src/") :].replace("/", ".")[:-3]
            package = name.endswith(".__init__")
            if package:
                name = name[: -len(".__init__")]
            self.modules[name] = (path, package)

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.modules:
            if fullname == PACKAGE or fullname.startswith(PACKAGE + "."):
                raise ModuleNotFoundError(
                    f"{fullname} does not exist in frozen production {BASELINE}",
                    name=fullname,
                )
            return None
        filename, package = self.modules[fullname]
        return importlib.util.spec_from_loader(
            fullname,
            self,
            origin=str(ROOT / filename),
            is_package=package,
        )

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        filename, package = self.modules[module.__name__]
        module.__file__ = str(ROOT / filename)
        if package:
            module.__path__ = [str((ROOT / filename).parent)]
        source = subprocess.check_output(
            ["git", "show", BASELINE + ":" + filename], cwd=ROOT
        ).decode("utf-8")
        # Keep tracebacks and inspect.getsource on the frozen source as well.
        linecache.cache[module.__file__] = (
            len(source), None, source.splitlines(keepends=True), module.__file__
        )
        exec(compile(source, module.__file__, "exec"), module.__dict__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args().pytest_args
    if args[:1] == ["--"]:
        args = args[1:]
    if args[:1] == ["pytest"]:
        args = args[1:]
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))
    sys.meta_path.insert(0, FrozenProduction())
    print(f"Frozen production: {BASELINE}; tests and fixtures: current worktree", flush=True)
    import pytest
    return pytest.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
