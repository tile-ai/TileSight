"""Resolve entry providers from the imported checkout, never a support constant."""

import importlib
import inspect
import os
import subprocess
from pathlib import Path


class TileOpsCheckoutError(ValueError):
    """An entry belongs to an unverified or mismatched source checkout."""


def checked_entry_provider(kernel=None, *, expected_revision=None):
    from tilesight_for_tilelang._tileops.entry_provider import entry_provider_for_revision

    module = importlib.import_module("tileops")
    module_path = Path(module.__file__).resolve()
    source_root = module_path.parent.parent
    expected_root = os.environ.get("TILESIGHT_TILEOPS_SOURCE_ROOT")
    if expected_root and source_root != Path(expected_root).resolve():
        raise TileOpsCheckoutError("imported TileOps source root differs from scan source root")
    if kernel is not None:
        kernel_source = Path(inspect.getfile(type(kernel))).resolve()
        if not kernel_source.is_relative_to(source_root / "tileops"):
            raise TileOpsCheckoutError("captured kernel class is outside imported TileOps source root")

    def git(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(source_root), *args], text=True, encoding="utf-8",
            ).strip()
        except (OSError, subprocess.CalledProcessError) as error:
            raise TileOpsCheckoutError("cannot verify imported TileOps checkout") from error

    checkout = Path(git("rev-parse", "--show-toplevel")).resolve()
    revision = git("rev-parse", "HEAD")
    declared = expected_revision or os.environ.get("TILESIGHT_TILEOPS_REVISION")
    if declared is not None and declared != revision:
        raise TileOpsCheckoutError("actual TileOps revision differs from declared scan revision")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise TileOpsCheckoutError("TileOps checkout has tracked modifications")
    try:
        provider = entry_provider_for_revision(revision)
    except ValueError as error:
        raise TileOpsCheckoutError(str(error)) from error
    return provider, {
        "tileops_revision": revision, "source_root": str(source_root),
        "checkout_root": str(checkout), "import_path": str(module_path),
        "provider_id": provider.provider_id, "provider_version": provider.provider_version,
    }
