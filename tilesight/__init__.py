"""TileSight: analytical performance model of tile programs on GPUs.

    import tilesight as sight
    from tilesight.arch.h200_sxm import H200_SXM

    kb = sight.KernelBuilder("main", grid={"n": 32, "m": 32})        # describe a kernel (tilesight/program/README.md)
    ...
    result = sight.analyze(kb.program(), H200_SXM().set_to_microbench())

Runnable programs for many operators are in ``tilesight.examples``, the power model in ``tilesight.power``, kernels
on several GPUs in ``tilesight.distributed``.
"""

from .program import *  # noqa: F401,F403
from .program import __all__  # noqa: F401
from . import arch  # noqa: F401
from .arch import Arch  # noqa: F401
