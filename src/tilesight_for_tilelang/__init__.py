"""TileSight for TileLang: estimate a TileLang kernel's run time with TileSight.

The kernel is lowered once with TileLang's public pipeline; the program after
``PipelinePlanning`` is translated into TileSight's public modeling API
(``tilesight.modeling.program``) and analyzed. See ``api.profile_source_file``.
"""

__version__ = "0.5.0"

from .api import Profile, dumps, profile_primfunc, profile_request, profile_source_file  # noqa: E402
from .entry import KernelRequest  # noqa: E402
from .errors import Refusal  # noqa: E402
from .staged import StagedProfile, profile_staged_request, profile_staged_primfunc  # noqa: E402
from .staged_joint import joint_staged  # noqa: E402

__all__ = ["KernelRequest", "Profile", "Refusal", "dumps", "profile_primfunc", "profile_request", "profile_source_file",
           "StagedProfile", "profile_staged_request", "profile_staged_primfunc", "joint_staged"]

from .frontend.entry import profile_frontend_request, profile_frontend_primfunc
from .semantics.program_binding.profile import AnalysisProfile
from .semantics.program_binding.joint import joint_profile
__all__ += ["profile_frontend_request", "profile_frontend_primfunc", "AnalysisProfile", "joint_profile"]

from .runtime import PreparedKernel, prepare_kernel, measurement_request
__all__ += ['PreparedKernel', 'prepare_kernel', 'measurement_request']
