"""Compatibility alias for canonical contract relations."""
import sys as _sys
from .contracts import relations as _implementation
_sys.modules[__name__] = _implementation
