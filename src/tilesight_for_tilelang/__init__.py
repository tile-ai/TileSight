"""Public TileSight for TileLang API, loaded on demand."""
from importlib import import_module as _import_module

__version__ = "0.3.0"
__all__ = ['AdapterProfileReport', 'Diagnostic', 'KernelEntry', 'NumericRequestResult', 'RequestMemoryAnalysis', 'SourceTileSightProfile', 'build_report_view_model', 'profile', 'profile_primfunc', 'profile_source_file', 'profile_source_primfunc', 'profile_tilelang_kernel', 'render_report_html', 'render_report_tables']
_EXPORTS = {'AdapterProfileReport': 'contracts.results.profile', 'Diagnostic': 'contracts.core', 'KernelEntry': 'contracts.core', 'NumericRequestResult': 'contracts.results.profile', 'RequestMemoryAnalysis': 'contracts.results.memory', 'SourceTileSightProfile': 'api', 'build_report_view_model': 'api', 'profile': 'api', 'profile_primfunc': 'api', 'profile_source_file': 'api', 'profile_source_primfunc': 'api', 'profile_tilelang_kernel': 'api', 'render_report_html': 'api', 'render_report_tables': 'api'}

def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(_import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value

def __dir__():
    return sorted(set(globals()) | set(__all__))
