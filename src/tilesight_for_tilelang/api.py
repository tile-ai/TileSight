"""Public API; importing the facade does not initialize model backends."""

from importlib import import_module as _import_module

__all__ = [
    "SourceTileSightProfile",
    "analyze_semantic_primfunc_vnext",
    "build_report_view_model",
    "profile",
    "profile_primfunc",
    "profile_source_file",
    "profile_source_primfunc",
    "profile_tilelang_kernel",
    "render_report_html",
    "render_report_tables",
]

_EXPORTS = {
    "SourceTileSightProfile": "source_profile",
    "profile_source_file": "source_profile",
    "profile_source_primfunc": "source_profile",
    "build_report_view_model": "report_view",
    "render_report_html": "report_renderers",
    "render_report_tables": "report_renderers",
    "analyze_semantic_primfunc_vnext": "vnext_api",
    "profile": "vnext_api",
    "profile_primfunc": "vnext_api",
    "profile_tilelang_kernel": "vnext_api",
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(_import_module("." + _EXPORTS[name], __package__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
