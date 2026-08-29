"""Resolution and canonical capture of executable catalog selector providers."""

from __future__ import annotations

import importlib
import re
from typing import Any

from .types import ProviderMode, SelectorRef


def resolve_python_symbol(symbol: str) -> Any:
    """Resolve ``package.module.qualname`` without requiring a colon separator."""

    parts = symbol.split(".")
    for split in range(len(parts), 0, -1):
        module_name = ".".join(parts[:split])
        try:
            value: Any = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name != module_name and not module_name.startswith(
                f"{error.name}."
            ):
                raise
            continue
        for attribute in parts[split:]:
            value = getattr(value, attribute)
        return value
    raise ImportError(f"cannot resolve Python symbol {symbol!r}")


def selector_runtime_payload(selector: SelectorRef) -> dict[str, Any]:
    if selector.provider_mode is ProviderMode.SOURCE_ANCHOR:
        return {
            "id": selector.id,
            "provider_mode": selector.provider_mode.value,
            "provider_symbol": selector.provider_symbol,
            "selected_value": selector.value,
        }
    provider = resolve_python_symbol(selector.provider_symbol)
    if selector.provider_mode is ProviderMode.CALLABLE_MEMBERSHIP:
        if not callable(provider):
            raise TypeError(
                f"selector provider {selector.provider_symbol!r} is not callable"
            )
        values = provider()
        if type(values) not in {tuple, list, set, frozenset}:
            raise TypeError(
                "callable-membership provider must return a finite collection"
            )
        normalized = tuple(sorted(str(item) for item in values))
        if selector.value not in normalized:
            raise LookupError(
                f"selector {selector.id!r} value {selector.value!r} is absent from "
                f"provider {selector.provider_symbol!r}"
            )
        return {
            "id": selector.id,
            "provider_mode": selector.provider_mode.value,
            "provider_symbol": selector.provider_symbol,
            "selected_value": selector.value,
            "provider_values": normalized,
        }
    if selector.provider_mode is ProviderMode.PYTHON_OBJECT:
        if isinstance(provider, re.Pattern):
            object_payload: dict[str, Any] = {
                "object_kind": "regex_pattern",
                "pattern": provider.pattern,
                "flags": provider.flags,
            }
        elif (
            isinstance(getattr(provider, "regex", None), re.Pattern)
            and type(getattr(provider, "surface_id", None)) is str
            and type(getattr(provider, "fallback_policy", None)) is str
            and type(getattr(provider, "fingerprint_families", None)) is tuple
            and type(getattr(provider, "emitted_physical_kinds", None)) is tuple
        ):
            object_payload = {
                "object_kind": "artifact_pattern_provider",
                "pattern": provider.regex.pattern,
                "flags": provider.regex.flags,
                "surface_id": provider.surface_id,
                "fallback_policy": provider.fallback_policy,
                "fingerprint_families": provider.fingerprint_families,
                "emitted_physical_kinds": provider.emitted_physical_kinds,
            }
        else:
            raise TypeError(
                f"selector provider {selector.provider_symbol!r} must be a compiled regex "
                "or artifact pattern provider"
            )
        return {
            "id": selector.id,
            "provider_mode": selector.provider_mode.value,
            "provider_symbol": selector.provider_symbol,
            "selected_value": selector.value,
            "provider_object": object_payload,
        }
    raise TypeError(f"unsupported provider mode {selector.provider_mode!r}")


__all__ = ["resolve_python_symbol", "selector_runtime_payload"]
