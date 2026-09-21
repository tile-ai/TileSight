"""One immutable request vocabulary; no entry execution or compiler imports."""
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping

from .codec.json import canonical_json, strict_json_loads
from .core import _freeze_json_mapping

ANALYSIS_REQUEST_SCHEMA = "tilesight-analysis-request/v1"
COMPILE_REQUEST_KEYS = ("target", "target_host", "pass_configs", "compile_flags", "opt_level")
REQUEST_KEYS = ("schema_version", "kind", "file", "function", "factory_args", "specialization",
                "prim_func_name", "kernel_id", "source_root", "scalar_parameters", "input_values",
                *COMPILE_REQUEST_KEYS)
NONIDENTITY_CALL_KEYS = ("tilesight_source_root", "progress", "runtime_arguments")


@dataclass(frozen=True)
class AnalysisRequest:
    data: Mapping

    def __post_init__(self):
        value = self.data
        if set(value) != set(REQUEST_KEYS) or value["schema_version"] != ANALYSIS_REQUEST_SCHEMA:
            raise ValueError("invalid analysis request schema/fields")
        if value["kind"] not in {"file", "primfunc"}:
            raise ValueError("invalid analysis request kind")
        for key in ("factory_args", "specialization", "scalar_parameters", "input_values"):
            if not isinstance(value[key], Mapping):
                raise ValueError("analysis request requires object: " + key)
        for key in ("file", "function", "prim_func_name", "source_root"):
            if value[key] is not None and (type(value[key]) is not str or not value[key]):
                raise ValueError("invalid analysis request " + key)
        if type(value["kernel_id"]) is not str or not value["kernel_id"]:
            raise ValueError("analysis request requires kernel_id")
        if value["kind"] == "file" and (not value["file"] or not value["function"]):
            raise ValueError("file analysis request requires file/function")
        if type(value["opt_level"]) is not int or value["opt_level"] != 3:
            raise ValueError("analysis request requires opt_level=3")
        for key in ("target", "target_host"):
            if value[key] is not None and not isinstance(value[key], (str, Mapping)):
                raise ValueError("analysis request target must be JSON")
        if value["pass_configs"] is not None and not isinstance(value["pass_configs"], Mapping):
            raise ValueError("analysis request pass_configs must be an object")
        if value["compile_flags"] is not None and (type(value["compile_flags"]) not in {list, tuple}
                or any(type(flag) is not str for flag in value["compile_flags"])):
            raise ValueError("analysis request compile_flags must be an ordered string list")
        object.__setattr__(self, "data", _freeze_json_mapping("analysis request", value))

    @classmethod
    def from_entry(cls, entry):
        allowed = set(REQUEST_KEYS) - {"schema_version", "kind"}
        if set(entry) - allowed - set(NONIDENTITY_CALL_KEYS):
            raise ValueError("unknown analysis request fields: " + ", ".join(sorted(set(entry) - allowed - set(NONIDENTITY_CALL_KEYS))))
        values = {key: entry.get(key) for key in allowed}
        values.update(schema_version=ANALYSIS_REQUEST_SCHEMA, kind="file")
        values["file"] = str(Path(entry["file"]).expanduser().resolve())
        values["source_root"] = str(Path(entry["source_root"]).expanduser().resolve()) if entry.get("source_root") else None
        values["kernel_id"] = entry.get("kernel_id") or entry["function"]
        values["opt_level"] = entry.get("opt_level", 3)
        for key in ("factory_args", "specialization", "scalar_parameters", "input_values"):
            values[key] = entry.get(key) if entry.get(key) is not None else {}
        return cls(values)

    @classmethod
    def for_primfunc(cls, *, kernel_id, scalar_parameters, specialization, input_values, compile_request):
        return cls({"schema_version": ANALYSIS_REQUEST_SCHEMA, "kind": "primfunc", "file": None,
                    "function": None, "factory_args": {}, "specialization": specialization,
                    "prim_func_name": None, "kernel_id": kernel_id, "source_root": None,
                    "scalar_parameters": scalar_parameters, "input_values": input_values,
                    **compile_request})

    def payload(self):
        return strict_json_loads(canonical_json(self.data))

    def canonical(self):
        return canonical_json(self.data)

    def file_kwargs(self):
        if self.data["kind"] != "file":
            raise ValueError("runtime re-entry requires a file analysis request")
        return {key: value for key, value in self.payload().items() if key not in {"kind", "schema_version"}}
