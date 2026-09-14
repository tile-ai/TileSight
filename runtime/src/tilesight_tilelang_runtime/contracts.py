"""JSON-only v2 contract, separate from the root CUPTI v1 contract."""

import hashlib
import json
import math
from pathlib import Path

SCHEMA = "tilesight-ncu-observation/v2"
REQUEST_SCHEMA = "tilesight-ncu-request/v2"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def artifact(path):
    value = Path(path)
    return {"path": str(value.resolve()), "sha256": hashlib.sha256(value.read_bytes()).hexdigest(), "bytes": value.stat().st_size}


def read_json(path):
    def reject(value):
        raise ValueError("non-finite JSON constant: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=reject)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def validate_request(request):
    from .metrics import BY_KEY
    if request.get("schema_version") != REQUEST_SCHEMA:
        raise ValueError("expected " + REQUEST_SCHEMA)
    target = request.get("target", {})
    if not isinstance(target.get("symbol"), str) or not target["symbol"] or target["symbol"].startswith("regex:"):
        raise ValueError("target symbol must be a nonempty exact kernel name")
    if target.get("name_base") not in {"function", "demangled", "mangled"}:
        raise ValueError("explicit target name_base required")
    if type(target.get("launch_skip")) is not int or target["launch_skip"] < 0:
        raise ValueError("launch_skip must be a nonnegative integer")
    if not request.get("device", {}).get("uuid", "").startswith("GPU-"):
        raise ValueError("device GPU UUID required")
    config = request.get("capture", {})
    if config.get("cache_control") not in {"all", "none"} or config.get("clock_control") not in {"none", "base"}:
        raise ValueError("explicit cache and clock controls required")
    if config.get("replay_mode") not in {"kernel", "application"}:
        raise ValueError("explicit replay mode required")
    if type(config.get("warmup")) is not int or config["warmup"] < 0:
        raise ValueError("warmup must be declared by the application driver")
    if config.get("profile_from_start") not in {"on", "off"}:
        raise ValueError("profile_from_start must be explicit")
    if not isinstance(request.get("command"), list) or not request["command"] or any(not isinstance(v, str) for v in request["command"]):
        raise ValueError("command must be an argv list")
    keys = request.get("metric_keys")
    if keys is not None and (not isinstance(keys, list) or not keys or any(not isinstance(k, str) or k not in BY_KEY for k in keys) or len(keys) != len(set(keys))):
        raise ValueError("metric_keys must be a nonempty unique list of registered keys")
    return request


def validate_observation(observation):
    if observation.get("schema_version") != SCHEMA:
        raise ValueError("expected " + SCHEMA)
    validate_request(observation["request"])
    if observation.get("request_digest") != digest(observation["request"]):
        raise ValueError("request digest mismatch")
    if observation.get("status") not in {"complete", "partial", "failed"}:
        raise ValueError("invalid observation status")
    for key, item in observation.get("metrics", {}).items():
        if item.get("status") not in {"supported", "missing", "invalid", "unsupported"}:
            raise ValueError("invalid metric status: " + key)
        value = item.get("value")
        if item["status"] == "supported" and (type(value) not in {int, float} or not math.isfinite(value) or value < 0):
            raise ValueError("invalid metric value: " + key)
        if item["status"] != "supported" and value is not None:
            raise ValueError("unavailable metric must be null: " + key)
    return observation
