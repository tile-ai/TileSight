"""Import NCU raw long/wide CSV with exact single-launch accounting."""

import csv
import io
import math
from pathlib import Path

from .contracts import SCHEMA, artifact, digest, validate_request
from .metrics import METRICS

_UNITS = {
    "byte": ("byte", 1), "Kbyte": ("byte", 1000), "Mbyte": ("byte", 1e6), "Gbyte": ("byte", 1e9),
    "sector": ("sector", 1), "Ksector": ("sector", 1000), "Msector": ("sector", 1e6), "Gsector": ("sector", 1e9),
    "request": ("request", 1), "Krequest": ("request", 1000), "Mrequest": ("request", 1e6),
    "second": ("second", 1), "msecond": ("second", 1e-3), "usecond": ("second", 1e-6), "nsecond": ("second", 1e-9),
    "s": ("second", 1), "ms": ("second", 1e-3), "us": ("second", 1e-6), "ns": ("second", 1e-9),
    "%": ("percent", 1), "cycle": ("cycle", 1), "Kcycle": ("cycle", 1000), "Mcycle": ("cycle", 1e6), "Gcycle": ("cycle", 1e9),
    "cycle/second": ("hertz", 1), "cycle/nsecond": ("hertz", 1e9), "cycle/usecond": ("hertz", 1e6),
    "Hz": ("hertz", 1), "hz": ("hertz", 1), "Khertz": ("hertz", 1000), "Mhertz": ("hertz", 1e6), "Ghertz": ("hertz", 1e9),
}
_COUNT_UNITS = {"", "register/thread", "register", "block", "warp", "warp/cycle", "inst", "inst/cycle", "thread", "wavefront", "bank conflict", "SM", "branches"}


def normalize(value, unit, expected):
    if value.strip() in {"", "n/a", "N/A", "nan", "-"}:
        return None, "missing", "NCU returned no numeric value"
    try:
        number = float(value.replace(",", ""))
    except ValueError:
        return None, "invalid", "non-numeric counter"
    if not math.isfinite(number) or number < 0:
        return None, "invalid", "non-finite or negative counter"
    if expected == "count" and unit in _COUNT_UNITS:
        return number, "supported", None
    if expected == "request" and unit == "":
        return number, "supported", None  # NCU raw uses an empty unit for LSU request counts.
    converted = _UNITS.get(unit.removesuffix("/block") if expected == "byte" else unit)
    if converted is None or converted[0] != expected:
        return None, "invalid", f"unit mismatch: {unit!r} -> {expected}"
    return number * converted[1], "supported", None


def parse_csv(text):
    rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    header_positions = [i for i, row in enumerate(rows) if "ID" in row and "Kernel Name" in row]
    if len(header_positions) != 1:
        raise ValueError("NCU CSV requires exactly one raw table header")
    offset = header_positions[0]
    header = rows[offset]
    if len(header) != len(set(header)):
        raise ValueError("duplicate CSV columns")
    data = [row for row in rows[offset + 1:] if row and len(row) == len(header)]
    units = {}
    records = []
    if "Metric Name" in header:
        for row in data:
            records.append(dict(zip(header, row)))
    else:
        if not data or data[0][header.index("ID")] != "":
            raise ValueError("NCU wide CSV unit row missing")
        units = dict(zip(header, data[0]))
        records = [dict(zip(header, row)) for row in data[1:]]
    identity_keys = ("ID", "Process ID", "Kernel Name", "Context", "Stream", "Device")
    launches = {tuple(record.get(k, "") for k in identity_keys) for record in records}
    if len(launches) != 1:
        raise ValueError(f"expected one kernel launch, found {len(launches)}")
    identity = dict(zip(identity_keys, next(iter(launches))))
    raw = {}
    if "Metric Name" in header:
        for row in records:
            name = row["Metric Name"]
            value = (row.get("Metric Value", ""), row.get("Metric Unit", ""))
            if name in raw and raw[name] != value:
                raise ValueError("conflicting repeated metric: " + name)
            raw[name] = value
    else:
        if len(records) != 1:
            raise ValueError("duplicate wide launch rows")
        raw = {name: (value, units[name]) for name, value in records[0].items() if "__" in name}
    return identity, raw


def import_csv(path, request, *, provenance=None, available=None):
    validate_request(request)
    identity, raw = parse_csv(Path(path).read_text(encoding="utf-8-sig"))
    if identity["Kernel Name"] != request["target"]["symbol"]:
        raise ValueError("captured kernel symbol differs from exact target")
    metrics = {}
    for spec in METRICS:
        value, unit = raw.get(spec.name, ("", ""))
        number, status, reason = normalize(value, unit, spec.unit)
        if spec.name not in raw and available is not None and spec.name not in available:
            status, reason = "unsupported", "not advertised by queried NCU/device version"
        metrics[spec.key] = {**spec.payload(), "value": number, "status": status,
                             "reason": reason, "raw_value": value or None, "raw_unit": unit or None,
                             "scope": "kernel_launch", "origin": str(Path(path).resolve())}
    return {"schema_version": SCHEMA, "status": "complete" if all(v["status"] == "supported" for v in metrics.values()) else "partial",
            "request": request, "request_digest": digest(request), "launch": identity,
            "metrics": metrics, "artifacts": [artifact(path)], "provenance": provenance or {},
            "diagnostics": [], "unregistered_metrics": sorted(set(raw) - {s.name for s in METRICS})}
