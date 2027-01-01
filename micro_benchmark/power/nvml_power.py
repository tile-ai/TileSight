"""Power, energy, clock and temperature readout through NVML (ctypes, no pynvml, no root).

Fields used (nvml.h, driver 595):
  83  NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION  mJ since driver load (board)
  185 NVML_FI_DEV_POWER_AVERAGE  mW, 1 s average; scopeId 0 = GPU (board), 2 = memory
  186 NVML_FI_DEV_POWER_INSTANT  mW; scopeId as above
  190 NVML_FI_DEV_POWER_CURRENT_LIMIT  mW (enforced, includes out-of-band limits)
  74  NVML_FI_DEV_PERF_POLICY_POWER  ns the SW power cap has been reducing clocks (cumulative)
  269 / 270 / 271  SW thermal / HW thermal / HW power-brake slowdown, ns (cumulative)
  272 / 273  NVML_FI_DEV_POWER_SYNC_BALANCING_FREQ / _AF: accumulated frequency / activity factor
"""
import ctypes, time, threading

NVML_SUCCESS = 0
FI = dict(energy=83, p_avg=185, p_inst=186, p_limit=190, cap_ns=74, swtherm_ns=269, hwtherm_ns=270,
          brake_ns=271, sync_freq=272, sync_af=273)
VALUE_TYPES = {0: "dVal", 1: "uiVal", 2: "ulVal", 3: "ullVal", 4: "sllVal", 5: "siVal", 6: "usVal"}


class _Value(ctypes.Union):
    _fields_ = [("dVal", ctypes.c_double), ("siVal", ctypes.c_int), ("uiVal", ctypes.c_uint),
                ("ulVal", ctypes.c_ulong), ("ullVal", ctypes.c_ulonglong), ("sllVal", ctypes.c_longlong),
                ("usVal", ctypes.c_ushort)]


class _FieldValue(ctypes.Structure):
    _fields_ = [("fieldId", ctypes.c_uint), ("scopeId", ctypes.c_uint), ("timestamp", ctypes.c_longlong),
                ("latencyUsec", ctypes.c_longlong), ("valueType", ctypes.c_int), ("nvmlReturn", ctypes.c_int),
                ("value", _Value)]


class NVML:
    def __init__(self):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        self._check(self.lib.nvmlInit_v2())

    def _check(self, ret):
        if ret != NVML_SUCCESS:
            self.lib.nvmlErrorString.restype = ctypes.c_char_p
            raise RuntimeError("NVML error %d: %s" % (ret, self.lib.nvmlErrorString(ret).decode()))

    def handle_by_pci(self, bus_id):
        h = ctypes.c_void_p()
        self._check(self.lib.nvmlDeviceGetHandleByPciBusId_v2(bus_id.encode(), ctypes.byref(h)))
        return h

    def handle_by_index(self, i):
        h = ctypes.c_void_p()
        self._check(self.lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(i), ctypes.byref(h)))
        return h

    def uuid(self, h):
        buf = ctypes.create_string_buffer(96)
        self._check(self.lib.nvmlDeviceGetUUID(h, buf, 96))
        return buf.value.decode()

    def fields(self, h, items):
        """items: list of (name, field_id, scope_id); returns {name: value or None}."""
        arr = (_FieldValue * len(items))()
        for i, (_n, fid, scope) in enumerate(items):
            arr[i].fieldId = fid
            arr[i].scopeId = scope
        self._check(self.lib.nvmlDeviceGetFieldValues(h, len(items), arr))
        out = {}
        for i, (name, _f, _s) in enumerate(items):
            v = arr[i]
            out[name] = getattr(v.value, VALUE_TYPES.get(v.valueType, "ullVal")) if v.nvmlReturn == NVML_SUCCESS else None
        out["_ts_us"] = arr[0].timestamp
        return out

    def clock(self, h, kind=1):   # NVML_CLOCK_GRAPHICS=0, SM=1, MEM=2
        c = ctypes.c_uint()
        return c.value if self.lib.nvmlDeviceGetClockInfo(h, kind, ctypes.byref(c)) == NVML_SUCCESS else None

    def temperature(self, h):     # NVML_TEMPERATURE_GPU = 0
        t = ctypes.c_uint()
        return t.value if self.lib.nvmlDeviceGetTemperature(h, 0, ctypes.byref(t)) == NVML_SUCCESS else None

    def event_reasons(self, h):
        r = ctypes.c_ulonglong()
        return r.value if self.lib.nvmlDeviceGetCurrentClocksEventReasons(h, ctypes.byref(r)) == NVML_SUCCESS else None

    def mem_temperature(self, h):
        # NVML_FI_DEV_MEMORY_TEMP = 82
        return self.fields(h, [("t_mem", 82, 0)])["t_mem"]


SAMPLE_ITEMS = [("energy_mj", FI["energy"], 0), ("p_inst_mw", FI["p_inst"], 0), ("p_avg_mw", FI["p_avg"], 0),
                ("pmem_inst_mw", FI["p_inst"], 2), ("pmem_avg_mw", FI["p_avg"], 2), ("cap_ns", FI["cap_ns"], 0),
                ("sync_freq", FI["sync_freq"], 0), ("sync_af", FI["sync_af"], 0), ("t_mem_c", 82, 0)]


class Sampler(threading.Thread):
    """Samples NVML every `period_s` into self.rows (dicts with host time 't')."""

    def __init__(self, nvml, handle, period_s=0.01):
        super().__init__(daemon=True)
        self.nvml, self.h, self.period = nvml, handle, period_s
        self.rows, self._halt = [], threading.Event()

    def sample(self):
        row = self.nvml.fields(self.h, SAMPLE_ITEMS)
        row["t"] = time.time()
        row["sm_mhz"] = self.nvml.clock(self.h, 1)
        row["t_gpu_c"] = self.nvml.temperature(self.h)
        row["reasons"] = self.nvml.event_reasons(self.h)
        return row

    def run(self):
        while not self._halt.is_set():
            self.rows.append(self.sample())
            time.sleep(self.period)

    def stop(self):
        self._halt.set()
        self.join()
        return self.rows


if __name__ == "__main__":
    import json, sys
    n = NVML()
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    h = n.handle_by_index(idx)
    print("uuid", n.uuid(h))
    print(json.dumps(Sampler(n, h).sample(), indent=1))
    print(json.dumps(n.fields(h, [("limit_mw", 190, 0), ("min_limit", 187, 0), ("max_limit", 188, 0),
                                  ("hwtherm_ns", 270, 0), ("swtherm_ns", 269, 0), ("brake_ns", 271, 0),
                                  ("p_inst_module", 186, 1), ("slowdown_tlimit", 194, 0), ("gpu_max_tlimit", 196, 0)])))
