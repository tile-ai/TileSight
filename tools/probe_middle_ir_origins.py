"""Stage A only: test origin metadata transparency, never feed a model.

Two fresh builders are lowered with the official pipeline. The candidate adds
AttrStmt markers just before LowerTileOp. Only those markers may be stripped
for structural comparison. A successful comparison is NOT a sync mapping proof.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


MARKER = "tilesight.experiment.origin"


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def file_identity(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def loaded_identity():
    # /proc records actual loaded libraries, not merely an installed source label.
    paths = set()
    maps = Path("/proc/self/maps")
    if maps.exists():
        for line in maps.read_text().splitlines():
            columns = line.split(maxsplit=5)
            if len(columns) == 6:
                path = columns[5]
                if ".so" in path and any(s in path.lower() for s in ("tilelang", "tvm")):
                    if Path(path).is_file():
                        paths.add(path)
    return [file_identity(p) for p in sorted(paths)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"schema": "middle-ir-origin-probe/v1", "status": "running",
              "model_consumption": False, "gpu_execution": False,
              "cuda_codegen": False, "stage_a_pass": False,
              "case_file": file_identity(args.case), "probe": file_identity(__file__)}
    write(args.output / "result.json", result)
    start = time.perf_counter()
    try:
        import tilelang
        from tilelang import tvm
        from tilelang.engine.lower import lower_to_host_device_ir
        from tools.tileops_cases.core import build_source

        result["environment"] = {
            "python": sys.version, "tilelang_module": file_identity(tilelang.__file__),
            "tvm_module": file_identity(tvm.__file__),
            "loaded_libraries": loaded_identity(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        case = json.loads(args.case.read_text(encoding="utf-8"))
        result["case_id"] = case["id"]
        variants = {}
        live = {}
        origins = []

        def strip(mod):
            def post(node):
                if isinstance(node, tvm.tirx.AttrStmt) and str(node.attr_key) == MARKER:
                    return node.body
                return node
            funcs = {}
            for gv, func in mod.functions.items():
                funcs[gv] = func.with_body(tvm.tirx.stmt_functor.ir_transform(
                    func.body, None, post, ["tirx.AttrStmt"])) if isinstance(func, tvm.tirx.PrimFunc) else func
            return tvm.IRModule(funcs, attrs=mod.attrs)

        for name in ("original", "marked"):
            directory = args.output / name
            directory.mkdir()
            captures = {}
            row = {"checkpoints": [], "passes": [], "status": "running"}
            variants[name] = row
            live[name] = captures
            counter = Counter()

            def capture(mod, label):
                # Retain live nodes; JSON layout restoration is not this gate.
                snapshot = tvm.IRModule(dict(mod.functions.items()), attrs=mod.attrs)
                captures[label] = snapshot
                calls = Counter()
                marker_ids = Counter()
                def visit(node):
                    if isinstance(node, tvm.tirx.Call):
                        calls[str(getattr(node.op, "name", node.op))] += 1
                    if isinstance(node, tvm.tirx.AttrStmt) and str(node.attr_key) == MARKER:
                        marker_ids[str(node.value.value)] += 1
                for func in snapshot.functions.values():
                    if isinstance(func, tvm.tirx.PrimFunc):
                        tvm.tirx.stmt_functor.post_order_visit(func.body, visit)
                (directory / (label + ".tir")).write_text(snapshot.script(), encoding="utf-8")
                row["checkpoints"].append({"name": label, "calls": dict(calls),
                                           "markers": dict(marker_ids)})

            def add_origins(mod):
                for gv, func in list(mod.functions.items()):
                    if not isinstance(func, tvm.tirx.PrimFunc):
                        continue
                    def post(node):
                        if isinstance(node, (tvm.tirx.Evaluate, tvm.tirx.BufferStore,
                                             tvm.tirx.For, tvm.tirx.IfThenElse)):
                            key = f"origin:{len(origins):06d}"
                            origins.append({"id": key, "kind": type(node).__name__,
                                            "function": str(gv.name_hint)})
                            return tvm.tirx.AttrStmt(tvm.tirx.StringImm(key), MARKER,
                                                    tvm.tirx.StringImm(key), node)
                        return node
                    body = tvm.tirx.stmt_functor.ir_transform(func.body, None, post)
                    mod.update_func(gv, func.with_body(body))

            @tvm.ir.instrument.pass_instrument
            class Capture:
                def run_before_pass(self, mod, info):
                    row["passes"].append(str(info.name))
                    short = info.name.split(".")[-1]
                    if short in {"LowerTileOp", "ThreadSync"}:
                        counter[short] += 1
                        capture(mod, f"before-{short}-{counter[short]}")
                        if short == "LowerTileOp" and name == "marked":
                            add_origins(mod)
                            capture(mod, "origin-insertion")

                def run_after_pass(self, mod, info):
                    short = info.name.split(".")[-1]
                    if short in {"LowerTileOp", "ThreadSync"}:
                        capture(mod, f"after-{short}-{counter[short]}")

            variant_start = time.perf_counter()
            try:
                jit, prim = build_source(case)
                capture(tvm.IRModule({"main": prim}), "source")
                config = dict(getattr(jit, "pass_configs", None) or {})
                flags = getattr(jit, "compile_flags", None)
                if flags:
                    config["tl.device_compile_flags"] = flags
                row["requested_config"] = config
                target = tvm.target.Target({"kind": "cuda", "arch": case["target"]["architecture"]})
                row["target"] = str(target)
                with tvm.transform.PassContext(opt_level=3, config=config, instruments=[Capture()]) as context, target:
                    row["effective_config"] = {str(k): str(v) for k, v in context.config.items()}
                    host, device, _, actual_target, host_target = lower_to_host_device_ir(prim, target=target)
                row["actual_target"] = str(actual_target)
                row["host_target"] = str(host_target)
                capture(host, "host")
                capture(device, "device")
                row["status"] = "complete"
            except Exception as exc:
                row.update(status="error", error_type=type(exc).__name__, error=str(exc),
                           traceback=traceback.format_exc())
            row["seconds"] = time.perf_counter() - variant_start
            write(directory / "result.json", row)

        result["variants"] = variants
        write(args.output / "origins.json", origins)
        labels = tuple(live["original"])
        equality = {}
        mismatches = {}
        for label in labels:
            if label in live["marked"]:
                equality[label] = bool(tvm.ir.structural_equal(
                    live["original"][label], strip(live["marked"][label]), map_free_vars=True))
                if not equality[label]:
                    try:
                        tvm.ir.assert_structural_equal(
                            live["original"][label], strip(live["marked"][label]), map_free_vars=True)
                    except Exception as exc:
                        mismatches[label] = str(exc)
        result["structural_equal_after_stripping_only_own_markers"] = equality
        result["structural_mismatches"] = mismatches
        result["source_and_config_equal"] = (
            equality.get("source") is True and
            variants["original"].get("effective_config") == variants["marked"].get("effective_config")
        )
        final_markers = next((c["markers"] for c in variants["marked"]["checkpoints"]
                              if c["name"] == "device"), {})
        result["origin_count"] = len(origins)
        result["final_origin_count"] = len(final_markers)
        result["lost_origins"] = sorted({o["id"] for o in origins} - set(final_markers))
        if any(v["status"] != "complete" for v in variants.values()):
            result["status"] = "lowering_error"
        elif not result["source_and_config_equal"]:
            result["status"] = "input_mismatch"
        elif not equality.get("before-LowerTileOp-1"):
            result["status"] = "pre_insertion_comparison_unresolved"
        elif not all(equality.get(label) is True for label in labels):
            result["status"] = "marker_changes_ir"
        elif not final_markers:
            result["status"] = "markers_not_retained"
        else:
            result["status"] = "transparent_candidate_mapping_not_yet_proved"
        # Even transparent metadata does not yet establish sync boundary mapping.
    except Exception as exc:
        result.update(status="probe_error", error_type=type(exc).__name__, error=str(exc),
                      traceback=traceback.format_exc())
    result["seconds"] = time.perf_counter() - start
    write(args.output / "result.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in {"variants", "environment"}}, indent=2))
    return 0 if result["status"] == "transparent_candidate_mapping_not_yet_proved" else 1


if __name__ == "__main__":
    raise SystemExit(main())
