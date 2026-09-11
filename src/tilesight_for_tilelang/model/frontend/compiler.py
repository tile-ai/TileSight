"""TileLang compilation and an analysis-source cache.

The cache stores generated device source, not a live runtime module.  A cache
hit is therefore sufficient for static analysis while remaining portable and
JSON serializable.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from tilesight_for_tilelang.model.provenance import git_source_commit
from tilesight_for_tilelang.contracts import (
    byte_digest,
    content_digest,
    normalize_compile_options,
    normalize_target_arch,
    text_digest,
)
from tilesight_for_tilelang.contracts.errors import (
    ARTIFACT_INVALID,
    ArtifactValidationError,
    diagnostic_from_exception,
    is_confirmed_resource_exhaustion,
)
from tilesight_for_tilelang.model.frontend.ir import structural_hash
from tilesight_for_tilelang.contracts.core import CompilationArtifact, CompilationCacheKey, Diagnostic
from tilesight_for_tilelang.serialization import to_jsonable


@dataclass(frozen=True)
class CompilationResult:
    artifact: CompilationArtifact | None
    runtime_kernel: Any = None
    diagnostics: tuple[Diagnostic, ...] = ()


def _cuda_tool_candidates(name: str) -> tuple[str, ...]:
    candidates: list[str | None] = []
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidates.append(str(Path(cuda_home) / "bin" / name))
    candidates.append(str(Path("/usr/local/cuda/bin") / name))
    candidates.extend((str(Path(sys.executable).resolve().parent / name), shutil.which(name)))
    result = []
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and candidate not in result:
            result.append(candidate)
    return tuple(result)


def _find_cuda_tool(name: str) -> str | None:
    return next(iter(_cuda_tool_candidates(name)), None)


def _cuda_toolkit_version() -> str | None:
    nvcc = _find_cuda_tool("nvcc")
    if nvcc is None:
        return None
    try:
        completed = subprocess.run(
            [nvcc, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"release\s+([0-9.]+)", completed.stdout + completed.stderr)
    return None if match is None else match.group(1)


def _compiler_identity(tilelang: Any) -> tuple[str, str | None, str]:
    try:
        import tvm
        tvm_version = str(getattr(tvm, "__version__", "unknown"))
    except Exception:
        tvm_version = "unknown"
    commit = git_source_commit(getattr(tilelang, "__file__", None))
    return str(getattr(tilelang, "__version__", "unknown")), commit, tvm_version


def _host_dynamic_smem(host_source: str, parameter_count: int) -> int | None:
    """Read the final literal launch argument from TVM's packed host call."""

    call_pattern = re.compile(
        r"TVMFFIFunctionCall\([^;]+?,\s*\(TVMFFIAny\*\)\s*stack_ffi_any,\s*(\d+),",
        re.DOTALL,
    )
    assignment = re.compile(
        r"stack_ffi_any\)\[(\d+)\]\.v_int64\)\s*=\s*"
        r"\(\(int64_t\)\s*(\d+)\s*\)\s*;"
    )
    for call in reversed(tuple(call_pattern.finditer(host_source))):
        argument_count = int(call.group(1))
        # CUDA packed launch adds grid/block/dynamic-smem arguments after
        # user parameters.  Tensor-map helper calls use a larger unrelated ABI.
        if argument_count not in (parameter_count + 5, parameter_count + 6, parameter_count + 7):
            continue
        window = host_source[max(0, call.start() - 8000) : call.start()]
        values = {
            int(index): int(value)
            for index, value in assignment.findall(window)
        }
        if argument_count - 1 in values:
            return values[argument_count - 1]
    return None


def _ptxas_resource_attributes(log: str) -> dict[str, Any]:
    attributes: dict[str, Any] = {}
    patterns = {
        "n_regs": r"Used\s+(\d+)\s+registers",
        "barriers": r"used\s+(\d+)\s+barriers",
        "static_smem_bytes": r"(\d+)\s+bytes\s+smem",
        "spill_store_bytes": r"(\d+)\s+bytes\s+spill stores",
        "spill_load_bytes": r"(\d+)\s+bytes\s+spill loads",
    }
    for name, pattern in patterns.items():
        match = re.search(pattern, log, re.IGNORECASE)
        if match is not None:
            attributes[name] = int(match.group(1))
    return attributes


def _cuobjdump_resource_attributes(log: str) -> dict[str, Any]:
    """Read exact per-function resources from one single-kernel cubin.

    ``ptxas -v`` may report TileLang's statically sized dynamic-shared backing
    store as ``smem``. CUDA launch metadata still treats that storage as
    dynamic shared memory. ``cuobjdump --dump-resource-usage`` exposes the
    cubin's actual static ``SHARED`` allocation, so it is the authoritative
    source for the static/dynamic split used by occupancy modeling.
    """

    functions = tuple(
        re.finditer(
            r"Function\s+(?P<name>[^:\r\n]+):\s*\r?\n"
            r"\s*REG:(?P<registers>\d+).*?"
            r"\bSHARED:(?P<shared>\d+)\b",
            log,
            re.IGNORECASE,
        )
    )
    if len(functions) != 1:
        return {}
    function = functions[0]
    return {
        "n_regs": int(function.group("registers")),
        "static_smem_bytes": int(function.group("shared")),
        "resource_function_name": function.group("name").strip(),
        "resource_metadata_source": "cuobjdump_dump_resource_usage",
    }


class CompilationCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()

    @staticmethod
    def key_digest(key: CompilationCacheKey) -> str:
        return content_digest(asdict(key))

    def _directory(self, key: CompilationCacheKey) -> Path:
        return self.root / self.key_digest(key)

    def load(self, key: CompilationCacheKey) -> CompilationResult:
        directory = self._directory(key)
        metadata_path = directory / "metadata.json"
        source_path = directory / "device_source.cu"
        if not metadata_path.is_file() or not source_path.is_file():
            return CompilationResult(
                None,
                diagnostics=(
                    Diagnostic(
                        "COMPILATION_CACHE_MISS",
                        "info",
                        "no matching generated-source cache entry",
                        category="environment",
                        stage="compilation",
                        boundary="adapter.compilation_cache.load",
                    ),
                ),
            )
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            if payload["key_digest"] != self.key_digest(key):
                raise ValueError("cache-key digest mismatch")
            source = source_path.read_text(encoding="utf-8")
            artifact_payload = payload["artifact"]
            if text_digest(source) != artifact_payload["source_hash"]:
                raise ValueError("generated-source digest mismatch")
            if artifact_payload.get("binary_storage") == "external":
                binary_path = Path(artifact_payload["binary_path"])
                if not binary_path.is_file():
                    raise ValueError("persistent binary is missing")
                if byte_digest(binary_path.read_bytes()) != artifact_payload.get("binary_hash"):
                    raise ValueError("persistent-binary digest mismatch")
            artifact_payload["generated_device_source"] = source
            artifact_payload["cache_hit"] = True
            artifact = CompilationArtifact(**artifact_payload)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return CompilationResult(
                None,
                diagnostics=(
                    Diagnostic(
                        "COMPILATION_CACHE_CORRUPT",
                        "warning",
                        f"cache entry was rejected: {exc}",
                        category="environment",
                        stage="compilation",
                        boundary="adapter.compilation_cache.load",
                    ),
                ),
            )
        return CompilationResult(
            artifact,
            diagnostics=(
                Diagnostic(
                    "COMPILATION_CACHE_HIT",
                    "info",
                    "reused a verified generated-source cache entry",
                    category="environment",
                    stage="compilation",
                    boundary="adapter.compilation_cache.load",
                ),
            ),
        )

    def store(self, key: CompilationCacheKey, artifact: CompilationArtifact) -> None:
        if artifact.generated_device_source is None or artifact.source_hash is None:
            raise ValueError("generated source is required for the analysis cache")
        directory = self._directory(key)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "device_source.cu").write_text(
            artifact.generated_device_source,
            encoding="utf-8",
        )
        metadata_artifact = to_jsonable(
            replace(artifact, generated_device_source=None, cache_hit=False)
        )
        payload = {
            "schema_version": key.artifact_schema_version,
            "key_digest": self.key_digest(key),
            "artifact": metadata_artifact,
        }
        (directory / "metadata.json").write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2),
            encoding="utf-8",
        )


class TileLangCompiler:
    def __init__(self, *, cache_dir: str | Path | None = None) -> None:
        self.cache = None if cache_dir is None else CompilationCache(cache_dir)

    def compile(
        self,
        prim_func: Any,
        *,
        target_arch: str,
        target_kind: str = "cuda",
        compile_options: Mapping[str, Any] | None = None,
        artifact_dir: str | Path | None = None,
    ) -> CompilationResult:
        import tilelang

        options = dict(compile_options or {})
        target_kind = target_kind.strip().lower()
        target_arch = normalize_target_arch(target_arch)
        tilelang_version, tilelang_commit, tvm_version = _compiler_identity(tilelang)
        cuda_version = _cuda_toolkit_version()
        script = prim_func.script()
        key = CompilationCacheKey(
            prim_func_structural_hash=structural_hash(prim_func, script),
            target_kind=target_kind,
            target_arch=target_arch,
            tilelang_version=tilelang_version,
            tilelang_commit=tilelang_commit,
            tvm_version=tvm_version,
            cuda_toolkit_version=cuda_version,
            normalized_compile_options=normalize_compile_options(options),
        )
        cache_digest = CompilationCache.key_digest(key)
        cache_diagnostics: tuple[Diagnostic, ...] = ()
        if self.cache is not None:
            cached = self.cache.load(key)
            cache_diagnostics = cached.diagnostics
            if cached.artifact is not None:
                if artifact_dir is None or cached.artifact.binary_storage == "external":
                    return cached
                cache_diagnostics = (
                    *cache_diagnostics,
                    Diagnostic(
                        "COMPILATION_CACHE_ARTIFACT_MISS",
                        "info",
                        "cached source has no persistent binary; recompiling to materialize artifact_dir",
                        category="environment",
                        stage="compilation",
                        boundary="adapter.compilation_cache.load",
                    ),
                )
        try:
            compiled = tilelang.compile(
                prim_func,
                target={"kind": target_kind, "arch": target_arch},
                **options,
            )
            source = str(compiled.get_kernel_source(kernel_only=False))
            if not source.strip():
                raise ArtifactValidationError(
                    "TileLang compilation returned empty device source",
                    boundary="tilelang.compile",
                )
            source_hash = text_digest(source)
            attributes = {
                key: value
                for key, value in {
                    "n_regs": getattr(compiled, "n_regs", None),
                    "n_spills": getattr(compiled, "n_spills", None),
                    "n_max_threads": getattr(compiled, "n_max_threads", None),
                }.items()
                if value is not None
            }
            try:
                host_source = str(compiled.get_host_source())
            except Exception:
                host_source = ""
            dynamic_smem = _host_dynamic_smem(host_source, len(getattr(compiled, "params", ())))
            if dynamic_smem is not None:
                attributes["dynamic_smem_bytes"] = dynamic_smem
            binary_hash = None
            binary_path = None
            binary = None
            binary_suffix = ".so"
            binary_format = None
            binary_provenance = None
            compile_log = None
            with tempfile.TemporaryDirectory() as directory:
                temporary = Path(directory)
                ptx_path = temporary / "kernel.ptx"
                cubin_path = temporary / "kernel.cubin"
                export_ptx = getattr(compiled, "export_ptx", None)
                if callable(export_ptx):
                    export_ptx(str(ptx_path))
                if ptx_path.is_file():
                    logs = []
                    for ptxas_path in _cuda_tool_candidates("ptxas"):
                        try:
                            ptxas = subprocess.run(
                                [ptxas_path, f"-arch={target_arch}", "-v", str(ptx_path), "-o", str(cubin_path)],
                                check=False,
                                capture_output=True,
                                text=True,
                                timeout=60,
                            )
                        except (OSError, subprocess.SubprocessError) as exc:
                            logs.append(f"[{ptxas_path}] {type(exc).__name__}: {exc}")
                            continue
                        attempt_log = ptxas.stdout + ptxas.stderr
                        logs.append(f"[{ptxas_path}]\n{attempt_log}")
                        if ptxas.returncode == 0 and cubin_path.is_file():
                            binary = cubin_path.read_bytes()
                            binary_suffix = ".cubin"
                            binary_format = "cubin"
                            binary_provenance = "ptxas_from_exported_ptx"
                            attributes.update(_ptxas_resource_attributes(attempt_log))
                            for cuobjdump_path in _cuda_tool_candidates("cuobjdump"):
                                try:
                                    cuobjdump = subprocess.run(
                                        [
                                            cuobjdump_path,
                                            "--dump-resource-usage",
                                            str(cubin_path),
                                        ],
                                        check=False,
                                        capture_output=True,
                                        text=True,
                                        timeout=30,
                                    )
                                except (OSError, subprocess.SubprocessError):
                                    continue
                                if cuobjdump.returncode != 0:
                                    continue
                                exact_resources = _cuobjdump_resource_attributes(
                                    cuobjdump.stdout + cuobjdump.stderr
                                )
                                if exact_resources:
                                    attributes.update(exact_resources)
                                    break
                            break
                    compile_log = "\n".join(logs) if logs else "ptxas was not found"
                if binary is None:
                    temporary_binary = temporary / "kernel.so"
                    try:
                        compiled.export_library(str(temporary_binary))
                    except Exception:
                        pass
                    if temporary_binary.is_file():
                        binary = temporary_binary.read_bytes()
                        binary_format = "shared_library"
                        binary_provenance = "tilelang_export_library"
            if binary is not None:
                binary_hash = byte_digest(binary)
            if artifact_dir is not None:
                persistent = Path(artifact_dir).expanduser().resolve()
                persistent.mkdir(parents=True, exist_ok=True)
                source_path = persistent / f"{source_hash}.cu"
                if not source_path.exists():
                    source_path.write_text(source, encoding="utf-8")
                if binary is not None:
                    final_binary = persistent / f"{binary_hash}{binary_suffix}"
                    if not final_binary.exists():
                        final_binary.write_bytes(binary)
                    binary_path = str(final_binary)
            artifact = CompilationArtifact(
                target_kind=target_kind,
                target_arch=target_arch,
                generated_device_source=source,
                source_hash=source_hash,
                binary_hash=binary_hash,
                binary_storage="external" if binary_path is not None else "none",
                binary_path=binary_path,
                binary_format=binary_format,
                binary_provenance=binary_provenance,
                function_attributes=attributes or None,
                compile_log=compile_log,
                tilelang_version=tilelang_version,
                tilelang_commit=tilelang_commit,
                tvm_version=tvm_version,
                cuda_toolkit_version=cuda_version,
                cache_key_digest=cache_digest,
                cache_hit=False,
            )
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            artifact_invalid = isinstance(exc, ArtifactValidationError)
            environment_failure = isinstance(exc, (ImportError, FileNotFoundError))
            diagnostic = diagnostic_from_exception(
                exc,
                code=(
                    ARTIFACT_INVALID
                    if artifact_invalid
                    else "COMPILATION_ENVIRONMENT_UNAVAILABLE"
                    if environment_failure
                    else "COMPILATION_FAILED"
                ),
                boundary=getattr(exc, "boundary", "tilelang.compile"),
                severity="error",
                message=(
                    "TileLang compilation returned an invalid artifact"
                    if artifact_invalid
                    else "TileLang compilation could not access a required environment component"
                    if environment_failure
                    else "TileLang compilation failed"
                ),
                category=(
                    "environment"
                    if environment_failure or is_confirmed_resource_exhaustion(exc)
                    else "compilation"
                ),
                stage="compilation",
            )
            return CompilationResult(None, diagnostics=(*cache_diagnostics, diagnostic))
        if self.cache is not None:
            try:
                self.cache.store(key, artifact)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                cache_diagnostics = (
                    *cache_diagnostics,
                    diagnostic_from_exception(
                        exc,
                        code="COMPILATION_CACHE_STORE_FAILED",
                        boundary="adapter.compilation_cache.store",
                        severity="warning",
                        message="compiled artifact is valid, but its analysis cache could not be stored",
                        category="environment",
                        stage="compilation",
                    ),
                )
        return CompilationResult(artifact, runtime_kernel=compiled, diagnostics=cache_diagnostics)
