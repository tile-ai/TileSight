"""Explicit file/symbol/PrimFunc entry resolution.

This module deliberately stops at a concrete semantic ``PrimFunc``.  It does
not compile CUDA, select a GPU model, or choose a cost oracle.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
import inspect
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, Iterator

from tilesight_for_tilelang.contracts import byte_digest, content_digest
from tilesight_for_tilelang.model.frontend.ir import structural_hash
from tilesight_for_tilelang.contracts.core import Diagnostic, EntryArtifact, KernelEntry


class EntryResolutionError(ValueError):
    """A user-correctable entry error with one stable diagnostic code."""

    def __init__(self, diagnostic: Diagnostic) -> None:
        super().__init__(diagnostic.message)
        self.diagnostic = diagnostic


@dataclass(frozen=True)
class ResolvedPrimFunc:
    """Runtime resolution result; only ``artifact`` belongs in reports."""

    prim_func: Any
    artifact: EntryArtifact
    entry: KernelEntry
    builder: Any = None
    ir_module: Any = None


def _entry_boundary(code: str) -> str:
    if code.startswith("ENTRY_IMPORT") or code in {
        "ENTRY_FILE_NOT_FOUND",
        "ENTRY_MODULE_LOAD_UNSUPPORTED",
    }:
        return "tilelang.import"
    if code.startswith("ENTRY_FACTORY") or code in {
        "ENTRY_ARGUMENT_MISSING",
        "ENTRY_SYMBOL_NOT_CALLABLE",
        "ENTRY_FACTORY_ARGS_UNUSED",
    }:
        return "tilelang.factory"
    if code.startswith("ENTRY_GET_TIR") or code in {
        "ENTRY_SPECIALIZATION_UNUSED",
        "ENTRY_TIR_UNAVAILABLE",
    }:
        return "tilelang.get_tir"
    if "PRIMFUNC" in code or code == "ENTRY_NOT_TIR":
        return "tilelang.select_primfunc"
    return "adapter.entry.resolve"


def _error(code: str, message: str, *, path: str | None = None, suggestion: str | None = None) -> EntryResolutionError:
    return EntryResolutionError(
        Diagnostic(
            code=code,
            severity="error",
            message=message,
            source_path=path,
            category="user",
            stage="entry",
            suggestion=suggestion,
            boundary=_entry_boundary(code),
        )
    )


def _is_primfunc(value: Any) -> bool:
    return type(value).__name__ == "PrimFunc"


def _is_ir_module(value: Any) -> bool:
    return hasattr(value, "functions") and not _is_primfunc(value)


@contextmanager
def _temporary_sys_path(path: Path | None) -> Iterator[None]:
    if path is None:
        yield
        return
    text = str(path)
    sys.path.insert(0, text)
    try:
        yield
    finally:
        try:
            sys.path.remove(text)
        except ValueError:
            pass


def _load_module(path: Path, source_root: Path | None) -> tuple[ModuleType, str, str]:
    if not path.is_file():
        raise _error("ENTRY_FILE_NOT_FOUND", f"kernel file does not exist: {path}", path=str(path))
    source = path.read_bytes()
    source_hash = byte_digest(source)
    leaf_name = f"_tilesight_entry_{content_digest([str(path), source_hash])[:20]}"
    package_name = ""
    if source_root is not None:
        try:
            relative_parent = path.parent.relative_to(source_root)
            package_name = ".".join(relative_parent.parts)
        except ValueError:
            pass
    module_name = f"{package_name}.{leaf_name}" if package_name else leaf_name
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing, module_name, source_hash
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise _error("ENTRY_MODULE_LOAD_UNSUPPORTED", f"cannot create an import spec for {path}", path=str(path))
    module = importlib.util.module_from_spec(spec)
    # Match normal import semantics.  TileLang decorators may retain Python or
    # FFI objects owned by the module; leaving it unregistered lets those
    # objects be finalized in an unsafe order at interpreter shutdown.
    sys.modules[module_name] = module
    try:
        with _temporary_sys_path(source_root or path.parent):
            spec.loader.exec_module(module)
    except KeyboardInterrupt:
        raise
    except SystemExit as exc:
        sys.modules.pop(module_name, None)
        raise _error(
            "ENTRY_IMPORT_SYSTEM_EXIT",
            f"importing {path} raised SystemExit({exc.code!r})",
            path=str(path),
            suggestion="move command-line execution under `if __name__ == '__main__'`",
        ) from exc
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise _error(
            "ENTRY_IMPORT_FAILED",
            f"importing {path} failed: {type(exc).__name__}: {exc}",
            path=str(path),
        ) from exc
    return module, module_name, source_hash


def _resolve_symbol(module: ModuleType, dotted_name: str, path: Path) -> Any:
    value: Any = module
    for component in dotted_name.split("."):
        if not component or not hasattr(value, component):
            raise _error(
                "ENTRY_SYMBOL_NOT_FOUND",
                f"symbol {dotted_name!r} was not found in {path}",
                path=str(path),
            )
        value = getattr(value, component)
    return value


def _invoke_factory(value: Any, args: dict[str, Any], path: Path) -> Any:
    if _is_primfunc(value) or _is_ir_module(value) or hasattr(value, "get_tir") or hasattr(value, "prim_func"):
        if args:
            raise _error(
                "ENTRY_FACTORY_ARGS_UNUSED",
                "factory_args were supplied, but the selected symbol is already a kernel/IR object",
                path=str(path),
            )
        return value
    if not callable(value):
        raise _error(
            "ENTRY_SYMBOL_NOT_CALLABLE",
            "selected symbol is neither a kernel/IR object nor a callable factory",
            path=str(path),
        )
    try:
        signature = inspect.signature(value)
        signature.bind(**args)
    except (TypeError, ValueError) as exc:
        missing = tuple(
            parameter.name
            for parameter in signature.parameters.values()
            if parameter.default is inspect.Parameter.empty
            and parameter.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            and parameter.name not in args
        ) if "signature" in locals() else ()
        code = "ENTRY_ARGUMENT_MISSING" if missing else "ENTRY_FACTORY_ARGUMENT_MISMATCH"
        raise _error(
            code,
            f"factory arguments do not match {getattr(value, '__qualname__', value)!r}: {exc}",
            path=str(path),
        ) from exc
    try:
        return value(**args)
    except KeyboardInterrupt:
        raise
    except SystemExit as exc:
        raise _error(
            "ENTRY_FACTORY_SYSTEM_EXIT",
            f"kernel factory raised SystemExit({exc.code!r})",
            path=str(path),
        ) from exc
    except Exception as exc:
        raise _error(
            "ENTRY_FACTORY_FAILED",
            f"kernel factory failed: {type(exc).__name__}: {exc}",
            path=str(path),
        ) from exc


def _materialize_tir(value: Any, specialization: dict[str, Any], path: Path) -> Any:
    if _is_primfunc(value) or _is_ir_module(value):
        if specialization:
            raise _error(
                "ENTRY_SPECIALIZATION_UNUSED",
                "specialization was supplied for an already-materialized PrimFunc/IRModule",
                path=str(path),
            )
        return value
    get_tir = getattr(value, "get_tir", None)
    if callable(get_tir):
        try:
            return get_tir(**specialization)
        except KeyboardInterrupt:
            raise
        except SystemExit as exc:
            raise _error(
                "ENTRY_GET_TIR_SYSTEM_EXIT",
                f"kernel.get_tir raised SystemExit({exc.code!r})",
                path=str(path),
            ) from exc
        except Exception as exc:
            raise _error(
                "ENTRY_GET_TIR_FAILED",
                f"kernel.get_tir failed: {type(exc).__name__}: {exc}",
                path=str(path),
            ) from exc
    prim_func = getattr(value, "prim_func", None)
    if prim_func is not None:
        if specialization:
            raise _error(
                "ENTRY_SPECIALIZATION_UNUSED",
                "specialization was supplied, but the kernel only exposes a materialized prim_func",
                path=str(path),
            )
        return prim_func
    raise _error(
        "ENTRY_TIR_UNAVAILABLE",
        "selected object exposes neither get_tir(), prim_func, PrimFunc, nor IRModule",
        path=str(path),
    )


def _global_var_name(value: Any) -> str:
    name = getattr(value, "name_hint", None)
    return str(name if name is not None else value)


def select_primfunc(value: Any, requested_name: str | None, *, path: str | None = None) -> tuple[Any, str, str]:
    """Select one PrimFunc without semantic guessing.

    A singleton IRModule may be selected implicitly for compatibility.  An
    IRModule with multiple PrimFuncs always requires ``requested_name``.
    """

    if _is_primfunc(value):
        name = str(getattr(value, "attrs", {}).get("global_symbol", "main"))
        if requested_name is not None and requested_name != name:
            raise _error(
                "ENTRY_PRIMFUNC_NOT_FOUND",
                f"requested PrimFunc {requested_name!r}, but the direct PrimFunc is named {name!r}",
                path=path,
            )
        return value, name, "direct"
    functions = getattr(value, "functions", None)
    if functions is None:
        raise _error("ENTRY_NOT_TIR", f"resolved object is not a PrimFunc or IRModule: {type(value)!r}", path=path)
    candidates = {
        _global_var_name(global_var): function
        for global_var, function in functions.items()
        if _is_primfunc(function)
    }
    if requested_name is not None:
        if requested_name not in candidates:
            raise _error(
                "ENTRY_PRIMFUNC_NOT_FOUND",
                f"PrimFunc {requested_name!r} not found; available: {sorted(candidates)}",
                path=path,
            )
        return candidates[requested_name], requested_name, "named"
    if len(candidates) == 1:
        name, function = next(iter(candidates.items()))
        return function, name, "implicit_singleton"
    if len(candidates) > 1:
        raise _error(
            "ENTRY_PRIMFUNC_NAME_REQUIRED",
            f"IRModule contains multiple PrimFuncs; choose one of {sorted(candidates)}",
            path=path,
            suggestion="pass prim_func_name explicitly",
        )
    raise _error("ENTRY_PRIMFUNC_NOT_FOUND", "IRModule contains no PrimFunc", path=path)


def resolve_kernel_entry(entry: KernelEntry) -> ResolvedPrimFunc:
    path = Path(entry.file).expanduser().resolve()
    source_root = None if entry.source_root is None else Path(entry.source_root).expanduser().resolve()
    module, module_name, source_hash = _load_module(path, source_root)
    symbol = _resolve_symbol(module, entry.function, path)
    factory_value = _invoke_factory(symbol, dict(entry.factory_args), path)
    tir_value = _materialize_tir(factory_value, dict(entry.specialization), path)
    prim_func, prim_func_name, selection = select_primfunc(
        tir_value,
        entry.prim_func_name,
        path=str(path),
    )
    script = prim_func.script()
    artifact = EntryArtifact(
        canonical_file=str(path),
        source_file_hash=source_hash,
        function_qualname=entry.function,
        factory_args_hash=content_digest(entry.factory_args),
        specialization_hash=content_digest(entry.specialization),
        prim_func_name=prim_func_name,
        prim_func_structural_hash=structural_hash(prim_func, script),
        selection=selection,
        module_name=module_name,
    )
    return ResolvedPrimFunc(prim_func=prim_func, artifact=artifact, entry=entry,
                           builder=factory_value,
                           ir_module=tir_value if _is_ir_module(tir_value) else None)
