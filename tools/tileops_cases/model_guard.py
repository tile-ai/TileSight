"""Scoped accidental-compilation guard for model workers, not a Python sandbox.

Install before importing a case. IR elaboration and host/device IR lowering are
allowed; JIT execution (including cache hits), backend codegen and CUDA compiler
process launches are not. No kernel or product model implementation is changed.
"""
from __future__ import annotations

import importlib
import os
import shlex
import subprocess
import sys
from contextlib import ExitStack
from unittest.mock import patch


class ModelOnlyCompileForbidden(RuntimeError):
    code = 'MODEL_ONLY_COMPILE_FORBIDDEN'

    def __init__(self, entry):
        self.entry = entry
        super().__init__(f'{self.code}: {entry}')

    def payload(self):
        return {'code': self.code, 'entry': self.entry, 'message': str(self),
                'model_artifacts_adopted': False}


def _compiler_token(command):
    """Recognize direct/launcher/shell compiler tokens, not arbitrary substrings."""
    if isinstance(command, (str, bytes, os.PathLike)):
        text = os.fsdecode(command)
        try:
            tokens = shlex.split(text, posix=os.name != 'nt')
        except ValueError:
            tokens = [text]
    else:
        tokens = command or ()
    for token in tokens:
        text = os.fsdecode(token).strip('"\'')
        # Shell -c command strings are a single argument in argv form.
        if any(char in text for char in (' ', ';', '|', '&')):
            lexer = shlex.shlex(text, posix=True, punctuation_chars=';&|()')
            lexer.whitespace_split = True
            try:
                nested = list(lexer)
            except ValueError:
                nested = []
            if len(nested) > 1:
                found = _compiler_token(nested)
                if found:
                    return found
        name = text.replace('\\', '/').rsplit('/', 1)[-1].lower()
        if name in ('nvcc', 'nvcc.exe', 'ptxas', 'ptxas.exe'):
            return name
    return None


class ModelOnlyGuard:
    """Single-worker, process-global patches restored on every exit.

    The first violation is sticky, even if source/provider code catches it.
    This guards the audited TileLang Python entry points and subprocess paths;
    it is not isolation against hostile native code, retained FFI handles, or
    arbitrary programs spawning their own children.
    """

    def __init__(self):
        self.violation = None
        self._stack = ExitStack()

    def deny(self, entry):
        if self.violation is None:
            self.violation = ModelOnlyCompileForbidden(entry)
        raise self.violation

    def _block(self, owner, name, entry):
        if not hasattr(owner, name):
            return
        def forbidden(*args, **kwargs):
            self.deny(entry)
        self._stack.enter_context(patch.object(owner, name, forbidden))

    def _install_process_guard(self):
        original = subprocess.Popen.__init__
        def init(process, args, *positional, **kwargs):
            compiler = _compiler_token(args) or _compiler_token(kwargs.get('executable'))
            if compiler:
                self.deny('subprocess.Popen:' + compiler)
            return original(process, args, *positional, **kwargs)
        self._stack.enter_context(patch.object(subprocess.Popen, '__init__', init))
        original_system = os.system
        def system(command):
            compiler = _compiler_token(command)
            if compiler:
                self.deny('os.system:' + compiler)
            return original_system(command)
        self._stack.enter_context(patch.object(os, 'system', system))

    def _install_compiler_guard(self):
        # Import the compiler before source modules so source imports cannot
        # acquire unguarded aliases. Process protection is already active.
        jit = importlib.import_module('tilelang.jit')
        kernel = importlib.import_module('tilelang.jit.kernel')
        lowering = importlib.import_module('tilelang.engine.lower')
        nvcc = importlib.import_module('tilelang.contrib.nvcc')
        torch_cuda = importlib.import_module('torch.cuda')
        for cls, names in ((jit.JITImpl, ('__call__', 'compile', 'par_compile')),
                           (kernel.JITKernel, ('__call__', '__init__',
                                               '_compile_and_create_adapter',
                                               '_create_adapter_from_database'))):
            for name in names:
                self._block(cls, name, f'{cls.__module__}.{cls.__name__}.{name}')
        self._block(torch_cuda, '_lazy_init', 'torch.cuda._lazy_init')
        self._block(torch_cuda, 'init', 'torch.cuda.init')
        functions = [(jit, name) for name in ('compile', 'par_compile')]
        functions += [(lowering, name) for name in
                      ('lower', 'host_codegen', 'device_codegen', 'device_codegen_without_compile',
                       'tilelang_callback_cuda_compile', 'tilelang_callback_hip_compile')]
        functions += [(nvcc, 'compile_cuda')]
        # Re-exports inside tilelang (e.g. tilelang.lower, kernel.lower) already
        # hold references to the same functions; patch these aliases as well.
        for owner, name in functions:
            original = getattr(owner, name, None)
            if original is None:
                continue
            entry = f'{owner.__name__}.{name}'
            aliases = [(module, key) for module_name, module in list(sys.modules.items())
                       if module is not None and
                       (module_name == 'tilelang' or module_name.startswith('tilelang.'))
                       for key, value in list(vars(module).items()) if value is original]
            for module, key in aliases:
                self._block(module, key, entry)
        # Backend registry calls can otherwise reach FFI codegen without lower.
        try:
            backend = importlib.import_module('tilelang.backend.device_codegen')
        except ModuleNotFoundError as error:
            if error.name not in ('tilelang.backend', 'tilelang.backend.device_codegen'):
                raise
        else:
            self._block(backend.DeviceCodegen, 'lower', 'tilelang.backend.DeviceCodegen.lower')

    def __enter__(self):
        try:
            self._install_process_guard()
            self._install_compiler_guard()
        except BaseException:
            self._stack.close()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stack.close()
        if self.violation is not None:
            if exc is self.violation:
                return False
            raise self.violation from exc
        return False
