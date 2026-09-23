"""Prepare NCU execution without changing the selected IR analysis path."""

from dataclasses import asdict, dataclass

from tilesight_for_tilelang.contracts import canonical_json


@dataclass(frozen=True)
class RuntimePreparation:
    model: object
    capture: object
    execution: object

    def verify(self):
        from tilesight_for_tilelang.model.preparation import validate_prepared_source
        from tilesight_for_tilelang.model.frontend.device_execution import bind_device_execution
        validate_prepared_source(self.model)
        self.capture.verify()
        if self.model.source_snapshot is not None:
            self.model.source_snapshot.verify()
            original = self.model.source_snapshot.source_prim_func
        else:
            if self.capture is not self.model.capture:
                raise ValueError('middle runtime capture differs from selected preparation')
            original = self.model.capture.source_prim_func
        if str(original.script()) != str(self.capture.source_prim_func.script()):
            raise ValueError('runtime compiler input differs from selected model source')
        expected = bind_device_execution(self.capture, self.model.source_dag,
                                         self.model.parameters, self.model.buffer_shapes)
        if expected != self.execution:
            raise ValueError('runtime execution facts differ from verified capture')

    def manifest(self, *, official_revision, architecture):
        from tilesight_for_tilelang.model.preparation import _prepared_manifest_with_execution
        self.verify()
        return _prepared_manifest_with_execution(self.model, self.execution,
            official_revision=official_revision, architecture=architecture)

    def compiler_input(self):
        """Fresh builder IR, not the read-only serialized capture snapshot.

        TileLang layout objects lose compiler identity on JSON round-trip and
        lowering may mutate a native input. Resolve again for each compilation,
        while checking it against the source whose manifest we attest.
        """
        self.verify()
        resolved = _resolve_native_source(self.model)
        if str(resolved.prim_func.script()) != str(self.capture.source_prim_func.script()):
            raise ValueError('runtime compiler input differs from captured source')
        return resolved.prim_func


def _resolve_native_source(prepared):
    from tilesight_for_tilelang.contracts.core import KernelEntry
    from tilesight_for_tilelang.model.frontend.entry import resolve_kernel_entry
    values = prepared.request.file_kwargs()
    entry = KernelEntry(**{key: values[key] for key in
        ('file', 'function', 'factory_args', 'specialization', 'prim_func_name', 'source_root')})
    resolved = resolve_kernel_entry(entry)
    artifact = asdict(resolved.artifact)
    for key in ('source_file_hash', 'factory_args_hash', 'specialization_hash', 'prim_func_name'):
        if canonical_json(artifact[key]) != canonical_json(prepared.entry[key]):
            raise ValueError('runtime builder identity differs from model: ' + key)
    return resolved


def prepare_runtime(prepared):
    """Use each path's own prepared semantics; share only compiler/NCU tooling.

    High IR resolves a fresh native builder input for compilation. It does not
    prepare, parse, cost or adopt a middle-IR model. Its snapshot is never sent
    into lowering because TVM JSON round-trips can change layout identities.
    """
    from tilesight_for_tilelang.model.preparation import validate_prepared_source, require_runtime_eligibility
    from tilesight_for_tilelang.model.frontend.capture import CaptureError, capture_kernel_ir
    from tilesight_for_tilelang.model.frontend.device_execution import bind_device_execution
    validate_prepared_source(prepared)
    if prepared.has_live_runtime_arguments:
        raise ValueError('runtime requires explicit JSON input metadata')
    if prepared.source_snapshot is None:
        require_runtime_eligibility(prepared)
        result = RuntimePreparation(prepared, prepared.capture, prepared.source_dag.bundle.device_execution)
    else:
        from tilesight_for_tilelang.contracts.analysis import COMPILE_REQUEST_KEYS
        values = prepared.request.file_kwargs()
        resolved = _resolve_native_source(prepared)
        if str(resolved.prim_func.script()) != prepared.source_snapshot.source_ir:
            raise ValueError('runtime builder returned a different source PrimFunc')
        capture = capture_kernel_ir(resolved.prim_func, builder=resolved.builder,
            ir_module=resolved.ir_module, prim_func_name=resolved.artifact.prim_func_name,
            **{key: values[key] for key in COMPILE_REQUEST_KEYS})
        if capture.device_selection is None:
            raise CaptureError('RUNTIME_ASSOCIATION_UNPROVED', 'runtime compilation has no unique device kernel')
        launch = bind_device_execution(capture, prepared.source_dag, prepared.parameters, prepared.buffer_shapes)
        result = RuntimePreparation(prepared, capture, launch)
    result.verify()
    return result
