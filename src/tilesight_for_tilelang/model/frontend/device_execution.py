"""Typed final-device facts and packed-host scalar/shape binding.

No CUDA text, instruction-to-operation attribution or completion semantics.
"""

import json
from dataclasses import asdict
from math import prod

from tilesight_for_tilelang.contracts import canonical_json, content_digest
from tilesight_for_tilelang.contracts.schema.execution import DeviceExecutionContext, DeviceSharedAllocation, KernelExecutionSelection
from .capture import CaptureError, plain_text

# Process-local, evidence-derived validation cache. Never serialized, supplied by
# users, or accepted merely because a context contains well-formed hash strings.
_VERIFIED_ENVIRONMENTS = set()
_VERIFIED_SOURCES = {}
_VERIFIED_RUNTIME_FEEDBACK = set()


def register_runtime_feedback(source, inputs, parameters, shapes):
    """Register inputs selected after runtime manifest/receipt verification.

    This grants no device facts to the source-only model and changes no graph.
    The runtime caller owns observation validation and metric selection.
    """
    from tilesight_for_tilelang.contracts.model_observation import ObservedModelInputs
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle
    from tilesight_for_tilelang.model.graph.synchronization import periodic_source_context_digest
    if not isinstance(inputs, ObservedModelInputs):
        raise TypeError('runtime feedback requires typed observed inputs')
    if (inputs.source_digest != content_digest(encode_analysis_plan_bundle(source.bundle))
            or inputs.context_digest != periodic_source_context_digest(source, parameters, shapes, {})):
        raise ValueError('runtime feedback differs from selected model/context')
    _VERIFIED_RUNTIME_FEEDBACK.add((id(source.snapshot), _source_proof(source, parameters, shapes), content_digest(inputs)))


def _source_proof(source, parameters=None, shapes=None, scalars=None):
    selection = getattr(source.bundle, "execution_selection", None)
    context = getattr(source.bundle, "device_execution", None)
    facts = (selection, context, source.bundle.semantic,
             parameters or {}, shapes or {}, scalars or {})
    evidence = getattr(source, "source_evidence", None)
    return content_digest(facts if evidence is None else (*facts, evidence))


def register_prepared_environment(source, parameters, shapes):
    """The live snapshot identity persists through normal dataclass replace."""
    snapshot = source.snapshot
    key = id(snapshot)
    registered = _VERIFIED_SOURCES.get(key)
    if registered is None:
        registered = (snapshot, set())
        _VERIFIED_SOURCES[key] = registered
    if registered[0] is not snapshot:
        raise ValueError("prepared snapshot identity collision")
    registered[1].add(_source_proof(source, parameters, shapes))
    if source.bundle.device_execution is not None:
        _register_verified_environment(source.bundle.device_execution)


def select_device_execution(capture, source, parameters, buffer_shapes=None):
    """Do not turn missing association into invented device facts."""
    context = None
    diagnostic = json.loads(capture.selection_diagnostic_json)
    code, reason = diagnostic["reason_code"], diagnostic["reason"]
    if capture.device_selection is not None:
        try:
            context = bind_device_execution(capture, source, parameters, buffer_shapes)
            code, reason = "DEVICE_ENVIRONMENT_ADOPTED", "verified host/device execution mapping"
        except CaptureError as error:
            if error.code not in {"DEVICE_LAUNCH_UNSUPPORTED", "DEVICE_EXECUTION_MAPPING_UNSUPPORTED",
                                  "DEVICE_RELATION_UNPROVED", "HOST_VALUE_UNRESOLVED",
                                  "HOST_INPUT_AMBIGUOUS", "HOST_BINDING_FORM_UNSUPPORTED",
                                  "DEVICE_TARGET_UNSUPPORTED"}:
                raise
            code, reason = error.code, str(error)
    selection = KernelExecutionSelection(
        "kernel-execution-selection/v2" if getattr(capture, "lowering_failure_json", None) is not None else "kernel-execution-selection/v1",
        source.bundle.semantic.kernel_id,
        source.bundle.semantic.launch.id, capture.middle_launch_path,
        "adopted" if context is not None else "not_applied", code, reason,
        canonical_json(None if capture.device_selection is None else asdict(capture.device_selection)),
        capture.compile_identity_json, capture.artifact_hashes,
        content_digest((parameters, buffer_shapes or {}, {})), content_digest(source.bundle.semantic))
    return selection, context


def _require_equal(analyzer, left, right, code, reason):
    if analyzer.can_prove_equal(left, right):
        return
    if analyzer.can_prove(left != right):
        raise CaptureError(code, reason)
    raise CaptureError("DEVICE_RELATION_UNPROVED", reason)


def _register_verified_environment(context):
    _VERIFIED_ENVIRONMENTS.add(context.digest())


def _name(call):
    return str(getattr(call.op, "name", "")).split(".")[-1]


class HostInputs:
    """Resolve only explicit packed ABI scalar values and input tensor shapes."""
    def __init__(self, capture, source, parameters):
        from tilelang import tvm
        self.tvm, self.capture = tvm, capture
        self.bindings, self.scalars, self.shapes = {}, {}, {}
        if len(capture.host_prim_func.params) < 2:
            raise CaptureError("HOST_BINDING_FORM_UNSUPPORTED", "packed input vector is not identified")
        self.arg_vector = capture.host_prim_func.params[1]
        self.memo = {}
        def visit(node):
            if type(node).__name__ in {"Bind", "LetStmt"}:
                var = node.var
                if var in self.bindings:
                    raise CaptureError("HOST_BINDING_AMBIGUOUS", str(var))
                self.bindings[var] = node.value
        tvm.tirx.stmt_functor.post_order_visit(capture.host_prim_func.body, visit)
        for buffer in source.bundle.semantic.buffers:
            index = buffer.source.details.get("parameter_index")
            if index is not None:
                self.shapes[int(index)] = tuple(buffer.shape)
        from tilesight_for_tilelang.model.values.resolver import external_scalar_registry
        registry = external_scalar_registry(source.bundle.semantic)
        for name, identities in registry.items():
            if name in parameters and len(identities) == 1:
                identity = next(iter(identities))
                if identity[0] == "parameter":
                    self.scalars[int(identity[1])] = parameters[name]

    def expand(self, node, active=()):
        if isinstance(node, self.tvm.tirx.Var) and node in self.bindings:
            if node in active:
                raise CaptureError("HOST_BINDING_CYCLE", str(node))
            return self.expand(self.bindings[node], (*active, node))
        return node

    def tensor_index(self, node):
        node = self.expand(node)
        tir = self.tvm.tirx
        if isinstance(node, tir.Cast):
            return self.tensor_index(node.value)
        if isinstance(node, tir.Select):
            a, b = self.tensor_index(node.true_value), self.tensor_index(node.false_value)
            if a != b:
                raise CaptureError("HOST_INPUT_AMBIGUOUS", "select refers to different input tensors")
            return a
        if isinstance(node, tir.Call):
            if _name(node) == "handle_add_byte_offset" and self.integer(node.args[1]) == 24:
                return self.tensor_index(node.args[0])
            if (_name(node) == "tvm_struct_get" and len(node.args) == 3
                    and node.args[0].same_as(self.arg_vector) and self.integer(node.args[2]) == 15):
                return self.integer(node.args[1])
        raise CaptureError("HOST_VALUE_UNRESOLVED", "tensor handle is not a supported packed input")

    def integer(self, node, active=()):
        tir = self.tvm.tirx
        if type(node) is int:
            return node
        if isinstance(node, tir.IntImm):
            return int(node.value)
        if isinstance(node, tir.Var):
            if node in active or node not in self.bindings:
                raise CaptureError("HOST_VALUE_UNRESOLVED", str(node))
            return self.integer(self.bindings[node], (*active, node))
        if isinstance(node, tir.Cast):
            value = self.integer(node.value, active)
            # Shape/scalar narrowing must be representable; never silently wrap.
            dtype = self.tvm.DataType(node.dtype)
            if str(node.dtype).startswith("int") and not -(1 << (dtype.bits-1)) <= value < (1 << (dtype.bits-1)):
                raise CaptureError("HOST_VALUE_OVERFLOW", str(node.dtype))
            return value
        operations = {"Add": lambda a,b:a+b, "Sub":lambda a,b:a-b, "Mul":lambda a,b:a*b,
                      "FloorDiv":lambda a,b:a//b, "FloorMod":lambda a,b:a%b,
                      "Min":min, "Max":max}
        if type(node).__name__ in operations:
            return operations[type(node).__name__](self.integer(node.a, active), self.integer(node.b, active))
        if isinstance(node, tir.BufferLoad) and len(node.indices) == 1:
            data = self.expand(node.buffer.data)
            if isinstance(data, tir.Call) and _name(data) == "tvm_struct_get" and self.integer(data.args[2]) == 2:
                parameter = self.tensor_index(data.args[0])
                dimension = self.integer(node.indices[0], active)
                shape = self.shapes.get(parameter, ())
                if 0 <= dimension < len(shape) and type(shape[dimension]) is int:
                    return shape[dimension]
        if isinstance(node, tir.Call) and _name(node) == "tvm_struct_get":
            if node.args[0].same_as(self.arg_vector) and self.integer(node.args[2]) == 15:
                index = self.integer(node.args[1])
                if index in self.scalars and type(self.scalars[index]) in (int, bool):
                    return int(self.scalars[index])
        raise CaptureError("HOST_VALUE_UNRESOLVED", f"unsupported packed launch expression {type(node).__name__}: {node}")


def bind_device_execution(capture, source, parameters, buffer_shapes=None):
    from tilelang import tvm
    tir = tvm.tirx
    device, launch = capture.device_prim_func, capture.host_launch
    attrs = device.attrs
    device_target = attrs.get("target")
    if device_target is None or not device_target.attrs.get("arch"):
        raise CaptureError("DEVICE_TARGET_UNSUPPORTED", "device target architecture is unavailable")
    if plain_text(device_target.attrs["arch"]) != json.loads(capture.compile_identity_json)["target"]["arch"]:
        raise CaptureError("DEVICE_TARGET_CONFLICT", "device target differs from the lowering configuration")
    symbol = plain_text(attrs["global_symbol"])
    tags = tuple(map(plain_text, attrs["tirx.kernel_launch_params"]))
    args = list(launch.args[1:])
    device_args, launch_args = args[:len(device.params)], args[len(device.params):]
    substitution = dict(zip(device.params, device_args))
    host = HostInputs(capture, source, parameters)
    analyzer = tvm.arith.Analyzer()
    def substitute(expr):
        return tir.stmt_functor.substitute(expr, substitution)
    def integer(expr):
        return host.integer(substitute(expr))
    expected_tags = {f"{prefix}.{axis}" for prefix in ("blockIdx", "threadIdx") for axis in "xyz"}
    dynamic_tag = "tirx.use_dyn_shared_memory"
    # Cluster launch is intentionally not supported by the existing H200 model.
    if set(tags) - expected_tags - {dynamic_tag}:
        raise CaptureError("DEVICE_LAUNCH_UNSUPPORTED", "unknown or clustered launch tags")
    if dynamic_tag in tags and tags[-1] != dynamic_tag:
        raise CaptureError("DEVICE_LAUNCH_ABI_CONFLICT", "dynamic shared argument must be last")
    extents = {str(k): v for k, v in attrs.get("thread_extent", {}).items()}
    if set(extents) - set(tags):
        raise CaptureError("DEVICE_LAUNCH_ABI_CONFLICT", "device extents lack host launch tags")
    body_extents, allocations, mechanisms = {}, [], set()
    shared_gaps, launch_gaps = [], []
    allocation_scan_complete = [True]
    dynamic_vars, allocation_vars = set(), set()
    def visit(node):
        if isinstance(node, tir.AttrStmt) and str(node.attr_key) == "thread_extent":
            tag = str(node.node.thread_tag)
            if tag not in tags:
                raise CaptureError("DEVICE_THREAD_CONFLICT", tag)
            if tag in extents:
                _require_equal(analyzer, node.value, extents[tag], "DEVICE_THREAD_CONFLICT", tag)
            if tag in body_extents:
                _require_equal(analyzer, node.value, body_extents[tag], "DEVICE_THREAD_CONFLICT", tag)
            body_extents[tag] = node.value
        if type(node).__name__ in {"AllocBuffer", "Allocate"}:
            buffer = getattr(node, "buffer", None)
            if buffer is None:
                shared_gaps.append("allocation node is not supported by the final TIRX reader")
                allocation_scan_complete[0] = False
                return
            scope = plain_text(buffer.scope())
            if scope not in {"shared", "shared.dyn", "shared.barrier", "shared.cluster_barrier"}:
                return
            if buffer.data in allocation_vars:
                raise CaptureError("DEVICE_ALLOCATION_CONFLICT", "duplicate physical allocation identity")
            allocation_vars.add(buffer.data)
            if scope == "shared.dyn":
                dynamic_vars.add(buffer.data)
            try:
                shape = tuple(integer(n) for n in buffer.shape)
            except CaptureError as error:
                if error.code != "HOST_VALUE_UNRESOLVED":
                    raise
                shared_gaps.append(str(error))
                return
            dtype = plain_text(buffer.dtype)
            scalar = tvm.DataType(dtype)
            if scalar.lanes != 1 or dtype not in {"uint8", "int8", "uint16", "int16", "float16", "bfloat16", "uint32", "int32", "float32", "uint64", "int64", "float64"}:
                shared_gaps.append("device allocation dtype not supported: " + dtype)
                return
            allocations.append(DeviceSharedAllocation(f"allocation:{len(allocations)}", scope,
                                                      dtype, shape, prod(shape)*(scalar.bits//8)))
        if isinstance(node, tir.Call) and _name(node) in {"ptx_wgmma_ss", "ptx_wgmma_rs"}:
            mechanisms.add("cuda.wgmma")
    tvm.tirx.stmt_functor.post_order_visit(device.body, visit)
    # Missing redundant metadata is not contradictory evidence. The exact host
    # launch and its ordered ABI tags remain a valid compiler launch source.
    extents = {**body_extents, **extents}
    if len(dynamic_vars) > 1:
        raise CaptureError("DEVICE_ALLOCATION_CONFLICT", "multiple dynamic pools")
    # A declaration in an unresolved control region is not a proven fixed allocation.
    def conditional(node):
        if isinstance(node, tir.IfThenElse):
            for body in (node.then_case, node.else_case):
                if body is None:
                    continue
                found = []
                def allocation(child):
                    if type(child).__name__ == "AllocBuffer" and child.buffer.data in allocation_vars:
                        found.append(child)
                tir.stmt_functor.post_order_visit(body, allocation)
                if found:
                    shared_gaps.append("device shared declaration is conditional; fixed allocation not proved")
    tir.stmt_functor.post_order_visit(device.body, conditional)
    declared_dynamic = sum(a.declared_bytes for a in allocations if a.scope == "shared.dyn")
    attr_dynamic = attrs.get("dyn_shared_memory_buf")
    if ((attr_dynamic is not None and dynamic_tag not in tags)
            or allocation_scan_complete[0] and bool(dynamic_vars) != (dynamic_tag in tags)):
        raise CaptureError("DEVICE_SHARED_CONFLICT", "dynamic allocation, attribute and launch disagree")
    dynamic_bytes = None
    if dynamic_tag not in tags and allocation_scan_complete[0] and not dynamic_vars:
        dynamic_bytes = 0
    elif dynamic_tag in tags:
        try:
            dynamic_bytes = integer(attr_dynamic) if attr_dynamic is not None else host.integer(launch_args[tags.index(dynamic_tag)])
        except CaptureError as error:
            if error.code != "HOST_VALUE_UNRESOLVED":
                raise
            shared_gaps.append(str(error))
        known_pools = [a for a in allocations if a.scope == "shared.dyn"]
        if known_pools and dynamic_bytes is not None and known_pools[0].declared_bytes != dynamic_bytes:
            raise CaptureError("DEVICE_SHARED_CONFLICT", "pool size differs from dynamic attribute")
    for tag, expr in zip(tags, launch_args):
        device_expr = attr_dynamic if tag == dynamic_tag else extents.get(tag)
        if device_expr is not None:
            _require_equal(analyzer, substitute(device_expr), expr, "DEVICE_LAUNCH_ABI_CONFLICT", f"host and device expression differ for {tag}")
        # Structural substitution equality above proves ABI consistency even if
        # the current host input reader cannot evaluate this expression.
    logical = source.bundle.semantic.launch
    dimensions, dimension_sources = {}, {}
    for tag, expression in zip(tags, launch_args):
        if tag == dynamic_tag:
            continue
        try:
            dimensions[tag] = host.integer(expression)
            dimension_sources[tag] = "compiler_device_ir"
        except CaptureError as error:
            if error.code != "HOST_VALUE_UNRESOLVED" or logical is None:
                raise
            axis = "xyz".index(tag[-1])
            dims = logical.grid if tag.startswith("blockIdx") else logical.block
            dimensions[tag] = dims[axis]
            dimension_sources[tag] = "middle_ir_estimate"
            launch_gaps.append(tag + ": " + str(error))
    grid = tuple(dimensions.get(f"blockIdx.{a}", 1) for a in "xyz")
    block = tuple(dimensions.get(f"threadIdx.{a}", 1) for a in "xyz")
    cluster = tuple(int(n) for n in attrs.get("cluster_dims", (1,1,1)))
    if cluster != (1,1,1) or attrs.get("use_cooperative_groups"):
        raise CaptureError("DEVICE_EXECUTION_MAPPING_UNSUPPORTED", "cluster/cooperative execution is not validated")
    logical = source.bundle.semantic.launch
    if logical is None or grid != tuple(logical.grid):
        raise CaptureError("DEVICE_EXECUTION_MAPPING_UNSUPPORTED", "physical and logical work grids differ or remain symbolic")
    selected_shared = sum(a.declared_bytes for a in allocations)
    if shared_gaps:
        from tilesight_for_tilelang.model.frontend.ir import dtype_bytes
        from tilesight_for_tilelang.model.work.source import resolve_source_dimension
        from math import ceil
        selected_shared = 0
        for buffer in source.bundle.semantic.buffers:
            if buffer.scope not in {"shared", "dynamic_shared", "barrier"}:
                continue
            shape = tuple(resolve_source_dimension(n, parameters) for n in buffer.shape)
            if any(type(n) is not int or n < 0 for n in shape):
                raise CaptureError("MIDDLE_SHARED_UNRESOLVED", buffer.id)
            selected_shared += ceil(prod(shape) * dtype_bytes(buffer.dtype))
    context = DeviceExecutionContext(
        "device-execution-context/v1", source.bundle.semantic.kernel_id, logical.id, symbol,
        plain_text(attrs["target"].attrs["arch"]), grid, block, cluster, tuple(allocations), dynamic_bytes,
        tuple(sorted(mechanisms)), capture.compile_identity_json, capture.artifact_hashes,
        canonical_json({"host_call": "tvm_call_packed", "symbol": symbol, "device_parameter_count": len(device.params),
                        "launch_tags": tags, "launch_expressions": [plain_text(a) for a in launch_args],
                        "dimension_sources": dimension_sources,
                        "binding_method": "packed_input_parameter_and_shape_indices"}),
        content_digest((parameters, buffer_shapes or {}, {})), content_digest(source.bundle.semantic), selected_shared, not shared_gaps,
        (("launch", "middle_ir_estimate" if launch_gaps else "compiler_device_ir", "; ".join(launch_gaps) or "matched final device/host launch"),
         ("shared", "middle_ir_estimate" if shared_gaps else "compiler_device_ir", "; ".join(shared_gaps) or "unique final allocations; pool aliases excluded"),
         ("mechanisms", "compiler_device_ir" if mechanisms else "middle_ir_estimate",
          "explicit device WGMMA intrinsic" if mechanisms else "no positive device WGMMA evidence; retain middle selection")))
    return context


def _validate_context_bindings(source, parameters=None, shapes=None, scalars=None):
    context = getattr(source.bundle, "device_execution", None)
    if context is None:
        return None
    if content_digest((parameters or {}, shapes or {}, scalars or {})) != context.workload_digest:
        raise ValueError("compiled execution input mismatch: capture/prepare matching inputs again")
    if content_digest(source.bundle.semantic) != context.semantic_digest:
        raise ValueError("compiled execution prepared semantic mismatch: prepare matching source again")
    if context.source_kernel_id != source.bundle.semantic.kernel_id or context.source_launch_id != source.bundle.semantic.launch.id:
        raise ValueError("compiled execution source association mismatch")
    return context


def validate_device_execution(source, parameters=None, shapes=None, scalars=None):
    selection = getattr(source.bundle, "execution_selection", None)
    if getattr(source, "source_evidence", None) is not None:
        if selection is not None or getattr(source.bundle, "device_execution", None) is not None:
            raise ValueError("high-level source cannot borrow compiled execution evidence")
        inputs = getattr(source, "observed_inputs", None)
        if inputs is not None and (id(source.snapshot), _source_proof(source, parameters, shapes, scalars),
                                  content_digest(inputs)) not in _VERIFIED_RUNTIME_FEEDBACK:
            raise ValueError("RUNTIME_ASSOCIATION_UNPROVED: high-level runtime feedback was not verified")
    snapshot = getattr(source, "snapshot", None)
    registered = _VERIFIED_SOURCES.get(id(snapshot))
    if registered is not None and registered[0] is snapshot:
        if _source_proof(source, parameters, shapes, scalars) not in registered[1]:
            raise ValueError("execution selection differs from verified same-process preparation")
    elif selection is not None:
        raise ValueError("execution selection has no verified same-process capture")
    if selection is not None and selection.status == "not_applied" and getattr(source, "observed_inputs", None) is not None:
        raise ValueError("RUNTIME_ASSOCIATION_UNPROVED: cannot apply observations to an unassociated middle model")
    context = _validate_context_bindings(source, parameters, shapes, scalars)
    if context is not None and context.digest() not in _VERIFIED_ENVIRONMENTS:
        raise ValueError("compiled execution has no verified same-process capture: validate/reprepare its full capture first")
    return context
