"""Shared source input binding, extracted unchanged from the public preparation.

No capture, request routing, cost binding or runtime eligibility lives here.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import json
from typing import Any

from tilesight_for_tilelang.contracts import canonical_json
from tilesight_for_tilelang.model.graph.regions import build_source_binding_context
from tilesight_for_tilelang.model.values.analysis import prepare_source_values


def model_json_parameters(values):
    """Normalize nested immutable entry data without relaxing the JSON codec."""
    return json.loads(canonical_json(dict(values)))


@dataclass(frozen=True)
class PreparedSourceInputs:
    source_dag: Any
    original_source_dag: Any
    binding_context: Any
    value_analysis: Any
    parameters: dict
    buffer_shapes: dict
    input_values: dict
    binding_sources: dict
    model_parameters: dict
    explicit_scalar_parameters: dict


def prepare_source_inputs(source, prim_func, *, model_parameters, scalar_parameters=None,
                          construction_parameters=False, runtime_arguments=(),
                          input_values=None, progress=None):
    model_parameters = model_json_parameters(model_parameters)
    original_source = source
    axis_names = {name for axis in source.bundle.semantic.axes for name in (axis.name, axis.name.lower())}
    binding_parameters = model_parameters
    collisions = axis_names.intersection(model_parameters)
    binding_sources = {}
    from tilesight_for_tilelang.model.values.resolver import external_scalar_registry
    external_names = set(external_scalar_registry(source.bundle.semantic)) if construction_parameters or scalar_parameters else set()
    if construction_parameters:
        if collisions.intersection(external_names):
            raise ValueError("factory input and internal axis names have ambiguous binding identity")
        # A Python constructor value already specialized into IR is not a
        # scalar assignment to a coincidentally named internal loop variable.
        binding_parameters = {k: v for k, v in model_parameters.items() if k in external_names}
        binding_sources.update({k: "factory_external_projection" for k in binding_parameters})
    elif collisions:
        raise ValueError("external model parameters cannot bind internal thread/CTA/loop axes: "
                         + ", ".join(sorted(collisions)))
    else:
        binding_sources.update({k: "model_parameters" for k in binding_parameters})
    explicit = model_json_parameters(scalar_parameters or {})
    if set(explicit) - external_names or set(explicit).intersection(axis_names):
        raise ValueError("scalar_parameters must identify unambiguous external IR parameters, not internal axes")
    if explicit:
        from tilesight_for_tilelang.model.values.resolver import parse_input_values
        # Use the existing ABI/range validator even when this scalar is unused
        # by the quantities demanded later by the cost model.
        parse_input_values(source.bundle.semantic, {}, explicit)
    for key, value in explicit.items():
        if key in binding_parameters and canonical_json(binding_parameters[key]) != canonical_json(value):
            raise ValueError("conflicting external scalar input: " + key)
        binding_parameters = {**binding_parameters, key: value}
        binding_sources[key] = "scalar_parameters"
    binding_context = build_source_binding_context(
        source,
        scalar_parameters=binding_parameters,
        runtime_arguments=runtime_arguments,
        prim_func=prim_func,
    )
    bound_parameters = dict(binding_parameters)
    for name, value in binding_context.scalar_values.items():
        if name in bound_parameters and bound_parameters[name] != value:
            raise ValueError(f"runtime scalar conflicts with model parameter {name}")
        bound_parameters[name] = value
    buffers = {b.id: b for b in source.bundle.semantic.buffers}
    shape_bindings = {b.buffer_fact_id: b.shape for b in binding_context.buffer_shapes}
    by_position = {b.source.details['parameter_index']: b for b in buffers.values() if 'parameter_index' in b.source.details}
    from tilesight_for_tilelang.model.values.resolver import SourceValueError
    if input_values is not None and not isinstance(input_values, Mapping):
        raise SourceValueError('SOURCE_INPUT_INVALID', 'input_values must be an object')
    for binding in binding_context.buffer_shapes:
        buffer = buffers[binding.buffer_fact_id]
        if (len(binding.shape) != len(buffer.shape) or binding.dtype != buffer.dtype
            or any(type(n) is int and n != actual for n, actual in zip(buffer.shape, binding.shape))):
            raise SourceValueError('SOURCE_INPUT_INVALID', 'runtime tensor metadata conflicts with TIR',
                                   input=buffer.name, expected_shape=buffer.shape, actual_shape=binding.shape,
                                   expected_dtype=buffer.dtype, actual_dtype=binding.dtype)
    for expression in source.bundle.semantic.expressions:
        details = expression.source.details
        if 'shape_parameter_index' not in details or 'external_symbol_name' not in details:
            continue
        buffer = by_position.get(details['shape_parameter_index'])
        if buffer is not None and buffer.id in shape_bindings:
            name = details['external_symbol_name']
            value = shape_bindings[buffer.id][details['shape_dimension']]
            if name in bound_parameters and bound_parameters[name] != value:
                raise SourceValueError('SOURCE_INPUT_INVALID', 'runtime shape conflicts with scalar binding', input=name)
            bound_parameters[name] = value
    effective_values = dict(input_values or {})
    for binding in binding_context.positional_scalars:
        label = f"runtime_argument:{binding.parameter_index}"
        while label in effective_values:
            label = "runtime:" + label
        effective_values[label] = {
            "kind": "scalar", "parameter_index": binding.parameter_index,
            "dtype": binding.dtype, "value": binding.value,
        }
    for binding in binding_context.scalar_buffer_values:
        buffer = buffers[binding.buffer_fact_id]
        value = {'kind': 'uniform_tensor', 'shape': list(buffer.shape), 'value': binding.value}
        if buffer.name in effective_values and effective_values[buffer.name] != value:
            raise SourceValueError('SOURCE_INPUT_INVALID', 'explicit input conflicts with scalar runtime argument', input=buffer.name)
        effective_values[buffer.name] = value
    if progress:
        progress("values_work")
    source, bound_parameters, value_analysis = prepare_source_values(source, bound_parameters, effective_values)
    buffer_shape_overrides = {
        item.buffer_fact_id: item.shape for item in binding_context.buffer_shapes
    }
    if axis_names.intersection(bound_parameters):
        raise ValueError("prepared inputs cannot bind internal execution axes")
    return PreparedSourceInputs(source, original_source, binding_context, value_analysis,
        bound_parameters, buffer_shape_overrides, model_json_parameters(effective_values),
        binding_sources, model_parameters, explicit)
