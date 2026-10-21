"""Target choices made before emission; no TIR reinterpretation or costing."""

from .contracts import MechanismChoice, Op
from .provenance import semantic_nodes
from .accesses import access_payload, require_mapped_read
from ..errors import Refusal


def mapped_input_descriptor(op, name, *, operand_shape=None):
    """Export proved input maps; element counts are not an address mapping.

    The semantic validator owns proof and producer consistency. TileSight's
    mapped operand records this descriptor; it does not solve our expressions.
    A load projection describes the source-to-value relation separately from
    the on-chip access, rather than claiming source indices address the value.
    """
    accesses = tuple(a for a in op.accesses if a.mode == 'read' and a.value == name)
    if not accesses:
        raise Refusal('TARGET_ACCESS_PROJECTION_UNSUPPORTED',
                      '%s has no indexed read for %s' % (op.name, name))
    for access in accesses:
        require_mapped_read(access)
    selected_input = any(access.coverage == 'selected' for access in accesses)
    payloads = []
    for access in accesses:
        payload = access_payload(access)
        if selected_input:
            # _buf removes unit dimensions. Retain the physical map alongside
            # its operand-coordinate projection, without parsing index text.
            shape = tuple(n for n in access.storage.shape if n != 1) or (1,)
            if operand_shape is not None and tuple(operand_shape) != shape:
                raise Refusal('TARGET_ACCESS_PROJECTION_UNSUPPORTED',
                              '%s selected map disagrees with its target shape' % name)
            payload['operand_shape'] = shape
            payload['operand_indices'] = tuple(str(index) for index, extent in zip(
                access.normalized_expressions, access.storage.shape) if extent != 1) or ('0',)
        payloads.append(payload)
    return {'kind': 'affine', 'accesses': tuple(payloads)}


def copy_mechanisms(program, mechanisms):
    """Retain the existing engine policy, exposing assumptions explicitly."""
    choices = {}
    for op in semantic_nodes(program.items):
        if not isinstance(op, Op) or op.kind not in ('load', 'store', 'move'):
            continue
        if op.engine:
            choice = MechanismChoice(op.engine, 'planned_ir_explicit')
        elif op.kind == 'move':
            choice = MechanismChoice('ldst', 'on_chip_transfer_default')
        else:
            storage = program.buffers[op.dst if op.kind == 'load' else op.src].storage
            families = tuple(m for m in ('tma', 'cp_async') if m in mechanisms)
            if storage == 'register':
                choice = MechanismChoice('ldst', 'register_transfer')
            elif len(families) == 1:
                choice = MechanismChoice(families[0], 'kernel_async_family', True)
            else:
                choice = MechanismChoice('ldst', 'unattributed_transfer_default', True)
        choices[op.name] = choice
    return choices
