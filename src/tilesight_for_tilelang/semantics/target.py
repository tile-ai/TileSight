"""Target choices made before emission; no TIR reinterpretation or costing."""

from .contracts import MechanismChoice, Op
from .provenance import semantic_nodes
from .accesses import access_payload
from ..errors import Refusal


def mapped_input_descriptor(op, name):
    """Export proved input maps; element counts are not an address mapping.

    The semantic validator owns proof and producer consistency. TileSight's
    mapped operand records this descriptor; it does not solve our expressions.
    A load projection describes the source-to-value relation separately from
    the on-chip access, rather than claiming source indices address the value.
    """
    accesses = tuple(a for a in op.accesses if a.mode == 'read' and a.value == name)
    if not accesses or any(a.coverage != 'full' or
                           (not a.normalized_expressions and getattr(a, 'projection', None) is None)
                           for a in accesses):
        raise Refusal('TARGET_ACCESS_PROJECTION_UNSUPPORTED',
                      '%s has no proved full-input map for %s' % (op.name, name))
    return {'kind': 'affine', 'accesses': tuple(access_payload(a) for a in accesses)}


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
