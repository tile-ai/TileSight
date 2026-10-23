"""Verified tile operand-effect schemas; no expression evaluation or geometry."""
from .contracts import AccessEffect, OperandLocation


def clear_schema(name, argument_count):
    """Return destination/clear positions only for verified call signatures."""
    if name in ('tl.tileop.gemm', 'tl.tileop.wgmma_gemm') and argument_count == 19:
        return 2, 9
    if name == 'tl.tileop.reduce' and argument_count == 5:
        return 1, 4
    return None


def destination_effects(name, arguments, expression_path, operand):
    schema = clear_schema(name, len(arguments))
    if schema is None or operand != f'arg:{schema[0]}':
        return ()
    location = OperandLocation('value', expression_path[1:] + (f'arg:{schema[1]}',))
    return (AccessEffect('read', arguments[schema[1]], location, False), AccessEffect('write'))


def clear_location(site):
    """Shared selector source; each consumer resolves it independently."""
    return next((e.selector_location for a in site.accesses for e in a.effects
                 if e.mode == 'read' and e.selector_location is not None and not e.polarity), None)
