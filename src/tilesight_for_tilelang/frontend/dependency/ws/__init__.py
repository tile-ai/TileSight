"""WS-specific S6 input adapter; shared operation facts, separate traversal."""
from .prepare import prepare

def solve_protocols(facts, prepared):
    from .normalize import normalize
    from .ledger import analyze
    inputs = normalize(facts, prepared)
    result = analyze(facts, prepared, inputs)
    result['streams'] = inputs['streams']
    result['boundary_inputs'] = inputs['boundary_inputs']
    result['external_boundary_inputs'] = inputs['external_boundary_inputs']
    prepared.protocol_analysis = result
    return result


__all__ = ['prepare', 'solve_protocols']
