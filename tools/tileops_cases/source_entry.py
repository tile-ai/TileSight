"""Experiment-only file entry; direct frozen suite builder, never Op.forward."""

def source_case(case_id, **explicit_values):
    from tools.tileops_cases.run import find_case
    from tools.tileops_cases.core import build_source
    case, _ = find_case(case_id)
    if explicit_values != case.get('input_values', {}):
        raise ValueError('entry scalar values differ from the fixed suite')
    return build_source(case)[1]
