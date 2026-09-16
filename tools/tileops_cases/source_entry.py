"""Experiment-only file entry; direct frozen suite builder, never Op.forward."""

def source_case(case_id, **explicit_values):
    from tilesight_for_tilelang.contracts import canonical_json
    from tools.tileops_cases.run import find_case
    from tools.tileops_cases.core import build_source
    case, _ = find_case(case_id)
    # KernelEntry freezes nested mappings/lists. Compare their JSON content,
    # retaining sequence order and scalar types, not Python container identity.
    if canonical_json(explicit_values) != canonical_json(case.get('input_values', {})):
        raise ValueError('entry scalar values differ from the fixed suite')
    return build_source(case)[1]
