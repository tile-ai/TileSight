"""Pure configuration contracts. No Op dispatch, TileOps imports or IR rewriting."""
from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

from ..core import contiguous_strides, digest, inside, load_suite, load_yaml


def fields(value, required, optional=()):
    if not isinstance(value, dict) or set(value) - set(required) - set(optional) or set(required) - set(value):
        raise ValueError(f'invalid fields; expected {required}, optional {optional}')


def stable_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', value):
        raise ValueError('invocation/scenario id must be a safe path component')
    return value


def buffer_contract(spec):
    shape = spec.get('shape')
    if not isinstance(shape, list) or not shape or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError('buffer shape must be explicit positive dimensions')
    if not isinstance(spec.get('dtype'), str) or not spec['dtype']:
        raise ValueError('buffer dtype is required')
    strides = spec.get('strides')
    if not isinstance(strides, list) or len(strides) != len(shape) or any(type(n) is not int or n < 0 for n in strides):
        raise ValueError('buffer strides must be explicit')
    if type(spec.get('offset')) is not int or spec['offset'] < 0:
        raise ValueError('buffer offset must be explicit')
    return {k: spec[k] for k in ('shape', 'dtype', 'strides', 'offset')}


def validate_outputs(case):
    """Optional metadata is attached to the KernelCase, never the Op scenario."""
    outputs = case.get('outputs', [])
    if not isinstance(outputs, list):
        raise ValueError('outputs must be a list')
    names = {x['name'] for x in case['inputs']}
    for spec in outputs:
        fields(spec, ('name', 'shape', 'dtype', 'strides', 'offset'))
        if not isinstance(spec['name'], str) or not spec['name'] or spec['name'] in names:
            raise ValueError('output names must be unique and distinct from inputs')
        names.add(spec['name'])
        buffer_contract(spec)


def source_node(root, snapshot, ref):
    fields(ref, ('path', 'symbol'))
    if ref['path'] not in snapshot['files']:
        raise ValueError('source evidence must belong to frozen snapshot')
    path = inside(root / snapshot['source_root'], ref['path'])
    nodes = ast.parse(path.read_text(encoding='utf-8')).body
    node = None
    for name in ref['symbol'].split('.'):
        found = [n for n in nodes if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name]
        if len(found) != 1:
            raise ValueError(f'unknown source evidence: {ref}')
        node = found[0]
        nodes = node.body
    return node


def registrations(node):
    for child in node.body:
        targets = child.targets if isinstance(child, ast.Assign) else [child.target] if isinstance(child, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == 'kernel_types' for t in targets):
            if not isinstance(child.value, ast.Dict):
                raise ValueError('Op registration requires an explicit source dictionary')
            return {ast.literal_eval(k): ast.unparse(v) for k, v in zip(child.value.keys, child.value.values)}
    raise ValueError('Op has no direct kernel_types registration; explicit inheritance support required')


def validate_scenario(row, cases, root, snapshot):
    fields(row, ('id', 'op', 'selection', 'evidence', 'invocations', 'outputs'))
    stable_id(row['id'])
    fields(row['selection'], ('policy', 'autotune', 'op_arguments', 'conditions'))
    if row['selection']['policy'] != 'explicit_reviewed_mapping' or row['selection']['autotune'] is not False:
        raise ValueError('only explicit reviewed mapping with autotune disabled is supported')
    if not isinstance(row['selection']['op_arguments'], dict):
        raise ValueError('Op arguments must be explicitly recorded')
    if not isinstance(row['selection']['conditions'], list) or not row['selection']['conditions'] or not all(isinstance(s, str) and s for s in row['selection']['conditions']):
        raise ValueError('selection requires documented scenario conditions')
    registered = registrations(source_node(root, snapshot, row['op']))
    evidence = []
    if not isinstance(row['evidence'], list) or not row['evidence']:
        raise ValueError('source evidence is required')
    for item in row['evidence']:
        fields(item, ('source', 'required_calls', 'reason'))
        node = source_node(root, snapshot, item['source'])
        calls = {ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}
        if not item['reason'] or not isinstance(item['required_calls'], list) or not set(item['required_calls']) <= calls:
            raise ValueError('source call evidence does not match frozen source')
        evidence.append({**item, 'source_sha256': snapshot['files'][item['source']['path']]})
    if not isinstance(row['invocations'], list) or not row['invocations']:
        raise ValueError('scenario requires invocations')
    prior, external, invocations, target = {}, {}, [], None
    for call in row['invocations']:
        fields(call, ('id', 'case_id', 'implementation', 'repeat', 'inputs'))
        iid = stable_id(call['id'])
        if iid in prior or call['case_id'] not in cases:
            raise ValueError('duplicate invocation or unknown case')
        if type(call['repeat']) is not int or call['repeat'] <= 0:
            raise ValueError('repeat must be a positive integer')
        case = cases[call['case_id']]
        if case.get('skip') or case.get('mutated_inputs') or case.get('runtime_scalars'):
            raise ValueError('deferred, in-place or runtime-scalar calls need an explicit extended invocation contract')
        if case['op'] != row['op']['symbol'] or registered.get(call['implementation']) != case['kernel']['symbol']:
            raise ValueError('selected implementation is not registered by this Op')
        if target is not None and case['target'] != target:
            raise ValueError('invocations must share one target')
        target = case['target']
        validate_outputs(case)
        if not case.get('outputs'):
            raise ValueError('invocation case needs explicit output contracts')
        params = {p['name']: p for p in case['inputs']}
        if not isinstance(call['inputs'], dict) or set(call['inputs']) != set(params):
            raise ValueError('every kernel input must be wired exactly once')
        wires, input_origins = {}, set()
        for name, link in call['inputs'].items():
            expected = buffer_contract(params[name])
            if isinstance(link, dict) and set(link) == {'external'}:
                eid = stable_id(link['external'])
                origin_key = ('external', eid)
                fixture = {k: v for k, v in params[name].items() if k != 'name'}
                if eid in external and external[eid]['fixture'] != fixture:
                    raise ValueError('shared external input has inconsistent metadata or values')
                external[eid] = {'fixture': fixture}
                wires[name] = dict(link)
            else:
                fields(link, ('invocation', 'output'))
                if link['invocation'] not in prior or link['output'] not in prior[link['invocation']]['outputs']:
                    raise ValueError('input must reference an earlier invocation output (no feedback)')
                producer = prior[link['invocation']]
                origin_key = ('invocation', link['invocation'], link['output'])
                if buffer_contract(producer['outputs'][link['output']]) != expected:
                    raise ValueError('intermediate buffer contract mismatch; no implicit conversion')
                for origin in case.get('input_value_sources', {}).values():
                    if origin.get('kind') == 'tensor_recipe' and origin.get('input') == name:
                        raise ValueError('intermediate contents cannot be replaced by standalone fixture values')
                wires[name] = {**link, 'producer_occurrence': producer['repeat'] - 1,
                               'value_state': 'unknown', 'standalone_recipe_used_as_value': False}
            if origin_key in input_origins:
                raise ValueError('aliased parameters within one invocation require an explicit alias contract')
            input_origins.add(origin_key)
        outputs = {p['name']: p for p in case['outputs']}
        prior[iid] = dict(outputs=outputs, repeat=call['repeat'])
        invocations.append({**call, 'inputs': wires, 'outputs': outputs,
                            'kernel_id': case['kernel_id'], 'case_digest': digest(case), 'case': case})
    if not isinstance(row['outputs'], dict) or not row['outputs']:
        raise ValueError('scenario requires named outputs')
    result_outputs = {}
    for name, link in row['outputs'].items():
        stable_id(name)
        fields(link, ('invocation', 'output'))
        if link['invocation'] not in prior or link['output'] not in prior[link['invocation']]['outputs']:
            raise ValueError('unknown scenario output')
        result_outputs[name] = {**link, 'producer_occurrence': prior[link['invocation']]['repeat'] - 1}
    return {**row, 'evidence': evidence, 'invocations': invocations, 'external_inputs': external,
            'outputs': result_outputs,
            'target': target, 'mapping_verification': 'frozen_source_evidence_not_runtime_dispatch',
            'op_latency': None}


def load_plans(root: Path):
    suite, snapshot = load_suite(root)
    path = root / 'op_scenarios.yaml'
    config = load_yaml(path)
    fields(config, ('schema_version', 'snapshot', 'scenarios'))
    if config['schema_version'] != 'tileops-op-scenarios/v1' or config['snapshot'] != snapshot['id']:
        raise ValueError('scenario schema/snapshot mismatch')
    cases = {c['id']: c for c in suite['cases']}
    rows = config['scenarios']
    if not isinstance(rows, list) or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('scenario IDs must be unique')
    from ..catalog import catalog_files
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in catalog_files(root)}
    code = Path(__file__).parent
    code_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code.glob('*.py'))}
    plans = []
    for row in rows:
        plan = {'schema_version': 'tileops-invocation-plan/v1', 'snapshot_id': snapshot['id'],
                'tileops_commit': snapshot['commit'], 'catalog_hashes': hashes,
                'invocation_code_hashes': code_hashes, **validate_scenario(row, cases, root, snapshot)}
        plan['digest'] = digest(plan)
        plans.append(plan)
    return plans


def validate_built_ports(case, prim):
    """Check optional case ports against real original PrimFunc buffers, before capture."""
    if not case.get('outputs'):
        return
    from ..core import bindings
    known = bindings(case, prim)
    def number(expr):
        if type(expr).__name__ in ('Var', 'SizeVar') and str(expr.name) in known:
            return known[str(expr.name)]
        try:
            return int(expr)
        except (TypeError, ValueError):
            raise ValueError(f'port dimension is not concrete: {expr}') from None
    buffers = {str(buf.name): buf for buf in prim.buffer_map.values()}
    specs = case['inputs'] + case['outputs']
    if set(buffers) != {p['name'] for p in specs}:
        raise ValueError('declared ports do not match original PrimFunc buffers')
    for spec in specs:
        buf = buffers[spec['name']]
        shape = [number(n) for n in buf.shape]
        actual = dict(shape=shape, dtype=str(buf.dtype),
                      strides=[number(n) for n in buf.strides] if len(buf.strides) else contiguous_strides(shape),
                      offset=number(buf.elem_offset))
        if actual != buffer_contract(spec):
            raise ValueError(f'original PrimFunc port mismatch: {spec["name"]}: {actual}')
