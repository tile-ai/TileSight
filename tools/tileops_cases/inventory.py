"""Read-only source inventory; names identify declarations, never model routes."""
import argparse
import ast
import json
from pathlib import Path

from .core import ROOT, load_suite, load_yaml


def build_inventory(root=ROOT):
    suite, snapshot = load_suite(root)
    source = root / 'sources' / 'src'
    modules, classes = {}, {}
    for path in sorted((source / 'tileops' / 'kernels').rglob('*.py')):
        relative = path.relative_to(source).with_suffix('')
        parts = list(relative.parts)
        if parts[-1] == '__init__':
            parts.pop()
        module = '.'.join(parts)
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        tree = ast.parse(path.read_text(encoding='utf-8'))
        aliases = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                owner = node.module or ''
                if node.level:
                    owner = '.'.join(package.split('.')[:len(package.split('.')) - node.level + 1]
                                     + ([owner] if owner else []))
                for item in node.names:
                    aliases[item.asname or item.name] = owner + '.' + item.name
        modules[module] = aliases
        def walk(nodes, prefix=''):
            for node in nodes:
                if isinstance(node, ast.ClassDef):
                    symbol = prefix + node.name
                    classes[module + '.' + symbol] = {'module': module, 'symbol': symbol,
                        'path': 'src/' + path.relative_to(source).as_posix(), 'line': node.lineno,
                        'bases': [ast.unparse(b) for b in node.bases]}
                    walk(node.body, symbol + '.')
        walk(tree.body)

    def resolve(module, name):
        candidate = modules[module].get(name, module + '.' + name)
        seen = set()
        while candidate not in classes and candidate not in seen:
            seen.add(candidate)
            owner, _, short = candidate.rpartition('.')
            if short not in modules.get(owner, {}):
                break
            candidate = modules[owner][short]
        return candidate

    kernel_classes = {'tileops.kernels.kernel_base.Kernel'}
    while True:
        additions = {name for name, row in classes.items()
                     if any(resolve(row['module'], base) in kernel_classes for base in row['bases'])}
        if additions <= kernel_classes:
            break
        kernel_classes |= additions
    cases_by_identity = {}
    for case in suite['cases']:
        key = (case['kernel']['path'], case['kernel']['symbol'])
        cases_by_identity.setdefault(key, []).append(case)
    declarations = []
    for qualified in sorted(kernel_classes):
        row = classes[qualified]
        cases = cases_by_identity.get((row['path'], row['symbol']), [])
        declarations.append({**row, 'qualified_name': qualified,
            'id': row['path'] + ':' + row['symbol'],
            'kind': 'kernel_class_declaration_including_bases',
            'case_ids': [c['id'] for c in cases],
            'status': 'case_available' if cases else 'fixture_missing',
            'reason': None if cases else 'No explicit independently constructible fixture is registered; not a model failure.'})
    by_identity = {(r['path'], r['symbol']): r for r in declarations}
    operations, associations = [], []
    for path in sorted((source / 'tileops' / 'manifest').rglob('*.yaml')):
        content = load_yaml(path)
        if not isinstance(content, dict):
            continue
        for op, spec in content.items():
            if not isinstance(spec, dict) or 'source' not in spec:
                continue
            provenance = {'file': 'src/' + path.relative_to(source).as_posix(), 'key': op}
            cases = [c['id'] for c in suite['cases'] if c['op'] == op]
            operations.append({'id': op, 'provenance': provenance, 'upstream_status': spec.get('status'),
                               'case_ids': cases, 'workloads': spec.get('workloads', [])})
            refs = spec['source'].get('kernel_map', {})
            kernel_path = spec['source'].get('kernel')
            for key, symbol in refs.items():
                relative = 'src/' + kernel_path if isinstance(kernel_path, str) else None
                row = by_identity.get((relative, symbol)) if isinstance(symbol, str) else None
                matched = [c['id'] for c in suite['cases'] if c['op'] == op and
                           c['kernel'] == {'path': relative, 'symbol': symbol}]
                associations.append({'op_id': op, 'registration_key': key, 'provenance': provenance,
                    'kernel_path': relative, 'kernel_symbol': symbol, 'case_ids': matched,
                    'status': 'case_available' if matched else 'fixture_missing' if row else 'source_mapping_unresolved'})
    # Unresolved declarations are retained separately, not claimed Kernel descendants.
    unresolved = [{'path': r['path'], 'symbol': r['symbol'], 'bases': r['bases']}
                  for name, r in classes.items() if name not in kernel_classes and r['bases']]
    return {'schema_version': 'tileops-source-inventory/v1', 'snapshot': snapshot['id'],
            'tileops_revision': snapshot['commit'], 'scope': 'source declarations and explicit cases, not default Op dispatch',
            'counts': {'manifest_operations': len(operations), 'kernel_class_declarations': len(declarations),
                       'op_kernel_associations': len(associations), 'explicit_cases': len(suite['cases']),
                       'kernel_declarations_with_case': sum(bool(r['case_ids']) for r in declarations),
                       'unresolved_non_kernel_class_bases': len(unresolved)},
            'operations': operations, 'kernels': declarations, 'associations': associations,
            'other_class_declarations_with_bases': unresolved}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build_inventory()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps(result['counts']))


if __name__ == '__main__':
    main()
