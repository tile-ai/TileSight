"""Read-only Op inventory for a frozen release; never execute dispatch or autotune."""
from __future__ import annotations

import ast
import csv
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict

from ..core import load_suite, load_yaml
from ..catalog import catalog_files
from .contracts import load_plans


class SourceIndex:
    """Resolve local imports/re-exports and inherited literal registrations via AST."""

    def __init__(self, source):
        self.modules = {}
        self.symbols = {}
        for path in sorted((source / 'src/tileops').rglob('*.py')):
            parts = path.relative_to(source / 'src').with_suffix('').parts
            package = parts[-1] == '__init__'
            module = '.'.join(parts[:-1] if package else parts)
            self.modules[module] = (path.relative_to(source).as_posix(), package)
            for node in ast.parse(path.read_text(encoding='utf-8')).body:
                if isinstance(node, ast.ClassDef):
                    self.symbols[module, node.name] = node
                elif isinstance(node, ast.ImportFrom):
                    parent = module if package else module.rpartition('.')[0]
                    target = (importlib.util.resolve_name('.' * node.level + (node.module or ''), parent)
                              if node.level else node.module)
                    for alias in node.names:
                        if alias.name != '*':
                            self.symbols[module, alias.asname or alias.name] = (target, alias.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.symbols[module, alias.asname or alias.name.split('.')[0]] = (
                            alias.name if alias.asname else alias.name.split('.')[0], '')
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Name) and isinstance(node.value, (ast.Name, ast.Attribute)):
                            self.symbols[module, target.id] = node.value

    def resolve(self, module, name, seen=frozenset()):
        key = module, name
        if key in seen:
            raise ValueError(f'cyclic source reference: {module}.{name}')
        seen = seen | {key}
        head, _, tail = name.partition('.')
        value = self.symbols.get((module, head))
        if isinstance(value, tuple):
            target, symbol = value
            joined = '.'.join(x for x in (symbol, tail) if x)
            if (target + '.' + symbol) in self.modules and tail:
                return self.resolve(target + '.' + symbol, tail, seen)
            return self.resolve(target, joined, seen)
        if isinstance(value, (ast.Name, ast.Attribute)):
            return self.resolve(module, ast.unparse(value) + ('.' + tail if tail else ''), seen)
        if isinstance(value, ast.ClassDef) and not tail:
            return module, value
        raise ValueError(f'cannot statically resolve {module}.{name}')

    def ref(self, module, node):
        return {'path': self.modules[module][0], 'symbol': node.name, 'line': node.lineno}

    def mro(self, module, node, seen=frozenset()):
        key = module, node.name
        if key in seen:
            raise ValueError('cyclic class inheritance')
        parents = []
        for base in node.bases:
            # These two terminal bases have no TileOps registration attributes.
            if isinstance(base, ast.Name) and (base.id == 'object' or
                    self.symbols.get((module, base.id)) == ('abc', 'ABC')):
                continue
            parents.append(self.resolve(module, ast.unparse(base)))
        sequences = [self.mro(m, n, seen | {key}) for m, n in parents] + [parents[:]]
        result = [(module, node)]
        while any(sequences):
            sequences = [s for s in sequences if s]
            candidate = next((s[0] for s in sequences if all(s[0] not in t[1:] for t in sequences)), None)
            if candidate is None:
                raise ValueError('inconsistent class method resolution order')
            result.append(candidate)
            for sequence in sequences:
                if sequence[0] == candidate:
                    sequence.pop(0)
        return result

    def registrations(self, module, node, seen=frozenset(), attribute='kernel_types'):
        key = module, node.name, attribute
        if key in seen:
            raise ValueError('cyclic class inheritance')
        def has_table(candidate):
            for child in candidate.body:
                targets = child.targets if isinstance(child, ast.Assign) else [child.target] if isinstance(child, ast.AnnAssign) else []
                if any(isinstance(t, ast.Name) and t.id == attribute for t in targets):
                    return True
            return False
        owner = next(((m, n) for m, n in self.mro(module, node) if has_table(n)), None)
        if owner is None:
            raise ValueError(f'no {attribute} registration')
        module, node = owner
        for child in node.body:
            targets = child.targets if isinstance(child, ast.Assign) else [child.target] if isinstance(child, ast.AnnAssign) else []
            if any(isinstance(t, ast.Name) and t.id == attribute for t in targets):
                value = child.value
                if (isinstance(value, ast.Call) and ast.unparse(value.func) == 'MappingProxyType'
                        and len(value.args) == 1 and not value.keywords
                        and isinstance(value.args[0], ast.Dict) and not value.args[0].keys):
                    value = value.args[0]
                if not isinstance(value, ast.Dict):
                    raise ValueError(f'nonliteral {attribute} registration')
                result = {}
                for k, v in zip(value.keys, value.values):
                    if k is None and isinstance(v, ast.Attribute) and v.attr == attribute:
                        parent, base = self.resolve(module, ast.unparse(v.value))
                        _, inherited = self.registrations(parent, base, seen | {key}, attribute)
                        result.update({r['implementation']: r for r in inherited})
                        continue
                    if not isinstance(k, ast.Constant) or not isinstance(k.value, str):
                        raise ValueError('nonliteral kernel registration key')
                    target, kernel = self.resolve(module, ast.unparse(v))
                    result[k.value] = {'implementation': k.value, 'kernel': self.ref(target, kernel)}
                return self.ref(module, node), list(result.values())
        raise AssertionError('registration owner has no table')


def build_inventory(root):
    suite, snapshot = load_suite(root)  # validates the frozen source and cases
    source = root / snapshot['source_root']
    index = SourceIndex(source)
    definitions = load_yaml(root / 'kernels.yaml')['kernels']
    by_kernel = {(d['kernel']['path'], d['kernel']['symbol']): d for d in definitions}
    cases = defaultdict(list)
    for case in suite['cases']:
        cases[case['kernel_id']].append(case['id'])
    plans = load_plans(root)
    by_op = defaultdict(list)
    for plan in plans:
        by_op[plan['op']['symbol']].append(plan)
    rows, names, referenced = [], set(), set()
    for path in sorted((source / 'src/tileops/manifest/spec').glob('*.yaml')):
        if path.name == 'types.yaml':
            continue
        for name, entry in load_yaml(path).items():
            if not isinstance(entry, dict) or 'family' not in entry or 'status' not in entry:
                continue
            if name in names:
                raise ValueError(f'duplicate manifest Op: {name}')
            names.add(name)
            row = {'op': name, 'family': entry['family'], 'upstream_status': entry['status'],
                   'manifest': path.relative_to(source).as_posix(),
                   'upstream_workloads': entry.get('workloads', []),
                   'registered_implementations': [], 'delegates': [],
                   'case_ids': [], 'scenario_ids': [], 'gaps': []}
            try:
                module, node = index.resolve('tileops.' + entry['family'], name)
                row['source'] = index.ref(module, node)
                owner, registrations = index.registrations(module, node)
                row['registration_owner'] = owner
                delegate_owner, delegates = index.registrations(module, node, attribute='delegate_types')
                if delegates:
                    row['delegate_owner'] = delegate_owner
                    row['delegates'] = [{'stage': r['implementation'], 'op': r['kernel']} for r in delegates]
                for registration in registrations:
                    ref = registration['kernel']
                    definition = by_kernel.get((ref['path'], ref['symbol']))
                    if definition is None:
                        row['gaps'].append(f'unlisted kernel declaration: {ref}')
                        continue
                    kid = definition['id']
                    referenced.add(kid)
                    row['registered_implementations'].append({**registration, 'kernel_id': kid,
                        'status': definition.get('status', 'configured'), 'case_ids': cases[kid],
                        'configuration_note': definition.get('planning', {}).get('reason')})
                row['case_ids'] = sorted({cid for r in row['registered_implementations'] for cid in r['case_ids']})
            except ValueError as exc:
                row['gaps'].append(str(exc))
            row['scenario_ids'] = [p['id'] for p in by_op[name]]
            if row['gaps']:
                row['status'] = 'registration_unresolved'
            elif row['scenario_ids']:
                row['status'] = 'scenario_mapped'
            elif row['delegates']:
                row['status'] = 'composite_pending'
                row['gaps'].append('Delegated Op registrations found; ordered calls, dispatch conditions and intermediate contracts need scenario review.')
            elif row['case_ids']:
                row['status'] = 'kernel_cases_only'
                row['gaps'].append('Kernel fixtures exist; Op scenario applicability and invocation chain need review.')
            else:
                row['status'] = 'pending_configuration'
                row['gaps'].append('No configured case for the registered implementations; select a factory and explicit fixture.')
            rows.append(row)
    rows.sort(key=lambda row: (row['family'], row['op']))
    return {'schema_version': 'tileops-op-inventory/v1', 'snapshot': snapshot['id'],
            'catalog_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in catalog_files(root)},
            'summary': {'ops': len(rows), 'op_status': dict(Counter(r['status'] for r in rows)),
                        'kernel_declarations': len(definitions), 'configured_cases': len(suite['cases']),
                        'reviewed_scenarios': len(plans)},
            'ops': rows, 'cases': {c['id']: c for c in suite['cases']}, 'scenarios': plans,
            'unreferenced_kernel_ids': sorted(d['id'] for d in definitions if d['id'] not in referenced),
            'notes': ['Registrations are alternatives, not an ordered invocation chain.',
                      'Kernel-case association does not prove applicability to every Op sharing that kernel.',
                      'Only reviewed scenarios define execution order; no Op dispatch or autotune is executed.',
                      'Upstream workloads are references, not automatically selected test inputs.']}


def write_inventory(report, output):
    output.mkdir(parents=True, exist_ok=False)
    (output / 'op-list.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    columns = ('op', 'family', 'status', 'implementations', 'delegates', 'case_ids', 'scenario_ids', 'gaps')
    with (output / 'op-list.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in report['ops']:
            writer.writerow({**{k: row[k] for k in ('op', 'family', 'status')},
                'implementations': '; '.join(r['implementation'] + '=' + r['kernel']['symbol'] for r in row['registered_implementations']),
                'delegates': '; '.join(r['stage'] + '=' + r['op']['symbol'] for r in row['delegates']),
                **{k: '; '.join(row[k]) for k in ('case_ids', 'scenario_ids', 'gaps')}})
