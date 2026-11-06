"""Read-only audit of the fixed release's kernel declarations.

This inventories source declarations; it never chooses dispatch targets or
generates runnable configurations. Workload selection remains in the catalog.
"""
import ast
from collections import Counter, defaultdict


def source_inventory(root):
    source = root / 'sources'
    classes = []
    for path in sorted((source / 'src/tileops/_kernels').rglob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                classes.append((path.relative_to(source).as_posix(), node, functions))
    names = {'Kernel'}
    while True:
        added = {node.name for _, node, _ in classes
                 if any(ast.unparse(base) in names for base in node.bases)}
        if added <= names:
            break
        names |= added
    selected = [(path, n, fs) for path, n, fs in classes if n.name in names]
    if any(count != 1 for count in Counter(n.name for _, n, _ in selected).values()):
        raise ValueError('kernel class names are ambiguous; inventory resolver needs an explicit import mapping')
    # This fixed snapshot uses unaliased, unqualified Kernel bases. Fail if a
    # future snapshot needs a different resolver, rather than silently omit it.
    for path in (source / 'src/tileops/_kernels').rglob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        if any(isinstance(n, ast.alias) and n.name in names and n.asname not in (None, n.name)
               for n in ast.walk(tree)):
            raise ValueError('aliased kernel inheritance requires inventory review')
        if any(isinstance(n, ast.ClassDef) and any(isinstance(b, ast.Attribute) and b.attr in names
                                                  for b in n.bases) for n in tree.body):
            raise ValueError('qualified kernel inheritance requires inventory review')
    result = []
    for path, node, functions in selected:
        methods = {n.name: n for n in node.body if isinstance(n, ast.FunctionDef)}
        called = sorted({n.func.id for method in methods.values() for n in ast.walk(method)
                         if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                         and n.func.id in functions})
        result.append(dict(kernel={'path': path, 'symbol': node.name}, line=node.lineno,
                           bases=[ast.unparse(b) for b in node.bases],
                           doc=(ast.get_docstring(node) or '').split('\n')[0],
                           constructor_signature=ast.unparse(methods['__init__'].args) if '__init__' in methods else None,
                           local_factory_references=[dict(symbol=name, signature=ast.unparse(functions[name].args),
                                                          line=functions[name].lineno) for name in called]))
    return result


def audit_catalog(root):
    from .core import load_suite, load_yaml
    suite, snapshot = load_suite(root)
    definitions = load_yaml(root / 'kernels.yaml')['kernels']
    actual = {(r['kernel']['path'], r['kernel']['symbol']) for r in source_inventory(root)}
    declared = [(r['kernel']['path'], r['kernel']['symbol']) for r in definitions]
    missing = sorted(actual - set(declared))
    extra = sorted(set(declared) - actual)
    if missing or extra or len(declared) != len(set(declared)):
        raise ValueError(f'kernel inventory mismatch: missing={missing}, extra={extra}, duplicates={len(declared)-len(set(declared))}')
    cases = defaultdict(list)
    for case in suite['cases']:
        cases[case['kernel_id']].append(case['id'])
    for definition in definitions:
        status = definition.get('status', 'configured')
        if (status == 'configured') != bool(cases.get(definition['id'])):
            raise ValueError(f'kernel status disagrees with case table: {definition["id"]}')
    return dict(snapshot=snapshot['id'], declarations=len(actual),
                status=dict(Counter(d.get('status', 'configured') for d in definitions)),
                cases=len(suite['cases']), kernel_cases=dict(cases))
