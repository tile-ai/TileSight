"""Detach statement-local value evidence while sealing the S6 model.

No queries, execution simulation, or cross-statement memory equivalence.
The consumer receives hashes of typed expression trees, never upstream refs.
"""
import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


class EvidenceBuilder:
    def __init__(self, module):
        self.module = module
        self.cache = {}
        self.statements = {}

    def tree(self, ref):
        if ref in self.cache:
            return self.cache[ref]
        self.cache[ref] = None
        e = self.module.expressions.get(ref)
        if e is None:
            return None
        name = e.opcode
        children = [(label, self.tree(child)) for label, child in e.children]
        if any(value is None for _, value in children):
            return None
        literal = None
        if name in ('Var', 'SizeVar'):
            literal = e.symbol_ref
            if literal is None:
                return None
        elif name in ('IntImm', 'FloatImm', 'StringImm'):
            literal = str(e.raw.value)
        elif name == 'BufferLoad':
            # Same lexical statement only. Loads themselves are never removed.
            literal = (e.storage_ref, e.view_ref)
            if e.storage_ref is None or e.view_ref is None:
                return None
        elif name == 'Call':
            from ...semantics.operations import pure_value_call
            literal = str(getattr(e.raw.op, 'name', e.raw.op))
            if not pure_value_call(literal):
                return None
        elif name not in ('Add', 'Sub', 'Mul', 'Div', 'FloorDiv', 'FloorMod', 'Mod',
                          'Min', 'Max', 'Cast', 'LT', 'LE', 'GT', 'GE', 'EQ', 'NE',
                          'And', 'Or', 'Not'):
            return None
        result = digest((name, e.dtype, literal, children))
        self.cache[ref] = result
        return result

    def operation(self, source):
        semantic = source.semantics
        if semantic['kind'] != 'compute' or semantic.get('effects') or getattr(source, 'local_guard_refs', ()):
            return None
        node = getattr(self.module, 'nodes', {}).get(getattr(source, 'owner_node_ref', None))
        if node is None or node.kind not in ('store', 'evaluate', 'binding'):
            return None
        # Do not assume reads are stable inside an expression with opaque effects.
        if node.node_id not in self.statements:
            ops = [self.module.operations[oid] for oid in node.operation_refs
                   if oid in self.module.operations]
            self.statements[node.node_id] = all(
                op.semantics['kind'] not in ('unknown', 'protocol', 'collective') and
                (not op.semantics.get('effects') or op.semantics['opcode'] in ('buffer_load', 'buffer_store'))
                for op in ops)
        if not self.statements[node.node_id]:
            return None
        if not source.result_specs:
            return None
        ref = source.result_specs[0].get('result_id')
        key = self.tree(ref)
        if key is None:
            return None
        # Volatile storage is explicitly outside v1. Do not infer load reuse
        # where the capture cannot establish ordinary nonvolatile semantics.
        ancestor = node
        while ancestor is not None:
            if 'volatile' in str(ancestor.attributes.get('attr_key', '')).lower():
                return None
            ancestor = self.module.nodes.get(ancestor.parent_ref)
        return dict(statement=source.owner_node_ref, expression=key, result_ref=ref,
                    opcode=semantic['opcode'], dtype=source.result_specs[0]['dtype'],
                    inputs=tuple((p.expr_ref, self.tree(p.expr_ref)) for p in source.operands
                                 if p.role == 'value_in'))
