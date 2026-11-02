"""Classify integer bookkeeping from indexed value uses, without evaluating it.

The two backward slices are independent: control demand enables the abstraction,
while any numeric/unknown demand vetoes it. Definition IDs retain lexical scope
and loop alternatives; cycles are handled by finite graph reachability.
"""
from collections import defaultdict
from dataclasses import replace

POLICY = 'dependency_only_integer_bookkeeping'


def classify_control_costs(structure, local_work, *, eligible_source_ids):
    from tilelang import tvm
    from ..expression_index import expression_children, private_cell
    from ..operations import ADDRESS_CALLS, TILE_FAMILIES, _SYNC_CALLS, _op_name
    from ..call_descriptions import CALL_DESCRIPTIONS
    from ..structure_pass import walk_structure
    from ..value_binding import operation_identity
    t = tvm.tirx
    index = structure.queries.index
    uses = {u.use_id: u for u in index.uses}
    definitions = {d.definition_id: d for d in index.definitions}
    by_source = {(u.source, u.operand): u for u in index.uses}
    deps, parents = defaultdict(set), defaultdict(set)
    controls, numeric, unsafe = set(), set(), set()
    expressions = {}
    condition_sources = {n.source for n in walk_structure(structure.normalized_root)
                         if n.syntax is not None and n.syntax.attribute('selection_condition_use')}
    private = {d.definition_id for d in index.definitions if d.target_view is not None
               and private_cell(d.target_view, allow_local=True) and d.single_cell_write}
    defined_values = {d.value_use for d in index.definitions
                      if d.kind == 'binding' or d.definition_id in private}
    arithmetic = {'Add', 'Sub', 'Mul', 'Div', 'FloorDiv', 'FloorMod', 'Mod',
                  'Min', 'Max', 'EQ', 'NE', 'LT', 'LE', 'GT', 'GE',
                  'And', 'Or', 'Not', 'Cast', 'Select'}
    integer_calls = {'tirx.bitwise_and', 'tirx.bitwise_or', 'tirx.bitwise_xor',
                     'tirx.bitwise_not', 'tirx.shift_left', 'tirx.shift_right'}

    def arithmetic_expression(expr):
        return type(expr).__name__ in arithmetic or isinstance(expr, t.Call) and _op_name(expr) in integer_calls

    def edge(owner, value):
        deps[owner].add(value)
        parents[value].add(owner)

    def integer(expr):
        dtype = str(getattr(expr, 'dtype', ''))
        return dtype == 'bool' or dtype.startswith(('int', 'uint')) and 'x' not in dtype

    for use in index.uses:
        refs = {r.path: r for r in use.references}

        def visit(expr, path):
            key = (use.use_id, path)
            expressions[key] = expr
            children = [(label, visit(child, path + (label,)))
                        for label, child in expression_children(expr)]
            if isinstance(expr, t.BufferLoad):
                # Address demand is distinct from the loaded value's demand.
                controls.update(child for _, child in children)
                ref = refs.get(path)
                if (private_cell(expr.buffer, allow_local=True) and
                    all(isinstance(i, t.IntImm) and int(i) == 0 for i in expr.indices)
                    and ref is not None and ref.definition_id is not None):
                    edge(key, ref.definition_id)
                else:
                    unsafe.add(key)
                    if ref is not None and ref.definition_id is not None:
                        numeric.add(ref.definition_id)
            elif isinstance(expr, t.Var):
                ref = refs.get(path)
                if ref is not None and ref.definition_id is not None:
                    edge(key, ref.definition_id)
                if not integer(expr):
                    unsafe.add(key)
                    if ref is not None and ref.definition_id is not None:
                        numeric.add(ref.definition_id)
            elif isinstance(expr, t.Call):
                name = _op_name(expr)
                if name in integer_calls and integer(expr):
                    for _, child in children:
                        edge(key, child)
                    return key
                desc = CALL_DESCRIPTIONS.get(name)
                control_call = (name in ADDRESS_CALLS or name in _SYNC_CALLS or
                    desc is not None and desc.category in ('address', 'descriptor', 'control', 'synchronization') or
                    name in TILE_FAMILIES and TILE_FAMILIES[name][0] in ('copy', 'gemm'))
                # Unknown/collective/numeric calls remain numeric sinks. In
                # particular, do not erase tensor computations used as predicates.
                (controls if control_call else numeric).update(child for _, child in children)
                unsafe.add(key)
            else:
                for _, child in children:
                    edge(key, child)
                if not integer(expr) or (type(expr).__name__ not in arithmetic and not isinstance(expr, t.IntImm)):
                    unsafe.add(key)
            return key

        root = visit(use.expression, ())
        if use.operand != 'value' or use.source in condition_sources:
            controls.add(root)
        elif use.use_id not in defined_values:
            numeric.add(root)

    for d in index.definitions:
        if d.kind == 'coordinate':
            continue
        if d.kind in ('binding', 'scalar') or d.definition_id in private:
            if d.value_use in uses:
                edge(d.definition_id, (d.value_use, ()))
            else:
                unsafe.add(d.definition_id)
        elif d.kind in ('join', 'block_join', 'conditional_store', 'scope_exit', 'loop_body', 'loop_exit'):
            for _, alternative in d.alternatives:
                if alternative is None:
                    unsafe.add(d.definition_id)
                else:
                    edge(d.definition_id, alternative)
            if d.condition_use in uses:
                # A structural branch controls which definition reaches here;
                # it is not a numeric operand of that definition. Its unknown
                # data origins still taint the result, without turning a pure
                # address/slot predicate into data work merely because the arm
                # writes a tensor.
                condition = (d.condition_use, ())
                parents[condition].add(d.definition_id)
                controls.add(condition)
        else:
            unsafe.add(d.definition_id)
            # An address escape or unknown effect prevents treating preceding
            # private definitions as exclusively bookkeeping.
            for _, alternative in d.alternatives:
                if alternative is not None:
                    numeric.add(alternative)

    def closure(seeds, graph):
        seen, pending = set(seeds), list(seeds)
        while pending:
            for child in graph.get(pending.pop(), ()):
                if child not in seen:
                    seen.add(child)
                    pending.append(child)
        return seen

    control_slice = closure(controls, deps)
    tainted = closure(unsafe, parents)
    numeric.update(key for key in tainted if key in expressions
                   and arithmetic_expression(expressions[key]))
    numeric_slice = closure(numeric, deps)
    result = []
    for op in local_work.operations:
        use = by_source.get((op.source, 'value'))
        key = (use.use_id, op.expression_path[1:]) if use is not None and op.expression_path[:1] == ('value',) else None
        expr = expressions.get(key)
        eligible = (operation_identity(op) in eligible_source_ids
                    and op.family == 'scalar' and expr is not None and arithmetic_expression(expr)
                    and key in control_slice and key not in numeric_slice and key not in tainted)
        result.append(replace(op, attributes=op.attributes + (('cost_policy', POLICY),)) if eligible else op)
    return replace(local_work, operations=tuple(result))
