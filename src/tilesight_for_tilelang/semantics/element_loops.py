"""Read-only element-axis classification over the original statement tree.

This identifies a counting domain, not a tile-reordering proof. Access images,
injectivity and dependencies still have to be consumed by downstream passes.
"""

from ..errors import Refusal
from .operations import _op_name, pure_value_call


class ElementLoopClassifier:
    def __init__(self, control_store):
        self.control_store = control_store

    def __call__(self, node, domain):
        from tilelang import tvm
        t = tvm.tirx
        if node.attribute("kind") == t.ForKind.PARALLEL:
            return "parallel_element"
        serial = (t.ForKind.SERIAL, t.ForKind.UNROLLED, t.ForKind.VECTORIZED)
        stores, expressions, loops = [], [], []
        def summarize(current, ancestors=()):
            # Read-only counting candidates. No definition/context mutation,
            # branch selection, product creation or reordering happens here.
            if current.kind == "loop":
                kind = current.attribute("kind")
                annotations = current.attribute("annotations", {})
                if (kind not in serial + (t.ForKind.PARALLEL,)
                        or current.attribute("thread_binding") is not None
                        or any(str(key).startswith("software_pipeline_")
                               or str(key) == "tl_pipelined_num_stages" for key in annotations)):
                    return False
                loops.append(current)
                ancestors += (current,)
            elif current.kind == "store":
                if self.control_store(current.statement):
                    return False
                stores.append((current.statement, ancestors))
                expressions.extend((current.statement.value, *current.statement.indices))
                predicate = getattr(current.statement, "predicate", None)
                if predicate is not None:
                    expressions.append(predicate)
            elif current.kind == "binding":
                expressions.append(current.statement.value)
            elif current.kind == "declaration":
                buffer = current.statement.buffer
                expressions.extend((*buffer.shape, *buffer.strides, buffer.elem_offset))
            elif current.kind != "sequence":
                return False
            return all(summarize(child, ancestors) for _, child in current.children)
        if not summarize(node) or not stores:
            return "temporal"
        context = domain.expression_context.fork()
        # Retain the read inventory before known-content substitution. A read
        # of an earlier destination element is still a recurrence candidate.
        original = [t.stmt_functor.substitute(value, context.vmap) for value in expressions]
        context.temporal_vars.update(loop.attribute("loop_var") for loop in loops)
        try:
            values = [context.subst(value, preserve_evaluation=True, symbolic=True) for value in expressions]
            destinations = [(statement.buffer, tuple(context.symbolic(i) for i in statement.indices), ancestors)
                            for statement, ancestors in stores]
        except Refusal:
            return "temporal"
        reads, calls = [], []
        for _target, indices, ancestors in destinations:
            index_vars = []
            for index in indices:
                t.stmt_functor.post_order_visit(index,
                    lambda value: index_vars.append(value) if isinstance(value, t.Var) else None)
            # An internal address alias is not evaluated by this classifier.
            # Only the existing incoming context may establish these axes.
            if any(not any(v.same_as(loop.attribute("loop_var")) for v in index_vars)
                   for loop in ancestors if loop.attribute("kind") in serial):
                return "temporal"
        for expression in original + values:
            def visit(value):
                if isinstance(value, t.BufferLoad):
                    reads.append(value)
                elif isinstance(value, t.Call):
                    calls.append(value)
            t.stmt_functor.post_order_visit(expression, visit)
        if any(not pure_value_call(_op_name(call)) or getattr(call, "annotations", {})
               for call in calls):
            return "temporal"

        if any(target.data in context.vmap for target, _, _ in destinations):
            return "temporal"
        for read in reads:
            if read.buffer.data in context.vmap:
                return "temporal"  # Pointer-view interpretation is not inferred here.
            for target, indices, _ in destinations:
                if not read.buffer.data.same_as(target.data):
                    continue
                # Includes reads in definitions and other statements, not
                # only a store's own RHS. Preserve cross-statement recurrences.
                source = read.buffer
                if (str(source.dtype) != str(target.dtype)
                        or source.scope() != target.scope()
                        or not all(tvm.ir.structural_equal(a, b) for a, b in (
                            (source.shape, target.shape), (source.strides, target.strides),
                            (source.elem_offset, target.elem_offset)))
                        or len(read.indices) != len(indices)
                        or not all(tvm.ir.structural_equal(context.symbolic(a), b)
                                   for a, b in zip(read.indices, indices))):
                    return "temporal"
        return "serial_element"
