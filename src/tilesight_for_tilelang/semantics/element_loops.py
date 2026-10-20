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
        loops, leaf = [], node
        while leaf.kind == "loop":
            kind = leaf.attribute("kind")
            annotations = leaf.attribute("annotations", {})
            if (kind not in serial + (t.ForKind.PARALLEL,)
                    or leaf.attribute("thread_binding") is not None
                    or any(str(key).startswith("software_pipeline_")
                           or str(key) == "tl_pipelined_num_stages" for key in annotations)):
                return "temporal"
            loops.append(leaf)
            leaf = leaf.child("body")
        if leaf.kind != "store" or self.control_store(leaf.statement):
            return "temporal"

        context = domain.expression_context.fork()
        statement = leaf.statement
        original = [statement.value, *statement.indices]
        predicate = getattr(statement, "predicate", None)
        if predicate is not None:
            original.append(predicate)
        # Retain the read inventory before known-content substitution. A read
        # of an earlier destination element is still a recurrence candidate.
        original = [t.stmt_functor.substitute(value, context.vmap) for value in original]
        try:
            indices = tuple(context.subst(i, preserve_evaluation=True, symbolic=True)
                            for i in statement.indices)
            values = [context.subst(statement.value, preserve_evaluation=True, symbolic=True), *indices]
            if predicate is not None:
                values.append(context.subst(predicate, preserve_evaluation=True, symbolic=True))
        except Refusal:
            return "temporal"
        index_vars, reads, calls = [], [], []
        context.temporal_vars.update(loop.attribute("loop_var") for loop in loops)
        for index in indices:
            # Algebraic cancellation must not masquerade as a varying write.
            # Keep active coordinates symbolic even for singleton ranges.
            t.stmt_functor.post_order_visit(context.symbolic(index),
                lambda value: index_vars.append(value) if isinstance(value, t.Var) else None)
        # Invariant destinations include implicit accumulation and repeated
        # overwrite. Neither gets an element/reduction interpretation here.
        if any(not any(v.same_as(loop.attribute("loop_var")) for v in index_vars)
               for loop in loops if loop.attribute("kind") in serial):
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

        target = statement.buffer
        if target.data in context.vmap:
            return "temporal"
        for read in reads:
            if read.buffer.data in context.vmap:
                return "temporal"  # Pointer-view interpretation is not inferred here.
            if not read.buffer.data.same_as(target.data):
                continue
            # Exact compatible views only. Different Buffer wrappers do not
            # establish distinct allocations; names never establish aliases.
            source = read.buffer
            if (str(source.dtype) != str(target.dtype)
                    or source.scope() != target.scope()
                    or not all(tvm.ir.structural_equal(a, b) for a, b in (
                        (source.shape, target.shape), (source.strides, target.strides),
                        (source.elem_offset, target.elem_offset)))
                    or len(read.indices) != len(indices)
                    or not all(tvm.ir.structural_equal(a, b)
                               for a, b in zip(read.indices, indices))):
                return "temporal"
        return "serial_element"
