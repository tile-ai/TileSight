"""Read frozen operation facts; no IR statement visitor or workload inference."""
from ..query import Query
from .contracts import Access, Event
from .completion import classify, protocol_contract


def integer(value):
    if isinstance(value, int) or type(value).__name__ == 'IntImm':
        return int(value)
    return None


class Facts:
    def __init__(self, module):
        self.m = module
        self.q = Query(module)
        self.t = self.q.t
        self.producers = {r['result_id']: oid for oid, op in module.operations.items() for r in op.result_specs}
        from .regions import Regions
        self.regions = Regions(self)

    def substitute(self, expr, bindings):
        if expr is None or not hasattr(expr, 'dtype'):
            return expr
        mapping = {self.m.symbol_objects[k]: self.t.const(v, self.m.symbol_objects[k].dtype)
                   for k, v in bindings.items()}
        return self.q.tvm.arith.Analyzer().simplify(self.t.stmt_functor.substitute(expr, mapping))

    def axis(self, node):
        aid = node.attributes.get('axis_id')
        for context in self.m.contexts.values():
            for axis in context.axes:
                if axis['axis_id'] == aid:
                    return axis
        return None

    def event(self, oid, bindings, suffix):
        op = self.m.operations[oid]
        ctx = self.m.contexts[op.execution_context_ref]
        eid = oid + suffix
        event = Event(eid, oid, op.source_id, ctx.context_id, op.participants,
                      ctx.effective_model_guards + ctx.local_guards, dict(bindings),
                      tuple(op.work.get('profile_refs', ())), completion=classify(op))
        accesses = []
        for pos, mode in op.semantics['effects']:
            if pos in ('self', 'address'):
                operand = next((p for p in op.operands if p.role == 'address'), None)
            else:
                operand = next((p for p in op.operands if p.operand_id.endswith('/arg:' + str(pos))), None)
            address = operand.address if operand is not None else None
            row = address.value if address is not None and isinstance(address.value, dict) else {}
            descriptor = row.get('descriptor_source')
            if descriptor and descriptor.get('storage_ref'):
                accesses.append(Access(eid + '/effect:' + str(pos) + '/descriptor/read', eid, 'read',
                    descriptor['storage_ref'], descriptor.get('address_space', ''), descriptor.get('view_ref'),
                    tuple(self.substitute(v, bindings) for v in descriptor.get('offsets', ())),
                    tuple(self.substitute(v, bindings) for v in descriptor.get('extents', ())), True))
            offsets = tuple(self.substitute(v, bindings) for v in row.get('offsets', ()))
            extents = tuple(self.substitute(v, bindings) for v in row.get('extents', ()))
            exact = address is not None and address.state == 'known' and bool(offsets)
            # Unsupported pointer parameter layouts remain a bounded-storage
            # unknown access, never a scalar access to the pointer's base.
            parameters = dict(row.get('parameters', ()))
            length = parameters.get('arg:1')
            scalar_atomic_pointer = (row.get('wrapper') == 'tl.access_ptr'
                and op.semantics['opcode'].startswith('tl.atomic_')
                and length is not None and length.state == 'known'
                and integer(length.value) == 1)
            if (row.get('wrapper') not in (None, 'tl.region', 'tl.tileop.region', 'tirx.address_of')
                    and not scalar_atomic_pointer):
                exact = False
                offsets, extents = (), ()
            if not extents:
                extents = tuple(self.t.const(1, 'int32') for _ in offsets)
            effect_id = eid + '/effect:' + str(pos)
            for access_mode in ('read', 'write') if mode == 'read_write' else (mode,):
                matrix = op.semantics.get('matrix_instruction') or {}
                if (access_mode == 'read' and matrix.get('scope') == 'warpgroup'
                        and pos == matrix['fragments'][2]['pointer_argument']):
                    scale = next(p.resolved_value for p in op.operands
                                 if p.operand_id.endswith('/arg:' + str(matrix['scale_out_argument'])))
                    if scale.state == 'known' and integer(self.substitute(scale.value, bindings)) == 0:
                        continue
                accesses.append(Access(effect_id + '/' + access_mode, eid, access_mode,
                                       row.get('storage_ref'), row.get('address_space', ''),
                                       row.get('view_ref'), offsets, extents, exact))
        if op.semantics.get('memory_effects_unresolved') or op.semantics['kind'] == 'unknown':
            for mode in ('read', 'write'):
                accesses.append(Access(eid + '/opaque/' + mode, eid, mode, None, '', None, (), (), False))
        event.accesses = tuple(accesses)
        event.completion_contract = protocol_contract(op, event, self)
        return event

    def value_sources(self, op, guards=()):
        """Versioned lexical sources only. Memory is handled by access state.

        Result edges stop at the nearest registered expression operation;
        following a BufferLoad into its store would bypass the memory model.
        """
        found, seen = set(), set()

        def expression(ref, context_ref):
            token = ('expr', ref, context_ref)
            if token in seen:
                return
            seen.add(token)
            producer = self.producers.get(ref)
            if producer and producer != op.instance_id:
                found.add(producer)
                return
            expr = self.m.expressions[ref]
            if expr.symbol_ref:
                context = self.m.contexts[context_ref]
                definition(context.lexical_env.get(expr.symbol_ref))
            for _, child in expr.children:
                expression(child, context_ref)

        def definition(ref):
            if ref is None or ('def', ref) in seen:
                return
            seen.add(('def', ref))
            d = self.m.definitions[ref]
            if d.kind == 'bind' and d.rhs_ref:
                expression(d.rhs_ref, d.context_ref)
            elif d.kind not in ('store', 'publication', 'loop_exit', 'loop_carried'):
                for source in d.input_refs:
                    definition(source)
                for alternative in d.alternatives:
                    _, source = alternative
                    definition(source)

        for operand in op.operands:
            expression(operand.expr_ref, op.execution_context_ref)
        for ref, _ in guards:
            expression(ref, op.execution_context_ref)
        return found

    def actor_key(self, event):
        p = event.participants.value or {}
        from ..elections import identity
        elected = identity(p)
        if elected is not None:
            return elected
        points = p.get('exact_points')
        if points is not None:
            return (tuple(p.get('frame', ())), 'points', tuple(sorted(map(tuple, points))))
        if p.get('full_cta_when_active'):
            from itertools import product
            axes = {a['axis_id']: a for a in self.m.contexts[event.context_ref].axes}
            ranges = []
            for ref in p.get('frame', ()):
                a = axes[ref]
                lo, n = integer(a['lower'].value), integer(a['extent'].value)
                if lo is None or n is None:
                    break
                ranges.append(range(lo, lo+n))
            else:
                from math import prod
                if prod(map(len, ranges)) <= 2048:
                    return (tuple(p.get('frame', ())), 'points', tuple(product(*ranges)))
        return (tuple(p.get('frame', ())), tuple(p.get('membership_guards', ())),
                tuple(p.get('joint_guards', ())), tuple(p.get('unresolved_guards', ())))

    def executes_when_participating(self, event):
        """Consume S3 activation separately from physical membership.

        Source guards remain intact for provenance/control edges. Do not prove
        a predicate using the very path assumption being checked here.
        """
        if any(x['actual_value'] is None for x in event.inner_iterations):
            return False  # A repeated may-access is not a definite write cover.
        domain = event.participants.value or {}
        activation = domain.get('activation')
        return (activation is not None and activation.state == 'known'
                and (activation.value is True or integer(activation.value) == 1)
                and domain.get('exact_membership_when_active', False)
                and not domain.get('joint_guards'))

    def actor_covers(self, outer, inner):
        from .participation import covers
        return covers(self, outer, inner)

    def actor_overlap(self, a, b):
        pa, pb = a.participants.value, b.participants.value
        if not isinstance(pa, dict) or not isinstance(pb, dict):
            return None
        if pa.get('frame') != pb.get('frame'):
            return None
        from ..elections import identity
        a_key, b_key = identity(pa), identity(pb)
        if a_key is not None and b_key is not None:
            if a_key == b_key:
                return bool(a_key[-1])
            left, right = dict(a_key[-1]), dict(b_key[-1])
            shared = left.keys() & right.keys()
            # Complete-warp leader/complement sets are symbolic but exact.
            return any(left[w] == right[w] or left[w] == 32 or right[w] == 32 for w in shared)
        if (not pa.get('frame') and pa.get('exact_membership_when_active')
                and pb.get('exact_membership_when_active')):
            return True
        left, right = pa.get('exact_points'), pb.get('exact_points')
        if pa.get('full_cta_when_active') and right is not None:
            return bool(right)
        if pb.get('full_cta_when_active') and left is not None:
            return bool(left)
        if left is not None and right is not None:
            return bool(set(map(tuple, left)) & set(map(tuple, right)))
        if pa.get('full_cta_when_active') and pb.get('full_cta_when_active'):
            return True
        from .participation import possible_points
        left, right = possible_points(a), possible_points(b)
        if left is not None and right is not None and not left & right:
            return False
        return None

    def exclusive(self, a, b):
        # Thread and element predicates describe simultaneous subsets. Even a
        # data predicate may differ per lane. Without a uniformity proof no
        # opposite source guard eliminates a shared-memory conflict.
        return False

    def compare(self, a, b, events, *, axis=None, distance=0):
        """Compatibility view over region geometry, with directional coverage."""
        shifted = self.regions.shifted(b, events, axis, distance)
        overlap = self.regions.intersect(a, shifted, events)
        if overlap.status == 'empty':
            return 'disjoint', False
        if overlap.status == 'unknown':
            return 'unknown', False
        return 'overlap', not self.regions.subtract(a, shifted, events)
