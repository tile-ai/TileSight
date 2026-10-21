"""Scoped domains and occurrence order; no writer/WS resolver or source flattening.

Invocation extraction is supplied by the caller; the existing StatementNode
tree remains the sole structural input.
"""

from dataclasses import replace
from contextlib import ExitStack

from ...errors import Refusal
from ..context import ExpressionContext
from ..contracts import BindingOutput, EffectiveDomain, ExecutionAxis, OccurrenceOrder, RecursiveNode
from ..structure import WS_SCOPE_ATTRIBUTE, P0_SCOPE_ATTRIBUTES
from .domains import (constant as _constant, domain_gaps, fork as _fork,
                      partition, capture_value, restrict, with_range as _range)
from .participation import THREAD_TAGS, measure_domain
from .regions import _same
from . import recurrences, scalars, selectors
from .evaluation_scope import scope_for
from ..dispatch import SWIZZLE_ATTRIBUTE, decode_swizzle


CTA_TAGS = ('blockIdx.x', 'blockIdx.y', 'blockIdx.z')
DEFERRED_BLOCK_KEYS = ('layout_map', 'barrier_init')


def _tir():
    from tilelang import tvm
    return tvm, tvm.tirx


def root_domain(context=None):
    return EffectiveDomain((context or ExpressionContext({})).fork())


def enter_axis(domain, axis):
    nested = _range(domain, axis.variable, axis.start, axis.extent)
    if axis.execution == "temporal":
        nested.expression_context.temporal_vars.add(axis.variable)
    return replace(nested, axes=domain.axes + (axis,))


def interpret(tree, leaf=None, *, domain=None, classify_loop=None, lifecycle=None,
              checkpoint=None, structure_only=False):
    """Visit one symbolic body per loop; leaf(node, effective_domain) -> products.

    ``leaf`` receives a private snapshot and the original source occurrence.
    It must not mutate that context or interpret child structure again. Serial
    loops need explicit classification; a raw serial For is otherwise temporal.
    Production uses ``lifecycle(entry, ancestors)`` instead of ``leaf``. It
    registers facts at entry and retains lexical registration until exit;
    neither hook interprets children. Checkpoints observe actual occurrences.
    """
    if leaf is not None and lifecycle is not None:
        raise TypeError("choose one invocation extractor")
    if structure_only and any(hook is not None for hook in (leaf, lifecycle, classify_loop)):
        raise TypeError("structure-only traversal cannot invoke semantic hooks")
    tvm, t = _tir()
    initial = domain or root_domain()
    ancestors = []

    def bind(node, current):
        nested = _fork(current)
        value = node.attribute('value')
        variable = node.attribute('var')
        if str(variable.dtype)=='handle':
            # Retain lexical address provenance for the existing escape
            # inventory only. This does not interpret pointer values/regions.
            nested.expression_context.vmap[variable]=t.stmt_functor.substitute(
                value,current.expression_context.vmap)
            nested.expression_context.definitions[variable]=None
            return replace(nested,expression_context=scalars.evaluation_exit(node,nested.expression_context,(value,)),
                gaps=nested.gaps+('pointer_binding_retained_for_escape_inventory',)), None
        bound, reason = capture_value(value, current)
        if reason:
            return replace(nested,expression_context=scalars.evaluation_exit(node,nested.expression_context,(value,)),
                gaps=nested.gaps + ('lexical_value_not_interpreted:' + reason,)), None
        nested.expression_context.bind_value(variable, bound,
            evaluation_scope=scope_for(current), provenance=value)
        return nested, BindingOutput(variable, nested.expression_context.definitions[variable])

    def scope_gaps(node,current):
        """One admission classification shared by visit and may-effect inventory."""
        kind=node.kind
        if kind=='block_realize':
            if node.attribute('iter_values'):return ('block_iterator_binding_not_interpreted',)
            if _constant(node.attribute('predicate'),current) not in (0,1):
                return ('block_predicate_not_interpreted',)
        elif kind=='block':
            if (node.attribute('iter_vars') or node.attribute('match_buffers') or
                    any(role=='init' for role,_ in node.children)):
                return ('block_execution_binding_not_interpreted',)
            return tuple('block_annotation_not_interpreted:'+str(key)
                for key in node.attribute('annotations') if str(key) not in DEFERRED_BLOCK_KEYS)
        elif kind=='attribute':
            key=node.attribute('attr_key')
            if structure_only and key in P0_SCOPE_ATTRIBUTES:
                return ()
            if key == SWIZZLE_ATTRIBUTE:
                return ()  # Scoped coordinate metadata is consumed after body interpretation.
            if key == WS_SCOPE_ATTRIBUTE:
                # Compiler role metadata, not a condition: TileLang emits
                # value=0 here. The body's predicates define participation.
                return ()
            if key=='thread_extent':
                binding=node.attribute('node')
                if not isinstance(binding,t.IterVar):return ('physical_binding_not_interpreted',)
                start=_constant(binding.dom.min,current) if binding.dom is not None else 0
                return physical_axis(node,current,binding.var,binding,start,
                                     _constant(node.attribute('value'),current))[1]
            if key in ('tl.assume','warp_specialize'):
                if structure_only and key == 'tl.assume':
                    # This annotation declares an assumption, not a runtime
                    # branch. Retain it without claiming its truth or using it
                    # to narrow execution; unknown value does not hide the body.
                    return ()
                value=node.attribute('node') if key=='tl.assume' else node.attribute('value')
                return () if _constant(value,current)==1 else ('attribute_condition_not_interpreted:'+key,)
            return ('structure_not_interpreted:'+kind,)
        elif kind=='loop':
            return loop_axis(node,current)[1]
        elif structure_only and kind == 'declaration':
            return ()
        elif kind not in ('sequence','branch','binding','store','evaluate'):
            return ('structure_not_interpreted:'+kind,)
        return ()

    def potential_effects(node,current):
        buffers=scalars.effects(node,current.expression_context)
        probe=replace(current,expression_context=scalars.invalidate(
            current.expression_context,buffers,'potential_loop_scalar_effect'))
        def opaque(source):
            # Only syntactically dead branches/loops are pruned by inventory.
            if source.kind=='loop' and isinstance(source.attribute('extent'),t.IntImm) and int(source.attribute('extent'))==0:
                return False
            if source.kind=='branch' and isinstance(source.attribute('condition'),t.IntImm):
                role='then' if int(source.attribute('condition')) else 'else'
                return any(opaque(child) for name,child in source.children if name==role)
            if scope_gaps(source,probe):return True
            return any(opaque(child) for _,child in source.children)
        unknown_scope=opaque(node)
        if unknown_scope:
            buffers=tuple({**current.expression_context.scalar_buffers,
                           **{b.data:b for b in buffers}}.values())
        return buffers,unknown_scope

    def retained(node, current, path):
        if structure_only:
            # Syntax retained beneath an uninterpreted scope is not an execution
            # snapshot. Do not leak parent constants/ranges into unknown scope.
            current = EffectiveDomain(ExpressionContext({}),
                gaps=('enclosing_structure_not_interpreted',))
        return RecursiveNode(node.kind, node.source, current,
            tuple((role, retained(child, current, path)) for role, child in node.children),
            order=path, gaps=('enclosing_structure_not_interpreted',),syntax=node,
            interpretation_status='retained')

    def physical_axis(node, current, variable, binding, start, extent):
        if not isinstance(binding, t.IterVar) or str(binding.thread_tag) not in THREAD_TAGS + CTA_TAGS:
            return None, ('physical_binding_not_interpreted',)
        if not _same(variable, binding.var):
            return None, ('physical_binding_variable_mismatch',)
        if start is None or extent is None or extent < 0:
            return None, ('physical_binding_range_not_interpreted',)
        if start != 0:
            return None, ('physical_axis_origin_not_interpreted',)
        if binding.dom is not None and (
                _constant(binding.dom.min,current) != start or
                _constant(binding.dom.extent,current) != extent):
            return None, ('physical_binding_domain_mismatch',)
        tag = str(binding.thread_tag)
        if any(a.physical_tag == tag for a in current.axes):
            return None, ('duplicate_physical_axis',)
        if any(_same(a.variable,variable) for a in current.axes):
            return None, ('duplicate_execution_axis',)
        execution = 'coherent_parameter' if tag in CTA_TAGS else 'thread'
        return ExecutionAxis(node.source,variable,start,extent,execution,tag), ()

    def loop_axis(node,current):
        variable=node.attribute('loop_var')
        start=_constant(node.attribute('min'),current)
        extent=_constant(node.attribute('extent'),current)
        binding=node.attribute('thread_binding')
        if binding is not None or node.attribute('kind')==t.ForKind.THREAD_BINDING:
            return physical_axis(node,current,variable,binding,start,extent)
        execution=classify_loop(node, _fork(current)) if classify_loop else (
            'parallel_element' if node.attribute('kind')==t.ForKind.PARALLEL else 'temporal')
        if execution not in ('serial_element','parallel_element','temporal','thread'):
            return None,('loop_execution_class_uninterpreted',)
        if start is None or extent is None or extent<0:
            return None,('loop_domain_not_constant_in_slice1',)
        return ExecutionAxis(node.source,variable,start,extent,execution),()

    def launch_domain(current, axis):
        """Preserve a selected CTA without changing its declared coordinate axis."""
        begin,end = axis.start,axis.start+axis.extent
        bounds = current.expression_context.ranges.get(axis.variable)
        if bounds is not None:
            selected_begin = _constant(bounds.min,current)
            selected_count = _constant(bounds.extent,current)
            if selected_begin is None or selected_count is None or selected_count < 0:
                return None, ('cta_selection_range_not_interpreted',)
            begin,end = max(begin,selected_begin),min(end,selected_begin+selected_count)
        if axis.variable in current.expression_context.vmap:
            value = _constant(axis.variable,current)
            if value is None:
                return None, ('cta_selection_value_not_interpreted',)
            begin,end = max(begin,value),min(end,value+1)
        empty = end <= begin
        begin = max(axis.start,min(begin,axis.start+axis.extent))
        nested = _range(current,axis.variable,begin,0 if empty else end-begin)
        return replace(nested,axes=current.axes+(axis,)), ()

    def thread_body(node, current, path, axis, occurrence, nested):
        if axis.extent > 1:
            nested=replace(nested,expression_context=scalars.invalidate(
                nested.expression_context,potential_effects(node.child('body'),nested)[0],
                'participant_entry_value_not_uniform'))
        body,exit_context=visit(node.child('body'),nested,
            path + (OccurrenceOrder('parallel',node.source,axis.variable),),
            occurrence + ((0,'body'),))
        return ('body',body),(),scalars.export(current.expression_context,exit_context)

    def visit(node, current, path, occurrence=()):
        """Keep registration open while the unique semantic visitor runs children."""
        header = None
        with ExitStack() as stack:
            def activate(entry):
                nonlocal header
                if header is not None:
                    raise RuntimeError("source occurrence entered twice")
                header = entry
                if checkpoint is not None:
                    checkpoint(entry, occurrence, 'entered')
                publication = (stack.enter_context(lifecycle(entry, tuple(ancestors)))
                               if lifecycle is not None else None)
                ancestors.append(entry)
                stack.callback(ancestors.pop)
                return publication
            try:
                result, outgoing = visit_body(node, current, path, occurrence, activate)
                if header is None:
                    raise RuntimeError("source occurrence has no entry")
                # Registration cleanup must succeed before reporting completion.
                stack.close()
            except Refusal as error:
                if not structure_only:
                    if checkpoint is not None and header is not None:
                        checkpoint(header, occurrence, 'interrupted')
                    raise
                # This boundary records unavailable structural interpretation,
                # not kernel validity. Preserve every descendant as syntax.
                result = RecursiveNode(node.kind, node.source, current,
                    tuple((role, retained(child, current, path)) for role, child in node.children),
                    order=path, syntax=node, interpretation_status='reached_unresolved',
                    gaps=('structure_context_unresolved:' + error.code + ':' + error.message,))
                outgoing = scalars.invalidate(current.expression_context,
                    current.expression_context.scalar_buffers.values(), 'uninterpreted_scope_scalar_effect')
                if header is None:
                    activate(result)
                stack.close()
            except BaseException:
                if checkpoint is not None and header is not None:
                    checkpoint(header, occurrence, 'interrupted')
                raise
            if checkpoint is not None:
                checkpoint(result, occurrence, 'completed')
            return result, outgoing

    def visit_body(node, current, path, occurrence, activate):
        children, products, gaps, measure, selection = [], (), (), None, None
        event_ids = ()
        status = 'interpreted'
        binding_output = None
        introduced_axis = None
        cta_swizzle = None
        outgoing=current.expression_context.fork()
        kind = node.kind
        def entry(entry_kind=None):
            nonlocal products, event_ids
            header = RecursiveNode(entry_kind or kind, node.source, current, order=path,
                gaps=tuple(dict.fromkeys(gaps + domain_gaps(current))), measure=measure,
                syntax=node, interpretation_status=status, binding_output=binding_output,
                introduced_axis=introduced_axis, cta_swizzle=cta_swizzle, selection=selection)
            publication = activate(header)
            if publication is not None:
                products, event_ids = publication.products, publication.event_ids
        def wrapped(nested, excluded=()):
            result=[]
            state=nested.expression_context
            for index,(role,child) in enumerate(node.children):
                parsed,state=visit(child,replace(nested,expression_context=state.fork()),path,
                                   occurrence + ((index,role),))
                result.append((role,parsed))
            return result,scalars.export(current.expression_context,state,excluded=excluded)

        def physical_body(axis):
            nonlocal gaps, status, outgoing
            nested,gaps = (launch_domain(current,axis) if axis.physical_tag in CTA_TAGS
                           else (enter_axis(current,axis),()))
            if gaps:
                status = 'reached_unresolved'
                entry()
                return
            entry()
            body,gaps,outgoing = thread_body(node,current,path,axis,occurrence,nested)
            children.append(body)

        if current.empty:
            status = 'empty'
            entry()
            children=[(role,visit(child,_fork(current),path,occurrence+((index,role),))[0])
                      for index,(role,child) in enumerate(node.children)]
            return RecursiveNode(kind,node.source,current,tuple(children),(),path,
                                 domain_gaps(current),None,node,
                                 interpretation_status='empty'),outgoing
        axis_info = loop_axis(node,current) if kind == 'loop' else None
        gaps = axis_info[1] if axis_info is not None else scope_gaps(node,current)
        if gaps:
            status = 'reached_unresolved'
            entry()
            children=[(role,retained(child,current,path)) for role,child in node.children]
            outgoing=scalars.invalidate(current.expression_context,
                current.expression_context.scalar_buffers.values(),'uninterpreted_scope_scalar_effect')
        elif kind == 'block_realize':
            entry()
            nested=_fork(current,empty=_constant(node.attribute('predicate'),current)==0)
            children,outgoing=wrapped(nested)
        elif kind == 'block':
            keys = tuple(str(key) for key in node.attribute('annotations'))
            gaps = tuple('block_effect_deferred:'+key for key in keys)
            entry()
            children,outgoing = wrapped(_fork(current),
                excluded=tuple(b.data for b in node.attribute('alloc_buffers')))
        elif structure_only and kind == 'declaration':
            entry()
            if node.children:
                buffer = node.attribute('buffer')
                children,outgoing = wrapped(_fork(current), excluded=(buffer.data,))
        elif kind == 'sequence':
            entry()
            sequence_context = _fork(current)
            for position, (role, child) in enumerate(node.children):
                child_path = path + (OccurrenceOrder('sequence', node.source, position),)
                parsed,child_exit=visit(child,_fork(sequence_context),child_path,
                                        occurrence+((position,role),))
                children.append((role,parsed))
                if child.kind == 'binding' and not child.children:
                    sequence_context=replace(sequence_context,expression_context=child_exit.fork(),
                        gaps=tuple(dict.fromkeys(sequence_context.gaps+parsed.gaps)))
                else:
                    sequence_context=replace(sequence_context,expression_context=scalars.export(
                        sequence_context.expression_context,child_exit))
            # Standalone TIRx allocations live through the remaining sequence,
            # not beyond its lexical exit. Nested scopes export themselves.
            # DeclBuffer may alias outer storage and is not a new allocation.
            allocations = (tuple(child.attribute('buffer').data
                for _,child in node.children
                if child.kind == 'declaration' and not child.children
                and type(child.statement).__name__ == 'AllocBuffer')
                if structure_only else ())
            outgoing=scalars.export(current.expression_context,sequence_context.expression_context,
                                    excluded=allocations)
        elif kind == 'loop':
            axis,gaps=axis_info
            introduced_axis = axis
            if axis.physical_tag:
                physical_body(axis)
            else:
                nested = enter_axis(current, axis)
                affected,opaque=potential_effects(node.child('body'),nested)
                probe=replace(nested,expression_context=scalars.invalidate(
                    nested.expression_context,affected,'selector_may_modify_control'))
                selection=(None if structure_only else
                           selectors.recognize(node,axis,current,probe,opaque_scope=opaque))
                if selection is not None:
                    entry('selector')
                    nested=replace(_fork(current),selections=current.selections+(selection,))
                    nested.expression_context.vmap[axis.variable]=selection.value
                    nested.expression_context.definitions[axis.variable]=None
                    body,child_exit=visit(node.child('body'),nested,path,occurrence+((0,'body'),))
                    outgoing=scalars.export(current.expression_context,child_exit)
                    return RecursiveNode('selector',node.source,current,(('body',body),),
                        order=path,syntax=node,selection=selection,
                        interpretation_status='interpreted',introduced_axis=axis,
                        event_ids=event_ids),outgoing
                entry()
                proofs=()
                if axis.extent > 1:
                    nested=replace(nested,expression_context=scalars.invalidate(
                        nested.expression_context,affected,
                        'loop_entry_requires_recurrence'))
                    state,proofs=recurrences.prepare(node,axis,current,nested,opaque_scope=opaque)
                    nested=replace(nested,expression_context=state)
                order_kind = 'serial' if axis.execution in ('serial_element', 'temporal') else 'parallel'
                body,child_exit=visit(node.child('body'),nested,
                    path + (OccurrenceOrder(order_kind,node.source,axis.variable),),
                    occurrence+((0,'body'),))
                children.append(('body',body))
                if axis.extent:
                    outgoing=scalars.export(current.expression_context,child_exit)
                    outgoing,recurrence_gaps=recurrences.finish(proofs,axis,nested,child_exit,outgoing)
                    gaps+=recurrence_gaps
        elif kind == 'attribute' and node.attribute('attr_key') == 'thread_extent':
            binding = node.attribute('node')
            if isinstance(binding,t.IterVar):
                start = _constant(binding.dom.min,current) if binding.dom is not None else 0
                extent = _constant(node.attribute('value'),current)
                axis,gaps = physical_axis(node,current,binding.var,binding,start,extent)
                introduced_axis = axis
                if axis is not None:
                    physical_body(axis)
                else:
                    status = 'reached_unresolved'
                    entry()
            else:
                gaps = ('physical_binding_not_interpreted',)
                entry()
        elif kind == 'attribute' and node.attribute('attr_key') == SWIZZLE_ATTRIBUTE:
            if not structure_only:
                cta_swizzle, gaps = decode_swizzle(node)
            entry()
            children,outgoing = wrapped(_fork(current))
        elif structure_only and kind == 'attribute' and node.attribute('attr_key') in P0_SCOPE_ATTRIBUTES:
            # Structural scopes retain their metadata and lexical body; no
            # collective/copy work or completion relation is inferred here.
            entry()
            affected = scalars.effects(node, current.expression_context)
            children,outgoing = wrapped(_fork(current))
            if P0_SCOPE_ATTRIBUTES[node.attribute('attr_key')] == 'deferred_completion':
                # Export has already discarded local allocations. Keep older
                # unknown/escape evidence and include newly written scalars.
                visible = tuple(buffer for buffer in affected
                    if buffer.data in outgoing.scalar_buffers
                    and buffer.data not in outgoing.unknown_loads)
                outgoing = scalars.invalidate(outgoing, visible,
                    'async_scope_completion_value_deferred')
        elif kind == 'attribute' and node.attribute('attr_key') in ('tl.assume','warp_specialize',WS_SCOPE_ATTRIBUTE):
            entry()
            children,outgoing = wrapped(_fork(current))
        elif kind == 'branch':
            entry()
            condition = node.attribute('condition')
            evaluated=replace(current,expression_context=scalars.evaluation_exit(
                node,current.expression_context,(condition,)))
            exits=[]
            for role, predicate in (('then', condition), ('else', t.Not(condition))):
                split = partition(evaluated, predicate)
                arms = (split.domains or (_fork(evaluated, empty=True),)
                        if split.complete else split.unresolved)
                child = next((child for name, child in node.children if name == role), None)
                order = path + (OccurrenceOrder('choice', node.source, role),)
                for arm in arms:
                    if child is not None:
                        parsed,child_exit=visit(child,arm,order,occurrence+((len(children),role),))
                    else:
                        parsed=RecursiveNode('identity',node.source,arm,order=order,syntax=node,
                            interpretation_status='empty' if arm.empty else 'interpreted')
                        child_exit=arm.expression_context.fork()
                    children.append((role,parsed))
                    if not arm.empty:exits.append(child_exit)
            outgoing=scalars.merge(current.expression_context,exits)
        elif kind == 'binding':
            # A definition can own evaluated value work at this occurrence,
            # independently of whether it also has a lexical body.
            measure = None if structure_only else measure_domain(current)
            nested, binding_output = bind(node, current)
            gaps = nested.gaps
            entry()
            if node.children:
                children,outgoing = wrapped(nested)
            else:
                outgoing=nested.expression_context.fork()
        elif kind in ('store', 'evaluate'):
            # Empty domains preserve the node but never invoke executable work.
            measure = None if structure_only else measure_domain(current)
            entry()
            if not current.empty:
                if leaf is not None:
                    products = tuple(leaf(node, _fork(current)))
                if kind=='store':outgoing,gaps=scalars.store_exit(node,current)
                else:outgoing=scalars.evaluation_exit(node,current.expression_context,(node.attribute('value'),))
        else:
            gaps = ('structure_not_interpreted:' + kind,)
            status = 'reached_unresolved'
            entry()
        if gaps and not children and node.children:
            status = 'reached_unresolved'
            children = [(role, retained(child, current, path)) for role, child in node.children]
            outgoing=scalars.invalidate(current.expression_context,
                current.expression_context.scalar_buffers.values(),'uninterpreted_scope_scalar_effect')
        # Unknown structure remains visible, but its descendants are not claimed
        # to execute under a guessed context. No flattening on this route.
        return RecursiveNode(kind, node.source, current, tuple(children), products, path,
                             tuple(dict.fromkeys(gaps + domain_gaps(current))),measure,node,
                             interpretation_status=status,binding_output=binding_output,
                             introduced_axis=introduced_axis,cta_swizzle=cta_swizzle,
                             event_ids=event_ids),outgoing

    return visit(tree, initial, ())[0]


def leaves(node):
    if node.products:
        yield node
    for _, child in node.children:
        yield from leaves(child)


def precedes(left, right, left_coordinates, right_coordinates):
    """Symbolic issue order only; None means scopes cannot be compared here.

    Coordinate maps are by opaque bound Var. Parallel coordinates must match
    at every enclosing level before ordering is inherited. No thread simulation.
    """
    _, t = _tir()
    ctx = left.domain.expression_context
    # Parallel membership qualifies *all* issue order, even order contributed
    # by an enclosing serial axis or an earlier sequence position.
    la = {step.scope: step.value for step in left.order if step.kind == 'parallel'}
    ra = {step.scope: step.value for step in right.order if step.kind == 'parallel'}
    if la.keys() != ra.keys():
        return None
    participants = t.const(True, 'bool')
    for scope, var in la.items():
        other = ra[scope]
        if var not in left_coordinates or other not in right_coordinates:
            return None
        x, y = left_coordinates[var], right_coordinates[other]
        if type(x) is int: x = t.IntImm(var.dtype, x)
        if type(y) is int: y = t.IntImm(other.dtype, y)
        participants = t.And(participants, t.EQ(x, y))
    def finish(before):
        return ctx.analyzer.simplify(t.And(participants, before))
    prefix, before = t.const(True, 'bool'), t.const(False, 'bool')
    for a, b in zip(left.order, right.order):
        if a.kind != b.kind or a.scope != b.scope:
            return None
        if a.kind in ('serial', 'parallel'):
            if a.value not in left_coordinates or b.value not in right_coordinates:
                return None
            x, y = left_coordinates[a.value], right_coordinates[b.value]
            if type(x) is int: x = t.IntImm(a.value.dtype, x)
            if type(y) is int: y = t.IntImm(b.value.dtype, y)
            if a.kind == 'serial':
                before = t.Or(before, t.And(prefix, x < y))
            prefix = t.And(prefix, t.EQ(x, y))
        elif a.kind == 'sequence':
            if a.value != b.value:
                return finish(t.Or(before, prefix) if a.value < b.value else before)
        elif a.value != b.value:  # mutually conditional arms, not lexical order
            return finish(before)
    return finish(before) if len(left.order) == len(right.order) else None
