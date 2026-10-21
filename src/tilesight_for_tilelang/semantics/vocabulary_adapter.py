"""Operation extraction from interpreted invocations; no structural traversal.

This internal migration seam does not project target loops or select a second
public parser. Registry mutations deliberately retain the existing vocabulary
semantics; a failed invocation interrupts collection, never emits a full target.
"""

from contextlib import contextmanager
from dataclasses import dataclass

from ..errors import Refusal
from .contracts import ElementDefinition
from .dependencies.evaluation_scope import binding_context, scope_for
from .dependencies.domains import domain_gaps
from .dependencies.regions import _integer, _same
from .source_loops import source_loop


_MISSING = object()
_ELEMENTS = {"serial_element": "serial", "parallel_element": "parallel"}


@dataclass(frozen=True)
class InvocationFrame:
    actor: object
    lanes: tuple
    attributes: dict


class VocabularyAdapter:
    """Leaf/scope callbacks invoked by the sole recursive collection lifecycle."""

    def __init__(self, vocabulary):
        from .element_loops import ElementLoopClassifier
        from .definitions import DefinitionProjection
        self.vocabulary = vocabulary
        self.classify_loop = ElementLoopClassifier(vocabulary._control_store)
        self.launch_axes = {}
        self.axis_names = {}
        self.definitions = []
        self.gaps = []
        self.definition_inventory = None
        self.values = DefinitionProjection()
        vocabulary.value_definitions = self.values

    def _name(self, axis):
        if axis.variable not in self.axis_names:
            stem = axis.variable.name
            name, suffix = stem, 1
            while name in self.axis_names.values():
                name, suffix = "%s_%d" % (stem, suffix), suffix + 1
            self.axis_names[axis.variable] = name
        return self.axis_names[axis.variable]

    def _register_axis(self, node):
        axis = node.introduced_axis
        if axis is not None:
            self._name(axis)
            if axis.physical_tag:
                previous = self.launch_axes.get(axis.physical_tag)
                if previous is not None and (
                        not _same(previous.variable, axis.variable) or
                        (previous.start, previous.extent) != (axis.start, axis.extent)):
                    raise Refusal("VOCABULARY_DOMAIN_UNSUPPORTED",
                                  "multiple declarations for physical axis " + axis.physical_tag)
                self.launch_axes[axis.physical_tag] = axis

    def frame(self, node, domain, ancestors):
        """Convert recorded facts; never reevaluate a source condition/header."""
        from tilelang import tvm
        t = tvm.tirx
        context = domain.expression_context.fork()
        if "conditional_domain_not_rectangular" in domain_gaps(domain):
            raise Refusal("VOCABULARY_DOMAIN_UNSUPPORTED",
                          "residual activation predicate has no exact participation box")
        axes = domain.axes
        physical = [axis for axis in axes if axis.execution == "thread"]
        for axis in physical:
            if axis.physical_tag == "threadIdx.x":
                continue
            bounds = context.ranges.get(axis.variable)
            if (axis.physical_tag not in ("threadIdx.y", "threadIdx.z")
                    or (axis.start, axis.extent) != (0, 1) or bounds is None
                    or (_integer(bounds.min), _integer(bounds.extent)) != (0, 1)):
                raise Refusal("VOCABULARY_DOMAIN_UNSUPPORTED",
                              "operation vocabulary requires x threads with singleton y/z axes")
        actor = None
        thread = next((axis for axis in physical if axis.physical_tag == "threadIdx.x"), None)
        if thread is not None:
            bounds = context.ranges.get(thread.variable)
            start = _integer(bounds.min) if bounds is not None else None
            count = _integer(bounds.extent) if bounds is not None else None
            if start is None or count is None:
                raise Refusal("VOCABULARY_DOMAIN_UNSUPPORTED", "thread participation range is not constant")
            if (start, count) != (thread.start, thread.extent):
                actor = (start, start + count)

        lanes, lane_coordinates = [], []
        for axis in axes:
            if axis.execution not in _ELEMENTS:
                continue
            bounds = context.ranges.get(axis.variable)
            start = _integer(bounds.min) if bounds is not None else None
            count = _integer(bounds.extent) if bounds is not None else None
            if start is None or count is None:
                raise Refusal("VOCABULARY_DOMAIN_UNSUPPORTED", "element participation range is not constant")
            lane = axis.variable
            if start:
                lane = t.Var(axis.variable.name + "_lane", axis.variable.dtype)
                context.bind_range(lane, tvm.ir.Range.from_min_extent(0, count))
                # Scratch address normalization, not a new source definition.
                context.vmap[axis.variable] = lane + t.IntImm(axis.variable.dtype, start)
                lane_coordinates.append((axis.variable, lane, start, count))
            lanes.append((lane, count, _ELEMENTS[axis.execution]))

        loops, loop_sites = [], []
        for parent in ancestors:
            axis = parent.introduced_axis
            if axis is None or axis.physical_tag or parent.syntax is None:
                continue
            selected = parent.selection
            execution = ("selected_slot" if selected is not None else
                         "element_" + _ELEMENTS[axis.execution]
                         if axis.execution in _ELEMENTS else axis.execution)
            loops.append(source_loop(parent.syntax, axis.start, axis.extent, execution,
                                     selected.value if selected is not None else None))
            if execution == "temporal":
                loop_sites.append((parent.syntax, axis.start))

        # Every recursive choice appends one checked predicate to its domain.
        # The occurrence path supplies the original role without selecting it again.
        choices = [step for step in node.order if step.kind == "choice"]
        owners = {parent.source: parent for parent in ancestors if parent.kind == "branch"}
        if len(choices) > len(domain.predicates):
            raise RuntimeError("choice path has no recorded predicate")
        guards = []
        checked = domain.predicates[len(domain.predicates) - len(choices):] if choices else ()
        for step, predicate in zip(choices, checked):
            owner = owners.get(step.scope)
            if owner is None or step.value not in ("then", "else"):
                raise RuntimeError("choice path has no source branch owner")
            raw = owner.syntax.attribute("condition")
            guards.append((raw if step.value == "then" else t.Not(raw), predicate))

        grid_axes = [axis for axis in axes if axis.physical_tag and axis.physical_tag.startswith("blockIdx.")]
        temporal = [axis for axis in axes if axis.execution == "temporal"]
        attrs = {
            "env": context, "_source": node.source, "current_source_event": None,
            "grid": [(a.variable, self._name(a), a.extent) for a in grid_axes],
            "grid_tags": {a.variable: a.physical_tag for a in grid_axes},
            "thread_var": thread.variable if thread else None,
            "thread_extent": thread.extent if thread else None, "thread_select": None,
            "path_predicates": tuple(domain.predicates), "_source_guards": tuple(guards),
            "_access_predicate": None, "_access_guards": (), "_element_guards": (),
            "loop_stack": [a.variable for a in temporal],
            "loop_vars": {a.variable: self._name(a) for a in temporal},
            "loop_extents": {a.variable: a.extent for a in temporal},
            "loop_sites": loop_sites, "source_loop_context": tuple(loops),
            "_invocation_evaluation_scope": scope_for(domain),
            "lane_origin": {},
            "_lane_coordinates": tuple(lane_coordinates),
        }
        return InvocationFrame(actor, tuple(lanes), attrs)

    @contextmanager
    def installed(self, node, domain, ancestors):
        w = self.vocabulary
        try:
            self._register_axis(node)
            frame = self.frame(node, domain, ancestors)
        except Refusal as error:
            self.gaps.append((node.source, error.code))
            progress = getattr(w, "progress", None)
            if progress is not None:
                progress.visit(node.source, "interrupted")
                progress.interrupt(error.payload(), node.source)
            raise
        saved = {key: getattr(w, key, _MISSING) for key in frame.attributes}
        try:
            for key, value in frame.attributes.items():
                setattr(w, key, value)
            yield frame
        finally:
            for key, value in saved.items():
                if value is _MISSING:
                    delattr(w, key)
                else:
                    setattr(w, key, value)

    @contextmanager
    def scope(self, node, domain, ancestors):
        w = self.vocabulary
        if node.kind == "binding":
            raise RuntimeError("binding invocations require the binding callback")
        with self.installed(node, domain, ancestors) as frame:
            # Finish scope-owned evidence before entering any descendant.
            with w._collection_site(node.syntax, frame.actor, [], lanes=frame.lanes, force=True) as event_id:
                if node.kind == "block":
                    w._block_declarations(node.syntax, frame.actor)
                elif node.kind == "block_realize":
                    w._block_predicate(node.syntax, frame.actor)
            yield

    def binding(self, node, domain, ancestors):
        """Own a definition event at capture time, before its lexical body.

        Value materialization is attached here, never by publishing into an
        event which the declaration-only scope hook has already finalized.
        """
        if node.kind != "binding":
            raise RuntimeError("non-binding sent to the binding vocabulary")
        w, output = self.vocabulary, []
        if self.definition_inventory is None:
            from .definitions import DefinitionInventory
            self.definition_inventory = DefinitionInventory(ancestors[0].syntax if ancestors else node.syntax)
        record = value = None
        with self.installed(node, domain, ancestors) as frame:
            with w._collection_site(node.syntax, frame.actor, output,
                                    lanes=frame.lanes, force=True) as event_id:
                if node.binding_output is not None:
                    record = ElementDefinition(
                        node.syntax.statement, binding_context(node), node.binding_output.definition,
                        frame.lanes, node.source, w._event_domain(frame.actor, frame.lanes),
                        scope_for(domain), event_id)
                    self.definitions.append(record)
                    if any(use.role == "value" for use in self.definition_inventory.terminal_uses(
                            node.binding_output.variable)):
                        from .materialization import materialize_expression
                        value = materialize_expression(w, None, node.syntax.statement.value,
                                                       list(frame.lanes), frame.actor, output, capture=True)
                else:
                    self.gaps.extend((node.source, gap) for gap in node.gaps)
            if value is not None:
                self.values.publish(record, value, output)
        return event_id

    def leaf(self, node, domain, ancestors):
        w, output = self.vocabulary, []
        with self.installed(node, domain, ancestors) as frame:
            with w._collection_site(node.syntax, frame.actor, output, lanes=frame.lanes) as event_id:
                if node.kind == "evaluate":
                    w._evaluate(node.syntax.statement.value, frame.actor, output)
                elif node.kind == "store":
                    w._check_store(node.syntax.statement, frame.actor, source=node.source, lanes=frame.lanes)
                    w._store_work(node.syntax.statement, frame.actor, output, lanes=frame.lanes)
                else:
                    raise RuntimeError("non-leaf sent to operation vocabulary")
            return event_id
