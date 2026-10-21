"""Detached diagnostic checkpoints; never an executable alternate program."""
from dataclasses import dataclass, field, fields, is_dataclass
from copy import deepcopy
from collections.abc import Mapping


def fact(value):
    """Project facts to JSON values without retaining interpreter contexts."""
    if value is None:
        return None
    # Native FFI strings can subclass str while owning a native handle.
    # Retaining/deepcopying the subclass is not a detached JSON snapshot.
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int.__int__(value)
    if isinstance(value, float):
        return float.__float__(value)
    native = type(value).__module__.startswith(("tvm.", "tvm_ffi.", "tilelang."))
    if isinstance(value, Mapping) or native and type(value).__name__ == "Map":
        pairs = list(value.items())
        if all(isinstance(k, str) for k, _ in pairs):
            return {str.__str__(k): fact(v) for k, v in pairs}
        return {"mapping_entries": [{"key": fact(k), "value": fact(v)} for k, v in pairs]}
    if isinstance(value, (tuple, list, set, frozenset)) or native and type(value).__name__ == "Array":
        return [fact(v) for v in value]
    if is_dataclass(value):
        return {"type": type(value).__name__, **{
            f.name: fact(getattr(value, f.name)) for f in fields(value)
            if f.name not in ("expression_context", "statement", "syntax")}}
    # Only the known expression printer is used. In particular, compiler
    # layouts and runtime objects must not invoke arbitrary native printers.
    if any(c.__name__ == "PrimExpr" and c.__module__.startswith("tvm.")
           for c in type(value).__mro__):
        return {"expression": fact(str(value)), "dtype": fact(str(value.dtype))}
    return {"opaque_type": type(value).__module__ + "." + type(value).__name__,
            "interpretation": "not serialized"}


SEMANTIC_STAGES = frozenset((
    "source_initialization", "source_collection", "source_interpretation",
    "queue_interpretation", "ordinary_interpretation", "neutral_normalization",
    "target_emission", "target_attribution", "protocol_supplementation",
    "ordinary_projection",
))


@dataclass
class AnalysisProgress:
    stage: str = "entry"
    structure: list = field(default_factory=list)
    visits: dict = field(default_factory=dict)
    collected: dict = field(default_factory=dict)
    interpretations: dict = field(default_factory=dict)
    target: dict = field(default_factory=dict)
    interruption: dict | None = None

    def enter(self, stage):
        self.stage = stage

    def source_tree(self, root):
        self.structure = []

        def walk(node):
            self.structure.append({
                "source": node.source.node_id, "kind": node.kind,
                "attributes": {k: fact(v) for k, v in node.attributes},
                "children": [{"role": role, "source": child.source.node_id}
                             for role, child in node.children],
            })
            for _, child in node.children:
                walk(child)
        walk(root)

    def visit(self, source, state):
        self.visits[source.node_id] = state

    def interrupt(self, diagnostic, source=None):
        if self.interruption is None:
            self.interruption = {"stage": self.stage,
                                 "source": None if source is None else source.node_id,
                                 **fact(diagnostic)}

    def collect(self, walker):
        collector = getattr(walker, "event_collector", None)
        if collector is None:
            return
        self.collected = {
            "events": [
                {"event_id": event.event_id, "source": event.source.node_id,
                 "event": fact(event),
                 "finalized": event.event_id in collector.original_products}
                for event in collector.events],
            "barrier_declarations": fact(collector.declarations),
        }
        for event in collector.events:
            self.visits.setdefault(event.source.node_id,
                                   "event_finalized" if event.event_id in collector.original_products
                                   else "event_reserved")

    def interpretation(self, name, data):
        # Only existing results are projected: no new inference or context copy.
        if name == "source":
            self.source_interpretation(data.root, data.reasons)
            return
        elif name == "queues":
            value = {"gaps": fact(data.gaps), "bindings": fact(data.bindings),
                     "requirements": fact(data.requirements.requirements),
                     "requirement_gaps": fact(data.requirements.gaps)}
        else:
            value = {"gaps": fact(data.gaps), "summary_gaps": fact(data.summary.gaps),
                     "cells": fact(data.summary.cells)}
        self.interpretations[name] = value

    def source_interpretation(self, root, reasons=()):
        nodes = []
        def walk(node, occurrence=()):
            ranges = node.domain.expression_context.ranges
            bounds = [{"axis": index, "source": axis.source.node_id,
                       "min": fact(ranges[axis.variable].min),
                       "extent": fact(ranges[axis.variable].extent)}
                      for index, axis in enumerate(node.domain.axes) if axis.variable in ranges]
            nodes.append({"source": node.source.node_id, "kind": node.kind,
                          "occurrence": list(occurrence), "order": len(nodes),
                          "status": node.interpretation_status,
                          "domain": fact(node.domain),
                          "effective_ranges": bounds,
                          "gaps": list(node.gaps), "axes": fact(node.domain.axes),
                          "predicates": fact(node.domain.predicates)})
            for index, (role, child) in enumerate(node.children):
                walk(child, occurrence + ((index, role),))
        walk(root)
        self.interpretations["source"] = {"nodes": nodes, "gaps": fact(reasons)}

    def projection(self, lowered):
        self.interpretations["projection"] = {
            "gaps": fact(lowered.gaps), "products": fact(lowered.product_keys),
            "pending_effects": fact(lowered.pending_effects),
            "structural_events": fact(lowered.events), "metadata": fact(lowered.metadata),
            "cta_swizzle": fact(lowered.cta_swizzle)}

    def target_snapshot(self, **values):
        self.target.update(fact(values))

    def payload(self):
        return deepcopy({
            "stage": self.stage, "interruption": self.interruption,
            "source_structure": [
                {**row, "collection_state": self.visits.get(row["source"], "unvisited")}
                for row in self.structure],
            "collected": self.collected, "interpretations": self.interpretations,
            "target": self.target,
            "diagnostic_only": True,
        })
