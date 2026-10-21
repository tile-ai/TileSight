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


def interpretation_issues(progress):
    """Index recorded diagnostics, without interpreting semantics or admission."""
    rows = []

    def source_id(value):
        if isinstance(value, str):
            return value
        if isinstance(value, dict) and value.get('type') == 'SourceRef':
            return 'stmt:' + '/'.join(value['path'])
        return None

    def add(value, path, stage, source=None, occurrence=None):
        record = value if isinstance(value, dict) else {}
        sources = [source_id(s) for s in record.get('sources', ())]
        sources = [s for s in sources if s is not None]
        location = source_id(record.get('source')) or source
        rows.append({
            'stage': record.get('stage', stage), 'source': location,
            'sources': sources or ([location] if location else []),
            'occurrence': occurrence, 'evidence_path': path,
            'code': record.get('code') or record.get('rule') or record.get('category', ''),
            'message': record.get('message') or record.get('reason') or
                       (value if isinstance(value, str) else ''),
            'affected_outputs': record.get('affected_outputs'),
        })

    interruption = progress.get('interruption')
    if interruption:
        add(interruption, 'interruption', interruption.get('stage'))

    def walk(value, path, stage, source=None, occurrence=None):
        if isinstance(value, dict):
            source = source_id(value.get('source')) or source
            occurrence = value.get('occurrence', occurrence)
            for key, child in value.items():
                child_path = path + '/' + key
                if key in ('gaps', 'summary_gaps', 'requirement_gaps', 'partition_gaps', 'construction_missing') and isinstance(child, (list, tuple)):
                    for index, gap in enumerate(child):
                        add(gap, child_path + '/' + str(index), stage, source, occurrence)
                else:
                    walk(child, child_path, stage, source, occurrence)
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                walk(child, path + '/' + str(index), stage, source, occurrence)

    stages = {'source': 'source_interpretation', 'queues': 'queue_interpretation',
              'ordinary': 'ordinary_interpretation', 'projection': 'neutral_normalization'}
    for name, value in progress.get('interpretations', {}).items():
        walk(value, 'interpretations/' + name, stages.get(name))
    attribution = progress.get('target', {}).get('attribution', {})
    for name, stage in (('protocol', 'protocol_supplementation'),
                        ('source_coverage', 'protocol_supplementation'),
                        ('operand_bindings', 'ordinary_projection'),
                        ('ordinary_data', 'ordinary_projection')):
        walk(attribution.get(name), 'target/attribution/' + name, stage)
    return rows


@dataclass
class AnalysisProgress:
    stage: str = "entry"
    structure: list = field(default_factory=list)
    visits: dict = field(default_factory=dict)
    collected: dict = field(default_factory=dict)
    interpretations: dict = field(default_factory=dict)
    target: dict = field(default_factory=dict)
    interruption: dict | None = None
    _source_positions: dict = field(default_factory=dict, repr=False)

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

    @staticmethod
    def _source_node(node, occurrence, order):
        ranges = node.domain.expression_context.ranges
        bounds = [{"axis": index, "source": axis.source.node_id,
                       "min": fact(ranges[axis.variable].min),
                       "extent": fact(ranges[axis.variable].extent)}
                      for index, axis in enumerate(node.domain.axes) if axis.variable in ranges]
        return {"source": node.source.node_id, "kind": node.kind,
                          "occurrence": list(occurrence), "order": order,
                          "status": node.interpretation_status,
                          "domain": fact(node.domain),
                          "effective_ranges": bounds,
                          "gaps": list(node.gaps), "axes": fact(node.domain.axes),
                          "predicates": fact(node.domain.predicates),
                          "introduced_axis": fact(node.introduced_axis),
                          "selection": fact(node.selection)}

    def source_occurrence(self, node, occurrence, state):
        """Detached actual visit prefix; never evaluates unvisited successors."""
        if state not in ('entered', 'completed', 'interrupted'):
            raise ValueError("unknown source visit state")
        source = self.interpretations.setdefault('source', {'nodes': [], 'gaps': [],
                                                          'traversal_complete': False})
        position = self._source_positions.get(occurrence)
        if state == 'entered':
            if position is not None:
                raise RuntimeError("source diagnostic occurrence entered twice")
            position = len(source['nodes'])
            self._source_positions[occurrence] = position
            source['nodes'].append(None)
        elif position is None:
            raise RuntimeError("source diagnostic occurrence was not entered")
        row = self._source_node(node, occurrence, position)
        row['visit_state'] = state
        source['nodes'][position] = row

    def source_interpretation(self, root, reasons=()):
        nodes = []
        def walk(node, occurrence=()):
            nodes.append(self._source_node(node, occurrence, len(nodes)))
            for index, (role, child) in enumerate(node.children):
                walk(child, occurrence + ((index, role),))
        walk(root)
        self._source_positions.clear()
        self.interpretations["source"] = {"nodes": nodes, "gaps": fact(reasons),
                                          "traversal_complete": True}

    def projection(self, lowered):
        self.interpretations["projection"] = {
            "gaps": fact(lowered.gaps), "products": fact(lowered.product_keys),
            "pending_effects": fact(lowered.pending_effects),
            "structural_events": fact(lowered.events), "metadata": fact(lowered.metadata),
            "cta_swizzle": fact(lowered.cta_swizzle)}
        self.interpretations["projection"]["construction_missing"] = fact(lowered.construction_missing)

    def target_snapshot(self, **values):
        self.target.update(fact(values))

    def payload(self):
        payload = deepcopy({
            "stage": self.stage, "interruption": self.interruption,
            "source_structure": [
                {**row, "collection_state": self.visits.get(row["source"], "unvisited")}
                for row in self.structure],
            "collected": self.collected, "interpretations": self.interpretations,
            "target": self.target,
            "diagnostic_only": True,
        })
        payload['issues'] = interpretation_issues(payload)
        return payload
