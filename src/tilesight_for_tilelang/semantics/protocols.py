"""Finite source-protocol checks over visitor facts and public Program objects.

This module does not visit statements, select lowering mechanisms, or schedule
operations. Unknown protocols are capabilities, not permission to erase waits.
"""

from dataclasses import dataclass, replace

from ..errors import Refusal
from .collector import occurrences
from .contracts import Op, LoopN, RelationEndpoint, TypedRelation
from .contracts import EffectCoverage, ProtocolResult, PipelineScheduleWitness, BoundaryProjection
from .emission import inject_relations, pipelines, resolve_slot_release


def require(condition, detail, code="SYNC_PROTOCOL_UNPROVEN"):
    if not condition:
        raise Refusal(code, detail)


def fields(snapshot):
    return dict(snapshot.fields)


def integer(value, event=None):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if type(value).__name__ in ("IntImm", "Integer"):
        return int(value)
    if event is not None:
        analyzer = _event_analyzer(event, domain(event))
        resolved = analyzer.simplify(value)
        require(type(resolved).__name__ == "IntImm",
                "protocol parameter is not constant over its event domain")
        return int(resolved)
    raise Refusal("SYNC_PROTOCOL_UNPROVEN", "protocol requires a definition-time integer")


def _event_analyzer(event, participants):
    """Original event ranges, never a selected representative iteration."""
    tvm = _tvm()
    analyzer = tvm.arith.Analyzer()
    def bind(var, start, extent):
        analyzer.bind(var, tvm.ir.Range.from_min_extent(
            tvm.tirx.IntImm(var.dtype, start) if isinstance(start, int) else start,
            tvm.tirx.IntImm("int64", extent) if isinstance(extent, int) else extent))
    fact = event.participation
    if fact.physical_binding is not None:
        lo, hi = participants
        bind(fact.physical_binding, lo, hi-lo)
    for var, _name, size in fact.coordinate_bindings:
        bind(var, 0, size)
    for var, size, _kind in fact.lane_bindings:
        bind(var, 0, size)
    for loop in event.owning_loops:
        if loop.execution == "temporal":
            bind(loop.variable, loop.start, loop.extent)
    return analyzer


def domain(event):
    """Physical participation; logical element lanes never multiply arrivals."""
    fact = event.participation
    require(fact.physical_threads is not None, "missing participant interval")
    lo, hi = fact.physical_threads
    selection = fact.thread_selection
    if selection is not None:
        start, stride, count = selection
        require(stride == 1 and count > 0, "non-contiguous participant selection")
        lo, hi = max(lo, start), min(hi, start + count)
    require(0 <= lo < hi, "empty or invalid participant domain")
    if fact.predicate_expressions:
        analyzer = _event_analyzer(event, (lo, hi))
        for predicate in fact.predicate_expressions:
            require(analyzer.can_prove(predicate), 'protocol participation predicate is not proved throughout its domain')
    return lo, hi




@dataclass(frozen=True)
class OperationBinding:
    event_id: int
    product_index: int
    canonical_path: tuple
    operation: object
    sites: tuple

    @property
    def first(self):
        return self.sites[0]

    @property
    def last(self):
        return self.sites[-1]


@dataclass(frozen=True)
class GroupFrontier:
    """Issue endpoints only: last_issue.done is not a whole-statement completion."""
    first: object
    last_issue: object
    window: int


def group_frontier(index, event):
    products = sorted(index.by_event.get(event.event_id, ()), key=lambda binding: binding.product_index)
    require(bool(products), 'group frontier has no actual products')
    require([p.product_index for p in products] == list(range(len(event.products))),
            'group frontier does not cover each original source product exactly once')
    if event.call and event.call.name in ('tl.tileop.gemm', 'tl.tileop.wgmma_gemm'):
        require(len(products) == 1, 'tile GEMM group must have exactly one source product')
    require(len({p.operation.window for p in products}) == 1, 'group frontier crosses iteration windows')
    sites = [(replace(product, sites=(site,)), site) for product in products for site in product.sites]
    require(len({(site.launch, site.op.op_id) for _, site in sites}) == len(sites),
            'group frontier has duplicate actual operation identities')
    require(len({(site.launch, site.chain) for _, site in sites}) == 1,
            'group frontier crosses execution scopes')
    for (left, _), (right, _) in zip(sites, sites[1:]):
        require(index.actor_issue_covers(left, right, 0) or index.serial_covers(left, right),
                'group product order lacks an existing public issue or serial path')
    return GroupFrontier(sites[0][1], sites[-1][1], products[0].operation.window)








def snapshot_at(items, path):
    current = items[path[0]]
    for i in range(1, len(path), 2):
        current = fields(current)[path[i]][path[i + 1]]
    return current


def snapshot_accesses(snapshot):
    return tuple(fields(access) for access in fields(snapshot).get("accesses", ()))


def access_storage(access):
    return fields(access["storage"])["storage_id"]


def access_signature(snapshot, mode):
    return tuple(sorted((access_storage(access), access["extents"], access["executed_elements"])
                        for access in snapshot_accesses(snapshot) if access["mode"] == mode))


def _boundary_match(source, target):
    a, b = fields(source), fields(target)
    if a["kind"] != b["kind"]:
        return False
    if a["kind"] == "barrier":
        return a["barrier"] == b["barrier"]
    if access_signature(source, "write") != access_signature(target, "write"):
        return False
    # Missing source reads are never merely a boundary cost approximation.
    source_reads, target_reads = set(access_signature(source, "read")), set(access_signature(target, "read"))
    if not source_reads <= target_reads:
        return False
    if a["kind"] == "gemm":
        return all(a[key] == b[key] for key in ("transpose_b", "compute_dtype", "accumulate")) \
            and source_reads == target_reads
    if a["kind"] == "reduce":
        return all(a[key] == b[key] for key in ("axis", "reducer", "ops", "accumulate"))
    return a["kind"] in ("move", "elementwise")


def _boundary_addresses(index, source, target, source_event, target_event, binding, iteration):
    t, analyzer = _tvm().tirx, _tvm().arith.Analyzer()
    require(domain(source_event) == domain(target_event), "boundary projection changes physical participants")
    target_loop = temporal_loop(target_event)
    require(target_loop is not None, "boundary template has no source temporal loop")
    substitutions = {target_loop.variable: t.IntImm(target_loop.variable.dtype,
                     iteration-source_shift(index, target_event, binding))}
    for access in snapshot_accesses(source):
        candidates = [value for value in snapshot_accesses(target)
                      if access_storage(value) == access_storage(access) and value["mode"] == access["mode"]
                      and value["extents"] == access["extents"]]
        matched = False
        for candidate in candidates:
            a_domain, b_domain = fields(access["participation"]), fields(candidate["participation"])
            a_lanes, b_lanes = a_domain["lane_bindings"], b_domain["lane_bindings"]
            if [(size, kind) for _, size, kind in a_lanes] != [(size, kind) for _, size, kind in b_lanes]:
                continue
            bindings = dict(substitutions)
            bindings.update({b[0]: a[0] for a, b in zip(a_lanes, b_lanes)})
            a_indices, b_indices = access["normalized_expressions"], candidate["normalized_expressions"]
            if len(a_indices) != len(b_indices):
                continue
            if not a_indices:
                matched = access["proof"] in ("logical_full_tile", "synthetic_full_tile") \
                    and candidate["proof"] == access["proof"]
            else:
                matched = all(analyzer.can_prove(a == t.stmt_functor.substitute(b, bindings))
                              for a, b in zip(a_indices, b_indices))
            if matched:
                break
        require(matched, "boundary source access is not the same concrete template address")


def _boundary_control_independent(index, storage_ids):
    t = _tvm().tirx
    data = [buffer.origin.data for buffer in index.neutral.buffers.values()
            if buffer.origin is not None and buffer.origin.storage_id in storage_ids]
    def check(expr):
        if not isinstance(expr, t.PrimExpr):
            return
        found = []
        t.stmt_functor.post_order_visit(expr, lambda node: found.append(node)
            if isinstance(node, t.BufferLoad) and any(same_object(node.buffer.data, item) for item in data) else None)
        require(not found, "approximated arithmetic value affects control, an address or synchronization")
    for event in index.events.values():
        for predicate in event.participation.predicate_expressions:
            check(predicate)
        for loop in event.owning_loops:
            check(loop.start); check(loop.extent); check(loop.selector)
        for effect in event.effects:
            for operand in effect.operands:
                check(operand)
        for product in event.products:
            for access in snapshot_accesses(product):
                for expr in access["normalized_expressions"] + access["predicate_expressions"]:
                    check(expr)
        if event.call is not None:
            if event.call.name in ("tl.tileop.gemm", "tl.tileop.wgmma_gemm"):
                for operand in event.call.operands[3:]:
                    check(operand)
            for _, option in event.call.annotations:
                check(option)


def project_boundaries(index):
    """Only the existing one-iteration peeled/drained, two-window reduction.

    This proves a performance projection, not tensor value equivalence. It
    creates no new operations or costs and retains the complete original work.
    """
    from .collector import freeze
    projections = []
    for candidate in index.neutral.reroll_candidates:
        before_loops = [(i, value) for i, value in enumerate(candidate.before) if value.kind == "LoopN"]
        after_loops = [(i, value) for i, value in enumerate(candidate.after) if value.kind == "LoopN"]
        if not before_loops or not after_loops:
            continue
        require(len(before_loops) == len(after_loops) == 1, "multiple temporal loops in role projection")
        before_i, old = before_loops[0]
        after_i, new = after_loops[0]
        old_fields, new_fields = fields(old), fields(new)
        n, m = old_fields["trips"], new_fields["trips"]
        if n == m:
            continue
        require(isinstance(n, int) and m == n + 1 and n > 0,
                "only one peeled first and drained last iteration is supported")
        # Execute no tensor arithmetic: check definite definitions on the actual
        # first traversal, before replacing any work with a uniform template.
        defined = set()
        actual_first_traversal = candidate.before[:before_i] + old_fields["body"] + candidate.before[before_i+1:]
        for operation in actual_first_traversal:
            require(operation.kind == "Op", "nested source boundary needs a separate definition proof")
            for access in snapshot_accesses(operation):
                descriptor = fields(access["storage"])
                if access["mode"] == "read" and descriptor["scope"].startswith("local"):
                    require(access_storage(access) in defined, "source first traversal reads uninitialized private state")
            defined.update(storage for storage, *_ in access_signature(operation, "write"))
        source_products = {tuple(path): (event, product) for path, event, product in candidate.source_products}
        require(bool(source_products), "reroll has no direct pre-transformation product ownership")
        retained = {tuple(a): tuple(b) for a, b in candidate.retained}
        template = []
        for path, key in source_products.items():
            if len(path) == 3 and path[0] == before_i and path[1] == "body" and path in retained:
                binding = index.bindings.get(key)
                if binding is not None:
                    template.append((key, binding, snapshot_at(candidate.before, path)))
        require(bool(template), "projection has no retained canonical body")
        windows = {binding.operation.window for _, binding, _ in template}
        require(max(windows) - min(windows) == 1, "projection needs exactly two adjacent windows")
        body_scope = template[0][1].first.chain
        require(all(binding.first.chain == body_scope for _, binding, _ in template), "projection spans target scopes")
        initial_storage = set()
        for path, key in source_products.items():
            if len(path) == 1 and path[0] < before_i and path in retained:
                binding = index.bindings.get(key)
                if binding is not None:
                    require(binding.first.chain[:-1] == body_scope[:-1]
                            and binding.first.chain[-1][1] == "prologue", "source initialization lacks a prologue boundary")
                    initial_storage.update(storage for storage, *_ in access_signature(snapshot_at(candidate.before, path), "write"))
        written_storage = {storage for _, _, snapshot in template for storage, *_ in access_signature(snapshot, "write")}
        _boundary_control_independent(index, written_storage)
        earlier = set(initial_storage)
        for _, binding, snapshot in sorted(template, key=lambda x: x[1].canonical_path):
            for access in snapshot_accesses(snapshot):
                if access["mode"] == "read":
                    storage = access_storage(access)
                    # Shared/global inputs are accounted by source ready/copy
                    # proofs. Local template-only states need an actual origin.
                    descriptor = fields(access["storage"])
                    if descriptor.get("scope", "").startswith("local"):
                        require(storage in earlier, "template reads local state without retained initialization or definition")
            earlier.update(storage for storage, *_ in access_signature(snapshot, "write"))
        removed_first, removed_last, mappings, changes, first_targets = [], [], [], [], set()
        for path in candidate.removed:
            path = tuple(path)
            source = snapshot_at(candidate.before, path)
            if source.kind != "Op":
                continue
            value = fields(source)
            if value["kind"] == "barrier" and value["barrier"][0] == "sync":
                continue  # exact named-barrier coverage is checked separately
            key = source_products.get(path)
            require(key is not None, "removed operation lacks direct source event")
            matches = [(target_key, binding, target) for target_key, binding, target in template if _boundary_match(source, target)]
            require(len(matches) == 1, "removed boundary operation has no unique access-compatible template")
            target_key, binding, target = matches[0]
            require(len(path) == 1, "unexpected removed nested work")
            first = path[0] < before_i
            if value["kind"] != "barrier":
                _boundary_addresses(index, source, target, index.events[key[0]], index.events[target_key[0]],
                                    binding, 0 if first else m-1)
            require(binding.operation.window == (max(windows) if first else min(windows))
                    or value["kind"] == "barrier", "boundary work maps to the wrong template window")
            projected = replace(binding, event_id=key[0], product_index=key[1])
            index.by_event.setdefault(key[0], []).append(projected)
            index.boundary_iterations[key[0]] = 0 if first else m - 1
            mappings.append((key, binding.canonical_path, 0 if first else m - 1))
            if value["kind"] != "barrier":
                changes.append(("first" if first else "last", key, source, target))
                if first:
                    first_targets.add(binding.canonical_path)
            (removed_first if first else removed_last).append(source)
        require(bool(removed_first) and bool(removed_last), "projection does not account for both boundaries")
        for key, binding, target in template:
            if binding.operation.window == max(windows) and binding.operation.kind != "barrier" \
                    and binding.canonical_path not in first_targets:
                changes.append(("first_template_only", key, None, target))
        # Source first/last order is a semantic constraint, not a cost detail.
        # Each side maps to one canonical window; require the real public actor
        # issue order and every source same-generation RAW completion edge.
        for side in (True, False):
            ordered = [(snapshot_at(candidate.before, path), index.bindings.get(key)
                        or next((b for b in index.by_event.get(key[0], ()) if b.product_index == key[1]), None))
                       for path, key in sorted(source_products.items())
                       if len(path) == 1 and (path[0] < before_i) == side]
            previous = None
            writers, readers = {}, {}
            for snapshot, binding in ordered:
                if binding is None or binding.operation.kind == 'barrier':
                    continue
                if previous is not None and previous.first.chain == binding.first.chain:
                    require(index.actor_issue_covers(previous, binding, 0) or index.serial_covers(previous, binding),
                            'boundary source issue order is not preserved by the template: %s -> %s' %
                            (previous.last.path, binding.first.path))
                for access in snapshot_accesses(snapshot):
                    storage = access_storage(access)
                    writer = writers.get(storage)
                    if access['mode'] == 'read' and writer is not None:
                        require(index.completion_covers(writer, binding, 0),
                                'boundary source RAW completion is not preserved by the template')
                for access in snapshot_accesses(snapshot):
                    if access['mode'] == 'write':
                        storage = access_storage(access)
                        for prior in ([writers[storage]] if storage in writers else []) + readers.get(storage, []):
                            require(index.completion_covers(prior, binding, 0),
                                    'boundary source WAR/WAW completion is not preserved by the template')
                        writers[access_storage(access)] = binding
                        readers[storage] = []
                for access in snapshot_accesses(snapshot):
                    if access['mode'] == 'read':
                        readers.setdefault(access_storage(access), []).append(binding)
                previous = binding
        projections.append(BoundaryProjection(candidate.actor, tuple(removed_first), tuple(removed_last),
                           tuple(freeze(binding.operation) for _, binding, _ in template), tuple(mappings), n, m, tuple(changes),
                           tuple(snapshot_at(candidate.before, path) for path in source_products
                                 if len(path) == 1 and path[0] < before_i and path in retained)))
    index.boundary_projections = tuple(projections)
    return tuple(projections)


class ProtocolIndex:
    """Identity joins only: source products -> canonical object -> Builder site."""

    def __init__(self, neutral, emitted, sight):
        self.neutral, self.emitted, self.sight = neutral, emitted, sight
        self.events = {event.event_id: event for event in neutral.source_events}
        require(len(self.events) == len(neutral.source_events), "duplicate source event identity")
        self.nodes = dict(occurrences(neutral.items))
        sites = {(site.launch, site.op.op_id): site for site in emitted.program.op_sites()}
        adapter_sites = {}
        for source in emitted.sources:
            if source.adapter_operation is not None:
                adapter_sites.setdefault(source.adapter_operation, []).append(sites[(source.launch, source.operation)])
        names = [node.name for node in self.nodes.values() if isinstance(node, Op)]
        require(len(names) == len(set(names)), "canonical operation identifiers are ambiguous")
        self.bindings, self.by_event = {}, {}
        for binding in neutral.source_product_bindings:
            key = binding.event_id, binding.product_index
            require(key not in self.bindings, "one source product has multiple canonical positions")
            operation = self.nodes[binding.canonical_path]
            require(isinstance(operation, Op), "source product points to non-operation")
            actual = tuple(adapter_sites.get(operation.name, ()))
            require(bool(actual), "canonical operation has no recorded Builder product")
            require(len({(s.launch, s.chain) for s in actual}) == 1,
                    "representation expansion crosses scopes")
            result = OperationBinding(*key, binding.canonical_path, operation, actual)
            self.bindings[key] = result
            self.by_event.setdefault(key[0], []).append(result)
        self.pipeline = {(launch, scope): body for launch, scope, body in pipelines(emitted.program, sight)}
        self.relations = []
        self.coverage = {}
        self.boundary_iterations = {}
        self.boundary_projections = ()
        self.queue_fixed_coverage = []
        self.serial_orders = []
        def serial(region):
            if isinstance(region, sight.Sequence):
                flat = []
                for child in region.children:
                    if isinstance(child, sight.Loop):
                        serial(child)
                        flat = []
                    elif isinstance(child, sight.Sequence):
                        serial(child)
                        flat = []
                    else:
                        flat.append(child.op_id)
                        self.serial_orders.append(tuple(flat))
            elif isinstance(region, sight.Loop):
                for name in ('prologue', 'body', 'epilogue'):
                    child = getattr(region, name)
                    if child is not None:
                        serial(child)
        for launch in emitted.program.launches:
            serial(launch.body)

    def binding(self, event):
        values = self.by_event.get(event.event_id, ())
        require(len(values) == 1, "source occurrence lacks a unique retained operation")
        return values[0]

    def mark(self, event, effect_index, treatment, rule, *, relations=(), storage_ids=(), evidence=()):
        key = event.event_id, effect_index
        require(key not in self.coverage, "effect occurrence was accounted twice")
        self.coverage[key] = EffectCoverage(*key, treatment, rule, tuple(relations),
                                           tuple(storage_ids), tuple(evidence), event.source.node_id,
                                           event.effects[effect_index].call)

    def edge(self, source, target, *, source_kind="done", distance=None, rule, witnesses=()):
        first, last = target.first, source.last
        require(first.in_pipeline and last.in_pipeline and first.chain == last.chain
                and first.launch == last.launch, "required source relation crosses a Pipeline scope")
        if distance is None:
            distance = target.operation.window - source.operation.window
        relation = TypedRelation(RelationEndpoint(last.op.op_id, source_kind),
            RelationEndpoint(first.op.op_id, "start"), first.chain, distance,
            rule=rule, sources=tuple(self.events[i].source for i in witnesses), launch=first.launch,
            name="source:%s:%s" % (rule, ":".join(str(i) for i in witnesses)))
        if relation not in self.relations:
            self.relations.append(relation)
        return relation

    def actor_issue_covers(self, source, target, distance):
        """Inspect the public issue sequence, including its explicit windows."""
        first, last = source.last, target.first
        if first.chain != last.chain or first.launch != last.launch:
            return False
        pipeline = self.pipeline.get((first.launch, first.chain))
        if pipeline is None:
            return False
        for actor in pipeline.actors:
            if actor.order != "issue":
                continue
            sequence = list(actor.sequence)
            left = [i for i, (op, _) in enumerate(sequence) if op == first.op.op_id]
            right = [i for i, (op, _) in enumerate(sequence) if op == last.op.op_id]
            if len(left) != 1 or len(right) != 1:
                continue
            a, b = left[0], right[0]
            if a <= b and sequence[b][1] - sequence[a][1] == distance:
                return True
        return False

    def completion_covers(self, source, target, distance):
        a, b = source.last, target.first
        if a.launch != b.launch:
            return False
        if not distance and self.serial_covers(source, target):
            return True
        if a.chain[:-1] == b.chain[:-1] and a.chain and b.chain \
                and a.chain[-1][0] == b.chain[-1][0] \
                and (a.chain[-1][1], b.chain[-1][1]) in (("prologue", "body"), ("body", "epilogue")):
            return True
        if a.chain != b.chain:
            return False
        pipeline = self.pipeline.get((a.launch, a.chain))
        if pipeline is None:
            return False
        if any(dep.source.op_id == a.op.op_id and dep.source.kind == "done"
               and dep.target.op_id == b.op.op_id and dep.target.kind == "start"
               and dep.distance == distance and (dep.lag_s is None or dep.lag_s >= 0)
               for dep in pipeline.dependencies + pipeline.carries):
            return True
        if distance:
            return False
        edges = []
        windows = {op: window for actor in pipeline.actors for op, window in actor.sequence}
        for op in pipeline.ops:
            edges.append(((op.op_id, 'start'), (op.op_id, 'done')))
            for buffer in op.reads:
                writers = [writer for writer in pipeline.ops if buffer in writer.writes]
                if len(writers) == 1 and writers[0].op_id != op.op_id \
                        and windows.get(writers[0].op_id, 0) == windows.get(op.op_id, 0):
                    edges.append(((writers[0].op_id, 'done'), (op.op_id, 'start')))
        for dep in pipeline.dependencies:
            if dep.distance == 0 and (dep.lag_s is None or dep.lag_s >= 0):
                edges.append(((dep.source.op_id, dep.source.kind), (dep.target.op_id, dep.target.kind)))
        for actor in pipeline.actors:
            for (left, lw), (right, rw) in zip(actor.sequence, actor.sequence[1:]):
                if lw == rw:
                    edges.append(((left, 'start' if actor.order == 'issue' else 'done'), (right, 'start')))
        visited, pending = set(), [(a.op.op_id, 'done')]
        while pending:
            node = pending.pop()
            if node == (b.op.op_id, 'start'):
                return True
            if node not in visited:
                visited.add(node)
                pending.extend(target for start, target in edges if start == node)
        return False

    def serial_covers(self, source, target):
        a, b = source.last, target.first
        return a.launch == b.launch and a.chain == b.chain and not a.in_pipeline and not b.in_pipeline \
            and any(a.op.op_id in order and b.op.op_id in order and order.index(a.op.op_id) < order.index(b.op.op_id)
                    for order in self.serial_orders)


def temporal_loop(event):
    loops = [loop for loop in event.owning_loops if loop.execution == "temporal"]
    require(len(loops) <= 1, "nested asynchronous protocol needs a separate scope proof")
    return loops[0] if loops else None


def wgmma_wait(event):
    if event.call is None or event.call.name not in ("tl.tileop.wgmma_gemm", "tl.tileop.gemm"):
        return None
    # TileLang's pinned tile GEMM schema puts wg_wait after policy. The explicit
    # call's remaining optional operands are validated by the central vocabulary.
    require(len(event.call.operands) == 19, "incomplete GEMM call schema")
    keep = integer(event.call.operands[15], event)
    if event.call.name == 'tl.tileop.wgmma_gemm' or keep < 0:
        lo, hi = domain(event)
        require(lo % 128 == 0 and hi-lo == 128,
                'one-group queue requires exactly one aligned 128-thread warpgroup')
    return keep


def group_relations(index, events, *, release_cover=None):
    """One closed source epoch. A tile WGMMA call commits one group (TL0.1.12).

    The queue must be empty at the epoch boundary. No fixed-count loop unrolling
    or guessed association between wait counts and GEMM names is performed.
    """
    queue, pending, waiting, previous = [], [], [], None
    for event in events:
        products = index.by_event.get(event.event_id, ())
        roots = [(i, event.effects[i]) for i in event.root_effect_indices]
        if products:
            target = group_frontier(index, event)
            if pending:
                relations = tuple(index.edge(source, target, distance=target.window-source.operation.window,
                                  rule="wgmma_wait_completion", witnesses=(wait.event_id, event.event_id))
                                  for source in pending for wait, _ in waiting
                                  if not index.completion_covers(source, target, target.window-source.operation.window))
                for wait, ordinal in waiting:
                    if ordinal is not None:
                        index.mark(wait, ordinal, "represented_by_explicit_relation" if relations else "represented_by_official_inference", "closed_wgmma_group_queue",
                                   relations=relations, evidence=("one_commit_per_tile_call:tilelang-0.1.12",))
                pending, waiting = [], []
            previous = target
            keep = wgmma_wait(event)
            if keep is not None:
                target = products[0]  # group_frontier proved GEMM's single-product contract
                require(target.operation.kind == "gemm", "WGMMA call does not map to a GEMM product")
                if keep >= 0:
                    require(keep == 0, "nonzero implicit WGMMA wait needs an explicit completion frontier")
                    require(not queue, 'implicit completion mixed with live async groups needs a separate frontier proof')
                    pending, waiting = [target], [(event, None)]
                else:
                    queue.append(target)
        for ordinal, effect in roots:
            if effect.call in ("tl.wait_wgmma", "tl.warpgroup_wait"):
                keep = integer(effect.operands[0], event)
                require(0 <= keep <= 7, "WGMMA remaining-group count is outside [0,7]")
                require(not pending, "consecutive waits need a combined frontier proof")
                count = max(0, len(queue) - keep)
                pending, queue = queue[:count], queue[count:]
                waiting = [(event, ordinal)]
                if not pending:
                    index.mark(event, ordinal, "represented_by_official_inference", "empty_wgmma_completion_set")
                    waiting = []
            elif pending and effect.category in ("barrier", "fence", "async_group"):
                require(release_cover is not None and release_cover(event, ordinal, tuple(pending), previous),
                        "effect between WGMMA wait and next operation lacks a completion witness")
    require(not queue, "asynchronous groups remain live at source epoch exit")
    return tuple(pending), tuple(waiting)


def source_shift(index, event, binding):
    loop = temporal_loop(event)
    require(loop is not None, "source shift needs a temporal iteration")
    windows = [b.operation.window for e in index.events.values()
               if any(owner.source == loop.source and owner.execution == "temporal" for owner in e.owning_loops)
               for b in index.by_event.get(e.event_id, ())]
    require(bool(windows), "source loop has no canonical iteration witness")
    return binding.operation.window - max(windows)


def _tvm():
    from tilelang import tvm
    return tvm


def same_object(a, b):
    return a is b or bool(getattr(a, "same_as", lambda _: False)(b))


def address(value):
    t = _tvm().tirx
    require(isinstance(value, t.BufferLoad) and len(value.indices) == 1,
            "barrier address is not a one-dimensional declared buffer reference")
    return value.buffer.data, value.indices[0]


def modular_values(expr, variable, size):
    """Prove the period before checking all its values; no sampling inference."""
    tvm, t = _tvm(), _tvm().tirx
    def constant(node):
        try:
            return integer(node)
        except Refusal:
            return None
    def affine(node):
        if same_object(node, variable):
            return 1, 0
        number = constant(node)
        if number is not None:
            return 0, number
        if isinstance(node, (t.Add, t.Sub)):
            a, b = affine(node.a), affine(node.b)
            if a is not None and b is not None:
                sign = -1 if isinstance(node, t.Sub) else 1
                return a[0] + sign*b[0], a[1] + sign*b[1]
        return None
    def period(node):
        if constant(node) is not None:
            return 1
        if isinstance(node, t.FloorMod):
            term, modulus = affine(node.a), constant(node.b)
            if term is not None and term[0] in (0, 1) and modulus is not None and modulus > 0:
                return modulus if term[0] else 1
        if isinstance(node, (t.Add, t.Sub, t.FloorDiv, t.FloorMod)):
            left, right = period(node.a), constant(node.b)
            require(right is not None and (not isinstance(node, (t.FloorDiv, t.FloorMod)) or right > 0),
                    "nonconstant modular protocol divisor")
            return left
        if isinstance(node, t.Call) and getattr(node.op, "name", None) == "tirx.bitwise_xor":
            require(len(node.args) == 2 and constant(node.args[1]) in (0, 1), "unsupported parity XOR")
            return period(node.args[0])
        raise Refusal("SYNC_PROTOCOL_UNPROVEN", "slot/generation expression is outside finite modular grammar")
    def evaluate(node, i):
        value = constant(node)
        if value is not None:
            return value
        if variable is not None and same_object(node, variable):
            return i
        if isinstance(node, (t.Add, t.Sub, t.FloorDiv, t.FloorMod)):
            a, b = evaluate(node.a, i), evaluate(node.b, i)
            if isinstance(node, t.Add): return a+b
            if isinstance(node, t.Sub): return a-b
            if isinstance(node, t.FloorDiv): return a//b
            return a%b
        if isinstance(node, t.Call) and getattr(node.op, "name", None) == "tirx.bitwise_xor":
            return evaluate(node.args[0], i) ^ evaluate(node.args[1], i)
        raise Refusal("SYNC_PROTOCOL_UNPROVEN", "unresolved variable in slot/generation expression")
    if variable is None:
        return (evaluate(expr, 0),) * (2 * size)
    require(2*size % period(expr) == 0, "slot/generation expression has incompatible period")
    return tuple(evaluate(expr, i) for i in range(2*size))


def prove_form(expr, event, size, shift, *, phase=False, inverted=False, base=0):
    loop = temporal_loop(event)
    values = modular_values(expr, None if loop is None else loop.variable, size)
    if loop is None:
        expected = (((shift // size) % 2) ^ int(inverted)) if phase else (shift % size) + base
        require(all(value == expected for value in values), "boundary slot/generation mismatch")
    else:
        expected = tuple((((i+shift)//size)%2) ^ int(inverted) if phase else ((i+shift)%size)+base
                         for i in range(2*size))
        require(values == expected, "slot/generation differs from source-to-template iteration")


@dataclass(frozen=True)
class CopyChannel:
    copies: tuple
    ready_data: object
    ready_base: int
    free_data: object
    free_base: int
    slots: int
    declaration: object
    free_declaration: object
    producer_wait: object
    producer_arrive: object
    storage_ids: tuple
    readers: tuple = ()


def root_effect(event, names):
    found = [(i, event.effects[i]) for i in event.root_effect_indices if event.effects[i].call in names]
    require(len(found) <= 1, "multiple root synchronization effects")
    return found[0] if found else None


WAIT = {"tl.mbarrier_wait_parity"}
ARRIVE = {"tirx.ptx_arrive_barrier"}
EXPECT = {"tl.mbarrier_expect_tx", "tirx.ptx_arrive_barrier_expect_tx"}


def _declaration(index, data):
    matches = [d for d in index.neutral.barrier_declarations if same_object(d.data, data)]
    require(len(matches) == 1, "barrier has no unique definition-time declaration")
    declaration = matches[0]
    require(not declaration.declaration_reason and declaration.slots and all(v is not None and v > 0 for v in declaration.count_values),
            "barrier declaration count/slots are unresolved")
    return declaration


def _copy_storages(index, event):
    binding = index.binding(event)
    writes = [access for access in binding.operation.accesses if access.mode == "write"]
    require(writes and all(index.neutral.buffers[access.value].storage == "smem" for access in writes),
            "TMA protocol copy does not write proved shared storage")
    return tuple(access.storage.storage_id for access in writes)


def prove_data_slot(event, storage_ids, mode, size, shift):
    """Prove the source physical ring access, before SSA/window normalization."""
    accesses = [a for product in event.products for a in snapshot_accesses(product)
                if a['mode'] == mode and access_storage(a) in storage_ids]
    require(bool(accesses), 'ring operation lacks source access evidence')
    for access in accesses:
        descriptor = fields(access['storage'])
        indices = access['normalized_expressions']
        require(indices and descriptor['shape'][0] == size and access['extents'][0] == 1,
                'ring access has no proved leading singleton slot dimension')
        prove_form(indices[0], event, size, shift)


def copy_channels(index):
    """Check whole producer segments; do not skip intervening work or effects."""
    events = tuple(index.neutral.source_events)
    copies = [e for e in events if e.call and e.call.name == "tl.tileop.tma_copy"]
    groups = []
    for event in copies:
        annotation = dict(event.call.annotations)
        require("barrier" in annotation, "TMA call lacks an explicit barrier operand")
        pointer, expr = address(annotation["barrier"])
        owner = temporal_loop(event)
        key = (domain(event), None if owner is None else owner.source)
        group = next((g for g in groups if g[0] == key and same_object(g[1], pointer)
                      and _tvm().ir.structural_equal(g[2], expr)), None)
        if group is None:
            group = [key, pointer, expr, []]
            groups.append(group)
        group[3].append(event)
    channels = []
    for (participants, owner), pointer, ready_expr, group in groups:
        first, last = group[0], group[-1]
        stream = [e for e in events if domain(e) == participants and
                  ((temporal_loop(e).source if temporal_loop(e) is not None else None) == owner)]
        a, b = stream.index(first), stream.index(last)
        require(all(e in group for e in stream[a:b+1]), "non-copy work inside a TMA arrival group")
        declaration = _declaration(index, pointer)
        storage_ids = tuple(dict.fromkeys(s for e in group for s in _copy_storages(index, e)))
        buffers = [buf for buf in index.neutral.buffers.values() if buf.origin is not None
                   and buf.origin.storage_id in storage_ids]
        capacities = {buf.slots or 1 for buf in buffers}
        require(len(capacities) == 1, "copy destinations disagree on slot capacity")
        size = capacities.pop()
        loop = temporal_loop(first)
        if loop is not None:
            require(integer(loop.start) == 0 and integer(loop.extent) > 0,
                    'ring producer requires a proved zero-based initial generation')
            for copy in group:
                prove_data_slot(copy, storage_ids, 'write', size, 0)
        ready_base = modular_values(ready_expr, None if loop is None else loop.variable, size)[0]
        prove_form(ready_expr, first, size, 0, base=ready_base)
        require(0 <= ready_base and ready_base+size <= declaration.slots, "ready bank exceeds declaration")
        explicit = stream[b+1] if b+1 < len(stream) else None
        arrive = None if explicit is None else root_effect(explicit, ARRIVE)
        implicit = integer(dict(last.call.annotations).get("emit_arrive", 0), last)
        require(implicit in (0, 1), "unsupported TMA emit_arrive value")
        if implicit:
            require(all(integer(dict(e.call.annotations).get("emit_arrive", 0), e) == 0 for e in group[:-1]),
                    "multiple elected arrivals in one TMA group")
            count, producer_arrive = 1, None
        else:
            require(arrive is not None, "TMA group lacks its explicit ready arrival")
            data, expr = address(arrive[1].operands[0])
            require(same_object(data, pointer), "ready arrival uses a different barrier storage")
            prove_form(expr, explicit, size, 0, base=ready_base)
            count = participants[1] - participants[0]
            producer_arrive = (explicit, arrive[0])
        require(all(n == count for n in declaration.count_values[ready_base:ready_base+size]),
                "ready participant count differs from proved arrivals")
        producer_wait = None
        free_data = free_decl = None
        free_base = 0
        if owner is not None:
            require(a > 0, "ring copy group lacks preceding free-slot wait")
            wait_event = stream[a-1]
            wait = root_effect(wait_event, WAIT)
            require(wait is not None, "non-wait statement precedes ring copy group")
            free_data, free_expr = address(wait[1].operands[0])
            free_decl = _declaration(index, free_data)
            free_base = modular_values(free_expr, loop.variable, size)[0]
            prove_form(free_expr, wait_event, size, 0, base=free_base)
            prove_form(wait[1].operands[1], wait_event, size, 0, phase=True, inverted=True)
            require(0 <= free_base and free_base+size <= free_decl.slots, "free bank exceeds declaration")
            producer_wait = (wait_event, wait[0])
        channels.append(CopyChannel(tuple(group), pointer, ready_base, free_data, free_base, size,
                                    declaration, free_decl, producer_wait, producer_arrive, storage_ids))
    return tuple(channels)


def _reads(binding, storages):
    return {a.storage.storage_id for a in binding.operation.accesses if a.mode == "read"} & set(storages)


def _epoch(event):
    owner = temporal_loop(event)
    return None if owner is None else owner.source


def _stream(index, event):
    return [e for e in index.events.values() if domain(e) == domain(event) and _epoch(e) == _epoch(event)]


def _bank(expr, event, base, size):
    owner = temporal_loop(event)
    values = modular_values(expr, None if owner is None else owner.variable, size)
    return all(base <= value < base+size for value in values)


def _reader_shift(index, event, binding):
    if temporal_loop(event) is not None:
        return source_shift(index, event, binding)
    require(event.event_id in index.boundary_iterations,
            "boundary reader has no explicit source-to-template iteration witness")
    return index.boundary_iterations[event.event_id]


def verify_channels(index, channels):
    """Return exact arrival completion witnesses for subsequent group checks."""
    arrivals = {}
    for channel in channels:
        wait_events, free_events, readers = [], [], []
        for event in index.events.values():
            for ordinal in event.root_effect_indices:
                effect = event.effects[ordinal]
                if effect.call not in WAIT | ARRIVE:
                    continue
                data, expr = address(effect.operands[0])
                if effect.call in WAIT and same_object(data, channel.ready_data) \
                        and _bank(expr, event, channel.ready_base, channel.slots):
                    wait_events.append((event, ordinal))
                if channel.free_data is not None and effect.call in ARRIVE and same_object(data, channel.free_data) \
                        and _bank(expr, event, channel.free_base, channel.slots):
                    free_events.append((event, ordinal))
        require(bool(wait_events), "copy-ready barrier has no reader wait")
        for event, ordinal in wait_events:
            stream = _stream(index, event)
            following = [e for e in stream[stream.index(event)+1:] if index.by_event.get(e.event_id)
                         and index.binding(e).operation.kind != "barrier"]
            require(bool(following), "ready wait has no modeled reader frontier")
            reader_event = following[0]
            between = stream[stream.index(event)+1:stream.index(reader_event)]
            require(not any(e.effects or index.by_event.get(e.event_id) for e in between)
                    or (channel.producer_wait is None and all(
                        all(effect.call in ('tl.named_barrier_arrive', 'tirx.tvm_storage_sync', 'tl.mbarrier_wait_parity')
                            for effect in e.effects) for e in between)),
                    'effect between ready wait %d and reader %d lacks a completion witness: %s' %
                    (event.event_id, reader_event.event_id, [(e.event_id, [f.call for f in e.effects]) for e in between]))
            binding = index.binding(reader_event)
            require(bool(_reads(binding, channel.storage_ids)), "ready wait's first operation reads different storage")
            data, expr = address(event.effects[ordinal].operands[0])
            shift = _reader_shift(index, reader_event, binding) if channel.producer_wait is not None else 0
            if channel.producer_wait is not None:
                prove_data_slot(reader_event, channel.storage_ids, 'read', channel.slots, shift)
                producer_loop = temporal_loop(channel.copies[0])
                reader_loop = temporal_loop(reader_event)
                low = integer(reader_loop.start) + shift if reader_loop is not None else shift
                high = low + integer(reader_loop.extent) if reader_loop is not None else low + 1
                require(0 <= low < high <= integer(producer_loop.extent),
                        'reader generation is outside actual producer iterations')
            prove_form(expr, event, channel.slots, shift, base=channel.ready_base)
            prove_form(event.effects[ordinal].operands[1], event, channel.slots, shift, phase=True)
            matched_writers = []
            for copy in channel.copies:
                writer = index.binding(copy)
                shared_values = set(writer.last.op.writes) & set(binding.first.op.reads)
                if not shared_values:
                    continue
                matched_writers.append(writer)
                if channel.producer_wait is None:
                    require(writer.first.chain[:-1] == binding.first.chain[:-1]
                            and writer.first.chain[-1][1] == "prologue"
                            and binding.first.chain[-1][1] == "body", "one-shot copy lacks source completion boundary")
                else:
                    require(writer.first.chain == binding.first.chain, "ready relation crosses a Pipeline scope")
            require(bool(matched_writers), "official buffer flow does not connect copy to reader")
            readers.append((reader_event, binding))
            index.mark(event, ordinal, "represented_by_official_inference", "matched_ready_buffer_flow",
                       storage_ids=channel.storage_ids, evidence=(channel.declaration.storage_id, "checked_slot_and_phase"))
        if channel.producer_arrive is not None:
            event, ordinal = channel.producer_arrive
            index.mark(event, ordinal, "represented_by_official_inference", "tma_completion_ready_group",
                       storage_ids=channel.storage_ids, evidence=(channel.declaration.storage_id, "checked_arrival_count"))
        if channel.producer_wait is None:
            continue
        require(bool(free_events), "ring has no reader free-slot arrivals")
        steady_readers = [(e, b) for e, b in readers if temporal_loop(e) is not None]
        participant_sets = sorted(set(domain(e) for e, _ in steady_readers))
        require(all(a[1] <= b[0] for a, b in zip(participant_sets, participant_sets[1:])),
                "reader participant intervals overlap")
        count = sum(hi-lo for lo, hi in participant_sets)
        require(all(n == count for n in channel.free_declaration.count_values[channel.free_base:channel.free_base+channel.slots]),
                "free barrier count differs from disjoint reader participants")
        releases = []
        for storage in channel.storage_ids:
            exemplar = steady_readers[0][1]
            slot, site, incoming = resolve_slot_release(index.emitted, index.neutral, index.sight,
                exemplar.first.chain, storage, exemplar.first.launch)
            require(slot.capacity == channel.slots, "official slot capacity differs from source protocol")
            actual_readers = {b.last.op.op_id for e, b in steady_readers if _reads(b, (storage,))}
            observed = {dep.source.op_id for dep in incoming if dep.source.kind == "done"}
            if not isinstance(site.op, index.sight.Sync):
                require(slot.release.kind == "done", "single-reader release is not completion")
                observed = {site.op.op_id}
            require(actual_readers == observed, "official slot lifetime reader set differs from source waits")
            writers = {index.binding(e).first.op.op_id for e in channel.copies
                       if storage in _copy_storages(index, e)}
            require(slot.acquire.kind == "start" and slot.acquire.op_id in writers,
                    "official slot acquire differs from source TMA group")
            releases.append((storage, slot, site, incoming, observed))
        seen_domains = []
        for event, ordinal in free_events:
            stream = _stream(index, event)
            preceding = stream[:stream.index(event)]
            candidates = [(e, b) for e, b in readers if e in preceding]
            require(bool(candidates), "free arrival has no preceding checked reader in its source epoch")
            reader_event, reader = candidates[-1]
            shift = _reader_shift(index, reader_event, reader)
            _, expr = address(event.effects[ordinal].operands[0])
            prove_form(expr, event, channel.slots, shift, base=channel.free_base)
            previous = next((index.binding(e) for e in reversed(preceding) if index.by_event.get(e.event_id)), None)
            require(previous is not None, "free arrival has no source issue frontier")
            dependencies = []
            if temporal_loop(event) is not None:
                seen_domains.append(domain(event))
                for storage, slot, site, incoming, observed in releases:
                    if previous.last.op.op_id != reader.last.op.op_id:
                        require(isinstance(site.op, index.sight.Sync),
                                "late arrival needs a public release gate; single-reader completion has none")
                        target = OperationBinding(event.event_id, -1, (),
                            replace(reader.operation, name=site.op.op_id), (site,))
                        dependencies.append(index.edge(previous, target, source_kind="start",
                            distance=reader.operation.window-previous.operation.window,
                            rule="free_arrival_issue_frontier", witnesses=(event.event_id,)))
            else:
                require(reader_event.event_id in index.boundary_iterations,
                        "free boundary arrival lacks a concrete iteration mapping")
            arrivals[(event.event_id, ordinal)] = frozenset().union(*(item[4] for item in releases))
            index.mark(event, ordinal, "represented_by_explicit_relation" if dependencies else "represented_by_official_inference",
                       "matched_free_slot_lifetime", relations=dependencies, storage_ids=channel.storage_ids,
                       evidence=(channel.free_declaration.storage_id, "boundary_release_is_projected" if temporal_loop(event) is None else "checked_reader_set"))
        require(sorted(seen_domains) == participant_sets,
                "steady free arrivals duplicate or omit a participant domain")
        event, ordinal = channel.producer_wait
        index.mark(event, ordinal, "represented_by_official_inference", "ring_capacity_and_initial_free_generation",
                   storage_ids=channel.storage_ids,
                   evidence=(channel.free_declaration.storage_id, "initial_slot_has_no_previous_iteration"))
    return arrivals


def next_work(index, event):
    stream = _stream(index, event)
    values = [e for e in stream[stream.index(event)+1:] if index.by_event.get(e.event_id)
              and index.binding(e).operation.kind != "barrier"]
    require(bool(values), "synchronization has no subsequent source work")
    return values[0], index.binding(values[0])


def previous_work(index, event):
    stream = _stream(index, event)
    values = [e for e in stream[:stream.index(event)] if index.by_event.get(e.event_id)
              and index.binding(e).operation.kind != "barrier"]
    require(bool(values), "arrival has no preceding source work")
    return values[-1], index.binding(values[-1])


def verify_named(index):
    groups = {}
    initial_edges = []
    for event in index.events.values():
        for ordinal in event.root_effect_indices:
            effect = event.effects[ordinal]
            if effect.call == "tl.named_barrier_arrive":
                identifier, count = (integer(value, event) for value in effect.operands)
                kind = "arrive"
            elif effect.call == "tirx.tvm_storage_sync" and len(effect.operands) == 3:
                require(str(effect.operands[0]) in ('"shared"', 'shared'), "named barrier is not shared synchronization")
                identifier, count = (integer(value, event) for value in effect.operands[1:])
                kind = "sync"
            else:
                continue
            groups.setdefault(identifier, {"arrive": [], "sync": []})[kind].append((event, ordinal, count))
    for identifier, group in groups.items():
        arrivals, waits = group["arrive"], group["sync"]
        require(arrivals and waits, "named barrier lacks one participant role")
        ad, wd = {domain(e) for e, _, _ in arrivals}, {domain(e) for e, _, _ in waits}
        require(len(ad) == len(wd) == 1, "named barrier has ambiguous participant roles")
        a, b = next(iter(ad)), next(iter(wd))
        require(a[1] <= b[0] or b[1] <= a[0], "named barrier participant roles overlap")
        count = a[1]-a[0]+b[1]-b[0]
        require(all(n == count for _, _, n in arrivals+waits), "named barrier participant count mismatch")
        steady_a = [(e, o) for e, o, _ in arrivals if temporal_loop(e) is not None]
        steady_w = [(e, o) for e, o, _ in waits if temporal_loop(e) is not None]
        require(len(steady_a) == len(steady_w) == 1, "named protocol needs one steady arrive/sync per role")
        ae, ai = steady_a[0]
        we, wi = steady_w[0]
        pre_a = [(e, o) for e, o, _ in arrivals if e.event_id < ae.event_id]
        pre_w = [(e, o) for e, o, _ in waits if e.event_id < we.event_id]
        require(len(arrivals) == len(pre_a)+1 and len(waits) == len(pre_w)+1,
                "named barrier has unsupported drained protocol events")
        source, (target_event, target) = index.binding(ae), next_work(index, we)
        require(isinstance(source.last.op, index.sight.Sync) and source.last.op.timing is None
                and source.last.op.latency_extra_s is None, "named arrival target is not an untimed public Sync")
        aloop, wloop = temporal_loop(ae), temporal_loop(we)
        distance = len(pre_a)-len(pre_w) + integer(wloop.start)-integer(aloop.start) \
            + source_shift(index, target_event, target)-source_shift(index, ae, source)
        require(index.completion_covers(source, target, distance),
                "official named relation does not match source generation counts")
        index.mark(ae, ai, "represented_by_explicit_relation", "named_participants_and_generation",
                   evidence=(identifier, count, distance))
        index.mark(we, wi, "represented_by_explicit_relation", "named_participants_and_generation",
                   evidence=(identifier, count, distance))
        # Source prefix generations are paired explicitly. A zero-cost arrival
        # is not inferred to exist at negative canonical iteration numbers.
        covered_waits = set()
        for generation, (arrival, ordinal) in enumerate(pre_a):
            if generation < len(pre_w):
                waiting, wait_ordinal = pre_w[generation]
                target_e, target_b = next_work(index, waiting)
                target_iteration = index.boundary_iterations.get(target_e.event_id)
                covered_waits.add((waiting.event_id, wait_ordinal))
            else:
                require(generation == len(pre_w), "multiple primed named generations are unsupported")
                waiting, wait_ordinal = we, wi
                target_e, target_b = target_event, target
                target_iteration = integer(wloop.start)+source_shift(index, target_e, target_b)
            previous_e, previous = previous_work(index, arrival)
            source_iteration = index.boundary_iterations.get(previous_e.event_id)
            relations = ()
            if previous.first.in_pipeline:
                require(source_iteration is not None and target_iteration is not None,
                        "named boundary work lacks concrete source iterations")
                closure_distance = target_iteration-source_iteration
                if source_iteration == target_iteration == 0:
                    initial_edges.append((previous.last.op.op_id, target_b.first.op.op_id))
                # Independently prove redundancy in the infinite template.
                issue_distance = source.operation.window-previous.operation.window
                require(index.actor_issue_covers(previous, source, issue_distance)
                        and issue_distance+distance == closure_distance,
                        "source prefix relation is not a proved steady-path closure")
                relations = (index.edge(previous, target_b, source_kind="start", distance=closure_distance,
                    rule="named_finite_boundary_closure", witnesses=(arrival.event_id, waiting.event_id)),)
            else:
                require(index.completion_covers(previous, target_b, 0),
                        "initial named arrival lacks a completed prologue witness")
            index.mark(arrival, ordinal, "absorbed_by_verified_transformation", "named_source_prefix_generation",
                       relations=relations, evidence=(identifier, generation, "not_a_negative_iteration_event"))
        require(len(covered_waits) == len(pre_w), "source named prefix wait has no matching arrival")
        for event, ordinal in pre_w:
            index.mark(event, ordinal, "absorbed_by_verified_transformation", "named_source_prefix_generation",
                       evidence=(identifier, "paired_source_initialization"))
    # Finite protocol startup, not a timing scheduler: mutually waiting first
    # operations cannot replace a missing priming arrival.
    pending = set(node for edge in initial_edges for node in edge)
    while pending:
        ready = {node for node in pending if not any(a in pending and b == node for a, b in initial_edges)}
        require(bool(ready), "named first generation is cyclic without an initial arrival")
        pending -= ready


def compiler_plan_events(index, owner, events):
    """Bind direct plan statements without treating their container as work.

    The retained recursive occurrence supplies the sole container exemption;
    neither event order nor an empty product snapshot identifies a statement.
    The complete event stream remains available to other protocol consumers.
    """
    statements = owner.pipeline_schedule.statements
    require(len(set(statements)) == len(statements), 'compiler plan has duplicate statement identities')
    require(len({e.event_id for e in events}) == len(events), 'compiler plan has duplicate event identities')
    by_source = {}
    for event in events:
        by_source.setdefault(event.source, []).append(event)
    require(all(len(by_source.get(source, ())) == 1 for source in statements),
            'compiler plan needs unique direct statement occurrences, not conditional/nested products')
    ordered = tuple(by_source[source][0] for source in statements)
    extra = tuple(e for e in events if e.source not in statements)
    if not extra:
        return ordered
    interpretation = index.neutral.queue_interpretation
    require(interpretation is not None, 'compiler plan container lacks recursive occurrence metadata')
    root = interpretation.requirements.completions.streams.inventory.root
    pending, matches = [root], []
    while pending:
        node = pending.pop()
        if node.source == owner.source:
            matches.append(node)
        pending.extend(child for _, child in node.children)
    require(len(matches) == 1 and matches[0].kind == 'loop'
            and matches[0].interpretation_status == 'interpreted' and not matches[0].gaps,
            'compiler plan needs a unique interpreted loop occurrence')
    bodies = [child for role, child in matches[0].children if role == 'body']
    require(len(bodies) == 1, 'compiler plan needs a unique recursive body')
    body = bodies[0]
    require(body.kind == 'sequence' and body.interpretation_status == 'interpreted'
            and not body.domain.empty and not body.gaps and not body.products and not body.product_keys,
            'compiler plan extra occurrence is not an empty interpreted sequence container')
    require(tuple(child.source for _, child in body.children) == statements,
            'compiler plan direct children disagree with statement order')
    require(len(extra) == 1 and body.event_ids == (extra[0].event_id,),
            'compiler plan contains unbound executable or repeated occurrences')
    container = extra[0]
    require(container.source == body.source and container.kind == 'sequence'
            and container.call is None and not container.products and not container.effects
            and not index.by_event.get(container.event_id),
            'compiler plan container carries executable work or effects')
    return ordered


def verify_compiler_schedule(index, events):
    """Finite direct-copy/synchronous-GEMM plan, before InjectSoftwarePipeline.

    This is a coordinate projection of required completions, not a scheduler.
    SourceEvent ordering alone is NOT an execution order in a compiler plan.
    """
    owner = temporal_loop(events[0])
    require(owner is not None and owner.pipeline_schedule is not None, 'missing compiler pipeline plan')
    plan = owner.pipeline_schedule
    count = integer(owner.extent)
    require(integer(owner.start) == 0 and count > 0, 'compiler plan needs a known zero-based source range')
    require(all(len(e.owning_loops) == 1 and temporal_loop(e).source == owner.source for e in events),
            'compiler plan crosses source loop scopes')
    ordered = compiler_plan_events(index, owner, events)
    raw = dict(plan.annotations)
    def array(name):
        require(name in raw, 'compiler plan is missing ' + name)
        try:
            return tuple(integer(value) for value in raw[name])
        except TypeError:
            raise Refusal('SYNC_PROTOCOL_UNPROVEN', 'compiler plan array is not a sequence: ' + name)
    stages, orders = array('software_pipeline_stage'), array('software_pipeline_order')
    flags, groups = array('software_pipeline_async_producers'), array('software_pipeline_async_producer_groups')
    async_stages = array('software_pipeline_async_stages')
    size = len(ordered)
    require(all(len(values) == size for values in (stages, orders, flags, groups)),
            'compiler plan arrays do not cover actual statements')
    require(sorted(orders) == list(range(size)), 'compiler plan order is not a permutation')
    require(min(stages) == 0 and all(stage >= 0 for stage in stages), 'compiler plan stages must be nonnegative')
    require('tl_pipelined_num_stages' in raw and integer(raw['tl_pipelined_num_stages']) == max(stages)+1,
            'compiler stage range disagrees with the declared plan')
    require(len(set(async_stages)) == len(async_stages) and set(async_stages) == {s for s, f in zip(stages, flags) if f == 1},
            'compiler asynchronous stage membership is inconsistent')
    bindings, frontiers, kinds = [], [], []
    for event, flag, group in zip(ordered, flags, groups):
        require(not event.effects and event.call is not None and event.kind == 'evaluate',
                'compiler plan mixes explicit effects or non-call statements')
        products = index.by_event.get(event.event_id, ())
        require(len(event.products) == len(products) == 1 and products[0].product_index == 0,
                'compiler plan source statement has ambiguous products')
        binding = products[0]
        name = event.call.name
        if name == 'tl.tileop.copy':
            require(binding.operation.kind == 'load' and flag == 1 and group >= 0,
                    'compiler async producer is not a direct global-to-shared copy')
            writes = [a for a in binding.operation.accesses if a.mode == 'write']
            require(len(writes) == 1 and writes[0].storage.scope.startswith('shared'),
                    'compiler producer destination is not shared storage')
            kinds.append('copy')
        else:
            require(name == 'tl.tileop.gemm' and binding.operation.kind == 'gemm' and wgmma_wait(event) == 0
                    and flag == 0 and group == -1,
                    'compiler plan supports only direct copies and synchronous tile GEMM')
            kinds.append('gemm')
        domain(event)
        bindings.append(binding)
        frontiers.append(group_frontier(index, event))
    require(len({domain(e) for e in ordered}) == 1, 'compiler plan changes participating threads')
    require(len({(b.first.launch, b.first.chain) for b in bindings}) == 1,
            'compiler plan maps to different public execution scopes')
    require(any(kind == 'copy' for kind in kinds) and any(kind == 'gemm' for kind in kinds),
            'compiler plan is outside the direct copy/GEMM protocol')
    require(all(stage == 0 for stage, kind in zip(stages, kinds) if kind == 'copy'),
            'compiler plan copies must be in stage zero')
    require(all(stage == max(stages) for stage, kind in zip(stages, kinds) if kind == 'gemm'),
            'compiler plan synchronous GEMMs must share the maximum stage')
    # Logical producer/consumer order must agree with the compiler coordinates.
    for i, kind in enumerate(kinds):
        if kind != 'copy':
            continue
        written = {a.storage.storage_id for a in bindings[i].operation.accesses if a.mode == 'write'}
        readers = [j for j, other in enumerate(kinds) if other == 'gemm' and written &
                   {a.storage.storage_id for a in bindings[j].operation.accesses if a.mode == 'read'}]
        require(bool(readers) and all((stages[i], orders[i]) < (stages[j], orders[j]) for j in readers),
                'compiler plan contradicts logical copy-to-GEMM data flow')
    proofs = []
    for i, kind in enumerate(kinds):
        if kind != 'gemm':
            continue
        source = bindings[i]
        for j, target in enumerate(frontiers):
            physical = 0 if orders[j] > orders[i] else 1
            logical = physical + stages[i] - stages[j]
            distance = logical + target.window - source.operation.window
            lower, upper = max(0, -logical), min(count, count-logical)
            relation = None
            treatment = 'outside_finite_source_domain'
            if lower < upper:
                treatment = 'represented_by_official_inference'
                if not index.completion_covers(source, target, distance):
                    relation = index.edge(source, target, distance=distance,
                        rule='compiler_pipeline_wait_completion', witnesses=(ordered[i].event_id, ordered[j].event_id))
                    treatment = 'represented_by_explicit_relation'
            proofs.append((ordered[i].event_id, ordered[j].event_id, logical, distance,
                           (lower, max(lower, upper)), treatment, relation.name if relation else None))
    statements = tuple((e.event_id, e.source.node_id, 0, stage, order, flag, group)
                       for e, stage, order, flag, group in zip(ordered, stages, orders, flags, groups))
    return PipelineScheduleWitness(owner.source.node_id, count, statements, async_stages, tuple(proofs))


def verify_groups(index, arrivals, *, local_unresolved=False):
    streams = {}
    for event in index.events.values():
        streams.setdefault((domain(event), _epoch(event)), []).append(event)
    def between(event, ordinal, pending, previous, working=None):
        working = index if working is None else working
        effect = event.effects[ordinal]
        if (event.event_id, ordinal) in arrivals:
            witness = arrivals[(event.event_id, ordinal)]
            from .contracts import BarrierArrivalWitness
            if isinstance(witness, BarrierArrivalWitness):
                from .dependencies.barrier_projection import arrival_covers
                return arrival_covers(witness, working, event, pending)
            return {b.last.op.op_id for b in pending} <= witness
        if effect.call == "tl.warpgroup_fence_operand":
            require(len(effect.operands) == 4 and integer(effect.operands[2], event) == 0,
                    "unsupported WGMMA register fence range")
            data = effect.operands[1]
            writes = [access for binding in pending for access in binding.operation.accesses if access.mode == "write"]
            require(any(same_object(access.storage.data, data) for access in writes),
                    "WGMMA register fence does not refer to a waited result")
            working.mark(event, ordinal, "outside_timing_model", "compiler_operand_fence_after_checked_wait",
                       evidence=("register_visibility_is_not_a_separate_timed_resource",))
            return True
        return False
    plans, projections = [], []
    # Fixed boundary occurrences establish point witnesses before the retained
    # body is considered. This changes projection order, not source issue order.
    for events in sorted(streams.values(), key=lambda es: temporal_loop(es[0]) is not None):
        if not any(wgmma_wait(e) is not None or root_effect(e, {"tl.wait_wgmma", "tl.warpgroup_wait"}) for e in events):
            continue
        owner = temporal_loop(events[0])
        if owner is not None and owner.pipeline_schedule is not None:
            plans.append(verify_compiler_schedule(index, events))
            continue
        from .dependencies.queue_projection import project_queue_epoch
        projection = project_queue_epoch(index, events,
            lambda working, e, o, p, prev: between(e, o, p, prev, working))
        projections.append(projection)
        if projection.status == 'recursive_consumed':
            continue
        if local_unresolved:
            projections[-1] = replace(projection, status='unresolved')
            for event in events:
                for ordinal in event.root_effect_indices:
                    if ((event.event_id, ordinal) not in index.coverage and
                            event.effects[ordinal].call in (
                                'tl.wait_wgmma', 'tl.warpgroup_wait', 'tl.warpgroup_fence_operand')):
                        index.mark(event, ordinal, 'uninterpreted', 'recursive_queue_unresolved',
                                   evidence=(projection.reason,))
            continue
        pending, waits = group_relations(index, events, release_cover=between)
        if pending:
            owner = temporal_loop(events[0])
            require(owner is not None, 'non-temporal trailing wait needs an explicit source exit witness')
            target = None
            for event in events:
                products = index.by_event.get(event.event_id, ())
                if products:
                    target = group_frontier(index, event)
                    break
                for ordinal, effect in enumerate(event.effects):
                    require(effect.call in WAIT and (event.event_id, ordinal) in index.coverage,
                            'effect before next-iteration frontier lacks a completion witness')
            require(target is not None, 'temporal wait has no next-iteration modeled issue frontier')
            relations = tuple(index.edge(source, target,
                distance=1 + target.window-source.operation.window,
                rule='wgmma_loop_completion_frontier', witnesses=tuple(e.event_id for e, _ in waits))
                for source in pending if not index.completion_covers(source, target,
                    1 + target.window-source.operation.window))
            for event, ordinal in waits:
                if ordinal is not None:
                    index.mark(event, ordinal,
                               'represented_by_explicit_relation' if relations else 'represented_by_official_inference',
                               'checked_loop_completion_frontier', relations=relations,
                               evidence=('next_iteration_frontier_and_final_loop_completion',)
                               + tuple(binding.last.op.op_id for binding in pending))
    return tuple(plans), tuple(projections)


def verify_effects(neutral, emitted, sight):
    """Validate the finite supported protocol set and return explicit evidence."""
    index = ProtocolIndex(neutral, emitted, sight)
    if not neutral.effects and not neutral.reroll_candidates and not any(
            e.call and e.call.name in ('tl.tileop.wgmma_gemm', 'tl.tileop.gemm') for e in neutral.source_events):
        return ProtocolResult()
    import tilelang
    require(str(tilelang.__version__).split('+')[0] == '0.1.12',
            "finite call-group semantics are pinned to TileLang 0.1.12")
    projections = project_boundaries(index)
    from .dependencies.barrier_projection import project_barriers
    barrier_projection, arrivals = project_barriers(index)
    if barrier_projection.status == "not_selected":
        channels = copy_channels(index)
        arrivals = verify_channels(index, channels)
    elif barrier_projection.status == "unresolved":
        # Selected but unresolved semantics stay visible. Do not silently run
        # the superseded channel parser or hit its final unchecked-effect guard.
        for event in neutral.source_events:
            for ordinal in range(len(event.effects)):
                if event.effects[ordinal].call in WAIT | ARRIVE | EXPECT:
                    index.mark(event, ordinal, "uninterpreted", "recursive_barrier_unresolved",
                               evidence=barrier_projection.gaps)
    verify_named(index)
    compiler_schedules, queue_projections = verify_groups(index, arrivals,
        local_unresolved=barrier_projection.status == "unresolved")
    for event in neutral.source_events:
        for ordinal, effect in enumerate(event.effects):
            if (event.event_id, ordinal) in index.coverage:
                continue
            if effect.category == "register_control":
                index.mark(event, ordinal, "outside_timing_model", "register_allocation_not_proved",
                           evidence=("register_budget_is_not_final_allocation",))
            elif effect.category == "collective":
                index.mark(event, ordinal, "outside_timing_model", "collective_lane_schedule_not_modeled",
                           evidence=("arithmetic_work_is_handled_by_operation_translation",))
            else:
                raise Refusal("SYNC_PROTOCOL_UNPROVEN", "effect occurrence %d:%d (%s) lacks a checked protocol"
                              % (event.event_id, ordinal, effect.call))
    expected = {(e.event_id, i) for e in neutral.source_events for i in range(len(e.effects))}
    require(index.coverage.keys() == expected, "effect occurrence accounting is incomplete")
    return ProtocolResult(tuple(index.relations), tuple(index.coverage[key] for key in sorted(index.coverage)),
                          projections, tuple(projections), compiler_schedules,
                          queue_projections=queue_projections,
                          barrier_projection=barrier_projection)


def supplement(neutral, emitted, sight):
    result = verify_effects(neutral, emitted, sight)
    official = emitted.program
    projection = result.barrier_projection
    if projection is not None and projection.status == "recursive_consumed":
        removed = set(projection.removed_slots)
        flips = {(f.launch, f.scope, f.operation): f for f in projection.flips}
        def rewrite(region, launch, scope=()):
            if isinstance(region, sight.Sequence):
                return replace(region, children=tuple(rewrite(x, launch, scope) for x in region.children))
            if isinstance(region, sight.Loop):
                return replace(region, **{s: None if getattr(region, s) is None else
                    rewrite(getattr(region, s), launch, scope+((region.loop_id, s),))
                    for s in ("prologue", "body", "epilogue")})
            if isinstance(region, sight.Pipeline):
                owned = [f for f in projection.flips if f.launch == launch and f.scope == scope]
                return replace(region,
                    buffer_slots=tuple(s for s in region.buffer_slots
                        if (launch, scope, s.buffer) not in removed),
                    dependencies=tuple(d for d in region.dependencies
                        if not any(d in f.replaced_dependencies for f in owned)),
                    actors=tuple(replace(a, sequence=(), resource=None)
                        if any(a.name == f.actor for f in owned) else a for a in region.actors))
            return region
        official = replace(official, launches=tuple(replace(l, body=rewrite(l.body, l.name))
                                                    for l in official.launches))
        emitted = replace(emitted, sources=tuple(
            replace(s, origin="source_barrier_flip", source_nodes=tuple(
                dict.fromkeys(s.source_nodes+tuple(n.node_id for n in flips[
                    (s.launch, s.scope, s.operation)].sources))))
            if (s.launch, s.scope, s.operation) in flips else s for s in emitted.sources))
    official = inject_relations(official, result.relations, sight)
    return replace(emitted, program=official, relations=emitted.relations+result.relations, protocol=result)


def protocol_payload(result):
    if result is None:
        return None
    def boundary_limitation(projection):
        extensions = [w for q in result.queue_projections for w in q.template_extensions
                      if w.provenance == projection.actor+':'+projection.policy]
        notes = ["Template-prefix completion approximation at iteration 0: %s.done -> %s.start; "
                 "the actual first frontier is %s. This is not an exact source edge."
                 % (w.source,w.target,w.frontier) for w in extensions]
        return " ".join([projection.limitation]+notes)
    def fact(value):
        if hasattr(value, 'fields') and hasattr(value, 'kind'):
            return {'type': value.kind, **{name: fact(item) for name, item in value.fields
                                          if name not in ('data', 'physical_binding')}}
        if isinstance(value, (tuple, list)):
            return [fact(item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)
    def work(snapshot):
        if snapshot is None:
            return None
        value = fields(snapshot)
        return {"kind": value["kind"], "arithmetic": value["ops"], "compute_dtype": value["compute_dtype"],
                'source_operation': fact(snapshot),
                "accesses": [{"storage_id": access_storage(a), "mode": a["mode"], "extents": a["extents"],
                              "executed_elements": a["executed_elements"]} for a in snapshot_accesses(snapshot)]}
    barrier = result.barrier_projection
    def handoff_payload(candidate):
        h = candidate.handoff
        visit, lower, upper = h.context.applicability
        def leg_payload(leg):
            return {"operation": leg.endpoint.operation, "event": leg.endpoint.event,
                    "distance_to_or_from_flip": leg.distance,
                    "source_nodes": [s.node_id for s in leg.sources]}
        return {"barrier": {"kind": h.identity.kind, "token": h.identity.token,
                            "scope": h.identity.scope.node_id},
                "slot": fact(h.slot), "generation": str(h.generation),
                "epoch": [a.source.node_id for a in h.epoch],
                "target_loop": fact(h.context.coordinate),
                "ordinal_bounds_inclusive": [lower, upper],
                "source_slot_visit": None if visit is None else {"begin": visit.begin, "end": visit.end,
                                      "period": visit.period, "residue": visit.residue},
                "initially_satisfied": h.initially_satisfied,
                "incoming": [leg_payload(leg) for leg in h.incoming],
                "outgoing": [leg_payload(leg) for leg in h.outgoing],
                "gaps": list(candidate.gaps)}
    return {"barrier_projection": None if barrier is None else {
                "status": barrier.status, "families": barrier.families,
                "retained_flips": [{"launch": f.launch, "scope": fact(f.scope),
                                   "operation": f.operation, "buffer": f.buffer, "actor": f.actor,
                                   "source_nodes": [s.node_id for s in f.sources]} for f in barrier.flips],
                "gaps": list(barrier.gaps), "removed_slots": fact(barrier.removed_slots),
                "slot_policy": ("retained_official_unverified_unmigrated"
                                if barrier.status == "unresolved" else
                                "retired_owned_lifetimes" if barrier.status == "recursive_consumed"
                                else "unchanged"),
                "relations": [r.name for r in barrier.relations],
                "handoff_evidence": [handoff_payload(h) for h in barrier.handoffs]},
            "queue_projection": [{"status": p.status, "reason": p.reason,
                "sources": [s.node_id for s in p.sources],
                "occurrence_mappings": [{"source_product": m.key, "target_path": m.target_path,
                    "target_loop": m.target_loop, "kind": m.kind,
                    "source_loop": m.source_axis.source.node_id if m.source_axis is not None else None,
                    "source_interval": m.source_interval, "target_iteration": str(m.iteration),
                    "target_interval": m.target_interval, "provenance": m.provenance}
                    for m in p.mappings],
                "fixed_point_coverage": [{"kind": w.kind, "source": w.source, "target": w.target,
                    "distance": w.distance, "interval": w.interval, "source_product": w.source_key,
                    "target_product": w.target_key, "waits": [s.node_id for s in w.waits],
                    "provenance": w.provenance} for w in p.fixed_coverage],
                "template_extensions": [{"kind": w.kind, "source": w.source, "target": w.target,
                    "actual_frontier": w.frontier, "distance": w.distance, "interval": w.interval,
                    "source_product": w.source_key, "target_product": w.target_key,
                    "waits": [s.node_id for s in w.waits], "provenance": w.provenance}
                    for w in p.template_extensions],
                "relations": [r.name for r in p.relations]} for p in result.queue_projections],
            "effects": [{"event_id": c.event_id, "effect_index": c.effect_index, "treatment": c.treatment,
                          "source_node": c.source_node, "call": c.call,
                          "rule": c.rule, "relations": [r.name for r in c.relations],
                          "storage_ids": c.storage_ids, "evidence": c.evidence} for c in result.coverage],
            "compiler_pipeline_schedules": [{"source_loop": p.source_loop, "iterations": p.iterations,
                "statements": p.statements, "async_stages": p.async_stages, "completion_obligations": p.relations,
                "coordinate_rule": p.coordinate_rule, "limitation": p.limitation} for p in result.compiler_schedules],
            "boundary_approximations": [{"actor": p.actor, "policy": p.policy, "limitation": boundary_limitation(p),
                'scheduling_policy': 'default_macro_boundary_projection_not_literal_source_trace',
                'source_initializations': [work(s) for s in p.source_initializations],
                'source_first': [work(s) for s in p.source_first], 'source_last': [work(s) for s in p.source_last],
                "source_steady_iterations": p.source_iterations, "template_iterations": p.template_iterations,
                "mappings": p.occurrence_mappings,
                "work_changes": [{"boundary": boundary, "source_product": key,
                                  "source": work(source), "template": work(template)}
                                 for boundary, key, source, template in p.work_changes]} for p in result.approximations]}
