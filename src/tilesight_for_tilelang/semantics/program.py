"""Normalize roles, iterations and values into one neutral Program."""

from __future__ import annotations
from collections import OrderedDict
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple
from ..capture import Capture
from ..errors import Refusal
from .contracts import Buf, CtaTrips, LoopN, Op, Program, Slice, StateDependency
from .accesses import operation_values, validate_value_projection, validate_program_accesses, freeze_slice, full_write_satisfies
from .provenance import semantic_nodes, source_union
from .collector import freeze, occurrences
from .contracts import RerollCandidate


from .analyze import _Walker


def _ring_offset(ring: Tuple[str, int], slots: int) -> int:
    """Iteration of a ring access: a read sees the latest earlier write, a write fills a slot ahead."""

    access, c = ring
    r = c % slots
    if access == "write":
        return r
    return r - slots if r else 0


def _reads(op: Op) -> List[str]:
    return operation_values(op, "read")


def _writes(op: Op) -> List[str]:
    return operation_values(op, "write")


def _offsets(body: List[Op], bufs: Dict[str, Buf]) -> List[int]:
    """Iteration offset of every body operation relative to the loop variable."""

    offsets: List[Optional[int]] = []
    last_writer: Dict[str, int] = {}
    for position, op in enumerate(body):
        known: List[int] = []
        if op.ring is not None:
            ring_buffer = next((n for n in _reads(op) + _writes(op) if bufs[n].slots), None)
            known.append(_ring_offset(op.ring, bufs[ring_buffer].slots if ring_buffer else 1))
        for name in _reads(op):
            writer = last_writer.get(name)
            if writer is not None and offsets[writer] is not None:
                known.append(offsets[writer])
        offsets.append(max(known) if known else None)
        for name in _writes(op):
            last_writer[name] = position
    for position, op in enumerate(body):
        if offsets[position] is not None:
            continue
        outputs = set(_writes(op))
        consumer = next((offsets[j] for j in range(position + 1, len(body))
                         if outputs & set(_reads(body[j])) and offsets[j] is not None), None)
        offsets[position] = consumer if consumer is not None else 0
    return [int(o) for o in offsets]


def _by_name(ops: List[Op], names: List[str]) -> List[Op]:
    table = {op.name: op for op in ops}
    return [table[name] for name in names]


def _signature(op: Op, bufs: Dict[str, Buf]) -> Tuple[Any, ...]:
    return (op.kind, tuple(bufs[n].base or n for n in op.inputs), bufs[op.output].base if op.output else None)


def _reroll(items: List[Any], role: str, bufs: Dict[str, Buf], notes: List[str],
            removed_sources: Optional[List[Any]] = None, candidates=None, collector=None) -> List[Any]:
    before_snapshot = tuple(freeze(item) for item in items) if candidates is not None else ()
    before_buffers = freeze(bufs) if candidates is not None else ()
    source_products = collector.source_products(items) if collector is not None else ()
    before_locations = [(path, id(item)) for path, item in occurrences(items)]
    before = list(semantic_nodes(items))
    result = _reroll_impl(items, role, bufs, notes)
    if candidates is not None:
        after_locations = {}
        for path, item in occurrences(result):
            after_locations.setdefault(id(item), []).append(path)
        candidates.append(RerollCandidate(role, before_snapshot, tuple(freeze(item) for item in result),
            tuple((path, target) for path, key in before_locations for target in after_locations.get(key, ())),
            tuple(path for path, key in before_locations if key not in after_locations),
            buffers=before_buffers, suppressed_markers=tuple(freeze(marker) for node in result
                if isinstance(node, LoopN) for marker in getattr(node, "_syncs", ())),
            source_products=source_products))
    after = list(semantic_nodes(result))
    retained = {id(node) for node in after}
    removed = source_union(*(node.sources for node in before if id(node) not in retained))
    if removed_sources is not None:
        removed_sources.extend(removed)
    loops = [node for node in result if isinstance(node, LoopN)]
    if len(loops) == 1:
        loops[0].transformation_sources = source_union(loops[0].transformation_sources, removed)
    return result


def _reroll_impl(items: List[Any], role: str, bufs: Dict[str, Buf], notes: List[str]) -> List[Any]:
    """Re-roll a hand-pipelined role loop (peeled first iteration, drained last) into uniform iterations."""

    loops = [i for i, x in enumerate(items) if isinstance(x, LoopN)]
    if len(loops) != 1:
        return [x for x in items if not (isinstance(x, Op) and x.kind == "barrier")]
    position = loops[0]
    loop: LoopN = items[position]
    if any(isinstance(x, LoopN) for x in loop.body):
        return items
    issued = list(loop.body)
    real = [op for op in issued if op.kind != "barrier"]
    offsets = _offsets(real, bufs)
    low, high = min(offsets), max(offsets)
    for op, offset in zip(real, offsets):
        op.window = offset              # role-local; normalized once roles are merged
    pre_counts: Dict[Tuple[str, int], int] = {}
    for x in items[:position]:
        if isinstance(x, Op) and x.kind == "barrier":
            pre_counts[x.barrier] = pre_counts.get(x.barrier, 0) + 1
    loop.meta[role] = {"start": getattr(loop, "_start", 0), "pre": pre_counts}
    # Markers: an arrive follows the operation issued before it; a sync gates the next one.
    statements = [op for _o, _i, op in sorted(((-o, i, op) for i, (op, o) in enumerate(zip(real, offsets))),
                                              key=lambda e: (e[0], e[1]))]
    for i, op in enumerate(issued):
        if op.kind != "barrier":
            continue
        if op.barrier[0] == "arrive":
            before = next((x for x in reversed(issued[:i]) if x.kind != "barrier"), None)
            if before is None:
                raise Refusal("BARRIER_UNSUPPORTED", "%s: arrive before any operation of the iteration" % role)
            op.window = before.window
            statements.insert(statements.index(before) + 1, op)
        else:
            gated = next((x for x in issued[i + 1:] if x.kind != "barrier"), None)
            if gated is None:
                raise Refusal("BARRIER_UNSUPPORTED", "%s: sync after every operation of the iteration" % role)
            op.output = gated.name   # the operation this wait releases
    loop.issue_order[role] = [op.name for op in issued if not (op.kind == "barrier" and op.barrier[0] == "sync")]
    loop.body = [op for op in statements]
    loop._syncs = [op for op in issued if op.kind == "barrier" and op.barrier[0] == "sync"]  # type: ignore[attr-defined]
    items = [x for x in items[:position] if not (isinstance(x, Op) and x.kind == "barrier")] + [loop] + \
        [x for x in items[position + 1:] if not (isinstance(x, Op) and x.kind == "barrier")]
    position = items.index(loop)
    if high == low:
        return items
    if any(op.initialization is not None for op in semantic_nodes(items) if isinstance(op, Op)):
        raise Refusal("PIPELINE_INITIALIZATION_UNSUPPORTED", "reroll requires a proof preserving per-operation first writes")
    if high - low != 1:
        raise Refusal("PIPELINE_DEPTH_UNSUPPORTED", "%s: operations span %d iterations" % (role, high - low + 1))
    ahead = [_signature(op, bufs) for op in real if op.window == high and op.kind == "gemm"]
    behind = [_signature(op, bufs) for op in real if op.window == low and op.kind == "gemm"]
    pre, post = items[:position], items[position + 1:]
    pre_gemms = [i for i, x in enumerate(pre) if isinstance(x, Op) and x.kind == "gemm"]
    if not ahead or not pre_gemms:
        raise Refusal("PIPELINE_PEEL_UNSUPPORTED", "%s: no peeled first iteration to match" % role)
    peel = pre[pre_gemms[0]:]
    if [_signature(x, bufs) for x in peel if isinstance(x, Op) and x.kind == "gemm"] != ahead \
            or any(isinstance(x, LoopN) or x.kind in ("load", "store") for x in peel):
        raise Refusal("PIPELINE_PEEL_UNSUPPORTED", "%s: the operations before the loop are not its first iteration" % role)
    post_gemms = [i for i, x in enumerate(post) if isinstance(x, Op) and x.kind == "gemm"]
    if not behind or not post_gemms:
        raise Refusal("PIPELINE_PEEL_UNSUPPORTED", "%s: no drained last iteration to match" % role)
    drain = post[:post_gemms[len(behind) - 1] + 1]
    if [_signature(x, bufs) for x in drain if isinstance(x, Op) and x.kind == "gemm"] != behind \
            or any(isinstance(x, LoopN) or x.kind in ("load", "store") for x in drain):
        raise Refusal("PIPELINE_PEEL_UNSUPPORTED", "%s: the operations after the loop are not its last iteration" % role)
    folded = len(peel) + len(drain) - sum(1 for o in offsets if o in (high, low))
    notes.append("%s: first iteration peeled and last drained in the source; translated as %s uniform iterations "
                 "(%d peeled operations folded%s)" % (role, str(loop.trips + 1), len(peel) + len(drain),
                                                   "" if not folded else ", %+d against the loop body" % folded))
    loop.trips += 1
    return pre[:pre_gemms[0]] + [loop] + post[len(drain):]


def _actor_names(walked: List[Tuple[Optional[Tuple[int, int]], Any]]) -> Dict[Tuple[int, int], str]:
    intervals: List[Tuple[int, int]] = []
    for actor, _item in walked:
        if actor is not None and actor not in intervals:
            intervals.append(actor)
    names: Dict[Tuple[int, int], str] = {}
    consumers = 0
    for interval in sorted(intervals):
        flat: List[Op] = []
        for actor, item in walked:
            if actor == interval:
                flat.extend(item.body if isinstance(item, LoopN) else [item])
        if flat and all(op.kind == "load" for op in flat if isinstance(op, Op)):
            names[interval] = "producer" if "producer" not in names.values() else "producer%d" % len(names)
        else:
            names[interval] = "consumer" if consumers == 0 else "consumer%d" % consumers
            consumers += 1
    return names


def _tag(item: Any, actor: str) -> Any:
    if isinstance(item, Op):
        item.actor = actor
        return item
    for attr in ("body", "prologue", "epilogue"):
        for x in getattr(item, attr):
            _tag(x, actor)
    return item


def _rename_axis(items: List[Any], old: str, new: str) -> None:
    for op in items:
        if isinstance(op, LoopN):
            _rename_axis(op.body + op.prologue + op.epilogue, old, new)
            continue
        for attr in ("src", "dst"):
            value = getattr(op, attr)
            if isinstance(value, Slice):
                setattr(op, attr, Slice(value.tensor, tuple(
                    ("tile", new) if item == ("tile", old) else
                    (("pick", tuple(new if a == old else a for a in item[1])) if item[0] == "pick" else item)
                    for item in value.items)))


def _structure(walked: List[Tuple[Optional[Tuple[int, int]], Any]], walker: _Walker) -> Tuple[List[Any], Tuple[str, ...]]:
    walker.transformation_sources = []
    walker.reroll_candidates = []
    actors = {actor for actor, _ in walked if actor is not None}
    if not actors:
        items = [item for _a, item in walked]
        for item in items:
            if isinstance(item, LoopN):
                _offsets_into_windows(item, walker.bufs)
        return items, ()
    names = _actor_names(walked)
    shared = [item for actor, item in walked if actor is None]
    if shared:
        raise Refusal("THREAD_PARTITION_UNSUPPORTED", "work outside every role of a warp-specialized kernel")
    streams: "OrderedDict[str, List[Any]]" = OrderedDict()
    for actor, item in walked:
        streams.setdefault(names[actor], []).append(_tag(item, names[actor]))
    for role in list(streams):
        streams[role] = _reroll(streams[role], role, walker.bufs, walker.notes, walker.transformation_sources,
                                walker.reroll_candidates, walker._events())
    loops = {role: [x for x in items if isinstance(x, LoopN)] for role, items in streams.items()}
    if any(len(v) > 1 for v in loops.values()):
        raise Refusal("WS_LOOP_STRUCTURE_UNSUPPORTED", "a role runs more than one loop: %s"
                      % {k: [l.name for l in v] for k, v in loops.items() if len(v) > 1})
    with_loop = [role for role, v in loops.items() if v]
    if not with_loop:
        return [x for items in streams.values() for x in items], tuple(streams)
    trips = {loops[role][0].trips for role in with_loop}
    if len(trips) != 1:
        raise Refusal("WS_LOOP_STRUCTURE_UNSUPPORTED", "role loops run different iteration counts %s" % sorted(trips))
    first = loops[with_loop[0]][0]
    merged = LoopN(first.name, first.trips, None)
    syncs: List[Op] = []
    for role, items in streams.items():
        position = next((i for i, x in enumerate(items) if isinstance(x, LoopN)), None)
        if position is None:
            merged.prologue.extend(items)
            continue
        loop = items[position]
        merged.sources = source_union(merged.sources, loop.sources)
        merged.transformation_sources = source_union(merged.transformation_sources, loop.transformation_sources)
        if loop.stages is not None:
            merged.stages = max(merged.stages or 0, loop.stages)
        merged.prologue.extend(items[:position])
        merged.body.extend(loop.body)
        merged.epilogue.extend(items[position + 1:])
        merged.issue_order.update(loop.issue_order)
        merged.meta.update(loop.meta)
        syncs.extend(getattr(loop, "_syncs", []))
        if loop.name != merged.name:
            _rename_axis(loop.body, loop.name, merged.name)
    body_ops = [op for op in merged.body if isinstance(op, Op)]
    if body_ops:
        low = min(op.window for op in body_ops)
        for op in body_ops:
            op.window -= low
    _pair_barriers(merged, syncs, walker.notes)
    rings = [walker.bufs[n].slots for op in merged.body if isinstance(op, Op) for n in _writes(op) if walker.bufs[n].slots]
    merged.stages = max([merged.stages or 0] + rings) or 1
    return [merged], tuple(streams)


def _pair_barriers(loop: LoopN, syncs: List[Op], notes: List[str]) -> None:
    """Each named-barrier generation pairs one arrive with one sync of the same barrier.

    Counting the events a role issues before its loop aligns the generations; the
    resulting ``after`` constraint releases the gated operation ``distance`` logical
    iterations after the arrive.
    """

    arrives = [op for op in loop.body if isinstance(op, Op) and op.kind == "barrier"]
    by_name = {op.name: op for op in loop.body if isinstance(op, Op)}
    ids = sorted({op.barrier[1] for op in arrives} | {op.barrier[1] for op in syncs})
    for barrier in ids:
        a = [op for op in arrives if op.barrier[1] == barrier]
        s = [op for op in syncs if op.barrier[1] == barrier]
        if len(a) != 1 or len(s) != 1 or a[0].actor == s[0].actor:
            raise Refusal("BARRIER_UNSUPPORTED", "named barrier %d: %d arrives and %d syncs per iteration"
                          % (barrier, len(a), len(s)))
        arrive, sync = a[0], s[0]
        meta_a, meta_s = loop.meta[arrive.actor], loop.meta[sync.actor]
        shift = (meta_a["pre"].get(("arrive", barrier), 0) - meta_a["start"]) \
            - (meta_s["pre"].get(("sync", barrier), 0) - meta_s["start"])
        gated = by_name[sync.output]
        distance = shift + gated.window - arrive.window
        if distance < 0:
            raise Refusal("BARRIER_UNSUPPORTED", "named barrier %d releases an earlier iteration" % barrier)
        loop.hints.append((arrive.name, gated.name, distance))
        notes.append("named barrier %d: %s waits for %s's arrive (%d iteration%s later)"
                     % (barrier, gated.name, arrive.actor, distance, "" if distance == 1 else "s"))


def _offsets_into_windows(loop: LoopN, bufs: Dict[str, Buf]) -> None:
    body = [op for op in loop.body if isinstance(op, Op)]
    if len(body) != len(loop.body):
        return
    offsets = _offsets(body, bufs)
    low = min(offsets) if offsets else 0
    for op, offset in zip(body, offsets):
        op.window = offset - low


def _operation_accesses(nodes, mode):
    for op in semantic_nodes(nodes):
        if isinstance(op, Op):
            for access in op.accesses:
                if access.mode == mode and access.storage.scope != "global":
                    yield op, access


def _incoming_accesses(nodes):
    """Read-before-proved-write summary; a nested write is not a flat write."""
    latest = {}
    result = []
    for item in nodes:
        if isinstance(item, LoopN) and isinstance(item.trips, int) and item.trips == 0:
            continue
        if isinstance(item, Op):
            incoming = list(_operation_accesses([item], "read"))
        else:
            incoming = _incoming_accesses(item.prologue + item.body + item.epilogue)
        for op, access in incoming:
            previous = latest.get(access.value)
            if previous is None or not full_write_satisfies(op, access, *previous):
                result.append((op, access))
        for writer, write in _operation_accesses([item], "write"):
            if isinstance(item, Op):
                latest[write.value] = (writer, write)
            else:
                latest.pop(write.value, None)
    return result


def _mark_carried(items: List[Any], bufs: Dict[str, Buf]) -> None:
    """Classify state using physical writers, not body order or a bare name."""
    for item in items:
        if not isinstance(item, LoopN):
            continue
        if isinstance(item.trips, int) and item.trips == 0:
            item.state_dependencies = ()
            continue
        _mark_carried(item.prologue + item.body + item.epilogue, bufs)
        writers = {}
        for unit in item.body:
            for op, access in _operation_accesses([unit], "write"):
                writers.setdefault(access.value, []).append((unit, op, access))
        latest = {}
        facts = []
        for unit in item.body:
            incoming = (list(_operation_accesses([unit], "read")) if isinstance(unit, Op) else
                        _incoming_accesses(unit.prologue + unit.body + unit.epilogue))
            for op, access in incoming:
                name = access.value
                if name not in writers:
                    continue
                defining = writers[name]
                if isinstance(unit, LoopN):
                    defining = [entry for entry in defining if entry[0] is not unit]
                    if not defining:
                        continue
                previous = latest.get(name)
                if (isinstance(unit, Op) and previous is not None and isinstance(previous[0], Op)
                        and not bufs[name].slots and full_write_satisfies(op, access, previous[1], previous[2])):
                    continue
                if previous is not None and isinstance(unit, Op):
                    defining = [previous]
                initial = access.initialization_excluded
                if isinstance(unit, Op) and initial is not None and initial.loop not in item.sources:
                    raise Refusal("STATE_SCOPE_UNSUPPORTED", "%s first-write exclusion belongs to another loop scope" % op.name)
                first_entry = initial is None or initial.loop not in item.sources
                steady = not isinstance(item.trips, int) or item.trips > 1
                if isinstance(unit, LoopN) or any(isinstance(owner, LoopN) for owner, _writer, _write in defining):
                    relation, status, distance = "nested_scope", "requires_target_proof", None
                elif bufs[name].slots:
                    relation, status, distance = "ring", "explicit_ring", None
                elif any(writer.actor != op.actor for _owner, writer, _write in defining):
                    relation, status, distance = "cross_actor", "requires_target_proof", None
                elif any(not full_write_satisfies(op, access, writer, write) for _owner, writer, write in defining):
                    relation, status, distance = "participation_scope", "requires_target_proof", None
                else:
                    relation, distance = "recurrence", 1 if steady else None
                    status = "single_iteration_entry" if not steady else (
                        "register_carried" if bufs[name].storage == "register" else "requires_target_proof")
                    if status == "register_carried" and steady:
                        bufs[name].carried = True
                facts.append(StateDependency(item.sources, access.storage.storage_id, name, op.name,
                                             tuple(writer.name for _owner, writer, _write in defining), relation,
                                             first_entry, distance, access.participation, status,
                                             tuple(write.participation for _owner, _writer, write in defining)))
            for writer, write in _operation_accesses([unit], "write"):
                latest[write.value] = (unit, writer, write)
        item.state_dependencies = tuple(facts)
        unresolved = [fact for fact in facts if fact.status == "requires_target_proof"]
        if unresolved:
            fact = unresolved[0]
            raise Refusal("TARGET_STATE_RELATION_UNSUPPORTED",
                          "%s reads %s before a proved writer (%s); target state relation is not proved"
                          % (fact.reader, fact.value, fact.relation))


def _ssa(items: List[Any], bufs: Dict[str, Buf], _allocated=None, _continuation=()) -> None:
    """Give every extra write of a non-carried register buffer in a loop body its own version."""

    if _allocated is None:
        _allocated = set()
    for position, item in enumerate(items):
        if not isinstance(item, LoopN):
            continue
        if isinstance(item.trips, int) and item.trips == 0:
            continue
        following = list(items[position + 1:]) + list(_continuation)
        _ssa(item.prologue + item.body + item.epilogue, bufs, _allocated, following)
        current: Dict[str, str] = {}
        count: Dict[str, int] = {}
        for op in item.body:
            if not isinstance(op, Op):
                continue
            # Read versions are snapshotted before allocating any output version.
            reads = {name: current.get(name, name) for name in _reads(op)}
            writes = {name: name for name in _writes(op)}
            for name in writes:
                base = bufs[name]
                if base.carried or base.storage != "register":
                    continue
                count[name] = count.get(name, 0) + 1
                if count[name] == 1:
                    continue
                version = "%s__v%d" % (name, count[name] - 1)
                while version in _allocated:
                    count[name] += 1
                    version = "%s__v%d" % (name, count[name] - 1)
                if version in bufs:
                    raise Refusal("STATE_IDENTITY_UNSUPPORTED", "%s version collides with an existing value" % version)
                if op.kind in ("gemm", "reduce") and op.accumulate and name in reads and reads[name] != version:
                    raise Refusal("TARGET_STATE_VERSION_UNSUPPORTED",
                                  "%s reads %s but writes %s; target implicit accumulation cannot express separate versions"
                                  % (op.name, reads[name], version))
                bufs[version] = replace(base, name=version)
                _allocated.add(version)
                writes[name] = version
            renamed = []
            for access in op.accesses:
                value = (reads if access.mode == "read" else writes).get(access.value, access.value)
                renamed.append(access if value == access.value else replace(access, value=value))
            op.accesses = tuple(renamed)
            op.inputs = tuple(reads.get(n, n) for n in op.inputs)
            op.row_inputs = tuple(reads.get(n, n) for n in op.row_inputs)
            op.mapped_inputs = tuple(reads.get(n, n) for n in op.mapped_inputs)
            if isinstance(op.src, str):
                op.src = reads.get(op.src, op.src)
            if op.output:
                op.output = writes.get(op.output, op.output)
            if isinstance(op.dst, str):
                op.dst = writes.get(op.dst, op.dst)
            current.update(writes)
            validate_value_projection(op, verify_producers=False)
        # This node does not implement cross-scope SSA/phi transfer. A renamed
        # exit must not leave a later operation reading the old logical family.
        demanded = _incoming_accesses(item.epilogue + following)
        for name, version in current.items():
            if name == version:
                continue
            producer, written = next((op, access) for op, access in
                reversed(list(_operation_accesses(item.body, "write"))) if access.value == version)
            for reader, read in demanded:
                if read.value != name:
                    continue
                item.state_dependencies += (StateDependency(
                    item.sources, read.storage.storage_id, name, reader.name, (producer.name,),
                    "scope_exit", False, None, read.participation, "requires_target_proof",
                    (written.participation,)),)
                raise Refusal("TARGET_STATE_VERSION_UNSUPPORTED",
                              "%s reads %s outside %s, whose latest value is %s; cross-scope version transfer is not proved"
                              % (reader.name, name, item.name, version))


def _apply_splits(items: List[Any], splits: Dict[str, Tuple[str, str, int]]) -> None:
    """Picks recorded before a grid axis was split refer to both of its parts."""

    if not splits:
        return
    def split_slice(value, name):
        new_items = []
        for item in value.items:
            if item[0] == "tile" and item[1] in splits:
                raise Refusal("INDEX_UNSUPPORTED", "%s tiles grid axis %s, which is also split" % (name, item[1]))
            if item[0] == "pick":
                axes: List[str] = []
                for axis in item[1]:
                    axes.extend((splits[axis][0], splits[axis][1]) if axis in splits else (axis,))
                item = ("pick", tuple(axes))
            new_items.append(item)
        return Slice(value.tensor, tuple(new_items))

    for op in items:
        if isinstance(op, LoopN):
            _apply_splits(op.body + op.prologue + op.epilogue, splits)
            continue
        for attr in ("src", "dst"):
            value = getattr(op, attr)
            if not isinstance(value, Slice):
                continue
            setattr(op, attr, split_slice(value, op.name))
        op.accesses = tuple(replace(a, projection=replace(a.projection,
            source_slice=freeze_slice(split_slice(Slice(*a.projection.source_slice), op.name))))
            if a.projection is not None else a for a in op.accesses)


def prepare_program(capture: Capture, walker: _Walker, walked, *, cta_swizzle=None) -> Program:
    if walker.thread_extent is None:
        raise Refusal("LAUNCH_UNSUPPORTED", "no threadIdx.x binding in the planned kernel")
    if walker.thread_extent != capture.device.threads[0]:
        walker.notes.append("planned threadIdx.x=%d, device kernel threadIdx.x=%d; the device value is used"
                            % (walker.thread_extent, capture.device.threads[0]))
    items, actors = _structure(walked, walker)
    _apply_splits(items, walker.splits)
    _mark_carried(items, walker.bufs)
    _ssa(items, walker.bufs)
    validate_program_accesses([op for op in semantic_nodes(items) if isinstance(op, Op)])
    order = {"blockIdx.x": 0, "blockIdx.y": 1, "blockIdx.z": 2}
    grid: "OrderedDict[str, int]" = OrderedDict()
    for _var, name, extent in sorted(walker.grid, key=lambda e: order.get(walker.grid_tags.get(e[0], ""), 9)):
        split = walker.splits.get(name)
        if split:
            hi, lo, factor = split
            grid[lo] = factor
            grid[hi] = extent // factor
        else:
            grid[name] = extent
    for name, tensor in walker.tensors.items():
        if tensor.view is not None:
            if tensor.view[0] == "flat":
                part = "all elements of %s as one dimension" % tensor.source
            else:
                part = "; ".join("dim %d: %s" % (d, "block %d of every %d" % (v[2], v[1]) if v[0] == "blocks"
                                                  else "elements %d..%d" % (v[1], v[1] + v[2] - 1))
                                 for d, v in enumerate(tensor.view[1]) if v is not None) + " of " + tensor.source
            walker.notes.append("%s declares %s (the same bytes, re-indexed; cache reuse with other views is not "
                                "modeled)" % (name, part))
    varying: List[LoopN] = []

    def collect(nodes: List[Any]) -> None:
        for node in nodes:
            if isinstance(node, LoopN):
                if isinstance(node.trips, CtaTrips):
                    varying.append(node)
                collect(node.prologue + node.body + node.epilogue)

    collect(items)
    dispatch, coordinates = None, None
    if cta_swizzle is not None:
        from .dispatch_projection import project_dispatch
        dispatch, coordinates = project_dispatch(cta_swizzle, capture, walker, grid)
        walker.notes.append("CTA dispatch uses TileLang %s(panel_width=%d), source %s; "
                            "logical coordinates feed the official ExplicitOrder cache traversal and work groups."
                            % (cta_swizzle.mechanism, cta_swizzle.panel_width, cta_swizzle.source.node_id))
    groups, order_runs = walker.work_units(varying, coordinates=coordinates) if varying else ((), ())
    if varying:
        walker.notes.append("trip counts vary with the CTA (%s): %d work groups"
                            % (", ".join("%s = %s" % (l.name, l.trips) for l in varying), len(groups)))
    return Program(grid, capture.device.thread_count, walker.tensors, walker.bufs, items, actors,
                   walker.ws or bool(actors), walker.notes, walker.bindings, groups, order_runs,
                   transformation_sources=source_union(walker.transformation_sources),
                   effects=tuple(getattr(walker, "effects", ())),
                   call_sites=tuple(getattr(walker, "call_sites", ())),
                   source_events=tuple(walker._events().events),
                   barrier_declarations=tuple(walker._events().declarations),
                   reroll_candidates=tuple(walker.reroll_candidates),
                   source_product_bindings=walker._events().bindings(items),
                   loop_occurrences=tuple(getattr(walker, "loop_occurrences", ())), cta_dispatch=dispatch)
