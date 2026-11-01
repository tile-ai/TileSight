"""Finite named-barrier membership, certified independently of a candidate trace.

Only protocol instances are expanded. External waits remain in their existing
graphs: this certificate proves conditional generation membership, not liveness.
"""
from collections import defaultdict, deque
from dataclasses import replace
from ..domains import affine_rank, DomainPending
from ..series import Series


MAX_ACTIONS = 65536
MAX_CERTIFICATE_BITS = 256 * 1024 * 1024  # 32 MiB of ancestry payload
RULE = 'ordered_named_certified'


def instances(effects, events, rounds):
    if sum(e.occurrence.coordinates.count for e in effects) > MAX_ACTIONS:
        raise DomainPending('named_protocol_instance_budget')
    order = {e.event_id: i for i, e in enumerate(events)}
    groups = defaultdict(list)
    for index, effect in enumerate(effects):
        if effect.kind not in ('arrival', 'arrive_wait') or effect.requirements:
            raise DomainPending('named_protocol_action_pending')
        groups[effect.cell].append((index, effect))
    actions, queues = [], []
    for group in groups.values():
        peers = [e.occurrence for _, e in group]
        queue = []
        for index, effect in group:
            rank = affine_rank(effect.occurrence, peers, order, rounds)
            coordinates = effect.occurrence.coordinates
            for j in range(coordinates.count):
                action = len(actions)
                actions.append((index, coordinates.first + j * coordinates.step))
                queue.append((rank.first + j * rank.step, action))
        queue.sort()
        if [r for r, _ in queue] != list(range(len(queue))):
            raise DomainPending('named_protocol_source_order_pending')
        queues.append(tuple(a for _, a in queue))
    return tuple(actions), tuple(queues)


def candidate(effects, actions, queues):
    """Find one mapping; no result is accepted without certify()."""
    thresholds = {}
    for e in effects:
        if e.weight <= 0 or e.threshold <= 0:
            raise DomainPending('named_protocol_credit_invalid')
        if thresholds.setdefault(e.key, e.threshold) != e.threshold:
            raise DomainPending('named_protocol_threshold_epoch_pending')
    generations, credits, waiting = defaultdict(int), defaultdict(int), defaultdict(set)
    positions = [0] * len(queues)
    blocked, assigned = set(), [None] * len(actions)
    remaining = len(actions)
    while remaining:
        progress = False
        for cell, queue in enumerate(queues):
            if cell in blocked or positions[cell] == len(queue):
                continue
            action = queue[positions[cell]]
            effect = effects[actions[action][0]]
            key = effect.key
            assigned[action] = generations[key]
            credits[key] += effect.weight
            if credits[key] > thresholds[key]:
                raise DomainPending('named_protocol_credit_oversubscription')
            positions[cell] += 1
            remaining -= 1
            progress = True
            if effect.kind == 'arrive_wait':
                blocked.add(cell)
                waiting[key].add(cell)
            if credits[key] == thresholds[key]:
                generations[key] += 1
                credits[key] = 0
                blocked.difference_update(waiting.pop(key, ()))
        if not progress:
            raise DomainPending('named_protocol_candidate_blocked')
    if blocked:
        raise DomainPending('named_protocol_awaited_tail_incomplete')
    return tuple(assigned), dict(generations)


def certify(effects, actions, queues, assigned, closed):
    """Prove no later credit can overtake the preceding generation's flip.

    Source-order and sync-release edges are the only ordering evidence. An
    earliest misassigned contribution would require its preceding flip already
    to have occurred, contradicting an early arrival into that generation.
    """
    keys = {e.key for e in effects}
    if (set(closed) != keys or len(assigned) != len(actions)
            or any(type(n) is not int or n < 0 for n in closed.values())
            or sorted(a for queue in queues for a in queue) != list(range(len(actions)))
            or any(type(g) is not int or not 0 <= g <= closed[effects[index].key]
                   for (index, _), g in zip(actions, assigned))):
        raise DomainPending('named_protocol_certificate_inventory_mismatch')
    if len(actions) > MAX_ACTIONS or sum(closed.values()) > len(actions):
        raise DomainPending('named_protocol_certificate_budget')
    thresholds = defaultdict(set)
    for e in effects:
        thresholds[e.key].add(e.threshold)
        if e.weight <= 0 or e.threshold <= 0:
            raise DomainPending('named_protocol_credit_invalid')
    if any(len(v) != 1 for v in thresholds.values()):
        raise DomainPending('named_protocol_threshold_epoch_pending')
    flips = {(key, g): i for i, (key, g) in enumerate(
        (key, g) for key, count in closed.items() for g in range(count))}
    count = 2 * len(actions) + len(flips)
    if count * len(flips) > MAX_CERTIFICATE_BITS:
        raise DomainPending('named_protocol_certificate_budget')
    adjacency, indegree = [[] for _ in range(count)], [0] * count
    ancestors = [0] * count
    def edge(a, b):
        adjacency[a].append(b)
        indegree[b] += 1
    base = 2 * len(actions)
    totals = defaultdict(int)
    for action, (index, _) in enumerate(actions):
        effect, generation = effects[index], assigned[action]
        key = effect.key
        totals[key, generation] += effect.weight
        start, done = 2 * action, 2 * action + 1
        edge(start, done)
        flip = flips.get((key, generation))
        if flip is not None:
            edge(start, base + flip)
            if effect.kind == 'arrive_wait':
                edge(base + flip, done)
        elif effect.kind == 'arrive_wait':
            raise DomainPending('named_protocol_awaited_tail_incomplete')
    for queue in queues:
        for a, b in zip(queue, queue[1:]):
            edge(2 * a + 1, 2 * b)
    threshold = {e.key: e.threshold for e in effects}
    if any(totals[key, g] != threshold[key] for key, g in flips):
        raise DomainPending('named_protocol_generation_credit_mismatch')
    if any(totals[key, n] >= threshold[key] for key, n in closed.items()):
        raise DomainPending('named_protocol_tail_credit_mismatch')
    ready = deque(i for i, degree in enumerate(indegree) if not degree)
    visited = 0
    while ready:
        node = ready.popleft()
        visited += 1
        if node >= base:
            ancestors[node] |= 1 << (node - base)
        for target in adjacency[node]:
            ancestors[target] |= ancestors[node]
            indegree[target] -= 1
            if not indegree[target]:
                ready.append(target)
    if visited != count:
        raise DomainPending('named_protocol_membership_cycle')
    for action, (index, _) in enumerate(actions):
        generation, key = assigned[action], effects[index].key
        if generation:
            previous = flips.get((key, generation - 1))
            if previous is None or not ancestors[2 * action] & (1 << previous):
                raise DomainPending('named_protocol_generation_membership_ambiguous')


def compress(effects, actions, assigned):
    points = defaultdict(list)
    for action, (index, coordinate) in enumerate(actions):
        points[index].append((coordinate, assigned[action]))
    result = []
    for index, pairs in points.items():
        pairs.sort()
        start = 0
        while start < len(pairs):
            end = start + 1
            dc = dg = 1
            if end < len(pairs):
                dc, dg = (pairs[end][i] - pairs[start][i] for i in (0, 1))
                if dc > 0 and dg >= 0:
                    end += 1
                    while end < len(pairs) and pairs[end] == (
                            pairs[start][0] + dc * (end-start), pairs[start][1] + dg * (end-start)):
                        end += 1
                else:
                    raise DomainPending('named_protocol_generation_order_pending')
            effect = effects[index]
            result.append(replace(effect, occurrence=replace(effect.occurrence,
                coordinates=Series(pairs[start][0], dc, end-start)),
                rank=Series(pairs[start][1], dg, end-start)))
            start = end
    return tuple(result)


def repair(plans, inventory, streams, events, rounds):
    """Repair failed named components, retaining fixed-strand fast paths."""
    named = {p.key: p for p in plans if p.key[2] == 'named'}
    cells = defaultdict(set)
    for e in inventory.effects:
        if e.key in named:
            cells[e.cell].add(e.key)
    replacements = {}
    remaining = set(named)
    while remaining:
        component = {next(iter(remaining))}
        while True:
            expanded = component | set().union(*(keys for keys in cells.values() if keys & component))
            if expanded == component:
                break
            component = expanded
        remaining -= component
        if not any(named[k].requirements for k in component):
            continue
        effects = tuple(e for e in inventory.effects if e.key in component)
        # A missing effect cannot be recovered by simulating only known ones.
        if (any(r.storage is None or any(r.affects(k) for k in component) for r in inventory.requirements)
                or any(s.requirements for s in streams if s.key in component)):
            continue
        try:
            actions, queues = instances(effects, events, rounds)
            assigned, closed = candidate(effects, actions, queues)
            certify(effects, actions, queues, assigned, closed)
            mapped = compress(effects, actions, assigned)
            for key in component:
                arrivals = tuple(e for e in mapped if e.key == key)
                replacements[key] = replace(named[key], rule=RULE, batch=1,
                    arrivals=arrivals, waits=tuple(e for e in arrivals if e.kind == 'arrive_wait'),
                    transactions=(), requirements=(), closed_generations=Series(0, 1, closed.get(key, 0)),
                    pending_effects=())
        except DomainPending as exc:
            for key in component:
                if named[key].requirements:
                    replacements[key] = replace(named[key], requirements=tuple(dict.fromkeys(
                        named[key].requirements + ((named[key].plan_id, str(exc)),))))
    return tuple(replacements.get(p.key, p) for p in plans)
