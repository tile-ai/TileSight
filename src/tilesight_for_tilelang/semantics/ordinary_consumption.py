"""Account for existing synchronous collective obligations after emission.

No new edges, barriers or cross-CTA guarantees are inferred here. Source
summaries remain immutable; this ledger records their actual target consumers.
"""
from dataclasses import dataclass
from collections import Counter

from .collector import occurrences
from .dependencies.regions import subtract


@dataclass(frozen=True)
class PhysicalAccessConsumption:
    cell: int
    case: int
    key: tuple
    operand: int
    target_sites: tuple
    basis: str
    boundary: tuple
    relation_ids: tuple
    occurrence: object


@dataclass(frozen=True)
class OrdinaryConsumptionLedger:
    accesses: tuple = ()
    gaps: tuple = ()


def audit_ordinary_consumption(source, ordinary, lowered, neutral, emitted):
    """Check exact product/operand linkage and already-interpreted frontiers."""
    gaps = list(lowered.gaps) + list(ordinary.gaps)
    summary, projection = ordinary.summary, emitted.ordinary
    if not summary.local_complete or summary.deferred or projection is None:
        return OrdinaryConsumptionLedger(gaps=tuple(gaps + ["ordinary_obligations_incomplete"]))
    gaps.extend(projection.gaps)
    if len(summary.cells) != 1:
        return OrdinaryConsumptionLedger(gaps=tuple(gaps + ["ordinary_participant_join_not_consumed"]))
    cell = summary.cells[0]
    if (cell.local_demands or cell.participants.intervals != tuple(
            (a.start, a.start + a.extent) for a in cell.participants.axes)):
        return OrdinaryConsumptionLedger(gaps=tuple(gaps + ["ordinary_participant_obligations_unresolved"]))
    expected_operands = Counter(
        (key, operand) for key, product in source.originals.items()
        for operand, access in enumerate(product.accesses)
        if access.storage.scope in ("global", "shared", "shared.dyn"))
    if Counter((a.product_key, a.operand) for a in cell.physical_accesses) != expected_operands:
        gaps.append("ordinary_physical_inventory_not_consumed")
    # Spatial coverage alone cannot discharge first/steady/final iteration
    # families. Preserve these obligations until their existing ordinal-domain
    # consumer is connected; do not let a carry edge cover an entry read.
    if any(a.execution == "temporal" and a.extent != 1
           for occurrence in cell.physical_accesses for a in occurrence.domain.axes):
        return OrdinaryConsumptionLedger(gaps=tuple(gaps + ["ordinary_temporal_physical_coverage_pending"]))
    paths = dict(occurrences(neutral.items))
    live = {}
    for binding in neutral.source_product_bindings:
        live.setdefault((binding.event_id, binding.product_index), []).append(paths.get(binding.canonical_path))
    sites = dict(projection.product_sites)
    actual_sites = {(s.launch, s.op.op_id) for s in emitted.program.op_sites()}
    records = []

    def matches(left, right):
        return (left.product_key, left.operand, left.source) == (
            right.product_key, right.operand, right.source)

    def remaining(region, cuts, context):
        parts = (region,)
        for cut in cuts:
            output = []
            for part in parts:
                pieces, reason = subtract(part, cut, context)
                if pieces is None:
                    return None
                output.extend(pieces)
            parts = tuple(output)
        return parts

    for case_id, case in enumerate(cell.summary.cases):
        relations = case.transfer.dependencies
        consumed = {}
        for record in projection.consumed:
            if record.case == (0, case_id):
                consumed.setdefault(record.relation_id, []).append(record)
        for relation_id, edge in enumerate(relations):
            expected = {(a, b) for a in sites.get(edge.source.product_key, ())
                        for b in sites.get(edge.target.product_key, ())}
            actual = {((r.launch, r.source_site), (r.launch, r.target_site))
                      for r in consumed.get(relation_id, ()) if r.relation is edge}
            if not expected or actual != expected:
                gaps.append("ordinary_relation_not_fully_consumed")
        for occurrence in cell.physical_accesses:
            key, operand = occurrence.product_key, occurrence.operand
            original = source.originals.get(key)
            targets = live.get(key, ())
            target_sites = sites.get(key, ())
            access = occurrence.region.access
            if (original is None or len(targets) != 1 or targets[0] is None
                    or not target_sites or not set(target_sites) <= actual_sites
                    or operand < 0 or operand >= len(original.accesses)
                    or operand >= len(targets[0].accesses)
                    or targets[0].accesses[operand] is not original.accesses[operand]):
                gaps.append("ordinary_physical_operand_not_bound")
                continue
            original_access = original.accesses[operand]
            if (access.storage is not original_access.storage
                    or access.mode != original_access.mode
                    or access.participant_semantics != "collective_tile"
                    or occurrence.region.bounds is None or occurrence.region.reason):
                gaps.append("ordinary_physical_image_not_bound")
                continue
            related = tuple(i for i, edge in enumerate(relations)
                            if matches(edge.source, occurrence) or matches(edge.target, occurrence))
            if any(i not in consumed for i in related):
                gaps.append("ordinary_physical_relation_not_consumed")
                continue
            context = case.domain.expression_context
            boundary = ()
            if access.mode == "read":
                raw = [edge.intersection for edge in relations
                       if edge.kind == "RAW" and matches(edge.target, occurrence)]
                entries = [f.region for f in case.transfer.entry_reads if matches(f.occurrence, occurrence)]
                if access.storage.scope != "global" and entries:
                    gaps.append("ordinary_shared_entry_read_unresolved")
                    continue
                cuts = raw + (entries if access.storage.scope == "global" else [])
                residual = remaining(occurrence.region, cuts, context)
                if residual is None or residual:
                    gaps.append("ordinary_physical_read_not_covered")
                    continue
                boundary = tuple(entries)  # Only the actual incoming fragments.
                basis = "kernel_input_and_ordered_reads" if entries else "ordered_collective_read"
            elif access.mode == "write":
                final = [f.region for allocation in case.transfer.state.allocations
                         for f in allocation.writers if matches(f.occurrence, occurrence)]
                boundary = tuple(final) if access.storage.scope == "global" else ()
                basis = "kernel_output_write" if boundary else "synchronous_collective_write"
            else:
                gaps.append("ordinary_physical_access_mode_not_consumed")
                continue
            records.append(PhysicalAccessConsumption(0, case_id, key, operand,
                target_sites, basis, boundary, related, occurrence))
    return OrdinaryConsumptionLedger(tuple(records), tuple(dict.fromkeys(gaps)))
