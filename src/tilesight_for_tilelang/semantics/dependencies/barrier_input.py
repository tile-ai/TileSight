"""Assemble barrier-family views from existing recursive source interpretation.

No new tree walk, byte summation, generation solver, or backend installation.
The full ledger retains unresolved domains even when a family view is empty.
"""
from ..contracts import BarrierInterpretation, MemoryHandoffFamily
from .sync_streams import rank_sync_streams
from .sync_cohorts import build_cohort_candidates
from .sync_generations import resolve_memory_generations
from .transactions import interpret_transactions
from .transaction_generations import associate_transaction_generations
from .transaction_obligations import collect_transaction_obligations


def interpret_barriers(queue):
    """Share inventory/participants and owner identities with queue analysis."""
    source = queue.requirements.completions.streams
    streams = rank_sync_streams(source.inventory, source.participants)
    memory = resolve_memory_generations(build_cohort_candidates(streams))
    facts = interpret_transactions(source.inventory, source.participants)
    transactions = collect_transaction_obligations(
        associate_transaction_generations(facts, memory))
    return BarrierInterpretation(queue, transactions)


def memory_handoff_families(interpretation):
    """Non-owning per-slot views; preserve conditions and original coordinates.

    This does not label a family 'complete'. All arrivals, residual transaction
    domains, unassociated waits and diagnostics remain on the original ledger.
    A case can reference one source transaction without counting it again.
    """
    memory = interpretation.memory
    return tuple(
        MemoryHandoffFamily(
            cohort,
            tuple(a for a in memory.assignments if a.cohort is cohort),
            tuple((a, case) for a in interpretation.transactions.associations
                  for case in a.cases if case.cohort is cohort),
        )
        for cohort in memory.candidates.cohorts
        if cohort.identity.kind == "mbarrier"
    )
