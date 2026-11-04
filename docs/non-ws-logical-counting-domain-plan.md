# Unified logical counting-domain repair

Status: independently reviewed and implemented, 2026-11-04.

## Objective

Repair the common workload path that rejects logical-element operations under
partial thread participation.  The repair must use one counting-domain
contract for ordinary and warp-specialized structures.  It must not infer WS
membership from operation ownership and must not add a WS-only workload rule.

This change is intentionally limited to the 573 unique non-WS source
operations currently carrying `logical_elements_with_partial_participants`.
Physical-thread counts, P1 instance weights, missing source-work joins, copy
conversion, and final primitive admission are separate work.

## Current failure

The staged order is:

```text
structure -> selection -> workload binding -> P1 -> instance-work -> P2
```

`bind_source_work` computes logical work before P1.  When a logical-element
operation has partial participants, it calls `workload.ws.logical_basis`.
That helper requires a non-null WS role and therefore rejects every ordinary
operation even when its participant domain and logical-loop entries are exact.
The count formula becomes `None`; instance projection produces unresolved
numeric quantities; the public primitive binder then records
`operation_fields_unresolved` and does not call `analyze`.

This is a layer violation: role ownership is a WS reporting/validation fact,
not an input to logical work counting.

## Contract

Introduce a common workload helper, independent of WS recognition:

```text
resolve_logical_counting_domain(node, logical_axes, structure_nodes)
    -> CountingDomainResolution

CountingDomainResolution
    domain: ParticipantDomain | None
    issues: tuple[str, ...]
```

It returns the participant domain that owns one complete logical iteration
only when all of the following hold:

1. the operation participant membership is exact, reliable and non-empty;
2. every enclosing logical axis has a matching structural loop entry;
3. those loop entries have the same exact participant domain as the operation.

It does not inspect `ws_scope`, `role_ref`, role ownership or barrier state.
The same inputs must therefore produce the same result in ordinary and WS
structures.

Failure reasons are structural and remain distinguishable:

- `logical_participant_membership_unresolved`;
- `logical_loop_entry_missing`;
- `logical_loop_participant_mismatch`.

`logical_elements_with_partial_participants` may remain as a report-level
summary tag, but it cannot replace these owning reasons.

Full-CTA logical work keeps the existing compact representation: the logical
axis product is the count and no additional participant-domain marker is
required.  Partial-participant logical work stores the resolved domain in the
existing `SourceWork.logical_participants` field.

At instance projection:

- the logical count remains the product of logical axes;
- the P1 instance participant domain must exactly match the stored counting
  domain;
- a narrower, wider, unreliable or differently framed instance remains
  unresolved, because assigning the full logical count could duplicate work;
- a source recorded as full CTA must not silently move to a partial P1
  instance.

WS ownership remains available to WS reports, but it neither authorizes nor
rejects the numeric work formula.  WS protocol and dependency analysis remain
owned by P2.

## Implementation

1. Add `semantics/workload/counting_domains.py` containing the common exact
   participant-domain key, structured resolution result and logical
   counting-domain resolver.
2. Change `workload/binding.py` to call the common resolver for partial
   logical work, without passing scope or role information.
3. Change `workload/projection.py` to use the same common exact-domain key for
   source/instance equality.
4. Remove the counting helpers from `workload/ws.py`; retain only WS ownership
   and reporting there.
5. Do not change participant-domain construction, physical-thread counting,
   instance weighting, primitive admission, or dependency analysis.

## Tests

Add focused unit coverage for:

1. an ordinary logical loop under an exact partial thread domain resolves its
   logical count;
2. projection to the identical partial domain preserves that count;
3. projection to a different or narrower domain remains unresolved;
4. an unreliable or inexact source domain remains unresolved;
5. existing full-CTA ordinary behavior is unchanged;
6. `if tx < 32: for i ...` succeeds because the loop entry and operation have
   the same participant domain;
7. `for i ...: if tx < 32 ...` remains unresolved because the operation is
   narrower than its logical-loop entry;
8. a WS common operation with no role but a consistent structural domain
   succeeds;
9. existing WS role, narrowed-inner-thread and inactive-site tests are
   unchanged.

Then run:

- workload binding/projection and WS workload unit suites;
- the four milestone examples;
- the 18 non-WS catalog cases currently containing
  `logical_elements_with_partial_participants`.

The catalog comparison must report cases, requirement instances and unique
source operations before and after.  Remaining records must be attributed to
inexact participant membership, loop-entry mismatch or a separate workload
gap; they must not be hidden by removing diagnostics.

## Acceptance boundary

The change is accepted when exact ordinary partial-participant domains no
longer fail merely because no WS role exists, WS results do not regress, and
all remaining diagnostics name an actual domain or projection mismatch.

It is not an acceptance requirement for the other 178 physical-participant
records, TopK instance weights or the final operation admission gate to be
resolved in this change.

## Validation result

Independent review found no blocking design issue and required two additions:
structured failure reasons, and explicit tests distinguishing a thread subset
that surrounds a logical loop from a narrower subset introduced inside that
loop.  Both are implemented.

Validation completed:

- 11 local focused tests passed;
- 36 remote workload/WS tests passed;
- GEMM, GQA, GELU and Sum retained their exact prior latency estimates;
- all 18 affected catalog cases completed the staged route.

The catalog's 573 logical-participant records did not disappear.  They now all
carry the specific owning reason
`logical_participant_membership_unresolved`; none reports a missing loop entry
or a participant mismatch.  Representative inspection shows an exact physical
thread box, but ordinary `ParticipantDomain.exact_membership` is cleared by
non-thread execution predicates such as a CTA/logical boundary
`bx * 256 + i < N`, a CTA-only branch, or a data comparison.  The next issue is
therefore a separate participant-domain contract bug: ordinary structure
currently conflates whether an operation executes with whether its thread
membership is known.  The WS-role coupling repaired here no longer hides that
cause.
