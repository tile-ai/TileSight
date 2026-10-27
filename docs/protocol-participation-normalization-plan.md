# Protocol participation normalization

## Problem and decision

The frozen participant-migration acceptance at `b6002f0` retains two TopK
diagnostics on arithmetic Add endpoints. The corresponding loads already have
barrier ordering and feed these Adds through value dependencies. The protocol
release implementation nevertheless checks every subsequent event directly.
Its possible-participation path accepts ordinary memory accesses only, whereas
its exact-participation path also accepts arithmetic endpoints.

This is a representation/policy mismatch. A supported operation must not become
unsupported merely because its participant membership is approximate. A
conservative policy supplies an explicitly scoped modeling assumption, then
uses the normal relation interpretation. It does not create a second operation
vocabulary or contradict established facts.

## Proposed processing contract

1. Preserve the operation's independently established semantics, identity,
   operand dependencies and immutable participant facts.
2. Identify the query purpose: ordering after a rendezvous, memory completion
   before a rendezvous, actual barrier arrival/count, async queue membership,
   or collective execution. These are different obligations.
3. Normalize the participant input for an ordering query. Exact inputs pass
   through. For named-barrier ordering, a supported ordinary endpoint with a
   reliable possible envelope wholly contained in the exact barrier domain
   uses that envelope as a conservative ordering domain. Arithmetic endpoints
   and memory endpoints follow the same rule. Proven-empty occurrences remain
   inactive; a known-disjoint domain must never be made overlapping by fallback.
4. Apply the common frame, dimensionality, overlap and containment evaluation to
   the normalized ordering domain. Emit the ordinary event relation, with its
   existing direction and iteration distance. Attach the assumption to the
   emitted relation and report record when normalization was conservative.
5. Retain a local unresolved requirement only when no applicable normalization
   exists. Successfully assumed ordering is reported as an assumption, not an
   unresolved requirement for the same obligation.

The normalization output contains the modeled ordering domain, original fact
reference, interpretation and rule/reason. It must not mutate `definite`, source
occurrence, conditional write coverage, workload, barrier counts or queue state.
An ordering envelope is not evidence that all enclosed threads actually execute.
No caller may reuse it as an actual arrival or collective-lane fact.

Each normalization decision is scoped to its purpose, source/target endpoints,
direction and iteration distance and is passed directly to that relation's
emission. Retire the symmetric, shared `projections` set; it must not transfer an
assumption to a different relation or purpose. A reliable empty/disjoint domain
returns inactive/absent before approximation eligibility is considered.

Supported ordinary operation semantics come from the existing operation
interpretation. `ProtocolEvent.kind == ordinary` alone is insufficient: that
default category can also contain unknown calls or collective operations.
Consume the existing semantic classification rather than add another whitelist.

## Implementation scope

- Put the participant-ordering fallback decision in the dependency conservative
  policy, with explicit query facts and an inspectable result. Keep protocol
  stream traversal and event semantics in `pipeline_protocols.py`.
- Make exact and conservatively normalized ordering use the same relation path.
  Remove the memory-only eligibility difference for ordinary release targets.
- Preserve the existing memory-only selection of events contributing memory
  completion before a barrier; arithmetic is not reclassified as memory.
- Retain separate exact requirements for barrier identity/count, async protocol
  membership and collective semantics. Unknown semantics are not supplied by a
  participant-range assumption. Unknown/unreliable envelopes and uncertain
  partial overlap keep the currently documented boundary in this change.
- Do not redesign release as a transitive-reduction/frontier algorithm in this
  change. Redundant direct edges are a separate optimization; their absence is
  not a prerequisite for interpreting supported operations consistently.
- Preserve the frozen acceptance artifacts. This plan supersedes the prior
  memory-only ordering rule for a subsequent reviewed revision; it does not
  rewrite the historical review or scan result.

## Verification

- Compare an exact Add and an otherwise identical possible-envelope Add: both
  receive the same applicable event ordering; only precision/provenance differ.
- Repeat for ordinary load/store and a load-Add-store expression chain.
- Test inactive/disjoint inputs, invalid frame or dimensions, unknown envelopes,
  uncertain partial overlap and repeated queries. Verify assumptions belong to
  the emitted relation rather than unrelated relations.
- Verify actual barrier count, collective and async requirements are unchanged.
- Assert original participant facts, conditional writes and work quantities are
  unchanged by normalization. Preserve existing round-distance checks.
- Independently review this plan before implementation and review the code
  afterward. Run native unit regressions, targeted TopK/ArgMax/ArgMin, the four
  primary examples and a separately identified repository scan. New scan findings
  are summarized rather than hotfixed during acceptance.

## Design review

Independent review approved the direction on 2026-10-27, with the relation-scoped
decision and existing-semantic-classification requirements above. This changes
ordering interpretation only; actual arrival/count remains independently checked.

## Implementation and targeted verification

The ordering audit found two eligibility differences: `event.memory` restricted
only the approximate path, and the shared symmetric projection set attached
assumptions by endpoint pair rather than by the relation being emitted. Both
are replaced by a pure participant-ordering query in the conservative policy.
The existing operation interpreter supplies ordinary semantic support; it does
not derive support from membership precision or a new operation-name list.
The old protocol-local containment helpers are retired.

Independent code review passed. Local tests: 29 passed, four native tests skipped.
Corrected native verification: 59 passed in 1.67 s in
`participant-migration-20261027-protocol-s1/corrected-tests.log`. This includes a
symbolic-thread load-Add-store chain and unchanged collective/async requirements.
An initial test command referenced a nonexistent collective test filename and
ran no tests; it is not counted as validation. The corrected command used the
existing `test_pipeline_calls.py` module. Full frozen acceptance follows.
