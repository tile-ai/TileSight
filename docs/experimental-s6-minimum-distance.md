# S6 minimum possible distance and local proof boundaries

Status: implemented after independent plan review; independent code review passed.
Final frontend suite: 555 passed. Dual-catalog regression is running against the
frozen cap16 snapshot; the five existing baseline deferrals remain unchanged.

Review amendments: a missing family means no further geometric restriction,
not an empty family. The S6 geometry adapter must intersect the original partial
family with any may-bound family; the legacy geometry implementation is unchanged.
For finite occurrence progressions, gcd/congruence and global bounds are only a
prefilter. Each selected distance must have an actual finite paired occurrence.
Distance proof checks have a separate explicit budget; exhausting it is not
evidence of no dependency, and never produces an arbitrary edge.

## Contract

Ordinary and WS memory closure select the minimum positive distance still
possible under all available facts. Unknown address components may justify a
possible-overlap assumption; they never erase known slot congruences, bounds,
occurrence restrictions, or proved disjointness. Address overlap does not invent
an actor ordering direction. Same-round analysis stays separate.

For each residual access pair, intersect the geometric DistanceFamily (including
its step even when overall status is unresolved) with the finite source/target
occurrence domains. Select the first distance not proved disjoint. If the family
is empty emit no edge. If address precision is incomplete, record the selected
distance and evidence as an assumption, not a blocking requirement. A distance
of one remains valid only when it survives the constraints.

Do not expand main-loop events. Arithmetic progression arithmetic handles sparse
occurrences. Any bounded proof search must distinguish exhausted budget from an
empty candidate set; it must not silently fall back to one. Exact regional
coverage may continue to split/requery residuals, preserving multi-distance RAW
coverage for wide reads. Assumed overlap must not erase frontier regions.

## Implementation boundaries

1. Add a shared, pure candidate-distance policy/math utility. Ordinary and WS
   parsers remain separate, both consume the same candidate policy. Preserve
   exact families and partial families; native comparison remains a negative
   proof fallback. Record minimum_possible_distance with reasons.
2. Ordinary memory_closure: remove the exact/bounded admission branch and all
   unconditional distance-one fallbacks. Check candidates in admissible order;
   retain proven coverage subtraction and cross-actor ordering requirements.
3. WS memory: replace the overall-status gate and contiguous stride scan with
   family/occurrence intersection; known empty or disproved candidates are not
   distance_family_unclosed. No change to barrier handoff directions.
4. Gate cleanup: retain source identities when occurrence projection fails by
   exporting explicit pending-source records; do not fabricate concrete domains.
   Report missing physical actor information specifically for issue-order
   consumption, while keeping independently derivable value/protocol facts.
   Protocol inventory checks must use explicit relevant-effect failures rather
   than any requirement as a blanket admission condition. Keep missing threshold,
   contribution, slot/phase, and generation facts local to affected channels;
   do not generate releases from incomplete evidence. Unknown storage/slot may
   legitimately affect multiple channels and must explain that scope.
5. Separate outcomes in output metadata: selected assumption, unresolved local
   proof, proof-budget exhaustion, and not-yet-lowered WS Region export. Do not
   turn missing essential protocol facts into success. Existing can_cover checks
   and structural contract validation remain unchanged.

S1-S5 facts, workload ownership, cap16 semantics, and main-loop axes remain
unchanged. Do not implement S7 or remove ws_deferred to hide unfinished export.

## Acceptance

- Unit tests: unresolved retained dimensions with two/three slots choose 2/3;
  partial bounds/step survive; unknown unconstrained address chooses 1; no legal
  candidates produce no edge; sparse finite occurrence domains choose the true
  minimum including boundary-only occurrences; disjoint first candidate advances;
  proved coverage still retains multiple distances; assumptions never kill state.
- Gate tests: unresolved source stays in pending inventory; unrelated protocol
  diagnostics cannot poison a channel; missing relevant credit/phase still prevents
  invalid release; independent channels and independent graph relations survive.
- Run all frontend tests and focused old/new Conv1D, W4A16, RoPE and MLA WS cases,
  plus ordinary regional/participation regressions. Inspect emitted distances,
  source identities, protocol relations and requirements, not just report presence.
- Independent code review, fix findings, then dual-catalog S6 regression with
  existing five deferrals. Compare against the cap16 snapshot, including immutable
  S1-S5 facts, new failures, requirements, and explicit approximation records.

Protocol review clarification: normalization exports pending_effects with source
event, action, storage, slot and missing proof. Ledger consumes these effects,
not requirement codes or report status. Unknown resources may affect multiple
channels. Arrival inventory/threshold/strand failures invalidate that channel's
generation basis. Wait/transaction failures must retain independently proved
relations where their generation mapping is unaffected. Reporting remains
separate from these proof decisions; no unknown protocol effect is dropped.

## Implemented gate disposition

| Check | Consumer and remaining boundary |
| --- | --- |
| Overall address precision | No admission gate. Partial geometric facts survive; unresolved candidates can yield assumed minimum-distance edges. |
| Actor order | Required only by the affected edge or issue strand; missing physical points report `consumer=actor_issue_order`. |
| Occurrence projection | No invented concrete domain. Source event/operation, access identities and placement survive in `pending_sources`; internal value uses survive in `pending_value_relations`, not `external_values`. |
| Protocol inventory | Ledger reads `pending_effects`, not report entries. Relevant unknown arrival/transaction facts block the affected generation proof; unknown waits block potentially affected issuer strands and transaction mapping. |
| Wait mapping | A failed waiter does not discard other independently mapped waiter relations; no failed strand's partial release candidates escape. |
| Frontier subtraction | Definite coverage is still required to erase prior state. Possible-overlap assumptions never establish must-write coverage. |
| Proof budgets | Explicit local budget outcome, distinct from empty candidates; no distance-one fallback. |
| WS Region export | Still `ws_deferred`; this work does not claim completed S7/timing integration. |

Directed acceptance: six old/new Conv1D, W4A16, RoPE and MLA cases complete.
All S1-S5 operations, nodes, contexts, work profiles and storages are unchanged
(excluding timing instrumentation). Existing protocol relations are unchanged.
The 21 `ws_memory_distance_family_unclosed` records across five cases disappear:
both Conv1D catalogs select distance 3 for shared ring slots; RoPE selects 2.
MLA retains slot/phase failures and now exposes specific wait/strand proof
failures instead of a blanket inventory rejection. New W4A16 retains its existing
unlowered-completion requirement. Neither is declared solved by gate cleanup.
