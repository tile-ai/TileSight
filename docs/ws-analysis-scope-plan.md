# Confine WS refinements to identified WS regions

## Boundary

Correct the scope of `bb3673c`, using `07ed58a` as the ordinary-path behavior
baseline. The local-control, use-site-assumption and conditional-membership
extensions are WS-only. Handoff grouping already belongs to the WS P1 module.
Do not fix numerical branch classification or change ordinary dependency policy.

Use a region source reference in captured context and expression requests.
Neither the stage name nor the presence of any WS somewhere in a kernel enables
the extension. Siblings outside that region retain ordinary behavior. The shared
resolver remains the only expression interpreter.

## Implementation

1. Restore default `private_cell` classification to `local.var`. The immutable
   definition inventory can record a pure single-cell-write fact for local
   storage, but ordinary writes keep their original `memory_write` kind and
   IDs. Only a query owned by a WS region may interpret that candidate as a
   scalar definition. View, index, effect and historical-state checks remain.
   Use-site path assumptions are also enabled only by WS query ownership.
2. Discover WS boundaries using the ordinary structure normalization and existing
   marker/role-association recognition. If any are found, run one bounded scoped
   normalization with the same immutable definition index and fresh per-use
   results. Only descendants of the identified WS boundaries enable refinements.
   Match each boundary by source identity, declared participation domain and
   enclosing temporal epochs: one source can have ordinary and WS occurrences.
   Preserve the discovered boundaries during reassembly; do not iteratively
   enlarge scopes or publish a speculative globally enhanced tree. A kernel with
   no identified WS requires no second normalization.
3. Carry the region reference through contextual nodes, branch selection,
   inactive projection and WS P1 queries. Distinguish this from `preserve_ws`,
   which also retains dead enclosing syntax and therefore is not an appropriate
   capability switch. Query reports show the owning WS region.
4. Restrict thread-only predicate partitioning and conditional membership fields
   to WS contexts. Ordinary participant construction/specialization uses the
   previous full-predicate rules. Existing workload consumers use the ordinary
   certainty when the WS membership fields are absent; WS workload retains the
   new conditional-membership behavior through instance projection.
5. Keep P1 handoff selection, groups, synchronization arguments and source-order
   preservation from the accepted WS implementation. No P2 WS solver is added.

The baseline discovery pass may still report a scope it cannot fully interpret;
that is sufficient to enable local refinements inside its established boundary.
Inputs whose WS boundary cannot be identified retain their existing diagnosis;
do not enable WS rules throughout the kernel to guess a boundary.

## Validation and review

Independent plan review before implementation and code review afterward.
Tests must cover ordinary and WS queries against the same definition inventory,
WS-local definitions used later by an ordinary query, regions with ordinary
siblings on both sides, restored ordinary participation, retained WS lane sets,
and inactive/marked/unmarked WS. No reliance on variable names or case names.

Run the four examples, then the five prior target cases and both ArgMax/ArgMin
cases. Keep Shared Expert's two-round loop bounds and four-lane consumers;
GEMM/GQA P1 and GELU/Sum latency must remain unchanged. ArgMax/ArgMin must return
to their original six P1 diagnostics and original first-arm choices. Finally
freeze source and run all 273 P1 cases, comparing both the preceding WS snapshot
and the pre-extension baseline. Record changed diagnostics and remaining gaps;
do not hotfix unrelated scan findings.


## Implementation and targeted validation

The context and query products carry `ws_scope`. Structure report schema 10
exports this owner for each node and query. The inventory records eligible local
single-cell stores without changing their ordinary definition kind or stable
identity. The resolver interprets that fact only for WS-owned demands; storage
view, effect and index checks remain in force.

The independent code review found and closed one occurrence-level issue: a
source statement can appear in several thread domains, only some of which form
WS. Activation now matches the recognized anchor's participant domain and
outer temporal epochs, using the same compatibility contract as WS rebinding.
Tests cover marked and unmarked scopes, inactive syntax, surrounding ordinary
siblings, and two same-source occurrences with different WS ownership.

Independent plan and final code reviews passed. Native test batches passed:
104 focused tests, 111 downstream/example tests, 207 participant/query/view
tests, and 169 structure/selection tests. In the last batch, 167 initially passed;
two schema-version assertions were updated from 9 to 10 and both passed on
rerun. These batches overlap and are not a unique-test total.

Four-example comparison passed. GEMM retains two roles, one handoff group and
128 rounds; GQA retains three roles, one group, the 64-round producer and shifted
63-round consumers plus inactive tails. Both P1 reports are complete. Their WS
model latency still awaits P2 implementation. GELU and Sum remain respectively
126.7032036458077 us and 43.63539435386268 us at residency 1.

All seven targeted cases passed their specific acceptance criteria. ArgMax and
ArgMin each return from eight to six P1 diagnostics, with selection records
identical to `07ed58a`. The five WS cases retain complete P1 reports: Shared
Expert Dense Down/Gate Up keep their two-round loops and four-lane consumers;
DeltaNet/GLA keep paired eight-round `kt` loops; FP8 Lightning Indexer keeps the
paired sixteen-round `nbn_i` loops.

Frozen evidence root:
`/data/home/ang.gao/development/ws-scope-20261029-r1/`.
Example reports are in `examples-r1/`, targeted reports in `targeted/` and the
273-case scan in `full-scan/`. Final case-level reconciliation is saved in
`comparison.json` at the evidence root.
No GPU or NCU collection is required for this correction.


## Frozen full-scan acceptance

All 273 cases completed in 782.11 seconds against TileOPs
`ec7637d9bc886aceb861a4c99782ac9b42c614cf`:

| P1 outcome | Cases |
| --- | ---: |
| Complete without local diagnostics | 220 |
| Completed with local diagnostics | 32 |
| Existing entry/capture failures | 21 |
| Report generation failures | 0 |

All 216 non-WS cases that reached the pass have the same structure, selection
and P1 coverage/diagnostic summaries as `07ed58a`; their branch-selection records
also match exactly. The 21 entry/capture failure identities are unchanged.
All 36 WS cases retain their preceding `bb3673c` P1 diagnostic summaries:
29 complete and 7 with known local findings. No coverage improvement was lost.
The seven remaining WS cases are listed in the previous implementation record;
this correction does not change their parsing policy or attempt P2 WS solving.

ArgMax and ArgMin both restore the original six diagnostics and original
selection records. The two additional diagnostics introduced by the global
local-cell extension are gone. The distinction between data-selected indices
and structural counters remains a possible future design topic, but no longer
changes ordinary parsing through a WS-specific extension.

Local source/catalog and the frozen scan manifest match on 245 files. Digest:
`6217958c0a43d0a68d556563f81318e0f7fdacb7dc133db19fc127d8b1caf547`.
This is structure-to-P1 acceptance, not a claim of final WS latency coverage.
