# Tile-Level Dependency Analysis: Rebuild and Retirement Plan

Date: 2026-10-19. Status: overall roadmap approved by independent review;
stage-specific implementation plans and code remain subject to separate review.

Architecture amendment (2026-10-19): see
`middle-ir-recursive-interpreter-design.md` for the independently reviewed unified
recursive tree/context/participant/state contract and its revision-1 acceptance
manifest. It delays production cutover until the fixed replacement acceptance
set is connected, while requiring real target-consumer tests in every slice.
This supersedes the older early-R2a production-cutover wording below; all other
stage-specific plan/code review obligations remain.

This is the active design plan for replacing the dependency subsystem. It
supersedes the algorithm and implementation sequence in
`middle-ir-dependency-implementation-plan.md`, including the S3b solver-first
increments. The delivery scope of `middle-ir-dependency-design.md` remains:
scoped data versions, explicit synchronization, backend projection, model/joint
reports and representative/catalog verification. This is not a reduction of that
scope. No implementation deletion or cutover is performed by this document.

Independent review of the revised roadmap passed on 2026-10-19. The review
confirmed the R2a/R2b/R2c consumer-connected slices, ordered and guarded state
replacement, the initial loop support boundary, conditional-node integration
and mandatory retirement. Approval of the roadmap does not approve generalized
ring-buffer or guarded multi-writer loop algorithms: their exact rules and
counterexamples require the relevant stage review. Temporary coverage losses
on the rebuild branch must not be carried into a completion claim.

## 1. Decisions and non-goals

User-approved decisions:

1. Tile regions and symbolic iteration coordinates are the normal abstraction.
   Byte-address interpretation is only needed for relevant alias/view/dtype or
   partial-overlap cases; it is not constructed for every access.
2. Stop developing the default global writer-by-shadow enumeration and its
   quantified solver pipeline. It must not become the production authority.
3. One dependency interpreter determines versions and relations. SSA naming is
   a mechanical representation step, not another version resolver.
4. Delete superseded mechanisms after replacement. A permanently selectable
   legacy path, runtime fallback to old SSA, or duplicate production analysis is
   not an acceptable final architecture.

Preserve capture, the existing structure/expression infrastructure, tile
operation/workload interpretation, device-level launch facts, TileSight Program
integration, runtime feedback and report products. Do not rewrite these merely
to reorganize dependency code. Do not infer register layout or reproduce all
later compiler passes. Keep the agreed WS boundary: at most one temporal loop
per role and equal trip counts across looping roles.

## 2. Current authority and concrete migration boundary

The inspected `prepare_program` currently runs:

```text
role-tagged operations
  -> VersionCapture: symbolic candidate/shadow ledger
  -> structure normalization / reroll
  -> _mark_carried
  -> _ssa
  -> Program + captured version diagnostics
  -> legacy scalar-shared attachment
```

`value_flow` and `value_versions` are additional test-driven implementations,
not the production version authority. `decide_versions` is an explicit
experimental call, not a production solve. The new design must replace this
parallelism, not add a fourth resolver. Existing successful execution is a
regression reference, not an oracle that justifies known incorrect relations.

## 3. Target architecture and minimal contracts

```text
Existing statement tree + expression context
  -> structured tile operations / accesses / explicit effects
  -> scoped region state + synchronization state
  -> one dependency result
  -> transformation mapping + operand naming + official relation projection
  -> one emitted Program for model and joint paths
```

These are responsibilities, not a requirement for six new IRs or packages.
Contract definitions remain centralized in `semantics/contracts.py`. Reuse
existing types where their meaning fits; do not preserve redundant fields just
to keep old implementations importable.

| Contract | Required information | Deliberately excluded |
| --- | --- | --- |
| Access occurrence | Stable operation/source identity, allocation/view, region/index map, mode, loop coordinates, predicate, participants | Register placement; eager expansion into every byte |
| Scope state | Region-indexed current definitions, outstanding reads for reuse ordering, entry demands, guarded exit state | All historical writes as default candidates |
| Dependency relation | Source/target operation events, RAW/WAR/WAW or explicit-sync origin, scope, coordinate relation, predicate/participants, provenance | A second workload or timing model |
| Dependency result | Relations, version bindings, scope summaries, local interpretation gaps | A kernel-correctness certificate |
| Projection record | Actual emitted endpoints, iteration conversion, representation route and unresolved target limits | Name-based guesses or silent relation deletion |

Source allocation identity, logical value identity and physical slot identity
remain distinct. Renaming a value cannot erase reuse WAR/WAW. An access marked
`full` is full for its described region, not automatically for its allocation.

## 4. One region-relation service

Use existing opaque expressions, aliases, stride/offset information and
ExpressionContext. The service answers identical, disjoint, contains, partial
overlap, or unresolved, together with any supported coordinate mapping. Equal
element counts alone do not establish equal regions.

Resolution order:

1. Canonical allocation/view identity and normalized tile/index coordinates.
2. Exact regions, declared affine transformations, interval/range simplification
   and iteration-relative affine/modular relations.
3. Byte-range conversion only when representation differences require it.
4. A local unresolved relation when the available semantics cannot decide it.

Do not introduce a generic solver dependency in the first implementation.
Any future optional solver must have a separately reviewed concrete use case,
bounded query scope and measured benefit. It cannot resurrect a global
candidate/shadow pipeline. Preserve finite-width expression semantics; do not
use mathematical-integer simplification where wrapping changes the result.

## 5. Structured data-state transfer

### 5.1 Sequences and regions

Index state by allocation/view and region, not only by buffer name. Resolve each
operation's reads before applying its writes. A read connects to the current
matching definitions (RAW) and enters the outstanding-reader state. A write
connects to affected prior writes/readers (WAW/WAR), then replaces only the
overwritten part. Maintain unresolved overlap locally; unknown is not disjoint.

For representable partial overlap, split the affected region state and retain
the untouched remainder. For nonrepresentable splits, retain conditional
candidate fragments and a local gap rather than choosing one whole-buffer
writer. Coalesce only equal definitions with compatible regions and conditions.
Atomics retain their operation-specific semantics; they are not ordinary stores.

A definition/read frontier may be killed only on the exact subdomain where the
new write is ordered after it, covers its data region and relevant participants,
and is executed under the applicable predicate. Same allocation, a later list
position, partial thread overlap, or an unresolved condition is insufficient.
Across roles, keep separate frontiers until synchronization establishes the
relevant order. Issue order alone does not establish asynchronous completion.
Conditional writes replace the covered state under their guard and retain the
incoming state under its complement. Unknown overlap/order retains both local
possibilities and their conditions; it does not globally invalidate all state.

### 5.2 Loops and nested scopes

Interpret a body once as a symbolic state transformer. Preserve first-entry
demands, intra-iteration definitions, loop-back relationships and exit demands.
Coordinates are loop-scoped expressions, not enumerated round numbers or a
single flattened counter. Derive shifted accesses and ring reuse using relative
coordinates; do not assume every carry has distance 1.

Nested scopes expose their entry/exit transfer instead of forcing the parent to
rescan all internal writes. The exit writer for a requested region can come
from an earlier iteration; it is not invariably the last lexical statement in
the last iteration. Preserve zero-trip, one-trip and contextual trip domains.
Prologue/epilogue execution follows captured source semantics and the verified
target mapping, not assumptions based on field names.

Use a finite symbolic transfer representation for supported loops. Arbitrary
data-dependent recurrence or unrepresentable exit regions remain local gaps;
do not iterate until a billion-round loop is expanded. Compact a periodic
relation only after deriving its recurrence, not by sampling a few rounds.

The initial loop implementation domain is explicit: counted loops with bound or
symbolic/CTA-dependent nonnegative trip domains, already interpretable guards,
and region maps for which the common service can express an invariant region,
an affine relative shift, or a finite-period slot map. A summary carries guarded
entry demands, intra-body updates and parameterized exit definitions. For a
read at round j, match region maps against a writer at i and retain the derived
i/j relation; structural order then selects applicable updates. Exit selection
substitutes the requested boundary only after retaining the region of each
update. A partial write in the final iteration cannot erase earlier untouched
regions. Nested summaries compose these transformations with separately scoped
coordinates; they do not concatenate flattened event histories.

R2b must review concrete transfer rules and tests for each of those map classes
before implementation. Unsupported recurrences, map compositions or address
relations remain local interpretation gaps. This is not approval for a generic
fixed-point solver or a claim that every affine-looking nested loop is covered.

| Initial case | Finite symbolic representation / selection | Boundary |
| --- | --- | --- |
| Write `S[i]`, read `S[j-2]` | Region match gives `i=j-2`; intersect writer/read trip domains and structural order; uncovered initial rounds retain entry demand | No numerical round expansion; symbolic expressions with unresolved overflow are not simplified by integer laws |
| Same-role `S[k % m]` reuse, positive constant m | Congruence of slot coordinates plus ordered invocation bound; choose the nearest applicable congruent write using quotient/remainder expressions | Source predicate and bounds must be interpretable; cross-role generation is resolved by synchronization, not merged list order |
| Loop writes `S[k]`, exit reads `S[q]` | Writer round `k=q` when `0<=q<N`; otherwise entry/another covering definition remains | Do not choose `N-1` merely because this is an exit |
| Every iteration overwrites the whole requested tile | Nonempty exit selects the last applicable update; zero-body exit preserves input | A guarded or partial final write does not satisfy whole-tile overwrite |
| Loop writes disjoint fixed-size affine chunks | Match the requested region to chunk coordinates; partition representable boundary fragments and retain per-fragment versions | Irregular overlap or nonrepresentable region partitions remain local gaps |
| N depends on CTA or an enclosing loop | Preserve N in the transformer and zero/nonempty conditions; substitute outer coordinates when composing summaries | No cross-product enumeration over CTA/round values |
| Nested supported maps | Compose entry/exit expressions with distinct inner/outer coordinate identities | If composition leaves the supported map/region domain, preserve a gap rather than guessing an exit |

These are the initial rule obligations, not claims that corresponding code
already exists. R2b reviews implementations against these selections and adds
counterexamples for multiple updates, guards and partial coverage.

### 5.3 Branches, element groups and roles

Preserve branch nodes from the existing tree through interpretation; the current
flat Op/LoopN output cannot serve as the sole input if it has already discarded
an unresolved conditional. Extend that interpreter/neutral contract as needed,
without reparsing TIR in a new dependency module.

The proposed new neutral contract is a conditional node with the original
SourceRef, opaque condition under its bound context, uniformity/participant
classification, and structured then/else children. An absent else is an identity
state transfer. `analyze._if` must emit this node instead of the current
nonconstant-branch refusal where interpretation is supported; the existing
operation visitor populates its children. Structure normalization, operation
enumeration, workload selection and backend projection must all consume it.
Its exact fields are reviewed in R2c; a statement-tree branch without these
consumer connections does not count as branch support.

Resolve bound conditions first. Coordinate-dependent uniform conditions retain
coherent execution partitions and guarded state joins, including the incoming
state for a missing else. Input-content conditions use explicit inputs. Do not
combine mutually exclusive workloads. Unsupported numerical branch selection
does not erase the independently interpreted work or become a verdict that the
kernel is invalid. No new automatic worst-path policy is introduced here.

Nonuniform branches retain participant subsets. Keep each role's source order;
the concatenation order of role lists is not execution order. Reuse the verified
element-group identity and serial-coordinate ordering rules. Do not flatten
mixed serial/parallel products into whole-tile statement order.

Cross-role data accesses identify handoff/reuse requirements, not a guessed
producer generation. Synchronization state supplies that ordering in the next
stage. Data-state and synchronization modules exchange the same identities and
coordinate relations; neither reconstructs the other's parser state.

## 6. Explicit synchronization state

Reuse source effect records, call semantics and declarations. Replace finite
admission grammars with one state interpretation whose keys include allocation,
allocation scope and element/slot expression. Named barriers use a separate
CTA-scoped ID namespace. Multiple groups in one array remain distinct by address.

Track initialization, expected/contributed arrivals, actual participant domains,
generation and parity, pending asynchronous operations/groups, waits and their
released boundaries. Parity alone is not generation identity. Distinguish issue
from completion; a commit, arrival or fence is not a blanket completion event.
Nonzero wait-group counts retain the newer pending groups.

Produce the same dependency contract used by data-state interpretation. A
rendezvous may constrain operations without a shared data intersection. Preserve
these additional edges, while avoiding duplicate data/sync costs. Missing or
uninterpreted transitions produce a scoped semantic gap, not a fabricated wait
release or a new whole-kernel evidence certificate.

Small explicit traces are test oracles, not the production algorithm. Verify
GEMM/GQA initialization, multiple slot groups, at least three generations across
parity wrap, counts, role permutation and named-barrier separation.

## 7. Backend and report ownership

The dependency result is authoritative. Operand naming consumes its bindings;
it cannot run a last-writer scan or decide a new carry. Physical reuse relations
survive logical renaming. Implicit accumulation restrictions are handled in the
representation adapter, not by changing the source version relation.

Reuse official Builder/Program and the current relation injection capability.
For every source relation, record whether exact official access inference,
explicit dependency, or verified region sequencing represents it. Confirm the
official inferred relation before counting it as covered. Do not assume an
explicit edge suppresses additional official inference; verify effective edges
and ensure version representation does not introduce accidental serialization.

Same-pipeline event dependencies are already supported. Cross-scope cases must
use a verified public representation, or remain explicit projection gaps. Do
not invent unsupported API fields, flatten arbitrary nested scopes, or drop
relations to obtain a latency. Source/target start/done boundaries and iteration
distance are part of deduplication; two edges with different meanings are not
duplicates merely because their operation names match.

Keep one transformation/source map across reroll, grouping and one-to-many
emission. Removed or changed operations require an explicit semantic mapping;
similar names are not a mapping. Preserve source relations until projection is
accounted for. Model and joint modes use the same structure; runtime changes
execution conditions/cost inputs, not the dependency parser.

Reports distinguish interpreted relations, unresolved source semantics and
unexpressed backend relations. Preserve available workload and provenance. A
diagnostic-only limitation must not automatically suppress unrelated outputs;
an unresolved scheduling constraint cannot be labelled a complete latency or
timeline. Replace the current blanket gap handling with output-specific effects
when integrating this result, without presenting missing work as zero.

At minimum distinguish diagnostic-only limitations, incomplete workload,
unresolved scheduling constraints and unsupported target projection. The first
does not suppress numerical outputs by itself; the other categories invalidate
only outputs whose required inputs/relations are missing. A whole-kernel complete
latency cannot be claimed when its workload or required constraints are unknown.

## 8. Mandatory retirement ledger

Deletion is part of acceptance, not optional cleanup after delivery. Do not
remove active behavior before its replacement is tested; equally, do not leave
the old implementation behind a permanent compatibility switch afterwards.

| Existing component | Replacement / retained knowledge | Required retirement |
| --- | --- | --- |
| `value_flow.py`, `value_versions.py` | Scope-transfer concepts and semantic fixtures in the one interpreter | Remove separate summary/resolver implementations and redundant contracts |
| Global enumeration in `reaching_versions.py` | Relative coordinates, RMW, element order and coverage semantics | Remove default candidate-by-shadow construction; transfer useful helpers, not the old engine |
| `version_queries.py`, `version_query_simplify.py` | Small independent trace/equivalence cases where useful | Remove experimental solver engine, entry points and solver-specific public records; no dormant production option |
| Eager byte normalization in `symbolic_accesses.py` | Identity-safe coordinates and necessary view conversion | Replace eager all-access byte expansion with region-first normalization; delete obsolete API |
| `VersionCapture` plus diagnostic-only `Program.version_analysis` | Actual source/transformation mappings | Replace with the authoritative dependency result and its projection records; remove duplicated records |
| `_incoming_accesses`, `_mark_carried`, decision logic in `_ssa` | Scoped data transfer plus mechanical naming | Delete independent scans, carry guesses and evidence-only refusals after consumer cutover |
| `_offsets`, `_ring_offset`, `_pair_barriers` decisions | Derived coordinate and sync-state relations | Delete superseded guesses/pairing; retain only mechanical transformations consuming resolved relations |
| Protocol grammar checks in `protocols.py` | Existing call vocabulary and correct transition semantics | Replace grammar-as-admission with state interpretation; remove obsolete verifiers and duplicate supplement inference |
| `attach_scalar_shared` / `project_scalar_shared` prerequisite and old lowering-rule engines | Explicit middle-IR effects and data relations | Remove active prerequisite calls and modules/contracts made unused; do not discard explicit synchronization |
| Selected-read Sync-certificate admission | Region dependency plus genuine representation conversion | Remove certificate-only guards and duplicated selection inference; preserve required broadcast/transfer work |
| Superseded tests, docs and development guards | Semantic assertions and frozen baseline references | Delete legacy-refusal expectations and implementation-shape tests after replacement; remove stale imports and navigation |

Audit callers before deleting any whole module: active operation mappings,
mechanism choices or runtime/report contracts are outside the deletion scope.
Record each row's concrete symbols, callers, replacement tests and deletion
commit/change set during implementation. The final row may not be marked done
only because code is no longer called. Git/frozen external evidence preserves
history; do not retain a second implementation under `legacy/` or an archive
package in the shipped source tree.

## 9. Implementation sequence and review gates

Each stage: concrete plan review, implementation, targeted results, independent
code review. Failed review returns to that stage. No automatic commit/push.

### R0 — Freeze and contract review (design only)

Completed and independently reviewed on 2026-10-19. See
`middle-ir-dependency-r0-contracts.md` for the frozen dirty baseline, twelve
public-Program probes, representation boundaries and initial retirement callers.
This completion does not authorize subsequent stage implementations without
their specific plan reviews.

Inventory the dirty worktree and preserve a reproducible external snapshot with
base commit, file/content manifest, environment versions and commands. Existing
tests/results are references; the snapshot must include uncommitted work. Record
the latest exact-solver performance regression, not just its passing unit tests.
Approve minimal contracts, retirement ownership and target projection routes.
Do not start another long-lived legacy/new selection matrix.
Include small public-Program projection checks for partial writes, cross-round
reuse, nested exits and implicit accumulation. Inspect effective official
dependencies, including automatically inferred ones, before freezing the
representation decisions; an extra explicit edge is not evidence that unwanted
inference has been removed.

### R1 — Region service and transformation seam

Centralize identities, logical regions and source operation mappings. Validate
region equality/containment/disjointness, partial overlap, view/dtype conversion,
iteration expressions and the selected concrete backend mappings. Preserve
workload and explicit effects. No all-access quantified ledger is required.

### R2a — Sequence/region state with a real emission slice

Review concrete region replacement/splitting rules, then implement straight-line
RAW/WAR/WAW, RMW and partial overwrite. Connect authoritative bindings to
mechanical operand naming and official emitted dependencies. Check effective
backend edges and removal of duplicate inference. This is not a diagnostic-only
milestone. On the rebuild branch, switch the analysis entry to this one authority
and remove old production version scans/ledger calls; as-yet-unimplemented
families report scoped gaps, never call an old resolver as fallback. The frozen
baseline remains an external test/reference snapshot, not a shipped selector.

### R2b — Symbolic loop transfers and scoped exits

Review and implement the explicit map classes and summary composition in §5.2.
Verify first entry, recurrence, zero/one/contextual trips, ring reuse, partial
exit overwrite, nested/sibling exits and enclosing-loop coordinates, through
actual backend consumers. A projection limitation is recorded separately from
a source semantic gap. Delete replaced loop/carried/offset decisions and their
obsolete contracts in the same reviewed stage; do not retain them as a second
interpretation of unsupported cases.

### R2c — Guarded branch contract and state joins

Review the concrete conditional-node fields and all connections listed in §5.3.
Implement guarded transfer/joins using the existing visitor/context, including
constant/bound-input cases, CTA/loop partitions, missing else and participant
subsets. Both state and workload must respect exclusivity. Verify numerical
scenario selection and target representation separately; merely storing a
predicate is not completion. Remove replaced branch admission checks only with
the new semantics connected, and retain unsupported semantics as local gaps.

Each R2 slice has its own plan/code review and real-consumer acceptance. The
three slices implement one authority, not separate selectable engines. Temporary
coverage losses on the rebuild branch must be reported and resolved/classified
before final acceptance; they are not silently declared equivalent to baseline.
Remove the superseded data engines and dead imports/contracts as their last
needed semantics are replaced, and complete all data-engine deletion by R2c.

### R3 — Barrier table and cross-role cutover

Implement state transitions using existing effect records and the common
coordinates. Complete GEMM/GQA and multi-object/slot/generation/count tests.
Replace old named/ring/channel inference and related certificate-only guards.
Retain the agreed WS loop boundary; do not expand it implicitly.

### R4 — Unified projection, outputs and retirement closure

Complete relation coverage accounting through transformations and official
inference; remove duplicate projection and lowering-prerequisite mechanisms.
Integrate output-specific gaps, JSON/CSV/HTML/Perfetto and runtime/joint reuse.
Close every retirement row with code deletion and migrated tests. Search shipped
source/tests/config/docs for old APIs, flags and contracts; inspect matches,
not just a zero-result grep. Preserve unrelated user modifications.

### R5 — Independent read-only acceptance

Run the full relevant unit/integration suite in the configured remote TileLang
environment; local skips are not passes. Verify GEMM/GQA/GELU/Sum model, joint
with existing compatible observations, HTML/CSV/JSON and Perfetto. No new NCU
collection is required merely for the dependency refactor. Check input/config
identity before reusing observations. Use GPU 7 only if runtime work is needed.

Re-run the fixed catalog and classify differences by source semantics, backend
projection, compiler/kernel configuration and external environment. Do not add
replacement cases to turn original failures into passes. No all-catalog coverage
promise is introduced. Compare work, relations, timing changes and explanation;
unchanged latency is not required for a documented dependency correction.

Measure extraction, relation interpretation, projection and backend time
separately; include repeat measurements and peak memory. The normal straight-line
path must not build all writer/shadow combinations; symbolic loop size must not
drive numeric expansion. Test fragmented regions/branches for state growth and
report any explicit complexity limit rather than dropping dependencies.

The final reviewer checks the full original objective and retirement ledger,
read-only. Any finding returns to implementation and is reviewed/retested. The
goal is not complete while old production authorities remain or a new result is
only diagnostic rather than consumed by TileSight.
Specifically reconcile GQA operations removed/changed by reroll and their source
relations; successful report generation alone is not evidence of this mapping.

## 10. Proposed source organization

Keep existing facts and contracts. Prefer one small `semantics/dependencies/`
package with region operations, scoped state transfer, synchronization state and
result projection helpers, instead of another family of parallel `value_*` and
`version_*` engines. Existing official emission remains in `emit.py` and
`semantics/emission.py`; do not duplicate it inside this package. Exact filenames
are an R0 implementation detail, not additional architectural layers.

Only this plan and the concise current design should describe the active route.
Old incremental plans/results are historical evidence pending retirement, not
instructions to continue S3b or the shared-lowering port. At final cleanup retain
only necessary design/validation summaries in the repository and keep important
baseline evidence outside the shipped documentation navigation.
