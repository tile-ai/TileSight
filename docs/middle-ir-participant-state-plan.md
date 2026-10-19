# Recursive Participant State and Addressed Synchronization

Date: 2026-10-19. Base: `1b915af`. Status: checkpoint A plan and bounded code
independently approved. B-E require their own concrete plan reviews.

## 1. Evidence and objective

The committed interpreter counts effective logical elements and physical threads.
It does not yet close participant-dependent transfers or replace the production
parser. The next work must use the four frozen examples, not only simplified
source fixtures. A read-only capture on the pinned TileLang environment found:

| Example | Observed middle-IR structure | Required interpretation |
| --- | --- | --- |
| GEMM | Root/block wrappers; 256 threads; two roles; 128 temporal iterations per role; an inner serial selector over three stages with repeated conditional fragments | Preserve role-local sequence, resolve stage selection symbolically, match addressed full/empty barrier generations |
| GQA | Root/block wrappers and shape assumptions; 384 threads; one producer subset and two consumer subsets; consumer prologue, two loop segments and epilogue | Carry scalar values and versions across segments; preserve distinct barrier arrays, named barriers and outstanding WGMMA groups |
| GELU | Root/block wrappers; 128 physical threads; nested parallel logical extents 128 and 16; copy/expression/copy | Count 2,048 logical elements once, not once per physical thread; normalize the flattened logical index |
| Sum | Root/block wrappers; 128 physical threads; serial extent two with parallel extent 8,192, then reduction and output | Preserve per-row sequencing and collective reduction; do not label every serial loop a temporal pipeline |

Capture plus structural inventory took 2.965, 11.844, 0.289 and 0.498 seconds
respectively. These are inventory timings, not model-analysis or kernel latency.
Source hashes are those in `middle-ir-recursive-acceptance-manifest.md`.

In particular, GQA does not have just one syntactic consumer loop. Its segments
must retain their original iteration coordinates. Equal-round role closure may
be applied only after segment normalization, not by counting source For nodes.

## 2. Single interpretation chain

```text
StatementNode (original occurrence, opaque TIR objects)
  -> RecursiveNode (lexical/CTA/thread/element/temporal context)
  -> scope-local transfers and participant-qualified open accesses
  -> addressed synchronization closure and physical-slot reuse relations
  -> one target projection (work, explicit relations, source/domain mapping)
  -> official Program/analyze
```

Do not reconstruct a second source tree, run the legacy version resolver for
comparison in the production path, or revive a global writer-by-shadow search.
Existing scalar/domain and region helpers remain shared. SSA names represent
relations already resolved here; they do not decide producers.

## 3. Ordered implementation checkpoints

### A. Kernel-context entry

Extend the existing recursive visitor, not a preprocessing flattener. Keep every
source wrapper in the output tree. Admit plain blocks only: no block iterator
bindings, init, or match-buffer alias declarations. Allocation declarations and
declared read/write summaries remain available in the original source tree;
the latter are not executable accesses. RecursiveNode retains an optional original
StatementNode reference (not a second metadata extraction). The actual GEMM/GQA
blocks contain layout_map and barrier_init. These known keys permit structural
traversal while retaining a local deferred-effect gap and their original objects,
including allocation identities and arrival counts. They do not establish physical
layout or synchronization closure. Unknown annotation keys retain the subtree
without executing descendants. Plain block allocation lifetime
is not closed by this slice and cannot establish complete dependency analysis.

Admit a block realization with no iter_values and a predicate resolved true in
the current context. A false predicate retains an empty subtree without leaf
execution. Nonconstant realization predicates and iterator-bound blocks retain
a local structural gap until their execution rules are implemented.

Recognize blockIdx.x/y/z thread_extent bindings as coherent CTA coordinates,
not physical-thread or work multipliers. Preserve the binding tag and original
extent; require zero origin, resolved nonnegative extent, matching declaration,
and unique variable/tag. Preserve any caller selection for that same opaque Var:
intersect its range with the declaration, without expanding it to the full grid.
The axis retains its original declared extent; only the effective range narrows.
An out-of-range selection yields an empty effective domain. Constant value
bindings likewise select a coordinate rather than multiplying grid work. Add
parallel occurrence membership so source order is
not inherited across different CTA coordinates. A caller may select a CTA by
the existing expression context; do not enumerate the grid.

For this checkpoint, tl.assume is traversed only when its condition resolves
true using supplied shape bindings. False and unresolved assumptions retain a
source-local gap and are not treated as empty kernels or injected into the
analyzer. warp_specialize with the observed value one is
a retained marker; it does not create an actor, barrier edge, or ordering by
itself. Other attributes remain explicit local gaps.

Acceptance: actual TIR wrappers, allocation identity, false realization,
unsupported init/iterators/aliases/annotations, selected and ranged CTA domains,
duplicate bindings, no grid/thread multiplication, and parent-context restoration.
Recapture all four exact examples and show that root wrappers reach executable
leaves. Remaining loop/scalar gaps must be reported, not hidden. This checkpoint
does not modify choices.py to treat new wrappers as complete transfers.

### B. Element scopes and scalar control

Use the existing expression context for scalar assignments and lexical aliases.
Define scope entry, ordered update, and exit summaries in the recursive visitor.
Independent logical element scopes aggregate work without multiplying physical
threads. Serial element loops retain their original statement order unless the
access relation establishes independence. Implement contiguous mixed-radix tile
index normalization from the effective element domain, not register layout.

For stage selectors, preserve temporal coordinates and derive scalar recurrence
expressions (for example an initialized counter with a constant step), then
evaluate selector conditions symbolically. A selector loop is not a pipeline
iteration. Do not unroll all temporal iterations or infer equivalence from Var
names. The concrete scalar/element change needs its own reviewed contract before
implementation; this document is not approval for an unrestricted evaluator.

### C. Participant-local state

The state key includes the effective participant domain and allocation identity.
Within the same participants, sequence composition uses the existing frontier.
Disjoint thread subsets are concurrent execution domains, not mutually exclusive
whole-CTA alternatives. Source visitation order creates no cross-role edge.

Shared reads without a role-local producer remain open requests until the
enclosing synchronization scope closes. Do not classify them as external inputs
prematurely. Common operations after participant choices retain one source/work
owner; their state may meet multiple participant frontiers without cloning their
aggregate workload. Partial overlaps split domains, not operation costs by a
guessed fraction. Logical element domains remain distinct from physical threads.

### D. Addressed synchronization closure

Maintain one barrier table per declaration/synchronization scope, shared by all
descendant roles referencing that declaration, not one table per recursive call.
Addressed barrier keys contain
allocation identity and symbolic element address; named-barrier keys use their
declared numeric identity in that scope. Record slot, generation/parity, participant
set, expected arrival/transaction count, initial generation, async-completion
source, arrival/wait kind and source occurrence. Different arrays or elements never
alias merely because their printed names or parity values coincide.

Match handoff and reuse at original iteration coordinates. Output same-iteration
or cross-iteration relations with explicit distance, preserving RAW and physical
slot WAR/WAW. Outstanding async groups are tracked by mechanism and issuing
participants; wait_wgmma(1) is not a wait for all preceding groups. Neither a wait
nor an arrival alone implies completion of every preceding operation.

This checkpoint requires a separate rule review against the pinned operation
definitions, plus two-array/multi-slot/initial-generation and segmented-loop
tests. It must not infer synchronization from a kernel name or assume thread
partitioning alone is warp specialization.

### E. Projection, acceptance and retirement

Project the completed recursive result once. Preserve source/domain attribution
for model and reused-runtime joint reports. Validate the frozen GEMM, GQA, GELU
and Sum through JSON, HTML, CSV and Perfetto. Inventory coverage is not acceptance.
Unknown operations retain named interpretation gaps; implement their vocabulary
instead of assigning guessed read/write effects.

After integration review, remove replaced production resolvers and their obsolete
tests/imports. No dual resolver, diagnostic legacy fallback or selectable old
implementation remains. Keep tests that monitor source semantics and target
contracts, replacing tests tied only to retired implementation details.

## 4. Review discipline

Each checkpoint has a bounded plan review before code, focused tests in a clean
candidate, and independent code review afterward. Record elapsed validation time.
Keep unrelated worktree experiments outside candidate commits. Do not claim the
four-example end-to-end requirement has passed until checkpoint E actually runs.

## 5. Checkpoint A validation record

The independent plan review approved A after requiring CTA range/value selection
intersection, true-only assumption handling, and retention of original metadata.
The code candidate contains only this slice over `1b915af`, not the unrelated
worktree experiments. TileLang is 0.1.12; TileSight is
`75428c41b7a1127497151a3db4316a1223d342cf`.

- R1: 69 passed, four failed in 10.55 seconds. Two fixtures constructed invalid
  SBlockRealize iterator/value arities; the GQA fixture omitted public shape
  symbols stored in buffer shapes; an older unsupported-tag test used the newly
  supported blockIdx.x tag. Corrected the fixtures and used an unknown tag for
  the remaining unsupported-tag test. No production change was made for R1.
- R2: **271 passed in 34.03 seconds, no skips**, including all previous 239 tests
  and 32 new cases. The four exact example requests reach executable leaves
  through retained block and launch wrappers. GELU/Sum have no structural-entry
  gaps; GEMM/GQA still expose deferred metadata and scalar/loop interpretation
  gaps. This is not complete dependency or model/report acceptance.
- Independent code review: **PASS**, no remaining blocker in checkpoint A.
  The reviewer reran four suites, including the four real captures: **99 passed
  in 17.47 seconds**. An independent set oracle checked 360 combinations of CTA
  declaration ranges, selected ranges and constant values; all passed, with
  unchanged parent contexts and no grid multiplication of work. The reviewer
  verified all five frozen input hashes against the acceptance manifest.

Checkpoint B (element scopes and scalar control) is next. No dependency closure,
production cutover, or four-example latency acceptance is implied by A's result.
