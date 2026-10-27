# P2 Serial operation semantics

Status: design and implementation independently reviewed; frozen catalog validation completed with recorded residual findings.
Baseline: `33bbd72`; previous frozen evidence:
`/data/home/ang.gao/development/p2-serial-20261027-r1`.

## Scope and invariants

Address the ten diagnostic cases exposed by Serial selection: eight shuffle
cases, GDN recompute's asynchronous waits, and TopK selector's named barriers,
runtime loop bounds and sibling expression effects. P2 still consumes P1 facts.
Do not restore legacy traversal or change candidate selection. WS and P3 remain
out of scope. Keep local unresolved records for unsupported mechanisms rather
than claiming successful interpretation by removing their diagnostic.

## Five changes

### 1. Shuffle collectives

Register the existing COLLECTIVES vocabulary as value-producing lane exchange,
not scalar arithmetic or a CTA barrier. Record mask/width, selector, participant
domain, input and output endpoint identities. Known operand-to-result and
result-to-consumer edges remain completion edges. Preserve thread-local value
producers across the participating lane exchange; where the existing tile-level
endpoint covers all participants, its completion represents that collective.
Do not evaluate the runtime numerical result or introduce global memory fences.
Unsupported/dynamic participant controls retain local findings. A call-name
whitelist alone is not enough to establish collective semantics.
Distinguish TileLang four-argument and TIR five-argument encodings. Validate
mask/width and source-lane coverage per warp against the actual issuing domain.
Aggregate value edges only when the tile endpoint covers the required lanes;
a scalar lane producer is not evidence for an unrelated lane's value.

### 2. Non-bulk asynchronous copy groups

Maintain an ordered submission ledger keyed by mechanism and issuing domain.
Copies accumulate in an uncommitted group; commit seals a group, including empty
groups. Wait(N) completes the older committed prefix and leaves the newest N
groups pending. Nonadjacent ordinary operations do not reset this state.
Completion edges run from covered copy endpoints to the wait and from the wait
to subsequent participating execution. Never let a wait cover another queue or
uncommitted operations.

Check the pinned TileLang lowering source for implicit commits of tile async
copy. Translate only established operation attributes/rules; record the source
rule used. No assumed adjacency and no guessed commit per generic copy.
Keep relative iteration identities and protocol entry/exit requirements. A
local full wait can establish a drained suffix for later iterations; pending
or externally supplied groups must not silently become an empty initial queue.
Conditional/partial-domain submissions require compatible ledgers or an explicit
local unresolved record. This phase covers the observed non-bulk mechanism,
not WGMMA, TMA or mbarrier queues.
The first implementation closes invariant, fixed submission/commit/wait streams.
Let q be committed groups per iteration (including empty commits), g a copy's
group ordinal, and c the number committed before a wait in one iteration. The
earliest covering wait is at the least nonnegative distance d satisfying
`g <= d*q + c - N`, with g numbered from 1 and c/q counting groups, also
respecting source program order at d=0. For q=0, no matching wait, or distance
beyond the finite trip domain, do not invent an executing edge. Emit relative
copy-completion to wait edges for that occurrence. Keep first-iteration external
prefix requirements separately. Wait(0) drains committed groups, never an open
uncommitted group. Streams with uncommitted work across the boundary, varying
counts or incompatible domain/branch states retain a specific local finding.
Empty-prefix/external wait requirements are reported even when local groups can
be closed; no implicit empty initial queue is claimed.

Pinned source evidence: `src/op/copy.cc:580-588` sets `is_async_copy=1` for
`tl.tileop.async_copy`. `src/cuda/op/copy.cc:785-821` returns without an implicit
commit when `no_implicit_commit_wait` is set; otherwise explicit async copy adds
`ptx_commit_group`. Explicit async rewrite failure is fatal, whereas the
pipeline-managed no-implicit mode can fall back to normal memory. Therefore the
no-implicit annotation takes precedence and is not proof of an actual async
submission by itself. The inspected CUDA copy source SHA256 is
`0c528350d7222e89b6c1757f713f4fcfb194450af7607db4f22f401e9c4a9f88`.

### 3. Named barriers

Extend ordinary shared rendezvous to `storage_sync(scope, id, count)` with a
known matching participant domain. Physical identity is launch, barrier ID and
generation; the domain is a property of a generation, not a separate identity
that would conceal different-domain use of the same barrier. A 256-thread named
barrier is not a full-CTA release. Complete preceding ordinary memory only for
the participating execution, and release following operations only for that
domain. Preserve independence of different barrier IDs; an unrelated barrier
does not reset pending async submissions. Unknown or mismatched counts remain
local protocol findings. Existing one-argument full-CTA behavior stays intact.
For this non-WS implementation, each barrier ID must have a consistent exact
domain whose cardinality matches count, with fixed per-iteration occurrences.
The first and last rendezvous of that ID close the relative-round chain for
that domain; no cross-role arrivals are combined. Conditional or incompatible
same-ID uses remain local pending records. Count alone never establishes a
thread interval or membership.

The pinned CUDA code generator maps three-argument storage sync to
`tl::__sync_thread_partial(id, count)` (lines 1453-1461). Its four-argument
`tl.shfl_*` forms pass mask, value, selector and width (lines 4228-4251).
`src/cuda/codegen/codegen_cuda.cc` SHA256:
`6ab01b478bf8d10fa6e30f0745d76a000c07998a2b33f7174cd257a1b1ad3f4e`.

### 4. Bounded runtime iteration counts

Provide a position-sensitive upper-bound query using the shared expression
index/resolver facts. Follow scalar definitions to find a finite cap (including
Min), then propagate through monotone integer arithmetic such as positive
ceildiv. Do not run tensor computations. The TopK cap is
`ceildiv(min(runtime_count, 4096), 1024) <= 4`.

Store the bound and its provenance as an upstream fact; keep the original
unresolved expression. A central conservative policy selects a finite
nonnegative bound only when the exact value is unavailable. P2 consumes the
selected iteration domain and records an assumption, not an unresolved-block
diagnostic for that adopted choice. A constant floor from Max is not an upper
bound. Unknown bounds, ambiguous definitions and invalid arithmetic do not
fabricate a count. Existing symbolic loop coordinates remain symbolic and
existing averaging policy is unchanged. P3 may later consume the same fact and
policy, but not a P2 parser.
Range propagation must prove arithmetic cannot overflow the expression dtype.
In particular, positive ceildiv of a capped runtime count requires a justified
nonnegative/safe operand range; Max alone supplies no finite upper bound.
No bound automatically changes structure traversal or workload quantities.

### 5. Independent sibling operand storage

Summarize complete expression operand subtrees: reads, writes, order-sensitive
protocol events and unknown effects. Compare sibling effects only; parent value
dependencies already establish child-before-parent order. Two reads commute.
Any pair involving a write can be admitted without an ordering diagnostic when
both storages are known and refer to different independent allocations.
Use canonical original storage identity, not names or views. Unknown storage,
the same allocation, synchronizations and unknown effects retain the current
local ordering finding. This first implementation deliberately does not add
same-allocation region disambiguation. Never drop the atomic read/write effects
or add arbitrary launch order between commutative siblings.
Distinct external parameter data Vars are not allocation evidence. Independence
requires distinct allocation declarations or an explicit noalias contract.
Atomic forms with additional ordering semantics must retain those effects even
when their addresses differ; this change covers the observed ordinary atomic
add result plus an unrelated local read.

## Implementation organization

- `pipeline_calls.py`: P2 collective facts and sibling-effect checks.
- `pipeline_protocols.py`: P2 ordinary/named rendezvous and non-bulk queue state.
- `expression_bounds.py`: position-sensitive expression bound facts; structure
  capture exposes them without replacing the captured expression.
- `conservative/`: iteration-bound adoption and provenance.
- Existing P2 orchestration/closure/reporting consume these products. Pure
  dataclasses/helpers can be shared; P3 does not reuse these inference engines.

Avoid moving unrelated files or introducing one module per spelling. Make
scope-local protocol records visible in P2 JSON/Markdown/HTML reports. Adopted
upper bounds appear separately from unresolved diagnostics.

## Review and validation

1. Independent plan review before product edits; resolve review findings.
2. Implement with focused native tests: shuffle value/participant behavior;
   nonadjacent multi-copy groups, empty commits, wait suffix, mechanism/domain
   isolation and relative-round/entry state; named ID/count/domain isolation;
   bounded Min/ceildiv, Max negative control, aliases and ambiguous definitions;
   independent allocation siblings vs same/unknown storage and nested effects.
3. Independent code review and native regression; fix before frozen scan.
4. Four primary examples (plus explicit-pipelined GEMM) and elementwise smoke.
5. Freeze source, scan all 273 cases through P2, retain stage reports and compare
   with `p2-serial-20261027-r1`. Candidate scopes/ownership must be unchanged;
   all intended relation/diagnostic changes are attributable to these five rules.
6. Summarize remaining diagnostics and approximations; no post-scan hotfixes.
   Passing this stage does not certify new Program emission or latency.

### Code-review refinements

Named rendezvous project overlapping participant subsets onto whole operation
endpoints when endpoints cannot be split. These edges carry a conservative
model decision, included in the normal report summary. Disjoint domains remain
independent; incomparable coordinate frames retain a local finding.
The first queue commit also retains an external uncommitted-group requirement,
separate from the external committed prefix. No empty entry queue is assumed.
Collective value provenance is restricted to the current P1 operation instance,
including serial expansion bindings; matching source paths alone is insufficient.

The pinned CUDA code generator maps ordinary shared synchronization to
`__syncthreads` and named synchronization to `bar.sync id,count`
(`src/cuda/codegen/codegen_cuda.cc:1443-1461`,
`src/tl_templates/cuda/common.h:623-624`). CUTLASS in the same source tree warns
that barrier ID 0 may conflict with `__syncthreads`
(`3rdparty/cutlass/include/cutlass/arch/barrier.h:159-163`). Mixed use is retained
as a local physical-identity limitation; no nvcc experiment is claimed here.

## Validation results (2026-10-27)

The implementation snapshot is
`/data/home/ang.gao/development/p2-five-20261027-r2`.
Its relevant native regression suite passed 326 tests in 8.04 seconds. GEMM,
explicit-pipelined GEMM, GQA, GELU and Sum produced their model and P2 reports;
model estimates and source coverage matched the preceding baseline. The
elementwise stage/report smoke test also passed before starting the 273-case
catalog scan. These checks do not claim that the new P2 product has already
been connected to Program emission or that deferred WS is analyzed by P2.

The frozen scan completed all 273 catalog entries in 834.36 seconds (worker
843.72 seconds), using cap16, four CPU-only workers and a 900-second case limit.
TileOps was pinned to `ec7637d9bc886aceb861a4c99782ac9b42c614cf`, and TileSight
to `75428c41b7a1127497151a3db4316a1223d342cf`.

| Result | Previous | Current |
| --- | ---: | ---: |
| P2 executions | 252 | 252 |
| Explicit Pipeline / Serial scopes | 34 / 188 | 34 / 188 |
| Cases completed with assumptions | 80 | 87 |
| Cases completed without local diagnostics or assumptions | 18 | 18 |
| Cases with local P2 diagnostics | 10 | 3 |
| Cases containing analyzed and deferred scopes | 5 | 5 |
| WS-only deferred cases | 31 | 31 |
| No applicable loop cases | 108 | 108 |
| Capture / construction failures | 15 / 6 | 15 / 6 |
| Report failures | 0 | 0 |

Seven formerly diagnostic cases now complete with recorded assumptions:
CumProd, CumSum, FusedAddRMSNorm, Prod, MoE alignment count, MoE fused TopK and
GDN recompute W/U. ArgMax/ArgMin each interpret their two full-CTA shuffle
operations but retain the two warp-zero operations described below. TopK
selector interprets four named-barrier occurrences, adopts the explicit
four-round upper bound in two loops, and removes the independent-allocation
operand-order finding; its conditional access-to-barrier mapping remains local
and unresolved as detailed below.

The read-only audit validated all 267 JSON/Markdown/HTML bundles, catalog CSV
projections, source hashes, stage markers and per-invocation P1/P2 identities.
There are no case-status or ownership changes. P1 products are unchanged after
excluding the additive upper-bound metadata and canonicalizing per-invocation
UUIDs, unordered protected-variable lists and opaque TVM object addresses.
Source expressions and structural sequences are not canonicalized away.
No existing RAW/WAR/WAW, scalar-value or expression-value edges were removed.
Seventeen scopes have intended relation, diagnostic or iteration-count changes.

Evidence remains on the server under the snapshot above: `scan/`,
`native-tests.log`, `examples-check/`, `elementwise-smoke/`,
`acceptance-audit.json`, `five-delta.json` and
`independent-bounds-acceptance-normalized.json`. The independent audit separately
confirmed unchanged entrance-failure identities/stages, structural ownership,
existing value/data edges and collective input-instance binding. Its raw
pre-canonicalization differences are also retained.
No product changes were made after starting the frozen scan. This is P2-stage
acceptance with residual findings, not complete dependency or latency coverage.

### Read-only finding: quotient thread predicates

The subsequent [participant-domain migration audit](participant-domain-migration-audit.md)
records the native capability matrix, historical test gap, consumer distinctions
and repair acceptance obligations.

ArgMax and ArgMin retain two shuffle findings each for the second, warp-zero
reduction. The condition `tx // 32 == 0`, mask `0xffffffff`, width 32 and selector
range [1, 16] are available. The current structural partition preserves the
predicate but leaves the thread box at [0, 256), with `definite=False`.
`dependencies/domains.py::_atom` directly handles a variable against a constant;
it does not invert this quotient predicate. P2 subsequently consumes the
unrefined range. This is an incomplete transfer of existing participant-range
capability into the staged path, not a new shuffle requirement or missing input.

A read-only native comparison of the same condition showed that the retained
legacy `_Walker._predicated` evaluator selects [0, 32) for then and [32, 256)
for else. The current structure/selection-to-P2 path retains [0, 256) for both.
This checks the specific range behavior, not the full historical kernel result.
No implementation change was made during the frozen scan. A subsequent design
should complete the structural domain contract rather than weaken collective
lane coverage or call the legacy traversal from P2.

### Read-only finding: may-participation at a named barrier

TopK selector contains two eight-round histogram scans, with accesses under
`tx < 256 - (1 << i)`. Their original and current access domains have the same
known envelope [0, 256), but `definite=False`; the named barrier itself has an
exact 256-thread domain and ID 3. All four barrier occurrences are interpreted.
The new access-to-protocol mapping nevertheless requires definite access
domains, producing 16 localized findings (12 unique operation endpoints).

This exposes an overly strict distinction in the new protocol integration:
exact barrier participation/count is necessary, whereas a reliable may-access
envelope contained in that barrier domain can support conservative whole-endpoint
ordering. It need not first determine the exact active count in every round.
The access remains conditional for memory coverage and workload purposes.
This finding is recorded for the next design review; the frozen scan did not
change the implementation or reinterpret these findings as resolved.
