# Recursive Dependency Interpretation: Sequence State

Date: 2026-10-19. Status: revised plan and bounded implementation passed
independent review. Production entry remains unchanged.

Prerequisite: slice 1 at `60efa20`. This slice implements the sequence-state
transfer described in the recursive design. It does not switch production,
introduce a public selector, or extend the legacy candidate/shadow solver.

## 1. Scope and ownership

Consume the existing `RecursiveNode` and its effective domain and `Op.accesses`.
Do not inspect TIR statements again or reconstruct order from operation names.
The structural/context traversal and its leaf vocabulary remain unchanged.
One recursive state-transfer function owns version decisions. Geometry remains
in `dependencies/regions.py`; new state contracts remain in `contracts.py`.

Supported here: nested sequences, pure lexical binding scopes, empty nodes and
unconditional tile operations in one common execution domain. Constant branches
with exactly one nonempty arm can forward that arm. Enclosing allocations retain
updates across sequence/binding exit. Allocation declarations/aliases are not
introduced in this slice. Temporal or element loops, nonconstant branches,
participant changes and synchronization effects retain a scoped interpretation
gap; they must not be flattened or silently treated as empty.

The initial executable operation domain is logical tile `elementwise`/`reduce`
work with register/fragment or synthetic logical accesses, no per-lane/thread
binding, actor partition, asynchronous engine or barrier/ring/window metadata.
This is a tile-value completion contract, not a statement that scalar shared
accesses or asynchronous copy/WGMMA complete synchronously. Those operations
remain local transfer gaps in this slice. Do not identify completion semantics
from generated names or the absence of an explicit wait. Tests include scalar
shared and asynchronous-operation counterexamples. Extension to physical storage
and asynchronous protocols belongs to their explicit execution-domain rules.

This is an internal pre-cutover seam. The final production recursive interpreter
will compose these transfers with loop/choice/participant rules, not retain a
second version resolver.

## 2. Data structures

All records use occurrence identity `(SourceRef, product ordinal, access ordinal)`;
operation display names are not identities.

- `AccessOccurrence`: source, product/access ordinals and normalized TileRegion.
- `RegionFrontier`: an occurrence plus its surviving region (writer or reader).
- `SequenceState`: current writer fragments, outstanding reader fragments, and
  allocations whose transfer is locally unresolved; immutable at call boundary.
- `DataDependency`: source/target occurrences, RAW/WAR/WAW, exact intersection,
  done-to-start events and same-occurrence distance zero.
- `SequenceTransfer`: entry reads not satisfied by an in-scope writer, exit state,
  dependencies and source-scoped interpretation gaps.

Entry reads are requirements on the enclosing scope, not errors or a claim that
the kernel reads uninitialized storage. Reads must also remain outstanding so a
later overwrite gets a WAR constraint even when their value came from outside.
Local gaps distinguish partial information from an accepted complete transfer;
they do not reject the input kernel.

## 3. Operation transaction

Use the effective context already owned by the node; normalize each access once.
Reads and writes in one operation are a transaction, not an ordered operand list.

1. Read against the entry writer frontier. Emit RAW on exact overlapping pieces;
   subtract their union from the read to obtain uncovered entry requirements.
2. Compare all writes with the entry writer/reader frontiers. Emit WAW/WAR on
   exact intersections. Do not create self-dependencies for read-modify-write.
3. Remove only regions overwritten by the union of the operation's writes from
   both old frontiers. Preserve all residual pieces and their original sources.
4. Add this operation's writes and the portions of its reads not overwritten by
   its own writes. Its overwritten reads are already ordered before its write;
   future WAW from this operation carries that completion boundary.

Overlapping writes within one operation retain their access provenance without
inventing an order between operands. Exact endpoint edges may be deduplicated at
projection, but source region justifications remain available.

For aliases requiring byte partition not yet supported by region subtraction,
unresolved overlap, or an unnormalized access: record the local reason and mark
that allocation's state unresolved. Do not select an old writer as the exact
producer across such an update. Other allocations continue normally. An unknown
structural subtree with unknown effects invalidates the following state transfer
for that scope; it is not skipped. Recovery after such a subtree is outside this
slice. No blanket Refusal or evidence-admission guard is introduced.

Allocation buckets and contamination use the same opaque-data-first identity as
region algebra, including aliases with different view/storage names. A tainted
allocation's reads are retained as unresolved requirements, not classified as
external entry reads. An operation's allocation-local update is transactional:
if comparison/subtraction fails, discard all tentative edges/entry requirements
for that allocation in this operation and retain the unresolved occurrences.
Earlier resolved operations remain valid history. No new physical allocation
is inferred from a view name.

## 4. Target projection and real consumer

Use source occurrence to actual emitted product mappings, never matching by an
operation's printed name. A bounded test seam feeds ordinary tile work through
the existing emitter, then constructs the public Pipeline representation verified
in R0: retain workload specs and physical declarations, suppress read/write
metadata used for automatic buffer-flow inference, and install the interpreted
explicit dependencies. Do not edit a privately lowered DAG or fabricate Timing.

This carrier is used only for the supported acyclic single-occurrence body. A
one-trip Pipeline is a test adapter, not a claim that every source sequence is
periodic or may be reordered. The tests must inspect the effective DAG, including
the absence of unwanted automatically inferred edges, then run official analyze.
No lifetime/capacity, carry or actor-order information may be lost. The fixtures
use no buffer slots, carries, actor ordering or asynchronous protocol; projection
of those features belongs to subsequent slices.

## 5. Validation

- Exact RAW, WAR and WAW; independent allocations/regions have no edge.
- Whole write, partial overwrite, whole read: both remaining old regions and new
  region have the correct producer. Nested sequence and binding exits preserve it.
- External read followed by write creates WAR and an entry requirement.
- Read-modify-write, multiple reads/writes, repeated operation display names,
  empty regions, rank-zero storage and immutable input state.
- Same opaque allocation with distinct view/storage names, including unknown
  view write followed by read; no false external entry read after contamination.
- Small exhaustive address oracle for writer choice and outstanding readers;
  enumeration exists only in tests. Large extents do not enumerate elements.
- Unresolved access contaminates only its allocation; unknown-effect subtree
  cannot leave a falsely complete suffix. Unsupported loops are not flattened.
- Real emitter / public Pipeline / analyze: partial writers join, WAR/WAW reuse,
  unchanged work/resource declarations, effective edge endpoints and distances.
  Sentinels prevent calls to the retired version selectors in this seam.
- Run slice 1 and new tests in the pinned remote CPU environment. Record elapsed
  times. Independent code review must inspect state evolution and target edges.

No new coverage claim or production cutover follows from these tests. No legacy
module is deleted yet: its callers still belong to the unmodified production
entry. This slice adds the replacement for its sequence responsibility; removal
remains mandatory at the reviewed cutover, not a permanent fallback.

## Initial validation (not acceptance)

Candidate `/tmp/recursive-slice2-r1.SaNnA3`: 65 passed, 2 failed in 28.76 s.
Both failures were in the test's DAG inspection: direct `lower_periodic` needs
an official cost oracle when operations do not carry explicit Timing. The test
now uses the official GenericOracle with the actual analyze wave context, checks
that its costs equal the public results, and does not fabricate Timing values.

Candidate `/tmp/recursive-slice2-r2.wyKGoJ`: 18 sequence tests passed in 2.22 s,
including two real emitter/Program/analyze fixtures and a 729-trace point oracle.
Further tests check alias-frame transactional failure and preservation of each
operation's work/traffic/service costs through explicit relation conversion.
These bounded logical register-view fixtures do not validate global-cache
coordinate projection, asynchronous completion, WS, or production migration.

Candidate `/tmp/recursive-slice2-r3.tlRYVZ`: 130 tests passed in 29.82 s across
sequence transfers, recursive domains, regions, access facts, source events and
provenance. Includes 19 sequence tests, two real consumer fixtures, and the
unchanged production four-example access smokes inherited from the region suite.

Clean-isolation check `/tmp/recursive-slice2-clean.07Q6TU`: 68 tests passed in
12.49 s. Input was `git archive 60efa20` plus only the new sequence module, its
tests, and the required central records (the existing uncommitted
`InterpretationGap` definition plus the seven sequence records). No unrelated
dirty implementation or experimental version solver was included. Independent
code review subsequently passed; neither validation is production cutover.

## Independent code review

Verdict: PASS for logical tile sequence state only. The reviewer independently
ran the three new recursive/region/sequence suites on R3 (68 passed in 24.85 s)
and the clean isolated overlay (68 passed in 18.52 s). An additional read-only,
fixed-seed two-dimensional point oracle checked 80 traces of six operations,
including multiple reads/writes in a transaction; RAW/WAR/WAW and entry-region
point sets agreed. This additional oracle was review instrumentation, not a new
per-element implementation.

Reviewed boundaries: allocation-local rollback, alias contamination, unresolved
read classification, read-modify-write snapshots, union overwrite residuals,
unknown subtrees, completeness of inherited state, and actual target edges and
work/capacity accounting. No blocking finding remains for this slice.

The next slice must specify symbolic temporal recurrence and scope entry/exit
composition separately, including nested structure. Unresolved conditional joins
and WS/barrier state are not implemented here. Legacy retirement is still pending
the production migration gate. Commit scope is restricted to this plan, the
sequence transfer module/tests, and the central records validated in isolation.
