# Stage B1: Invocation Extraction Inside the Recursive Visit

Date: 2026-10-21. Baseline: `ea43e70`.
User scope update: the B2 recovery/atomic-publication follow-up proposed below is
deferred. The immediate follow-up only exposes existing interpretation issues
in reports; see [the reporting slice](interpretation-diagnostics-reporting.md).
Status: plan and revised code static reviews PASS; native verification in
progress. No commit or push yet.

Parent: [capability replacement plan](recursive-capability-and-output-contract-plan.md).
Tracked gaps: [G01/G02](recursive-capability-gaps.md).

## 1. Bounded objective

Replace the production sequence
`interpret(empty callback) -> hydrate_source(saved contexts)` with one recursive
semantic traversal that invokes the existing vocabulary before successor state
is calculated. Do not introduce another parser, shadow execution or repair pass.

B1 establishes this lifecycle and preserves known semantics. B2 will implement
atomic local-issue publication and unknown-effect continuation on this lifecycle.
This intermediate commit does **not** claim to remove global refusals, close G01
or G02, or increase coverage. Unexpected exceptions still propagate. No broad
`except Refusal: continue` is permitted in B1.

The split is deliberate: validate the traversal change before changing failure
policy. It is not a second production path or a compatibility mode. Target
preparation, dependency algorithms, residency and TileSight remain unchanged.

## 2. Current ownership to preserve

`recursive.interpret` owns scalar substitution, branch partition, loop/selector
classification, occurrence order and scope exits. `VocabularyAdapter` owns
operation extraction, declarations and value materialization. `source_input`
owns finalized event/product identity binding. None should take another's job.

Retain original syntax identity, symbolic temporal axes, slot selectors, source
loop metadata and physical participation. Scope events precede descendants;
binding events precede lexical uses. These orderings already carry semantics.

## 3. Lifecycle

Within the existing recursive visitor, separate node entry preparation from
child execution and exit assembly:

```text
incoming context + syntax node
  -> prepare entry metadata in the recursive owner
  -> enter invocation registration scope
  -> extract this node's operation/binding facts, when applicable
  -> compute leaf exit OR recursively visit children in structure-defined order
  -> compute scope exit / recurrence / branch merge
  -> finalize RecursiveNode with products and exact event IDs
  -> close registration scope
  -> return node and outgoing context to parent
```

Entry preparation derives only information needed before children. Exit-derived
information is not prematurely claimed: recurrence completion gaps and merged
outgoing state are finalized after children. The internal entry metadata uses
the existing `RecursiveNode` fields with no children/products, rather than a new
parallel structural IR. Callback snapshots remain private.

Refactor `scope_gaps`/axis classification as needed so an axis is classified once
for the current entry and reused by its body. The conservative may-effect
inventory remains an inventory, not a second invocation or execution traversal.

### Per-kind ordering

| Kind | Before children | Children / exit |
| --- | --- | --- |
| Sequence | Scope registration | Child exit determines the next child's context |
| Block / wrapper | Scope declarations and metadata | Visit in lexical order; export state without local allocations |
| Loop | Classify axis and selector, retain symbolic metadata; register scope | Visit one symbolic body; existing recurrence/exit logic remains authoritative |
| Selected-slot loop | Entry kind is `selector`, with original loop axis and selection | Preserve selected coordinate and source-loop metadata for descendants |
| Thread/CTA scope | Record introduced axis before child extraction | Preserve selected CTA/ranges and physical-participant behavior |
| Branch | Register branch source and incoming context | Evaluate/partition condition, visit arms, then merge using existing semantics |
| Binding | Derive `BindingOutput`, extract/materialize exactly one binding event | Publish definition before lexical children; restore lexical ownership at exit |
| Store/evaluate | Measure current participation and extract operation facts | Apply existing scalar store/evaluation exit before subsequent siblings |
| Empty/retained syntax | No executable vocabulary callback | Preserve syntax/status without invented events or execution |

No callback may visit child structure, select a branch or substitute the current
temporal variable by an arbitrary concrete iteration. Its temporary frame is
restored on normal and exceptional exit.

## 4. Source-publication bridge

`source_input` supplies a single invocation lifecycle adapter to `interpret`.
Keep vocabulary callback signatures `(node_snapshot, scratch_domain, ancestors)`
to avoid rewriting operation extraction. Ancestors are root-to-parent entry
snapshots, with no children/products and with private expression contexts.

The bridge performs the existing identity checks:

- Empty initial collector and exactly identified newly registered event IDs.
- Source occurrence matches; products belong to exactly one finalized event.
- Binding callback owns exactly one binding event before its children.
- Scope entry may create only effects/declaration events, not operation work.
- Scope exit cannot create events or suppress a failure.
- Returned `SourceInput` binds actual original product objects and preserves
  invocation domains. A same-source event is not a substitute for identity.

The recursive visitor receives the publication result for its current node;
it does not inspect mutable walker registries or infer operation effects from
event count. The bridge does not write successor expression contexts.

For the existing pure recursive tests, the lightweight leaf callback remains a
caller of this same traversal without production registration. Supplying both
that callback and production lifecycle extraction is an API misuse, not two
ways to interpret an operation in a single run. Test helpers must not become a
public selector or fallback path.

## 5. Diagnostics during an incomplete traversal

The existing syntax-only `AnalysisProgress.source_tree` is available before
translation. Preserve this full syntax inventory independently of semantic work.
Do not compute a second interpreted tree solely to retain the old checkpoint.

Record entry/completion of actual recursive occurrences with detached domain
facts. Distinguish source identity from invocation identity: an interval split
may visit the same source several times. Occurrence paths must therefore include
the emitted child index/role, as the current source checkpoint does, not only
`source.node_id`. Record `entered`, `completed` or `interrupted` for visited
occurrences; later syntax remains unvisited, not interpreted under a guessed
context. Include selected-axis/selector metadata at entry and final local gaps
at completion.

On success, the normal finalized source interpretation remains the authoritative
report snapshot. On failure, retain actual prefix/active-scope diagnostics and
finalized events. No diagnostic tree is submitted to target emission. Detached
payloads must not retain native contexts or execute arbitrary native printers.

Avoid copying the growing root after every leaf: accumulate one diagnostic
record per actual occurrence. This is reporting, not a second state evaluator.

## 6. Concrete file changes and retirement

| File/group | Change |
| --- | --- |
| `semantics/dependencies/recursive.py` | Entry/body/exit lifecycle inside the sole recursive visitor; retain existing transfer algorithms |
| `semantics/dependencies/source_input.py` | Integrate event binding with that lifecycle; remove production hydration traversal |
| `semantics/vocabulary_adapter.py` | Adapt lifecycle metadata only where necessary; keep extraction and callback ownership |
| `translate.py`, `progress.py` | Connect actual occurrence diagnostics; keep detached snapshots and operational exceptions |
| `tests/test_source_invocations.py`, `test_source_scopes.py`, `test_source_hydration.py` | Migrate useful assertions to the one live intake; retire saved-tree hydration API assertions |
| Recursive binding/value/selector/scalar tests | Preserve semantics and add lifecycle-order assertions |

Also migrate `test_binding_hydration.py`, `test_vocabulary_adapter.py` and the
checkpoint use in `test_recursive_catalog_captures.py`. Replace post-hydration
mutation prohibitions with single-evaluation/witness assertions over the whole
live entry. Preserve BatchNorm/Mamba product, access and failure-prefix checks.

Delete `hydrate_source` after its tests use the new intake; no test-only copy of
the retired semantic staging in the package. A fixed expected snapshot/test
fixture is acceptable comparison evidence, not an alternate production parser.
Keep product identity, scope cleanup and scratch-isolation assertions.

Do not include the suspended protocol-observation test edits in this commit.
Do not update public numeric/work/protocol baselines to make the tests pass.

## 7. Verification matrix

1. Scope entry precedes descendant extraction; scope exit follows finalized
   children and creates no source events. Failure suppression remains an error.
2. Binding products/definitions are published before uses. Aliases, address
   escape and repeated definitions preserve source identity and lexical scope.
3. Scalar store -> next condition/address/bound sees the existing correct exit.
   A test callback trace demonstrates extraction occurs before deriving the next
   sibling context, rather than merely before the next extraction callback.
4. Nested sequence/branch/loop contexts remain unchanged for known cases;
   temporal coordinates remain symbolic; selected-slot ancestors are retained.
5. Empty loops/dead arms and retained unknown scopes create no executed products.
   Unknown continuation is not claimed at this stage.
6. Callback scratch changes cannot mutate authoritative contexts. Exact original
   products, zero-work/effects-only events and binding events remain attributable.
7. Injected implementation exceptions preserve actual prefix diagnostics and
   mark later syntax unvisited; they are not swallowed or converted to success.
8. Interval-split visits sharing one source retain distinct diagnostic occurrence
   records. Successful final reports have the same authoritative source facts.
9. Native regression: recursive/domain/scalar/binding/materialization, source
   collection, compiler-plan, dispatch, queue/barrier and progress tests.
10. All four real public examples: unchanged work/protocol digests, justified
    timings, actual Program/analyze and JSON/HTML/CSV/Perfetto outputs. Compare
    against the clean checkpoint; do not promote its existing failures to passes.

Local syntax/import checks do not replace native TileLang/TileSight validation.
Run new code in a separate checkout so the clean checkpoint suite remains
untouched. Classify its terminal failures before accepting B1. Implementation
requires an independent plan PASS; commit requires verification and independent
code review. The next B2 plan must inventory all remaining mutable publication
owners before enabling local unknown-effect continuation.

## Review record

2026-10-21: `/root/barrier_handoff_plan_review` PASS for bounded B1 only. Required
checks include all hydration callers, actual failure-prefix evidence, and entry
metadata versus final recurrence/local gaps. B2 continuation and global-gate
retirement are not authorized by this slice's review. No native validation was
performed by the reviewer.

Code review: `/root/barrier_handoff_code_review` initially requested two changes:
prepare physical CTA selection domains before executable scope registration, and
check scratch isolation against the actual collected tree. Both are implemented
and independently re-reviewed PASS. Four native counterexamples cover physical
For/attribute scopes with unresolved selected values/ranges. This is a lifecycle
correction, not a new admission rule.

## Implementation and verification record

- Production `collect_source` now uses the recursive invocation lifecycle.
  `hydrate_source` is deleted with all source/test imports and callers migrated.
- Entry headers carry axis/selector/binding metadata; final nodes carry exit
  diagnostics. Registration and scratch frames are closed on failure.
- Incremental progress records actual occurrence paths, including repeated source
  identities; successful final source snapshots remain separate from failure
  prefixes. Unvisited syntax is not assigned a future interpreted context.
- Existing protocol-test worktree edits remain suspended and are not included.
- Local validation: compileall passed; 20 tests passed / 21 skipped because the
  local environment lacks native dependencies. Skips are not native acceptance.
- Native R1 candidate: `/tmp/recursive-invocation-b1.0TaWnH`. Focused tests:
  103 passed / 1 failed in 213.07 seconds. The failure was independently reproduced
  on unchanged `ea43e70`: a prepare-failure test stub did not accept the existing
  `cta_swizzle` keyword. The test now accepts and checks that keyword while still
  injecting `TEST_PREPARE`; production preparation is unchanged.
- R1 four real public examples: 4 passed in 200.16 seconds, including work and
  protocol digests, timings and all report-format assertions.
- R2 candidate: `/tmp/recursive-invocation-b1-r2.4n3lzn`. Uploaded patch archive
  SHA-256: `a567a9a9b43833d4bc05118a726c26d2adb0524c7d7d0ca20d2429970badc0a2`.
  Focused verification: **108 passed in 204.08 seconds**, exit code 0. The
  four-example rerun also passed: **4 passed in 171.90 seconds**, including work,
  protocol and timing comparisons and complete report generation. These results
  are from the revised candidate, not transferred from R1.
- The clean full checkpoint suite and broader R1 recursive/protocol regressions
  are separately running. Classify all terminal failures before acceptance.

No unknown-effect continuation or global-gap gate deletion is claimed here.
G01/G02 remain open until the next reviewed local-publication/state slice and
downstream integration are completed.
