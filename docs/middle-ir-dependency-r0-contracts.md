# Dependency Rebuild: Contract Decisions

Date: 2026-10-19. Stage: R0. Status: independent review passed.

Review covers the frozen snapshot and the limited public-Program contract
conclusions below. It does not approve R1b transformation mappings or the
production cutover. The reviewer checked local probe source and the returned
12/12 console outcomes, not the download-restricted remote JSON.

This document records the interface constraints for the rebuild, not a new
dependency implementation. The governing roadmap is
`middle-ir-dependency-rebuild-plan.md`.

## Baseline and reproducibility

The reference is commit `15455d0e66734a957c65fedc4ac55aa0452219b1` plus its
uncommitted worktree. An external snapshot named
`dependency-rebuild-r0-20261019-113119` contains 466 tracked/non-ignored files,
per-file SHA-256 hashes, a source archive and a verified Git history bundle.
Ignored outputs and environments are not included. The manifest records the
branch, dirty inventory and restoration instructions. The rebuild branch is
`refactor/tile-dependency-rebuild-20261019`; switching branches preserved the
dirty worktree. There has been no implementation deletion or cutover.

The official contract probes use TileSight
`75428c41b7a1127497151a3db4316a1223d342cf` (clean checkout), Python 3.12.13 and TileLang 0.1.12 on
`tileops-jp`, with the existing CPU-only model environment. They do not compile
or execute GPU kernels. The external probe is `probe-rebuild-r0-program.py`.
The reviewed probe source SHA-256 is
`6835fbbb51a6793be937a4d779db6b1c1f3c84a30fc81e75ce944bc06b48767c`.
Its result JSON remains on the server at
`/tmp/ang-gao-tilesight-migration-20261015/probe-rebuild-r0-program.json`;
SFTP retrieval was denied, including one user-requested retry. The console
returned each assertion outcome. Do not describe this as a locally archived
result file.

The earlier quantified-solver experiment remains a failed performance
experiment, not the implementation baseline to extend. Observed unprofiled
GEMM relation evaluation increased from approximately 2.55 s to 19.66 s;
Sum increased from approximately 0.53 s to 3.58 s. These are individual probe
measurements, not repeated benchmark statistics. The later GQA result was not
recovered and is not claimed. The new implementation must measure extraction,
interpretation, projection and backend time separately.

## Observed official behavior

All twelve contract probes returned their expected outcomes, including three
expected contract rejections. Synthetic explicit phase timings isolate
dependency behavior; the reported seconds are not kernel predictions.

| Probe | Observed result | Design consequence |
| --- | --- | --- |
| Single writer and reader with one buffer name | Automatic same-iteration completion-to-start edge | Buffer names carry semantic meaning, not just labels |
| Add an explicit distance-1 edge for the same pair | Both distance-0 and distance-1 edges remain | Explicit edges do not override automatic inference |
| Shared buffer with two slots | A capacity-2 token buffer is produced | Slot lifetime is separate from the value-flow edge |
| Two ordinary writes to one buffer | Builder rejects the pipeline | Partial writers cannot simply share an ordinary builder output name |
| Explicit two-producer join using public Pipeline | Both explicit completion edges reach the DAG and analyze executes | A relation carrier exists; partial-workload construction is not validated by this probe |
| Explicit cross-round read and physical reuse | Both distance-1 edges survive without an inferred distance-0 edge | Explicit-only dependency metadata is possible through the public contract |
| Start/done events with a 3 ns lag | Start produces a 3 ns delay; done adds the 10 ns phase latency, producing 13 ns | Event kind and lag must be preserved, not only endpoints and distance |
| GEMM with a carried accumulator | A self recurrence is generated from Carry | Accumulation must not be counted twice when explicit relations are introduced |
| Serial outer loop, periodic inner loop, then exit read | Inner DAG and outer serial region both analyze | Scope exit may be represented by structural completion, without a cross-DAG edge |
| Periodic loop containing another loop | Builder rejects the structure | Do not claim arbitrary nested periodic composition |
| Inner-loop hint to an operation outside that body | Builder rejects the endpoint | Explicit Pipeline edges are scoped; cross-scope projection needs a different route |
| Semantic GEMM using official costs/cache, no explicit Timing | Work, traffic, cache results, service/completion costs and kernel time match after explicit dependency conversion | The public representation is viable for this small case, subject to real-adapter regression |

The cost/cache probe models a 128 x 128 x 64 GEMM tile over eight iterations,
with TMA loads, two shared slots per input and a carried accumulator. Both
representations produce 3.6887053920348093 microseconds. Both retain the same
65,536 bytes of shared-buffer declarations, slot lifetimes and accumulator
carry. This is a semantic interface probe, not the repository GEMM example or
a GPU measurement. It verifies operation counts, useful/executed FLOPs and
bytes, per-operation traffic, access IDs, cache results, service times and
completion latency. It does not exercise runtime feedback or report export.

The shared-slot probe also checks acquire=`write.start`, release=`read.done`,
capacity=2 and their lowered offsets. A negative control deletes explicit
buffer slots but keeps buffer declarations: no token buffers are recreated.
Therefore preserving allocation declarations is not enough to preserve reuse
constraints. These constraints must be projected explicitly or deliberately
retained from a verified official representation.

The script constructs public Programs, observes their official
`lower_launch` / `lower_periodic` products, and calls public `analyze`.
These lower-level inspection calls are test instrumentation, not a proposal
to make production depend on private inference helpers.

Relevant pinned-source locations:

- `tilesight/modeling/program/builder.py`: `_pipeline`, `_compute`, `gemm`.
- `tilesight/modeling/program/lowering.py`: `_lower_pipeline`, `_RegionBuilder`.
- `tilesight/modeling/lowering.py`: `_add_buffer_flows`, `_lower_dependencies`.

## Projection choices to validate in R2a

There must be one semantic authority: the new scoped dependency interpreter.
There are two possible *representations* of its decisions, not two resolvers:

1. A unique produced-value name can let the official frontend emit a known
   same-round RAW edge. Mechanical naming must preserve workload descriptors
   and physical storage accounting; a new value is not a new allocation.
2. Public `Pipeline.dependencies`, `carries` and `buffer_slots` can express
   relations explicitly. In the small probes, keeping workload specifications
   and buffer declarations while omitting operation read/write dependency
   metadata prevents unwanted buffer inference. The semantic GEMM probe also
   preserves costs/cache when carries and lifetimes are retained. This approves
   a candidate public representation, not wholesale replacement: physical
   capacity accounting, provenance, runtime feedback and reports must be
   compared on actual adapter Programs in R2a and subsequent stages.

Never delete inferred edges after private lowering, monkeypatch the official
engine, or merely append edges while assuming old inference disappeared.
The R2a acceptance oracle is the effective DAG plus physical resource/workload
accounting. One physical reuse relationship must have one effective capacity
constraint, even if several source relations justify it.

## Minimal internal contracts

Keep contracts in `semantics/contracts.py`; do not introduce a second parser or
parallel collection of tree IRs. The following responsibilities are distinct:

| Record | Required content | Not its responsibility |
| --- | --- | --- |
| Access occurrence | Existing SourceRef/path, operand ordinal, AccessFact, symbolic scope coordinates and participants | Choosing a writer |
| Tile region | Allocation/view identity, logical coordinate image, extents, predicates and optional on-demand representation conversion | Imposing execution order |
| Scope state | Current guarded region definitions and outstanding readers, including entry/exit transfer | Global writer-by-shadow enumeration |
| Dependency result | Source/target occurrences and events, relation kind, loop-relative mapping, guard and unresolved interpretation | Guessing missing schedule relations from names |
| Transformation/projection record | Actual source-to-target products, iteration map, physical storage identity and representation outcome | Re-running version selection after renaming |

Existing `SourceBuffer`, `AccessFact`, `ParticipationDomain`, `SourceRef`,
`LoopIterationBinding`, `InterpretationGap` and actual Builder return values are
the inputs to reuse. Existing field names need not be duplicated. Exact field
changes, uses and deletions require the R1 plan review. Symbolic expressions
retain their original identities; printed expressions are display data only.

## Retirement ownership and gates

| Replacement stage | Old responsibility to retire | Condition for removal |
| --- | --- | --- |
| R1 / R2a | Eager byte normalization and VersionCapture's global analysis coupling | Region normalization and transformation records no longer depend on a candidate ledger |
| R2a | `_incoming_accesses`, `_mark_carried`, `_ssa` as independent version selectors | Real straight-line consumer uses the authoritative result; naming is mechanical |
| R2b | Independent loop version and offset guesses | Symbolic recurrence and scope-exit relations reach actual consumers |
| R2c | `value_flow`, `value_versions`, `reaching_versions`, quantified `version_queries` and their redundant contracts | Useful semantic cases migrated; no remaining production or test dependency on retired APIs |
| R3 | Named/ring/barrier guesses and certificate-only synchronization admission | Barrier state table projects the corresponding relations |
| R4 | Duplicate projection, old shared-lowering prerequisites and obsolete diagnostics | Every retirement row has concrete symbol/caller/test/deletion accounting |

This assigns ownership, not permission to delete whole modules without checking
their other callers. No retired engine remains behind a selector or fallback.
R0 does not assert that region inference, partial workloads, reroll attribution,
runtime feedback or the four real examples have been migrated.

The initial caller inventory confirms the following concrete migration points:

- `prepare_program` calls `VersionCapture`, `_mark_carried` and `_ssa`;
  `translate.py` also re-exports the old helper symbols.
- `VersionCapture` directly calls `reaching_versions.analyze_versions`.
  Mapping tests in `test_version_transport.py` must retain useful identity and
  iteration-remapping cases without retaining this analysis coupling.
- `value_versions.resolve_versions` calls `value_flow.summarize_scopes`; their
  current direct callers are `test_scoped_versions.py` and
  `test_scope_value_flow.py`, rather than the production entry.
- `decide_versions` is exercised by `test_version_queries.py`, not the current
  production entry. Retire quantified-solver implementation tests with that
  engine; migrate useful address/iteration counterexamples to the new resolver.
- `test_access_consumers.py` and `test_provenance.py` call old carried/SSA
  helpers. Preserve their semantic and attribution assertions, not those
  implementation-specific entry points.
