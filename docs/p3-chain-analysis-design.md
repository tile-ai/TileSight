# P3-B dependency analysis over reduction chains

Status: plan and implementation independently reviewed; frozen validation
completed, 2026-10-28.

## Scope and contracts

B consumes only `ReductionPlan` from the new A entry and the captured operation,
access, condition, participant and definition/use facts it references. It does
not invoke P1/P2 parsers, revisit raw IR, choose branches, solve workload or
expand loops. P2 results and the A reconstruction tables remain unchanged.

`analyze_chains(ReductionPlan) -> ChainAnalysis` returns immutable results keyed
by A chain ID. Each result preserves the chain's items, registered operation
endpoints, zero-distance event dependencies, hard-boundary records, conservative
assumptions, source findings, unresolved semantics and ownership. It does not
partition the chain into backend Pipelines: C owns that step. Every A-owned
executable operation is consumed exactly once; opaque P2 bodies, deferred and
inactive instances retain separate inventory entries.

Loop boundary endpoints have explicit `start` and `done` events and reference
the A loop record. They have no workload, no fabricated buffer accesses and no
hardware-barrier claim. Their completion closes outstanding ordinary and async
operations by the agreed P3 modeling assumption. Operations before a boundary
complete before it starts; subsequent operations wait for its completion.
The parent solver never reads the loop body or P2 frontier. Outer-loop body
chains are analyzed independently once, with no recurrence or multiplicity
scaling; C will bind their repetition domains.

## Forward analysis

1. Bind operation/access facts to A-owned instance IDs. Preserve operand paths,
   participants, bindings and workload references. Use the existing expression,
   region and conservative-policy utilities; do not call a P2 scope parser.
2. Visit A items in source position order. Within ordinary operation bundles,
   follow the captured P1 tree and expression operand hierarchy, using P2's
   reviewed intra-iteration algorithm as the implementation reference.
3. Maintain independent B memory and issuer frontiers. Reads/writes establish
   RAW/WAR/WAW completion edges; overlapping actor domains establish launch
   order. Partial writes retain uncovered regions. Assumptions complete missing
   facts before normal analysis and remain report records, not blocking findings.
4. Preserve participant and guarded groups. Do not infer their new effects by
   object inequality against a pre-branch frontier. Use explicit endpoint
   ownership and the captured group semantics; operand alternatives have no
   fabricated evaluation order. Ordinary operations on either side of a
   loop-free group stay in the same analysis state.
5. Interpret explicit synchronization and async commit/wait with B-local
   protocol ledgers, keyed by mechanism and participant domain, not adjacency.
   Port P2's same-round protocol and collective handling; remove cross-round
   closure, distance inference and loop-entry inference. A fence or shared
   rendezvous alone is not an async drain. Pending state at a Loop is closed by
   the explicit P3 boundary assumption, not silently discarded. Unsupported
   protocol semantics remain local diagnostics.
6. At a Loop boundary, record completion relations and reset intra-chain memory,
   issue and protocol frontiers. Preserve scalar references across boundaries
   as covered by the hard boundary rather than attaching them to the next
   backend segment. At a chain end retain a completion frontier for C.

A multi-variant group containing loops retains its per-variant chain analysis
and completion references. B does not flatten variants into a Sequence, select
one, or invent a relative order. Deferred WS remains deferred. Unknown effects
are reported and never presented as fully modeled work.

### Review clarifications

Groups spanning loops use a structural fork/join. Each variant receives a fork
of the incoming memory, issuer and completion-anchor state. Its prefix therefore
sees preceding writes, and its suffix contributes to the merged outgoing state.
Edges may reference endpoints in the parent/variant chains; endpoint ownership
is retained explicitly. The group itself is not a hard completion boundary and
does not acquire an all-operations-done edge. Loop boundaries drain only the
state on their own variant path. Sibling variants receive no traversal-order
edge. Structural group entry/exit references identify the fork/join for C.

A reset preserves the Loop.done anchor and applies it to subsequent operation
entries and consecutive Loop.start events. Zero-trip loops retain the same P3
hard-separator assumption explicitly in the boundary record: completion of the
preceding region is a modeling rule, not a claim that the empty body emitted a
barrier. Headers remain once-per-invocation operations. Protocol entry is
`unspecified` at a root/body-chain entry and `drained_by_P3_boundary` only after
an actual modeled hard boundary; an unseen submission is not fabricated.

Scalar references retain source and target ownership. Same operation-region
references emit a zero-distance value edge. A reference may be marked
`covered_by_hard_boundary` only with a verified forward path and the concrete
boundary IDs on that path. Different variants or different loop-body invocation
domains without a proved path retain an unresolved/external reference. Such
records are distinct from covered references and never disappear in C's input.

## Files and transition

Put the independent implementation in `composition/chains/`: contracts,
projection, memory/issuer state, protocols/calls, analysis and reporting. P2
solver modules stay unchanged. Shared immutable products, geometry, expression
and conservative-policy tools may be imported; P2 traversal/solver entry points
may not. Keep the new entry separate from frozen legacy B/C until C migrates.

`--stop-after region-segments` runs new A then new B and emits an explicitly new
schema, including chain/boundary counts and per-chain diagnostics. JSON,
Markdown, HTML and catalog CSV must expose the same stage identity. The
`region-composition` entry remains the marked legacy A/B/C path this milestone;
no fallback between contracts and no timing claim. Its retirement is part of C
migration, not incremental changes to the legacy parser.

## Review and validation

Review this plan before product edits. Then independently review code before
native validation. Cover partial-overwrite/participant inheritance, actor-aware
launch order, RAW/WAR/WAW, expression operands and scalar uses, named shared
sync, shuffle, async copy/commit/wait, pending async at Loop, header placement,
empty chains, consecutive loops and multi-variant groups. Assert all dependency
distances are zero and no relation crosses a hard boundary except its explicit
start/done edges. Verify exact once ownership and no P2-body traversal.

Run the four main examples first (WS deferred), Abs next, then the fixed 273-case
catalog with frozen source hashes. Compare upstream A/P1/P2 products to the
accepted A baseline. Report B diagnostics separately from inherited or deferred
findings, and preserve the original entry-failure set. After the scan, summarize
remaining issues without scan-time product fixes. Review the results and commit
this milestone before starting C.

## Implemented interfaces

`composition/chains/analysis.py` provides
`analyze_chains(ReductionPlan) -> ChainAnalysis`. `ChainAnalyzer` owns chain
traversal, structural fork/join, Loop completion anchors, scalar coverage paths
and exact-once consumption. `interpreter.py` handles captured operation trees
and expression/control edges. The independent `state.py`, `participants.py`,
`protocols.py`, `calls.py` and `projection.py` retain the required intra-execution
logic without invoking a P2 solver. Common region algebra, expression queries
and conservative decisions remain shared utilities.

`chain_analysis_report` emits `tilesight-chain-analysis/v1` with
`canonical_product=chain_dependencies`. It preserves chain IDs, operation and
workload references, zero-distance dependencies, Loop boundaries, group
fork/join references, explicit synchronization and protocol records, scalar
coverage paths, source findings, assumptions and unresolved diagnostics.
Upstream A/P1/P2 artifacts are included unchanged. No new workload or timing
estimate is calculated.

```sh
python examples/run.py all --mode model --stop-after region-segments --output-dir reports/chains
python -m tools.tileops_cases.run coverage --stop-after region-segments --jobs 4 --output reports/chains-scan
```

The frozen C entry still uses its explicitly marked legacy A/B products.
Retiring those implementations and their compatibility tests belongs to the
subsequent C migration. New B never falls back to them.

Review regression cases cover the former partial-write branch-state bug,
condition completion before controlled operations, isolation of an outer-loop
body from parent operation endpoints, true cross-participant conflicts without
invented direction, and branch-local queues that cannot be merged. Unmergeable
protocol streams retain a local diagnostic instead of assigning synthetic
commit ordinals. Scalar tests cover a verified hard-boundary path, different
variants, and distinct parent/body invocation domains.

## Frozen validation results

Validation used TileOPs `ec7637d9bc886aceb861a4c99782ac9b42c614cf` and TileSight
`75428c41b7a1127497151a3db4316a1223d342cf`, with the fixed 273-case catalog and
`cap16` policy. Source hashes were captured before testing and verified after
the scan. The A baseline is commit `8557fea`.

| Check | Result |
| --- | --- |
| Targeted native tests | 41 passed |
| Related native regression suite | 689 passed in 97.56 seconds |
| Four main examples | B JSON/Markdown/HTML generated; A/P1/P2 unchanged |
| Abs smoke | Passed in 15.44 seconds |
| Fixed catalog | 252 B reports; 15 capture and 6 build failures, matching the previous failure set |
| B outcomes | 213 without local diagnostics/deferred regions; 34 with deferred regions; 5 with local diagnostics |
| Inventory | 315 chains, 268 Loop completion boundaries, 4,927 consumed operations |
| Dependencies | 12,983 zero-distance event edges |
| Catalog elapsed time | 834.90 seconds |

There were no new B execution failures or report failures. Every B-owned
operation was consumed once; A, P1 and P2 products matched the frozen baseline.
GEMM, GELU and Sum had no local B diagnostics. GQA retained one local diagnostic
in addition to its separately deferred WS regions. C assembly and timing have
not run on these new B products.

### Baseline local diagnostics

The following findings describe the frozen initial B snapshot. Their subsequent
resolution and the deferred WS-prefix finding are tracked in
[P2/P3 execution semantics alignment](p2-p3-call-and-protocol-alignment.md).

| Cases | Records | Finding and current interpretation |
| --- | --- | --- |
| `gqa-ws-f16-s8192-h16-kv4-d128` | 1 | `tl.set_max_nreg` falls through the generic synchronization handling. The issuing thread range is known; this is a call-semantics gap. |
| `deltanet-decode-raw-b64-h16-d128`, `gated_deltanet-decode-raw-b64-h16-d128` | 2 | `tl.shfl_sync` selector `tx // 2 * 2` has a resolved range `[0,30]` with width 2. The current collective rule requires the selector to lie within the width. Review the call semantics and the corresponding P2 rule; this is not a failed expression simplification. |
| `attention-decode-nosplit-rope-f16-k8192` | 1 | Named-barrier participant-count check reports a mismatch. This is an analyzer finding, not a claim that the kernel is invalid. |
| `topk-selector` | 2 | Branch-local named-barrier events cannot currently be merged into a single ordered protocol stream. The events remain in the report; no sibling order is invented. |

The snapshot was not modified during the scan. These findings require a joint
review of B and P2 rather than isolated B fixes. In particular, copied P2 rules
must not be treated as a correctness oracle.

### Reporting and artifacts

Detailed scan and example reports, source provenance, hashes and audit results
are retained under
`/data/home/ang.gao/development/p3-chains-20261028-r1`. JSON, Markdown and HTML
contain assumptions and source findings; the scan ledger retains their counts.
CSV currently includes B chain/boundary/product fields but does not include the
B assumption/source-finding counts. Markdown exposes the A contract and B chain
sections but does not have a separate B schema heading. These are presentation
limitations, not missing JSON evidence.

The independent final audit passed on 256 reports (252 catalog cases and four
main examples). It verified the exact catalog IDs and failure stages, unchanged
upstream products, operation/boundary ownership, zero-distance event references,
per-chain projections, no direct edge bypassing a hard boundary, source hashes,
pins and report/CSV consistency. This is an artifact and wiring acceptance;
the six local semantic diagnostics remain explicit.

## Baseline P2 cross-check

Read-only counterexamples confirmed that P2 also lacks a condition-completion
edge for a retained guarded group, and reports neither an edge nor a local
finding for two unordered participant arms with conflicting shared accesses.
Its generic synchronization path also leaves `tl.set_max_nreg` pending. These
are shared rule gaps, not evidence of a new A-to-B wiring regression. New B has
explicit control-completion edges and actual-branch-endpoint conflict reporting;
P2 remains unchanged in this snapshot.

The TopK protocol findings have a different origin. Its captured pattern has an
exact `[0,256)` participant domain containing `storage_sync("shared", 3, 256)`
within a 1024-thread CTA; the other participant arm has no matching protocol.
P2 interprets the corresponding named barrier. B's new join rule marks the
streams unresolved merely because their non-ordinary endpoint lists differ.
That test is too broad: a difference between disjoint participant streams does
not itself establish an ambiguous queue. The next design should classify by
protocol identity and participant domain. Do not transfer B's blanket join rule
back into P2.

The attention-decode count finding comes from a shared rule, but its cause is
not yet established. The report has a 256-thread participant domain and barrier
count 128, whereas the original `get_tir()` launch has 128 threads and the final
launch has 256. The intermediate participant domain and compiler WS rewrite
must be traced before changing the count rule. Preserve this as an open question,
not a kernel-invalid verdict or permission to accept mismatched counts.

Future fixes should apply common semantic counterexamples to the independent
P2 and B implementations. Their expected event/participant contracts, rather
than either implementation's previous output, define the test oracle.

### Shared semantic follow-up

| Rule | P2/B conclusion | Next design requirement |
| --- | --- | --- |
| Condition completion | P2 supplies issue order but lacks the condition.done control edge; B now supplies it. | Add the P2 control rule without changing iteration distance or invocation scope. |
| Unordered participant effects | P2 lacks conflict reporting between real branch-owned endpoints; B now reports it. | Preserve explicit synchronization evidence; report unresolved direction without inventing sibling order or including pre-branch writer fragments. |
| Protocol merge | P2 accumulates a global event list; B retains branch state but its stream-equality check is too broad. | Define merge rules using protocol identity, participant domain and path condition. Review each implementation against the same semantic cases. A flat list alone is not proof that every P2 pairing is wrong. |
| Direct shuffle | Both require selector < width and later use `base + select`. | Apply the direct-shuffle source-lane modulo rule; keep up/down/xor variants separate. |
| Register control | The vocabulary already declares `register_control`, but both generic sync paths fail to consume it. | Preserve register allocation/deallocation semantics; do not erase the call or model it as a CTA memory barrier. |
| Named barrier count | Shared check, unresolved intermediate-domain provenance. | Trace the 128-to-256 thread expansion before changing count or participation rules. |

TileLang's CUDA code generator forwards the four `tl.shfl_sync` operands to
`__shfl_sync`. CUDA specifies that direct-shuffle source lanes outside the
subgroup width are interpreted modulo that width. Therefore the two observed
width-2 cases require a collective-semantics correction in both implementations,
not a more permissive unknown-address assumption. See the
[CUDA warp shuffle specification](https://docs.nvidia.com/cuda/archive/11.2.2/cuda-c-programming-guide/index.html#warp-shuffle-functions).

The register-control gap also needs a semantic rule rather than deletion:
TileLang lowers the call to warpgroup register allocation/deallocation. PTX
`setmaxnreg.inc` may wait for the CTA register pool, and `.sync` carries warp
synchronization semantics. See the
[PTX setmaxnreg specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#miscellaneous-instructions-setmaxnreg).

Parent-control leakage into independent loop bodies and scalar boundary-path
bookkeeping were new A/B integration issues fixed before freezing this snapshot;
they are not grounds to change P2. No P2 implementation was modified in this
milestone. The follow-up changes require a separate reviewed plan.
