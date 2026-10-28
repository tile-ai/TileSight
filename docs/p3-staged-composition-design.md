# P3-A/B/C: local dependency analysis and structural assembly

Historical implementation record. Public A/B/C report entries now use
[reduction chains](p3-reduction-chain-design.md),
[chain analysis](p3-chain-analysis-design.md), and
[chain composition](p3-chain-composition-design.md). The legacy helpers below
remain for historical regression fixtures, not as a public-entry fallback.
Program emission is tracked separately in [the binding plan](program-binding-plan.md).

Status: implemented, independently reviewed and frozen validation completed with
documented semantic/binding gaps,
2026-10-28. Supersedes the P3-B compound-boundary
inference in `region-composition-plan.md`; P2 is unchanged.

## Contracts

- A (`partition_regions`) preserves the existing layout, ownership and groups.
- B (`analyze_segments`) consumes that layout and immutable operation facts. It
  returns an input-identified table of single-execution segment results. Each
  result contains operation endpoints, source/workload references, participant
  domains, internal event dependencies, assumptions, diagnostics and protocol
  provenance. It exports no read/write frontier or pending protocol for C.
- A-owned loop headers and local evaluations are separate B evaluation units,
  keyed by owner region and retained at their original invocation position.
  They are not silently omitted or interpreted by C. Expression operands retain
  their partial order. Cross-unit scalar definitions remain provenance; C does
  not construct operation-level edges between separate Pipelines.
- C (`assemble_regions`) consumes A, B and the referenced P2 products. It only
  substitutes references and recursively preserves Sequence/Loop/group roles,
  domains and original placement. It performs no memory, issuer or protocol
  inference. P2 references carry existing status/diagnostics without rebuilding
  a whole-loop footprint. Loop completion remains an explicit P3 modeling rule.

B results use immutable records indexed by stable segment/evaluation IDs. Each
operation retains its instance ID, source operation ID, issuer, participant
domain, source location and workload binding reference (not newly computed work
or timing). Dependencies have endpoints and event kinds, with distance zero.
Multiple entry/exit operations are valid. A successful report is not a schedule
or a timing result. Work/event/resource binding and Program emission remain later.

## Boundaries

Plan review passed. The segment/evaluation tables must cover every P3-owned
instance exactly once, excluding P2 bodies, deferred and inactive ownership.
Each evaluation retains its owner, placement/role and expression paths. C has
an explicit evaluation slot: headers execute once before body entry; conditions
execute before their retained group. Child array order does not imply ordering
between group arms. B uses its own schema; C advances to v2. Historical scan
reports are comparison baselines only, never reusable new-stage results.

The forward solver may retain its private memory/issuer/protocol state while
analyzing one B unit. That private state is not a cross-region API. Supported
shared rendezvous leaves provenance and internal edges, not a composition gap.
Unresolved explicit submit/wait pairing inside a unit remains a local B finding;
this change does not fabricate a queue or fix GDN's copy/wait pairing.

C models ordered siblings as complete-before-next through Sequence. It does not
generate redundant RAW/WAR/WAW, issuer edges or synchronization obligations.
Loop bodies and outer serial repetitions retain completion semantics. Zero-trip
bodies are unexecuted; headers remain outside body repetition. Unknown trip
counts remain parameterized and do not cause guessed execution counts.

Participant/guard groups are retained as groups, not serialized. A group spanning
loops remains explicitly awaiting backend group binding; it is not claimed as a
supported Sequence. WS stays deferred. Unknown effects and inherited findings
remain visible regardless of removal of old composition diagnostics.

## Files and retirement

Keep `layout.py` for A. Add `segments.py` for B batch ownership, endpoint products
and local evaluation units. Keep `segment_analysis.py`, `segment_state.py`,
`facts.py` and `protocols.py` for B only. Rewrite `compose.py` as C-only assembly;
move inherited P2 reporting to a small product reader. Delete `boundaries.py`,
whole-loop effect reduction, `SegmentState.consume`, compound frontier products,
cross-region protocol-transfer diagnostics and modeled boundary relation rules.
Keep useful private state tests; retire tests whose requirement was cross-region
dependency re-inference, replacing them with C non-inference tests.

Expose `region-segments` as the B stop point and retain `region-composition` for
C. Reports distinguish A layout, B local parsing, C assembly, inherited findings
and deferred groups. B/C reports have separate schemas and completion status.
CLI/examples/catalog/background runner and JSON/Markdown/HTML/CSV must agree.
Existing default model behavior is unchanged in this stage-only milestone.

## Implemented products and entry points

```text
RegionLayout (A)
    -> analyze_segments(layout)
       SegmentAnalysis (B)
       ├─ segments[segment_id]       immutable result table
       ├─ evaluations[region_id]     headers / local expression evaluations
       ├─ consumed_instances        exact P3-owned instance set
       └─ external_value_references provenance, not cross-region scheduling edges
    -> assemble_regions(layout, analysis)
       CompositionResult (C)
       └─ AssembledRegion tree
          ├─ segment_ref / p2_ref
          ├─ evaluation_ref / evaluation_position
          ├─ child roles / ordering / loop_domain
          └─ inherited findings / deferred binding / completion assumption
```

Each B unit has `operations`, `dependencies`, `assumptions`, `diagnostics`,
`provenance`, `unknown_operations` and `placement`. An operation endpoint records
the instance and source operation IDs, source location, expression path, issuer
reference, participant domain, active status, workload reference, iteration
bindings, cost weight and aggregation reference. References do not apply work
weights or create timing; later binding must apply them exactly once.

Dependencies use operation endpoints and start/done events. Their distance is
zero. Endpoints in different B units are not linked by B. A header evaluation
has an explicit `before_body_once_per_invocation` position in C. Groups retain
their original source kind and child roles; array order does not serialize them.

```sh
python examples/run.py all --mode model --stop-after region-segments --output-dir reports/p3b
python examples/run.py all --mode model --stop-after region-composition --output-dir reports/p3c
python -m tools.tileops_cases.run model --case abs-regcopy-bf16-67108864 \
  --stop-after region-segments --output reports/p3b-abs
python -m tools.tileops_cases.background start --stop-after region-composition \
  --pipeline-inner-loop-mode cap16 --jobs 4 --output reports/p3c-scan
```

A C-stage payload contains both `region_segments` and `region_composition`, with
separate pass status. B-only runs leave C `not_run`. Overall and local coverage
are distinct, so a deferred WS region is visible even when all eligible B units
complete. Catalog CSV includes B results alongside C results. Stage reports
remain JSON/Markdown/HTML artifacts; they do not claim a Perfetto schedule.

## Validation and review

1. Independently review this plan before product changes.
2. Implement contracts, independent B output, pure C assembly and reporting.
3. Review code. Test exact operation ownership; endpoint/work references;
   partial-order operands and participant groups; header evaluation; zero/unknown
   loops; unknown diagnostics; and C's inability to invoke B or P2 inference.
4. Native regressions and five examples, then Abs smoke; compare unchanged P2/A
   and B-internal relations with the frozen predecessor. Run the fixed catalog
   through C, with both B/C reports. Keep capture/build/WS distinct.
5. Freeze scan inputs/code, classify remaining findings without scan-time fixes,
   audit products and report counts, then commit. No Program/latency claim.

## Validation record

Independent plan, core implementation and entry/report reviews passed. The
reviewed code passed 50 focused native tests, followed by 663 broader native
regressions in 96.74 seconds. GEMM, GQA, GELU, Sum and pipelined GEMM reproduced
the prior default model estimates and source coverage. All five generated B/C
reports; the deferred WS and four existing GQA B findings remain explicit.
The Abs catalog smoke and the independent B-only entry also completed.

Frozen artifacts are stored on `tileops-jp` at
`/data/home/ang.gao/development/p3abc-20261028-r1`. Source manifests identify the
reviewed overlay relative to local base `ec79004`; the copied remote checkout's
Git HEAD alone does not identify this implementation.

| Frozen full-catalog check | Result |
| --- | --- |
| Catalog size / scan time | 273 cases / 886.91 seconds |
| B/C reports generated | 252; zero new execution failures and zero report failures |
| Existing entrance failures | 15 capture and six build failures; exact case sets and stages unchanged |
| Local/assembly diagnostic cases | 33: 19 have B findings, 16 have C findings, with two cases in both |
| Cases containing deferred WS | 36; overlaps the diagnostic cases |
| Produced inventory | 442 segments, 2,327 regions, 4,927 uniquely consumed P3 instances |
| Local B dependency relations | 10,535; no cross-region dependency layer |
| P2/A and old segment-local dependencies | Unchanged by full-product / per-segment comparison |
| C structure and references | Exact parent/child roles, order, IDs, evaluation positions and loop domains verified |

The scan contains no real header/local evaluation instances; dedicated native
tests cover those cases, including zero-trip loops. This limits what the catalog
alone verifies and does not weaken the instance-ownership checks.

Remaining findings are listed by stage. Counts overlap across B categories.

| Stage | Remaining interpretation or binding gap | Cases | Records |
| --- | --- | ---: | ---: |
| B | Direction of conflicting participant-arm accesses (ArgMax/ArgMin) | 2 | 60 |
| B | Local protocol interpretation | 11 | 14 |
| B | Rendezvous participation | 1 | 1 |
| B | Uninterpreted operation effects | 5 | 9 |
| B | GDN explicit wait lacks locally matched submission/entry state | 1 | 1 |
| B | Uninterpreted explicit synchronization | 1 | 1 |
| C | Retained groups containing loops await backend binding | 16 | 27 |

The previous six cross-region-protocol cases no longer report that retired
obligation. NSA TopK, Mamba Chunk Scan and Mamba Decode have no B/C-local findings.
FFT and TopK Selector retain group-binding markers; GDN retains its local B wait
finding. This is a correction to stage responsibilities, not new support for
WS or a claim that Program emission has been implemented.

Both the driver audit and a separate read-only audit passed with findings.
They verified the exact original 21 failure cases, unchanged TileOps/TileSight
revisions, catalog and snapshot contents, cap16 configuration, immutable source
hashes and absence of Program/latency execution. All scan findings were recorded
without modifying the frozen product. Complete records are in `audit.json`,
`final-audit.json`, `scan-provenance.json`, `frozen-source-hashes.json`,
`native-tests.log`, example reports and `scan/coverage.{json,csv,md}`.
