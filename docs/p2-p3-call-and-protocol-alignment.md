# P2 and P3-B execution semantics alignment

## Scope and review decisions

This change implements five reviewed findings without changing P1 ownership,
P3-A reduction, P3-C assembly, or the P3 loop-completion boundary assumption.
P2 and B retain independent interpreters and protocol solvers.

1. P2 records completion of a captured condition before its controlled operations.
   Expression roots are identified within their original statement, never by a
   shared expression path across unrelated statements. Unrelated siblings are not
   controlled by that condition.
2. P2 diagnoses conflicting accesses owned by different concurrent participant
   arms. It does not invent sibling ordering or mistake fragments of inherited
   writes for new branch effects. Read/read, empty and disjoint regions are excluded.
3. Direct `tl.shfl_sync` uses CUDA's selector-modulo-width rule. Candidate residues
   are bounded by width; mask, source-lane and width checks remain. Other shuffle
   variants are unchanged.
4. Both interpreters consume register-control calls explicitly. Allocation and
   deallocation are recorded with parameters and participants; register-pool wait
   and synchronization cost remain explicitly unmodeled. Only the compiler's
   `no_set_max_nreg` directive is a no-op. No shared-memory barrier or inferred
   cross-role register-pool edge is introduced.
5. Protocol events retain branch provenance. Common-prefix events are deduplicated
   by instance identity; different branch instances remain distinct. Sibling arms
   do not acquire order from depth-first inventory positions. A protocol stream
   with conflicting arm membership remains unresolved. Same-round release and
   P2 cross-round pairing both respect this rule.

An exact participant domain alone does not establish stream independence:
`cp.async` queues must be disjoint. Named barriers retain their physical CTA-local
barrier ID; branch/domain identity never creates a separate hardware barrier.
A precise TopK subdomain barrier plus an unrelated empty sibling is supported.

## Deferred WS finding

`attention-decode-nosplit-rope-f16-k8192` is excluded from the five fixes. Its WS
subtree is already deferred (83 instances); B visits 19 prefix instances. Automatic
`ProducerConsumerWarpSpecialized` expands the CTA from 128 to 256 threads while a
prefix named barrier retains count 128. Middle IR and final device IR agree.
This is tracked with WS integration; no count coercion or new approximation is
introduced here.

## Validation

Each fix has positive and counterexample tests for both consumers where applicable.
Protocol tests cover common prefixes, sibling queues, overlapping domains, same-ID
barriers, and same-/cross-round release. Independent code review precedes frozen
validation: GEMM, GQA, GELU, Sum; Abs; related native tests; the fixed 273-case scan.
The scan compares stage availability and reports findings without scan-time fixes.
These checks validate pass reports, not new Program emission or end-to-end latency.

## Review outcome

The plan and implementation received independent review. Expression grouping was
corrected to include structural occurrence as well as source and expanded-loop
bindings, preventing replicated statement operands from overwriting one another.
Protocol review additionally verified common-prefix deduplication and independent
disjoint-thread queues. Direct shuffle records label interval-derived residues as
conservative candidates. Invalid register-control arguments retain an unknown action.

The baseline B findings comprise five affected cases and six diagnostic endpoints:
one register-control case, two direct-shuffle cases, two protocol endpoints in the
single `topk-selector` case, and the deferred WS-prefix barrier case. NSA TopK was
already locally complete and is checked for regression, not counted as a fix.

## Frozen validation results

Validation used TileOPs `ec7637d9bc886aceb861a4c99782ac9b42c614cf` and
TileSight `75428c41b7a1127497151a3db4316a1223d342cf`, with the unchanged
273-case catalog and `cap16` policy. Artifacts are retained at
`/data/home/ang.gao/development/p2-b-alignment-20261028-r1`.

| Check | Result |
| --- | --- |
| GEMM, GQA, GELU, Sum | Pass reports generated; no local B diagnostics |
| Abs | Passed; 12.74 seconds |
| Related native regression tests | 737 passed; 88.06 seconds |
| Fixed catalog | 252 B reports; original 15 capture and 6 build failures retained |
| Catalog scan | 842.00 seconds; no new stage failures |
| B local diagnostics | Six baseline records reduced to the one deferred WS-prefix barrier record |
| B inventory | 315 chains, 268 loop boundaries, 4,927 operations, 13,017 event edges |
| P2 | Relation counts changed in 22 cases; no new unresolved diagnostics |

The scan left the product source unchanged. GQA register control remains explicitly
recognized but unmodeled for register wait/synchronization cost. WS regions remain
deferred; these results do not claim completed WS integration or new latency output.

Independent final artifact review passed on 256 reports (252 catalog cases and
four main examples). It confirmed unchanged P1/A core products, operation and
boundary ownership, event references, report/CSV consistency, the exact baseline
failure set, targeted fixes, retained WS finding, and source hashes. Full results
are recorded in `final-alignment-audit.json` beside the frozen scan artifacts.
