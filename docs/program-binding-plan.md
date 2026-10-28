# Staged Program binding

Status: responsibility correction implemented and code-reviewed. Frozen native
validation passed 174 tests. GELU and Sum produce real Program/analyze results;
WS remains deferred. The historical default model route has not been replaced.

## Ownership and interfaces

| Owner | Input | Output | Responsibility |
| --- | --- | --- | --- |
| Structure and selection | Captured middle IR | Selected structure, operation/access inventory, issuer scopes | Source semantics and control context |
| Workload | Selected structure and local work facts | `BoundWorkload` / `SourceWork` | Single-invocation work expressions, logical element or physical thread domain |
| P1 | Selected structure | Execution structure and instance inputs | Transformations, representative coordinates and instance weights |
| Workload projection | Prepared source work and explicit P1 instance inputs | `InstanceWork` rows | Substitute coordinates, specialize physical participation, apply weight once |
| Operand projection | Structure-owned operands and P1 instance inputs | `InstanceOperands` rows | Detached access, dtype and cache projection facts |
| Launch projection | Captured launch facts | Plain `Launch` and unresolved fields | Detach constant launch expressions; no occupancy estimate |
| P2 / P3-A / P3-B / P3-C | Previous structural and dependency products | Composed regions and event constraints | Pipeline and program ordering |
| P3 finalization | Composition, projected work, projected operands, plain launch | `ProgramTable` | Join by stable instance identity; copy structure, dependencies and findings |
| Backend binding | `ProgramTable` and hardware configuration | Official Program and analysis result | Primitive/API mapping only |

`workload/binding.py::bind_source_work` executes before P1. Temporal Loop counts
are not folded into local work. Logical elements and physical threads are
alternative counting domains, never simultaneous multipliers. Collective work
already describes one collective invocation.

`workload/projection.py::project_instance_work` is called after P1 with explicit
`InstanceInput` records. It does not read P1 source contexts or traverse control
structure. Unknown coordinates and compressed representatives without actual
values remain unresolved. A multiplicity does not by itself resolve varying
per-iteration work.

`composition/program_table/finalize.py::finalize_program` does not evaluate work,
walk source operands, or call compiler expression APIs. The previous
`composition/program_table/work.py` has been retired. Workload and P1 share the
same source-operation identity helper; printed operation names are not keys.

## Closed handoff

Neutral quantity, operand and operation row contracts live in
`semantics/model_facts.py`; upstream modules do not import P3 contracts.
`ProgramTable` adds pipelines, regions, launch facts, unresolved requirements and
an evidence ledger. The table serializes without compiler objects and carries a
SHA-256 digest. Reports record the digest consumed by analysis.

Final quantities describe one target instance and already include applicable
counting domains and instance weight. Multiplicity remains in the table only
for provenance. The backend must not apply it again. Outer Loop repetitions
remain structural.

The table retains input bindings/issues, branch choices, P1 context findings,
P2 conservative relation reasons and decisions, B findings, C dispositions and
deferred regions. Assumptions are recorded separately from missing target fields.
Duplicate IDs, invalid references and multiply-owned operations are contract
errors, not source-semantic rejection rules.

## Target projection

`program_binding/operations.py` constructs official primitives from numeric rows.
`program_binding/regions.py` projects only detached region and dependency rows.
`program_binding/analysis.py` constructs the official Program and calls analyze.
None invokes legacy `translate`, `emit`, KernelBuilder, protocol supplementation
or an earlier parser.

The mapping is currently one instance to one official operation. Known register
value endpoints retain zero-cost event nodes with explicit treatment records;
unknown work is never silently replaced by a zero-cost node. Actor sequences and
automatic read/write fields remain empty so that P2/B event constraints remain
authoritative. Start/done event kinds and cross-round distances are preserved.
Single-execution segments use one-trip Loops; outer serial loops and sequences
retain their structure. Prologue and epilogue remain unset.

Cache descriptors retain physical shapes, stride and base-offset limitations.
Workload scaling never enlarges cache geometry. Unsupported weighted transfers,
conversion copies and unresolved projections retain specific target requirements.
The current copy engine choice follows the public default and is reported as an
assumption, not as device-instruction evidence.

Residency is explicitly fixed to one CTA per SM for this validation. Device
shared allocation is retained, but capacity/occupancy is not analyzed. Missing
shared allocation is not converted to a verified zero requirement.

## Explicit entry and reports

```sh
python examples/run.py gelu --mode model --model-route staged \
  --tilesight-source-root /path/to/TileSight --output-dir reports/staged
python examples/run.py sum --mode model --model-route staged \
  --tilesight-source-root /path/to/TileSight --output-dir reports/staged
```

This entry does not fall back to the historical emitter. It currently supports
model analysis only; joint/NCU routing is not silently accepted. Each report
separates source workload, instance projection, final table, unresolved fields
and backend failures. Successful analyses include the official Perfetto trace.
The public `--stop-after workload` report also exposes source-domain binding.

## Validation and remaining issues

Frozen run: `p3-workload-boundary-20261028-r1`, 2026-10-28. Four examples ran before
174 native regression tests, which passed in 18.78 seconds. Product source hashes
were unchanged during validation. A separate constant-versus-unbound launch
contract check also passed against the frozen code.

| Example | Outcome | Kernel latency at fixed residency 1 |
| --- | --- | --- |
| GELU | Complete; JSON, HTML, CSV and Perfetto | 477.762943 microseconds |
| Sum | Complete; JSON, HTML, CSV and Perfetto | 43.635394 microseconds |
| GEMM | WS deferred | Not emitted |
| GQA | WS and cross-region target requirements; unresolved launch binding | Not emitted |

GELU and Sum latency exactly matches the pre-correction staged implementation.
GELU binds 2048 logical elements per scalar operation and two 4096-byte tile
copies. Sum binds 8192 conversions per loop iteration and 16382 reduction
combines. Real P1-to-workload identity joins and detached table serialization are
tested. These checks validate the responsibility change; they are not a new
hardware accuracy or full-catalog coverage claim.

Remaining issues are attributed independently:

- **Workload/projection:** logical element work under partial participant domains
  remains unresolved in WS examples. Symbolic or compressed varying work is not
  made numeric solely by applying an instance weight.
- **Operand/cache projection:** noncompact views, loop-coordinate cache mappings
  and weighted copy cost/footprint mapping remain limited. These are not P3
  dependency failures.
- **Launch binding:** GQA retains `(seq_len_q + 127) // 128`; `seq_len_q=8192`
  is already provided, and P1 has a numeric grid. The launch projection currently
  does not consume that input binding. It reports the missing binding explicitly.
- **P3/target composition:** deferred WS regions and cross-region constraints are
  not yet emitted. GEMM has one deferred requirement; GQA has four deferred and
  five cross-region requirements, in addition to its launch-binding requirement.
- **Backend/integration:** capacity/occupancy, joint routing and broader primitive
  coverage remain outside this correction. The historical default is unchanged.

Further changes should address these owners separately. No additional semantic
fixes were made during the frozen validation.

## Statement-local expression cost correction

The subsequent legacy comparison identified duplicated GELU arithmetic costs.
Source-domain binding now normalizes pure expressions within one statement:
structurally identical expressions share one charged result, and a floating-point
multiply with one arithmetic user may contract into an FMA. This is an explicit
compiler cost assumption, not a measurement of emitted machine instructions.
Unknown calls, memory side effects, lazy guards and collective calls are excluded;
no reuse is inferred across statements or thread contexts.

The source inventory and dependency endpoints remain intact. Workload records
zero own work for reused/fused endpoints and names their source. P1 instance
projection resolves reuse within the same expansion/segment. Final table assembly
copies those resolved completion links (`done -> start`); it does not inspect IR
or derive expression costs. Register-value endpoints retain their existing input
dependencies. JSON workload records retain each normalization decision.

Same-condition comparison on H200_SXM, microbenchmark profile, residency 1, and
TileSight `75428c41b7a1127497151a3db4316a1223d342cf`:

| Example | Legacy | Staged before correction | Staged after correction |
| --- | ---: | ---: | ---: |
| GELU | 126.700298 us | 477.762943 us | 126.703204 us |
| Sum | 38.555407 us | 43.635394 us | 43.635394 us |

GELU add/multiply/FMA/min/max counts now agree with the legacy route. Conversion
counts also agree in total; the staged route retains the final BF16 conversion
dtype rather than grouping both conversions under FP32. Global traffic, CTA count
and wave count are unchanged. The remaining latency difference is 0.0023%; this
comparison does not establish hardware accuracy. Sum's pre-existing copy and
reduction modeling differences are unchanged.

The four examples were rerun (GEMM/GQA retain the existing WS requirements), and
43 targeted native tests passed. Independent code review passed after checking
index purity, guarded expressions, reuse completion links and zero-cost endpoints.
Results and generated report bundles are under
`gelu-expression-cost-20261028-dev` on the development server. No full-catalog or
new NCU run was performed for this correction.

## Launch and cache binding follow-up

This change extends existing projections; it introduces no new pass or alternate
analysis route. Launch binding substitutes declared integer inputs into captured
device launch expressions. Operand projection uses the captured expression
context and P1 instance bindings, while retaining launch and unexpanded loop axes
as cache coordinates. Final composition only joins source loop references to
region identities; backend binding assigns the corresponding public Loop IDs.

The current Program API accepts axis projections, not arbitrary affine element
maps. Exact disjoint affine tile identities, constant offsets and positive strides
are normalized into view identities. Equivalent normalized views share an identity;
different views are isolated and their possible cross-view reuse is explicitly
unmodeled. Strided views retain logical touched-byte allocation; cache-line waste
due to alignment and gaps is not modeled by this tile-level representation.
Positive strides alone are insufficient: the complete view layout must have a
provably injective physical address mapping. Overlapping layouts fall back to
explicit byte traffic. Loop references are resolved per enclosing region, and
different loop scopes have isolated cache identities, including split pipelines.
Potential reuse across these scopes is not modeled.

Workload bytes and footprint geometry remain separate. Weighted global copies use
the already-weighted workload bytes without inflating tile shape or element size.
When no faithful public cache projection exists, including compressed repetitions,
the binding uses the official missing-traffic miss assumption and records its
scope. Original view geometry and the mapping limitation remain in the report.
Bytes-only accesses do not enter the backend cache history. Their interference
with other accesses is therefore unmodeled; this is not a whole-kernel upper bound.
Unknown work quantities are not replaced by zero. Unweighted representable accesses
continue to use normal TileAccess/cache analysis. Non-global weighted movement
uses the weighted byte quantity directly.

Validation covers symbolic launch inputs, partial and strided views, loop-axis
identity through detached serialization, weighted traffic versus unchanged storage
geometry, and the four examples. Existing WS requirements remain separate.

Validated in `access-launch-binding-20261028-r1`: 53 native tests passed in
33.66 seconds after the four examples, with 391 source/test/example hashes
unchanged. GELU remains 126.703204 us and Sum remains 43.635394 us. Both generated
JSON, HTML, CSV and Perfetto output. GQA launch binding now gives `(64, 16, 1)`;
the missing-launch requirement is removed. Its Q/O shifted views and GEMM's
loop-coordinate access descriptions have cache projections. GQA K/V's `by // 4`
reuse remains outside the public axis-projection representation; its explicit
byte-traffic fallback is separately tested, while WS prevents full GQA emission.
GEMM/GQA remain pending for the previously recorded WS/composition requirements.
This validation does not claim their end-to-end latency is complete.
