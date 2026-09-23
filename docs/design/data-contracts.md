# Data contracts

Shared formats are owned by `src/tilesight_for_tilelang/contracts/`. Model and
runtime components use these definitions rather than parallel copies. Pure
contract imports must not initialize a compiler, GPU, or model executor.

| Record area | Purpose |
|---|---|
| Analysis paths | Requested/selected path, attempts, and reasons |
| Source and input identity | Source content, parameters, target, specialization, explicit values |
| Semantics and workload | Operation identity, symbolic relations, counted work, provenance |
| Profile results | Status, graph/timing evidence, assumptions, execution context |
| Runtime manifests and observations | Collection target, measured facts, units, scope, identity |
| Model observation input | Eligible feedback and allocation to model demand |
| Reports | Shared tables, diagnoses, and presentation metadata |

## Identity and reproducibility

A name alone is not an identity. Source, configuration, input values, tool
versions, and measurement scope determine whether prediction and observation
can be compared or combined. Preserve original digests and schema versions.
Reading an older report does not authorize rewriting its identity for a new run.

Runtime source manifest v5 includes the explicit IR path in workload identity;
an observation for one path cannot be relabelled for the other. Version v4
remains valid for the original default-path request. The v4 request schema is
not silently expanded, and v4/v5 identities are not treated as interchangeable.

Serialization preserves supported frozen containers and explicit fields.
Producers and consumers share encoding and digest definitions rather than
duplicating field lists. Numeric values retain units and scope; kernel-wide
counters are not per-phase measurements.

## Workload accounting

`model/work/accounting.py` is the common accounting boundary. Spatial axes,
temporal iterations, and operation instances must not be counted twice.
Reported quantities and backend cost inputs derive from the same decisions.
Successful serialization or rendering does not prove semantic completeness.

## Manifests and validation

The test table is an input catalog. A source/runtime manifest is an identity
and association record. Historical experiment results are evidence, not new
executable manifests. See [manifest roles](../manifests/README.md).

Contract validation checks structure, identity consistency, finite values, and
encoding. Model validation checks interpretation and backend requirements.
Runtime adoption checks measurement eligibility. Report validation checks
consistent presentation. Passing one layer does not replace the others.
