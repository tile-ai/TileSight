# Runtime observations and joint analysis

NCU produces independent reports and supplies eligible facts to a selected
model path. It does not provide an observed tile-by-tile execution timeline.

| Observation | Candidate model use | Boundary |
|---|---|---|
| Launch/resource limits | Execution conditions and CTA residency | Theoretical capacity differs from average achieved occupancy |
| Cache hit/request counts | Corresponding hierarchy demand | Preserve raw values, units, direction, and counting scope |
| Memory traffic | Modeled service demand | Aggregate-to-phase allocations remain inferred |
| Compatible operation counters | Compare/refine corresponding work | Hardware counters are not automatically semantic operation counts |
| Kernel duration | Compare prediction with measurement | Never reverse-fit Phase cost |
| Local-memory/spill indications | Independent diagnosis | Unattributed work is not inserted into arbitrary Phases |

Actual adoption follows supported metric contracts. A candidate in this table
does not mean every NCU metric is consumed. Reports distinguish adopted,
rejected, and report-only observations.

## Granularity

A compatible kernel aggregate can be allocated by baseline phase demand in the
same counting scope. The rule and resulting quantities are recorded. This is
not a measured phase counter. Unattributable spill and unsupported effects
remain explicitly outside the current model scope.

## Identity

Preparation records source identity. The driver records actual compiled target,
inputs, compiler settings, and device. Joint analysis verifies those records.
Neither kernel name matching nor copying a requested digest proves identity.
Older observations missing required identity may be reported independently;
they are not silently upgraded for feedback.

## Path preservation

An explicit `middle-ir` run recomputes the middle model; `high-ir` recomputes the
high model. Collection and reports are shared, but workload, dependencies, and
structure remain those of the selected path. Output includes the baseline,
observation, adoption decisions, and new prediction. Unsupported feedback is
reported rather than fabricated.

See [runtime instructions](../../runtime/README.md) and
[validation](../validation/current.md).
