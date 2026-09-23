# Validation and development tools

Use [the fixed TileOps case suite](tileops_cases/README.md) for reproducible
operator/kernel/configuration selection, model analysis, NCU, and CUPTI runs.
The suite calls the same public product entries as the four examples.

`tools/` is repository tooling, not part of the installed product wheel.
Run modules from the repository root. Each tool's `--help` documents its exact
arguments; do not assume an older scan script uses the current case contract.

Historical scan, capture, and comparison utilities are retained for reproduction
where still tested. Their frozen inputs live under `tools/data/` rather than in
public design documentation. Historical records retain their own versions and
measurement conditions; they are not evidence of a new release run.

No tool should execute a full GPU scan implicitly during a documentation check.
Use explicit case selection, fresh output directories, and recorded device
conditions. Successful-case support listings do not replace complete internal
result ledgers.
