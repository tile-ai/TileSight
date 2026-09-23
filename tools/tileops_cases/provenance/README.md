# Frozen case provenance

These five historical source audits are referenced by the immutable
`../cases.yaml` table. `index.json` maps each original documentation path to its
retained location, original commit, and exact raw SHA-256.

The files are provenance only, not new workload inputs or a second dispatch
registry. The case table has not been rewritten or rehashed. Its historical
paths remain valid identifiers even though the documents now live with the
test suite. Preserve these files byte-for-byte; `.gitattributes` prevents
platform line-ending conversion for the frozen payloads.
