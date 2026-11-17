# ADR 0007 — Versioned results schema; the README results are generated

Status: accepted (Phase 1)

## Context

The value of this repository is that its performance claims can be checked. A number typed
into a README by hand cannot be checked: nobody can tell which run, which commit, or which
machine state produced it, and it goes stale the moment the code changes.

## Decision

1. `vidpipe bench` writes one JSON file per invocation into `results/`, validated by the
   pydantic models in `vidpipe.bench.schema`. The file records the schema version, creation
   time, git commit (with a `-dirty` suffix if the tree had uncommitted changes), the exact
   command, the environment, and one entry per run.
2. The schema has an integer version. `read_results` refuses any version it does not know.
   A change that removes or renames a field, or changes its meaning or unit, bumps the version.
   Adding an optional field does not.
3. Unknown fields are rejected (`extra="forbid"`), so a typo in a writer fails loudly.
4. A value that was not measured is `null`, never `0`.
5. The README results section sits between `<!-- RESULTS:BEGIN -->` and `<!-- RESULTS:END -->`
   and is rewritten only by `vidpipe report`. Documentation that quotes a number names the
   results file and field it came from.

## Alternatives considered

- **CSV.** Easy to diff, but flat: it cannot carry the nested per-stage times and environment
  block without inventing a naming convention.
- **A database or experiment tracker.** Needs a service or an account; forbidden here and
  unnecessary at this scale.
- **Schema-less JSON.** Works until the second version of the harness, when old and new files
  silently mean different things.

## Consequences

- Results files are small and are committed; they are the evidence.
- Anyone can regenerate the README tables from the committed files without a GPU.
- The schema in the plan lists `"schema": 1` as the key; the Python attribute is
  `schema_version` with a serialisation alias, because `schema` shadows a pydantic method.
