# `whole-toy-4-ranks`: an example case of `find`

An **example case**: the size IO500's `find` was captured at, small enough to trace. It shows
that the abstract issues IO500's calls. It is not a job anyone runs as a benchmark
(`DESIGN_REVIEW.md` §3.66).

`params.json`: the counts of the writes before the find at that size, each reached before the
one-second stonewall. Its parameters hold at 4 ranks (`--replicas 4`), the count it was traced
at. Captures:

- `captures/2026-12-15/`: `trace.metrics.json`, `trace.capture.json`

## Characteristics

As the mechanism's (`../../README.md`), at 4 ranks on one host.

- Measured (`shape.json`): 40,335 ops.
  - 13 `access`, 8,023 `open`, 8,019 `close`, 8,064 `lseek` and `write`, 8,005 `unlink`, 90 `stat`,
    15 `fstat`, 12 `readdir`, 8 `fsync`, 11 `mkdir`, 11 `rmdir`; 322.20 MiB written.
- The find phase alone (a run's report, 2026-12-29): 126 of them, 73 of the `stat`s.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 4 ranks on one host.

**Evidence.** Its capture of 2026-12-15: IO500 81c4196 `--mode=extended` with pfind 2742734,
`mpirun -np 4`.

**Matches.** `compare --judge` gives `accepted` (`capture.toml`, held by
`builder/tests/test_trace.py`); the find phase's `stat`s and directory reads are the trace's.

**Reproducibility.** As the mechanism's: the same ops at any seed.

**Comparability.** Operation-level, by the fingerprint and `case.lock.json`'s workload id.

**Limits.** As the mechanism's.
