# `toy-4-ranks`: an example case of `ior_easy`

An **example case**: the size IO500's ior-easy was captured at, small enough to trace. It shows
that the abstract issues IO500's calls. It is not a job anyone runs as a benchmark
(`DESIGN_REVIEW.md` §3.66).

`params.json`: 16 transfers of 2 MiB a rank, IOR's `blockSize 32m` at `transferSize 2m`. The
one-second stonewall was not reached, so the count is the configured one. Its parameters hold at
4 ranks (`--replicas 4`), the count it was traced at. Captures:

- `captures/2026-12-14/`: `trace.metrics.json`, `trace.capture.json`

## Characteristics

As the mechanism's (`../../README.md`), at 4 ranks on one host, where each rank reads back its own
file.

- Measured (`shape.json`, seeds 1 to 3): 307 ops.
  - 128 `lseek`, 64 `write`, and 64 `read` of 2 MiB.
  - 16 `stat`, 8 `open`, 8 `close`, 5 `unlink`, 4 `fsync`, 4 `access`, 4 `rmdir`, 2 `mkdir`.
- 128 MiB written and 128 MiB read.
- Runs of 32 MiB, 0.37 metadata ops per data op, every byte read one this rank's instance wrote.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 4 ranks on one host.

**Evidence.** Its capture of 2026-12-14: IO500 81c4196 with IOR e4e4578, `mpirun -np 4`, the
mechanism's README says how it was taken.

**Matches.** `compare --judge` gives `accepted`: 29 rows within tolerance, 0 outside
(`capture.toml`, held by `builder/tests/test_trace.py`).

**Reproducibility.** As the mechanism's: no draws, the same 307 ops at any seed (`stable`,
nothing `moving`).

**Comparability.** Operation-level, by the fingerprint and `case.lock.json`'s workload id. At this
size a phase lasts well under IO500's stonewall, so a result here says nothing of a valid IO500
run.

**Limits.** As the mechanism's. On one host the read-back reads the rank's own file, so the
shift across hosts is not exercised.
