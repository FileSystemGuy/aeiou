# `toy-4-ranks`: an example case of `mdtest_easy`

An **example case**: the size IO500's mdtest-easy was captured at, small enough to trace. It shows
that the abstract issues IO500's calls. It is not a job anyone runs as a benchmark
(`DESIGN_REVIEW.md` §3.66).

`params.json`: 1,000 items a rank (`n 1000`, reached before the one-second stonewall). Its
parameters hold at 4 ranks (`--replicas 4`), the count it was traced at. Captures:

- `captures/2026-12-14/`: `trace.metrics.json`, `trace.capture.json`

## Characteristics

As the mechanism's (`../../README.md`), at 4 ranks on one host.

- Measured (`shape.json`, seeds 1 to 3): 16,031 ops.
  - 4,000 `open` and 4,000 `close` (the creates).
  - 4,004 `stat` and 4,005 `unlink`.
  - 8 `mkdir`, 9 `rmdir`, and 5 `access`.
- No bytes.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 4 ranks on one host.

**Evidence.** Its capture of 2026-12-14: IO500 81c4196 with mdtest e4e4578, `mpirun -np 4`.

**Matches.** `compare --judge` gives `accepted`: 9 rows within tolerance, 0 outside, 6 not judged
(`capture.toml`, held by `builder/tests/test_trace.py`).

**Reproducibility.** As the mechanism's: the same 16,031 ops at any seed.

**Comparability.** Operation-level, by the fingerprint and `case.lock.json`'s workload id. At this
size a phase lasts well under IO500's stonewall.

**Limits.** As the mechanism's. At 4 ranks the delete's tree, r + 4, is the rank's own.
