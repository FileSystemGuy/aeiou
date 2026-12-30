# `toy-4-ranks`: an example case of `ior_hard`

An **example case**: the size IO500's ior-hard was captured at, small enough to trace. It shows
that the abstract issues IO500's calls. It is not a job anyone runs as a benchmark
(`DESIGN_REVIEW.md` §3.66).

`params.json`: 1,000 segments a rank (`segmentCount 1000`, reached before the one-second
stonewall). Its parameters hold at 4 ranks (`--replicas 4`), the count it was traced at.
Captures:

- `captures/2026-12-14/`: `trace.metrics.json`, `trace.capture.json`

## Characteristics

As the mechanism's (`../../README.md`), at 4 ranks on one host.

- Measured (`shape.json`, seeds 1 to 3): 16,045 ops.
  - 8,000 `lseek`, 4,000 `write` and 4,000 `read` of 47,008 bytes.
  - 13 `stat`, 8 `open`, 8 `close`, 5 `unlink`, 4 `fsync`, 4 `rmdir`, 2 `mkdir`, 1 `access`.
- 188,032,000 bytes written and read, in one shared file of 4,000 blocks.
- Requests in the shape's 40 KiB bucket, 0.005 metadata ops per data op.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 4 ranks on one host.

**Evidence.** Its capture of 2026-12-14: IO500 81c4196 with IOR e4e4578, `mpirun -np 4`.

**Matches.** `compare --judge` gives `accepted`: 29 rows within tolerance, 0 outside, 3 not judged
(`capture.toml`, held by `builder/tests/test_trace.py`).

**Reproducibility.** As the mechanism's: the same 16,045 ops at any seed.

**Comparability.** Operation-level, by the fingerprint and `case.lock.json`'s workload id. At this
size a phase lasts well under IO500's stonewall.

**Limits.** As the mechanism's. On one host the read-back reads the rank's own blocks.
