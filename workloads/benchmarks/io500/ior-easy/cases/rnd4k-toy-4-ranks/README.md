# `rnd4k-toy-4-ranks`: an example case of `ior_easy_rnd4k`

An **example case**: the size IO500's ior-easy-write and ior-rnd4K-easy-read were captured at,
small enough to trace. It shows that the abstract issues IO500's calls, its 4 KiB reads at IOR's
own offsets. It is not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

`params.json`: 16 transfers of 2 MiB a rank (IOR's `blockSize 32m` at `transferSize 2m`, the
one-second stonewall not reached), then 6,191 reads of 4 KiB a rank, the largest count any rank
reached in the read's one-second stonewall (`stonewalling pairs accessed min: 3125 max: 6191`),
every rank going on to it. Its parameters hold at 4 ranks (`--replicas 4`), the count it was
traced at. Captures:

- `captures/2026-12-15/`: `trace.metrics.json`, `trace.capture.json`

## Characteristics

As the mechanism's (`../../README.md`), at 4 ranks on one host, where each rank reads its own
file (`(id + 2 × 4) mod 4`).

- 49,711 ops: 24,828 `lseek`, 24,764 `read` of 4 KiB, 64 `write` of 2 MiB, 20 `stat`, 8 `open`,
  8 `close`, 5 `unlink`, 4 `fsync`, 4 `access`, 4 `rmdir`, 2 `mkdir`.
- 128 MiB written, 96.7 MiB read: 6,191 of a file's 8,192 blocks, each once, in IOR's LFSR order.
- Every read a run of its own, every byte read one this rank's instance wrote.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 4 ranks on one host.

**Evidence.** Its capture of 2026-12-15: IO500 81c4196 with IOR e4e4578, `mpirun -np 4`, the
two phases alone with a one-second stonewall; the mechanism's README says how it was taken.

**Matches.**
- `compare --judge` gives `accepted`: 30 rows within tolerance, 0 outside, every distance 0, the
  read-after-write reuse distances among them (`capture.toml`, held by
  `builder/tests/test_trace.py`).
- The trace's counts are the abstract's, call for call, but one `rmdir` (the data directory's
  own, a limit of the mechanism's).
- Every rank's 6,191 read offsets, taken from the trace's `lseek`s, are one by one the values of
  IOR's `u_lfsr_range` at n 8192 and seed rank + 1, and so `permute`'s (by hand, 2026-12-15; the
  generator itself is held to IOR's own code by `runner/aeiou/tests/permute/`).

**Reproducibility.** No draws: the same ops at any seed (`stable`, nothing `moving`); the offsets
are IOR's whatever the run's seed.

**Comparability.** Operation-level, by the fingerprint and `case.lock.json`'s workload id. At this
size a phase lasts well under IO500's stonewall, so a result here says nothing of a valid IO500
run.

**Limits.** As the mechanism's. On one host the read is of the rank's own file, so the shift of
two hosts is not exercised.
