# `standard-toy`: an example case of `suite`

An **example case**: IO500's standard mode, every phase, at the size it was captured at, small enough to trace.
It shows that `suite` issues IO500's calls. It is not a job anyone runs as a benchmark
(`DESIGN_REVIEW.md` §3.66).

`params.json`: the counts of the capture's run, from `../../../kit/io500_counts.py`. Each write
reached its count before the one-second stonewall. Its parameters hold at 4 ranks
(`--replicas 4`), the count it was traced at. Captures:

- `captures/2026-12-16/`: `trace.metrics.json`, `trace.capture.json`

## Characteristics

As the mechanism's (`../../README.md`), at 4 ranks on one host.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 4 ranks on one host.

**Evidence.** Its capture of 2026-12-16: IO500 81c4196 `--mode` unset with IOR and mdtest e4e4578 and
pfind 2742734, `mpirun -np 4`.

**Matches.** `compare --judge` gives `accepted`, 36 rows within tolerance, 1 not judged, every distance 0.000
(`capture.toml`, held by `builder/tests/test_trace.py`). Of the abstract's 121,311 calls, the
ones that differ from the trace are the mechanism's README's: the timestamp file's, pfind's
second open of each start, and the data directory's `rmdir`.

**Reproducibility.** As the mechanism's: the same ops at any seed.

**Comparability.** Operation-level, by the fingerprint and `case.lock.json`'s workload id.

**Limits.** As the mechanism's.
