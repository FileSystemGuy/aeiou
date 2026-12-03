# `sift1m-13-shards`: an example case of `diskann_build`

An **example case**: a configuration small enough to trace, chosen to show that the abstract
issues the application's calls; not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

`params.json` (diskann_build): Fitted to the 2026-10-02 trace of DiskANN build_disk_index (diskannpy 0.7.0): SIFT1M, degree 64, build list 100, 13 shards (build memory 0.25 GB), 20 threads.
Its compute is not fitted: PQ training 59 s and the partition 91 s as traced, and 20 s per
shard, an upper bound from the traced build's 407 s (`../../README.md`).

## Characteristics

At 1 replica (`shape.json`, seeds 1 to 3): one builder over a 488 MiB base of a million
128-dimension vectors: 1,293,972 ops, of which 825,205 are `lseek`s that move nothing, 176,041
reads, 292,414 writes (mostly 8 KiB), 130 `open` and `close`, 52 `unlink`; 11.0 GiB read (83 % of
it re-reads) and 3.2 GiB written, most of the shards' files read back.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at
these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side,
[`CATALOG.md`](../../../../CATALOG.md).

## Fidelity

As the mechanism's, plus:

**Kind.** Example, at 1 replica, the count it was traced at.

**Evidence.** The capture of 2026-10-02 (diskannpy 0.7.0), verdict `not-accepted` with every
outside row's reason recorded in `captures/2026-10-02/trace.tolerances.json`.

**Matches.** The data path within 0.1 % of the trace's (`builder/tests/test_trace.py`); on the
wire, NFS READs and WRITEs within about 1 % of DiskANN's, COMMITs and REMOVEs fewer (43 against
49, 52 against 61; `DESIGN_REVIEW.md` §3.50).

**Reproducibility.** No draws: the same ops at every seed (`stable`, nothing `moving`).

**Comparability.** Operation-level, under `sync`.

**Limits.** The compute values are the traced run's under `strace`, not fitted (above); a base of
488 MiB fits in a client's memory, so this case does not show the repeated reads on the wire.

Its parameters hold at 1 replica, the count it was traced at. Captures:

- `captures/2026-10-02/`: `trace.metrics.json`, `trace.tolerances.json`

The mechanism's README (`../../README.md`) has the commands that made them and what was read
off them.

```
aeiou dry-run ../../diskann_build.ast.json --replicas 1 --params-file params.json
```
