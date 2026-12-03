# `npy-8mib`: an example case of `npy_per_sample`

An **example case**: a configuration small enough to trace, chosen to show that the abstract
issues the application's calls; not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

`params.json` (npy_per_sample): Fitted to the 2026-10-01 trace of np.load(...)["x"] through a DataLoader: 256 .npz files of about 8 MiB, batch 4, 2 workers, 2 epochs. step_time is the abstract's default until 2026-10-22, 323 ms, not fitted to the trace.

## Characteristics

- 256 archives of mean 8 MiB (standard deviation 256 KiB), 2.0 GiB in one directory; batch 4,
  2 workers each 2 batches ahead, 128 steps: two epochs at one GPU, enough files for the reuse
  distance to mean something.
- 30,698 ops (`shape.json`, measured by dry run): 6,398 reads of 1 MiB, 22,248 lseeks, 513 opens, fstats,
  and closes, 512 ioctls, 1 readdir; 4.5 GiB read, nothing written. Read runs of 7 MiB; 56% of
  the bytes read are re-reads, the second epoch.

The whole abstract at these parameters, in prose: `DESCRIPTION.md`.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 1 replica (one GPU).

**Evidence.** As the mechanism's: the 2026-10-01 capture of `kit/train.py` on loopback NFS
(Python 3.12.3, NumPy 2.5.2, torch 2.14.1+cpu), its metrics in `captures/2026-10-01/`, the raw
trace not retained; `aeiou-trace compare --judge`: `accepted` (`capture.toml`).

**Matches.** The per-file call sequence; the capture's counts: 6,420 reads and 22,194 lseeks against the dry run's 6,398 and 22,248 (under 0.4%), one extra open, fstat, close, and readdir for the glob's root listing. `builder/tests/test_trace.py` holds each
count within 1%, each histogram within 0.01, and the reuse distance within 0.07.

**Reproducibility.** As the mechanism's; `shape.json` is `stable` across seeds 1, 2, and 3, nothing
`moving`.

**Comparability.** Operation-level.

**Limits.** As the mechanism's; `step_time` (323 ms) is not fitted to the trace, whose compute
is the stand-in's. A configuration to show the calls, not a benchmark.

## Captures

Its parameters hold at 1 replica (one GPU), the count it was traced at. Captures:

- `captures/2026-10-01/`: `trace.metrics.json`

The mechanism's README (`../../README.md`) has the commands that made them and what was read
off them.

```
aeiou dry-run ../../npy_per_sample.ast.json --replicas 1 --params-file params.json
```
