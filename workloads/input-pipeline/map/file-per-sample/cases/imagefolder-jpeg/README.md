# `imagefolder-jpeg`: an example case of `file_per_sample`

An **example case**: a configuration small enough to trace, chosen to show that the abstract
issues the application's calls; not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

`params.json` (file_per_sample): Fitted to the 2026-10-01 trace of DataLoader + ImageFolder: 3200 JPEGs, batch 16, 2 workers, 2 epochs; sample_median is the corpus kit/mkcorpus.py writes. step_time is the abstract's default until 2026-10-22, 105 ms, not fitted to the trace.

## Characteristics

- 3,200 JPEGs of median 110 KiB (mean 120 KiB), 376 MiB in 3 directories; batch 16, 2 workers
  each 2 batches ahead, 400 steps: two epochs at one GPU.
- 51,215 ops (`shape.json`, measured by dry run): 12,800 reads (one of 1 MiB that takes the
  whole file and one at EOF per sample), 12,800 lseeks, 6,403 opens, fstats, and closes, 6,400
  ioctls, 3 stats and 3 readdirs for the walk; 752 MiB read, nothing written. Metadata 1.5 ops a
  data op; half the bytes read are re-reads, the second epoch.

The whole abstract at these parameters, in prose: `DESCRIPTION.md`.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 1 replica (one GPU).

**Evidence.** As the mechanism's: the 2026-10-01 capture of `kit/train.py` on loopback NFS
(Python 3.12.3, torch 2.14.1+cpu, torchvision 0.29.1+cpu, Pillow 12.3.0), its metrics in
`captures/2026-10-01/`, the raw trace not retained; `aeiou-trace compare --judge`: `accepted`
(`capture.toml`).

**Matches.** The capture's counts are the dry run's but for the glob of the dataset root (one
more open, fstat, readdir, and close: 6,404 opens against 6,403); the reads and lseeks equal
(12,800 each); `builder/tests/test_trace.py` holds this and every distribution within 0.06.

**Reproducibility.** As the mechanism's; `shape.json` is `stable` across seeds 1, 2, and 3,
nothing `moving`.

**Comparability.** Operation-level.

**Limits.** As the mechanism's; `step_time` (105 ms) is not fitted to the trace, whose compute is
the stand-in's. A configuration to show the calls, not a benchmark.
**The Python version.** `hdr_read` is what Python 3.13 and before buffer, `st_blksize`; a loader on 3.14
or later takes `--param hdr_read=131072` where that is smaller (4096 on ext4, XFS, tmpfs): the
mechanism's README, Limits.

## Captures

Its parameters hold at 1 replica (one GPU), the count it was traced at. Captures:

- `captures/2026-10-01/`: `trace.metrics.json`

The mechanism's README (`../../README.md`) has the commands that made them and what was read
off them.

```
aeiou dry-run ../../file_per_sample.ast.json --replicas 1 --params-file params.json
```
