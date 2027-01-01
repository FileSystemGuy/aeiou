# `jpeg-50m`: a case of `file_per_sample`, not measured

Its kind is not settled. `params.json` holds the values `file_per_sample`'s defaults held until
2026-10-22, when the job's values and the model's on a GPU became required (`DESIGN_REVIEW.md`
§3.78 points 1 and 4). They are placeholders, not measured: no job stands behind them, and there
is no capture. The abstract's calls were traced on the example case `imagefolder-jpeg`, a
3,200-file stand-in. This case keeps the old configuration in the catalog and gives it a lock
to run until a use case, a real job on an accelerator, replaces it.

## Characteristics

- 50,000,000 JPEGs of median 110 KiB (mean 122 KiB), 5.7 TiB in 38,462 directories of 1,300;
  batch 32, 8 workers each 2 batches ahead, 500 steps of 105 ms: 16,000 files read a GPU, far
  less than one epoch.
- 320,310 ops a GPU (`shape.json`, measured by dry run at 1 replica), most of them the walk:
  38,462 stats and 38,462 readdirs, and 54,462 opens, fstats, and closes in all; 32,000 reads
  and 32,000 lseeks for the samples; 1.9 GiB read, nothing written. Metadata 7.5 ops a data op;
  nothing re-read.

The whole abstract at these parameters, in prose: `DESCRIPTION.md`.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Unsettled, at 1 replica: placeholders, neither an example nor a use case.

**Evidence.** None of its own: no capture, no job. The calls are the mechanism's, traced
2026-10-01 on `imagefolder-jpeg`.

**Matches.** As the mechanism's per-file calls and walk; nothing here is checked against a run of
the application at this scale.

**Reproducibility.** As the mechanism's; `shape.json` is `stable` across seeds 1, 2, and 3,
nothing `moving`.

**Comparability.** Operation-level, by the fingerprint and the lock's workload id.

**Limits.** The values are placeholders, never measured; a walk of 38,462 directories in every
GPU at start is what the traced ImageFolder does, but not traced at that size. It waits for a
use case, a real job on an accelerator with its batch, step time, and corpus, to replace it.
**The Python version.** `hdr_read` is what Python 3.13 and before buffer, `st_blksize`; a loader on 3.14
or later takes `--param hdr_read=131072` where that is smaller (4096 on ext4, XFS, tmpfs): the
mechanism's README, Limits.

## Running it

One GPU (`--replicas 1`). The mechanism's README (`../../README.md`) says what the abstract models.
