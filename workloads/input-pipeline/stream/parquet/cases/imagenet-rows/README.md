# `imagenet-rows`: a case of `parquet_stream`, untraced

Its kind is not settled. `params.json` holds the values `parquet_stream`'s defaults held until
2026-10-22, when the job's values and the model's on a GPU became required (`DESIGN_REVIEW.md`
§3.78 points 1 and 4). They are placeholders: not measured, and untraced. No run of the
application (pyarrow's ParquetFile under a tf.data-style interleave) stands behind them, and there is no capture. The case keeps the
mechanism in the catalog and gives its abstract a lock to run until a traced example case
replaces it (`PROJECT_BRIEF.md` §6 item 36).

## Characteristics

- 1,281,024 samples (ImageNet-1k's training count, 1,281,167, less the 143 that would leave a
  short last shard: `aeiou datagen` refuses a Parquet file that ends in a short row group,
  `PROJECT_BRIEF.md` §6 item 31, and until 2026-12-29 this case was such a corpus) of median 110
  KiB as rows, 1,024 to a shard: 1,251 shards of about 122 MiB, 149 GiB in one directory; batch 256, 4 shards
  interleaved each 1 ahead, 500 steps of 105 ms, no decode compute.
- 1,681 ops a GPU (`shape.json`, measured by dry run at 1 replica): 125 shards, each open, two
  fstats, a 64 KiB footer read, then about four `WILLNEED` fadvises and preads of 28 MiB (528 of
  each), close; 14.9 GiB read, nothing written. Read runs of 112 MiB; metadata 0.73 ops a data
  op; nothing re-read.

The whole abstract at these parameters, in prose: `DESCRIPTION.md`.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Unsettled, at 1 replica: placeholders, neither an example nor a use case.

**Evidence.** None of its own: no capture, no job. The reader's calls are the format class's,
read off an strace of pyarrow 25.0.1 on 2026-09-30 (`../../README.md`); the application is
untraced.

**Matches.** As the mechanism's: the shard files and the bytes a read takes are held to pyarrow
by `builder/tests/test_formats.py`; nothing is held to a run of the application.

**Reproducibility.** As the mechanism's; `shape.json` is `stable` across seeds 1, 2, and 3,
nothing `moving`.

**Comparability.** Operation-level, by the fingerprint and the lock's workload id.

**Limits.** The values are placeholders, never measured, and the application is untraced. It
waits for `PROJECT_BRIEF.md` §6 item 36: a kit (`pyarrow.parquet.ParquetFile` under a tf.data-
style interleave), a capture, and an example case fitted to it, which replaces this one.

## Running it

One GPU (`--replicas 1`). The mechanism's README (`../../README.md`) says what the abstract models.
