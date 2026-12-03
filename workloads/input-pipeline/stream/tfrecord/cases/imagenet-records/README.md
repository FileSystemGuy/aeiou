# `imagenet-records`: a case of `tfrecord_stream`, untraced

Its kind is not settled. `params.json` holds the values `tfrecord_stream`'s defaults held until
2026-10-22, when the job's values and the model's on a GPU became required (`DESIGN_REVIEW.md`
§3.78 points 1 and 4). They are placeholders: not measured, and untraced. No run of the
application (tf.data's TFRecordDataset) stands behind them, and there is no capture. The case keeps the
mechanism in the catalog and gives its abstract a lock to run until a traced example case
replaces it (`PROJECT_BRIEF.md` §6 item 36).

## Characteristics

- 1,281,167 samples (ImageNet-1k's training count) of median 110 KiB as records, 1,024 to a
  shard: 1,252 shards of about 122 MiB, 149 GiB in one directory; batch 256, 4 shards
  interleaved each 1 ahead, 500 steps of 105 ms, no decode compute.
- 61,308 ops a GPU (`shape.json`, measured by dry run at 1 replica): 125 shards, each open,
  sequential reads of 256 KiB to EOF (61,058 in all), close; 14.9 GiB read, nothing written.
  Read runs of 112 MiB; metadata 0.004 ops a data op; nothing re-read.

The whole abstract at these parameters, in prose: `DESCRIPTION.md`.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Unsettled, at 1 replica: placeholders, neither an example nor a use case.

**Evidence.** None of its own: no capture, no job. Neither the application nor TensorFlow's
reader has been traced; the reader's protocol and 256 KiB buffer are from TensorFlow's source,
tagged `[verify]` (`../../README.md`).

**Matches.** As the mechanism's: the shard files' framing is checked by
`builder/tests/test_formats.py`; nothing is held to a run of the application or its library.

**Reproducibility.** As the mechanism's; `shape.json` is `stable` across seeds 1, 2, and 3,
nothing `moving`.

**Comparability.** Operation-level, by the fingerprint and the lock's workload id.

**Limits.** The values are placeholders, never measured, and the application is untraced. It
waits for `PROJECT_BRIEF.md` §6 item 36: a kit (`tf.data.TFRecordDataset` with interleave, which
needs TensorFlow), a capture, and an example case fitted to it, which replaces this one.

## Running it

One GPU (`--replicas 1`). The mechanism's README (`../../README.md`) says what the abstract models.
