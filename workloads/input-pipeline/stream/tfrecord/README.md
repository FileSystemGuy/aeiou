# `tfrecord_stream`: Streaming training over TFRecord shards

`tf.data` lists the shards, shuffles the list, and interleaves `cycle` shards at a time, each read front to back by `TFRecordDataset` in positioned reads of its buffer size to the end of the file; records are batched from the interleaved stream, and the shuffle buffer is memory. A loader worker's unit of work is a shard. `../parquet` is the same shape over Parquet. The script `tfrecord_stream.py` says what it models and what it cuts; `GRAMMAR_OPTIONS.md` §6.5 and `PROJECT_BRIEF.md` §6 item 15 say why
this shape is here.

Not traced yet. Its job's values and the model's on a GPU are required (`DESIGN_REVIEW.md`
§3.78); its one case, `cases/imagenet-records`, is of kind `unsettled` and holds the placeholders its
defaults held until 2026-10-22, never measured (`PROJECT_BRIEF.md` §6 item 36 traces it). Its
corpus is a container dataset that `aeiou datagen` writes, built with the cargo feature
`formats` as the release is:

```
aeiou datagen --case imagenet-records --root /mnt/sut/aeiou [--param samples=N]
aeiou run --case imagenet-records --root /mnt/sut/aeiou --replicas 1 [--param k=v]…
```

## Characteristics

- **Files.** Shards `train/shard-{id:05}.tfrecord` of `samples_per_file` records back to back,
  each record 16 bytes of framing (length, its masked CRC32C, the data's masked CRC32C) around
  the sample; sample sizes lognormal(median `sample_median`, sigma 0.45). In
  `imagenet-records`, 1,252 shards of about 122 MiB, 149 GiB. Read-only; nothing is written.
- **Calls per shard.** open, positioned reads of `xfer` (256 KiB) from offset 0 to the short
  read at EOF, close: nothing else, no fstat, no footer, no seek.
- **Pattern.** Shard ids in a keyed shuffle without replacement per epoch (stream access: the
  unit of work is a shard), split by global GPU id; each shard read front to back. No directory
  walk. Metadata 0.004 ops a data op in `imagenet-records`.
- **Concurrency.** `cycle` shards streamed at once per GPU (tf.data's interleave), `prefetch`
  shards finished ahead per slot; the training loop takes a shard at the step whose batch holds
  its first sample, computes `step_time`, and meets every GPU at a barrier.
- **Reuse.** None within an epoch; the shuffle buffer is memory.
- **Scaled by** `samples` (the submission's), `samples_per_file`, `batch`, `steps`, `cycle`, and
  the replicas.

Generated: its category's README, [`input-pipeline/stream`](../README.md), and every case side by side, [`CATALOG.md`](../../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** One case, `imagenet-records`, of kind `unsettled`, at 1 replica. No example or use
case.

**Evidence.** No capture of anything: neither the application (`tf.data.TFRecordDataset` with
interleave) nor the reader library has been traced, TensorFlow not being installed
(`PROJECT_BRIEF.md` §6 item 36). The reader's protocol and its 256 KiB buffer are read from
TensorFlow's source (`tensorflow/core/lib/io/record_reader.cc`, `PosixRandomAccessFile::Read`)
and tagged `[verify]` in `builder/aeiou/formats.py` and in the parameter `xfer`. The framing is
the record format as the format class writes it. The shape of the input pipeline is from
`GRAMMAR_OPTIONS.md` §6.5, not a trace.

**Matches.** The files: `builder/tests/test_formats.py`
(`test_datagen_tfrecord_round_trip`) parses the shards `aeiou datagen` writes with its own
reader, checking every length, masked CRC32C, and sample size; TensorFlow never reads them. No call of the application or its library is held to a capture.
`runner/aeiou/tests/golden.rs` records the abstract's hash and fingerprint at a small
configuration, a regression check, not a match.

**Reproducibility.** The op multiset, and with it the fingerprint, is a function of the
abstract, its parameters, the seed, and the replicas, on every host count and backend: the
Feistel shuffle is split by global GPU id, never by host. `imagenet-records`'s `shape.json` is
`stable` across seeds 1, 2, and 3, nothing `moving`.

**Comparability.** Operation-level: every system under test is given the same ops, compared by
the fingerprint and the lock's workload id.

**Limits.** Of the five input-pipeline mechanisms the least evidenced: the reads are from source,
unverified, and the case's values are placeholders, never measured. Decode is one `compute` a
shard (`decode`, 0 in the case); the first shard of each worker is read whole before the first
step. The lognormal's sigma 0.45 is a literal in the contract (`PROJECT_BRIEF.md` §6 item 37).
Compressed TFRecord (GZIP, ZLIB) is not modelled. It waits for item 36: a kit with TensorFlow, a
capture, and an example case fitted to it that replaces `imagenet-records`.
