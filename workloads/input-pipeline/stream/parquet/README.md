# `parquet_stream`: Streaming training over Parquet shards

The `tf.data` shape of `../tfrecord` over Parquet read by `pyarrow.parquet.ParquetFile`: per shard, the footer read, then `WILLNEED` and one `pread` per coalesced run of row groups (full projection; the format class's `read_all(columns=[…])` is the projected variant). The script `parquet_stream.py` says what it models and what it cuts; `GRAMMAR_OPTIONS.md` §6.5 and `PROJECT_BRIEF.md` §6 item 15 say why
this shape is here.

Not traced yet. Its job's values and the model's on a GPU are required (`DESIGN_REVIEW.md`
§3.78); its one case, `cases/imagenet-rows`, is of kind `unsettled` and holds the placeholders its
defaults held until 2026-10-22, never measured (`PROJECT_BRIEF.md` §6 item 36 traces it). Its
corpus is a container dataset that `aeiou datagen` writes, built with the cargo feature
`formats` as the release is:

```
aeiou datagen --case imagenet-rows --root /mnt/sut/aeiou [--param samples=N]
aeiou run --case imagenet-rows --root /mnt/sut/aeiou --replicas 1 [--param k=v]…
```

An `N` that leaves a short row group at the end of the last shard is refused before anything is
written (`PROJECT_BRIEF.md` §6 item 31): give a multiple of `samples_per_file`, itself a multiple
of the 64 rows of a group.

## Characteristics

- **Files.** Shards `train/shard-{id:05}.parquet` of `samples_per_file` rows, two columns (the
  sample as `binary`, a label as `int64`), row groups of 64 rows, each column chunk one PLAIN
  uncompressed page; sample sizes lognormal(median `sample_median`, sigma 0.45). In
  `imagenet-rows`, 1,251 shards of about 122 MiB, 149 GiB. Read-only; nothing is written.
- **Calls per shard.** open, two fstats, a 64 KiB read of the footer at EOF − 64 KiB, then per
  coalesced range of adjacent row groups (at most 32 MiB) a `posix_fadvise(WILLNEED)` and one
  `pread`; close. Large sequential reads: in `imagenet-rows` about four of 28 MiB a shard after
  the footer read, the whole shard read.
- **Pattern.** Shard ids in a keyed shuffle without replacement per epoch (stream access: the
  unit of work is a shard), split by global GPU id; each shard footer first, then front to back.
  No directory walk. Metadata 0.73 ops a data op in `imagenet-rows` (opens, fstats, fadvises,
  closes against few large reads).
- **Concurrency.** `cycle` shards streamed at once per GPU (tf.data's interleave), `prefetch`
  shards finished ahead per slot; the training loop takes a shard at the step whose batch holds
  its first sample, computes `step_time`, and meets every GPU at a barrier.
- **Reuse.** None within an epoch; the shuffle buffer is memory.
- **Scaled by** `samples` (the submission's), `samples_per_file`, `batch`, `steps`, `cycle`, and
  the replicas.

Generated: its category's README, [`input-pipeline/stream`](../README.md), and every case side by side, [`CATALOG.md`](../../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** One case, `imagenet-rows`, of kind `unsettled`, at 1 replica. No example or use case.

**Evidence.** No capture of the application (`ParquetFile` under a tf.data-style interleave):
not traced yet (`PROJECT_BRIEF.md` §6 item 36). The reader's calls are the format class's
(`builder/aeiou/formats.py`, `Parquet`), read off an `strace` of pyarrow itself on the loopback
NFS mount on 2026-09-30 (pyarrow 25.0.1, `pre_buffer` on, the default); the page-header and
footer constants are probed at build time from the installed pyarrow, and the AST records its
version. That trace's metrics are not committed, and no `capture.toml` judges it. The shape of
the input pipeline (interleave, shard as unit of work) is from `GRAMMAR_OPTIONS.md` §6.5, not a
trace.

**Matches.** The files and the bytes: `builder/tests/test_formats.py` reads the shards
`aeiou datagen` writes back with pyarrow (rows, columns, sizes, the footer padded to its declared
size), holds the streamed writer byte for byte to the file the library writes, and holds the
bytes and calls of `aeiou run` with a column projection to the chunk offsets in pyarrow's own
footer (`test_a_parquet_projection_reads_its_column_chunks_and_no_more`). The application's call
sequence is not held to any capture. `runner/aeiou/tests/golden.rs` records the abstract's hash
and fingerprint at a small configuration, a regression check, not a match.

**Reproducibility.** The op multiset, and with it the fingerprint, is a function of the
abstract, its parameters, the seed, and the replicas, on every host count and backend: the
Feistel shuffle is split by global GPU id, never by host. `imagenet-rows`'s `shape.json` is
`stable` across seeds 1, 2, and 3, nothing `moving`.

**Comparability.** Operation-level: every system under test is given the same ops, compared by
the fingerprint and the lock's workload id.

**Limits.** The application is untraced; the case's values are placeholders, never measured.
Decode is one `compute` a shard (`decode`, 0 in the case); the first shard of each worker is read
whole before the first step. The lognormal's sigma 0.45 is a literal in the contract
(`PROJECT_BRIEF.md` §6 item 37), and a short last row group is refused by the writer (item 31).
Only uncompressed PLAIN pages without statistics or dictionary are modelled. It waits for item
36: a kit, a capture, and an example case fitted to it that replaces `imagenet-rows`.
