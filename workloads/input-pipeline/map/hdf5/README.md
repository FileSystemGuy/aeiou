# `hdf5_map`: Map-style training over HDF5 containers

A PyTorch `DataLoader` whose `Dataset.__getitem__` opens the container holding sample `i` with h5py, reads row `i` of its one contiguous dataset, and closes it. DLIO's HDF5 reader issues the same per-row read. The format class (`builder/aeiou/formats.py`) carries what a trace of h5py shows: the metadata reads at open and libhdf5's sieve buffer on the row read. The script `hdf5_map.py` says what it models and what it cuts; `ABSTRACTS.md` §12 and `PROJECT_BRIEF.md` §6 item 15 say why
this shape is here.

Not traced yet. Its job's values and the model's on a GPU are required (`DESIGN_REVIEW.md`
§3.78); its one case, `cases/rgb256-rows`, is of kind `unsettled` and holds the placeholders its
defaults held until 2026-10-22, never measured (`PROJECT_BRIEF.md` §6 item 36 traces it). Its
corpus is a container dataset that `aeiou datagen` writes, built with the cargo feature
`formats` as the release is, its headers from `aeiou-header` found
beside the binary:

```
aeiou datagen --case rgb256-rows --root /mnt/sut/aeiou [--param samples=N]
aeiou run --case rgb256-rows --root /mnt/sut/aeiou --replicas 1 [--param k=v]…
```

## Characteristics

- **Files.** Containers `train/samples-{id:05}.h5`, each one contiguous dataset `records` of
  `samples_per_file` fixed rows of 256 × 256 × 3 bytes (192 KiB), the data at offset 2048 behind
  libhdf5's header: in `rgb256-rows` 512 rows a container, about 96 MiB, 1,954 containers,
  183 GiB. Read-only; nothing is written.
- **Calls per sample.** The container holding the sample is opened for that sample alone: open,
  fstat, eight small metadata reads (8 to 544 bytes: superblock, root group's object header,
  heap, B-tree and symbol node, the dataset's object header), one positioned read of the 192 KiB
  row (a row smaller than libhdf5's 64 KiB sieve would read the sieve), close. Metadata 0.33
  ops a data op; the read count is nine a sample, eight of them under 1 KiB.
- **Pattern.** Sample ids in a keyed shuffle without replacement per epoch (map access), split by
  global GPU id: random 192 KiB rows across all containers, each container opened and closed
  again for every row it serves. No directory walk.
- **Concurrency.** `workers` DataLoader processes per GPU, `prefetch` batches ahead; each step a
  batch, `step_time` of compute, and a barrier with every GPU.
- **Reuse.** Only across epochs; in `rgb256-rows` 16,000 rows of 1,000,000 are read a GPU, so the
  re-read share is about 1% (the headers re-read at every open).
- **Scaled by** `samples` (the submission's), `samples_per_file`, `steps`, `batch`, `workers`,
  and the replicas.

Generated: its category's README, [`input-pipeline/map`](../README.md), and every case side by side, [`CATALOG.md`](../../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** One case, `rgb256-rows`, of kind `unsettled`, at 1 replica. No example or use case.

**Evidence.** No capture of the application (h5py under a PyTorch `DataLoader`): not traced
yet (`PROJECT_BRIEF.md` §6 item 36). The reader's calls are the format class's
(`builder/aeiou/formats.py`, `Hdf5`), read off an `strace` of h5py itself on the loopback NFS
mount on 2026-09-30 (h5py 3.16, HDF5 2.0), its metadata reads hard-coded for this one-dataset
structure; the data offset is probed at build time from the installed h5py. That trace's metrics
are not committed, and no `capture.toml` judges it. That DLIO's HDF5 reader issues the same
per-row read is the script's statement from DLIO, not traced here.

**Matches.** The files: `builder/tests/test_formats.py` reads the containers `aeiou datagen`
writes back with h5py (shape, dtype, data offset 2048) and holds the streamed writer byte for
byte to the file the library writes. The row read under a small row:
`test_an_hdf5_row_smaller_than_the_sieve_reads_the_sieve_up_to_eof`. The application's call
sequence is not held to any capture. `runner/aeiou/tests/golden.rs` records the abstract's hash
and fingerprint at a small configuration, a regression check, not a match.

**Reproducibility.** The op multiset, and with it the fingerprint, is a function of the
abstract, its parameters, the seed, and the replicas, on every host count and backend: the
Feistel shuffle is split by global GPU id, never by host. `rgb256-rows`'s `shape.json` is
`stable` across seeds 1, 2, and 3, nothing `moving`.

**Comparability.** Operation-level: every system under test is given the same ops, compared by
the fingerprint and the lock's workload id.

**Limits.** The application is untraced; the case's values are placeholders, never measured.
Sieve hits between neighbouring rows are not modelled (they depend on access order), nor an
open-file cache a `Dataset` might keep (the script's cut); the metadata reads at open hold for
one dataset at the root, not for chunked, compressed, or multi-dataset files. It waits for item
36: a kit, a capture, and an example case fitted to it that replaces `rgb256-rows`.
