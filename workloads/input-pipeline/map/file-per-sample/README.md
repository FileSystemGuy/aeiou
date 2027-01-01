# Trace of the real loader behind `file_per_sample` (2026-10-01)

`ABSTRACTS.md` §11, row 1: PyTorch `DataLoader` over `torchvision.datasets.ImageFolder`,
two workers, taken on the loopback NFS mount of `runner/REFERENCE.md` §7 (v4.2, rsize 1 MiB).
What was read off it is in `ABSTRACTS.md` §1 and `DESIGN_REVIEW.md` §3.43.

Versions: Python 3.12.3, torch 2.14.1+cpu, torchvision 0.29.1+cpu, Pillow 12.3.0, Linux 6.18.

## Characteristics

- **Files.** One JPEG per sample, `train/{id div 1300:05}/img_{id:09}.jpg` (1,300 a directory,
  ImageNet-1k's largest class), sizes lognormal(median `sample_median`, sigma 0.45): median
  110 KiB, mean about 120 KiB in both cases. Read-only; nothing is written.
- **Calls per sample.** open, fstat, `ioctl(TCGETS)` (ENOTTY), `lseek(CUR)`, `lseek(SET)` (PIL's
  `seek(0)`), reads of `st_blksize` to the short read at EOF (on NFS with rsize 1 MiB, one read
  of the whole file and one that returns 0), close. A small-file workload: per sample, six
  metadata and local calls for one or two reads. Under an `st_blksize` below 64 KiB that divides it
  (4096 on ext4, XFS, and tmpfs; up to Python 3.13, see Limits) a buffer fill, then Pillow's own reads of 64 KiB past the buffer
  (`decode`, its `MAXBLOCK`; the first less the fill), to the read that returns 0: 4 reads for a
  110 KiB file, where the abstract had 29 of 4 KiB until 2026-12-31.
- **Walk.** At start, per GPU, ImageFolder's walk: per class directory a `stat`, open, fstat,
  readdir, close; with `inventory`, a read of `train/inventory.txt` in its place. At 50 million
  files (`jpeg-50m`) the walk is 38,462 directories a GPU, and metadata is 7.5 ops a data op;
  1.5 in `imagefolder-jpeg`.
- **Pattern and concurrency.** The files in a keyed shuffle without replacement per epoch (map
  access), split by global GPU id; `workers` DataLoader processes per GPU, `prefetch` batches
  ahead; each step a batch, `step_time` of compute, and a barrier with every GPU.
- **Reuse.** Only across epochs (half the bytes in the two-epoch example; none in `jpeg-50m`).
- **Scaled by** `samples` (the submission's), `steps`, `batch`, `workers`, and the replicas.

Generated: its category's README, [`input-pipeline/map`](../README.md), and every case side by side, [`CATALOG.md`](../../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** One example case, `imagefolder-jpeg`, traced at one GPU; one case of kind `unsettled`,
`jpeg-50m`, placeholders at 1 replica. No use case yet.

**Evidence.** The capture of 2026-10-01: `kit/train.py` (`ImageFolder` and
`DataLoader(shuffle, drop_last)`, batch 16, 2 workers, 2 epochs) under `strace -f` on the loopback
NFS v4.2 mount, versions above, over 3,200 real JPEGs from `kit/mkcorpus.py`; the metrics are
kept, the 34 MB trace is not. `aeiou-trace compare --judge` gives `accepted`
(`cases/imagefolder-jpeg/captures/2026-10-01/capture.toml`). What was read off it:
`DESIGN_REVIEW.md` §3.43.

**Matches.** The per-file calls and the walk: `builder/tests/test_trace.py`
(`test_small_file_abstract_matches_the_trace_of_the_real_loader`) holds the dry run's op counts
equal to the capture's but for the one listing of the dataset root, the read request sizes
equal, and every compared distribution within 0.06 (the corpus's sizes are near the abstract's
draws, not equal, and the order differs). `test_trace_of_the_runner_matches_its_dry_run` holds
an strace of `aeiou run` to its dry run for this abstract.

**Reproducibility.** The op multiset, and with it the fingerprint, is a function of the
abstract, its parameters, the seed, and the replicas, on every host count and backend: the
Feistel shuffle is split by global GPU id, never by host. Both cases' `shape.json` are `stable`
across seeds 1, 2, and 3, nothing `moving`.

**Comparability.** Operation-level: every system under test is given the same ops, compared by
the fingerprint and the lock's workload id.

**Limits.** One host, one GPU, loopback NFS; no multi-GPU capture. The corpus is a stand-in of
synthetic JPEGs, not ImageNet, and the lognormal's sigma 0.45 is a literal in the contract
(`PROJECT_BRIEF.md` §6 item 37). The `inventory` phase's shape is `[measure]`. The listing of the
dataset root is not modelled. Decode and augmentation are not modelled apart from `step_time`,
which in the example is not fitted to the trace (105 ms). Under an `st_blksize` below 64 KiB
the reads are those of JPEGs whose header fits the buffer (Pillow 12.3 traced at 4 KiB, 8 KiB, and
32 KiB, 2026-12-31): a longer one adds fills (at 4 KiB, 6 KB of EXIF one, 12 KB two or three, an ICC profile of 550 KB
18), and a PNG is read there as 4 KiB and 60 KiB in turn. **The Python version**: `hdr_read`'s default, `st_blksize`, is what
`open()` buffers up to Python 3.13 (3.12 traced). From 3.14 it is `max(min(st_blksize, 8 MiB), 128 KiB)`
(CPython 3.14.0's `Modules/_io/_iomodule.c`, read 2026-12-31, not traced): a loader on 3.14 takes
`--param hdr_read=131072` where `st_blksize` is smaller, and `8388608` where it is above 8 MiB; on NFS at 1 MiB the reads
are the same. It also leaves out the `ioctl`, which the abstract keeps (local, never at the storage). `jpeg-50m` is unsettled: no job
stands behind its values, and it waits for a use case, a real job on an accelerator.

## The capture

| File | What |
|---|---|
| `kit/mkcorpus.py` | writes 3,200 real JPEGs at `train/{id div 1300:05}/img_{id:09}.jpg`, sizes near lognormal(110 KiB, 0.45) |
| `kit/train.py` | the traced application: `ImageFolder` + `DataLoader(shuffle, drop_last)`, batch 16, 2 workers, 2 epochs = 400 steps |
| `cases/imagefolder-jpeg/params.json` | the abstract's parameters for that run |
| `cases/imagefolder-jpeg/captures/2026-10-01/trace.metrics.json` | `aeiou-trace metrics` of the trace (the trace itself is 34 MB and is not kept) |
| `cases/jpeg-50m/params.json` | a case of kind `unsettled`: the values the abstract's defaults held until 2026-10-22, placeholders never measured as a job (`DESIGN_REVIEW.md` §3.78); `aeiou run --case jpeg-50m` |

```
C=cases/imagefolder-jpeg                              # from this directory
python kit/mkcorpus.py /srv/export/corpus 3200        # behind the server
strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%network,%process,io_setup,io_submit,io_getevents,io_pgetevents,io_destroy -o trace.txt \
    python kit/train.py /mnt/nfs/corpus/train 16 2 2  # through the mount
aeiou-trace metrics trace.txt --root /mnt/nfs/corpus -o $C/captures/2026-10-01/trace.metrics.json
aeiou dry-run file_per_sample.ast.json --replicas 1 \
    --params-file $C/params.json --metrics-json abstract.metrics.json
aeiou-trace compare $C/captures/2026-10-01/trace.metrics.json abstract.metrics.json
```

`builder/tests/test_trace.py` repeats the last two steps against the committed metrics, so a change
to the abstract that moves it away from the application fails a test.
