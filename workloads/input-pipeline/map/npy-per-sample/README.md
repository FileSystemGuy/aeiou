# Trace of the real loader behind `npy_per_sample` (2026-10-01)

`ABSTRACTS.md` §11, row 2: `np.load(path, allow_pickle=True)["x"]` per sample, as upstream
DLIO's `npz_reader.py` (argonne-lcf) issues it and as any NumPy user does, through a PyTorch `DataLoader` with two workers, on the loopback
NFS mount of `runner/REFERENCE.md` §7 (v4.2, rsize 1 MiB). The MLCommons fork of DLIO reads `.npz` differently
(one whole-file read per sample, nothing decoded, and its worker pre-warm re-reads the corpus 1.3–2.5× per run;
measured against this loader 2026-10-28, `DESIGN_REVIEW.md` §3.46) and is not what this models. The corpus is what DLIO's
`npz_generator.py` writes: `np.savez(path, x=<uint8 volume>, y=<labels>)`. What was read off
the trace is in `ABSTRACTS.md` §2 and `DESIGN_REVIEW.md` §3.44.

Versions: Python 3.12.3, NumPy 2.5.2, torch 2.14.1+cpu, Linux 6.18.

## Characteristics

- **Files.** One `.npz` archive per sample, `train/{id div 10000:05}/sample_{id:09}.npz`, sizes
  normal(`sample_mean`, `sample_sd`) clamped at 1 MiB: about 140 MiB and 8 MiB in the example
  cases, mean 139.8 MiB and standard deviation 65.2 MiB in the Unet3D use cases (50,000 files,
  6.7 TiB, at the job's default `samples`). Read-only; nothing is written.
- **Calls per sample.** open, fstat, `ioctl(TCGETS)` (ENOTTY), a read of `st_blksize` at 0 for
  the magic, lseeks to the zip tail and reads of it, then the whole archive front to back in
  reads of `st_blksize` (1 MiB on NFS with rsize 1 MiB), with one `lseek(CUR)` (NumPy's `tell`)
  per 256 KiB chunk, so about four lseeks a read; close. Under `st_blksize` 4096 each chunk is a
  252 KiB read and a 4 KiB refill instead (below).
- **Pattern.** Sequential within a file, the files in a keyed shuffle without replacement per
  epoch (map access), split by global GPU id. Metadata is low (0.02 metadata ops a data op in
  every case's `shape.json`): the per-file open, fstat, ioctl, close, and at start one
  `scandir` per directory per GPU (the `walk`), or with `inventory` a read of
  `train/inventory.txt` in its place.
- **Concurrency.** `workers` DataLoader processes per GPU, each one file at a time, `prefetch`
  batches ahead; the GPU takes a batch, computes `step_time`, and meets every GPU at a barrier
  each step (`sync_every`).
- **Reuse.** Only across epochs: re-read bytes are half of all bytes in the two-epoch example
  cases (0.50 and 0.56) and 0.7% in the Unet3D cases (3,500 of 50,000 samples in 500 steps).
- **Scaled by** `samples` (the corpus, the submission's), `steps`, `batch`, `workers`, and the
  replicas.

Generated: its category's README, [`input-pipeline/map`](../README.md), and every case side by side, [`CATALOG.md`](../../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** Two example cases, `npy-140mib` and `npy-8mib`, traced at one GPU; three use cases,
`unet3d-a100`, `unet3d-h100`, `unet3d-b200`, the Unet3D job on each accelerator, whose
`case.toml` holds them at 1 replica (`replicas = [1]`).

**Evidence.** The capture of 2026-10-01: `kit/train.py` (`np.load(path)["x"]` through a PyTorch
`DataLoader`, two workers) under `strace -f` on the loopback NFS v4.2 mount, versions above, over
the corpus `kit/mkcorpus.py` writes as DLIO's `npz_generator.py` does; its metrics are kept, the
raw trace is not. `aeiou-trace compare --judge` gives `accepted` for both cases
(`captures/2026-10-01/capture.toml`). A second trace, 2026-10-30, of `np.load` alone (NumPy
2.5.4, Python 3.12.13) on a local file system with `st_blksize` 4096. The startup glob traced
2026-10-02. The Unet3D values are not traced: they are the WG's reference parameters from its
DLIO configurations (`jobs/unet3d.params.json`, `DESIGN_REVIEW.md` §3.81).

**Matches.** The call sequence per file, which is exact per file (`ABSTRACTS.md` §2), and with it
the op mix: `builder/tests/test_trace.py` (`test_large_sample_abstract_matches_the_trace_of_np_load`)
holds every op count of the dry run within 1% of the capture's (less the glob's listing of the
root), every histogram within 0.01, and the reuse distance within 0.3 (16 files) and 0.07 (256
files). The small-buffer path is held to the 2026-10-30 trace by `runner/aeiou/tests/golden.rs`
(`npy_per_sample_under_a_small_buffer`). The request size follows `st_blksize` of the storage
under test, as CPython's `BufferedReader` does.

**Reproducibility.** The op multiset, and with it the fingerprint, is a function of the
abstract, its parameters, the seed, and the replicas, on every host count and backend: the
Feistel shuffle is split by global GPU id, never by host. Across seeds 1, 2, and 3 every case's
`shape.json` is `stable` with nothing `moving`.

**Comparability.** Operation-level: every system under test is given the same ops, compared by
the fingerprint and the lock's workload id.

**Limits.** The traces are of one host, one GPU, on loopback NFS and a local file system; no
multi-GPU or multi-host capture. A `st_blksize` between 4 KiB and 256 KiB is not traced. The
`inventory` phase's shape is `[measure]`: no traced job reads one. The glob's listing of the
dataset root is not modelled. The example cases' `step_time` (323 ms) is not fitted to the
trace. The Unet3D sample sizes are the WG's, provisional until the preprocessed KiTS19 corpus is
measured, and B200's step time is the H100's halved by the WG, not measured. This models NumPy's
`np.load`, not the MLCommons DLIO fork's reader (above).

## The capture

| File | What |
|---|---|
| `kit/mkcorpus.py` | writes N archives at `train/{id div 10000:05}/sample_{id:09}.npz`, sizes near normal(mean, sd) |
| `kit/train.py` | the traced application |
| `cases/npy-140mib/`: `params.json`, `captures/2026-10-01/trace.metrics.json` | 16 files of about 140 MiB, batch 2, 2 epochs: the reference shape |
| `cases/npy-8mib/`: `params.json`, `captures/2026-10-01/trace.metrics.json` | 256 files of about 8 MiB, batch 4, 2 epochs: enough files for the reuse distance to mean something |
| `jobs/unet3d.params.json` | the Unet3D job, every accelerator's: the WG's sample sizes (provisional), workers, prefetch, steps, and the corpus size (`DESIGN_REVIEW.md` §3.81) |
| `cases/unet3d-a100/`, `cases/unet3d-h100/`, `cases/unet3d-b200/`: `<accelerator>.params.json` | use cases: the Unet3D job on each accelerator, its batch and step time the WG's (B200's the H100's halved, not measured); `aeiou run --case unet3d-h100` |

```
C=cases/npy-140mib                                            # or: cases/npy-8mib; from this directory
python kit/mkcorpus.py /srv/export/corpus 16                  # or: … 256 8388608 262144
strace -f --seccomp-bpf -ttt -T -yy -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%network,%process,io_setup,io_submit,io_getevents,io_pgetevents,io_destroy -o trace.txt \
    python kit/train.py /mnt/nfs/corpus/train 2 2 2 x         # or: … 4 2 2 x
aeiou-trace metrics trace.txt --root /mnt/nfs/corpus -o $C/captures/2026-10-01/trace.metrics.json
aeiou dry-run npy_per_sample.ast.json --replicas 1 \
    --params-file $C/params.json --metrics-json abstract.metrics.json
aeiou-trace compare $C/captures/2026-10-01/trace.metrics.json abstract.metrics.json
```

`builder/tests/test_trace.py` repeats the last two steps against the committed metrics.

The trace above is of a 1 MiB buffer, where NumPy's 256 KiB chunks are drained from whole buffer
fills. On storage whose `st_blksize` is smaller than a chunk (4096 on ext4, XFS, and tmpfs),
CPython's `BufferedReader` reads the whole blocks of each chunk past its buffer and then refills
it: per chunk a read of 252 KiB (248 KiB for the first), a 4 KiB refill, and the tell; the npy
header takes a second 4 KiB fill, since zipfile reads at least 4096 bytes. Traced 2026-10-30
with `np.load` alone (NumPy 2.5.4, Python 3.12.13, no DataLoader) over three archives on a local
file system and held to that trace by `runner/aeiou/tests/golden.rs`
(`npy_per_sample_under_a_small_buffer`); the abstract divided by zero there until then. A
buffer between 4 KiB and 256 KiB is not traced (the second header fill would not happen).

The script's `glob` (one `scandir` per directory) is the abstract's optional `walk`
phase since 2026-10-02 (`enumerate` until 2026-10-13). At scale a job lists its corpus from an
inventory instead: the optional `inventory` phase reads `train/inventory.txt`, whose shape is
`[measure]` until a job that reads one is traced (`DESIGN_REVIEW.md` §3.73). Wire counts are taken from a run without `strace`: `-yy` adds about
one GETATTR per READ (`DESIGN_REVIEW.md` §3.53).
