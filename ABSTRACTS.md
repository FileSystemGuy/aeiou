# Paper Abstracts for the Target Workloads

Status: first drafts, 2026-09-29. This is open item 1 of `PROJECT_BRIEF.md` §6 and Spike 4 of
`NAPKIN_MATH.md` §6: write the target abstracts by hand, on paper, before any parser or VM
exists, to find out whether the semantic model of `GRAMMAR_OPTIONS.md` §2 and §5.2 can express
them (risk R4). The constructs the exercise surfaced are collected in §9; ~~they are proposals,
not decisions~~ **all nine were accepted on 2026-09-30** (two with qualifications, §9.6 and
§9.7) and are carried by the AST schema in `schema/abstract-ast.schema.json`.

**Names (2026-10-10).** The abstracts were renamed for their directories under `workloads/`
(`DESIGN_REVIEW.md` §3.66, which has the table: `train_small_files` is `file_per_sample`,
`kv_cache_serving` is `lmcache_local_disk`, …). This document keeps the names it was written
with; paths in it are the new ones.

**Provenance of the skeletons.** No `strace` of a real application has been captured for this
project yet. The syscall skeletons below are derived from how the applications are built
(CPython's `io` module, PyTorch's `DataLoader`, `torch.save`/`torch.load`,
`torch.distributed.checkpoint`, `safetensors`, DiskANN, FAISS, LMCache/vLLM). Details a trace
must confirm are tagged **[verify]**; quantities that must be measured on the real system are
tagged **[measure]**. §11 gives the capture plan. Until the traces exist, these abstracts are
shapes with named slots (`GRAMMAR_OPTIONS.md` Option D, "three sources fill the AST's slots").

## 0. Notation

Paper notation, in the style of `GRAMMAR_OPTIONS.md` Option A. It is not a committed syntax:
the AST is the contract and the Python builder (Option D) is the expected authoring form. §10
translates one abstract into builder form as a check.

```
param x = v                 named parameter, CLI-overridable
param xs = [ … ]            parameter array, indexed by a loop index: xs[t]
dataset d = files(pattern, count, size, seed)     files named by pattern, sizes by distribution
  … , chunk = c              each file realized as ceil(size/c) block objects (§9.7)
dataset d = regions(file, count, slot, size, seed) fixed-slot regions inside one file (§9.6)
namespace n = objects(pattern, size)              workload-created objects, no count (§9.7)
for i in N { … }            loop; binds i, which is part of every RNG key inside
for i in a .. b { … }       loop over [a, b)
parallel(W) { … }           W concurrent sub-actors; join at the closing brace
loader(...) { … }           PyTorch-style: workers × prefetch, ordered channel, finite
take(ch)                    wait for the next item of a channel/loader
barrier(global)             all GPUs of the run
every N { … }               when the enclosing loop index is a multiple of N
when (cond) { … }           cond over loop indices, params, and the actor id only
let x = expr                binding
consume(d) / pick(d, dist)  draw a file without / with replacement
draw(dist)                  a positional random value
file("pattern")             a named object outside any dataset (checkpoint, KV block)
size(f)                     the file's size, known from its dataset definition
op(args)[n]                 repeat n times (anonymous loop index)
read(f, len)[until_eof]     read from the current offset until exhausted, including the
                            terminating short or zero-length read the app would issue (§9.2)
op(..., expect = [E])       the op may return errno E; counted, not fatal (§9.3)
compute(t)                  emulated compute, t a constant, distribution, or expression
phase("name") { … }         label for statistics buckets (§9.8)
x @ i                       the value binding x takes at index i of its loop (§9.5)
gpu                         this actor's global GPU id
```

Ops are POSIX-shaped and identical for every backend (`PROJECT_BRIEF.md` §4). Local-only ops
(`lseek`, `ioctl`, and usually `fstat`) never reach the wire, but they cost client CPU and are
part of the real application's per-file sequence, so they are kept. §8 lists the op vocabulary
and what each op costs on NFS.

---

## 1. Small-file training (one sample per file)

**Real application.** PyTorch `DataLoader` over an `ImageFolder`-style dataset: `W` worker
processes, each building whole batches of `B` samples by reading `B` files sequentially with
blocking calls; `prefetch_factor` batches in flight per worker; the main process takes batches
in order and runs the step. Each sample is a JPEG opened with PIL through Python's `open()`.

**Per-sample syscall skeleton** (one worker process, one file) ~~**[verify]**~~ **(traced
2026-10-01, see "Trace" below; the second `lseek` was added from it)**:

```
openat(AT_FDCWD, "…/img_000123.jpg", O_RDONLY|O_CLOEXEC) = 5
fstat(5, {st_size=131072, st_blksize=…})     # FileIO: not-a-directory check; BufferedReader buffer size
ioctl(5, TCGETS, …) = -1 ENOTTY               # io.open isatty() check; local
lseek(5, 0, SEEK_CUR) = 0                     # BufferedReader.tell(); local
lseek(5, 0, SEEK_SET) = 0                     # PIL Image.open: fp.seek(0); local   (added 2026-10-01)
read(5, …, st_blksize) = 131072               # first buffer fill; short at EOF
read(5, …, st_blksize) = 0                    # decoder asks for more; EOF   (present on every file)
                                              # st_blksize 4096 (up to Python 3.13): 4096, then 61440 and 65536s past the buffer (Pillow's MAXBLOCK; traced 2026-12-31)
close(5) = 0
```

Two details matter on NFS. First, `st_blksize` on an NFS file is the mount's I/O size, typically
1 MiB, not 4 KiB (traced: `st_blksize` 1048576 at rsize 1 MiB, and every `read` asks for 1048576), so Python's "small" buffered reads request 1 MiB and a 128 KiB
file is read with one short read. Second, which of these reach the wire (LOOKUP, OPEN, GETATTR,
READ ×⌈S/rsize⌉, CLOSE) depends on the attribute cache, delegations, and directory-entry cache;
the abstract does not assume, the run reports `mountstats`.

**Abstract.**

```
workload train_small_files {
  param batch      = 32
  param workers    = 8
  param prefetch   = 2
  param steps      = 500
  param sync_every = 1            # DDP waits for every GPU each step (500 until 2026-10-14, DESIGN_REVIEW §3.71 point 4)
  param step_time  = 105ms        # [measure] GPU step time on the target accelerator
  param hdr_read   = 1MiB         # Python BufferedReader request = st_blksize (traced 2026-10-01) up to Python 3.13; from 3.14 at least 128 KiB
  param decode     = 64KiB        # Pillow's read for its decoder (ImageFile.MAXBLOCK), past a smaller buffer (2026-12-31)
  param enumerate  = false        # include the startup directory walk (§9.8)

  dataset train = files("train/{id div 1300:05}/img_{id:09}.jpg",
                        count = 50_000_000,
                        size  = lognormal(median = 110KiB, sigma = 0.45),   # [measure] corpus
                        seed  = 0x5eed_da7a)

  per gpu {
    when ($enumerate) {
      phase("enumerate") {                                # every actor walks: ImageFolder has no broadcast
        for d in dirs(train) {                            # 38,462 class directories
          stat(d),                                        # make_dataset: os.path.isdir   (2026-10-01)
          open(d, RDONLY|CLOEXEC|DIRECTORY), fstat(d),    # os.scandir                    (2026-10-01)
          readdir(d)[until_end], close(d)
        }
      }
    }

    loader batches(workers = $workers, prefetch = $prefetch, order = in_order,
                   batches = $steps) {
      for j in $batch {
        let f = consume(train)                            # position = gpu + G·(b·batch + j)
        open(f, RDONLY|CLOEXEC), fstat(f), ioctl(f, TCGETS, expect = [ENOTTY]),
        lseek(f, 0, CUR), lseek(f, 0, SET),
        when ($hdr_read < $decode and $decode mod $hdr_read == 0) {   # a small buffer, st_blksize 4096 (2026-12-31)
          read(f, $hdr_read),                             # a fill, then the decoder's reads past the buffer
          when (size(f) > $hdr_read) { read(f, $decode - $hdr_read) },
          read(f, $decode)[until_eof]
        } otherwise {
          read(f, $hdr_read)[until_eof]                   # 1 short read + 1 EOF read for S < hdr_read
        },
        close(f)
      }
    }

    phase("train") {
      for step in $steps {
        take(batches),
        compute($step_time),
        every $sync_every { barrier(global) }
      }
    }
  }
}
```

*2026-10-22* (`DESIGN_REVIEW.md` §3.78): the job's values (`workers`, `prefetch`, `steps`, the
median sample size), the model's on its GPU (`batch`, `step_time`), and the corpus size `samples`
(the submission's scale) have no default in the abstract; the values above, placeholders never
measured as a job, are the case `jpeg-50m`'s, of kind `unsettled`. The size's sigma, 0.45, stays
in the abstract (a lognormal's sigma is a number in the contract, not an expression).
`hdr_read` and `inv_read` are `st_blksize` as the storage reports it, 1 MiB where it reports none.

**Parameters and sources.**

| Slot | Source |
|---|---|
| `batch`, `workers`, `prefetch` | configuration of the real job |
| `step_time` | measured on the accelerator; a distribution if it varies |
| `hdr_read` | `strace`: the length argument of the first `read` (1 MiB on the traced mount); `st_blksize` up to Python 3.13, `max(min(st_blksize, 8 MiB), 128 KiB)` from 3.14 (CPython's source, 2026-12-31) |
| `decode` | Pillow's `ImageFile.MAXBLOCK`, 64 KiB (source, and traced under buffers of 4 to 32 KiB, 2026-12-31) |
| size distribution | the corpus (fit from `find -printf %s` or the manifest of the reference dataset) |
| `sync_every` | 1: synchronous data parallel (DDP, FSDP) waits for the slowest GPU every step; ~~500 keeps the brief's reference workload~~ (2026-10-14, `DESIGN_REVIEW.md` §3.71 point 4) |

**Cuts (stated fidelity losses).**
- Worker→main IPC through `/dev/shm` (the collated batch tensor is a shared-memory file) is
  client-local I/O that never reaches the SUT. Dropped; its memory-bandwidth cost is folded
  into the sink-buffer rule of `NAPKIN_MATH.md` §2.2.
- Decode CPU time in the worker is not modeled; the worker is I/O-bound in the abstract. If a
  trace shows the decode gap between `close` and the next `openat` matters for the offered
  concurrency, add `compute($decode)` after `close`. **The trace (2026-10-01) shows the gap:
  about 3 ms of CPU per file, most of it between the EOF read and `close`** (the file is
  open during the decode). It does not change the offered rate while the step time is the
  limit (prefetch back-pressure holds the workers), and it does when the loader is: a
  worker then issues a file every 3 ms, not back to back. Not added (decided
  2026-10-01, `DESIGN_REVIEW.md` §3.43).
- The `enumerate` phase is what the real application does at startup. **Every actor runs the
  walk** (added 2026-09-29): `ImageFolder` is a plain constructor that `os.walk`s the tree in
  the process that builds the dataset, and under DDP every rank builds its own; nothing is
  broadcast, and `DistributedSampler` shards indices on the assumption that every rank holds the
  same sorted list. DataLoader workers are forked after the list exists and inherit it, so they
  issue no walk. Hence G full walks of 38K directories, one per actor, which is why the phase is
  inside `per gpu` and not under `when (gpu == 0)`. On one client node the G walks race over the
  same directories in the same order, so the server sees roughly one walk per node while the
  client pays dentry/inode slab and the file list G times; the runner reproduces the former by
  issuing real `getdents64` per actor and does not reproduce the list's RAM. A pipeline that
  lists on rank 0 and broadcasts is modeled by wrapping the phase in `when (gpu == 0)` (§9.1).
  Whether the walk is part of the CLOSED measurement is a WG policy question (`PROJECT_BRIEF.md` §8); here it is a
  separately reported phase, ~~off by default~~ **on by default since 2026-10-02**: the run stays as close to the
  metadata load a real job puts on the storage as to its data load (`DESIGN_REVIEW.md` §3.54).

**Trace (2026-10-01).** `workloads/input-pipeline/map/file-per-sample`: `ImageFolder` + `DataLoader`,
batch 16, 2 workers, 2 epochs over 3,200 real JPEGs (median 111 KiB) on the loopback NFS
mount (v4.2, rsize 1 MiB); torch 2.14.1, torchvision 0.29.1, Pillow 12.3.0, Python 3.12.3.
Reasoning in `DESIGN_REVIEW.md` §3.43.

- **The skeleton holds, with one call missing from the draft:** Pillow's `Image.open` seeks
  to 0 before it reads, so there are two `lseek`s per file. Added to the abstract. The read
  request is `st_blksize` = 1 MiB and the EOF read happens on every file.
- **The walk** is, per class directory, `stat` (path), `open`, `fstat`, `getdents64` until
  empty, `close`; the draft had no `stat` and no `fstat`. Added. The real `open` also sets
  `O_NONBLOCK`, which a directory ignores and the contract's flag list does not have. One
  listing of the dataset root (`find_classes`) precedes the walk: 4 ops per actor, not
  modeled.
- **After those two changes `aeiou-trace compare` at the fitted parameters** shows every op
  share, the request sizes, and popularity equal; run length in bytes at distance 0.015
  (the JPEG corpus is near the lognormal, not drawn from it) and reuse distance at 0.048
  (the order). The op counts are equal but for the root listing (51,219 against 51,215).
- **On the wire** (`mountstats` delta, 6,400 opens of 3,200 files): READ 3,200, so one READ
  per file and none in the second epoch (the corpus fits the page cache: the dataset-size
  rule, not the abstract, decides whether an epoch reaches the server); OPEN + OPEN_NOATTR
  5,214, CLOSE 4,028, GETATTR 3,212, READDIR 8. The opens the server did not see were
  covered by read delegations.
- **The worker is not I/O-bound.** The file stays open while Pillow decodes: `close` comes
  after `convert("RGB")`. Untraced, the run took 13.4 s wall and 22.4 s user for 6,400
  files on two workers, about 3 ms of CPU per file, against about 0.3 ms inside the file's
  calls. The transform and collate fall between `close` and the next `openat`. See Cuts.

**What it stresses.** Metadata: LOOKUP/OPEN/CLOSE per 110 KiB, client dentry/inode slab growth
(`NAPKIN_MATH.md` §2.3), attribute-cache and delegation behaviour, and how the client copes when
each read request is 8× the file. Client CPU per op is the number to watch.

**Constructs used.** loader sugar, consume with positional sharding, `until_eof` with a short
read, `expect` on `ioctl`, `dirs(ds)` and `readdir` for the optional walk, `phase`, `when` on a
boolean parameter.

---

## 2. Large-sample training (one large file per sample)

**Real application.** The MLPerf Storage `unet3d` shape: `np.load` on a `.npz` per sample,
about 140 MiB. A `.npz` is a zip archive, so the read pattern is not sequential from offset 0:
the tail is read first (end-of-central-directory record), then the central directory, then each
member. NumPy reads a non-seekable member in fixed chunks.

**Per-sample syscall skeleton** (**traced 2026-10-01** and rewritten from the trace; the
drafted skeleton, which read two equal members by header and had no read at offset 0, is
in the history before that date. See "Trace" below.):

```
openat(…, O_RDONLY|O_CLOEXEC); fstat; ioctl(TCGETS)=ENOTTY; lseek(0, SEEK_CUR)
read(fd, …, blksize) = blksize                                    # np.load peeks the magic: a buffer fill at 0
lseek(fd, 0, SEEK_END); lseek(fd, 0, SEEK_CUR)                    # zipfile._EndRecData
lseek(fd, -22, SEEK_END); read(fd, …, blksize) = 22               # EOCD record
lseek(fd, size-42, SEEK_SET); read(fd, …, blksize) = 42           # zip64 locator probe
lseek(fd, size-22-cd_len, SEEK_SET); read(fd, …, blksize) = cd_len+22   # central directory
lseek(fd, 0, SEEK_SET)                                            # local header of "x"
read(fd, …, blksize) × ⌈size / blksize⌉                           # front to back; the last is short, no EOF read
lseek(fd, 0, SEEK_CUR) × (⌈(size − framing) / 256 KiB⌉ + 4)       # between the reads: one tell per NumPy chunk
close(fd)
```

NumPy asks the zip member for 256 KiB at a time; the `BufferedReader` beneath fills
`st_blksize` (1 MiB on the traced mount), so each fill serves four chunks, and each chunk
costs one `lseek(0, SEEK_CUR)` (the buffered seek asks the raw position). The first
megabyte is read twice, once for the magic and once as data. Upstream DLIO's reader indexes only
`"x"`; `"y"` (a label list, 191 bytes with its headers) sits between `x` and the central
directory and is fetched only as part of the last buffer fill. `framing` is the 498 bytes of
the archive that are not `x`'s data.

**Abstract.**

```
workload train_large_samples {
  param batch = 7, workers = 4, prefetch = 2, steps = 500, sync_every = 1
  param step_time = 323ms                 # [measure]
  param hdr_read  = 1MiB                  # st_blksize (traced)
  param xfer      = 1MiB                  # buffer fill under the member read: st_blksize (traced)
  param np_chunk  = 256KiB                # NumPy's read chunk; one tell each
  param cd_len    = 102                   # central directory: "x.npy", "y.npy" (traced)
  param framing   = 498                   # archive bytes that are not x's data (traced)

  dataset train = files("train/{id div 10000:05}/sample_{id:09}.npz",
                        count = 50_000,
                        size  = normal(140MiB, 4MiB),        # [measure]
                        seed  = 0x5eed_da7b)

  per gpu {
    loader batches(workers = $workers, prefetch = $prefetch, order = in_order,
                   batches = $steps) {
      for j in $batch {
        let f = consume(train)
        open(f, RDONLY|CLOEXEC), fstat(f), ioctl(f, TCGETS, expect = [ENOTTY]), lseek(f, 0, CUR),
        read(f, $hdr_read),                                         # magic: buffer fill at 0
        lseek(f, 0, END), lseek(f, 0, CUR),
        lseek(f, -22, END), read(f, $hdr_read),                     # EOCD
        lseek(f, size(f) - 42, SET), read(f, $hdr_read),            # zip64 locator probe
        lseek(f, size(f) - 22 - $cd_len, SET), read(f, $hdr_read),  # central directory
        lseek(f, 0, SET),
        for k in fills {                                            # fills NumPy drains whole
          read(f, $xfer), for t in (k + 1) * $xfer / $np_chunk - k * $xfer / $np_chunk { lseek(f, 0, CUR) }
        }
        read(f, $xfer)[ceil(size(f) / $xfer) - fills],              # the rest, to EOF
        for t in chunks(f) - fills * $xfer / $np_chunk + 4 { lseek(f, 0, CUR) },
        close(f)
      }
    }
    for step in $steps {
      take(batches), compute($step_time), every $sync_every { barrier(global) }
    }
  }
}
```

*2026-10-22* (`DESIGN_REVIEW.md` §3.78): the job's values (`workers`, `prefetch`, `steps`, the sample
sizes), the model's on its GPU (`batch`, `step_time`), and the corpus size `samples` (the
submission's scale) have no default in the abstract; the values above are the use case
`unet3d-h100`'s. *2026-10-23* (`DESIGN_REVIEW.md` §3.81): a use case per accelerator,
`unet3d-a100`, `unet3d-h100`, `unet3d-b200` (step times 636, 323, 162 ms), sharing the job
fragment `jobs/unet3d.params.json`, whose sample sizes are now the WG's (mean 146,600,628 bytes,
standard deviation 68,341,808; provisional). `hdr_read`, `xfer`, and `inv_read` are `st_blksize` as the storage reports it,
1 MiB where it reports none.

~~`per_fill = $xfer / $np_chunk`~~ `fills = min(chunks(f) × $np_chunk / $xfer, ⌈size(f) / $xfer⌉)`
(2026-12-30: a buffer that is no multiple of `np_chunk` was read past the end of the file) and
`chunks(f) = ceil((size(f) − $framing) / $np_chunk)` are helpers over `size(f)` (§9.4). The counts are exact per file: `4 + ⌈size/xfer⌉`
reads and `11 + chunks(f)` seeks, checked against every file of both traced corpora.

**Parameters and sources.** As §1, plus `xfer`, `np_chunk`, `cd_len`, and `framing` from
the trace; `step_time` from the accelerator. ~~`members` and `lh_len`~~ are gone (2026-10-01):
the reader takes one member and never reads a local header as a request of its own.

**Trace (2026-10-01).** `workloads/input-pipeline/map/npy-per-sample`: upstream DLIO's read call (argonne-lcf
`npz_reader.py`; the MLCommons fork reads differently, one whole-file read per sample and the corpus re-read by
its worker pre-warm, measured against this loader 2026-10-28, and is not modeled, `DESIGN_REVIEW.md`
§3.46) through a
`DataLoader`, 2 workers, 2 epochs, on the loopback NFS mount, over corpora written the way
DLIO's generator writes them; NumPy 2.5.2, Python 3.12.3. Reasoning in `DESIGN_REVIEW.md`
§3.44.

- **16 files of about 140 MiB:** every op share, request size, run length, and popularity
  within 0.002 of the abstract at the fitted parameters; reuse distance at 0.27, which
  sixteen files cannot settle (two seeds of the abstract differ by 0.12).
- **256 files of about 8 MiB:** largest distance 0.040, the reuse distance, inside the 0.062
  between two seeds of the abstract.
- **80 % of the calls are `lseek`**, all local. They cost client CPU and no wire op.
- **On the wire** (140 MiB corpus, `mountstats` delta): 2,260 READs for 2.35 GB, one pass
  over each file at about 1 MiB per READ; the second epoch came from the page cache. ~~2,247
  GETATTRs, about one per READ; the cause was not looked into.~~ The 2,247 GETATTRs were
  `strace -yy`'s (2026-10-02, `DESIGN_REVIEW.md` §3.53): the same script untraced sends
  10 for 561 READs, and the abstract 16 for 2,285. 16 OPEN_NOATTR, no CLOSE.
- **The listing** (2026-10-02): the script's `glob` is one `open(O_DIRECTORY)`, `fstat`,
  `getdents64` until empty, and `close` per directory, with no `stat`. It is the optional
  phase `enumerate` of the abstract, on by default as in §1 (`DESIGN_REVIEW.md` §3.54).

**Cuts.** None specific. The `.npz` may be stored uncompressed (`np.savez`) or deflated
(`np.savez_compressed`); only the uncompressed layout has this shape, and the reference dataset
must use it.

**What it stresses.** Bandwidth, and the client's readahead heuristics: a tail read followed by
a jump to the front and a long sequential run is exactly the pattern that makes a naive
readahead window thrash and a good one detect the run late. Under O_DIRECT the wire pattern is
the abstract's `xfer`, which is the intended way to make the wire pattern explicit
(`NAPKIN_MATH.md` §8.B).

**Constructs used.** `lseek` with `END` and with an offset expression over `size(f)`; repeat
counts from file metadata; builder-side helper functions.

---

## 3. Checkpoint write

**Real application.** Two shapes are in use. (a) `torch.save(state_dict, path)` per rank: one
zip archive per rank, written with many small metadata writes and one large write per tensor
storage, **no `fsync`** (durability is whatever `close` gives, which on NFS is a flush plus
COMMIT under close-to-open). (b) `torch.distributed.checkpoint.save` (DCP) with
`FileSystemWriter`: every rank writes `__{rank}_0.distcp`, each write item serialized as a small
`torch.save` stream into that file, `fsync` per file (`sync_files=True`), then a collective
gathers the plan and the coordinator writes `.metadata` via a temp file and `rename`. Both run
inside the training loop, so the loader keeps prefetching while the checkpoint is written.

**Size.** With Adam in mixed precision the state is ≈14 B/param (bf16 weights + fp32 master +
two fp32 moments), so an 8B model is ≈112 GB per checkpoint across the job, ≈14 GB per GPU at
G = 8. The per-rank write-item list is the model's parameter table: FSDP2/DTensor gives one item
per parameter and per optimizer state (≈900 items for an 8B model), each `1/G` of the tensor;
FSDP1 flat-params give a handful of very large items. Both are configuration, not trace.

**DCP per-rank syscall skeleton** (**traced 2026-10-01**, torch 2.14.1; the drafted one had
a guessed 64 KiB of small records per item and no seeks; see "Trace" below):

```
stat(parent); access(parent, W_OK)                      # not modeled
mkdir("ckpt/step_000100", 0777) = 0 | -1 EEXIST          # every rank; the loser then stats the directory
stat("ckpt/step_000100/.metadata") = -1 ENOENT           # is there a checkpoint here already
openat("ckpt/step_000100/__3_0.distcp", O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC, 0666)
fstat; ioctl(TCGETS)=ENOTTY; lseek(0, SEEK_CUR)
for each write item:                                    # torch.save(tensor, stream)
    lseek(0, SEEK_CUR)                                  # tell: the item's offset
    item above the buffer:   write(fd, …, 704); write(fd, …, item_bytes); write(fd, …, 873)
    item within the buffer:  write(fd, …, 704 + item_bytes + 873)
    lseek(0, SEEK_CUR)                                  # tell: the item's length
fsync(fd)
close(fd)
-- collective: gather WriteResults to coordinator (network, not storage) --
rank 0: openat(".metadata.tmp", O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC); fstat; ioctl; lseek(0, SEEK_CUR);
        write(…, meta_bytes); fsync; close;
        stat(".metadata") = -1 ENOENT; rename(".metadata.tmp", ".metadata")
barrier
```

Each item is its own `torch.save` stream: 704 bytes before the storage (zip local headers,
`data.pkl`, padding to 64), 873 after it (version, byte order, central directory, end
record), less the storage's length mod 64 (found 2026-10-01 with §4's third trace: the
record after the storage is aligned to 64, so a 2,096-byte storage has 825 bytes after it;
the abstract writes `$trailer - $item_bytes[t] mod 64`). Python's `BufferedWriter` holds `st_blksize` (1 MiB on the traced mount): an item
larger than that goes to the kernel in one `write`, with its header and trailer as two
small writes around it; a smaller one leaves as one coalesced write. The stream is flushed
at every item, so nothing is coalesced across items.

**Abstract** (DCP shape; inserted into the training loop of §1 or §2):

```
  param ckpt_every = 100
  param items      = 900                         # write items per rank [config]
  param item_bytes = [ … ]                       # per-item bytes, 1/G of each tensor [config]
  param hdr        = 704                         # per item, before the storage (traced)
  param trailer    = 873                         # per item, after the storage, less item_bytes mod 64 (traced)
  param buf        = 1MiB                        # BufferedWriter = st_blksize (traced)
  param meta_bytes = 2MiB                        # .metadata size [measure]; about 217 B per item and rank

  namespace ckpt = objects("ckpt/step_{step:06}/{name}", size = as_written)

  # inside `for step in $steps { … }`, after compute:
  every $ckpt_every {
    barrier(global)                                         # collective before save
    phase("ckpt_write") {
      let dir = file("ckpt/step_{step:06}")
      mkdir(dir, expect = [EEXIST]),
      stat(file("ckpt/step_{step:06}/.metadata"), expect = [ENOENT]),
      let c = file("ckpt/step_{step:06}/__{gpu}_0.distcp"),
      open(c, WRONLY|CREAT|TRUNC|CLOEXEC), fstat(c), ioctl(c, TCGETS, expect = [ENOTTY]),
      lseek(c, 0, CUR),
      for t in $items {
        lseek(c, 0, CUR),
        when ($item_bytes[t] > $buf) { write(c, $hdr), write(c, $item_bytes[t]), write(c, $trailer) }
        else                         { write(c, $hdr + $item_bytes[t] + $trailer) },
        lseek(c, 0, CUR)
      },
      fsync(c), close(c),
      barrier(global),                                      # gather WriteResults
      when (gpu == 0) {
        let m = file("ckpt/step_{step:06}/.metadata.tmp"),
        open(m, WRONLY|CREAT|TRUNC|CLOEXEC), fstat(m), ioctl(m, TCGETS, expect = [ENOTTY]), lseek(m, 0, CUR),
        write(m, $meta_bytes), fsync(m), close(m),
        stat(file("ckpt/step_{step:06}/.metadata"), expect = [ENOENT]),
        rename(m, file("ckpt/step_{step:06}/.metadata"))
      },
      barrier(global)
    }
  }
```

*2026-10-23:* the committed abstract (`dcp_save`) requires `ckpt_every`, `items`,
`item_bytes`, and `meta_bytes`, with the loop's `steps` and `step_time`, which a case gives
(`DESIGN_REVIEW.md` §3.78; `toy-6-items` the traced example, `four-items` the abstract's old
defaults kept as an unsettled case), and `buf` is the `st_blksize` of the `ckpt` namespace, read by a
probe file in its root (contract 0.12).

**Trace (2026-10-01).** `workloads/checkpointing/dcp-save`: `dcp.save` on two ranks (gloo, CPU),
six `DTensor` items of 16 MiB down to 2 KiB per rank, two checkpoints, on the loopback NFS
mount; torch 2.14.1. Reasoning in `DESIGN_REVIEW.md` §3.45.

- **Every call on the shard files and on `.metadata` is in the abstract**, with equal
  counts, equal bytes written (304,138,284), and equal write-size buckets. Largest distance
  0.046, the share of `stat`.
- **Not modeled, 10 of 164 calls:** per rank and checkpoint a `stat` and an `access` of the
  step directory's parent (~~no `access` op;~~ an op since contract 0.42, not added; no handle for a namespace's parent); the `stat`
  of the directory by the rank that lost the `mkdir` (who loses is timing); once in the
  job, the `mkdir` of the absent parent.
- **Each rank is an instance.** With the whole trace as one instance the other rank's
  writes fall between a rank's own and the reuse distance is off by 0.92; with
  `--instance-root` per rank it is equal.
- **On the wire** (an untraced repeat, `mountstats` delta): 294 WRITEs for 304 MB, about
  1 MiB each; 4 COMMITs, one per shard `fsync` (the two `.metadata` fsyncs sent none);
  6 OPEN, 3 CREATE, 2 RENAME, no CLOSE.
- **The writes are not aligned** (704, the item, 873), so the abstract at its traced
  parameters does not run under a `-direct` backend: the runner refuses unaligned direct
  writes, as the kernel would refuse Python's. See Cuts.
- **`torch.save` on one rank** (`save.py --torch-save`, the first variant below) is another
  writer: a C++ stream, `open` without `O_CLOEXEC` and with no `fstat`/`ioctl`/`lseek`, one
  `writev` per tensor of a 64-byte record header and the storage (1,088 bytes before the
  first), small tensors and the central directory in one last `write` (5,373 bytes), no
  `fsync`.

Variants, each a small edit:
- **`torch.save` per rank:** drop `mkdir` and the metadata step, drop `fsync`, the `fstat`,
  the `ioctl`, and the seeks; ~~the per-tensor loop becomes `write(c, $hdr),
  write(c, $item_bytes[t]), write(c, pad)`~~ the per-tensor loop is one `writev` of 64 bytes
  and the storage (traced 2026-10-01; a `write` of `64 + $item_bytes[t]` in the abstract,
  which has no vectored op) with the archive tail once at the end. The measured quantity is then the `close` latency (flush + COMMIT).
- **Asynchronous checkpoint** (`torch.distributed.checkpoint.async_save`): the write runs on a
  background thread while training continues, and the next checkpoint waits for the previous
  one. Expressible as `parallel(1)` forked at the checkpoint step with the join at the next
  `every $ckpt_every` (a `channel(capacity = 1)` between the trainer and a writer sub-actor).
  The loader keeps running in both variants; only the trainer's `compute` overlaps differently.
- **Multiple files per rank** (`thread_count > 1`): `parallel($threads) { … __{gpu}_{i}.distcp }`.
- **Read-back** (revised 2026-09-29; off by default since 2026-09-30): after the final
  barrier, each rank reads its own file back with `read(c, 1MiB)[until_eof]`, under
  `param readback = false`. It is a durability check in the sense that the bytes come back,
  not a content check (content verification is the separate tool, `PROJECT_BRIEF.md` §5), and
  on the writing node it measures the page cache, so a benchmark run leaves it off: the
  restore is the separate §4 run on other nodes (`DESIGN_REVIEW.md` §3.24). Reported as its
  own phase when on.

**Cuts.** The collective (NCCL/Gloo) that gathers the write plan is network, not storage, and
becomes a `barrier`. ~~`O_DIRECT` checkpoint writers (some vendor plugins) are a backend choice,
not an abstract change.~~ **Revised 2026-10-01:** an `O_DIRECT` checkpoint writer is another
application. The traced writer's requests are 704 bytes, the item, and 873 bytes, none
aligned; a writer that uses `O_DIRECT` has to buffer and pad differently, and that call
stream is its own abstract (or this one with `hdr` and `trailer` set to aligned values,
which is then a statement about that writer, not about PyTorch's).

**What it stresses.** Write bandwidth with G concurrent large sequential streams, `fsync`/COMMIT
latency, and the `rename` and `mkdir` metadata path. With buffered writes, how much of the
14 GB the client can absorb as dirty pages before the writer blocks decides the shape of the
stall; with `sync-direct`, each `write` waits for a stable write.

**Constructs used.** `mkdir`, `rename`, `fsync` ops; `expect = [EEXIST]`; `when (gpu == 0)`
(conditional on the actor id, §9.1); parameter arrays; `{step:06}` and `{gpu}` in names;
workload-created `namespace` (§9.7); `phase`.

---

## 4. Checkpoint restore and model load

Two read shapes, distinguished by how many ranks read the same bytes.

**4a. Restore into the same topology** (DCP `load`, or `torch.load` per rank). Each rank reads
`.metadata` (everyone reads the same small file), then its own shard file. With data-parallel
replication whose state is saved once (DDP, HSDP with DCP's deduplication), the `replicas`
ranks that share a shard all read the same file, so each file has fan-in `replicas`; fully
sharded training (FSDP, ZeRO-3) has `replicas = 1`. The files are the ones a `ckpt_write_dcp`
run wrote: the namespaces are declared `input` and the run that reads them may not modify them
(`schema/README.md` V14, `DESIGN_REVIEW.md` §3.24).

**Syscall skeleton, DCP `FileSystemReader`** (**traced 2026-10-01**, torch 2.14.1; the
drafted one had two reads per item, a 1 MiB read of a "zip tail" and one read of the storage
at `item_off + 40`, and no seeks; see "Trace" below). `O` is the item's offset in the shard
file, `L` its length (704 + storage + 873), `tell` is `lseek(fd, 0, SEEK_CUR)`:

```
openat(".metadata", O_RDONLY|O_CLOEXEC); fstat; ioctl; tell; read(fd, 1MiB) = size; close   # every rank
openat("__3_0.distcp", O_RDONLY|O_CLOEXEC); fstat; ioctl; tell
for each read item (one torch.load on a view [O, O+L) of the file):
    lseek(O); tell; lseek(O); tell; tell; read(1MiB)          # the magic: a buffer fill at the item
    tell; tell; lseek(O+L); tell                              # the view's length; the buffer is dropped
    lseek(O); lseek(O); tell; read(1MiB)                      # the magic again
    lseek(O+L-4096); tell; read(1MiB)                         # end record, central directory (and the next item's head)
    tell ×8; lseek(O+236); tell; read(1MiB)                   # the records before the storage
    tell ×5; lseek(O); tell; read(1MiB)                       # data.pkl; the storage's first 1 MiB - 704
    tell ×3; read(storage - 1MiB + 704)                       # the rest of the storage, one read
close(fd)
```

All of it is one Python `BufferedReader` of `st_blksize` under the zip reader: a seek to a
target outside the buffer is an `lseek` and empties it, the next read refills it with 1 MiB
from there, and a seek inside the buffer costs nothing. And the items are not read in file
order: `dcp.load` sorts the state dict's keys, so `layer.10` comes before `layer.2`, while
`dcp.save` wrote them in the state dict's own order. What follows from the two:

- every item is 26 tells; which seeks and fills it costs depends on where the buffer was
  left by the item read before it;
- an item wholly inside the buffer costs nothing else, so a run of small items that lie
  together and are read together is one fill per megabyte;
- an item whose head is in the buffer and whose end is not seeks to its end, back to its
  start, and fills there;
- an item longer than the buffer is the skeleton above, and its storage read leaves the
  buffer empty;
- the item at the end of the file is the exception: a fill that reaches EOF is consumed
  whole by the read that caused it, so the zip reader's six steps back from the end (22, 42,
  98, 561, 727, 857 bytes before it) are six short fills. *2026-12-30:* and so is every item
  longer than the buffer where the buffer is no longer than that 4,096-byte search (`st_blksize` 4096: ext4, XFS,
  tmpfs), whose fill ends at the item's own end: six whole fills, but for an item that ends within 4,096
  bytes of the buffer, where only the steps to before the last fill are (traced with torch 2.13;
  the abstract had them for the last item alone, and the committed script has the rule).

**Abstract** (rewritten from the traces; the buffer's start is carried from item to item
with `bst @ k-1`, §9.5).

```
workload ckpt_restore {
  param items = 900, item_bytes = [ … ], item_off = [ … ]      # [config], in file order, as §3 writes them
  param read_order = [ … ]                                    # [config] place in the file of the k-th item read (top-level keys sorted)
  param replicas = 1                                          # ranks reading the same shard file
  param meta_bytes = 2MiB, restore_step = 100
  param hdr = 704, trailer = 873, buf = 1MiB                  # as §3 writes; BufferedReader = st_blksize
  param rec2 = 236, eocd_scan = 4096, tail_back = [22, 42, 98, 561, 727, 857]   # traced, torch 2.14

  per gpu {
    phase("restore") {
      let m = file("ckpt/step_{restore_step:06}/.metadata"),
      open(m, RDONLY|CLOEXEC), fstat(m), ioctl(m, TCGETS, expect = [ENOTTY]), lseek(m, 0, CUR),
      read(m, $buf)[ceil($meta_bytes / $buf)], close(m),                # no EOF read
      let c = file("ckpt/step_{restore_step:06}/__{gpu div $replicas}_0.distcp"),   # fan-in
      open(c, RDONLY|CLOEXEC), fstat(c), ioctl(c, TCGETS, expect = [ENOTTY]), lseek(c, 0, CUR),
      for k in $items {
        let t = $read_order[k], o = $item_off[t],
            n = $hdr + $item_bytes[t] + $trailer - $item_bytes[t] mod 64,
        let pb = when (k == 0) { -1 } else { bst @ (k - 1) },            # the buffer's start; -1: empty
        let head_in = pb >= 0 and pb <= o and o < min(pb + $buf, size(c)),
        let be = min((head_in ? pb : o) + $buf, size(c)),                # the buffer's end once the head is in it
        let end_in = o + n < be, far = n > $buf, last = o + n == size(c),
        let bst = when (not end_in and far and $hdr + $item_bytes[t] > $buf) { -1 }
                  else when (head_in and end_in) { pb } else { o },
        unless head_in { lseek(c, o) }, tell(c), unless head_in { lseek(c, o) }, tell(c) × 2,
        unless head_in { read(c, $buf) }, tell(c) × 2,
        when (not end_in) {
          when (o + n > be) { lseek(c, o + n) }, tell(c), lseek(c, o), lseek(c, o), tell(c), read(c, $buf),
          when far { lseek(c, o + n - $eocd_scan) }, tell(c), when far { read(c, $buf) },
          when last { for b in $tail_back { lseek(c, o + n - $tail_back[b]), read(c, $buf) } },
          tell(c) × 8, when (far or last) { lseek(c, o + $rec2) }, tell(c), when (far or last) { read(c, $buf) },
          tell(c) × 5, when (far or last) { lseek(c, o) },         tell(c), when (far or last) { read(c, $buf) },
          tell(c) × 3, when (far and $hdr + $item_bytes[t] > $buf) { read(c, $hdr + $item_bytes[t] - $buf) }
        } otherwise { tell(c) × 21 }
      },
      close(c),
      barrier(global)
    }
  }
}
```

*2026-10-23:* the committed abstract (`dcp_load`) requires `items`, `item_bytes`,
`item_off`, `read_order`, `replicas`, `meta_bytes`, and `restore_step`, which a case gives
(`DESIGN_REVIEW.md` §3.78; three traced examples, and `four-items`, the abstract's old defaults
kept as an unsettled case, the checkpoint `dcp_save`'s `four-items` writes at step 100); `buf` is
the `st_blksize` of the `ckpt` namespace and the `.metadata`'s reader is `meta_buf`, the
`st_blksize` of `ckpt_meta`, each read from what the writer's manifest lists (contract 0.12).

**Trace (2026-10-01).** `workloads/checkpointing/dcp-load`: `dcp.load` on two ranks (gloo, CPU)
into `DTensor`s, each rank reading its own shard, on the loopback NFS mount; torch 2.14.1.
Three checkpoints: `mixed`, nine items of 16 MiB down to 2 KiB per rank with small ones
between large ones; `small-last`, the six items §3's kit writes; `name-order`, seventeen
items whose sorted names differ from their order in the file, with runs of small items
longer than the buffer. Reasoning in `DESIGN_REVIEW.md` §3.47 and §3.48.

- **Every call on the shard files and on `.metadata` is in the abstract, with equal counts,
  in all three** (both ranks; `mixed`: 62 reads, 548 seeks, 182,478,566 bytes; `small-last`:
  70 reads, 404 seeks, bytes within 88; `name-order`: 50 reads, 964 seeks, 77,624,078
  bytes). Largest distance 0.004, the share of `stat`.
- **The read order is the sorted names** (of a flat state dict, as these three are; of a nested one, `{"model": …}`,
  the top-level keys are sorted and the rest is read as it stands; 2026-12-31). In `name-order` the reader goes from the second
  item to the eleventh, on to the end of the file, and back to the third. ~~The abstract
  read in file order with four conditions (`held`, `far`, `last`) that looked only at the
  item before~~; the first version of the rewrite matched two traces and could not have
  matched this one. Replaced the same day by `read_order` and the chain (the user's
  direction: mimic what the application imposes, warts and all).
- **Seeks are 87 % of the calls and more.** A large item is 6 reads and 34 `lseek`s, 26 of
  them tells. They cost a system call each and nothing on the wire.
- **The application reads 19 % more bytes than the files hold** (`mixed`): each large item's
  head is read four times and its tail fill runs into the next item. Cold, the server sent
  each byte once: 159 READs for 153 MB, about 1 MiB each, and 1 GETATTR. Warm (the client
  that wrote it): no READ at all, as `runner/REFERENCE.md` §7 found for the draft.
- **Not modeled, 2 calls per rank:** a `stat` and an `access` of the checkpoint directory's
  parent (~~no `access` op;~~ an op since contract 0.42, not added; no handle for a namespace's parent), as in §3.
- **Not exact:** a small item at the end of the file has its zip records up to 48 bytes
  nearer its ends than `rec2` and `tail_back` say (88 bytes over two ranks in `small-last`);
  an item within 4 KiB above the buffer size was not traced.
- **`.metadata` was traced only below one buffer** (2,606 to 6,916 bytes: one read, no EOF
  read). `ceil(meta_bytes / buf)` fills for a larger one is an extrapolation from
  `pickle.load` on the same reader.
- **Reads are unaligned but a `-direct` backend runs them:** the runner rounds a direct read
  out to alignment, as a shim under the application would have to. Such a run is another
  workload than the declared one (§3.48).

**4b. Model load for serving** (Hugging Face `safetensors` shards, vLLM/TGI). Every process
reads the small `config.json`, `model.safetensors.index.json` and `generation_config.json`,
then for **every** shard file: ~~`open`, `read(8)` header length, `read(hdr)` JSON header,
`mmap` the file,~~ `open`, `fstat`, `mmap` and parse the header from the mapping; `open` again,
`fstat`, `mmap` a second time as the tensors' storage, `fadvise(SEQUENTIAL)`, close both
descriptors (**traced 2026-10-01**, safetensors 0.8; see "Trace" below); and touch the byte
range of each tensor it needs. Tensor-parallel rank `tp` needs a `1/TP` slice of each tensor:
contiguous for column-parallel weights, strided for row-parallel ones. The result is that all G
processes read all shards (fan-in G), each touching a different subset of pages.

```
workload model_load {
  backend = mmap                                                # the library maps the shards and never reads (traced)
  param shards = 4, shard_bytes = 5GiB                          # [config]
  param tensors = [ (shard, off, bytes, split, rows, row_bytes) … ]   # table from the index json [config];
                                                # columns referenced as $off[t], $bytes[t], …; tensors_in(s) filters by shard
  param tp = 8
  param configs = 3, config_bytes = 4KiB                        # the small JSON files (traced: 832, 5,701, 203 bytes)

  dataset model  = files("model/model-{id:05}.safetensors", count = $shards,
                         size = const($shard_bytes), seed = 0x5eed_da7c)
  dataset config = files("config/config-{id}.json", count = $configs,
                         size = const($config_bytes), seed = 0x5eed_da7d)

  per gpu {
    phase("load") {
      for i in $configs {                                       # json.load(open(…))
        let j = file(config, i),
        stat(j), open(j, RDONLY|CLOEXEC), fstat(j), ioctl(j, TCGETS, expect = [ENOTTY]),
        lseek(j, 0, CUR), lseek(j, 0, CUR), fstat(j), read(j, size(j) + 1)[until_eof], close(j)
      },
      for s in $shards {
        let f = file(model, s),
        stat(f),
        open(f, RDONLY|CLOEXEC), fstat(f), read(f, 8), read(f, $hdr_len[s]), close(f),   # the header's mapping
        open(f, RDONLY), fstat(f), fadvise(f, 0, size(f), SEQUENTIAL),                   # the tensors' mapping
        for t in tensors_in(s) {
          when ($split[t] == column) {
            read(f, offset = $off[t] + (gpu mod $tp) * $bytes[t] / $tp, $bytes[t] / $tp)
          }
          when ($split[t] == row) {
            for r in $rows[t] {                                   # strided: one piece per row
              read(f, offset = $off[t] + r * $row_bytes[t] + (gpu mod $tp) * $row_bytes[t] / $tp,
                   $row_bytes[t] / $tp)
            }
          }
        },
        close(f)
      },
      barrier(global)
    }
  }
}
```

Run with `--posix mmap`, each `read(f, off, len)` becomes a populate of that range and the
kernel's fault-around decides the RPC sizes, which is the point of having the backend: the
abstract states what the application touched, the run reports what went over the wire.

**Added 2026-09-30.** The builder form has a third `split`, `full`: norms and biases are
replicated, and every rank reads them whole. The table is a parameter file built from the real
shards by `aeiou-params safetensors` (`schema/README.md` §8); the five-tensor defaults in the
script are a stand-in. Shards are modeled at the largest shard's size (`shard_bytes`), and the
dataset pattern is ~~`model-{id:05}.safetensors`~~ `model/model-{id:05}.safetensors` since 2026-10-01 (the names are the dataset's, not the model's).

*2026-10-23:* the committed abstract requires the model's shards (`shards`, `shard_bytes`,
`hdr_len`), its tensor table, and the deployment's `tp`, which a case gives (`DESIGN_REVIEW.md`
§3.78; the five-tensor stand-in is the unsettled case `five-tensors`); `configs` and
`config_bytes` stay defaults.

**Trace (2026-10-01).** `workloads/model-loading/safetensors-load`: `AutoModelForCausalLM.from_pretrained`
on a local directory of five safetensors shards (GPT-2 shape, random weights, 437 MB) on the
loopback NFS mount; safetensors 0.8.0, transformers 5.18, torch 2.14.1 on CPU. Reasoning in
`DESIGN_REVIEW.md` §3.47. ~~**The choices other than the backend are not yet confirmed by the user.**~~ **Decided 2026-10-02:** the user confirmed the choices that need no GPU; the tensor table and the copy's thread count wait for one (`DESIGN_REVIEW.md` §3.54).

- **The library issues no `read` on a shard.** `safe_open(framework="pt")` maps the file
  read-only and parses the header from the mapping, then opens it a second time, maps it
  privately as the storage every tensor is a view of, calls
  `posix_fadvise(0, size, SEQUENTIAL)`, and closes both descriptors. The drafted `read(8)`,
  `read(hdr)` were never issued. The abstract keeps them, and the tensor reads, as the POSIX
  shape of what the mappings touch, and **declares `backend = mmap`** (contract 0.3, decided
  2026-10-01, `DESIGN_REVIEW.md` §3.48): a run faults the bytes in through a mapping unless
  told otherwise, and a run under `sync` says that it is not the declared workload.
- **Loading touches almost nothing.** `from_pretrained` returns with the weights still
  views of the mapping: cold, 32 READs and 6.6 MB of 437 MB. The bytes arrive when a tensor
  is used or copied to a device. A serving engine copies everything to its GPUs at load,
  which is the case this abstract models; `strace` cannot see it, and no GPU engine was
  traced, so the per-tensor slices of the table remain **[verify]**.
- **The calls around the mappings are in the abstract with equal counts**: 13 opens and
  closes, 16 `fstat`s, 5 `fadvise`s, and the three JSON files (`stat`, `open`, `fstat`,
  `ioctl`, two `lseek`s, `fstat`, a read of size + 1, the EOF read, `close`).
- **Two orders differ.** The application closes the first descriptor after the second open,
  and the second one before any tensor is touched; the abstract closes the first before the
  second open (the runner holds one descriptor per file and actor) and the second after the
  touches (a POSIX read needs the handle; the application's mapping does not).
- **Not modeled, 25 of 33 `stat`s:** the model directory (12 times), the two directories
  above each shard (`realpath`), a second `stat` of two JSON files, and the probe for an
  unsharded `model.safetensors`.
- **On the wire, cold, every tensor copied once** (a stand-in for the move to a device):

  | Who touches | READs | Bytes received |
  |---|---|---|
  | the library, copy with one thread (`touch.py`, `ONE=1`) | 1,648 | 437.8 MB |
  | the library, torch's default parallel copy | 2,629 to 2,848 | 437.9 MB |
  | `aeiou run --posix mmap`, the fitted table | 1,687 | 439.6 MB |
  | `aeiou run --posix sync`, the fitted table | 451 | 445.7 MB |

  The runner's `mmap` backend is within 2.4 % of the library copying with one thread: about
  260 KiB per READ, the 128 KiB readahead window doubled by the `fadvise`. A parallel copy
  faults one tensor from several threads and the windows shrink to about 160 KiB. `sync`
  turns the same touches into 1 MiB READs, which the application never issues.
- **The small files live beside the shards in the real layout**; here they are a dataset of
  their own under `config/`, and the shards moved under `model/`, because each dataset root
  is emptied, generated and checked as a whole (`schema/README.md` V13).

**Cuts.** The JSON header parse and the tensor copies to the GPU are compute; `compute` nodes
can be added per tensor if a trace shows they gate the I/O. Replication of the same read by all
G processes is the real behaviour, not a cut.

**What it stresses.** Same-file fan-in: G clients reading identical bytes at the same moment
tests NFSv4 delegations, server-side caching, and (for pNFS) whether the layout spreads the hot
file. 4b with strided row-parallel slices is a page-fault storm of 4 KiB–64 KiB pieces inside
multi-GiB files. This is the "many ranks read the same files" case the design review asked for.

**Constructs used.** `gpu div dp`, `gpu mod tp` in names and offsets; `file(ds, index)` to
address a dataset file by id; parameter arrays of tuples (a table); `when` on a table entry.

---

## 5. Vector-database search, DiskANN-style (graph index on storage)

**Real application.** DiskANN keeps PQ-compressed vectors in memory and the graph plus
full-precision vectors on storage, one node (vector + neighbour list) packed into 4 KiB sectors
(several small nodes per sector, or several sectors per large node). A query is a beam search:
each round takes up to `beam` unvisited frontier nodes and reads their sectors concurrently
(`io_submit` of `beam` requests, then wait for all ~~**[verify]**~~: traced 2026-10-02, below), then expands. The first rounds
hit an in-memory cache of the nodes nearest the medoid (`num_nodes_to_cache`), so their reads
never reach storage. Search threads run independent queries in parallel.

**Per-query I/O skeleton** ~~**[verify]**: `open(index)` once per thread at startup;~~ (traced:
one `open` with `O_DIRECT` for the process, shared by its threads); per query,
`H` dependent rounds of `beam` concurrent `pread(fd, 4 KiB, off)` at sector-aligned offsets; no
other I/O. ~~Typical totals are 50–150 sector reads per query at L = 100 **[measure]**.~~
Measured on SIFT1M at L = 100, beam 4: 108 sector reads in 28 rounds per query.

**Abstract.** (Rewritten 2026-10-02 from the traces; the draft is in the history of this file.)

```
workload vdb_search_diskann backend libaio {
  param threads = 32, queries = 100_000, beam = 4
  param hops  = empirical([24..30], [1, 135, 536, 269, 47, 9, 2])   # rounds after the two near the entry points
  param entry = hotset(fraction = 2e-7, weight = 1.0)                # the medoids' sectors [config]
  param near  = hotset(fraction = 1e-5, weight = 1.0)                # their neighbours' sectors [config]
  param node_cache = 0, cache_batch = 8                              # sector reads that fill the node cache
  param rerank = 500us                                               # CPU per query, measured
  param nodes = 200_000_000, per_sector = 5, pq_code = 32            # sectors; nodes per sector; PQ bytes

  dataset index = regions(file = "diskann/index.bin", count = $nodes, slot = 4KiB, size = const(4KiB),
                          seed = 0x5eed_da7d)
  dataset pq    = files("pq/pq_compressed-{id}.bin", count = 1, size = $nodes * $per_sector * $pq_code + 8)

  per gpu {
    let c = file(pq, 0), open(c, RDONLY), lseek(c, 0, END), lseek(c, 0, SET), lseek(c, 0, SET),
    read(c, 8191), read(c, 2GiB - 4KiB)[rest], close(c),            # the PQ vectors, through a stream
    let f = file(index), open(f, RDONLY), read(f, 8191), close(f),
    open(f, RDONLY|DIRECT),                                          # one descriptor for every thread
    for cl in $node_cache / $cache_batch {
      parallel($cache_batch) { let n = pick(index); read(f, offset = offset(n), 4KiB) }
    }
    parallel(threads) {
      for q in $queries {
        when ($node_cache == 0) {
          parallel(1)     { let e = pick(index, dist = $entry); read(f, offset = offset(e), 4KiB) }
          parallel($beam) { let s = pick(index, dist = $near);  read(f, offset = offset(s), 4KiB) }
        }
        for hop in draw($hops) {
          parallel($beam) { let s = pick(index); read(f, offset = offset(s), 4KiB) }
        }
        compute($rerank)
      }
    },
    close(f)
  }
}
```

**Trace (2026-10-02).** DiskANN's `PQFlashIndex` through diskannpy 0.7.0 over SIFT1M (degree
64, five nodes to a sector, 200,001 sectors, 13 medoids from a 13-shard build), search list
100, beam 4, on the loopback NFS mount; kit in `workloads/vector-search/diskann-search`, reasoning
in `DESIGN_REVIEW.md` §3.50.

- **Load.** The PQ-compressed vectors (32 MB) are read through a C++ stream: three `lseek`s,
  a read of 8,191 bytes, then the rest in one `read`. The index's first sector is read the
  same way, the file closed, and opened again `O_RDONLY|O_DIRECT`, once for the process.
  `io_setup(1024)` per search thread. Four small files (metadata, PQ pivots, medoids,
  centroids: 8 opens, 9 `stat`s) are not modeled.
- **A round is one `io_submit` and one `io_getevents` that waits for all of it**
  (`io_getevents(ctx, n, n)`), all requests 4,096 bytes at sector offsets.
- **Without a node cache a query is 26 to 32 rounds** (28 in half the queries), 108 sector
  reads. The first round is always one read, of a medoid's sector (13 distinct sectors over
  1,000 queries). The second lands on the medoids' neighbours (661 distinct sectors in
  3,996 reads). From the third on the reads are spread over the whole index: 3,900 or more
  distinct sectors in every 3,996. 97 % of the submits after the first carry `beam`
  requests; the rest carry fewer, because a frontier node may already be held.
- **A cache of 1 % of the nodes holds exactly those two rounds.** With 10,000 nodes cached
  by breadth-first levels from the medoids, queries take 24 to 30 rounds (101 reads), the
  same distribution less two, and no round is concentrated. With 100,000 cached, 25 rounds
  and 87 reads. The draft's `hops` of 3 to 8 was wrong by a factor of five; its
  `cached_hops = 2` was right.
- **The cache's load is sector reads**, eight to a submit, one per cached node, after a few
  hundred to find them: 10,765 for 10,000 nodes, 102,813 for 100,000.
- **diskannpy's default warm-up is larger than the queries.** Its default cache mechanism
  searches the build's sample of the base before the first query: 100,131 searches and 2.7
  million sector reads here, with nothing cached asked for. DiskANN's own
  `search_disk_index` uses the breadth-first load. The abstract models neither default; it
  models the load that is asked for.
- **Wire, 1,000 queries:** DiskANN 108,431 READs without a cache and 112,049 with (load
  included); the abstract under `libaio` 110,080 and 115,588: it issues full rounds.

`hop < 1` ~~(after the cached rounds are removed) puts the hub bias on the first storage round,
where the frontier is still near the medoid; later rounds are close to uniform over sectors,
with the residual popularity skew of the hot set. The exact split is what the locality check
(§7) tunes.~~ The hub bias is the first two rounds and nothing after them (traced); a node
cache removes it.

**Cuts.** In-memory PQ distance computation and the node cache are compute/absent; both are
configuration of the real system. Query popularity (repeated identical queries) is not modeled;
DiskANN has no result cache. Rounds are full: the abstract issues `beam` reads where the
search issues fewer for nodes it holds (1.5 % more reads without a cache, 3 % with 1 %
cached). The query's CPU is one `compute` at its end where the search spends it between
rounds; a `compute` inside the round loop would end the chain that the depth metric counts.
The cache's load picks sectors uniformly where the real one reads the medoids' surroundings.

**What it stresses.** Random 4 KiB reads at a dependency depth of `hops` with fan-out `beam`
per thread: latency-bound, not bandwidth-bound. ~~`--io-backend libaio` is the fidelity reference
here (what DiskANN uses on Linux); `io_uring` and `sync-direct` are the comparison rows.~~
The abstract declares `libaio`, what DiskANN uses on Linux; a run under another backend is
another workload (`DESIGN_REVIEW.md` §3.48).

**Constructs used.** `regions` dataset (§9.6); `parallel` inside `for` inside `parallel`;
~~a `when` expression choosing a distribution by loop index;~~ `pick` with `hotset`; a file handle
bound outside a `parallel` and shared by its sub-actors; a `parallel` of one.

*2026-10-23:* the committed abstract requires the index, named as §7's build names it (`n`,
`dim`, `degree`, `pq_code`, in place of `nodes` and `per_sector`; its sectors derived), the
search's configuration (`beam`, `hops`, `entry`, `near`), the deployment's `node_cache`, the
load (`threads`, `queries`), and the CPU (`rerank`), which a case gives (`DESIGN_REVIEW.md`
§3.78; the billion-point defaults above are no case, the traced `sift1m-nocache` and
`sift1m-cache` the only ones).
*2026-12-30:* a node bigger than a 4 KiB sector is read whole, in one request (`RC6_BUG_LOG.md`
entry 29); the reads above are a sector each.

---

## 6. Vector-database search, IVF (inverted lists on storage)

**Real application.** FAISS `IndexIVF` with `OnDiskInvertedLists`: the coarse quantizer is in
memory; a query selects `nprobe` lists, and each list's codes and ids are read as one contiguous
region of the inverted-lists file (FAISS `mmap`s the file; ~~a prefetch mode issues `pread`s
from a thread pool **[verify]**~~ a pool of prefetch threads touches the mapped lists and
issues no call: traced 2026-10-01, below). List sizes are skewed (imbalance factors of 1.2–3 are common),
and list popularity is skewed because queries follow the data distribution.

**Abstract.** (Rewritten 2026-10-01 from the trace; the draft is in the history of this file.)

```
workload vdb_search_ivf backend mmap {
  param threads = 32, calls = 100_000, batch = 1     # OpenMP slices; queries per slice per call
  param nprobe  = 64, prefetch = 32                   # prefetch threads per slice (traced)
  param list_pop = zipf(s = 0.2)                      # measured on SIFT1M
  param distance = 400us                              # [measure]
  param code_size = 32                                # PQ32; an id is 8 more
  param index_reads = [8192, 512MiB - 8192, 8192, 120KiB, 8192, 16MiB - 8192, 8192]

  dataset lists = regions(file = "ivf/merged_index.ivfdata", count = 1_000_000,
                          slot = $slot_bytes,                  # 256 KiB, a parameter since 2026-12-30; ≥ the largest list
                          size = lognormal(median = 40KiB, sigma = 0.4),   # sigma measured on SIFT1M
                          seed = 0x5eed_da7e)
  dataset index = files("index/populated-{id}.index", count = 1, size = 528MiB + 128KiB + 276)

  per gpu {                                           # one searching process
    let i = file(index, 0), open(i, RDONLY), fstat(i),
    for r in len($index_reads) { read(i, $index_reads[r]) },      # stdio; the last is short
    let f = file(lists), open(f, RDONLY),             # mapped whole
    close(i),
    for q in $calls {
      parallel($threads) {                            # a slice of the batch
        parallel($prefetch) {
          for k in $batch * $nprobe / $prefetch {
            let c = pick(lists, dist = $list_pop)
            let ids = size(c) * 8 / ($code_size + 8)
            read(f, offset = offset(c) + size(c) - ids, ids)      # the ids, at the list's end
            read(f, offset = offset(c), size(c) - ids)            # then the codes
          }
        }
        compute($distance * $batch)                   # the scan
      }
    },
    close(f)
  }
}
```

**Trace (2026-10-01).** faiss-cpu 1.15.1, `IndexIVFPQ` built as `IVF1024,PQ32` over SIFT1M by
the documented route (shard indexes, then `merge_ondisk`), searched with `nprobe = 64` on the
loopback NFS mount; kit in `workloads/vector-search/faiss-ivf-ondisk`, reasoning in `DESIGN_REVIEW.md`
§3.49.

- **`read_index` reads the index file and maps the lists file.** `open`, `fstat`, seven
  `read`s of the 680,212-byte index file (stdio: 8,192-byte fills, and the bulk of each
  large array, the centroids, the codebooks, the table of list offsets, in one direct read
  each), then `open(O_RDWR)`, `mmap(PROT_READ|PROT_WRITE, MAP_SHARED)` of the whole lists
  file, and `close`. No `madvise`, no `fadvise`. Read-only flags exist
  (`IO_FLAG_READ_ONLY`) and are not the default.
- **A search issues no call on the lists file.** The abstract's op counts equal the trace's
  but for the reads through the mapping, which `strace` cannot see.
- **Every probed list is touched whole.** `mincore` after a cold search: every page of every
  list the quantizer selected is resident (693 pages for one query, 2.6 MB), with the
  kernel's read-around on top (1,923 pages resident).
- **Threads.** A `search` call of `n` queries runs `min(OpenMP threads, n)` slices, and each
  slice starts `min(32, its queries × nprobe)` prefetch threads, new at every call, which
  take lists from a queue and sum each list's ids, then its codes, while the slice's thread
  scans.
- **The order within a list matters on the wire.** A list is its codes followed by its ids.
  The first touch lands at the ids, four fifths into the list, and the kernel's read-around
  window, centred on the fault, covers the typical list in one READ: 62 READs for 64 lists.
  Touching each list from its start costs 109.
- **Lists are packed back to back in list order, capacity equal to size** after
  `merge_ondisk`. Sizes on SIFT1M: median 35.9 KB, mean 39.1 KB, largest 176 KB, log-normal
  sigma 0.39 (the draft had 0.9).
- **Popularity is nearly flat on SIFT1M.** Over its 10,000 queries the most probed tenth of
  the lists takes 18 % of the probes; a Zipf fit gives `s` of 0.20 to 0.25 (the draft had
  0.8). Larger lists are probed more (correlation 0.31 at `nprobe` 64), which the abstract's
  independent draws do not carry: a real query reads 5.7 % more bytes than `nprobe` mean lists.

**Cuts.** The real file packs lists back to back; `regions` with fixed slots pads each list to
`slot`, so addresses are spaced differently while sizes and popularity are identical (§9.6). ~~For
`nprobe` random lists out of a million this changes nothing a prefetcher could use; it would
matter only for a scan.~~ Under a mapping the kernel reads around every fault, and in the
packed file what it reads around a list is other lists: on the 40 MB traced file, 20 queries
cost FAISS 435 READs and 37 MiB, and the abstract 770 READs and 94 MiB, where one query costs
62 against about 66 (2026-10-01). The gap is the small file filling up, and it should close
as the lists file grows past what the queries touch; that is not measured yet. The open is
`RDONLY` where FAISS opens read-write (a dataset is read-only, V12). The scan's own touches
are not issued: the prefetch has the same pages. A prefetch thread's lists are a fixed share,
where FAISS's threads take them from a queue. A query's lists are independent draws: no
correlation between consecutive queries (the 20 traced queries probe 607 distinct lists
where independent draws would probe about 730), none between size and popularity.

**What it stresses.** Medium-sized (tens to hundreds of KiB) reads ~~with a Zipf popularity,
so server and client caching are legitimately rewarded~~ with a mild popularity skew; fan-out `nprobe` with no dependency
between the reads, 32 wide per slice. ~~With `--io-backend mmap` it is FAISS's real path.~~
The abstract declares `mmap`, FAISS's own path: page faults, and the client's read-around
policy on a mapping, are what the storage sees.

**Constructs used.** `regions` with a size distribution; `pick` with `zipf`; `size(c)` and
`offset(c)` on a region; nested `parallel`; a parameter array for the index file's reads.

*2026-10-23:* the committed abstract requires the index (`lists`, `code_size`, `list_bytes`,
`index_bytes`, `index_reads`), the search's configuration (`nprobe`, `batch`, `list_pop`), the
load (`threads`, `calls`), and the CPU (`distance`), which a case gives, and derives the prefetch
threads, `min_(prefetch_nthread, batch·nprobe)`, in place of `prefetch = 32` above
(`DESIGN_REVIEW.md` §3.78; the million-list defaults above are no case, the traced
`sift1m-ivf1024-pq32` the only one).

---

## 7. Index build (DiskANN)

**Real application.** Training-shaped. ~~Phases: (1) sample the base vectors for PQ training
(random rows: many small random reads **[verify]**); (2) for each of `K` shards, read the shard's
rows sequentially, build a graph in memory (long compute), write the shard index sequentially;
(3) merge the shard indexes into one graph (sequential read of all, sequential write); (4) write
the disk layout sector by sector (`ofstream` 4 KiB writes, coalesced by the kernel) plus the PQ
files.~~ Phases as traced (2026-10-02, below): PQ training and compression, partition into
overlapping shards, per shard a copy of its rows, a graph build, and two saved files, a
merge, the disk layout, and a sample of the base for the search's warm-up. Single process,
multi-threaded compute; the I/O is one stream per phase.

**Abstract.** (Rewritten 2026-10-02 from the trace; the draft is in the history of this file.
`block_pass` and `load_pass` are the two ways the builder reads the base file.)

```
workload vdb_build_diskann {
  param dim = 128, n = 1_000_000_000, shards = 40, overlap = 2
  param cache = 64MiB, stream = 8191, chunk = 8192, write_alone = 8191, big = 2GiB - 4KiB
  param pq_code = 32, shard_index_bytes = 5GiB, index_bytes = 205GiB, sectors = 200_000_001   # [config]
  param sample_rows = 100_000_000
  param pq_train = normal(60s, 5s), partition_time = normal(90s, 5s), build_time = normal(1800s, 60s)

  dataset base = regions(file = "base/base.fbin", count = $n, slot = $dim * 4, size = const($dim * 4),
                         seed = 0x5eed_da7f)
  namespace tmp = objects("diskann/tmp_subshard-{k}_{part}", size = as_written)
  namespace out = objects("diskann/{name}", size = as_written)

  def block_pass(b) {                             # the 64 MiB block reader
    open(b, RDONLY), lseek(b, 0, END), lseek(b, 0, SET),
    for blk in size(b) / $cache { read(b, $stream), read(b, $cache - $stream) },
    for fill in ceil(size(b) % $cache / row_read) {           # the last partial block, row by row
      read(b, row_read), for row in ceil($stream / ($dim * 4)) { lseek(b, 0, CUR), lseek(b, 0, CUR) }
    },
    close(b)
  }
  def load_pass(b) {                              # the whole file into memory
    open(b, RDONLY), lseek(b, 0, END), lseek(b, 0, CUR), lseek(b, 0, SET),
    read(b, $cache), lseek(b, 0, CUR), read(b, $big)[rest], lseek(b, 0, CUR), close(b)
  }

  per gpu {                                       # one builder; --gpus 1
    let b = file(base)
    phase("pq") {
      block_pass(b), compute($pq_train), load_pass(b),
      write("diskann/pq_compressed.bin", $n * $pq_code + 8 in calls of $big)            # one write
    }
    phase("partition") {
      block_pass(b), block_pass(b), compute($partition_time), load_pass(b),
      for k in $shards { write(tmp(k, "ids"), ids_bytes in calls of $chunk) }
    }
    phase("shard_build") {
      for k in $shards {
        read(tmp(k, "ids"), $stream), read(tmp(k, "ids"), $big)[rest],
        load_pass(b),                                                                # for this shard's rows
        write(tmp(k, "rows"), shard_bytes in calls of row_write),
        read(tmp(k, "rows"), row_read)[all],
        compute($build_time),
        write(tmp(k, "graph"), $shard_index_bytes in calls of $chunk),
        write(tmp(k, "graph.data"), shard_bytes in calls of row_write),              # the rows again
        unlink(tmp(k, "rows"))
      }
    }
    phase("merge") {
      for k in $shards { read(tmp(k, "ids"), whole), read(tmp(k, "graph"), $big)[all] },   # one read each
      for k in $shards { unlink(tmp(k, "ids")), unlink(tmp(k, "graph")), unlink(tmp(k, "graph.data")) },
      write("diskann/mem.index", $index_bytes in calls of $big)                      # one write
    }
    phase("layout") {
      block_pass(b), read("diskann/mem.index", $stream)[all],
      write("diskann/disk.index", $sectors * 4KiB in calls of $cache + 4KiB)
    }
    phase("sample") {
      block_pass(b),
      write("diskann/sample_data.bin", $sample_rows * $dim * 4 + 8 in calls of row_write),
      write("diskann/sample_ids.bin", $sample_rows * 4 + 8 in calls of $chunk)
    }
  }
}
```

(`write(x, N in calls of C)` stands for open, `N / C` writes of `C`, one of the remainder,
close; `shard_bytes` is `overlap · n / shards` rows; `row_write` is `ceil($stream / row)` rows of `$dim * 4`
bytes, or one row of `$write_alone` bytes or more (8191; 1024 under a libstdc++ of before GCC 13), and `row_read` the larger of `$stream` and a row, both since 2026-12-31.)

**Trace (2026-10-02).** `build_disk_index` through diskannpy 0.7.0 on SIFT1M (512 MB of
vectors), degree 64, 20 threads, a memory budget that gives 13 shards; 407 s; kit in
`workloads/vector-search/diskann-build`, reasoning in `DESIGN_REVIEW.md` §3.50.

- **The base file is read whole twenty times** (10.2 GB for a 512 MB file): five passes
  through a block reader and fifteen loads into memory, one of them per shard. The draft
  read it about three times.
- **The block reader** asks for 64 MiB at a time, which reaches the kernel as a stream fill
  of 8,191 bytes and one read of the rest; the last partial block is read row by row
  through the stream: 8,191-byte reads, with two `lseek(0, SEEK_CUR)` per row. Those are
  825,000 of the trace's 1.3 million calls and move nothing. *2026-12-31:* its block is the
  smaller of 64 MiB and the file, so a base of at most 64 MiB is one read a pass, with three seeks and no rows
  (traced, 200,000 × 64); the committed script has it.
- **A load** is a 64 MiB read and then the rest of the file in one `read` (445 MB here; the
  kernel caps a call at 2 GiB less a page, so a larger file takes more).
- **No small random reads.** The PQ sample is taken during a sequential block pass, not by
  seeking to rows.
- **A point goes to two shards.** The 13 shards hold 2.0 times the base (52 to 111 MB each).
- **Per shard:** the ids file read whole, a load of the base, the shard's rows written to a
  file in 8,192-byte calls and read back in 8,191-byte calls, the build, then the graph
  (132 bytes per point) and a second copy of the rows written in 8,192-byte calls, and
  the first copy unlinked. *2026-12-31:* 8,192 bytes are sixteen of these 512-byte rows: the stream is given a row at a time and
  writes whole rows, 9,216 bytes at 384 and 768 dimensions and 12,288 at 1,536 (traced; under a libstdc++ of before GCC 13 a row a call from 1,024 bytes on), and a row longer than its
  8,191-byte buffer (3,072 dimensions) is written and read by itself; the committed script has it.
- **The merge** reads each shard's graph with one `read` and writes the merged graph (205
  bytes per point) with one `writev`; then the temporary files are unlinked.
- **The layout** reads the merged graph back in 8,191-byte calls and writes the disk index
  in calls of 64 MiB plus one sector: thirteen for 819 MB. The draft's 4 KiB writes do not
  occur.
- **Nothing is synced.** No `fsync` on any file.
- **Counts.** Trace against the abstract at the fitted parameters: 176,070 reads against
  176,041, 292,159 writes against 292,414, 825,306 seeks against 825,205; bytes read and
  written within 0.1 %.
- **Wire** (untraced build, 161 s, against `aeiou run --time-scale 0`, 6.5 s of I/O): READ
  491 against 497, the base file once and every later pass from the client's page cache;
  WRITE 3,337 against 3,334 (3.45 GB both); COMMIT 49 against 43; REMOVE 61 against 52;
  OPEN 69 against 57.

**Cuts.** Build compute is hours; `--time-scale` shrinks every `compute` by a factor for
benchmark runs, which is allowed because compute never gates a dependency across actors here.
~~Peak-memory-driven spill behaviour of the real builder is not modeled.~~ The sharded path,
which is that behaviour, is what was traced; a build that fits in memory skips the partition,
shard, and merge phases and is not modeled. Shards are modeled at one size. The builder keeps
every shard's ids file open while it writes them; the abstract writes them one after another.
The layout reads the base and the merged graph and writes the index as one interleaved
stream; the abstract issues the three in turn. Not modeled: the PQ pivots file (132 KB), the
medoids and centroids files, 56 opens that read a file's header, 106 `stat`s.

**What it stresses.** Large sequential read and write streams from one client~~, small random
reads in the sample phase, and a 4 KiB write stream that tests write coalescing~~: 8 KiB
calls on one side and single calls of hundreds of megabytes on the other, twenty reads of
the same file (a client cache as large as the base serves nineteen), and temporary files
written, read back, and unlinked within minutes. This is the
least storage-sensitive of the set; it exists so a VDB submission covers build as well as
search.

**Constructs used.** Sequential loops over phases; ~~`pick` without replacement is not needed
(sample with replacement is what the real code does)~~ a namespace with two fields; `unlink`.

*2026-10-23:* the committed abstract requires the base's shape (`dim`, `n`), the build's
configuration (`shards`, `pq_code`, and the graph's `degree`, from which the disk index's
`sectors` are now derived), its graphs (`shard_index_bytes`, `index_bytes`), `sample_rows`, and
the compute (`pq_train`, `partition_time`, `build_time`), which a case gives (`DESIGN_REVIEW.md`
§3.78; the billion-point defaults above are no case, the traced `sift1m-13-shards` is the
only one).

---

## 8. KV-cache serving (prefix cache offloaded to storage)

**Real application.** An inference engine (vLLM, SGLang) with a KV-cache offload tier
(LMCache, Mooncake Store, SGLang HiCache, Dynamo KVBM) that stores KV blocks on storage keyed by
the hash of the token prefix. Per request: the engine hashes the prompt in fixed-size chunks
(`chunk_tokens` = 16-token vLLM blocks, 64-token HiCache pages, or 256-token LMCache chunks),
looks each chunk up, **reads** the blocks of the longest cached prefix, computes the prefill
for the rest, **writes** the blocks it computed, then decodes and writes the blocks of the
generated tokens too. Hits come from three populations: shared system prompts (a small hot set
present from the start), returning conversations (recency, within one engine when the router
uses session affinity), and cross-engine sharing (a second engine's writes).

**Bytes per token** are configuration: llama-3-8B (32 layers, 8 KV heads × 128, bf16)
= 128 KiB/token, so a 16-token block is 2 MiB and a 256-token chunk is 32 MiB; llama-3-70B
= 320 KiB/token; a DeepSeek-V3 MLA layout ≈ 70 KiB/token. The object granularity is also
configuration: one object per chunk, or one object per chunk per layer (vLLM's
`SharedStorageConnector` writes a `safetensors` file per layer per block **[verify]**, i.e. 32
files of 64 KiB for one 8B block).

**Per-request I/O skeleton** (LMCache local-disk backend; traced 2026-10-02, below; the draft's
`stat` per chunk and its writes during decode do not occur):

```
-- lookup: LMCache's in-memory index; no call --
for each cached chunk the engine no longer holds, all at once from a thread pool:
    openat("kv/{model}@…@{hash}.pt", O_RDONLY|O_CLOEXEC); fstat; ioctl(TCGETS) = ENOTTY; lseek(0, SEEK_CUR);
    read(…, chunk_bytes); close
-- prefill compute for the rest --
for each new whole chunk of the prompt:
    openat("kv/{model}@…@{hash}.pt", O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC); fstat; ioctl = ENOTTY; lseek;
    write(…, chunk_bytes); close
-- decode: no I/O --
```

**Abstract.** The conversation identity is a *chain*: request `r` either continues the
conversation of an earlier request `r − d` or starts a new one (§9.5). Everything about the
conversation (its id, how many tokens it had) is recomputed positionally from the earlier index,
so no history is stored and any request is computable in isolation. (Rewritten 2026-10-02 from
the trace; the draft is in the history of this file. The lengths, the one `reuse` distance,
`keep` in place of `local`, and `context` are from the replay of the same day, "Replay" below.)

```
workload kv_cache_serving {
  param concurrency  = 64                       # request slots per engine ("gpu" = one engine)
  param warm         = 2_000                    # requests per slot before measurement (§9.5)
  param requests     = 20_000                   # per slot, measured
  param chunk_tokens = 256
  param chunk_bytes  = 32MiB                    # 128 KiB/token × 256 [config]; a file is exactly this
  param sys_prompts  = 50                       # hot set, pre-populated by datagen
  param sys_pop      = zipf(s = 1.1)            # [measure]
  param sys_tokens   = 1500                     # median, log-normal sigma 0.3 [measure]
  param sys_local    = true                     # the engine holds the system prompts in GPU memory [config]; false: read when it holds none of the conversation (§3.63)
  param sys_per_slot = false                    # a slot's conversations share the system prompt of its index (an agent's sessions) [config: load]
  param direct       = false                    # LMCache's use_odirect: chunk_read/chunk_write are os.open(O_DIRECT) + the data call (+ fstat before a read), §3.63 [config]
  param reuse        = mixture(0.15: none,      # new conversation: the share of first turns, measured (ShareGPT 0.148)
                               0.85: const(40))                 # requests ago: the conversations a slot has open [config: load]
  param keep         = empirical(0: 91, 1_000_000: 9)           # tokens of a returning conversation still in the engine, one draw per round [config: GPU KV memory]
  param retain       = 5_000                    # requests; older chunks are evicted [config: capacity]
  param context      = 8192                     # tokens; a conversation that would not fit starts anew [config: model]
  param turn_in      = empirical(1, 4, 6, 7, 9, 10, 11, 13, 15, 17, 19, 22, 26, 31, 39, 50, 68, 107, 214, 944)      # new prompt tokens, measured (ShareGPT)
  param turn_out     = empirical(12, 34, 62, 92, 119, 148, 175, 201, 225, 248, 271, 294, 317, 342, 370, 407, 454, 519, 615, 785)   # generated tokens, measured
  param prefill_per_token = 40us, decode_per_token = 12ms       # [measure]
  param prefill_step = 8192                     # tokens per prefill step (vLLM's max_num_batched_tokens); the chunks a step completes are stored after it [config: engine]
  param think        = const(0)                 # ns the client waits before a request [config: load]; AgentX: median 4.8 s, p99 51 min
  param trim         = const(0)                 # tokens the client drops from the end of its conversation before a request [config: load]; AgentX: 3.7 % of turns, mean 32k
  param turns        = const(0)                 # requests a conversation has, drawn at its start; 0: no limit, it ends by `reuse`'s none arm or the context

  dataset  sysp = files("kv/sys/{id:04}/blk_{k:04}", count = $sys_prompts,
                        size = lognormal($sys_tokens × bytes per token, 0.3), chunk = $chunk_bytes,
                        seed = 0x5eed_da80)
  namespace kv = objects("kv/{conv:016x}-{k:04}.pt", size = const($chunk_bytes))     # one flat directory

  per gpu {
    parallel($concurrency) {
      for r in $warm + $requests {                                  # one index space (§9.5)
        let d      = draw($reuse)                                   # none, or requests ago
        let inn    = draw($turn_in), out = draw($turn_out), kp = draw($keep)
        let back   = d != none && d <= r
        let prior  = when (back) { ptoks @ (r - d) + out @ (r - d) } else { 0 }    # its own tokens when its last request ended
        let cont   = back && sysblk @ (r - d) * $chunk_tokens + prior + inn + out <= $context
        let conv   = when (cont) { conv @ (r - d) } else { draw(uniform64) }      # chain
        let sp     = when (cont) { sp @ (r - d) } else when ($sys_per_slot) { file(sysp, slot) } else { pick(sysp, dist = $sys_pop) }
        let sysblk = size(sp) / $chunk_bytes                        # whole chunks inside the system prompt
        let ptoks  = when (cont) { prior }                          # the conversation's own prompt tokens
                     else { size(sp) % $chunk_bytes / bytes per token } + inn
        let stored = ptoks / $chunk_tokens                          # whole chunks only
        let had    = when (cont && d <= $retain) { stored @ (r - d) } else { 0 }
        let held   = when (cont) { min(prior, kp @ (r - (r % d + 1))) / $chunk_tokens } else { 0 }   # whole chunks the engine kept, from the start;
                                                                    # the round's shared draw: the one at the last request of the previous round (§3.57)
        let load   = max(had - held, 0)

        phase(when (r < $warm) { "warm" } else { "serve" }) {
          when (!$sys_local && held == 0) { parallel(sysblk) { chunk_read(file(sp, k)) } }   # the engine lost the system prompt too (§3.63)
          parallel(load)     { chunk_read(file("kv/{conv:016x}-{held + k:04}.pt")) }   # all at once
          compute($prefill_per_token * (stored - had) * $chunk_tokens)
          for k in had .. stored { chunk_write(file("kv/{conv:016x}-{k:04}.pt")) }
          compute($decode_per_token * out)
        }
      }
    }
  }
}
```

(`chunk_read(b)` is `open(b, RDONLY|CLOEXEC), fstat(b), ioctl(b, TCGETS, expect = [ENOTTY]),
lseek(b, 0, CUR), read(b, $chunk_bytes), close(b)`; `chunk_write` the same with
`WRONLY|CREAT|TRUNC|CLOEXEC` and `write`.)

*2026-10-23:* the committed abstracts (`lmcache_local_disk`, `lmcache_shared_fs` and its
reader) require the model's values on its GPU (`chunk_bytes`, `context`, `keep`,
`prefill_per_token`, `decode_per_token`, `prefill_step`), the deployment's (`retain`), and the
load's (`concurrency`, `warm`, `requests`, `reuse`, `turn_in`, `turn_out`, `sys_prompts`,
`sys_tokens`, `sys_pop`), which a case gives (`DESIGN_REVIEW.md` §3.78; the old defaults are the
unsettled cases `chat-64-slots`); the load's features (`think`, `turns`, `trim`, `kind`, the
sub-agent prefixes) stay off by default, and the shared store's `buf` is its `st_blksize`
(contract 0.12). A required `reuse` in the `at` offset is judged when given (contract 0.13).

**Trace (2026-10-02).** vLLM 0.30.0 with LMCache 0.5.5 (`LMCacheConnectorV1`, `local_disk` on
the loopback NFS mount, `local_cpu` off), Qwen2.5-0.5B (12,288 bytes of KV per token), GPU KV
memory limited to 96 MiB; 8 conversations of 5 turns round-robin from one client, 2 system
prompts; kit in `workloads/kvcache/lmcache-local-disk`, reasoning in `DESIGN_REVIEW.md` §3.51.

- **No lookup reaches storage.** LMCache's index is in memory: no `stat`, no `access`, no
  directory read. The whole trace on the cache directory is 47 chunk writes, 47 chunk
  reads, and a `stat`, `mkdir`, `stat`, `statfs` of the directory at start.
- **A chunk is a file of exactly `chunk_bytes`** (3,145,728 here), no header, in one flat
  directory, named `{model}@{world}@{worker}@{hash}@{dtype}.pt`: no directory per
  conversation, no `mkdir` per request.
- **One `write`, one `read`**, each inside Python's `open`: `openat`, `fstat`,
  `ioctl(TCGETS)` failing `ENOTTY`, `lseek(0, SEEK_CUR)`, the data call, `close`. No
  `fsync`, no temporary name, no `rename`.
- **Only whole chunks of the prompt are stored, at prefill.** A 661-token first prompt
  stores 512 tokens; the next turn's prompt (958 tokens, which includes the first reply)
  stores the third chunk. The trailing partial chunk and the tokens being generated are
  not written; a reply reaches storage as part of the next turn's prompt.
- **Chunks shared by hash.** The two system prompts' first chunks were written once each
  and hit by the other conversations (`LMCache hit tokens: 256`).
- **Reads happen only for what the engine lost.** vLLM's own prefix cache serves a
  returning conversation while its blocks are in GPU memory; LMCache reports
  `need to load` for the rest. 13 of 32 returning requests loaded, 1 to 5 chunks each,
  usually without the system prompt's chunk (1,024 tokens retrieved of 1,280 hit); the
  first two turns loaded nothing, presumably because the GPU memory was not yet full.
- **A request's chunks are read at once**: four `read`s issued within a millisecond from
  four pool threads. Writes come from two threads, after the prefill.
- **On the wire** (an untraced repeat on the same day, `mountstats` delta, 47 chunks stored
  and 47 read back): WRITE 141, COMMIT 47, OPEN 47, GETATTR 35, and **no READ**. Per chunk
  that is three WRITEs of the mount's 1 MiB, one COMMIT at the close, and one OPEN; the open
  for the read back adds none, and no CLOSE was sent during the load. The 148 MB the
  application read never left the client: the chunks were still in its page cache from
  their own writes. `aeiou run` at the fitted parameters, 48 chunks stored and 88 read
  back: WRITE 144, COMMIT 48, OPEN 48, GETATTR 46, no READ, the same three numbers per
  chunk (the GETATTR counts differ by 11, not examined). So this workload on one client
  with memory to spare measures the write path only. The reads reach the server when the
  chunks have left the client's cache: a store larger than the client's memory, or a
  second engine or a restarted one in front of a filled store. Neither was measured.
  Decided 2026-10-02: the cold reader is a second run over the first run's namespace after
  `--drop-caches` (`DESIGN_REVIEW.md` §3.51); ~~not built yet~~ built the same day, on
  another LMCache backend, because this one has no reader ("The shared store", below).

**Replay (2026-10-02).** The same server under a replay of public conversations (ShareGPT,
`replay.py` in the kit), which is what the lengths, the share of new conversations, and
what the engine keeps were waiting for; reasoning in `DESIGN_REVIEW.md` §3.56.

- **What the dataset gives.** 50,142 conversations once the file's overlapping parts are
  joined, 49,699 of them alternating human and gpt. Over 26,996 turns (Qwen tokenizer):
  6.7 turns per conversation (median 3, p90 15, p99 62), so first turns are 0.148 of
  requests; a user turn has a median of 18 tokens and a mean of 81 (p90 140, p99 1,226);
  a reply a median of 260 and a mean of 284 (p90 558, p99 782). 85 % of conversations fit
  4,096 tokens, 94 % fit 8,192. These are the defaults above.
- **What it does not give.** When the turns were sent: the dataset has no timestamps, so
  how many conversations are open at once, and with it the lag from a store to its load,
  is a parameter of the load (`reuse`'s distance). And system prompts (`sys_tokens`,
  `sys_pop` stay **[measure]**).
- **The load.** 300 requests, 8 conversations open and served in turn, a context of 4,096
  tokens, replies generated to the dataset's lengths: 80 conversations, 58 ended, 14 cut
  by the context. 370 chunks stored (1.1 GB), 755 loaded.
- **The engine keeps the start of a conversation.** vLLM frees a request's blocks tail
  first into one LRU queue. Of 220 returning requests the engine held the conversation
  whole in 37, the system prompt and nothing more in 147, a part in 28, nothing in 8; the
  chunks loaded are the store's hits less the whole chunks held, in all 300 requests.
  That is `keep`: a draw of the tokens still held, counted from the start. A threshold in
  requests (`local`) cannot say it.
- **One distance.** A distribution of distances lets two requests continue the same
  earlier one; the second then rewrites the first's chunks (99 rewrites in 348 writes,
  fitted to a load with distances 1 to 35), which the real store never does. With one
  distance every request has at most one continuation and no chunk is written twice, in
  the trace and in the abstract.
- **Against the trace** at the parameters `fit.py` takes from the run's logs
  (`fitted.params.json`): 370 chunks stored against 382 (355 to 389 over eight seeds) and
  755 loaded against ~~633 (621 to 781)~~ 596 (587 to 781). ~~`aeiou-trace compare
  --judge`: one row outside, the reuse distance of the reads, 0.274 against 0.271 allowed
  (six rows before the replay). The trace's loads come in bursts, because the open
  conversations share the engine's memory and lose it together; the abstract draws `keep`
  per request.~~ The trace's loads come in bursts, because the open conversations share
  the engine's memory and lose it together; since 2026-10-02 the abstract draws `keep`
  once per round of the open conversations (`kp @ (r − (r mod d + 1))`, the draw at the
  last request of the previous round; `DESIGN_REVIEW.md` §3.57), and the loads per round
  of eight spread as the trace's do (standard deviation 13.1 against 13.9; 9.8 with a draw
  per request). `aeiou-trace compare --judge`: **accepted**, no row outside (one before,
  the reuse distance of the reads, 0.274 against 0.271 allowed; six before the replay).

**AgentX (2026-10-02).** A second load, agentic coding sessions, fitted from a public corpus
rather than a replay: SemiAnalysis's InferenceX AgentX traces (`semianalysisai/cc-traces-
weka-062126` on HuggingFace, Apache-2.0; `agentx.py` in the kit; reasoning in
`DESIGN_REVIEW.md` §3.59). 393 Claude Code sessions, 98,827 requests, each with a timestamp,
a think time, the reply's length, and the prompt's 64-token KV blocks as hash ids, so the
reuse structure is in the file and the fit needs no server.

- **What it gives.** A prompt of 219k tokens on average (p90 651k; the corpus caps it at
  990,016), growing by a median 1,728 tokens per turn; ~~10,391 chains, 8,138~~ 10,079
  chains, 7,762 of them one side call and the sessions of hundreds of turns (median 65,
  longest ~~1,190~~ 1,519); ~~3.7 %~~ 3.9 % of continuing turns edit the end of the context (a
  mean of 32k tokens dropped); 43 % of requests are sub-agents', sharing ~~27,648~~ 29,696
  tokens of system prompt and tools with their session (2026-10-15: a session's chunks keyed
  by model, as LMCache keys them, `DESIGN_REVIEW.md` §3.59); a
  think time of median 4.8 s and p99 51 minutes. Four parameters came of it: `turns`,
  `prefill_step`, `trim`, `think`.
- **What it does not give.** `keep` (no engine behind the proxy) and the call sequence,
  which is the kit's `strace` of §3.51; `replay_agentx.py` is the replay for both, not run
  yet. The reply's tokens are not all kept (thinking), so the chain grows by 108 % of the
  corpus's.
- **Against the corpus's own chunk accounting** (`agentx.reference.json`, a store that never
  evicts): 14.4 chunks stored per request against the abstract's 15.4 to 15.6; 840 hit
  against 784 to 850 (seeds 1 and 2), at `--turn-bins 100`; the hit count moves with that
  resolution because the abstract's longest conversations reach the context and are cut.

Notes on the shape:
- The `warm` prefix of the index space exists so that `conv @ (r − d)` has something to reach
  back to when measurement starts; its writes populate the cache, its statistics are discarded.
  A chain that reaches an index below 0 is a new conversation by definition.
- Eviction is an input (`retain`), as `GRAMMAR_OPTIONS.md` §5.3 requires: a conversation older
  than `retain` requests is a miss, the engine recomputes, and the blocks are rewritten under
  the same names (real caches re-store on miss). No simulated cache exists in the runner.
- ~~Decode-time writes are folded into the tail of the write loop; a finer model writes one block
  every `chunk_tokens × decode_per_token` during decode, which is a `for` with a `compute`
  inside and needs nothing new.~~ LMCache writes nothing during decode by default (traced;
  `save_decode_cache` is an option). Generated tokens are counted into the next turn's prompt.
- `files_per_chunk > 1` wraps each block access in `for l in $files_per_chunk` with `/l_{l:02}`
  appended to the name.

**The shared store (2026-10-02): `kv_cache_shared` and `kv_cache_shared_reader`.** The
reader that the wire counts above call for cannot be an engine on the local-disk backend.
Restarted on a filled directory that backend found nothing: its index is in memory and its
chunk names come from Python's per-process hash, and with the hash seed fixed
(`PYTHONHASHSEED=0`, the same names) it still truncated and rewrote all 47 chunks and read
none it had not written. LMCache's backend for a store that engines share is `remote_url:
fs://…`, and it was traced twice on the loopback NFS mount with the 40 requests above: an
engine on an empty store, then a restarted engine on the filled store, sent the same
requests byte for byte (`chat.py --save`, `--replay`). Kit in `workloads/kvcache/lmcache-shared-fs`,
reasoning in `DESIGN_REVIEW.md` §3.52.

- **The store is the directory.** No index: a lookup is one `stat` per whole chunk of the
  prompt, in order, ending at the first chunk that is missing (one `ENOENT` per request on
  an empty store, none on a filled one). The draft's `stat` loop was this backend.
- **A chunk file is a 28-byte header and the chunk** (3,145,756 bytes here), written as
  `<name>.tmp` with two `write`s (28, then the chunk) inside Python's `open`, and renamed
  to `<name>.data`. No `fsync`, no `stat` before the store.
- **A load is two reads**: Python's buffered reader fills its buffer for the header (1 MiB,
  the mount's `st_blksize`) and reads the rest (2,097,180) into the chunk's memory.
- **What is loaded is exact**: the chunks the store has for the prompt, less the whole
  chunks the engine still holds in GPU memory (all 80 requests, from LMCache's log). On an
  empty store the store has what earlier turns wrote, so an engine that still holds the
  conversation loads nothing. On a filled store it has every whole chunk of the prompt,
  the new ones included: the reader loads those where the writer computed and stored them.
- **The reader writes nothing.** 91 loads and 168 lookups, against the writer's 47 stores,
  47 loads, and 161 lookups.
- **Two abstracts from one script** (`workloads/kvcache/lmcache-shared-fs/lmcache_shared_fs.py`): the same
  request stream, with the store empty (a namespace) or filled (`input`, V14). The reader
  is run with the writer's `--seed`, `--gpus`, and parameters; the conversation ids are
  positional draws at the same sites in both, so the reader names the chunks the writer
  left. ~~Another seed fails on its first lookup.~~ The namespace is declared `same_run`
  (contract 0.4, V15): a reader with another seed, instance count, or parameter value is
  refused before the gate, with the differences named.
- **Against the traces** at the fitted parameters:

  | | writer trace | `kv_cache_shared` | reader trace | `kv_cache_shared_reader` |
  |---|---|---|---|---|
  | chunks stored (`rename`) | 47 | 48 | 0 | 0 |
  | chunks loaded | 47 | 88 | 91 | 136 |
  | `stat` | 161 | 168 | 168 | 176 |

  The differences are those of the local-disk row: one more chunk stored (replies shorter
  than the fitted 100 tokens), a `stat` of the system prompt's chunk in every request
  where the first use of each prompt misses, and `local = 7`, which loads every returning
  conversation whole while the traced engine still held the first turns. `local = 8`
  gives 0 and 32 loads; the traces lie between. (The synthetic load of 40 requests, with
  the abstract as it was then.)
- **Under the replay** (2026-10-02, the committed traces; 300 requests, the reader sent
  the writer's replies), abstract at seed 1 and over four seeds:

  | | writer trace | `kv_cache_shared` | reader trace | `kv_cache_shared_reader` |
  |---|---|---|---|---|
  | chunks stored (`rename`) | 370 | ~~381~~ 387 (364 to 389) | 0 | 0 |
  | chunks loaded | 755 | ~~632 (632 to 780)~~ ~~595~~ 699 (595 to 781) | 1,124 | ~~950 (950 to 1,111)~~ ~~902~~ 1,018 (902 to 1,113) |
  | `stat` | 1,418 | ~~1,336~~ 1,464 (1,336 to 1,480) | 1,564 | ~~1,499~~ 1,622 (1,499 to 1,631) |

  (2026-12-04: contract 0.40 named the abstract's draws by their bindings, so seed 1 drew anew; its
  new counts lie within the ranges the seeds gave before.)

  The engine on this backend stored, held, and loaded exactly what the engine on local
  disk did. `--judge`: ~~two rows outside for the writer (the reuse distance of the reads,
  as on local disk, and the distance from a file's header write to its chunk write, which
  other threads' calls separate in 231 of 370 stores) and one for the reader (the same
  reuse distance); seven and four before.~~ with `keep` drawn once per round (§3.57,
  2026-10-02) one row outside for the writer, the distance from a file's header write to
  its chunk write, which other threads' calls separate in 231 of 370 stores, and the
  **reader accepted**; two and one before, seven and four before the replay. The traced
  reader never held a reply of its own,
  since its history was the writer's, and loaded about one chunk more per conversation it
  otherwise held whole; a real second engine holds its replies, as the abstract does.
- **On the wire** (`mountstats`; the store evicted from the client's cache between the
  two runs with `fsync` and `POSIX_FADV_DONTNEED` per file, for want of root):

  | | writer, vLLM | writer, abstract | reader, vLLM | reader, abstract |
  |---|---|---|---|---|
  | WRITE / COMMIT / RENAME | 188 / 47 / 47 | 192 / 48 / 48 | 0 | 0 |
  | READ | 4 | 0 | 188 | 192 |
  | OPEN | 48 | 48 | 0 | 0 |
  | LOOKUP | 40 | 44 | 0 | 0 |
  | GETATTR | 39 | 51 | 37 | 46 |

  (vLLM's columns are from an untraced repeat, 2026-10-02. The first version of this table
  was taken during the `strace -yy` capture and had 235 WRITEs, 133 and 141 GETATTRs, and
  47 OPENs for the reader; the tracer adds those, `DESIGN_REVIEW.md` §3.53.)

  Four READs per chunk file, each file once: the reader's 91 loads (286 MB asked for)
  cost the server 47 files (148 MB), the client's cache serving a chunk's later loads.
  ~~Not explained: the server's fifth WRITE per chunk (the abstract sends four), and the
  GETATTR counts, where vLLM sends about one per `stat` and the runner far fewer.~~ Neither
  reader sent an OPEN because the same client still held the writer's
  delegations; a reader on another client has none.

**Cuts (stated).**
- **Cross-engine sharing.** A block written by engine A and read by engine B is a hit only
  because of timing (§5.3 of `GRAMMAR_OPTIONS.md`, R21). Not modeled in this shape. If a trace
  shows it matters, add a statistical term: a fraction of "new" conversations instead draw a
  conversation from a pre-populated shared namespace written by `datagen` (a hit by
  construction), or run a barrier-separated two-phase variant. *2026-10-02:* the two-run
  form exists for the backend that shares (`kv_cache_shared`, then `kv_cache_shared_reader`
  over its namespace); two engines on one store at the same time are still not modeled.
- **Lookups are metadata.** Real LMCache keeps an in-memory index and only touches storage for
  data; ~~the `stat` loop models a shared-filesystem backend with no index. Keep or drop per the
  system being modeled; it doubles the op count, so the choice must be stated.~~ the `stat` loop
  is gone (2026-10-02): the traced backend issues none. The backend with no index is
  `kv_cache_shared`, from its own trace.
- ~~**What the engine holds is a threshold in requests** (`local`), where the real one is GPU
  memory in bytes.~~ ~~**What the engine holds is drawn per request** (`keep`, 2026-10-02),
  where the real one is GPU memory shared by the open conversations: the draws of
  neighbouring requests are independent, the engine's are not.~~ **What the engine holds is
  drawn once per round of the open conversations** (`keep`, later on 2026-10-02, §3.57):
  the GPU's memory is one state for all of them, so when it runs short they all load in the
  same round. The round's draw is `kp @ (r − (r mod d + 1))`, the draw at the last request
  of the previous round, under the `at` rule as widened in contract 0.5. The system
  prompts' chunks are read only with `sys_local = false` (the traced engine lost them in 8
  of 220 returns), and then only when the engine holds none of the conversation (2026-10-07,
  the AgentX replay: it held the system prompt and some of the conversation, or neither;
  `DESIGN_REVIEW.md` §3.63).
- **Conversations are served in turn** (one `reuse` distance). Real users return after
  lags of every length; a second distance forks conversations ("Replay", above).
- **The system prompts are a dataset** with a directory to itself (V13), where LMCache keeps
  them beside the other chunks and writes them at their first use: two fewer writes in the trace.
- **One chunk per file is LMCache's layout.** vLLM's own connectors and other tiers differ
  (`files_per_chunk` of the draft); they are other traces.
- Router behaviour (session affinity) is assumed perfect; imperfect affinity is a smaller
  `reuse` hit fraction, i.e. a parameter.

**What it stresses.** Write-then-read with a lag measured in minutes, a hot set that every
engine reads continuously, multi-MiB whole-object reads and writes with an open/close per
object~~, and a `stat` storm if lookups go to storage~~. Client-side caching of the hot set is a
legitimate win and the workload rewards it; the `retain` window sets how much storage-side
capacity matters.

**Constructs used.** `@` (positional evaluation at an earlier index) and the chain recurrence
it enables (§9.5); `none` in a mixture; `stat` and `expect = [ENOENT]`; a workload-created
`namespace`; arithmetic on drawn values in `compute`; `phase` chosen by an expression.

---

## 9. Constructs the exercise surfaced

Each item is a proposed addition or refinement to the semantic model of `GRAMMAR_OPTIONS.md`
§2 and §5.2. None weakens the invariants: every value is still a pure function of
`(seed, actor, site, loop indices)`, producers stay finite, and the op multiset is fixed before
the run.

**Decided 2026-09-30.** All nine are accepted: §9.1–§9.5, §9.8, and §9.9 as written; §9.6
with the naive slot layout and no slot-group refinement; §9.7 with the constraint stated there
on `as_written`. §9.5 replaces `recent(site, d)` in `GRAMMAR_OPTIONS.md` §5.2. Each has a node
or an expression form in the AST schema (`schema/README.md` maps them). Reasoning in
`DESIGN_REVIEW.md` §3.18.

### 9.1 Conditionals on the actor id

`when (gpu == 0)` (§3), `gpu div dp` and `gpu mod tp` in names and offsets (§4). The guardrail
in §4 of `GRAMMAR_OPTIONS.md` allows conditionals on loop indices, epoch, and parameters; the
actor id is a static property of the actor and belongs on that list. It does not introduce
timing dependence. **Proposal:** add `actor id` to the allowed operands, with integer
arithmetic (`div`, `mod`, `+`, `*`).

### 9.2 `until_eof` includes the terminating read, and short reads are expected there

Python's `readall` and PIL's decoder both issue a read that returns fewer bytes than requested,
and then one that returns 0. `NAPKIN_MATH.md` §8.D treats short reads as run failures, which is
right for a mid-file read. **Proposal:** `read(f, len)[until_eof]` issues reads of `len` until
the known size is exhausted, and the verifier checks each returned count against the size from
the dataset definition, not against `len`. Any other read must return exactly `len`. Ops on the
verifier's view: expected bytes, not requested bytes.

### 9.3 `expect = [errno…]` on any op

`ioctl(TCGETS)` returns `ENOTTY` for every file (§1); `mkdir` with `exist_ok` returns `EEXIST`
on every rank but one (§3); `stat` for a cache lookup returns `ENOENT` on a miss (§8). This is
the fail-soft op of `GRAMMAR_OPTIONS.md` §5.3, generalized. The listed errnos are counted per
op site and reported; any other error, or a listed error where the abstract needed success, is a
run failure. The fingerprint hashes the op, not its result, so `expect` does not affect it.

### 9.4 Offsets and repeat counts as expressions over dataset metadata

`read(f, offset = size(f) − 22, …)` for the zip tail (§2), `offset(c)` and `size(c)` for a
region (§5, §6), and `item_off[t]` from a parameter array (§4). The current model has
`size(f)` and `until_eof`; **proposal:** allow integer expressions over `size(f)`, `offset(r)`,
parameters, parameter arrays, and loop indices wherever an offset or a count is expected. For
archive layouts (`.npz`), the helper functions `member_off`/`member_len` are expressions the
generator and the abstract share: `datagen` writes members whose proportions are parameters, so
the abstract computes their offsets from `size(f)`.

### 9.5 `x @ i`: evaluate a binding at another index of its loop, and chains

`recent(site, d)` from `GRAMMAR_OPTIONS.md` §5.2 refers to the object drawn `d` iterations ago.
Writing the KV-cache abstract showed two things. First, the natural primitive is one level down:
`x @ i` is the value binding `x` takes at index `i` of its enclosing loop, for any binding whose
definition is positional. `recent(x, d)` is `x @ (r − d)`. Second, the reference must be
*recursive* for the model to be self-consistent: request `r` continues the conversation of
request `r − d`, but that request may itself have been a continuation, and the blocks it wrote
carry the conversation's original id. So `conv` is defined by a recurrence,

```
conv @ r  =  when (cont @ r) { conv @ (r − d @ r) } else { fresh draw at r }
```

which terminates because the index strictly decreases, and is still a pure function of the
position: evaluating it walks the chain, one hash per link, with no stored history. The same
recurrence gives `total @ r` (how many blocks the conversation had) and therefore the hit
length, without a separate `hit_len` distribution: hit length is *derived*, which is what makes
the reads land on blocks that were actually written. Costs: `--dry-run` evaluation of one
request is O(chain length) rather than O(1), bounded in practice by the reuse distribution's
tail, and `conv @ i` for `i < 0` is defined as a fresh draw, which is why the `warm` prefix of
the index space exists.

**Proposal:** replace `recent(site, d)` in §5.2 with `x @ i` plus the rule that a binding may
refer to itself at a strictly smaller index. The validator checks that every self-reference
decreases the index (syntactically: the index expression is `i − e` with `e ≥ 1`).
**Decided 2026-09-30**; `recent` is gone from the model. AST form: `{at: {ref: x, index: e}}`.
Since contract 0.5 (2026-10-02) the rule covers every binding of the same loop body and `e`
may be an expression provably `≥ 1`, such as `r mod d + 1` (`schema/README.md` V3,
`DESIGN_REVIEW.md` §3.57).

### 9.6 `regions`: a dataset of fixed-slot regions inside one file

*2026-10-13: the paper language here is unchanged, but in the AST (contract 0.8) a `regions`
dataset is `layout: array, access: indexed`, a `files` dataset `layout: whole`, `chunked`,
or `compound` (`DESIGN_REVIEW.md` §3.72; `schema/README.md` §2).*

DiskANN's index, FAISS's inverted lists, and a raw vector file are one file with many
addressable pieces. Modeling each piece as a file would change the op pattern (an open per
piece). Modeling them as computed offsets needs each region's offset to be computable in O(1),
which a size *distribution* prevents (prefix sums are a per-region table). **Proposal:**
`regions(file, count, slot, size, seed)`: region `c` starts at `c × slot`, has `size(c)` drawn
from the distribution capped at `slot`, and `datagen` writes it there, leaving the slot's tail
unwritten (sparse) or padded. The read sizes and popularity match the real system; only the
address spacing differs, which matters for scans and not for random probes. When `size` is
constant (sectors, rows), `slot = size` and the layout is exact.

**Decided 2026-09-30, with the naive layout kept deliberately.** The tail of each slot is left
unwritten and the filesystem is assumed to handle unwritten ranges the ordinary way (delayed
allocation lays the written regions out contiguously; extents break at holes of a block or
more, a bounded metadata cost rather than a per-read one). A slot-group layout (K regions per
group, prefix sums computed on the fly) was considered on 2026-09-29 to shrink the slack and the
size cap, and declined: real HDF5 and NetCDF files with alignment already contain unwritten
ranges, and the simpler layout is easier to reason about. The one thing to watch: capping
`size(c)` at `slot` truncates the request-size distribution, which is an acceptance metric
(`PROJECT_BRIEF.md` §6 item 14); revisit if a trace shows the tail matters.

### 9.7 `namespace`: workload-created objects without a count

Checkpoints and KV blocks are created by the run, named positionally, with no fixed count and
sizes known only from the writes. **Proposal:** `namespace n = objects(pattern, size)`, where
`size = as_written` for objects the run creates, or a constant. Its objects are not in any
manifest; the runner's startup check confirms the directory exists and is writable. Written
content for these objects is generated positionally from the workload's namespace seed and the
hash of the path, with the same dedupe/compression controls as `datagen` (`PROJECT_BRIEF.md`
§5; no block headers, revised 2026-09-29). Op-count computability holds because every loop over
a namespace is bounded by a drawn or parameterized count.

**Decided 2026-09-30, with one constraint: object sizes are never observed, only computed.**
`size = as_written` read literally would mean the runner records how many bytes each object
received, which is per-object state and a dependence on history; it would also make a read of
the object depend on which writer ran first. The accepted meaning is narrower. Every `write` to
a namespace object has a length that is a positional expression (a constant, a parameter, a
parameter-array element, a drawn value, or arithmetic over these and loop indices), so the
object's size is the sum of those lengths in the sequence that created it, and is computable
at the creator's position without I/O. A reader at the *same* position (the read-back of §3,
same handle binding) may use `until_eof`, which the runner resolves from that sum. A reader at
a *different* position (a KV block written by request `r − d`, read by `r`) states its length
from the same expression the writer used, reached through `@` if it involves drawn values, or
declares the namespace with a `size` expression instead of `as_written`. `fstat` on a
namespace object is issued when the application issues it, and its result is checked
structurally when the size is computable and ignored otherwise; it is never consumed by the
abstract. The validator rule: `until_eof` on an `as_written` object requires the read to use
the handle binding that the creating writes used.

A related small addition for *datasets*: `chunk = c` on a `files` dataset realizes each file of
the size distribution as `ceil(size / c)` block objects named by the pattern's `{k}`, so a
chunked prefix cache pre-populated by `datagen` (the system prompts of §8) is declared with the
same pattern the workload's own writes use, and `chunks(f)` is computable from the dataset seed.

### 9.8 `phase("name")` and `dirs(ds)` / `readdir`

Startup enumeration, warm-up, the checkpoint write, and read-back verification must be
reported separately from the training or serving steady state. `phase` is a statistics label
carried by every op inside it; it has no effect on execution or on the fingerprint (it is not
hashed). `dirs(ds)` enumerates the directories a file pattern generates (computable from the
pattern and the count), and `readdir(d)[until_end]` issues `getdents64` until exhausted. These
make the ImageFolder walk expressible; whether the walk belongs in CLOSED is for the WG.

### 9.9 `when` as an expression selecting a distribution

`pick(index, dist = when (hop < 1) { $hot } else { uniform })` (§5). Choosing a distribution by
loop index is already implied by conditionals on indices; stating it as an expression form
keeps the abstract short. No new semantics.

### 9.10 Checked, no change needed

- Fan-in reads (§4) need only actor-id arithmetic in names.
- Asynchronous checkpointing (§3) is `parallel` plus a `channel(capacity = 1)`.
- A file handle bound outside `parallel` and used inside it (§5, §6) is a binding-scope rule
  the VM needs anyway.
- `--time-scale` for the index build (§7) is a run parameter that divides every `compute`; it
  is legal because no compute gates a cross-actor dependency.
- Mixtures with a `none` outcome (§8) are a distribution over an option type; the builder can
  represent this as a `choose` with a null branch.

---

## 10. Builder-form check (Option D)

The small-file abstract of §1 in the Python builder of `GRAMMAR_OPTIONS.md` Option D, to
confirm the builder covers what the paper form uses.

```python
from aeiou import Workload, lognormal, KiB, MiB, ms

w = Workload("train_small_files")
P = w.params(batch=32, workers=8, prefetch=2, steps=500, sync_every=1,
             step_time=105 * ms, hdr_read=1 * MiB, enumerate=False)
train = w.dataset("train", pattern="train/{id div 1300:05}/img_{id:09}.jpg",
                  count=50_000_000, size=lognormal(median=110 * KiB, sigma=0.45),
                  seed=0x5eed_da7a)

with w.actor("gpu") as gpu:
    with gpu.when(P.enumerate), gpu.phase("enumerate"):
        with gpu.loop("d", train.dirs()) as d:
            gpu.open(d, "RDONLY|DIRECTORY"); gpu.readdir(d, repeat="until_end"); gpu.close(d)

    with gpu.loader("batches", workers=P.workers, prefetch=P.prefetch,
                    batches=P.steps, ordered=True) as worker:
        with worker.loop("j", P.batch):
            f = worker.consume(train)
            worker.open(f, "RDONLY|CLOEXEC")
            worker.fstat(f)
            worker.ioctl(f, "TCGETS", expect=["ENOTTY"])
            worker.lseek(f, 0, "CUR")
            worker.read(f, P.hdr_read, repeat="until_eof")
            worker.close(f)

    with gpu.phase("train"), gpu.loop("step", P.steps) as step:
        gpu.take("batches")
        gpu.compute(P.step_time)
        with gpu.every(P.sync_every):
            gpu.barrier("global")

w.write("train_small_files.ast.json")
```

The KV-cache chain (§9.5) in builder form, to check that a self-referencing binding is
expressible without Python evaluating it:

```python
with slot.loop("r", P.warm + P.requests) as r:
    d    = slot.draw("d", P.reuse)                       # Draw node; may be `none`
    cont = (d != None) & (d <= r)                        # Expr node
    conv = slot.let("conv", when(cont, slot.ref("conv").at(r - d), slot.draw("conv0", uniform64())))
    prev = slot.let("prev", when(cont, slot.ref("total").at(r - d), 0))
    ...
```

`slot.ref("conv").at(r - d)` builds an `At` node whose index is `r − d`; the builder rejects
an `At` on a binding of the same loop body (the one being defined included) unless the index
expression is provably smaller than the loop index (here `d ≥ 1` when `cont` holds; `r mod d
+ 1` qualifies since contract 0.5), which is the validator rule of §9.5 applied at
construction time. Everything else in §1–§8 (`when`, `phase`, `regions`, `namespace`,
parameter arrays, `expect`) is a node type plus a builder method; nothing needs Python to run
the workload.

---

## 12. Container workloads (added 2026-09-30)

Three workloads over container datasets, written straight in builder form (no paper form;
the shapes are the loaders' and the format classes carry the readers' protocols,
`GRAMMAR_OPTIONS.md` §6, `DESIGN_REVIEW.md` §3.28):

- **`train_stream_tfrecord`, `train_stream_parquet`** (`workloads/input-pipeline/stream/tfrecord/tfrecord_stream.py`,
  `PROJECT_BRIEF.md` §6 item 15): the tf.data shape, and HF `streaming=True`, Ray Data, DALI
  over shards. The input pipeline shuffles the shard list and interleaves `cycle` shards; each
  is streamed whole by its reader library; the training loop takes a shard every
  `per_shard / batch` steps. `consume` over a `stream` dataset draws shard ids. Cuts: decode
  CPU is one `compute` per shard; the shuffle buffer and in-shard batch boundaries are
  application memory. What it stresses: large sequential reads (TFRecord: positioned 256 KiB
  reads; Parquet: `fadvise(WILLNEED)` readahead then multi-MiB `pread`s), few opens.
- **`train_map_hdf5`** (`workloads/input-pipeline/map/hdf5/hdf5_map.py`): a DataLoader whose
  `__getitem__` opens the container holding sample `i`, reads row `i` through libhdf5's
  sieve, and closes it. Cut: an open-file cache (the per-item open is the fork-safe shape).
  What it stresses: an open, eight small metadata reads, and one 192 KiB positioned read per
  sample across many 96 MiB files.

Capture for these: `tf.data` and `pyarrow` pipelines on an NFS mount of the target class
(`strace -f -e trace=%file,%desc`), compare the per-shard syscall sequence with the class's
protocol, and fit `xfer`, `cycle`, `decode`, and `per_shard`.

*2026-10-22* (`DESIGN_REVIEW.md` §3.78): none of the three is traced yet. Their job and GPU
values (and `samples`, the submission's scale) have no default; the values the defaults held,
placeholders, are each mechanism's one case of kind `unsettled` (`rgb256-rows`,
`imagenet-rows`, `imagenet-records`), until the capture above (`PROJECT_BRIEF.md` §6 item 36).

## 11. Trace capture plan (to replace [verify] and fill [measure])

One small run per workload on an NFS mount of the target class, one process, a few hundred
iterations, captured with:

```
strace -f --seccomp-bpf -ttt -T -yy -v -e trace=%file,%desc,%network,%process,io_setup,io_submit,io_getevents,io_pgetevents,io_destroy -o trace.txt <command>
nfsstat -c > before.txt; <run>; nfsstat -c > after.txt; cat /proc/self/mountstats
```

| Workload | Command to trace | What to read off the trace |
|---|---|---|
| §1 small files (**traced 2026-10-01**, §1 "Trace") | PyTorch DataLoader + ImageFolder, `num_workers=2`, 200 steps | per-file syscall sequence and order; `read` length argument (`st_blksize` on NFS); whether the EOF read occurs; wire ops per file from `nfsstat` deltas |
| §2 large samples (**traced 2026-10-01**, §2 "Trace") | DLIO `unet3d` reader or `np.load` loop on `.npz` | tail-read offsets; member header reads; chunk size of the member reads; `cd_len`, `lh_len` |
| §3 checkpoint write (**traced 2026-10-01**, §3 "Trace") | `torch.distributed.checkpoint.save` on 2 ranks; `torch.save` on 1 | `mkdir` result per rank; write sizes per item and the coalesced small-record size; `fsync` presence; `.metadata` size and the `rename` |
| §4 restore / load (**traced 2026-10-01**, §4 "Trace"; the fault pattern of a GPU engine still open) | `dcp.load`; `AutoModel.from_pretrained` with `safetensors` | per-item `lseek`/`read` pairs; header read lengths; `mmap` and fault pattern (`perf trace -F` or `/proc/PID/smaps` deltas) |
| §5 DiskANN (**traced 2026-10-02**, §5 "Trace"; a 1M-point index through diskannpy) | `search_disk_index` on a 10M-point index, `beam_width=4` | `io_submit` batch sizes (= beam), rounds per query (hops), offset histogram (hub concentration), node-cache size |
| §6 IVF (**traced 2026-10-01**, §6 "Trace") | FAISS `IndexIVFPQ` with `OnDiskInvertedLists`, `nprobe=64` | list size distribution (from the index), list popularity over a query set, `pread` vs page-fault path |
| §7 index build (**traced 2026-10-02**, §7 "Trace") | DiskANN `build_disk_index` at 1M points | phase boundaries, read chunk sizes, sample-phase read pattern, layout write sizes |
| §8 KV cache (**traced 2026-10-02**, §8 "Trace" and "Replay"; the call sequence with a synthetic load, the distributions with a ShareGPT replay the same day) | vLLM + LMCache with the local-disk or shared-fs backend, a chat replay (ShareGPT) | objects per chunk, object size, `stat` lookups, reuse-distance and prompt-length distributions, hit-length vs derived-length agreement |

(2026-10-02: `%desc` does not include `io_setup`, `io_submit`, `io_getevents`, `io_destroy`; name them for an
application that uses Linux AIO. `--seccomp-bpf` keeps `strace` from stopping a compute-heavy process at
calls it does not trace.)

(2026-10-02, later: take the wire counts from a repeat without `strace`. `-yy` adds about one GETATTR per
READ on NFS and changed the WRITE count of one capture; `-y` and no path decoding do not, but an untraced
repeat needs no such knowledge. `DESIGN_REVIEW.md` §3.53.)

(`%process` added 2026-10-01: `aeiou-trace` follows `clone` to know which threads share
descriptors and which processes are one instance; `builder/REFERENCE.md` §7.)

For each: fit the distributions into the parameter file, run `--dry-run --metrics`, and compare
reuse distance, run length, popularity, request size, dependency depth, and read/write mix with
the same metrics computed from the trace (`GRAMMAR_OPTIONS.md` §5.4). A metric that no parameter
setting can match means the shape is missing a construct, and this document gets a §9 entry.
