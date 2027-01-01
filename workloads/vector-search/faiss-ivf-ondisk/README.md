# Trace of the real search behind `faiss_ivf_ondisk` (2026-10-01)

`ABSTRACTS.md` §11, row 6: FAISS `IndexIVFPQ` with `OnDiskInvertedLists`, `nprobe = 64`, over
SIFT1M (`IVF1024,PQ32`: 1,024 lists, 40 bytes per vector, a 40 MB lists file) on the loopback
NFS mount of `runner/REFERENCE.md` §7. What was read off the trace is in `ABSTRACTS.md` §6 and
`DESIGN_REVIEW.md` §3.49.

## Characteristics

Read-only, two files. The index file (centroids, codebooks, the table of list offsets) is read
once at load through stdio, in the seven read lengths the trace gives. The lists file holds every
inverted list, a list its codes then its ids, and is mapped whole; the abstract places a list in
a slot of one file (`slot_bytes`, 256 KiB unless a case gives another; it must hold the longest
list, the runner warning of one it cuts), sizes drawn from a log-normal over the lists. A search call cuts its
batch into one slice per OpenMP thread, and each slice's `min(32, batch × nprobe)` prefetch
threads touch every byte of the `nprobe` lists each query probes, the ids first, then the codes:
two reads per list, tens of KiB each, at the list's offset, then the scan as CPU. The lists are
picked by a Zipf popularity, so popular lists are re-read across queries. Under `--posix mmap`,
the application's API, the reads are page faults and the kernel's read-around sets the wire's
request size. No metadata past the load. What scales it: `lists`, `list_bytes`, `nprobe`,
`batch`, `threads`, `calls`, and the replicas.

Generated: its category's README, [`vector-search`](../README.md), and every case side by side,
[`CATALOG.md`](../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** One example, `sift1m-ivf1024-pq32`, at 1 replica; no use case.

**Evidence.** One capture, 2026-10-01: `strace -f` of faiss-cpu 1.15.1 `read_index` and 20
`search` calls of one query (`IVF1024,PQ32` on SIFT1M, `nprobe` 64, one thread) over loopback NFS;
the trace was not kept, its metrics were. Its verdict is `nothing-judged`: FAISS issues no call on
the lists file after mapping it, so every data row is unseen (`trace.tolerances.json`). What the
trace cannot show came from the index and the kernel (`kit/faults.py`, `DESIGN_REVIEW.md` §3.49):
the probed lists' offsets and sizes through the Python binding, the pages touched from `mincore`
after a cold search (every page of every probed list resident, on 1, 20, and 200 queries), and the
mount's READ counters. `kit/params.py` fits `list_bytes` and the Zipf `list_pop` from the index
and the 10,000 SIFT queries. (Where every list is probed equally often, as with `--nprobe` at the
list count, it writes a uniform draw in place of the Zipf.) The scan's CPU is in no trace: 0.4 ms, not fitted.

**Matches.**
- Every call the trace sees: each op count but `read` equals the trace's, and the abstract has
  exactly 20 × 64 × 2 reads more, the touches through the mapping
  (`builder/tests/test_trace.py`, `test_ivf_abstract_matches_the_trace_of_faiss_search`).
- The ids before the codes, which moves the first fault: one cold query, FAISS 62 NFS READs and
  7.5 MiB, the abstract 71 READs and 8.7 MiB (§3.49, measured once).

Structural: the load, the slices and prefetch threads, whole lists, ids then codes. Drawn: which
lists a query probes, independently, by the fitted Zipf popularity; each list's size is the
dataset's, fixed by its dataset seed.

**Reproducibility.** The draws are positional: at one seed the op multiset and the fingerprint
repeat on any host count and backend. Across seeds 1 to 3 `shape.json` is not `stable`: the
re-read share (`reread`) moves, its spread 2.8 points.

**Comparability.** Operation-level, under `mmap`. Under `sync` the same ops cost 1,486 NFS READs
and 30 MiB for the 20 queries, no read-around: another workload (§3.48).

**Limits.** Draws are independent: real queries share lists more (607 distinct in 1,280 probes,
about 730 for independent draws) and probe larger lists more (5.7 % more bytes a query); `x @ i`
or a joint distribution could hold that, and the vector-database primitives wait for
`PROJECT_BRIEF.md` item 81. Read-around in the packed real file lands on neighbouring lists, in
the abstract's slots on padding: 20 cold queries, FAISS 435 READs and 37 MiB, the abstract 764 to
778 and 94 MiB (§3.49); it should close on a lists file much larger than a run touches, not
measured. The prefetch threads' queue is a fixed share each; the scan overlaps the prefetch in
FAISS and follows it here; the lists file is opened `RDONLY` where FAISS opens `O_RDWR`; one
small corpus.

Versions: Python 3.12.3, faiss-cpu 1.15.1, numpy 2.5.3, Linux 6.18. The corpus is
`ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz` (168 MB).

```
C=cases/sift1m-ivf1024-pq32                               # from this directory
python kit/mkindex.py sift /mnt/nfs/out                   # train, four shard indexes, merge_ondisk
strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%network,%process,io_setup,io_submit,io_getevents,io_pgetevents,io_destroy -o trace.txt \
    python kit/search.py /mnt/nfs/out sift/sift_query.fvecs --queries 20 --threads 1
aeiou-trace metrics trace.txt --root /mnt/nfs -o $C/captures/2026-10-01/trace.metrics.json
python kit/params.py /mnt/nfs/out sift/sift_query.fvecs trace.txt "…" --queries 20 --threads 1 --set distance=400000 > $C/params.json
aeiou dry-run faiss_ivf_ondisk.ast.json --replicas 1 \
    --params-file $C/params.json --metrics-json abstract.metrics.json
python kit/faults.py /mnt/nfs/out sift/sift_query.fvecs --queries 1 --threads 1
```

FAISS issues no call on the lists file after `mmap`: `strace` sees the seven `read`s of the
index file, the two opens, and the threads (32 per search slice), and nothing of the lists.
`kit/faults.py` supplies what the trace cannot: it drops the lists file from the page cache
(`fsync` and `POSIX_FADV_DONTNEED`, no root), searches, and compares the file's resident
pages (`mincore`) with the pages of the lists the coarse quantizer selected, whose offsets
and sizes it reads from the index; it also prints the mount's NFS READ delta. Every page of
every probed list is resident afterwards, with the kernel's read-around on top.

`kit/params.py` fits the parameter file from the index (list count, code size, the log-normal
fit of list bytes, the Zipf fit of list popularity over the 10,000 SIFT queries) and takes
the index file's read lengths from the trace. It is given the search's own `--queries`, `--threads`,
`--batch`, and `--nprobe`, and turns them into the abstract's: FAISS cuts a call into
`min(threads, batch)` slices, which are the abstract's `threads`, and its `batch` is the queries of
one (2026-12-30). `distance`, the scan time of a query, is in no
trace (the scan reads the lists through the mapping): 0.4 ms, the value the abstract's defaults
held until 2026-10-23, not fitted, given by `--set`. The prefetch threads are the abstract's to
derive, `min(prefetch_nthread, batch × nprobe)`, so `params.py` writes none.

`builder/tests/test_trace.py` repeats the dry run against the committed metrics.
