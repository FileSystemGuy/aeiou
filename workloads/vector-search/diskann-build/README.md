# Trace of the real build behind `diskann_build` (2026-10-02)

`ABSTRACTS.md` §11, row 7: DiskANN's `build_disk_index` through diskannpy, over SIFT1M
(graph degree 64, build list 100), with a build memory budget of 0.25 GB so that the builder
partitions the base into shards (13 here), builds each, and merges them: the path a corpus
larger than memory takes. On the loopback NFS mount of `runner/REFERENCE.md` §7. What was read
off the trace is in `ABSTRACTS.md` §7 and `DESIGN_REVIEW.md` §3.50. The index it leaves is
the one `../diskann-search` searches.

## Characteristics

One builder process, one op at a time, over one input file (the base, `n × dim × 4` bytes) and
the files it writes. It reads the base whole about twenty times at 13 shards: five passes through
a 64 MiB block reader (an 8,191-byte stream fill and the rest of each block, then the last partial
block row by row with two `lseek`s that move nothing per row) and loads into memory (one 64 MiB
read, then the rest in calls of at most 2 GiB less a page), one of them per shard; a base of at most 64
MiB in one read a pass. It writes the
PQ file in one call; per shard an ids file, a copy of its rows (read back through the stream),
its graph, and a second copy of the rows, in 8 KiB writes, those of rows the least whole number of rows
that fills the stream's 8,191 bytes (8 KiB at 128 dimensions, 9,216 bytes at 384 and 768, 12 KiB at 1,536
and, a row a call and read back so, at 3,072), or, under a libstdc++ of before GCC 13, a row a call from 256
dimensions on (`write_alone`); the merge reads every ids file and
graph with one call each, writes the merged graph in one, and unlinks the shards' files; the
layout reads the merged graph back and writes the disk index in pieces of 64 MiB and a sector;
then a sample of the base. No `fsync`. Large sequential reads, small sequential writes, the
shards' files read back (all but the second copy of the rows) and deleted, and long compute between phases (PQ
training, partition, a build per shard), which dominates the run's time. What scales it: `n`,
`dim`, `degree`, and `shards` (from the build's memory budget).

Generated: its category's README, [`vector-search`](../README.md), and every case side by side,
[`CATALOG.md`](../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** One example, `sift1m-13-shards`, at 1 replica (one builder); no use case.

**Evidence.** One capture, 2026-10-02: `strace -f --seccomp-bpf` of diskannpy 0.7.0's
`build_disk_index` on SIFT1M (degree 64, build list 100, build memory 0.25 GB so that it shards,
13 shards, 20 threads) over loopback NFS; the trace was not kept, its metrics were.
`kit/params.py` fits the sizes from the trace and the index. Its verdict is `not-accepted`: seven
rows are outside, each with its reason in `trace.tolerances.json` (the run-length histograms
count runs, a third to a half of them the small files and headers not modeled; the traced files
begin with a header, so their 8 KiB writes rewrite the last block of the one before and the
abstract's do not; two reuse distances, cause not isolated). The wire was measured once from the
mount's counters (`DESIGN_REVIEW.md` §3.50). The calls of rows at other dimensions are from six small sharded builds
traced 2026-12-31 (200, 384, 768, 1,024, 1,536, and 3,072 dimensions, 8,000 to 90,000 points, 3 shards; not kept) and the
sources of DiskANN 0.7.0 (a `write` a row) and libstdc++: writes planned within 0.1 % of each build's. Four more (300, 384,
960, and 1,536 dimensions) ran with the stream of GCC 12.3's libstdc++ put in the system's place, the older rule: within 0.1 % too. The compute is not in a trace's metrics.

**Matches.**
- Reads, writes, and `lseek`s issued, and bytes read and written, within 0.1 % of the trace's;
  read and write request sizes, bytes in multi-op read runs, and the share of block reads that
  read a write within 0.01; 14 fewer `unlink`s (13 of files already gone and one of a file it
  does not write) (`builder/tests/test_trace.py`, `test_diskann_build_abstract_matches_the_trace`).
- The wire: 497 / 3,334 / 43 / 52 NFS READ / WRITE / COMMIT / REMOVE against DiskANN's
  491 / 3,337 / 49 / 61 (§3.50).

**Reproducibility.** The abstract draws nothing: its ops are a function of its parameters, the
same at every seed and on every host count and backend (`shape.json`: `stable`, every spread 0).

**Comparability.** Operation-level, under `sync`: the abstract declares no API, and the traced
build's calls are plain `read` and `write`.

**Limits.** The compute is the traced run's under `strace` (PQ training 59 s, partition 91 s, 20
s a shard as an upper bound; the untraced build took 161 s in all), not fitted. Shards are
modeled at one size (traced 52 to 111 MB); streams the builder interleaves are issued in turn;
the files' small headers and probes are not modeled; the unsharded build is not modeled, nor a base
that is not fp32, nor the `mips` metric or `pq_disk_bytes` (`kit/params.py` refuses each). The two
`lseek`s a row of the last partial block are counted by the stream's fill, `ceil(8,191 ÷ row)`
rows each, not by the rows themselves: 165,024 a pass for 164,992 in the case (512-byte rows),
but more where a row is a large part of a fill, 480 for 316 at 1,536 dimensions (500 points, a 1
MiB block); a row longer than a fill is read, and counted, by itself. They move no byte, and at most one block's rows
a pass have them (2026-12-30). A pass's first block is planned as a stream fill and the rest where
the build reads it whole (a base of 77 MB, 2026-12-31). The rows' write size follows the C++
library of the host that builds: `kit/params.py` takes its rule from the trace (`write_alone`) and says so, and a trace
from one host holds for that host's library: one of before GCC 13 (Ubuntu 22.04's, Debian 12's) or a later one. At 128 dimensions, as in the case, and wherever a
row is under 1,024 bytes or over the buffer, the two write alike. The traced base was smaller than the client's memory, so its
twenty reads were one on the wire; a base larger than memory, the case this abstract exists for,
is not measured.

Versions: Python 3.11, diskannpy 0.7.0 (no wheel for 3.12), numpy 1.25.0, Linux 6.18. The
corpus is `ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz`.

```
C=cases/sift1m-13-shards                              # from this directory
python kit/build.py --fbin sift/sift_base.fvecs /mnt/nfs/base/base.fbin
strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%network,%process,io_setup,io_submit,io_getevents,io_pgetevents,io_destroy -o trace.txt \
    python kit/build.py /mnt/nfs/base/base.fbin /mnt/nfs/index
aeiou-trace metrics trace.txt --root /mnt/nfs -o $C/captures/2026-10-02/trace.metrics.json
python kit/params.py trace.txt /mnt/nfs/base/base.fbin /mnt/nfs/index "…" --set pq_train=59000000000 \
    --set partition_time=91000000000 --set build_time=20000000000 > $C/params.json   # the compute: not fitted
aeiou dry-run diskann_build.ast.json --replicas 1 \
    --params-file $C/params.json --metrics-json abstract.metrics.json
```

`--seccomp-bpf` is not optional here. Without it `strace` stops the build's 20 threads at
every system call, traced or not, and the build's k-means spends its time there: the first
attempt had finished two of 32 PQ chunks after 20 minutes; with the filter the whole build
took 407 s. The trace is 1.3 million lines, of which 825,000 are `lseek`s that move nothing
(a C++ stream asked for its position twice per row).

The compute is not in the metrics a trace gives. The `--set` values are the traced run's: PQ
training 59 s and the partition 91 s, and 20 s per shard, the 407 s of the build less those two
over its 13 shards, an upper bound with the merge, the layout, and the I/O in it. `degree` is
read from the disk index's header, a node's bytes as the layout wrote them.

`builder/tests/test_trace.py` repeats the dry run against the committed metrics.
