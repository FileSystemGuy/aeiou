# Trace of the real search behind `diskann_search` (2026-10-02)

`ABSTRACTS.md` §11, row 5: DiskANN's `PQFlashIndex` through `diskannpy.StaticDiskIndex`, over
SIFT1M (graph degree 64, 13 build shards, 200,001 sectors of 4 KiB, five nodes to a sector),
search list 100, beam 4, on the loopback NFS mount of `runner/REFERENCE.md` §7. The index is the
one `../diskann-build/kit/build.py` wrote. What was read off the traces is in `ABSTRACTS.md`
§5 and `DESIGN_REVIEW.md` §3.50.

Versions: Python 3.11, diskannpy 0.7.0 (no wheel for 3.12), numpy 1.25.0, Linux 6.18.

```
T='strace -f --seccomp-bpf -ttt -T -yy -v -e verbose=!execve,execveat -s 0 -o'
E="-e trace=%file,%desc,%network,%process,io_setup,io_submit,io_getevents,io_pgetevents,io_destroy"
C=cases/sift1m-nocache                                           # or cases/sift1m-cache; from this directory
$T trace.nocache.txt $E python kit/search.py /mnt/nfs/index query.fbin --queries 1000 --threads 2 --batch
$T trace.cache.txt $E python kit/search.py /mnt/nfs/index query.fbin --queries 1000 --threads 2 \
    --cache 10000 --cache-mechanism 2
aeiou-trace metrics trace.nocache.txt --root /mnt/nfs -o $C/captures/2026-10-02/trace.metrics.json
python kit/hops.py trace.nocache.txt /mnt/nfs/index              # rounds, batch sizes, sector spread
python kit/hops.py trace.nocache.txt /mnt/nfs/index --params "…" --set rerank=500000 > $C/params.json
aeiou dry-run diskann_search.ast.json --replicas 1 \
    --params-file $C/params.json --metrics-json abstract.metrics.json
```

Three things about the capture:

- `%desc` does not include the AIO calls; they are named. `--seccomp-bpf` lets the calls
  that are not traced run at full speed, which a search with OpenMP threads needs.
- `strace` prints the first 32 requests of an `io_submit` unless given `-v`; the 2026-10-02
  traces were taken without it. The searches submit at most `beam`; the node cache's
  breadth-first load submits a whole level at once, and `hops.py` only counts a submit of
  more than 32 requests, by the call's own count, so a trace with `-v` or without reads the same.
- **The trace has no query boundaries.** Without a node cache a query starts at the submit
  of one read of a medoid's sector, and `hops.py` cuts there. With a cache nothing marks
  it, so `search.py` without `--batch` issues a `stat` of `/aeiou-query-mark` between
  queries. `aeiou-trace`'s `--chain-gap-us` found no usable gap under `strace`: the think
  time between rounds and between queries overlap.

`--cache-mechanism 1`, diskannpy's default, searches the build's sample of the base (100,131
queries here, 2.7 million sector reads) before the first query, whatever `--cache` is.
DiskANN's own `search_disk_index` uses breadth-first levels, mechanism 2.

`rerank`, a query's CPU, is in no trace: 0.5 ms is the user time measured over the traced
queries (0.46 to 0.62 ms), given by `--set`. A trace with a node cache never reads the sectors
near the entry points, so `hops.py` fits no `near` from it; `sift1m-cache` gives the uncached
trace's, the same index (`--set 'near={"hotset": …}'`).

`builder/tests/test_trace.py` repeats the two dry runs against the committed metrics.
