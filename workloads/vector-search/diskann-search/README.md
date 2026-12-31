# Trace of the real search behind `diskann_search` (2026-10-02)

`ABSTRACTS.md` §11, row 5: DiskANN's `PQFlashIndex` through `diskannpy.StaticDiskIndex`, over
SIFT1M (graph degree 64, 13 build shards, 200,001 sectors of 4 KiB, five nodes to a sector),
search list 100, beam 4, on the loopback NFS mount of `runner/REFERENCE.md` §7. The index is the
one `../diskann-build/kit/build.py` wrote. What was read off the traces is in `ABSTRACTS.md`
§5 and `DESIGN_REVIEW.md` §3.50.

## Characteristics

Read-only, two files. The index is one file of 4 KiB sectors (a header sector, then whole nodes
packed to a sector, or a node bigger than a sector in whole sectors, read whole in one request, as
`PQFlashIndex` does, by its source and not a trace, 2026-12-30; 200,001 sectors, 781 MiB, for SIFT1M at degree 64); the PQ-compressed
vectors are one file read whole at load. A search process (an actor a replica) loads: the PQ
file through a C++ stream (`open`, three `lseek`s, an 8,191-byte read, the rest in calls of at
most 2 GiB less a page), the index's first 8,191 bytes, then one `O_DIRECT` open of the index
shared by every search thread. A node cache, when configured, is `node_cache` sector reads
eight to an `io_submit`. Then each of `threads` threads runs `queries` queries, a closed loop of
dependent rounds: each round one `io_submit` of `beam` (4) direct reads, each a 4 KiB
sector or a larger node whole, waited for in full. Without a node cache a query's first round is one read of an entry point's sector and its
second `beam` reads near it; then `hops` rounds (24 to 30 on SIFT1M), then the query's CPU
(0.5 ms). At most `threads × beam` reads are in flight; no metadata after the load. Small random
reads, latency-bound; a fifth or more of the bytes read are re-reads of sectors read before. What scales
it: the index (`n`, `dim`, `degree`), `threads`, `queries`, `beam`, `hops`, `node_cache`, and
the replicas.

Generated: its category's README, [`vector-search`](../README.md), and every case side by side,
[`CATALOG.md`](../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** Two examples at 1 replica, `sift1m-nocache` and `sift1m-cache`; no use case.

**Evidence.** Two captures of 2026-10-02: `strace -f --seccomp-bpf` (the AIO calls named) of
`diskannpy.StaticDiskIndex` (diskannpy 0.7.0) searching the SIFT1M index `../diskann-build`
built, search list 100, beam 4, 1,000 queries, over loopback NFS, without a node cache (2
threads) and with 10,000 nodes cached by breadth-first levels (1 thread). The traces were not
kept, their metrics were. `kit/hops.py` fits `hops`, `entry`, and `near` from the trace, cutting
queries at the read of a medoid's sector (or at the search script's `stat` mark with a cache).
Both verdicts are `accepted`. The wire was measured once from the mount's counters
(`DESIGN_REVIEW.md` §3.50). The query's CPU is not traced: 0.5 ms, the user time measured
(0.46 to 0.62 ms).

**Matches.**
- The load and the one shared `O_DIRECT` descriptor; the small files the abstract leaves out
  differ by exactly their counts, and the abstract reads 0 to 2 % more without a cache and 0 to
  4 % more with one, since it always submits full rounds; over 85 % of submits are of 4 in both;
  `aeiou-trace compare` finds the read request sizes, the accesses to the top 1 % of blocks, and
  the first touches per block read at distances of at most 0.001, 0.01, and 0.06 from the
  trace's (its distance between two distributions, 0 for equal and 1 for disjoint)
  (`builder/tests/test_trace.py`, `test_diskann_search_abstract_matches_the_trace`).
- The wire, 1,000 queries: 110,080 NFS READs against DiskANN's 108,431 without a cache, 115,588
  against 112,049 with one, load included (§3.50).

What is structural and what is drawn: the load, the round structure (one, then `beam`, then
`hops` rounds of `beam`), each round's dependence on the one before, and the cache's removal of
the first two rounds are the traced application's. Drawn: each query's round count from `hops`,
the traced distribution; the entry and near sectors from two hot sets whose sizes `hops.py`
fits; every later sector uniformly over the index. The graph is not walked: a round's sectors
are not the neighbours of the round before, so random access is the null model here beyond the
entry rounds.

**Reproducibility.** The draws are positional (seed, actor, site, loop indices): at one seed the
op multiset and the fingerprint repeat on any host count and backend. Across seeds 1 to 3 each
case's `shape.json` is `stable`, nothing `moving`.

**Comparability.** Operation-level, under `libaio`, the backend DiskANN uses on Linux; a run
under another backend is another workload (§3.48).

**Limits.** The graph's locality is not modeled: in `sift1m-cache`'s capture a read's distance to
the read of the same block before it is shorter than the uniform picks give (p50 80 MiB against
96, p90 192 against 224), outside its tolerance at two seeds of eight though the recorded verdict,
at seed 1, is `accepted`. That, a span of a query's rounds, and DiskANN's node cache as a cache
statement wait for `PROJECT_BRIEF.md` item 81 (primitives for the vector database cases, not
designed, after item 83). Also not modeled: rounds shorter than `beam` when a node is held, the
CPU between rounds (one `compute` at a query's end), the cache load's reads of the medoids'
surroundings (picked uniformly), a larger cache's shorter rounds, diskannpy's default warm-up,
and the small files. One corpus of a million points was traced; a larger index is an
extrapolation.

Versions: Python 3.11, diskannpy 0.7.0 (no wheel for 3.12), numpy 1.25.0, Linux 6.18.

```
T='strace -f --seccomp-bpf -ttt -T -y -v -e verbose=!execve,execveat -s 0 -o'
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
