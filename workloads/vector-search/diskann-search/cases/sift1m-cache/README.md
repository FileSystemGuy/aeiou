# `sift1m-cache`: an example case of `diskann_search`

An **example case**: a configuration small enough to trace, chosen to show that the abstract
issues the application's calls; not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

`params.json` (diskann_search): Fitted to the 2026-10-02 trace of DiskANN PQFlashIndex (diskannpy 0.7.0): SIFT1M, degree 64, search list 100, beam 4, 10,000 nodes cached by breadth-first levels, 1,000 queries from 1 thread.
Its CPU (`rerank`) is not fitted per case: 0.5 ms a query, the traces' user time. `near` is the uncached trace's, the same index.

## Characteristics

At 1 replica (`shape.json`, seeds 1 to 3): one process loads a 30.5 MiB PQ file, opens a 781 MiB
index of 200,001 sectors `O_DIRECT`, and fills its node cache with 10,765 sector reads, eight to a
submit; then one thread runs 1,000 queries, every query 24 to 30 rounds of four 4 KiB reads over
the whole index (the cache holds the entry rounds): 115,416 ops, 115,407 of them reads, 3 each of
`open`, `lseek`, `close`; 481.3 MiB read, nothing written. 22.6 % of the bytes read are
re-reads; the most accessed 1 % of bytes take 2.9 % of the accesses.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at
these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side,
[`CATALOG.md`](../../../../CATALOG.md).

## Fidelity

As the mechanism's, plus:

**Kind.** Example, at 1 replica, the count it was traced at.

**Evidence.** The 2026-10-02 capture with 10,000 nodes cached by breadth-first levels
(`--cache-mechanism 2`; diskannpy 0.7.0, 1 thread, 1,000 queries), verdict `accepted`. `hops`
and `entry` are `kit/hops.py`'s fit of it; `near` is the uncached trace's (the same index), since
a cached search never reads those sectors.

**Matches.** Reads within 4 % of the trace's, the locality rows checked in
`builder/tests/test_trace.py`; 115,588 NFS READs against 112,049, load included
(`DESIGN_REVIEW.md` §3.50).

**Reproducibility.** `stable`, nothing `moving`; the re-read share's spread over the seeds 0.1 %.

**Comparability.** Operation-level, under `libaio`.

**Limits.** The read-after-read reuse distance sits at the edge of its tolerance: the trace's
shorter (p50 80 MiB, p90 192 MiB) than the abstract's uniform picks give (96, 224), outside at two
seeds of eight though the verdict recorded at seed 1 is `accepted` (`PROJECT_BRIEF.md` item 81
(b), found 2026-11-22). The cache's load picks its sectors uniformly where DiskANN reads the
medoids' surroundings; the cache is a count of reads, not a cache statement (item 81 (c)).

Its parameters hold at 1 replica, the count it was traced at. Captures:

- `captures/2026-10-02/`: `trace.metrics.json`

The mechanism's README (`../../README.md`) has the commands that made them and what was read
off them.

```
aeiou dry-run ../../diskann_search.ast.json --replicas 1 --params-file params.json
```
