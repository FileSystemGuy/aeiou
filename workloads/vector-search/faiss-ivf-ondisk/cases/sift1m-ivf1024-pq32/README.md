# `sift1m-ivf1024-pq32`: an example case of `faiss_ivf_ondisk`

An **example case**: a configuration small enough to trace, chosen to show that the abstract
issues the application's calls; not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

`params.json` (faiss_ivf_ondisk): Fitted to the 2026-10-01 trace of IndexIVFPQ.search over OnDiskInvertedLists: SIFT1M, IVF1024,PQ32, nprobe 64, 20 calls of one query, one OpenMP thread.

Its CPU (`distance`) is not fitted: 0.4 ms a query, the value the abstract's defaults held.

## Characteristics

At 1 replica (`shape.json`, seeds 1 to 3): one process reads a 664 KiB index file in seven reads
and opens a lists file of 1,024 lists (38.3 MiB of lists, median 36 KB), then makes 20 search
calls of one query, each touching 64 lists, ids then codes: 2,572 ops, 2,567 of them reads
(median request 28 KiB), 2 `open`, 2 `close`, 1 `fstat`; 48.9 MiB read, nothing written; 43 %
of the bytes read are re-reads of popular lists.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at
these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side,
[`CATALOG.md`](../../../../CATALOG.md).

## Fidelity

As the mechanism's, plus:

**Kind.** Example, at 1 replica, the count it was traced at.

**Evidence.** The capture of 2026-10-01 (faiss-cpu 1.15.1), verdict `nothing-judged`; `kit/faults.py`
and the index for what the mapping hides.

**Matches.** Every call the trace sees, and 2,560 unseen touches more
(`builder/tests/test_trace.py`).

**Reproducibility.** The fingerprint repeats at one seed; across seeds `stable = false`, `reread`
moving (the re-read share's spread 2.8 points).

**Comparability.** Operation-level, under `mmap`.

**Limits.** The mechanism's; at this small file the slot layout's read-around costs about 1.8 times
the real file's NFS READs over 20 cold queries (764 to 778 against 435; `DESIGN_REVIEW.md` §3.49).

Its parameters hold at 1 replica, the count it was traced at. Captures:

- `captures/2026-10-01/`: `trace.metrics.json`, `trace.tolerances.json`

The mechanism's README (`../../README.md`) has the commands that made them and what was read
off them.

```
aeiou dry-run ../../faiss_ivf_ondisk.ast.json --replicas 1 --params-file params.json
```
