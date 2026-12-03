# `sift1m-nocache`: an example case of `diskann_search`

An **example case**: a configuration small enough to trace, chosen to show that the abstract
issues the application's calls; not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

`params.json` (diskann_search): Fitted to the 2026-10-02 trace of DiskANN PQFlashIndex (diskannpy 0.7.0): SIFT1M, degree 64, search list 100, beam 4, no node cache, 1,000 queries over 2 threads.
Its CPU (`rerank`) is not fitted per case: 0.5 ms a query, the traces' user time.

## Characteristics

At 1 replica (`shape.json`, seeds 1 to 3): one process loads a 30.5 MiB PQ file and opens a
781 MiB index of 200,001 sectors `O_DIRECT`, then 2 threads run 500 queries each, every query an
entry round of one 4 KiB read, a round of 4 near it, and 24 to 30 rounds of 4 over the whole
index: 109,840 ops, 109,831 of them reads, 3 each of `open`, `lseek`, `close`; 459.5 MiB read,
nothing written. 23.7 % of the bytes read are re-reads;
the most accessed 1 % of bytes take 5.5 % of the accesses.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at
these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side,
[`CATALOG.md`](../../../../CATALOG.md).

## Fidelity

As the mechanism's, plus:

**Kind.** Example, at 1 replica, the count it was traced at.

**Evidence.** The 2026-10-02 capture without a node cache (diskannpy 0.7.0, 2 threads, 1,000
queries), verdict `accepted`. `hops`, `entry`, and `near` are `kit/hops.py`'s fit of it.

**Matches.** Reads within 2 % of the trace's, the locality rows checked in
`builder/tests/test_trace.py`; 110,080 NFS READs against 108,431 (`DESIGN_REVIEW.md` §3.50).

**Reproducibility.** `stable`, nothing `moving`; the re-read share's spread over the seeds 0.1 %.

**Comparability.** Operation-level, under `libaio`.

**Limits.** The mechanism's: sectors past the entry rounds are uniform picks, not a walk of the
graph (`PROJECT_BRIEF.md` item 81); `rerank` is the measured user time, not fitted.

Its parameters hold at 1 replica, the count it was traced at. Captures:

- `captures/2026-10-02/`: `trace.metrics.json`

The mechanism's README (`../../README.md`) has the commands that made them and what was read
off them.

```
aeiou dry-run ../../diskann_search.ast.json --replicas 1 --params-file params.json
```
