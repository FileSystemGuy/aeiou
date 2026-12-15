# `toy-4-ranks`: an example case of `md_workbench`

An **example case**: the size IO500's md-workbench was captured at, small enough to trace. It
shows that the abstract issues IO500's calls. It is not a job anyone runs as a benchmark
(`DESIGN_REVIEW.md` §3.66).

`params.json`: 100 objects a set precreated and 100 items a set a round (`precreatePerSet =
filesPerProc = 100`), and the captured run's signature. Its parameters hold at 4 ranks
(`--replicas 4`), the count it was traced at. Captures:

- `captures/2026-12-14/`: `trace.metrics.json`, `trace.capture.json`

## Characteristics

As the mechanism's (`../../README.md`), at 4 ranks on one host.

- Measured (`shape.json`): 100,097 ops, 29.76 MiB read and 44.64 MiB written.
  - 20,000 `open`, `lseek`, and `close`.
  - 12,000 `write` and 12,005 `unlink`; 8,000 `read` and 8,004 `stat`.
  - 43 `mkdir` and 45 `rmdir`, IO500's setup and cleanup among them.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 4 ranks on one host.

**Evidence.** Its capture of 2026-12-14: IO500 81c4196 `--mode=extended` with IOR's md-workbench
e4e4578, `mpirun -np 4`.

**Matches.** `compare --judge` gives `accepted`: 31 rows within tolerance, 0 outside, none not
judged (`capture.toml`, held by `builder/tests/test_trace.py`).

**Reproducibility.** As the mechanism's: the same 100,097 ops at any seed.

**Comparability.** Operation-level, by the fingerprint and `case.lock.json`'s workload id. At this
size a phase lasts well under a second.

**Limits.** As the mechanism's. At 4 ranks the neighbour r ± (d + 1) of set d wraps several
times over the ranks.
