# `toy-6-items`: an example case of `dcp_save`

An **example case**: a configuration small enough to trace, chosen to show that the abstract
issues the application's calls; not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

`params.json` (dcp_save): Fitted to the 2026-10-01 trace of torch.distributed.checkpoint.save on 2 ranks: 6 DTensor items, 2 checkpoints.

Its parameters hold at 2 GPUs, the count it was traced at. Captures:

- `captures/2026-10-01/`: `trace.metrics.json`

## Characteristics

As the mechanism's (`../../README.md`), at 2 GPUs: two checkpoints, at steps 0 and 100 of 200
with 323 ms of compute a step, each rank writing 6 items of 16 MiB, 32 MiB, 16 MiB, 8 MiB,
512 KiB, and 2,096 bytes (the first four above the 1 MiB `buf`, three `write`s each; the last
two coalesced into one each) and rank 0 a `.metadata` of 2,602 bytes. Measured (`shape.json`,
seeds 1 to 3): 154 ops, 58 `write`, 54 `lseek`, 6 each of `open`, `close`, `fstat`, `fsync`,
`ioctl`, and `stat`, 4 `mkdir`, 2 `rename`; 304,138,284 bytes (290.0 MiB) written, nothing
read; write requests medium (16 MiB), write runs large (64 MiB), 0.52 metadata ops per data op.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 2 GPUs, the count it was traced at.

**Evidence.** The mechanism's one capture, `captures/2026-10-01/` (`dcp.save`, torch 2.14.1, two
gloo ranks on CPU, the loopback NFS mount): its metrics are kept, the raw trace is not, and
`aeiou-trace compare --judge` gives `accepted` (`capture.toml`).

**Matches.** `builder/tests/test_trace.py` holds the abstract at this case's parameters to the
capture: every call on the shard files and `.metadata` with its count, the 10 path calls the
mechanism's README lists aside; equal bytes written and write-size buckets; the largest
distance 0.046, within 0.05.

**Reproducibility.** As the mechanism's: no draws, so the same 154 ops at any seed
(`shape.json`: `stable`, nothing `moving`), at a 1 MiB `st_blksize`.

**Comparability.** Operation-level, by the fingerprint and the workload id of `case.lock.json`;
an example shows the abstract issues the application's calls and is not a benchmark of a job.

**Limits.** `step_time` is not fitted: the kit saves back to back and computes nothing, and the
323 ms is the abstract's default until 2026-10-23. The items are a toy's, not a model's; at
another GPU count `item_bytes` is no longer each rank's share.

## Running it

The mechanism's README (`../../README.md`) has the commands that made them and what was read
off them.

```
aeiou dry-run ../../dcp_save.ast.json --replicas 2 --params-file params.json
```
