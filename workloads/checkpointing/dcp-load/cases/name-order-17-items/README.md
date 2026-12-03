# `name-order-17-items`: an example case of `dcp_load`

An **example case**: a configuration small enough to trace, chosen to show that the abstract
issues the application's calls; not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

`params.json` (dcp_load): Fitted to the 2026-10-01 trace of torch.distributed.checkpoint.load on 2 ranks: 17 items, runs of small ones longer than the buffer, read in name order.

Its parameters hold at 2 GPUs, the count it was traced at. Captures:

- `captures/2026-10-01/`: `trace.metrics.json`

## Characteristics

As the mechanism's (`../../README.md`), at 2 GPUs: each rank restores step 300's checkpoint, 17
items in file order of 16 MiB, six of 256 KiB, three of 2,096 bytes, four of 384 KiB, two of
996,144 bytes, and 8 MiB, read in the sorted order of their names (`layer0`, `layer1`,
`layer10`, ..., `layer16`, `layer2`, ...), with runs of small items longer than the buffer;
`.metadata` 6,916 bytes. Measured (`shape.json`, seeds 1 to 3): 1,030 ops, 964 `lseek`, 50
`read`, 4 each of `open`, `close`, `fstat`, and `ioctl`; 77,624,078 bytes read, nothing
written; read requests medium (median 1 MiB, the fills), 22 % of the bytes read re-read, 0.24
metadata ops per data op.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 2 GPUs, the count it was traced at.

**Evidence.** Its capture, `captures/2026-10-01/` (`dcp.load`, torch 2.14.1, two gloo ranks on
CPU, the loopback NFS mount, cold): its metrics are kept, the raw trace is not, and
`aeiou-trace compare --judge` gives `accepted` (`capture.toml`).

**Matches.** `builder/tests/test_trace.py` holds the abstract at this case's parameters to the
capture: every call with its count (the parent directory's `stat` aside), equal bytes read
(77,624,078), equal read-size buckets, the largest distance within 0.05. It is the case that
checks the name order and the buffer carried from item to item (`DESIGN_REVIEW.md` §3.48).

**Reproducibility.** As the mechanism's: no draws, so the same 1030 ops at any seed
(`shape.json`: `stable`, nothing `moving`), at a 1 MiB `st_blksize`.

**Comparability.** Operation-level, by the fingerprint and the workload id of `case.lock.json`;
an example shows the abstract issues the application's calls and is not a benchmark of a job.

**Limits.** No committed `dcp_save` case writes this checkpoint (the kit did, `kit/load.py
--save`).

## Running it

The mechanism's README (`../../README.md`) has the commands that made them and what was read
off them.

```
aeiou dry-run ../../dcp_load.ast.json --replicas 2 --params-file params.json
```
