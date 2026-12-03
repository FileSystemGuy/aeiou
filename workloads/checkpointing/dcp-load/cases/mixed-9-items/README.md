# `mixed-9-items`: an example case of `dcp_load`

An **example case**: a configuration small enough to trace, chosen to show that the abstract
issues the application's calls; not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

`params.json` (dcp_load): Fitted to the 2026-10-01 trace of torch.distributed.checkpoint.load on 2 ranks: 9 items, small ones between large ones.

Its parameters hold at 2 GPUs, the count it was traced at. Captures:

- `captures/2026-10-01/`: `trace.metrics.json`

## Characteristics

As the mechanism's (`../../README.md`), at 2 GPUs: each rank restores step 200's checkpoint, 9
items in file order of 16 MiB, 512 KiB, 32 MiB, 2,096 bytes twice, 512 KiB, 16 MiB, 2,096
bytes, and 8 MiB, small ones between large ones and a large one last, which is where the buffer
effects were first read off; `.metadata` 3,952 bytes. Measured (`shape.json`, seeds 1 to 3):
626 ops, 548 `lseek`, 62 `read`, 4 each of `open`, `close`, `fstat`, and `ioctl`; 182,478,566
bytes read, nothing written; read requests medium (median 14 MiB), 16 % of the bytes read
re-read, 0.19 metadata ops per data op.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 2 GPUs, the count it was traced at.

**Evidence.** Its capture, `captures/2026-10-01/` (`dcp.load`, torch 2.14.1, two gloo ranks on
CPU, the loopback NFS mount, cold): its metrics are kept, the raw trace is not, and
`aeiou-trace compare --judge` gives `accepted` (`capture.toml`).

**Matches.** `builder/tests/test_trace.py` holds the abstract at this case's parameters to the
capture: every call with its count (the parent directory's `stat` aside), equal bytes read
(182,478,566), equal read-size buckets, the largest distance within 0.05.

**Reproducibility.** As the mechanism's: no draws, so the same 626 ops at any seed
(`shape.json`: `stable`, nothing `moving`), at a 1 MiB `st_blksize`.

**Comparability.** Operation-level, by the fingerprint and the workload id of `case.lock.json`;
an example shows the abstract issues the application's calls and is not a benchmark of a job.

**Limits.** File order is name order here (`kit/load.py` names the items `layer0` to `layer8`),
so the reordering is not exercised; `name-order-17-items` does. No committed `dcp_save` case
writes this checkpoint (the kit did, `kit/load.py --save`).

## Running it

The mechanism's README (`../../README.md`) has the commands that made them and what was read
off them.

```
aeiou dry-run ../../dcp_load.ast.json --replicas 2 --params-file params.json
```
