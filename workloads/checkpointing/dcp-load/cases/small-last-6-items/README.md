# `small-last-6-items`: an example case of `dcp_load`

An **example case**: a configuration small enough to trace, chosen to show that the abstract
issues the application's calls; not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

`params.json` (dcp_load): Fitted to the 2026-10-01 trace of torch.distributed.checkpoint.load on 2 ranks: the 6 items dcp_save's kit wrote (the last one small).

Its parameters hold at 2 GPUs, the count it was traced at. Captures:

- `captures/2026-10-01/`: `trace.metrics.json`

## Characteristics

As the mechanism's (`../../README.md`), at 2 GPUs: each rank restores step 100's checkpoint, 6
items in file order of 16 MiB, 32 MiB, 16 MiB, 8 MiB, 512 KiB, and 2,096 bytes, the last two
below the 1 MiB buffer, so the file ends in a small item and its six short fills; `.metadata`
2,606 bytes. Measured (`shape.json`, seeds 1 to 3): 490 ops, 404 `lseek`, 70 `read`, 4 each of
`open`, `close`, `fstat`, and `ioctl`; 184,615,112 bytes read, nothing written; read requests
medium (median 14 MiB), 18 % of the bytes read re-read, 0.17 metadata ops per data op.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../CATALOG.md).

## Fidelity

**Kind.** Example, at 2 GPUs, the count it was traced at.

**Evidence.** Its capture, `captures/2026-10-01/` (`dcp.load`, torch 2.14.1, two gloo ranks on
CPU, the loopback NFS mount, cold): its metrics are kept, the raw trace is not, and
`aeiou-trace compare --judge` gives `accepted` (`capture.toml`).

**Matches.** `builder/tests/test_trace.py` holds the abstract at this case's parameters to the
capture: every call with its count (the parent directory's `stat` aside), equal read-size
buckets, the largest distance within 0.05; bytes read 88 over the trace's 184,615,024, since a
small last item has its zip records 44 bytes nearer its ends than `rec2` and `tail_back` say.

**Reproducibility.** As the mechanism's: no draws, so the same 490 ops at any seed
(`shape.json`: `stable`, nothing `moving`), at a 1 MiB `st_blksize`.

**Comparability.** Operation-level, by the fingerprint and the workload id of `case.lock.json`;
an example shows the abstract issues the application's calls and is not a benchmark of a job.

**Limits.** The 88 bytes above. The checkpoint is the one `dcp-save`'s `kit/save.py` writes: its
items and offsets are those `dcp-save/cases/toy-6-items` writes at step 100, its `.metadata`
2,606 bytes against that case's 2,602 (two saves). File order is name order here, so the
items are read front to back.

## Running it

The mechanism's README (`../../README.md`) has the commands that made them and what was read
off them.

```
aeiou dry-run ../../dcp_load.ast.json --replicas 2 --params-file params.json
```
