# `four-items`: a case of `dcp_save`, not measured

Its kind is not settled. `params.json` holds the values `dcp_save`'s defaults held until
2026-10-23, when the job's values and the model's on a GPU became required (`DESIGN_REVIEW.md`
§3.78 points 1 and 4). They are placeholders, not measured: no job stands behind them, and there
is no capture. The abstract's calls were traced on the example case `toy-6-items`, six tensors
saved on two ranks. This case keeps the old configuration in the catalog and gives it a lock to
run until a use case, a real model's checkpoint on an accelerator, replaces it.

Two GPUs (`--replicas 2`): `item_bytes` is each rank's share of a tensor. The mechanism's README
(`../../README.md`) says what the abstract models.

## Characteristics

As the mechanism's (`../../README.md`), at 2 GPUs: five checkpoints, at steps 0, 100, ..., 400
of 500 with 323 ms of compute a step, each rank writing 4 items of 16, 32, 16, and 8 MiB (all
above the 1 MiB `buf`, three `write`s each) and rank 0 a 2 MiB `.metadata`. Measured
(`shape.json`, seeds 1 to 3): 325 ops, 125 `write`, 95 `lseek`, 15 each of `open`, `close`,
`fstat`, `fsync`, `ioctl`, and `stat`, 10 `mkdir`, 5 `rename`; 765,523,560 bytes (730.1 MiB)
written, nothing read; write requests medium (16 MiB), write runs large (64 MiB), 0.6
metadata ops per data op.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../CATALOG.md).

## Fidelity

**Kind.** Unsettled, at 2 GPUs: placeholders that wait for a use case, a real model's checkpoint
on an accelerator (the Llama checkpoints of `PROJECT_BRIEF.md` §6 item 45 (b), not built).

**Evidence.** None of its own: no capture and no job. The calls are the abstract's, traced on
`toy-6-items`; the values are `dcp_save`'s defaults until 2026-10-23 (`DESIGN_REVIEW.md` §3.78).

**Matches.** Nothing is traced at these values. `runner/aeiou/tests/golden.rs` pins the
fingerprint at them with 200 steps, which holds the runner to itself, not to the application.

**Reproducibility.** As the mechanism's: no draws, so the same 325 ops at any seed
(`shape.json`: `stable`, nothing `moving`), at a 1 MiB `st_blksize`.

**Comparability.** Operation-level, by the fingerprint and the workload id of `case.lock.json`;
until a job stands behind it, a result says nothing about any model's checkpoint.

**Limits.** The 2 MiB `.metadata` is a guess (2,602 bytes were traced for 6 items on 2 ranks;
the pickle grows with items, ranks, and names); four items are not a model's parameter table;
`step_time` is a placeholder.
