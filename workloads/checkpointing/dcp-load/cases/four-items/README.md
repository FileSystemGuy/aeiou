# `four-items`: a case of `dcp_load`, not measured

Its kind is not settled. `params.json` holds the values `dcp_load`'s defaults held until
2026-10-23, when the job's values and the model's became required (`DESIGN_REVIEW.md` §3.78
points 1 and 4). They are placeholders, not measured: no job stands behind them, and there is no
capture. They are the checkpoint `dcp_save`'s case of the same name writes at step 100
(`../../../dcp-save/cases/four-items`), so a run of that case leaves what this one reads. The
abstract's calls were traced on the three example cases. This case keeps the old configuration in
the catalog and gives it a lock to run until a use case, a real model's restore on an
accelerator, replaces it.

Two GPUs (`--replicas 2`): `item_bytes` is each rank's share of a tensor, every rank its own shard
(`shard_readers` 1). Its name is the save case's too, so `--case` names it `dcp-load/four-items`. The
mechanism's README (`../../README.md`) says what the abstract models.

## Characteristics

As the mechanism's (`../../README.md`), at 2 GPUs: each rank restores step 100's checkpoint, 4
items in file order of 16, 32, 16, and 8 MiB, all above the 1 MiB buffer, and a 2 MiB
`.metadata` read in two fills. Measured (`shape.json`, seeds 1 to 3): 368 ops, 288 `lseek`, 64
`read`, 4 each of `open`, `close`, `fstat`, and `ioctl`; 186,664,966 bytes read, nothing
written; read requests medium (median 14 MiB), 17 % of the bytes read re-read, 0.19 metadata
ops per data op.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../CATALOG.md).

## Fidelity

**Kind.** Unsettled, at 2 GPUs: placeholders that wait for a use case, a real model's restore on
an accelerator (the Llama checkpoints of `PROJECT_BRIEF.md` §6 item 45 (b), not built).

**Evidence.** None of its own: no capture and no job. The calls are the abstract's, traced on
the three examples; the values are `dcp_load`'s defaults until 2026-10-23 (`DESIGN_REVIEW.md`
§3.78), the checkpoint `dcp-save`'s `four-items` writes at step 100.

**Matches.** Nothing is traced at these values. `runner/aeiou/tests/golden.rs` pins the
fingerprint at them (368 ops) and that the seed does not change it, which holds the runner to
itself, not to the application.

**Reproducibility.** As the mechanism's: no draws, so the same 368 ops at any seed
(`shape.json`: `stable`, nothing `moving`), at a 1 MiB `st_blksize`.

**Comparability.** Operation-level, by the fingerprint and the workload id of `case.lock.json`;
until a job stands behind it, a result says nothing about any model's restore.

**Limits.** A `.metadata` of 2 MiB is a guess, and its two fills an extrapolation (`.metadata` was
traced only below one buffer); four items in file order are not a model's parameter table, and
the name order is not exercised.
