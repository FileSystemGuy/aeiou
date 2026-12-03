# `unet3d-b200`: a use case of `npy_per_sample`

A **use case**: a real job, the Unet3D training job on an B200, valid at the GPU counts it
declares (`DESIGN_REVIEW.md` §3.66, §3.78, §3.81). Its parameters are two fragments that combine
by agreement: the job's, shared by every accelerator, `../../jobs/unet3d.params.json` (sample
sizes, 4 workers each 2 batches ahead, 500 steps, `samples` 50,000 by default and the
submission's to size), and the model's on this accelerator, `b200.params.json` (batch 7 and
162 ms of compute a step). `case.lock.json` is generated from them by `aeiou-params lock`, never
edited.

## Characteristics

- **Corpus.** 50,000 `.npz` archives at the default `samples`, sizes normal with mean 139.8 MiB
  and standard deviation 65.2 MiB, clamped at 1 MiB: 6.7 TiB in 5 directories.
- **Per replica** (`shape.json`, measured by dry run at 1 replica): 500 steps of batch 7, 3,500
  archives each read whole; 2,520,800 ops, 505,874 reads of 1 MiB, 2,000,906 lseeks, 3,505
  opens, fstats, and closes, 3,500 ioctls, 5 readdirs; 482.1 GiB read, nothing written. Read
  runs of 160 MiB, a whole archive; 0.7% of the bytes read are re-reads (less than one epoch);
  metadata 0.02 ops a data op.
- **Load.** About 0.96 GiB a step against 162 ms of compute: about 6.0 GiB/s a GPU keeps its GPU
  busy (the bytes over the steps' compute, prefetch aside).

The op multiset is the same on all three accelerators: only `step_time`, which the fingerprint
does not cover, differs. The whole abstract at these parameters, in prose: `DESCRIPTION.md`.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Use, at 1 replica (`replicas = [1]` in `case.toml`).

**Evidence.** The calls per archive are the mechanism's, traced 2026-10-01 on the example cases
`npy-140mib` and `npy-8mib` (`../../README.md`). This case's values are not traced: batch and
step time are from the WG's DLIO configuration `unet3d_b200.yaml` (`batch_size`, `computation_time`); the WG took the step time as the H100's 323 ms halved, not measured, and the fragment says so; the sample sizes are the WG's (`record_length_bytes` 146,600,628,
`record_length_bytes_stdev` 68,341,808), provisional since 2026-10-23 until the preprocessed
KiTS19 corpus is measured (`DESIGN_REVIEW.md` §3.81). These are the WG's per-GPU numbers, not
DLIO's I/O, which is not modelled.

**Matches.** As the mechanism's: the per-file call sequence of `np.load` through a DataLoader,
held to the captures by `builder/tests/test_trace.py`. No capture of this job.

**Reproducibility.** As the mechanism's; `shape.json` is `stable` across seeds 1, 2, and 3,
nothing `moving`.

**Comparability.** Operation-level, by the fingerprint and the lock's workload id; the three
accelerators' cases are three workloads by their ids (`runner/aeiou/tests/cases.rs`).

**Limits.** As the mechanism's. The sample sizes are provisional; the step time is the H100's
halved, not measured; the batch is 7 on every accelerator in the WG's numbers. No trace of the
real Unet3D job or of KiTS19's preprocessed corpus stands behind it.

```
aeiou dry-run --case unet3d-b200 --replicas 1
aeiou datagen --case unet3d-b200 --root /mnt/sut/aeiou
aeiou run --case unet3d-b200 --root /mnt/sut/aeiou --replicas 1
```
