# Trace of the real writer behind `dcp_save` (2026-10-01)

`ABSTRACTS.md` §11, row 3: `torch.distributed.checkpoint.save` on two ranks (gloo, CPU), a
state dict of six `DTensor`s sharded over the ranks (the FSDP2 shape: one write item per
parameter, half of it on each rank), two checkpoints, written through the loopback NFS mount
of `runner/REFERENCE.md` §7. `kit/save.py --torch-save` writes the same tensors with `torch.save`
on one rank, the variant of `ABSTRACTS.md` §3. What was read off the traces is in
`ABSTRACTS.md` §3 and `DESIGN_REVIEW.md` §3.45.

## Characteristics

Write-only, once every `ckpt_every` steps. After a barrier, every rank (one actor a GPU,
`replicas × tp × pp`) creates its own shard file `ckpt/step_NNNNNN/__{rank}_0.distcp` and
writes it front to back, one `torch.save` stream per write item: an item larger than `buf` is
three `write`s (704 bytes, the item, 873 bytes less the item's length mod 64), one at or below
it a single coalesced `write`, with a `tell` (`lseek(0, SEEK_CUR)`) before and after each; then
`fsync` and `close`. So a checkpoint is G concurrent sequential streams, the large requests the
model's tensor shards (`item_bytes`, 1/G of each tensor) and none of them aligned.

- Metadata per checkpoint: every rank `mkdir`s the step directory (all but one get `EEXIST`)
  and `stat`s `.metadata` expecting `ENOENT`; after a second barrier rank 0 writes `.metadata`
  (`meta_bytes`, the global plan's pickle) as `.metadata.tmp`, `fsync`s it, and `rename`s it.
  G + 1 files created and `fsync`ed, one `rename`.
- Nothing is read (`readback`, an optional read-back of each shard on the writing node in
  `xfer` requests, is off: the restore is `dcp-load`, run on other nodes). Every checkpoint is a
  new directory and nothing is removed.
- Between checkpoints only `compute` (`step_time`): the abstract has no data loader, so no
  training reads overlap the save.
- `buf` is the shard file system's `st_blksize`, read from the storage under test by `aeiou run`
  (1 MiB on the traced NFS mount; `--st-blksize` in a dry run): it decides which items are
  coalesced.
- Scaled by `items` and `item_bytes` (the model's parameter table: about 900 items for an 8B
  model under FSDP2), `meta_bytes`, `ckpt_every`, `steps`, and the GPU count. The span `shard`
  times a rank's shard, `mkdir` to `close`.

Generated: its category's README, [`checkpointing`](../README.md), and every case side by side, [`CATALOG.md`](../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** Two cases, both at 2 GPUs (`--replicas 2`, TP = PP = 1): `toy-6-items`, an example,
the traced configuration; `four-items`, unsettled, placeholder values until a real model's
checkpoint on an accelerator replaces it (the Llama checkpoints of `PROJECT_BRIEF.md` §6 item
45 (b), not built). No use case yet.

**Evidence.** One capture, 2026-10-01: `torch.distributed.checkpoint.save`, torch 2.14.1+cpu,
Python 3.12.3, Linux 6.18, two gloo ranks on CPU, six `DTensor`s sharded over the ranks, two
checkpoints, through the loopback NFS mount (`st_blksize` 1 MiB), under `strace -f` from the
start (`kit/save.py`; the commands below). The raw trace is not retained; its metrics are
(`cases/toy-6-items/captures/2026-10-01/trace.metrics.json`), and `aeiou-trace compare --judge`
gives `accepted` (`capture.toml`). What was read off it is in `ABSTRACTS.md` §3 and
`DESIGN_REVIEW.md` §3.45, the choices confirmed by the user 2026-10-02 (§3.54). `.metadata`'s
size is measured per job: 2,602 bytes traced for 6 items on 2 ranks; no larger one was measured.

**Matches.** `builder/tests/test_trace.py` (`test_checkpoint_write_abstract_matches_the_trace_of_dcp_save`)
dry-runs the abstract at `toy-6-items` and holds it to the committed metrics: every call on the
shard files and `.metadata` with its count (the 10 path calls under Limits aside), equal bytes
written (304,138,284), equal write-size buckets, the largest distance at most 0.05 (0.046, the
share of `stat`): the split at `buf`, the 704 and 873 bytes and the mod-64 alignment, the
tells, the `fsync` per file, `.metadata` by rename. `builder/tests/test_kits.py` checks the kit
against a stand-in `torch`; `runner/aeiou/tests/golden.rs` pins the AST hash and the fingerprint
at `four-items`' values with 200 steps (130 ops).

**Reproducibility.** The abstract draws nothing: the op multiset, and with it the
fingerprint, is a function of the parameters, the replicas, and the storage-reported `buf`, on
every host count and backend, and the seed changes nothing (`shape.json`: `stable`, nothing
`moving`, at seeds 1, 2, 3). A storage that reports another `st_blksize` is given other ops, as
the application would be: `toy-6-items` is 154 ops at 1 MiB and 162 at `--st-blksize 4096`
(dry run, 2026-12-03).

**Comparability.** Operation-level: every system under test is given the same ops, and results
compare by the fingerprint and the lock's workload id, which covers the `st_blksize` rule while
the report holds the number (`schema/README.md`). The abstract declares no backend, so a run
is buffered `sync`; a run under another backend is another workload (`DESIGN_REVIEW.md` §3.48),
and a `-direct` backend refuses it at its traced parameters, since 704 and 873 are not aligned.

**Limits.**

- Traced at 2 ranks, 6 items, CPU tensors, on one NFS mount; nothing at a real model's
  hundreds of items, at more ranks, or on GPUs. `hdr` and `trailer` are torch 2.14's framing;
  another version changes the numbers.
- Not modelled (`ABSTRACTS.md` §3): 10 of the trace's 164 counted calls (2 `mkdir`, 8 `stat`,
  listed in the test), the `stat` of the step directory's parent per rank and checkpoint (no
  handle for a namespace's parent), the `stat` by the rank that lost the `mkdir` (timing decides
  which), and the parent's making once in the job; an `access` of the parent per rank and
  checkpoint (an op since contract 0.42, not added; no handle for the parent), which the metrics do not count; the band between `buf − 704` and `buf`, where CPython flushes the header and buffers the
  item; Linux's cap of 2 GiB − 4 KiB per `write`, which splits a larger item.
- Not built (variants in `ABSTRACTS.md` §3): `async_save`, whose writer overlaps training;
  `thread_count > 1`, several files per rank; `torch.save` per rank (traced, not built); a
  pipeline stage's own item table (`item_bytes` is one list for every rank, item 45 (b)); a
  job's retention of old checkpoints.
- An `O_DIRECT` checkpoint writer is another application, deferred until one is traced
  (`PROJECT_BRIEF.md` §6 item 19, `DESIGN_REVIEW.md` §3.46); never from DLIO.
- The collective that gathers the plan is a barrier; `toy-6-items`' `step_time` is not fitted;
  the `readback` phase was not traced.

## How the trace was taken

Versions: Python 3.12.3, torch 2.14.1+cpu, Linux 6.18.

```
C=cases/toy-6-items                                   # from this directory
mkdir /mnt/nfs/out
strace -f --seccomp-bpf -ttt -T -yy -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%network,%process,io_setup,io_submit,io_getevents,io_pgetevents,io_destroy -o trace.txt \
    python kit/save.py /mnt/nfs/out 2 2               # ranks, checkpoints
aeiou-trace metrics trace.txt --root /mnt/nfs/out \
    --instance-root <pid of rank 0> --instance-root <pid of rank 1> -o $C/captures/2026-10-01/trace.metrics.json
aeiou dry-run dcp_save.ast.json --replicas 2 \
    --params-file $C/params.json --metrics-json abstract.metrics.json
aeiou-trace compare $C/captures/2026-10-01/trace.metrics.json abstract.metrics.json
```

Each rank is one instance (`--instance-root`): the abstract's reuse distance is per GPU, and
without it the other rank's writes fall between a rank's own. The rank pids are the two
children of the launcher; they are the processes that open `__0_0.distcp` and `__1_0.distcp`.

`builder/tests/test_trace.py` repeats the last two steps against the committed metrics.
