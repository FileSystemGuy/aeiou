# Trace of the real reader behind `dcp_load` (2026-10-01)

`ABSTRACTS.md` §11, row 4a: `torch.distributed.checkpoint.load` on two ranks (gloo, CPU) into
a state dict of `DTensor`s sharded over the ranks, each rank reading its own shard file,
through the loopback NFS mount of `runner/REFERENCE.md` §7. Three checkpoints were read, one
case each (`cases/<case>/`: `params.json` and `captures/2026-10-01/trace.metrics.json`):

- `small-last-6-items`: the one `../dcp-save/kit/save.py` writes (six items, the last two below the
  1 MiB buffer, so the file ends in a small item);
- `mixed-9-items`: nine items with small ones between large ones and a large one last
  (`kit/load.py --save`), which is where the buffer effects of `ABSTRACTS.md` §4 were first read off;
- `name-order-17-items`: seventeen items, `32,0.5,0.5,0.5,0.5,0.5,0.5,0.004,0.004,0.004,0.75,0.75,0.75,0.75,1.9,1.9,16`,
  enough names for their sorted order (`layer1`, `layer10`, …, `layer16`, `layer2`, …) to differ
  from the order in the file, with runs of small items longer than the buffer.

What was read off the traces is in `ABSTRACTS.md` §4 and `DESIGN_REVIEW.md` §3.47.

## Characteristics

Read-only, once. Every rank (one actor a GPU, `replicas × tp × pp`) reads the step's
`.metadata`, the same small file for all (`ceil(meta_bytes / meta_buf)` fills, no EOF read),
then its shard file `__{rank div shard_readers}_0.distcp` (`shard_readers` ranks to a file; 1,
every rank its own, when fully sharded), one `torch.load` per item through one Python
`BufferedReader` of `buf`, the shard file system's `st_blksize` (1 MiB on the traced mount,
read from the storage under test by `aeiou run`). The items are taken in the order of the state
dict, its top-level keys sorted and what each holds as it stands (`read_order`): `layer10` before
`layer2` in a flat one, as the three traced are, and layer 2 before layer 10 in the `{"model": …,
"optim": …}` a trainer saves (2026-12-31: torch 2.13 traced; the same in the source of 2.5 to 2.14,
but that 2.5's `no_dist` load sorts nothing). Neither is the order they lie in the file.

- Per item 26 tells (`lseek(0, SEEK_CUR)`), and the seeks and fills of `buf` bytes that depend
  on where the previous item left the buffer (`bst @ k-1`): an item wholly inside the buffer
  costs no read; an item longer than the buffer costs five fills (at its start, at its start
  again after a seek to its end, 4 KiB before its end, at its second record, at its start once
  more) and one direct read of the rest of its storage; the item at the end of the file six
  short fills more, and at a `buf` of 4,096 or less every item longer than it up to six whole ones.
- So 82 % to 94 % of the calls are `lseek` (the cases' shapes), the reads are `buf`-sized fills and one large read
  per large item, the offsets go back and forth within each item and jump with the read
  order, and some bytes are read twice (`reread` 16 % to 22 % in the cases' shapes).
- No writes. The namespaces are inputs (V14): the files a `dcp_save` run wrote, with the
  `.aeiou-namespace.json` it left; the run may not modify them. One barrier at the end; the
  span `load` times a rank's restore to its shard's `close`.
- Scaled by the checkpoint's parameter table (`items`, `item_bytes`, `item_off`, `read_order`,
  written from a real checkpoint's `.metadata` by `kit/params.py`), `meta_bytes`,
  `shard_readers`, and the GPU count.

Generated: its category's README, [`checkpointing`](../README.md), and every case side by side, [`CATALOG.md`](../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** Four cases, all at 2 GPUs (`--replicas 2`, TP = PP = 1): three examples, each a
traced checkpoint (`small-last-6-items`, `mixed-9-items`, `name-order-17-items`), and
`four-items`, unsettled, placeholders until a real model's restore on an accelerator replaces
them (`PROJECT_BRIEF.md` §6 item 45 (b), not built). No use case yet.

**Evidence.** Three captures, 2026-10-01, one a case: `torch.distributed.checkpoint.load`,
torch 2.14.1+cpu, Python 3.12.3, Linux 6.18, two gloo ranks on CPU, `DTensor`s sharded over
the ranks, each rank its own shard, through the loopback NFS mount, cold (`fsync` and
`POSIX_FADV_DONTNEED` before), under `strace -f` from the start (`kit/load.py`; the commands
below). The raw traces are not retained; their metrics are, and `aeiou-trace compare --judge`
gives `accepted` on each (`capture.toml`). What was read off them is in `ABSTRACTS.md` §4 and
`DESIGN_REVIEW.md` §3.47; the buffer carried from item to item was chosen over four conditions
after the third trace (§3.48), and the choices confirmed by the user 2026-10-02 (§3.54).

**Matches.** `builder/tests/test_trace.py` (`test_checkpoint_restore_abstract_matches_the_trace_of_dcp_load`)
dry-runs the abstract at each example and holds it to its capture: every call on `.metadata`
and the shard file with its count (the parent directory's `stat` aside), equal read-size
buckets, the largest distance at most 0.05, and bytes read equal for `mixed-9-items` and
`name-order-17-items` and 88 bytes over for `small-last-6-items`. So the name order, the
buffer chain across runs of small items longer than the buffer (`name-order-17-items`), the
small items between large ones (`mixed-9-items`), and the small item at the end of the file
(`small-last-6-items`) are each checked. `builder/tests/test_kits.py` checks `kit/params.py`
(the table from a `.metadata`) and `kit/load.py` against a stand-in `torch`;
`runner/aeiou/tests/golden.rs` pins the AST hash and the fingerprint at `four-items`' values.

**Reproducibility.** The abstract draws nothing: the op multiset, and with it the fingerprint,
is a function of the parameters, the replicas, and the storage-reported `buf` and `meta_buf`,
on every host count and backend; the seed changes nothing (`golden.rs`,
`seed_changes_drawn_workloads_only`; every case's `shape.json` `stable`, nothing `moving`). A
storage that reports another `st_blksize` is given other ops, as the application would be:
`mixed-9-items` is 626 ops at 1 MiB and ~~690~~ 810 at `--st-blksize 4096` (dry run, 2026-12-30:
until then the plan at 4096, ext4's, XFS's, and tmpfs's, lacked two of every five reads the load issues there; it is
now held to real loads of torch 2.13 by its reads and seeks,
`builder/tests/test_kits.py`, `test_dcp_load_steps_back_through_each_item_s_end_under_a_4096_byte_buffer`).

**Comparability.** Operation-level: every system under test is given the same ops, and results
compare by the fingerprint and the lock's workload id, which covers the `st_blksize` rule while
the report holds the number (`schema/README.md`). The abstract declares no backend, so a run is
buffered `sync`; another backend is another workload (`DESIGN_REVIEW.md` §3.48). What is read
is what a `dcp_save` run wrote, checked by its namespace manifest.

**Limits.**

- Traced at 2 ranks, at most 17 items, CPU tensors, one NFS mount with a 1 MiB buffer, and
  only with `shard_readers` 1: the fan-in of replicated state saved once is not traced.
  `hdr`, `trailer`, `rec2`, `eocd_scan`, and `tail_back` are torch 2.14's archive layout and its
  zip reader's; another version changes the numbers. A small last item has its records 44
  bytes nearer its ends than `rec2` and `tail_back` say (the 88 bytes above).
- An item up to about 860 bytes longer than a `buf` above 4,096 is planned with up to five reads too few, and one
  whose storage ends within one `buf` of the first with a short read where the load fills the buffer (up
  to four calls an item too many; compared at 8 KiB to 4 MiB, 2026-12-30).
- State several ranks hold alike (an optimizer's `step`s and `param_groups`, a model under DDP, the
  replicas' of a mesh under HSDP) is saved once, in one rank's file, and each of their loads reads it there. The abstract's ranks read
  their own file only, so those reads are left out: `kit/params.py` says on stderr how many items
  and what share of a rank's bytes they are (2026-12-30: 16 of 28 items and 0.1 % for a small
  model and AdamW under FSDP2 on two ranks, 3 of 4 and 33.4 % for one under DDP; 2026-12-31: 50 of
  75 and 50.1 % under HSDP, two replicas of two ranks). It counts the parts at offset zero, rank 0's on
  a mesh of ranks in order; another rank's own state, a later pipeline stage's, is counted too, and it says so.
- A load of the whole checkpoint, as a resume's: a job that takes some of its keys alone (`dcp.load({"model": …})` of a
  trainer's `{"model": …, "optim": …}`, to evaluate or fine-tune) reads only theirs (2026-12-31, a small model: 30 reads and 31 MB a rank where
  the plan has 79 and 75 MB). `kit/params.py` says on stderr what each key holds in rank 0's file.
- An item that is no tensor (an epoch, an `lr`) is kept as the tensor whose item is nearest its
  length: the real load issues about three seeks for one where the abstract issues 26.
- `.metadata` was traced only below one buffer; its reads above one are an extrapolation.
- Not modelled: the `stat` and `access` of the checkpoint directory's parent per rank (no
  handle for a namespace's parent; `access` is an op since contract 0.42, not added here).
- Restore into the same topology only (`ABSTRACTS.md` §4a): a rank reads its own shard, never
  parts of others' after a change of topology.
- Only `small-last-6-items`' checkpoint (items and offsets) is one a committed `dcp_save` case
  writes (`toy-6-items` at step 100); the other two examples' were written by the kit.

## How the traces were taken

Versions: Python 3.12.3, torch 2.14.1+cpu, Linux 6.18.

```
C=cases/mixed-9-items                                 # from this directory
mkdir /mnt/nfs/out
python kit/load.py --save /mnt/nfs/out 2 200 32,1,64,0.004,0.004,1,32,0.004,16   # ranks, step, items in MiB
strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%network,%process,io_setup,io_submit,io_getevents,io_pgetevents,io_destroy -o trace.txt \
    python kit/load.py /mnt/nfs/out 2 200 32,1,64,0.004,0.004,1,32,0.004,16
aeiou-trace metrics trace.txt --root /mnt/nfs/out \
    --instance-root <pid of rank 0> --instance-root <pid of rank 1> -o $C/captures/2026-10-01/trace.metrics.json
python kit/params.py /mnt/nfs/out/ckpt/step_000200 200 "what this is" > $C/params.json
aeiou dry-run dcp_load.ast.json --replicas 2 \
    --params-file $C/params.json --metrics-json abstract.metrics.json
aeiou-trace compare $C/captures/2026-10-01/trace.metrics.json abstract.metrics.json
```

For `small-last-6-items`: `python ../dcp-save/kit/save.py /mnt/nfs/out 2 1`, then
`kit/load.py /mnt/nfs/out 2 100 32,64,32,16,1,0.004`.

Each rank is one instance (`--instance-root`), as in `../dcp-save`. The rank pids are the
two processes that open `__0_0.distcp` and `__1_0.distcp`.

`kit/params.py` reads the checkpoint's `.metadata` for the items of rank 0's shard in file order
(storage bytes, offsets) and the order `dcp.load` takes them in, and says on stderr what a rank
reads from other ranks' files, which the parameters do not hold, and what each top-level key holds, where there are several (Limits). It refuses a checkpoint
whose ranks saved several files each (`FileSystemWriter(thread_count=2)`): the abstract's read one.

A cold read on the wire needs the checkpoint out of the client's page cache; without root,
`posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` on each file after an `fsync` does it.

`builder/tests/test_trace.py` repeats the last two steps against the committed metrics.
