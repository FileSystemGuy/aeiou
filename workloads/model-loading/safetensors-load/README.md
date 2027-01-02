# Trace of the real loader behind `safetensors_load` (2026-10-01)

`ABSTRACTS.md` §11, row 4b: `AutoModelForCausalLM.from_pretrained` on a local directory of
five safetensors shards (a GPT-2-shaped model with random weights, 437 MB, made by
`kit/mkmodel.py`; nothing is downloaded), on the loopback NFS mount of `runner/REFERENCE.md` §7.
What was read off the trace is in `ABSTRACTS.md` §4 and `DESIGN_REVIEW.md` §3.47.

## Characteristics

Read-only, two datasets looked up by id: the model's shards (`model`, one file a shard, modeled
at the largest shard's size) and three small JSON files (`config`, one size, 4 KiB). Every GPU
(`replicas × tp × pp` of them, one actor each, one op in flight) reads all of it in one phase
and meets the others at a barrier. A JSON file is `stat`, `open`, `fstat`, `ioctl TCGETS`, two
`lseek`s, `fstat`, reads to end of file, `close`. A shard is `stat`, `open`, `fstat`, an 8-byte
read and the JSON header, `close`, a second `open`, `fstat`, `fadvise SEQUENTIAL`, then the bytes
of its tensors, then `close`. Under `--posix mmap`, the application's API, those reads are page
faults on a mapping advised sequential, so readahead decides the wire's request size. Rank
`gpu mod tp` reads a contiguous 1/tp slice of a column-parallel tensor, one piece per row of a
row-parallel one (many small strided reads at a large `tp`), and the whole of a replicated one,
so every rank of a replica reads the replicated bytes and every replica reads the whole model
(fan-in: `replicas` readers of every byte). Nothing repeats within a process. What scales it:
the shards, their tensor table, `tp`, and the replicas.

A table is made for one `tp`: `aeiou-params safetensors` refuses a tensor its `tp` does not divide,
except the vocabulary's (the token embedding and the LM head): vLLM pads their rows to a multiple of
64 and its last ranks read fewer, where the ranks here read equal parts, the same bytes in all
(2027-01-01; read in vLLM 0.30's `vocab_parallel_embedding.py`, not traced).
Run at another `tp`, the ranks still read every byte between them, their shares a byte apart at most
(2026-12-29; until then `bytes mod tp` were lost in silence). What an engine does with such a
tensor is not traced: a share may start inside an element or a row.

A table that would lose a tensor is refused at its row (2026-12-30), where it was loaded with no
word: a `shard` the model has not, a column cut short (`rows` and `row_bytes` where a row-parallel
tensor needs them), a `split` that is none of its three words.

Generated: its category's README, [`model-loading`](../README.md), and every case side by side,
[`CATALOG.md`](../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** Two cases at 1 replica: `gpt2-random`, an example at `tp` 1, and `five-tensors`,
unsettled, at `tp` 8. No use case yet: none has a real model's table served at its `tp`.

**Evidence.** One capture, 2026-10-01 (`cases/gpt2-random/captures/2026-10-01/`):
`strace -f` of `from_pretrained` (transformers 5.18.0, safetensors 0.8.0, torch 2.14.1+cpu) on
the kit's five random-weight GPT-2 shards over loopback NFS, the commands below; the trace was not
kept, its metrics were. Its verdict is `nothing-judged`: the library maps the shards and issues no
`read`, `strace` sees no page faults, and every data row is unseen (`trace.tolerances.json`).
What the mapping costs on the wire was measured from `/proc/self/mountstats` the same day
(`DESIGN_REVIEW.md` §3.47). Read from the draft, not traced: which bytes of a tensor each
tensor-parallel rank touches (column slices, row strides); that needs a serving engine on GPUs.

**Matches.**
- The calls around the mappings: `open`, `close`, `fstat`, `ioctl`, `lseek`, and `fadvise` counts
  equal the trace's; the abstract has exactly 86 more reads (8 bytes and the header of each of
  5 shards, one per tensor of 76), the touches `strace` cannot see; 25 `stat`s are not modeled
  (`builder/tests/test_trace.py`, `test_model_load_abstract_matches_the_trace_of_from_pretrained`).
- The wire, cold, one copying thread: the loader 1,648 NFS READs, the runner's `mmap` backend
  1,687 (§3.47, measured once).

**Reproducibility.** The abstract draws nothing: its ops are a function of the tensor table,
`tp`, and the replicas, the same at every seed and on every host count and backend (each case's
`shape.json`: `stable`, nothing `moving`, every spread 0). `runner/aeiou/tests/golden.rs` holds
the fingerprint at `five-tensors`' values (98,728 ops).

**Comparability.** Operation-level: every system under test is given the same ops, compared by
the fingerprint and the lock's workload id, under `mmap`; a run under another backend is another
workload (§3.48).

**Limits.** The tensor-parallel touches are not traced (deferred 2026-10-02 until a GPU host,
§3.47). Torch's parallel CPU copy faults one tensor from several threads (2,629 to 2,848 READs
against 1,648) and is not modeled; the runner's one touch per op is taken as a device copy's,
**[verify]** on a GPU host. One descriptor a shard at a time where the library holds two, and the
second `close` after the touches where the library closes before them. Directory `stat`s, a
second `stat` of two JSON files, and the probe for an unsharded file are not modeled; the JSON
files are one size (traced 832, 5,701, and 203 bytes). The loader traced is transformers on CPU,
not a serving engine (vLLM, TGI).

On NFS and Lustre vLLM 0.30 also reads the shards whole, which is not modeled (read in its source,
`weight_utils.py`, 2027-01-01; run with the file system's type patched to `nfs`, not on a mount). Where
`/proc/mounts` says `nfs`, `nfs4`, or `lustre` and the shards are at most 90 % of the free memory, it
starts eight threads that each open a shard and `read` it in 16 MiB blocks to its end, each shard by one
rank, beside the ranks' own mapped touches. The application makes these calls, not the kernel or the
client, so they are the workload's. On other file systems it makes none. A plan of this abstract is
vLLM's own only where those reads are not made (brief item 104).

Versions: Python 3.12.3, torch 2.14.1+cpu, safetensors 0.8.0, transformers 5.18.0, Linux 6.18.

```
C=cases/gpt2-random                                   # from this directory
mkdir /mnt/nfs/out
HF_HUB_OFFLINE=1 python kit/mkmodel.py /mnt/nfs/out/model
HF_HUB_OFFLINE=1 strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%network,%process,io_setup,io_submit,io_getevents,io_pgetevents,io_destroy -o trace.txt \
    python kit/loadmodel.py --notouch /mnt/nfs/out/model
aeiou-trace metrics trace.txt --root /mnt/nfs/out -o $C/captures/2026-10-01/trace.metrics.json
aeiou-params safetensors safetensors_load.ast.json \
    /mnt/nfs/out/model/model-0000?-of-00005.safetensors --tp 1 -o $C/params.json
aeiou dry-run safetensors_load.ast.json --replicas 1 \
    --params-file $C/params.json --metrics-json abstract.metrics.json
```

The library issues no `read` on a shard: it maps the file, and `strace` does not see page
faults. The trace therefore fixes the calls around the mapping (two opens per shard, the
`fadvise`, the small JSON files) and says nothing about which tensor bytes are touched; the
abstract's header and tensor reads have no counterpart in the capture's `trace.metrics.json`.

What the mapping costs on the wire was measured with `/proc/self/mountstats` deltas, cold
(without root: `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` on each file after an `fsync`):
`kit/loadmodel.py --notouch`, `kit/loadmodel.py --touch`, `kit/touch.py` with and without `ONE=1`, and
`aeiou run … --params-file cases/gpt2-random/params.json --posix mmap` over a dataset `aeiou datagen`
wrote behind the server. The numbers are in `DESIGN_REVIEW.md` §3.47.

`builder/tests/test_trace.py` repeats the dry run against the committed metrics.
