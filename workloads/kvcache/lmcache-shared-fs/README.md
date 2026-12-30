# Traces behind `lmcache_shared_fs` and `lmcache_shared_fs_reader` (2026-10-02; captured again 2026-11-05)

vLLM with LMCache's `fs://` remote backend on the loopback NFS mount of `runner/REFERENCE.md`
§7: one engine that fills an empty store, then a restarted engine in front of the filled
store, sent the same requests. What was read off the traces is in `ABSTRACTS.md` §8
("The shared store") and `DESIGN_REVIEW.md` §3.52; the committed traces are of the ShareGPT
replay of `../lmcache-local-disk` (§3.56), 300 requests with 8 conversations open: the case
`sharegpt-chat`, whose captures hold both traces' metrics, tolerance files, and capture records:
`captures/2026-11-05` under the eBPF source, `captures/2026-11-05-strace` under strace, the same
load (the model's replies byte for byte the same) on the loopback mount of
`runner/REFERENCE.md` §7.

Versions, model, `serve.sh`, `replay.py`, and `fit.py` are those of `../lmcache-local-disk/kit/`;
only `kit/lmcache.yaml` differs (`remote_url` in place of `local_disk`).

## Characteristics

Two abstracts of one request stream on two states of the store (`lmcache_shared_fs.py`, contract
0.33): `lmcache_shared_fs`, an engine filling an empty store, and `lmcache_shared_fs_reader`, a
cold engine reading the store the first left (an `input` namespace, `same_run`).

- *Files.* One flat directory; a chunk is a file of a 28-byte header and `chunk_bytes` (3 MiB at
  Qwen2.5-0.5B, 32 MiB at an 8B model), named by its conversation and its index in it. The system
  prompts' and sub-agent prefixes' chunk files are datasets of their own (`sysp`, `subp`, written
  by `aeiou datagen`, looked up by id, read-only), sized so that every whole chunk of a prefix's
  tokens is a file of theirs (2026-12-30; sized without the headers, a prefix of a whole number of
  chunks lacked its last).
- *Calls.* A lookup: a `stat` of each whole chunk of the prompt from the first until one is
  missing (`ENOENT`). A store: the header and the chunk written under a temporary name (two
  `write`s), then `rename`. A load: Python's `open` (`open`, `fstat`, `ioctl`, `lseek`), one
  `read` of the buffer (the store's `st_blksize`, 1 MiB on the traced NFS mount), one of the rest, `close`.
  No `unlink`: eviction is a reuse distance (`retain`), never a call.
- *Mix.* The writer mixed (0.66 to 0.80 of the bytes read), the reader read-only; 2.2 to 2.6
  metadata calls a data call; reuse by conversation, the reads near uniform over the files.
- *Concurrency.* `concurrency` request slots an engine, each serving its open conversations in
  turn (`reuse`, one distance), one request after another; each replica an engine of its own.
- *Scaled by* `concurrency`, `requests` (the length), the model (`chunk_bytes`, `context`), and
  what the GPU keeps (`keep`, drawn).
- *Compute.* The prefill, before the stores, a step at a time: `prefill_step` tokens cut to whole
  chunks (one at least), each step charged for the tokens of the chunks it stores, so the prompt's
  prefill is the same whatever the step (2026-12-30); then the decode.

The category's README, [`../README.md`](../README.md), places it among the KV mechanisms, and
[`CATALOG.md`](../../CATALOG.md) gives each case's measured attributes.

## Fidelity

**Kind.** `sharegpt-chat`, an example case at 1 replica (the traced configuration);
`chat-64-slots`, unsettled at 1 replica (placeholder values, no job behind them).

**Evidence.** Captures of vLLM 0.30 with LMCache 0.5.5's `fs://` remote backend (the in-process
connector) on the loopback NFS mount, the ShareGPT replay, 300 requests, Qwen2.5-0.5B on one 8 GB
GPU: strace 2026-10-02, then eBPF and strace 2026-11-05 under the same load, which give the first
capture's counts and bytes exactly (`cases/sharegpt-chat/captures/`). `aeiou-trace compare
--judge`: the reader `accepted` in both, the writer `not-accepted` in both, one row outside
(reuse distance, write after write: the order of two store threads). The parameters are
`kit/fit.py`'s on the writer's logs; four (`prefill_per_token`, `decode_per_token`,
`prefill_step`, `sys_pop`) are not fitted.

**Matches.** The call sequences above, the lookup stopping at the first missing chunk, the loads
the hit less the whole chunks the engine held (LMCache's log), the reader finding the writer's
files by name: the captures, held by `builder/tests/test_trace.py`, which repeats the dry runs
and the judgement against the committed metrics.

**Reproducibility.** The op multiset, and its fingerprint, is a function of the abstract, its
parameters, the seed, and the replicas, so a run repeats exactly at one seed; the reader must be
given the writer's `--seed`, `--replicas`, and parameters. Across seeds, `sharegpt-chat`'s
writer moves on `read_share` and `reread`, its reader on `metadata` and `reread`;
`chat-64-slots` is stable.

**Comparability.** Operation-level: the same ops for every system under test, compared by the
fingerprint and the lock's workload id; the abstracts declare no backend, so CLOSED is `sync`.

**Limits.** The in-process connector's `fs://` backend, not LMCache's multi-process server, which
the local-disk mechanism now models (brief item 83 (g)); the slot model, with what the GPU keeps
drawn (`keep`), no timeline, no tiers, and no order that follows the run; fitted at one small
engine and 96 MiB of GPU KV; when users send their turns is not in ShareGPT, so the conversations
open are a load parameter; the writer's store order across its threads is not reproduced.

```
export PYTHONHASHSEED=0       # LMCache's chunk hash is Python's: two processes agree on names only with one seed
export KV_BYTES=100663296 LMCACHE_CONFIG_FILE=kit/lmcache.yaml   # from this directory; the store /mnt/aeiou-nfs/kv
K=../lmcache-local-disk/kit
S=ebpf; C=cases/sharegpt-chat/captures/2026-11-05      # or S=strace; C=cases/sharegpt-chat/captures/2026-11-05-strace
# --accept fault-around: LMCache maps no file of the store (CAPTURE.md, "The eBPF source")
CAPTURE="aeiou-trace capture --source $S --accept fault-around --root /mnt/aeiou-nfs/kv"
# the writer: an empty store
mkdir /mnt/aeiou-nfs/kv
$CAPTURE -o /local/writer -- sh $K/serve.sh > serve.log 2>&1 &
python $K/replay.py ShareGPT_V3_unfiltered_cleaned_split.json --save replies.json > replay.log   # once /health answers
kill -TERM %1; wait            # the capture's SIGTERM reaches the server; the record says it was interrupted
# evict the store from this client's page cache (or drop caches as root, or use another client)
python -c 'import os,sys
for f in os.scandir(sys.argv[1]):
    fd = os.open(f.path, os.O_RDONLY); os.fsync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)' /mnt/aeiou-nfs/kv
# the reader: a restarted engine, the same requests
$CAPTURE -o /local/reader -- sh $K/serve.sh > serve.log 2>&1 &
python $K/replay.py ShareGPT_V3_unfiltered_cleaned_split.json --replay replies.json
kill -TERM %1; wait
for r in writer reader; do
    aeiou-trace metrics /local/$r/trace.txt --root /mnt/aeiou-nfs --metrics-block 4096 -o $C/$r.trace.metrics.json
    cp /local/$r/capture.json $C/$r.capture.json
done
```

- `--replay` puts the first server's replies into the history in place of the second
  server's own. Without it the two diverge at the second turn: a model whose KV cache was
  loaded gives other replies than one that computed it, and then the prompts hash to chunks
  the store does not have (27 of 47 were written again in an unreplayed run of the
  synthetic load).
- `PYTHONHASHSEED`: without it the restarted engine names every chunk differently and
  finds nothing. LMCache logs `Using hash algorithm: builtin` and warns about it.
- The local-disk backend (`../lmcache-local-disk`) cannot be the reader's backend. Its index
  is in memory: restarted on a filled directory, with the same names, it truncated and
  rewrote all 47 chunks and read none it had not written itself.
- The capture of 2026-11-05 under each source gives the 2026-10-02 strace capture's counts
  and bytes exactly (writer 9,664 calls on the store, 2,375,045,780 bytes read, 1,163,929,720
  written; reader 9,433, 3,535,829,744 read); the two sources differ only in what the threads'
  timing orders (reuse distances, read runs). The eBPF source sees no request of the store
  through `io_uring`: LMCache 0.5.5's `fs://` connector reads and writes through `aiofiles`'
  threads. The only rings are libuv's in the API server (939 `IORING_OP_EPOLL_CTL`) and two
  that caio's `linux_uring` makes and never submits to, testing the kernel when it is imported
  (`DESIGN_REVIEW.md` §3.98, note of 2026-11-05). The 2026-10-02 metrics predated
  `FS_API_SWEEP.md` S-18 and its raw trace was not retained; the five rows that put outside
  are within tolerance in both new captures.
- LMCache's log gives per request what the engine held, what the store had, and what was
  loaded (`Inference Engine computed tokens`, `LMCache hit tokens`, `Retrieved`); in both
  runs the chunks loaded are the hit chunks less the whole chunks the engine held.

The reader's namespace is declared `same_run` (contract 0.4): `aeiou run` refuses the
reader unless its `--seed`, `--replicas`, and parameters are the writer's.

The case's `writer.params.json` and `reader.params.json` hold the same values, the ones of
~~`../lmcache-local-disk/cases/sharegpt-chat/params.json`~~
`../lmcache-local-disk/kit/captures/sharegpt-chat/fitted.json` (since 2026-11-14, when its case was
retired with the slot model) plus `meta_bytes` (the buffer is the
store's `st_blksize` since 2026-10-23, contract 0.12, 1 MiB on the traced NFS mount): `fit.py` on the
writer's two logs gives the serving run's values exactly (the same requests, and the engine
held the same of each).

The wire counts in `ABSTRACTS.md` §8 are from the synthetic load (`chat.py`, 40 requests),
a repeat of both runs without `strace`: `-yy` adds GETATTRs and WRITEs of its own
(`DESIGN_REVIEW.md` §3.53). They were not taken again under the replay.

`builder/tests/test_trace.py` repeats the dry runs against the committed metrics.
