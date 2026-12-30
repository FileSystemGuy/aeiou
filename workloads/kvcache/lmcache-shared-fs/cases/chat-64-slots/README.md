# `chat-64-slots`: a case of `lmcache_shared_fs` and its reader, not measured

Its kind is not settled. `writer.params.json` and `reader.params.json` hold the same values,
the ones `lmcache_shared_fs`'s defaults held until 2026-10-23, when the model's values on its
GPU, the deployment's, and the load's became required (`DESIGN_REVIEW.md` §3.78 points 1 and
4): those of ~~`../../../lmcache-local-disk/cases/chat-64-slots`~~ the local-disk case
`chat-64-slots`, the same request stream, retired 2026-11-14 with the slot model (`git show
274b578:workloads/kvcache/lmcache-local-disk/cases/chat-64-slots/params.json`). They
are placeholders, not measured: no job stands behind them, and there is no capture. The
abstracts' calls were traced on the example case `sharegpt-chat`. The chunk file's buffer is
the store's `st_blksize` (contract 0.12), not a value of the case.

## Characteristics

At seed 1 and one replica ([`shape.json`](shape.json), measured 2026-12-04, the draws moved once by contract 0.40; 64 slots, 20,000
measured requests a slot after 2,000 to warm, 32 MiB chunks): the writer 80,209,758 ops,
16,994,383 `stat`, 8,777,452 opens (each with Python's `fstat`, `ioctl`, `lseek`, and a `close`),
14,008,482 reads (213.8 TiB), 3,546,422 writes and 1,773,211 `rename`s (54.1 TiB), 0.80 of the
bytes read; the reader 78,337,751 ops, 17,742,643 `stat`, 8,656,444 opens, 17,312,888 reads (264.2
TiB), nothing written. Its prefix datasets (generated, read-only): 342 files (50 system prompts)
and 338 (50 sub-agent prefixes). [`DESCRIPTION.md`](DESCRIPTION.md) is the whole abstract at these
parameters, and the case's row of [`CATALOG.md`](../../../../CATALOG.md) its attributes beside the
others'.

## Fidelity

As the mechanism's (`../../README.md`, "Fidelity"), plus:

**Kind.** `unsettled`, at 1 replica: placeholder values, no job behind them.

**Evidence.** None of its own: no capture at these values; the calls are the ones traced in
`sharegpt-chat`, and its values were never fitted to anything.

**Matches.** The mechanism's call sequences; nothing of its load is held to a trace.

**Reproducibility.** The fingerprint repeats at one seed; across seeds `stable = true`, no
measured attribute moving.

**Comparability.** Operation-level, by the fingerprint and the lock's workload id.

**Limits.** Every load value (slots, conversations open, `keep`, `retain`, the prompts) is a
placeholder; and the mechanism's limits.

Two runs (`--case-run`): `lmcache_shared_fs` fills an empty store, and
`lmcache_shared_fs_reader`, a cold engine, reads what it left; the reader is run with the
writer's `--seed`, `--replicas`, and parameters. One GPU (`--replicas 1`). The mechanism's README
(`../../README.md`) says what the abstracts model.
