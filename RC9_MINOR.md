# Release-candidate 9 review: minor findings, listed and not fixed

The S3 (misleading) and S4 (cosmetic) findings of the eighth round (`RC9_BUG_LOG.md`; the levels are
`RC6_BUG_LOG.md`'s), started 2026-12-31 on v0.10.5, the trace tools and the scripts that make
parameters only, for the user to pick from, with the rare S1 and S2 left on purpose, first. Those of
`RC8_MINOR.md` that no round has fixed still stand. Reach: common, an ordinary user meets it, or
rare. One that is fixed is struck through, with its commit.

## Rare S1 and S2, left with the reason
- S1, `aeiou-build` of a KV abstract with a fit of blocks that are not 64 tokens, made by an older
  `trees.py` or by hand, still plans the wrong I/O: `trees.py` and `heldout.py` refuse such a trace, but
  the abstract's script does not ask. The check is one line, and would move the KV cases' AST only if
  it were written into the document.
- S2, a trace that makes a new file under a name of the person's and then renames it: a second replay is
  refused, by `moved_to`. v0.10.5 listed the person's file as made by the trace.
- S1, under eBPF, a file written both by its own name and by a link that was there before the trace, and
  that the trace removed, could be judged wrongly as the trace's or the person's (by reading).
- S1, `digest`: an index searched through several opens before the first write is called a restore, as in
  v0.10.5.
- S1, `digest`: epochs of fewer than some 16 to 32 files may still be decided a draw with replacement
  (6 of 40 simulated at that size, 5 to 13 of 40 below it).
- S1, `digest`: three to five blocks of neighbours in a shuffled order are called a scan by chance, 17, 12, and 2 of 40
  simulated; none from eight blocks on, and v0.10.5 called nearly all of them one. They are the very orders of a
  validation set read first or a scan resumed midway.
- S1, `digest`, new in this round: a search by one open near the trace's start, of a small file written later, is called a
  restore where its reads add up to about the file (8 pages 82 %, 16 pages 55 %, 256 pages 2 %, none from 1.5 times the
  pages). Counting distinct bytes would close it.

## aeiou-trace: capture, metrics, digest
- S3 common: a program that loads `ckpt.pt` and then saves over it (nanoGPT's resume) is a `keyed` site,
  asked about warm caches; the documented rule.
- S3 common: TensorFlow's `CheckpointManager` writes `*.index.tempstate*` files and removes them after
  the merge: that site's retention is `unsafe`. The files that stay are rightly `keeps 3`.
- ~~S3 common: a scan that workers split by the batch (`DataLoader(shuffle=False)`) had the order `other`, and the
  answer `sequential` was refused.~~ b9519af2, 4ad4fa23, 8040c177, b7e8c9c4.
- S3 rare: scans now `undecided` that v0.10.5 called sequential; the answer `sequential` is taken: three pieces
  with the last first, `Pool.map` twice over the same files in one pool, k-fold with each validation fold first,
  three directories out of order, a few middle files read as a warm-up. A coin test on all the jumps would bring
  most back.
- S3 rare: a scan split by workers and followed by a few random reads is `sequential`; v0.10.5 said `other`.
- S4 common: `make -j` is noted `threads_without_clone` though each process's `vfork` or `clone3` is in
  the trace, two being unfinished at once. Bytes, reads, and writes are right.
- S4: of saves over one name that end in a crash, the one held is the torn one.

## aeiou-trace: export and replay
- S3 rare: under an object endpoint, a GET the store answered 404 is not sent, and the run then says that
  a failing call succeeded and that the system under test differs.
- S3 rare: a client that sends an upload's parts in parallel (minio-py's default) cannot be replayed on an
  object store; refused before the gate (`FS_API_SWEEP.md`, S-29).
- S3: a trace whose `O_DIRECT` was cleared exports a `direct` mark that v0.10.5 and older refuse at load.
- S4 rare: an `F_SETFL` in flight while other tasks rename its file adds one synthesized open to the export.
- S4: `compare` of a cmake capture's `metrics` with its `dry-run --metrics` exits 1, at a distance of 0.004: the
  `mkdir` of the root and `FICLONE` are counted and not exported; as in v0.10.5.

## Scripts that make parameters
- S3 rare: `hdf5_map` lacks h5py's `flock(LOCK_SH)` and `lstat` at each open; on NFS a lock is a request to the
  server, one a sample. The README's Limits do not say so.
- S3 rare: `dcp-load`: a `.metadata` longer than a small buffer is planned in far more reads than it takes
  (163,604 bytes at 4,096: 40 for 7).
- S3 rare: `dcp-load`'s `params.py` says nothing of its keys where the one a job loads is under a hundredth of the
  bytes (a LoRA adapter beside its base), or where names are flat with a prefix; a model nested by layer under one
  key lists its layers, which helps nobody.
- ~~S3 rare: `aeiou-params safetensors --tp 4` replicates gpt-oss's fused experts, 82 % of the bytes, without a word.~~ 46e198a2.
- S3: `trees.py`'s refusal of blocks that are not 64 tokens does not say that they can be regrouped to 64.
- S3 rare: `hops.py` prints a negative `degree` for an index of uint8 or int8; the plan is right.
- S3 rare: `diskann_build`'s merged graph over 1 GiB is written in calls of 1 GiB by DiskANN's source, of 2 GiB by the
  plan (by reading).
- S4: `diskann-build`'s `params.py --set write_alone=8191` still says "write_alone is 1024" of an older library's trace;
  the value set is the one used.
