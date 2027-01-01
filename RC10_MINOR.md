# Release-candidate 10 review: minor findings, listed and not fixed

The S3 (misleading) and S4 (cosmetic) findings of the ninth round (`RC10_BUG_LOG.md`; the levels are
`RC6_BUG_LOG.md`'s), started 2027-01-01 on v0.10.6, the trace tools and the scripts that make
parameters only, for the user to pick from, with the rare S1 and S2 left on purpose, first. Those of
`RC9_MINOR.md` and the lists before it that no round has fixed still stand. Reach: common, an ordinary
user meets it, or rare. One that is fixed is struck through, with its commit.

## Rare S1 and S2, left with the reason
- S1, `digest`: a loader that reads a Parquet row group, or a whole file, for each record, traced for a
  part of an epoch, is still decided a draw of files and `consume` refused, as in v0.10.6: the trace
  does not tell it from a draw. So are five records each read again after one other.
- S1, `digest`: Parquet row groups smaller than the reader's 64 KiB read of the foot: a true answer is
  refused in 3 of 45 captures (43 in v0.10.6).
- S1, the KV fit (`trees.py`, and the abstract with it) adds at least one block a plain step, so a trace
  whose turns are mostly within one 64-token block grows too fast: 95 chunk stores judged for 53. Exact
  from 1 to 11 blocks a turn, and within 2 % on ten AgentX sessions. Mending it changes the AST, and with
  it the KV cases' locks, plans, and demand fingerprints: for the refit of the growth model.
- S1, `aeiou run --clean-namespaces` over a trace: a file of the person's that another program renamed or
  made at a name of the trace's during the capture is listed as the trace's, where no call shows it; so
  are some where a process was killed inside a `rename` and the name made again, and a hard link to the
  person's file over a name once the trace's. All as in v0.10.6. A plain `O_CREAT` open of a file that no
  call shows is in `RC8_MINOR.md`. Use the option on a copy.
- S2, `heldout.py`: `KeyError: 'z_sub'` or `'z_main'` on an `agentx.py sessions` fit where no agent has three
  growing requests (2 of 81 fits of one to eight corpus sessions). A refusal at the fit is the likely answer.
- S2, `heldout.py point --trace` stops with a TypeError or OverflowError on block ids that are strings or
  unsigned 64-bit numbers.
- S2, `heldout.py point`: where sub-agents start from the main agent's own prompt and nothing cuts, `--trace` and
  `--fit` disagree (2427 stores and 5322).
- S2, export: two workers that rename one file, the refused call returning first, can still stop a replay (§13).

## aeiou-trace: capture, metrics, digest
- S3 common: files handed in turn to a thread pool (`ThreadPoolExecutor.map`, two epochs) have the order `other`,
  though the merged order is sequential.
- S3 common: with the `pytorch-dcp` record, a DCP save whose shards are equal prints `rejected: ... size per-path: the
  trace decided constant`, an answer the user never gave; and the record answers the shards' label, so the facts of that
  site (ranks, saves, how many are kept) are never asked.
- S3 common: some true draws are now undecided where v0.10.6 decided them, both answers accepted: files drawn with
  replacement and read by a random crop, records drawn from two or three shards or from small sets, `np.fromfile`.
- S3 rare: a least number of passes is no longer given where the parts are not decided, so a wrong low `passes`
  is accepted (four ranks that each load a file once take 1 as they take 4).
- S3 rare: a file whose first line is read by an open of its own before each scan counts twice the passes.
- S3 rare: Ctrl-C in the interview loses every answer given; Ctrl-D keeps them, and nothing says so.
- S3 rare: opens through io_uring's direct descriptors are noted and reach no verdict. Under strace a removal through a
  ring is not seen at all, and `kept` is still decided.
- S3 rare: a capture whose tool was killed while strace went on to the end still warns that it is incomplete.
- S4 rare: Unix times of whole seconds (`--absolute-timestamps=unix,precision:s`) are refused as "not an strace".

## aeiou-trace: export and replay
- S3 rare: an object log whose program copies objects and reads the copies is refused as missing data; the
  refusal does not name the copies.
- S3 rare: a poller that looks through a person's own symbolic link to a directory makes an input no tree has.
- S3 rare: a log in doubt that the trace then rotated: the second replay's advice to remove it if a replay left it is
  given for the new log, and the rotated one, which holds the person's bytes, is in doubt with no size told.
- S3 rare: the only call that shows a person's name can overlap a `RENAME_EXCHANGE` of it and return after: the name is
  in doubt, and the first replay refused on the tree from before (2 of 27,000 simulated races).
- S3 rare: in a chain of 18 or more overlapping renames that return in the reverse order the last name is listed, as in v0.10.6.
- S4 rare: an S3 access log's request line with an absolute URI and a literal `%41` in the key is decoded once too often.

## Scripts that make parameters
- S3 common: the `npy` and `file_per_sample` READMEs' dry run has no `--st-blksize`: on ext4 `compare` then gives a
  largest distance of 1.000 (0.235 with `--st-blksize 4096`).
- S3 rare: `aeiou-params safetensors` still counts a model twice, silently, where the same names are in two files with no
  index (leftover shards, `.fp16` variants), in two directories, or in cache blobs given by their hashes.
- S3 rare: `aeiou-params safetensors`: a Whisper decoder's shard given without the encoder's is taken with a false sentence;
  "where an engine splits them" is said of a LoRA adapter given alone.
- S3 rare: `aeiou-params safetensors` gives every rank an equal part of a padded vocabulary; vLLM's last ranks read fewer.
  The total is right. An exact plan needs a change of the abstract.
- S3 rare: `dcp-load`'s `params.py` does not say that a checkpoint saved whole by rank 0 is planned as if each rank had a file.
- S3 rare: a fork of a session that repeats its old lines counts twice in `cc_timing.py`.
- S3 rare: `heldout.py point --trace` prints its refusal of nested sub-agents under a traceback.
- S3 rare: `agentx.py fit --abstract lmcache_shared_fs` writes a file that abstract refuses.
- S3: lmcache-shared-fs's ShareGPT recipe greps the server's log before `fit.py` reads it, which drops the lines the
  fit's provenance is read from; and a README still says 39,881 chunk reads where `DESIGN_REVIEW.md` has 40,822.
- S4: BART's and T5's `shared.weight`, a vocabulary, is named as the largest matrix; Mistral's options are not offered with
  `--row` alone.
