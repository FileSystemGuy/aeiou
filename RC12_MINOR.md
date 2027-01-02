# Release-candidate 12 review: minor findings, listed and not fixed

The S3 (misleading) and S4 (cosmetic) findings of the eleventh round (`RC12_BUG_LOG.md`; the levels are
`RC6_BUG_LOG.md`'s), started 2027-01-01 on v0.10.8 and the digest change after it, the trace tools and the
scripts that make parameters only, for the user to pick from, with the S1 and S2 left on purpose, first. Those
of `RC11_MINOR.md` and the lists before it that no round has fixed still stand. Reach: common, an ordinary
user meets it, or rare. One that is fixed is struck through, with its commit.

## S1 and S2, left with the reason
- ~~S1, the KV fit's shared prompt stays a judgement, its rule now changed for the fourth time
  (`RC12_BUG_LOG.md` 3): sessions that each pin a document or a profile of one size have it taken as shared;
  chats whose prompts end in per-turn text that the next drops, the question kept, get 0 (44 of 70 made
  traces; the line names a length within 3 blocks of the truth in 39). Block ids are each session's own, so no
  trace tells. Check the line printed, and state `--main-prefix N`. A cure is a design change, for the user:
  the fit asks for the length, or stops, where the trace leaves it open.~~ The fit asks for the length, always, since 2027-01-01, RC13.
- S1 rare, `digest`: a store or cache started again in one trace whose hits are exactly one file, or one
  directory's, is taken for a job that resumed (`RC12_BUG_LOG.md` 8), and its `reuse`, `keys`, and `requests` are
  refused; a job that saves once a start stays `keyed`. The trace shows the same for both.
- S1 rare, `digest`: Parquet of one sample a row group, two workers that each keep a file open: 1 of 5 captures
  was parted into a `set` and a `within` site, by how much of each file was read.
- S2 rare, `digest`: full validations before training and after each half epoch, of more than half as many
  files as are trained on, no workers: the true `passes` is still refused. Tried by the attacker, not run over
  the kept captures: trust equal passes only where the files are under 1.25 times their length, not 1.5.
- S2 rare, object log: a multipart upload with one part refused, not sent again, and aborted is replayed as
  an empty object, so a later GET of the key's older object stops the replay.
- Exports of object logs made by v0.10.8 or older still hold directory markers: export the log again.
- S1 rare, a replay on a copy whose link leads out (`RC12_BUG_LOG.md` 12): a file outside is still lost where
  several instances of one actor (`count: 2`, `--replicas 2`) replay one trace that moves such a link on one tree
  (12 of 50 runs; to mend: judge it as a trace run again), and where a loop turns ten or more names round (the
  check looks eight rounds ahead). As in v0.10.8.
- S1 rare: a copy made by `cp -al` shares its files with the original, and a directory mounted below `--root` is
  written like any other: a replay changes both. Not looked for; copy with `cp -a`.
- S2 rare, new: refused, where v0.10.8 ran it: a first trace that moves or removes a link leading out and makes a
  directory of its name, and a second that writes there; and such a link on a host that runs none of the trace.
- S2 rare: a job that keeps its checkpoints, or makes a directory, through a link inside the root is refused on
  every tree: the export has one file under two names. Nothing is lost.
- S2 rare: in place with `--clean-namespaces`, a person's `latest` that the job moves by `ln -sfn` may be refused,
  the tree untouched; and at `--time-scale 0` a replay that moves `latest` can stop half way.
- S2 rare: a trace of `rsync --link-dest` passes the gate and stops half way at a file it had linked.

## aeiou-trace: capture, metrics, digest
- Common: one data set whose files lie on both sides of eight reads an open (Parquet files of few and of many
  row groups) is a `set` and a `within` site; no line gives the total (documented).
- S3: a false "1 pass" is now taken of epochs that each stop after another part of the set, of one traced rank
  of a DistributedSampler, and where one file is read once more; no small sound rule was found.
- S3: `pyarrow.dataset` keeps footers after the first epoch, so `size` is `drawn` and "per-path" refused.
- S3 rare: one range query over several sqlite shards run three times refuses "1 pass".
- S3 rare: files appended to by parallel jobs, then merged and removed together, have retention `unsafe`.
- S3 rare: saves of several shards with pauses between them are counted a shard each (8 saves as 32), and
  `keep 8` is refused; the burst rule of `RC8_MINOR.md`.
- S4: a trace of 20,000 processes one after another takes 14 s for 3 s before.
- S4: an `undecided` order can carry `sorted: text`.
- S4 rare, `capture --endpoint`: where `100 Continue` comes in one call, its blank line in the next, and the last
  answer in small pieces, that answer is missed and the connection's later answers go to the request before
  theirs (as in v0.10.8; it takes reads of a fixed 23 to 30 bytes, which no client tried makes).
- S4: a socket closed by `fclose`, `close_range`, or `closefrom` in the middle of an answer's head keeps one of the
  capture's 64 buffers until its number is connected again; after 64, such heads are cut.

## aeiou-trace: export and replay
- S3 rare: a file that another lane makes longer (`tail -f`, sqlite's log) stops a replay under `--posix mmap`,
  and the message blames the storage; the other backends replay it.
- S3 rare: a log of directory markers only is refused, with the reason; v0.10.8 exported it.
- S4: the manual page's `marked` holds for markers written, not for those only looked at.
- S3, runner: `maxrss` counts the peak memory of the program that started `aeiou` too (`ru_maxrss` keeps it over
  `exec`): 1,012 MiB reported of a run of 11 when a Python program holding 1 GB started it, as a driver in Python
  would. `VmHWM` of `/proc/self/status` has no such past. It also fails three tests of `tests/object.rs` when started so.
- S3: the warning of what a hard link or a copy kept names no file, since the export has their number alone.
- S3: a key another person adds below an output namespace's prefix after the first replay goes with
  `--clean-namespaces`; aeiou(1) speaks of what earlier runs wrote.
- S4: the check of links adds 1 to 2 s to a trace of 200,000 to 400,000 lines. Without it, a trace of 400,000
  lines that makes no directory did not end in 100 s (200,000: 7 s), in v0.10.8 as now; not looked into.

## Scripts that make parameters
- S3: `search.py --threads 1 --cache N --cache-mechanism 2` of diskann-search hangs inside diskannpy 0.7.0; the
  guide's two threads do not.
- S3 rare: a session that opens with a side call (a title) longer than the shared prompt has the call's first
  blocks taken for the prompt.
- S3 rare: safetensors-load with `pp` 2 set by hand plans every stage to read the whole model; not in its Limits.
- S3 rare: `aeiou-params check` passes a negative count and `workers` 0, which the run refuses.
- S3 rare: a criterion of a `case.toml` under another name (`[[criteria]]`, `[[check]]`, `[[case.constraint]]`)
  is still dropped without a word; `[[constant]]` with an `expr` is refused as a slip of `constraint`.
- S3 rare: for a case with `[[runs]]` and no `[[run]]`, `aeiou-build` exits 0 without a word; `lock` refuses it.
- S4: dcp-load's `params.py` ends in a traceback where there is no `.metadata`.

## Not reached this round
- Real NFS, a real AWS log, separate hosts, a GPU, eBPF and root captures, traces of several gigabytes, Lightning
  and the Hugging Face Trainer themselves.
