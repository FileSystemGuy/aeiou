# Release-candidate 8 review: minor findings, listed and not fixed

The S3 (misleading) and S4 (cosmetic) findings of the seventh round (`RC8_BUG_LOG.md`; the levels are
`RC6_BUG_LOG.md`'s), started 2026-12-31 on v0.10.4, the trace tools and the scripts that make
parameters only, for the user to pick from, with the few rare S1 and S2 left on purpose, first.
Reach: common, an ordinary user meets it, or rare. One that is fixed is struck through, with its commit.

## Rare S1 and S2, left with the reason
- S1, `aeiou run --clean-namespaces` over a trace: a file that was there, opened with `O_CREAT` and
  neither `O_APPEND` nor `O_TRUNC`, whose bytes no call shows before the trace's own write (`truncate -s`,
  `dd conv=notrunc`, `fallocate -l`, a program that writes first and asks the size after), is still listed
  as made and removed, as in v0.10.4. Replay on a copy.
- S1, the same where the program opens the file, renames it, and only then asks its size; and, by reading
  alone, where an NFS client answers ENOENT from its cache for a file another host has just made.
- S3, a `FICLONERANGE` is not followed by the export.
- S2, a fresh log of which the trace says nothing (`echo x >> run.log` of `dash`, or of `bash` under eBPF)
  is refused on a second replay with the option until removed by hand. On purpose: it may be yours.
- S2, a set of several nodes that share one log: a second replay with the option is refused, also where
  the log is in a directory the trace made. On purpose: a node's own directory of the same name cannot
  be told from the shared one. Remove the log by hand.
- S2, a trace that copies into a file in the kernel (`cp`, `shutil.copy`), writes to it, and reads it
  back is refused by `aeiou run`, which cannot make the copy; `check` and `dry-run` warn. v0.10.4 read
  a hole there and said nothing. A `copy` line in the trace file is the proposal.
- S1, two DiskANN builds of one prefix in two directories of one trace are still summed in `params.py`
  (read, not run).
- S1, strace capture of a command that crashes: a message strace writes in its last 10 ms, before its
  own core, goes unsaid; as in v0.10.4, by reading, never met.

## aeiou-trace: capture, metrics, digest
- S3 rare: a set of names of letters (YouTube ids, words) costs about 25 KB of memory a file in
  `digest`: 60,000 files took 1.5 GB and a 77 MB document. The template a name is documented, its cost not.
- S3 rare: `strace -i`, `-n`, and `-t -r` together are refused as "not an strace"; the message gives the
  right line.
- S3 rare: saves are still parted by time where one process writes its own shards with a pause between
  them, where the rank is in the directory's name (`step-1/rank-0/x.pt`), and where there is one save
  directory: `keep` and `passes` can be refused on a count of bursts.
- S3 rare: a request log shows no process's end, so a process a save is `staggered` there.
- S3 rare: a parent that forks writers and saves too is `staggered`, unless its own saves come last.
- S3 rare: `strace -qq` prints no process's end, so a process a save is `staggered` there.
- S3 rare: a capture of `aeiou run` replaying a program that starts a thread or a process a save reads
  `staggered`, and the capture's export reads as one process's threads. Digest the original.
- S3 rare: S3 server access logs are stamped to the second and are not warned of, as a `-t` trace is.
- S4: `strace -ff`'s files are read only after `strace-log-merge`, which works; no guide says so.
- S4: `names_not_utf8` is noted on traces that print buffers though every name was UTF-8.
- S4: a file opened many times alone gets "choose refuted: 100 full passes of equal length 1 over 1
  paths"; over one path the two are the same.

## aeiou-trace: export, replay, compare, object logs
- ~~S3 common: Python's `stat("")` (ENOENT, where the working directory is under the root) is read as a
  stat of the root, so many a Python trace replays with "WARNING: 5 call(s) the trace shows failing
  succeeded in this run".~~ f78b5a03.
- S3 rare: several processes racing to make one log: it is not in `creates`, as in v0.10.4, so a fresh
  replay now warns falsely that it writes to what it did not make (about 1 run in 6 of such a trace).
- S3 rare: `mv t cur` over a link the trace made: `cur` counts as there before and is not in `creates`.
- S3 rare: rotated logs in doubt are to be removed by hand before each replay.
- S3 rare: an export of this round under v0.10.4's runner: `in_doubt` is ignored, and a second replay
  appends again, exit 0.
- S3 rare: an object log in which the program ~~lists a prefix it filled itself, or~~ (S2 common, mended:
  `RC11_BUG_LOG.md` 7) deletes a key never there, is refused under an object endpoint ("No such file or directory").
- S3 rare: aeiou-trace(1) says an object log's export runs "against the declared endpoint"; nothing
  says that needs an `s3` namespace over the keys, whose root must be empty.
- S3 rare: an object log's export replayed under a directory stops at its first PUT unless its
  directories are made by hand; not checked before the gate.
- S3 rare: a file from `dry-run --emit-trace` of dcp-save, mdtest-hard, md-workbench, or ior-hard is
  refused as a `trace` node: a tolerated unlink or mkdir is written as succeeding, as documented.
- S3 rare: `compare --judge` of a small `aeiou run`'s strace with its own dry run says "not accepted":
  the runner's own lanes are set aside from the structure but, as documented, not from the numbers.

## Scripts that make parameters
- S3 common: FAISS's `params.py` does not say when the popular lists are the large ones, and the plan
  then reads fewer bytes than the search: 11 % on 60,000 windows of text, 38 % on strongly clustered
  vectors (the README's 5.7 % is SIFT's). It holds what it needs to print both.
- S3 common: Python 3.14's `open()` buffers at least 128 KiB. The defaults that are `st_blksize` name no
  version: `npy_per_sample` (`hdr_read`, `xfer`, `inv_read`), `dcp_load` (`buf`, `meta_buf`), `dcp_save`
  (`buf`, `xfer`), `lmcache_shared_fs` (`buf`). Each is a parameter: `--param NAME=131072`.
- S3 rare: `dcp_load`'s `read_order` is still described as "sorted by name", wrong for a nested
  checkpoint; the text is in the AST, so correcting it moves four cases' workload ids.
- ~~S3 rare: `aeiou-params safetensors --tp 4` on Mixtral leaves the experts (w1, w2, w3), 72 % of the
  bytes, replicated without a word.~~ 46e198a2.
- S3 rare: `npy_per_sample` at a buffer of 8 to 64 KiB plans one read a file too many.
- S3 rare: an npz of many small members, all loaded: 63 reads planned at 4096 for 60 real.
- S3 rare: the KV mechanism's README gives `holds --timeline serial` as 39,881 chunk reads at 2 GiB;
  the script prints 40,822, as `DESIGN_REVIEW.md` has it.
- S3 rare, read in vLLM's source and not reproduced: `fit.py` counts a conversation held whole as cut
  when its length is a multiple of 16; it feeds a retired abstract.
- S3 rare: `judge` divides by zero for a seed whose window holds no request (read, not run).
- S4: at `--tp 1` a row-parallel tensor is planned as one read a row.

## contest.py (found before the release)
- S4 rare: a stop that comes after the contest has written its report and as it returns gives a traceback and
  exit 1; nothing is left running.
- S4 rare: two different signals at one instant make Python print "Signal N ignored due to race condition".
- S3 rare, by one run: a stop during the check of an `mpirun` that hangs leaves that `mpirun`'s own child.
