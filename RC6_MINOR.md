# Release-candidate 6 review: minor findings, listed and not fixed

The S3 (misleading) and S4 (cosmetic) findings of the fifth round (`RC6_BUG_LOG.md` says what the
levels are), started 2026-12-30 on v0.10.2, for the user to pick from. Not fixed on purpose: each
round's new code was a source of the next round's bugs. Reach: common, an ordinary user meets it,
or rare. One that is fixed is struck through, with its commit.

## QUICKSTART.md and the manual pages
- S3 common: QUICKSTART.md says `--expect-demand` "refuses a run whose demand differs"; it fails the
  run after it has run (an hour and a quarter for Scout). Say so, and to compare the dry run's
  `demand` line first.
- S3 common (several hosts): aeiou(1) says `--expect-demand` is applied to each host's own demand; it
  is applied to the merged one, as its own later line says.
- S3 common: aeiou(1) calls `window p99` the worst ten-minute window's; it is five minutes.
- S3 common: QUICKSTART.md says the IO500 contest's three arms "do the same work"; true of the first
  round only, as `contest.md` says.

## aeiou and the workloads
- S3 rare: `dcp-load`'s case READMEs do not say how to write their checkpoints, or say that no case
  does, where `aeiou cases NAME` prints commands that work.
- S3 rare: `faiss_ivf_ondisk` plans `nprobe` above `lists` with no word; FAISS caps it.
- S3 rare: `parquet_stream` takes `--param xfer=`, which no statement reads.
- S3 rare: a parquet corpus of very small or large samples is dry-run and then refused by datagen
  ("varint band"), with neither the parameter nor the range that works.
- S3 rare: `--param workers=0`, a PyTorch setting, is refused with no reason.
- S4 rare: a dry run's walk of the state at time zero always says `0 ops so far`.
- S4: "an B200" in `unet3d-b200/README.md`; `npy-8mib/DESCRIPTION.md` says "~140 MiB .npz per
  sample"; `lmcache-shared-fs/README.md` has sharegpt-chat's reader moving on `metadata` too.

## aeiou-trace
- S3 common: `metrics` of a program that reads by mmap alone says `read 0 bytes` and never names
  `mmap`, which the manual page says it would.
- S3 common: `NAME.answers.json` holds the trace's path, which the digest leaves out.
- S3 rare: a replayed trace whose file was made by `cp` or `cat` (`copy_file_range`) stops with a
  short read that blames the dataset.
- S4 common: `metrics` counts threads that made no call under the root.

## The B200 kit
- S3 rare: PROM's default port, 9400, may be NVIDIA dcgm-exporter's too; the check refuses it, and
  B200.md could say so.
- S3 rare: B200.md does not speak of a container's small /dev/shm.
- S4: `plan` says "done" of what it only lists; Ctrl-C under `all` says nothing on the screen; every
  command of the guide begins with `sudo`; `status` as another user than root is noisy.

## From the review of the changed code (added the same day)
- S3 rare: the `limits: threads` estimate does not count the thread pools kept between forks (67 said,
  930 there, in a shape made for it); the kernel's refusal, later, is well explained.
- S3 rare: a read that stands before a later write of its own actor is not warned of when another
  instance may have made that write already (abstracts with a race only).
- S3 rare: the plan warns `the size is not sure` of a file written before the first barrier and read
  inside a loop that holds a barrier, by an actor that writes it too, where it is known.
- S3 rare: `aeiou-params check` and `lock` take `null` for an integer; `aeiou dry-run` refuses the lock.
- S3 rare: `dcp-save` and `dcp-load` take an `item_bytes` longer than `items` and use the first ones.
- S3 rare: with a jsonschema older than the wheel asks for, `aeiou-params` skips its schema check.
- S4 rare: `check.py` refuses a few malformed fields the runner takes (`provenance`, `submit.join`).
- S3 rare: the host's time in a group's waits may count two overlapping waits of nested groups twice,
  up to the group's own time.
- S3 rare (several hosts): cloned hosts with one hostname and one machine-id take over each other's
  live claim; a host that hangs before datagen's gate is not named; `sudo aeiou-trace capture` under
  `aeiou-launch` gives the rank flags to the traced command; two hosts whose state root nobody shares
  are not warned.
- S3 rare, not tried: a state reset as a user after a run as root should fail on root's directories.
- S4 common: `aeiou-launch n1,n2` takes the list as one host. S4 rare: an IPv6 address cannot be a host.
- S3 common: `bash -c "HF_TOKEN=... torchrun ..."` is recorded as `HF_TOKEN=<redacted>` alone, its command
  lost; `--tokenizer`, `--max-tokens`, `--author` and the like are redacted by the word inside them.

## From the review of the builder
- S3 rare: a case with a `required` parameter stops `aeiou-catalog write` for the whole tree;
  `--workloads DIR` fails where DIR is not named `workloads`; an unrelated `lib/` beside a script's
  directory can fail `aeiou-build`; a negative compute, or a write on a read-only handle, builds and
  dry-runs.
- S4 rare: a Parquet read's length is about 16 KB off for row groups of 16 to 32 MiB with a leading
  column of fixed width; `gaps.py` ends in a traceback on a corpus without `api_time`; two dry runs of a
  recheck write one temporary file (read, not seen).

## From the second reading of the trace tools' fixes
- S3 rare: a right `kept` becomes undecided where any file, a log through `latest`, say, was written through
  a link; a true `unsafe` where any hard link was made. The note says why.
- S3 rare: a name with `..` right after a link in it is read as text, with a warning.
- S3 rare: a path after the word `key` in a script's text is redacted (`grep -r key '/mnt/data'`).
- S3 rare: an old capture taken with a relative root through a link is refused by the root's other name.

## From the review of the DiskANN fix
- S4 rare: `diskann_search` picks a sector uniformly over the index, its header's among them, which a real
  search never reads (0 of 109,860 reads at a million points).
- S3 rare: `hops.py`'s report counts a node of several sectors by its first: `share_of_reads_on_top_1pct_sectors`
  is too high for one (0.091 for 0.059 at 1,536 dimensions), and `distinct_sectors` counts nodes. The fitted
  parameters use neither.
- S3 rare: `hops.py --params` on a trace that starts or ends inside a query can print a hop count of -1, which
  the runner takes as none; and a multi-shard index that lost both its medoids and centroids files is fitted
  as one shard.
- ~~S3 rare: `hops.py` drops the first query of each thread of a trace with query marks, no node cache, and an
  index built in several shards, taking it for the load. The README traces such a search without marks.~~ Fixed
  2026-12-30, ec4bad28 ("RC7: hops.py counted part of the node cache's load of a one-shard index as a query").
- S4 rare: `hops.py` on a trace with no query ends in a `TypeError`, not in words.
- S3 rare, **fixed** since it failed a run of the checks: `aeiou-datagen` over several hosts, rank 0 refused by
  its own server for differing from the first host to connect, could end before the others were told why, and
  they reported `Connection reset by peer`. Nothing was written. Not fixed: a host that connects only after
  the refusal still waits out the connect window (120 s) or hears no reason. The runner's coordinator was fixed for the
  same race on 2026-10-14.
