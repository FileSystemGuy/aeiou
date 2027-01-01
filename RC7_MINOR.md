# Release-candidate 7 review: minor findings, listed and not fixed

The S3 (misleading) and S4 (cosmetic) findings of the sixth round (`RC7_BUG_LOG.md`; the levels are
`RC6_BUG_LOG.md`'s), started 2026-12-31 on v0.10.3, for the user to pick from, with the few rare S1
and S2 left on purpose, first. Reach: common, an ordinary user meets it, or rare. One that is fixed
is struck through, with its commit.

## Rare S1 and S2, left with the reason
- S2, `aeiou`: an instance under a condition removes a file another wrote, writes it anew shorter,
  and reads past its end: the plan has the full length, the run stops there, and no dry run warns.
  `Writers::shared` is false for a writer under a condition on its instance. A fix changes plans.
- S1, `aeiou`, a file system without hard links: two commands can still both take one root's claim,
  where one is stopped for over a second as it fills its own, or where a second empty claim follows
  the first (`take` waits for the first alone). Found in a model of the protocol, not in a run.
- S1, `aeiou datagen --resume` over a claim of another host judged dead by its manifest while its
  owner is just ending: the same, in the model alone.
- S1, eBPF capture: programs whose threads each register a ring, and other uses of several rings by
  registered index, are called incomplete, not resolved. A probe that copies the arrays of ring
  registration and of `FILES_UPDATE` would name every slot; proposed, not built.
- S1, eBPF capture, two programs written to break it, on a ring with `IORING_SETUP_DEFER_TASKRUN`: a
  close or a `FILES_UPDATE` of a registered slot that has not run when the slot is changed another way
  leaves a wrong name, the capture complete. Both are taken as done when issued; to wait for their
  completion where there is one is the proposal.
- S2, eBPF capture: a slot the kernel chooses, closed by a request that is `IOSQE_ASYNC` and skips its
  completion: some reads have no name, and it is said.
- S1, `aeiou run --clean-namespaces` over a trace: a file that was there and that the trace opened with
  `O_CREAT` alone, no other call showing it, is listed as made and removed; so is one path in 10,000
  random traces, of two racing renames of one name. A file exported by v0.10.3 from a program that ran
  `mv` is to be exported again; given the option all the same, it can lose the person's file.
- S1, a second replay on one tree of a trace that itself removes or renames over what was there loses it
  as the program run twice would; the run says so first, and to replay on a copy.
- S2, `b200.sh`: whole files of another revision in the cache count as this one's room; a model in
  `--download-dir` is not looked for, and is refused.
- S1, the deprecated Python `aeiou-datagen` prints the password of `AWS_ENDPOINT_URL` on the terminal
  in a traceback. It goes with the tool.
- S2, an endpoint `s3://TENANT:BUCKET/a@b` (a tenant's bucket and an `@` in the prefix) is refused: it
  cannot be told from a key and its secret.

## aeiou
- S3 common: `aeiou datagen --case parquet/imagenet-rows --param samples=1000` is refused with "a
  25-byte page header, the layout predicts 26"; a multiple of 64 works, and neither the message nor
  the dry run says so.
- S3 rare: a loader whose batches are not all taken passes `check` and `dry-run` and is refused at
  the run's end, after all its I/O.
- S3 rare: `--cache direct` refuses an unaligned write in mid-run, not before the gate.
- S3 rare: multipart uploads a SIGKILL left stay through `--clean-namespaces`; aeiou(1) says so of
  datagen only.
- S3 rare: two output namespaces given one directory by two `--endpoint`s are accepted, and one
  manifest replaces the other.
- S3 rare: a pattern naming an undeclared field passes both checkers (a hand-written AST).
- S3 rare: an unescaped `@` in the path of `AWS_ENDPOINT_URL` whose host has a port is refused (write
  `%40`); where the host is an IPv6 literal it is taken, and an error then names the wrong server.
- S3 rare: a proxy password with a backslash ends in "builder error", with no variable named.
- S3 rare: `datagen --resume` with an empty `AWS_ENDPOINT_URL` names AWS only in its error.
- S4: a hook's secret given by position (`curl -u joe:PW`) is shown, and some harmless text is not.
- S4: under `--ignore-space` no read past others' writes is warned of; of two hosts only the one that
  reads says it.
- S4: a claim's "another command is taking over" gives `rm` even where this host sees its owner alive;
  a killed taker's `.next` and `.tmp.HEX` stay, harmless.
- S4: "finish it with `aeiou datagen --resume ROOT`" prints ROOT unquoted.
- S4, a test: `a_close_that_fails_fails_what_wrote_the_file` has the single sweep its neighbour had.

## aeiou-trace
- Proposal: a buffer shuffle (WebDataset's, tf.data's) is called `permuted`, which is how a full
  shuffle is; telling them apart by how far each sample moved gave no false alarm in 840,000 true
  shuffles.
- S3 rare: a hash store of which two or three files were seen, their directories all digits, reads as
  numbered directories.
- S3 rare: words with a digit or an inner capital after `.tmp` (`.tmpckpt01`) are one temporary name.
- S3 rare: a file opened twice in a row for each sample gets `selection: undecided`, whose advice
  would change nothing.
- S3 rare: an io_uring program under strace has "read 0 bytes" and "the trace decides every verdict",
  its rings only in `not_counted` (`CAPTURE.md` says so).
- S3 rare: files filled by `sendfile` or `copy_file_range` are `metadata: no data moved`.
- S3 rare: an export's metrics differ from its strace's where processes end with a shared descriptor
  open; the export has no line for a lane's end.
- S3 rare: traces of git cannot be replayed, `link` having no op; the refusal names it.
- S3 rare: a received memfd opened as a Python file makes an eBPF capture incomplete.
- S3 rare: the conversion of an eBPF capture takes up to half as long again as v0.10.3's where a
  thousand io_uring chains are in flight at once (11.2 s for 7.3 s, a million requests).
- S3 rare: 58 of 4,800 made-up traces with heavy races replay once where v0.10.3 replayed them twice.
- S4: hash stores of one-digit levels, of suffix levels, or a fan below a fan stay split.
- S4: a file really named `x (deleted)`; a pty said to be received over a socket; `capture.json`
  keeping `s3://KEY:12/SECRET@BUCKET`.
- S3 rare, aeiou-launch(1): the example names a relative lock; the remote shell starts in `$HOME`.
- S4: `aeiou-launch` over a capture says "the run did not pass (status 3)" of a traced command that
  itself ends with 3.

## The kits
- S3 common: FAISS's `params.py` never writes `slot_bytes`; for lists over 256 KiB the dry run warns
  of the cut without the parameter to give.
- S3 rare: FAISS's `params.py`: `--set threads=N` with `--batch` left at 1 multiplies the reads;
  without `--queries`, as v0.10.3's README had it, 200 calls are planned; a short last call is counted
  whole; a traceback where `nprobe` exceeds the lists.
- S3 rare: `hops.py` fits a trace with marks to the wrong index, as every version did, and now without
  `near`. A refusal by the medoids' sectors was tried and works; a test's made-up trace must change.
- S3 rare: `hops.py` on a cached search traced with `--batch` takes a thread's run for one query.
- S3 rare: `dcp-load`'s `params.py` counts in its warning what one other rank alone holds; a
  `single_file_per_rank=False` checkpoint is told to set `thread_count` to 1, which it was.
- S3 rare: `dcp_load` under a buffer below 4,096 bytes, and items just over a larger one, are a few
  calls off (its README).
- S3 rare: `io500_counts.py` says how to run a configuration `contest.py` would refuse.
- ~~S3 rare: `aeiou-params safetensors --tp 8` on names that are not Llama's marks every tensor
  replicated and does not say that none was split.~~ 46e198a2.
- S3 rare, B200.md: `HOSTS` is to be set on one node only, the others idle, which it does not say.
- S3 rare, `b200.sh`: a phase run by name after `all` renews the results' tarball and not the
  traces'; packing by hand beside a running engine whose log holds the token cuts that log off; with
  `HF_HUB_OFFLINE=1` a model in part only warns; every phase gone in mid-pack replaces the last good
  tarball, saying so.
- S3 rare: `heldout.py point --trace` stops with an IndexError on requests of no service time that
  start together.
- S4: a `--fit` that is no JSON is refused without its name; a token stays in a file whose name holds
  a newline; a `cap` linked to `OUT/pack` packs the tarballs into themselves.
