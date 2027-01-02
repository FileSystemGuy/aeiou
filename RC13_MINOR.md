# Release-candidate 13 review: minor findings, listed and not fixed

The S3 (misleading) and S4 (cosmetic) findings of the twelfth round (`RC13_BUG_LOG.md`; the levels are
`RC6_BUG_LOG.md`'s), started 2027-01-01 on v0.10.9, the trace tools, the collection of traces, and the scripts
that make parameters only, for the user to pick from, with the S1 and S2 left on purpose, first. Those of
`RC12_MINOR.md` and the lists before it that no round has fixed still stand. Reach: common, an ordinary user
meets it, or rare. One that is fixed is struck through, with its commit.

## S1 and S2, left with the reason
- S2 rare, since round 12, known: with a link inside the root, `chdir(link); mkdir("tmp")`, files, `rename("tmp", "final")` is
  refused by the replay, where v0.10.9 ran it; the export warns. It needs the trace read ahead.
- S1 rare, documented, open: a job that renames or removes a person's file by the name of a link that nothing else in the trace
  shows, and then makes a file of that name: `--clean-namespaces` removes the person's file, as with exports of v0.10.9 and older;
  use it on a copy. A proposal that closes it, the option removing only what a replay recorded as made, waits for a decision.
- S1 rare, warned of at the export: after a `cd` through a link and a rename before the directory is shown, a plain replay can
  write over a file the program had moved aside (`log` to `log.1`), as v0.10.9 does.
- S1 rare, `digest`, new: folders read in turn, more than ten of some 13 files or fewer each, by 8 to 16 workers or by
  several processes that each read the whole list, are `sequential` where v0.10.9 said `other` (20 of 2,194 made lists, none
  a usual job; `RC13_BUG_LOG.md`, the scan of several ranks). v0.10.9 says it too of folders of 5 files.
- Limit, said by `digest` and `export` (`RC13_BUG_LOG.md` 4): the requests an async client has in flight at once on one
  thread are one lane, one after another in a replay. Lanes of their own for them are a design change.

## aeiou-trace: capture
- S3 common among io_uring programs, eBPF: threads with a ring each, a close that completes after another thread's
  open took its number: a false "the trace is incomplete", closes dropped and opens made up (1 in 1,000); reads and bytes right.
- S3 common, eBPF: CAPTURE.md's `cp` and `setcap` lines leave `--endpoint` refused, the library not copied beside; the message says so.
- S3 common, strace: no document says that `sudo`, `ping`, and other setuid programs fail in a captured job.
- S3: an `LD_PRELOAD` of the user's that prints at load has a whole strace capture called INCOMPLETE.
- S3: once the command has ended and a child of it runs on, the tool waits without a word.
- S3: a full disk has strace print a line for every second call on the job's standard error.
- S3: aeiou-trace(1) says the `source` check uses the line's filter; it does not.
- S3 rare: a second word after `--tokens` on the command line is kept in the record, as `--pat`'s is (documented).
- S4: on an overflow the eBPF box also blames descriptors received over a socket; the digest of an eBPF capture
  advises one; under no-new-privs the message asks for capabilities the file has; "waived: alone, alone, alone".
- S3, eBPF: after one Ctrl-C the tool waits for what the command left without saying for what; with an idle daemon (ssh-agent)
  until a second one, and the capture of such a job is always called incomplete.

## aeiou-trace: metrics, digest, compare
- S3 common: a site that only writes is asked whether the bytes read from a file are a property of the file.
- S3: `compare --judge --self` of a right abstract with a validation after each epoch fails on reuse distance alone
  (0.312, 0.133 allowed): a dry run has no time, so its validation does not wait for the training.
- S3: `model.safetensors`, written under a temporary name and renamed, is a `set` where a resumed job reads it.
- S3 rare: repeated augmentation (each sample three times in a row) refuses the owner's `passes`.
- S3: a store whose root pages are read again at every lookup is `skewed` although its records are read evenly.
- S3: right verdicts that are undecided since round 12: `other` of one folder with shuffled training and in-order
  validation of a few files over many epochs, and of a fixed order by size over many epochs.

## aeiou-trace: export and replay
- S3: a replay refused for a key that the program made by a copy says "an earlier replay may have" removed it.
- S3 rare: the refusal for an input whose size has changed does not say that an earlier replay may have changed it.
- S3 rare: a clock set back during a strace adds its length to the replay, with no word.
- S3 rare: a job that enters a directory by a link and makes a directory there before it opens a file by a relative
  name (`os.chdir(link); os.makedirs("ck"); open("ck/t", "w")`) is warned of at the export, and its replay stops with ENOENT.
- S3 rare: a second replay, after --clean-namespaces removed a file the trace had truncated, can do a directory's rename
  that had failed in the trace, and so move a person's directory, its contents whole.
- S4: aeiou-trace(1) does not say that the replay of the case above (`mkdir` and `rename` right after the `cd`) is refused.
- S4: an export takes more memory than v0.10.9's: 361 for 309 MB on 1,000,000 lines, 639 for 401 MB with 125,000 linked directories.

## Object logs
- S3: a capture directory and `--root BUCKET`, from a directory that holds one of the bucket's name, reads trace.txt.
- S3 rare: a presigned DELETE, or one with `?versionId=`, is no unlink in the library's log.
- S3: an untrusted certificate is said as "error sending request" after 10 tries, with no cause.
- S3: CAPTURE.md's line for several nodes leaves out `--source`, which is then required; the message says so.
- S3 rare: merged MinIO logs of nodes whose clocks differ by 1 ms, and some GETs closed early under load, give a
  false warning of requests in flight at once.
- S3 common: a job that commits its checkpoints by a copy inside the store and deletes the older ones is refused
  at the delete of one the trace never read; the message says why, and `--exclude` of those keys replays the rest.
- S3: a copied object that the run asks for is to be put there after `aeiou datagen`, which refuses a root that
  is not empty; neither the message nor the man page says so.
- S4: an answer whose head came in two reads has the first part's headers, `truncated` (`heads_cut`), as documented.
- S3 rare: a chunked answer to a ranged GET, closed early, counts the whole range.
- S4: a secret of plain words (a passphrase) or of digits alone after `?token=` in a file's name is not redacted.

## Scripts that make parameters
- S3 common: a fragment of a case edited after `aeiou-params lock` changes nothing until the case is locked
  again, as documented; the dry run prints the old value with that file as its source, and no warning.
- S3 common: dcp-save's `toy-6-items` holds for the 2 replicas it declares; `--replicas 8` plans four times the
  checkpoint without a word.
- S3 rare: `--main-prefix` given in tokens runs, and only the line "longer than every prompt" shows the slip.
- S4: `trees.py fit -o` into a directory that is not there ends in a traceback after the fit.
- S4: `aeiou cases NAME` does not know one's own locked case: it reads the index, as documented.
- S4: dcp-save plans `.metadata` as one write; a real one of 228 kB took 4.

## Not reached this round
- Real NFS, a real AWS or S3 Express log, separate hosts, a GPU, traces of several gigabytes but one made of 1 GB, JAX,
  orbax, Lightning, pyarrow and s3fs over https, HTTP/2, uvloop, `--s3 async` with copied objects, conda; the real
  applications of safetensors, file-per-sample, TFRecord, HDF5, and IO500, which earlier rounds drove.
