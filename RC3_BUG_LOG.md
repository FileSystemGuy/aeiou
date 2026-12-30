# Release-candidate 3 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The second round of the big polishing step, started at 577ec0cf (2026-12-29), after round 1
(`RC2_BUG_LOG.md`); `aeiou-datagen`, the deprecated Python writer, is out of scope except where
other code depends on it. Each entry: where, how it was found, what was wrong, the fix, and the
evidence, so the work can be replayed. A fix that moves a published number is not here until the
user has accepted it.

## 1. A command `b200.sh` started as it was interrupted ran on after it

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200.sh`, `halt`.
- **Found by:** A red CI run (52670501663): an interrupted download was still running after
  `b200.sh stop`.
- **Defect:** `halt` listed the processes of the phase and then signalled them. A command the
  phase began in between was on no list, and the death of its parent left it running, holding
  the network, the GPUs, or a file system.
- **Fix:** The phase is held (SIGSTOP) before the list is made and let go once it has been asked
  to end, so it starts nothing in between.
- **Evidence:** `test_a_command_the_phase_starts_as_it_is_interrupted_is_ended_too`, which makes
  the gap a second wide, fails before (the next command still runs) and passes after; the other
  tests of test_b200.py pass.

## 2. A compute after a `parallel`'s join was cut short under the thread backends

- **Where:** `runner/aeiou/src/run.rs`, `run_inline`, `Pool::grow`, the loader's worker.
- **Found by:** Second reading of the executor; the same abstract timed under every backend.
- **Defect:** The time a lane had already waited for was kept past a join, a pool thread's next
  fork, and a loader worker's wait, and the next `compute` was shortened by it or skipped.
- **Fix:** It is reset at each of the three.
- **Evidence:** `sync` took 201, 404, and 304 ms where 300, 600, and 500 were due; right on all
  five backends after.

## 3. A step's compute held a sub-actor's under the thread backends and not under the event loops

- **Where:** `run.rs`, `run_inline`, `Pool::grow`; `runner/REFERENCE.md`, step times.
- **Found by:** Two reviewers, one reading, one comparing the report's step times across
  backends.
- **Defect:** A `parallel` holding a `compute` after a `take` was counted in the main line's
  step under `sync`, `posix-aio`, and `mmap` alone, so one abstract had a delay of 33 us under
  one and 4.2 ms under another.
- **Fix:** A step's compute is the main line's own everywhere, and REFERENCE says what `delay`
  then holds.
- **Evidence:** A new test over five backends: compute p50 201 ms before, under 100 ms after,
  the same on each.

## 4. A trace's grouped read waiting on a failed lane was reported as the run's cause

- **Where:** `run.rs`, `trace_group`, `echoes_abort`; `uring.rs`.
- **Found by:** Reading, then a trace whose open fails, three runs of three.
- **Defect:** The thread backends gave EBADF for the read that had no file, in place of the
  open's EACCES or ENOTDIR.
- **Fix:** Such a read is an echo of the failure, not one; the same for a plain read of an open
  that failed.
- **Evidence:** The message named the read and EBADF before; it names the open and its error
  after.

## 5. The event loops kept every execution's tables of a trace, and the files it left open

- **Where:** `uring.rs`, `start_trace`, `finished`.
- **Found by:** Looking for siblings of round 1's bug 141.
- **Defect:** A `trace` node in a loop held its tables and open files until the run's end under
  `io_uring` and `libaio`: 3,000 executions held 3,000 files, EMFILE under a common limit.
- **Fix:** They are dropped as the execution's last lane ends.
- **Evidence:** Open files at most 300 of 300 executions before, at most 2 after.

## 6. `--require-cold` called another user's files wholly cached

- **Where:** `runner/aeiou/src/cold.rs`.
- **Found by:** Reading, against what Linux's `mincore` answers for a file one neither owns nor
  may write.
- **Defect:** The kernel answers `resident` for every page there, taken as a fact, so a run on
  someone else's corpus was refused as warm.
- **Fix:** Residency is told only where the kernel tells it; `--require-cold` refuses with that
  reason.
- **Evidence:** `1 of 1 sampled pages are in this host's page cache` for a file of root's
  before; the true reason after.

## 7. A run-ordered timeline printed a lag of 0 as measured, and took a `--lag-ceiling` it could not cross

- **Where:** `ast.rs` `has_lag`, `exec.rs`, `main.rs`, `case.rs`, `report.rs`, `run.rs`.
- **Found by:** Two reviewers, one with 30 ms added to every `stat` and a lag still of 0.
- **Defect:** A timeline of run order has no planned time to lag, so both KV abstracts reported
  `p50 0ns max 0ns`, and a ceiling or a constraint on it always passed.
- **Fix:** The option is refused there (passed over with a warning from the environment or a
  file), such a constraint is refused as the lock is read, and the report says the lag is not
  measured (null).
- **Evidence:** Exit 0 and `0ns` before; exit 2 with the reason, and `not measured`, after.

## 8. A write longer than one call moves was called a quota or a file-size limit

- **Where:** `run.rs` `settle`, `over_one_call`; `limits.rs`.
- **Found by:** Reading round 1's own message for a short write.
- **Defect:** Linux moves at most 2 GiB less a page a call, so a longer write is always short;
  the run blamed the file system, and a longer read the corpus.
- **Fix:** Refused before the run where the limits walk meets it, else the failure names the
  kernel's limit.
- **Evidence:** A 2,147,479,553-byte write was let through before and is refused after.

## 9. A quantile's rank was one too high for twelve whole percentiles

- **Where:** `exec.rs` `quantile`, `run.rs` and `metrics.rs`' histograms, `compare.rs`.
- **Found by:** The ranks compared with exact arithmetic for every percentile and count.
- **Defect:** `ceil(q * n)` in floating point: 0.28 of 25 gave rank 8, not 7. p50, p90, p95,
  p99, and p99.9 were exact.
- **Fix:** One integer rank for all four.
- **Evidence:** `left: 8 right: 7` before; exact after, and 33 cases' metrics are the same
  bytes.

## 10. A constraint over an emit's percentile passed a value over its limit

- **Where:** `clock.rs`, `Emitted::results`; REFERENCE, `schema/README.md`.
- **Found by:** Recomputing the report of a run with one 110 ms duration.
- **Defect:** The percentile was its bucket's lower edge, up to 20 % under: `p99 <= 105 ms`
  passed for 110.6 ms.
- **Fix:** The upper edge, at most the maximum; both documents say which edge each histogram
  reports.
- **Evidence:** `pass` before; FAIL, exit 3, after.

## 11. A count that never fired, or a group with nothing judged, was an error

- **Where:** `case.rs` `results`, `judge`; `run.rs`, `dryrun.rs`, `report.rs`.
- **Found by:** Small runs written for each result name with no sample.
- **Defect:** A perfect run with `result.count.dropped <= 0` ended `not known here`, exit 1.
- **Fix:** A declared count is 0; a group's statistics with nothing judged fail with that
  reason.
- **Evidence:** Exit 1 before; pass, and exit 3 with the reason, after.

## 12. A stopped run's report mixed the part that ran with the plan's

- **Where:** `exec.rs` `Exec::unreached`, `run.rs`, `uring.rs`, `report.rs`, `case.rs`.
- **Found by:** The same small runs, stopped by the lag ceiling.
- **Defect:** `compute` was the whole plan's, and the counts and the demand were left out in
  silence.
- **Fix:** The compute reached, and the rest said to be not known (null).
- **Evidence:** 1 s of compute reported of a run stopped at 0.07 s before; the part that ran
  after.

## 13. `threads_peak` was the threads created, not the most at once

- **Where:** `run.rs`.
- **Found by:** Every field of the report held against its name.
- **Defect:** A loader's workers were added each time round its loop: 42 where the host's own
  peak was 7.
- **Fix:** The live threads are counted; the text gives both where they differ.
- **Evidence:** 21 before, 3 to 7 after.

## 14. A host's own report gave its instants on its own clock and did not say so

- **Where:** `main.rs`, `coord.rs` `Tcp::clock_offset`.
- **Found by:** Reading, against REFERENCE §17.
- **Defect:** Instants are said to be on rank 0's clock; a rank's own report was off by its
  skew, with nothing to tell.
- **Fix:** The offset the start brought is taken off and recorded.
- **Evidence:** A made-up 0.25 s offset, and two processes on one machine (`no offset` before);
  not tried with a real skew.

## 15. A constraint's `div` was documented as Euclidean and is the floor

- **Where:** REFERENCE §17, a comment in `case.rs`.
- **Found by:** The documents read against the code.
- **Defect:** Round 1's bug 37 changed the code alone.
- **Fix:** The words.
- **Evidence:** `a_constraints_div_is_the_floor` holds the code; the text only was wrong.

## 16. A `connect` that succeeded set the application's errno to 0 under the capture's library

- **Where:** `runner/capture-shim/src/lib.rs`, `connect`.
- **Found by:** Second reading of the library as the traced application; a C program that looks
  at errno.
- **Defect:** The hook set errno to read the call's failure and left its own 0 behind, which the
  real call never does.
- **Fix:** Errno is read after the call and put back.
- **Evidence:** A new preload test: 0 before, the application's own 5 after.

## 17. A request whose target held a raw space kept its signature in the capture

- **Where:** `capture-shim` `request_line`, `runner/aeiou/src/requests.rs`.
- **Found by:** Reading round 1's bug 12's fix.
- **Defect:** Round 1 ended the target at the first space, so what came after one, a presigned
  URL's `X-Amz-Signature` among it, was kept whole.
- **Fix:** The target ends at the last ` HTTP/`, in both readers.
- **Evidence:** `X-Amz-Signature=SECRET` in the log before, none after.

## 18. A request left unanswered shifted every later answer on its descriptor to the wrong request

- **Where:** `requests.rs` `Connections`; the library's `SSL_free`.
- **Found by:** A client that times out and connects again, over HTTP and TLS.
- **Defect:** Requests waited in a queue by descriptor or `SSL` address that nothing emptied as
  its connection ended, so each later answer, with its status, bytes, and time, went to the
  request before.
- **Fix:** A connection ends at the next `connect` of its descriptor, at `SSL_free`, or at an
  exec.
- **Evidence:** 24 requests each over HTTP, TLS, and memory buffers: later ones mispaired
  before, none after.

## 19. A send the kernel refused was logged as a request, and each retry as another

- **Where:** `capture-shim` `outgoing`; `requests.rs`.
- **Found by:** A lead of the trace review, then a non-blocking client whose socket was full.
- **Defect:** The head was logged before the call whatever its result, so a retried EAGAIN
  shifted every later answer; a buffer the kernel answers EFAULT ended the application.
- **Fix:** Logged after the call, the bytes taken only, with the time before it; an answer
  logged first waits for its request.
- **Evidence:** Each refused head was there four times, and the bad buffer a segfault, before; 5
  requests and 5 answers, and EFAULT, after.

## 20. A request on a duplicate of a connected socket was not in the capture

- **Where:** `capture-shim`, `dup`, `dup2`, `dup3`, `fcntl`; `requests.rs`; `aeiou-trace(1)`.
- **Found by:** Small programs under the library.
- **Defect:** Only the descriptor `connect` was given was known, and nothing said so.
- **Fix:** The duplicates are followed; a socket connected before an exec or received from
  another process is documented as not seen.
- **Evidence:** No head of five before, all after. aarch64 is not tested.

## 21. A thread that leaves an SSL call by `siglongjmp` records nothing more, and nothing said so

- **Where:** `capture-shim`'s guard; `requests.rs` `NOT_SEEN`; `aeiou-trace(1)`.
- **Found by:** A C program that does it.
- **Defect:** The guard against a hook within a hook stays up for that thread.
- **Fix:** Documented: a stale guard cannot be told from a nested call reliably.
- **Evidence:** The program's later request is missing; no test, the words only.

## 22. A release under a path with a space or a colon preloaded nothing, and the `requests` check passed

- **Where:** `requests.rs` `library`, `capture.rs`.
- **Found by:** A capture run from such a path.
- **Defect:** `LD_PRELOAD` splits at both, so the loader found no library; the check said ok,
  and the note at the end blamed something else.
- **Fix:** The check fails and says why; waived, the record says so.
- **Evidence:** Exit 0 with the checks passed before; exit 1 with the path after.

## 23. `contest.py` read IO500's configuration otherwise than IO500 does

- **Where:** `workloads/benchmarks/io500/kit/` `contest.py`, `io500_counts.py`.
- **Found by:** The kit held against IO500's own parser.
- **Defect:** Case counted, and an empty value was a value: `Drop-Caches = TRUE` dropped the
  caches for the IO500 arms alone, and `DataDir` sent the aeiou arm to another directory.
- **Fix:** One reader for both scripts, written from IO500's.
- **Evidence:** A new test gave `./datafiles` for `/mnt/sut/d` before, right after.

## 24. `contest.py` compared different work when the configuration set what aeiou's suite does not do

- **Where:** `workloads/benchmarks/io500/kit/` `contest.py`, `unfollowed`; QUICKSTART.
- **Found by:** The same reading: `--posix.odirect`, `filePerProc`, `uniqueDir`,
  `files-per-dir`.
- **Defect:** Such a setting was ignored for the aeiou arm, so O_DIRECT IO500 could be compared
  with buffered aeiou, though the guide says that all do the same work.
- **Fix:** Each is named and refused before any arm starts, when the aeiou arm is one of them.
- **Evidence:** IO500's arm had started in the new test before; nothing starts after.

## 25. A phase switched off in the configuration ended `contest.py` in a traceback after IO500's whole first arm

- **Where:** `workloads/benchmarks/io500/kit/` `contest.py` `arm_counts`, `io500_counts.py`
  `writes`.
- **Found by:** The contest run with stand-in arms.
- **Defect:** `run = FALSE` for a phase ended in `KeyError: 'suite'`.
- **Fix:** Refused before any arm with the aeiou arm; without it the phases that ran are
  counted.
- **Evidence:** Three new tests fail before and pass after.

## 26. `io500_counts.py` took ior-easy's transfer size from a line IOR rounds

- **Where:** `workloads/benchmarks/io500/kit/` `io500_counts.py` `_xfer`; `IO500_REGISTER.md`.
- **Found by:** The counts held against IOR's options.
- **Defect:** `2500k` was read back as 2,558,525 bytes.
- **Fix:** IOR's own `-t` in the same file; a rounded size without it is refused.
- **Evidence:** `2558525 == 2560000` fails before, passes after.

## 27. `aeiou-params safetensors` wrote a table whose tensors `tp` does not divide, without a word

- **Where:** `builder/aeiou/params.py`; `aeiou-params(1)`, `builder/REFERENCE.md`.
- **Found by:** Looking for siblings of round 1's bugs 155 and 156.
- **Defect:** The bytes past an even split were then read by no rank.
- **Fix:** The table is refused, naming the tensor and the dimension. The abstract's own half
  moves published ids and waits for the user.
- **Evidence:** Exit 0 before; refused after.

## 28. md-workbench counts no run can do passed the counts helper and the contest

- **Where:** `workloads/benchmarks/io500/kit/`; `md-workbench/README.md`.
- **Found by:** Odd but legal parameters of every mechanism.
- **Defect:** With more objects a round than were created first, the run ends in ENOENT in its
  bench phase, hours in for a contest.
- **Fix:** Both scripts refuse such counts, and the README states the limit. The dry run still
  plans them: refusing there would move published ids.
- **Evidence:** `precreate 3, per_round 5` was written before, is refused after.

## 29. Twelve case READMEs and seven mechanism READMEs gave numbers their `shape.json` does not

- **Where:** `workloads/`, `ABSTRACTS.md`.
- **Found by:** Every number of the hand-written READMEs held against the shapes and locks.
- **Defect:** Op counts from before contract 0.40 and 0.42, and statements such as `nothing
  moves across seeds` that were no longer true.
- **Fix:** The shapes' numbers, and a test that holds the op totals, counts, and bytes to them.
- **Evidence:** `test_every_case_readme_s_numbers_are_its_shape_s` names them before, passes
  after. Ratios and shares are not held.

## 30. `--s3 async` kept an 8 MiB part buffer for every object written

- **Where:** `runner/aeiou/src/object.rs`, `Part`, `Upload`.
- **Found by:** Review of the object engine against a real MinIO: memory against objects
  written.
- **Defect:** The buffer was given back to the pool of the tokio thread that finished the
  upload, which nothing reads: 4,000 small objects would take 32 GB.
- **Fix:** A buffer goes back to where writers take them.
- **Evidence:** 200 objects of 4 KiB: 1.58 GiB before, 23 MiB after.

## 31. An unlink of an object was a bulk DeleteObjects, and one broken connection failed it

- **Where:** `runner/aeiou/src/object.rs`, `Store::open`, `RangedService::call`.
- **Found by:** Review of the object engine against a real MinIO, the requests seen by a proxy.
- **Defect:** `unlink`, and the delete of a `rename`, went out as `POST ?delete`, not the
  `DELETE` REFERENCE §16 states, and that request was not sent again where a PUT is.
- **Fix:** A `DELETE`, sent again and counted; `--clean-namespaces` and datagen keep the bulk
  request.
- **Evidence:** `POST /bench?delete` before; `DELETE`, twice with the first reset, and `object
  retries 1`, after.

## 32. A GET whose body broke off was resumed under `object retries 0`

- **Where:** `runner/aeiou/src/object.rs`, `Watched`.
- **Found by:** Review of the object engine against a real MinIO behind a proxy that cuts a
  body.
- **Defect:** The library resumed it inside one op: 125 ms for a read of 5, and nothing said
  why; the same for an error inside a 200.
- **Fix:** Both are counted retries, by kind.
- **Evidence:** `object retries 0` before, `1 (body x1)` after.

## 33. An object write's latency held the making of its bytes

- **Where:** `runner/aeiou/src/object.rs`, `make`, `start`; `run.rs`, `uring.rs`.
- **Found by:** Review of the object engine against a real MinIO: writes that send nothing
  timed.
- **Defect:** About 0.24 ms a MiB of aeiou's own work was in the PUT's latency, though it is
  outside it on POSIX and REFERENCE §12 said so of every backend.
- **Fix:** The bytes are made before the clock starts, and counted.
- **Evidence:** Such a write of 1 MiB: 232 us before, 1 us after. That a group's lateness holds
  it was read, not tested, on S3.

## 34. A folder marker in a bucket was read as an object of another name

- **Where:** `runner/aeiou/src/object.rs`, `list_dir`, `keys_below`; `run.rs`.
- **Found by:** Review of the object engine against a real MinIO, a bucket with what a console's
  Create folder makes.
- **Defect:** `PREFIX/` was listed under a wrong name, `--clean-namespaces` said emptied and
  left it, and `readdir` counted it, which failed a run on a right corpus.
- **Fix:** It is the directory it marks; one below a namespace's root is refused by name.
- **Evidence:** `is not empty (1 objects, e.g. .../mk/mk)` before; passes after.

## 35. Every thread writing objects held a part buffer more than it used

- **Where:** `runner/aeiou/src/object.rs`; `limits.rs` `Uploads`.
- **Found by:** Review of the object engine against a real MinIO: memory against writers.
- **Defect:** Two parts of 8 MiB a thread even for a 4 KiB object, and the limits check counted
  none.
- **Fix:** One, and the limits check holds the parts against the memory available: a run can now
  be refused for it (`--ignore-limits`).
- **Evidence:** 64 writers: 697 MiB before, 451 after, and a `limits:` line.

## 36. An `http://` endpoint without `AWS_ALLOW_HTTP` failed as a `builder error`

- **Where:** `runner/aeiou/src/object.rs`, `Store::open`.
- **Found by:** Review of the object engine against a real MinIO, as a new user sets it up.
- **Defect:** Nothing named the variable that was missing.
- **Fix:** Refused before the run, naming it.
- **Evidence:** `HTTP error: builder error` before; exit 2 and the variable after.

## 37. A run with no S3 credentials was silent for 17 s and named no variable

- **Where:** `runner/aeiou/src/object.rs`, `say_no_credentials`.
- **Found by:** The same first use.
- **Defect:** The engine asked the cloud's metadata service, ten tries, then gave an error about
  169.254.169.254.
- **Fix:** A note at once says what is asked and which variables are not set.
- **Evidence:** No note before; within 3 s after.

## 38. A report did not say which object store it measured

- **Where:** `endpoint.rs`, `runner/aeiou/src/object.rs`, `Store::server`.
- **Found by:** The report's fields held against what a reader needs.
- **Defect:** Two stores' reports looked the same: the bucket was there, the server and the
  region were not.
- **Fix:** Both are in the report and the text, without credentials.
- **Evidence:** Absent before, there after.

## 39. A run with nothing under `--root` was refused `--results` on its file system

- **Where:** `main.rs` `sut_roots`, `endpoint.rs`.
- **Found by:** Review of the object engine against a real MinIO, every name placed on S3.
- **Defect:** `--root` was always taken as storage under test.
- **Fix:** Not when every dataset and namespace has an endpoint; an abstract with a `trace` is
  still held to it.
- **Evidence:** Refused before, by hand on the old build; a new test passes after.

## 40. Two test MinIOs started at once could share one port and answer for each other

- **Where:** `runner/aeiou/tests/object.rs`, `capture_requests.rs`;
  `builder/tests/test_object.py`.
- **Found by:** The CI flake SignatureDoesNotMatch of
  `a_failed_run_leaves_no_upload_on_the_store`.
- **Defect:** Two servers that begin within 30 ms on one port both stay up, and the kernel
  shares connections between them: half the requests get that answer.
- **Fix:** Each server has a loopback address of its own, across processes.
- **Evidence:** Servers started at once fail before, 20 of 20 answer after. That this was CI's
  cause is probable, not proven.

## 41. A state moved to another `--compress` kept its bytes under a manifest of the new ratio

- **Where:** `runner/aeiou/src/state.rs`, `plan`; REFERENCE.
- **Found by:** Second reading of the planner and the state, a state moved by each field of its
  plan.
- **Defect:** The ratio is in no entry of the files' table, so every file was given its times
  only, and `aeiou run --write-compress` took the root.
- **Fix:** A change of it rewrites every file. A root an older aeiou mislabelled cannot be told:
  empty it, or move it to a third ratio and back.
- **Evidence:** `0 written, 3 given their times only` before; the bytes of a fresh root after.

## 42. Datagen panicked on a dirty state an earlier aeiou made

- **Where:** `state.rs`, `made_earlier`, `table_key`.
- **Found by:** Second reading of the planner and the state, states of v0.10.0 reset by main.
- **Defect:** Round 1's bug 74's fix changed the table's keys, and the reset looked an old one
  up: `no entry found for key`, exit 101.
- **Fix:** An earlier manifest is known and made again.
- **Evidence:** The panic before; reset, with the log gone or cut, after.

## 43. A run in which an instance issued no op could not be replayed, and its reset warned

- **Where:** `order.rs` `Reader`, `main.rs`.
- **Found by:** Found twice, by reading and by random documents run and replayed.
- **Defect:** No log is written for such an instance, and the replay took it as lost.
- **Fix:** It is told apart from a log that is really gone, still refused by name.
- **Evidence:** `gpu.1.order: No such file` before; the run's fingerprint after.

## 44. A run that failed as it marked its state roots left the first dirty

- **Where:** `state.rs` `mark`, `main.rs`.
- **Found by:** Second reading of the planner and the state.
- **Defect:** Round 1's bug 62's fix took the marker back on other ways out, not when the second
  root could not be marked.
- **Fix:** Taken back on any return before the start gate.
- **Evidence:** `.aeiou-state.dirty` left before, gone after.

## 45. A Parquet dataset whose footer lacked 128 bytes could not be written

- **Where:** `runner/aeiou/src/formats.rs`, `builder/aeiou/formats.py`, `parquet_pad`.
- **Found by:** Second reading of the planner and the state and of the containers; the footer's
  sizes tried in turn.
- **Defect:** The filler's own length takes a second byte at 128, so that one length had no
  form, with ordinary columns.
- **Fix:** A form for every length, in both writers.
- **Evidence:** `no pad makes a 520-byte Parquet footer` before; 600 sizes in turn, and pyarrow
  reads the files, after.

## 46. Rank 0 could complete a datagen's manifests over a part that said it had stopped

- **Where:** `datagen.rs` `stopped_short`.
- **Found by:** Second reading of the planner and the state.
- **Defect:** The parts were merged without a look at `halted`; not reproduced in 19 tries.
- **Fix:** Such a part ends the datagen.
- **Evidence:** A unit test of the judgement.

## 47. `check.py` passed an integer written `1.0`, which the runner refuses

- **Where:** `schema/check.py`, `builder/aeiou/validate.py`.
- **Found by:** Random documents given to both checkers.
- **Defect:** JSON Schema takes 1.0 as an integer.
- **Fix:** Refused where the contract has an integer.
- **Evidence:** `ok` before, refused by both after.

## 48. An actor that walks two timelines passed every check and failed in its run

- **Where:** `schema/check.py`, `validate.rs`, `schema/README.md` (V30).
- **Found by:** Random documents run after their dry run.
- **Defect:** The clock, lanes, and order log begin once, so the second timeline waited on ops
  of the first, after the namespaces had been emptied.
- **Fix:** Refused by both checkers: an actor walks one timeline, once.
- **Evidence:** `timeline stopped: lane 0 waits on its fork` before; refused after.

## 49. A demand, or a compute's `ns`, under a condition that follows the run was accepted

- **Where:** `schema/check.py`, `validate.rs`, `schema/README.md` (V37, V41).
- **Found by:** Second reading of the planner and the state; left open by round 1.
- **Defect:** In a timeline of run order the demand, the same for every system, could then
  follow the storage.
- **Fix:** Refused by both.
- **Evidence:** 9 demands in the run and 2 in its dry run before; refused after, and every
  committed abstract passes.

## 50. V3 took a `parallel`'s index as at least 0 whatever its `from`

- **Where:** `schema/check.py`, `validate.rs`, `schema/README.md` (V3).
- **Found by:** Second reading of the planner and the state.
- **Defect:** So an `x @ i` that begins under 0 passed, and the walk refused it.
- **Fix:** Judged by its `from`; `answered` and key ranges too.
- **Evidence:** Passed before, refused after.

## 51. The release's wheel held no schema, so it could build no abstract

- **Where:** `builder/pyproject.toml`, `.github/workflows/release.yml`.
- **Found by:** Review of the Python tools, the wheel built and used outside the checkout.
- **Defect:** `aeiou-build`, `aeiou-params`, and `aeiou-catalog` need `schema/`, in neither the
  wheel nor the tarball; the smoke test asked for `--help` alone. v0.10.0's has this.
- **Fix:** The schema goes into the wheel as it is built, and the smoke test builds, checks, and
  describes a small abstract outside the checkout.
- **Evidence:** `cannot find schema/abstract-ast.schema.json` before; the step's own lines pass
  over the wheel after. The workflow itself has not run.

## 52. The tarball left out files its own scripts and pages name

- **Where:** `release.yml`.
- **Found by:** Review of the Python tools, every file a shipped script or page names looked
  for.
- **Defect:** `score_digest.py`'s key, the Scout point's tolerances and verdict, IO500's
  `toy.ini`, and the `BENCHMARK_DESIGN.md` pages were missing.
- **Fix:** Shipped, and a test that holds it.
- **Evidence:** The new tests name them before, pass after.

## 53. The release built the runner without `--locked`

- **Where:** `release.yml`.
- **Found by:** Review of the Python tools.
- **Defect:** A release could be built of other dependencies than those tested.
- **Fix:** `--locked`.
- **Evidence:** A test of the workflow's text.

## 54. A description of an `fadvise` with an offset and no length crashed

- **Where:** `builder/aeiou/describe.py`, `op`.
- **Found by:** The describer's prose held against what the abstract does, over small abstracts.
- **Defect:** `KeyError: 'len'`.
- **Fix:** Said as to the end of the file.
- **Evidence:** The traceback before, a sentence after.

## 55. A description of an actor counted by hosts crashed

- **Where:** `builder/aeiou/describe.py`, `paragraph`.
- **Found by:** The describer's prose held against what the abstract does.
- **Defect:** A count that does not fold was taken as a number.
- **Fix:** Said as the expression.
- **Evidence:** `TypeError` before, a sentence after.

## 56. A loop of no iterations was described as running from 0 to -1

- **Where:** `builder/aeiou/describe.py`, `loop_head`.
- **Found by:** The describer's prose held against what the abstract does.
- **Defect:** Two committed descriptions had it.
- **Fix:** `0 times, so nothing of this here`.
- **Evidence:** A new test, and the two descriptions.

## 57. A description's paragraph dropped a loop's start and step

- **Where:** `builder/aeiou/describe.py`, `node_gist`.
- **Found by:** The describer's prose held against what the abstract does.
- **Defect:** `find`'s said that each of its four ranks walks all four trees, where each walks
  one.
- **Fix:** Both are said; seven descriptions and the catalog's text made again, no number.
- **Evidence:** A new test, and the seven.

## 58. A namespace of declared words was described by the seed it does not use

- **Where:** `builder/aeiou/describe.py`, `content`.
- **Found by:** The describer's prose held against what the abstract does.
- **Defect:** IO500's files were described by their content seed.
- **Fix:** The word's formula.
- **Evidence:** A new test, and nine descriptions.

## 59. `aeiou-build --hermetic` let a script read any file through `..` or a link

- **Where:** `builder/aeiou/hermetic.py`, `_audit_hook`.
- **Found by:** Review of the Python tools; a file denied by its plain path read by another.
- **Defect:** The path was judged as written.
- **Fix:** Judged by the file it reaches.
- **Evidence:** The build passed before; refused after, and all 26 committed scripts build.

## 60. No test held `aeiou-params`'s refusal of shards with no tensors

- **Where:** `builder/tests/test_params.py`.
- **Found by:** The tools' code broken in a copy, to see what the tests notice.
- **Defect:** The refusal could go unnoticed.
- **Fix:** A test.
- **Evidence:** Fails with the refusal taken out.

## 61. No test held the demand QUICKSTART.md has a user expect of Scout

- **Where:** `builder/tests/`.
- **Found by:** Review of the Python tools.
- **Defect:** A changed demand would have left the guide's command failing.
- **Fix:** The value for one replica in the guide, the kit, and two READMEs is held to the
  shape. The one for four is held only to itself.
- **Evidence:** Fails with one digit changed.

## 62. A description counted the directories of a two-level pattern from its first level

- **Where:** `builder/aeiou/describe.py`, `dirs`.
- **Found by:** The describer's prose held against what the abstract does.
- **Defect:** 2 for `d/{id div 50}/{id div 10}/{id}`.
- **Fix:** Left as the formula.
- **Evidence:** A new test.

## 63. Most of what a description says was held by no test

- **Where:** `builder/tests/test_describe.py`.
- **Found by:** 1,234 small changes to `describe.py`, one at a time.
- **Defect:** 298 went unnoticed.
- **Fix:** 27 tests of its sentences.
- **Evidence:** 50 go unnoticed after, each read: none changes a sentence.

## 64. A digest of a captured `aeiou run` dropped lanes that read through another lane's open

- **Where:** `runner/aeiou/src/digest.rs`, `Survey`.
- **Found by:** A real capture of a FAISS case digested, against the same trace taken alone.
- **Defect:** A lane was the workload's only if it opened a dataset's file itself, so 32 of 33
  lanes were set aside, 80 reads counted of 2,560, under a note that said they were none of the
  workload's; `compare` judged by it.
- **Fix:** A call is judged by the open its descriptor came from.
- **Evidence:** 80 reads and 1 lane before; 2,560, with only the runner's own lane set aside,
  after.

## 65. The eBPF converter found an io_uring ring by descriptor number alone

- **Where:** `ebpf_text.rs`, `register`, `Fd::ring`.
- **Found by:** Reading, then records of two forked workers with a ring each.
- **Defect:** Rings of all processes were in one table, looked through in hash order: one
  worker's reads lost their path, the other's could land on its file, and two conversions of one
  capture differed, all under `complete: true`.
- **Fix:** The ring goes with its process's descriptor, through fork, dup, and close.
- **Evidence:** A new test fails before and passes after. Synthetic records; no real capture as
  root.

## 66. A trace that renames a directory could not be replayed

- **Where:** `trace.rs`, `Names`; REFERENCE §13.
- **Found by:** Traces of common commit patterns executed.
- **Defect:** A file written in a directory, the directory renamed, and the file opened under
  its new name was taken as input data that must exist.
- **Fix:** A rename moves the names under it.
- **Evidence:** `ckpt/a: No such file` before, exit 0 after.

## 67. A replayed trace did not order an op after the making of the directory above it

- **Where:** `trace.rs` `path_order`, `run.rs`, `uring.rs`.
- **Found by:** A trace whose first lane is slow.
- **Defect:** Only ops on one path waited for each other, so a file could be opened before
  another lane's `mkdir`. A `rename f f` waited for itself for ever.
- **Fix:** An op waits for the last `mkdir`, `rename`, or `rmdir` above it; fingerprints do not
  move.
- **Evidence:** ENOENT, and a hang ended at 15 s, before; exit 0 both after.

## 68. A secret header given as `--header=Authorization: X` was kept in capture.json

- **Where:** `capture.rs`, `scrub_arg`.
- **Found by:** Reading round 1's fix of the same.
- **Defect:** The header was looked for in an argument of its own only; `--env=API_KEY=X` too.
- **Fix:** Both forms are redacted.
- **Evidence:** `Bearer ZZ3` kept before, redacted after.

## 69. The strace reader did not show a thread's `chdir` to the threads that share its directory

- **Where:** `strace.rs`.
- **Found by:** The two sources of a capture compared.
- **Defect:** A later relative path of another thread was put under the old directory; the eBPF
  source had it right.
- **Fix:** Threads made with CLONE_FS share one directory, and `unshare` parts them.
- **Evidence:** `rename a/t` before, `b/t` after.

## 70. The strace reader kept every ended process, and a reused pid took over its state

- **Where:** `strace.rs` `forget`, `export.rs`, `ebpf_text.rs`.
- **Found by:** Reading; a trace whose pids come round.
- **Defect:** A new process with an old number began in the old one's directory with its files,
  and memory grew with every process.
- **Fix:** Its state goes at its exit, once its unfinished calls are done.
- **Evidence:** Both unlinks named `a/t` before, `a/t` and `t` after; the digest of 40,000
  processes 291 MB before, 44 after, the same document.

## 71. A file opened through a symbolic link had the link's name under eBPF, the target's under strace

- **Where:** `ebpf_text.rs` `opened`, `link`; `capture.rs`; `aeiou-trace(1)`.
- **Found by:** One command under both sources' converters.
- **Defect:** With `--root` on the target's directory the eBPF export held no call.
- **Fix:** The link is read at conversion; one changed since keeps its name and is counted, one
  removed since is not, and the page says so.
- **Evidence:** `no call under --root` before, the 3 calls after; not tried in a real capture as
  root.

## 72. A digest of a captured `aeiou run` kept the runner's lane when it stat'ed a dataset's file

- **Where:** `digest.rs`, `whose`.
- **Found by:** The documented walk of a researcher: capture a run, compare it with its
  abstract's digest.
- **Defect:** For an abstract that reads the block size the runner's main thread looks at the
  first file, and so counted as workload: `compare --judge` said not accepted.
- **Fix:** A lane that touches the runner's own files is the runner's though it also stats.
- **Evidence:** 3 lanes before, 2 after.

## 73. The digest's `replay without questions` command left out most options, and quoted nothing

- **Where:** `bin/aeiou_trace.rs`.
- **Found by:** The command run as printed.
- **Defect:** Without `--exclude`, `--epochs`, and others it made another digest over the first.
- **Fix:** Every option the document depends on, quoted for the shell.
- **Evidence:** A new test runs what is printed: another document before, the same after.

## 74. `aeiou-launch` printed `echo: I/O error` when it stopped a rank already gone

- **Where:** `runner/aeiou-launch`, the holder's traps.
- **Found by:** Runs of several local ranks with stand-ins for ssh, signalled at each stage.
- **Defect:** The holder wrote to a closed pipe, and the shell's complaint was all that a user
  saw.
- **Fix:** The write's failure is not a message.
- **Evidence:** The text in the launcher's output before, none after.

## 75. Ctrl-C on a datagen's host that had done its share did nothing

- **Where:** `runner/aeiou/src/datagen.rs`, the watch and the wait for the verdict;
  `tests/hosts.rs`.
- **Found by:** SIGINT to each host at each stage.
- **Defect:** Its watch had ended with its share, so every host went on and exited 0; and a
  finished host exited 1, not 130, when another was stopped.
- **Fix:** The watch lasts until rank 0's verdict, and a stop on one host is a stop on all.
- **Evidence:** `left: Some(0) right: Some(130)` before; 130 on both, whichever is signalled,
  after.

## 76. A datagen stopped by Ctrl-C could write its manifest `complete` with files missing

- **Where:** `datagen.rs`, rank 0's `halted`.
- **Found by:** Fixing the one before; the case the planner's reviewer had reasoned out and not
  seen (bug 46).
- **Defect:** Rank 0 took `stopped` from its own watch, which looks every 20 ms: a host that
  stopped and sent its part within that time was merged as whole.
- **Fix:** Each part says whether it was halted, and one never sent counts too.
- **Evidence:** A host by hand that claims a run, then stops: Ok with a file never written
  before; `Stopped`, manifest `writing`, after.

## 77. A host in the space walk did not say why another host ended the run

- **Where:** `main.rs`, `space_gate`.
- **Found by:** Refusals of one host seen from the others.
- **Defect:** Round 1's space check gave `stopped while the run's writes were counted` in place
  of the reason.
- **Fix:** The reason the coordinator gave is said.
- **Evidence:** That text before; `not the same run: seed 2 differs` on every host after.

## 78. A namespace's manifest was finished when rank 0 was, not when the run was

- **Where:** `main.rs`, `run_connected`.
- **Found by:** A checkpoint read straight after a run whose rank 1 was 4 s slower.
- **Defect:** `--max-gap 2` refused it as written 4 s ago.
- **Fix:** The slowest host's end.
- **Evidence:** 0.038 s for a run of 2 s before, at least 2 s after.

## 79. The hosts left by a dead rank 0 said only `connection closed`

- **Where:** `coord.rs`, the client's reader.
- **Found by:** Rank 0 killed at each stage.
- **Defect:** Nothing said whose connection.
- **Fix:** The coordinator's address is named.
- **Evidence:** `run aborted: connection closed` before; `coordinator ADDR: connection closed`
  after.

## 80. A process too many heard `Connection refused` for 120 s

- **Where:** `coord.rs`, `accept_loop`, `serve`.
- **Found by:** One rank started twice.
- **Defect:** Rank 0 closed its port once its hosts were in, so the surplus one tried until its
  time was out.
- **Fix:** The port stays, and it is refused at once with who is connected; the run goes on.
- **Evidence:** 120 s before, 0.06 s after.

## 81. A host tried only the first address of the coordinator's name

- **Where:** `coord.rs`, `resolve`, `dial`.
- **Found by:** Reading; a name with an IPv6 and an IPv4 address.
- **Defect:** Where rank 0 listens on the second, every other host gave up.
- **Fix:** All are tried in turn until the time is out, and a failure names them.
- **Evidence:** A list whose first address refuses: fails before, connects after.

## 82. A run ended while its lanes began waited for all their buffers to be made

- **Where:** `run.rs`, `lane_thread`.
- **Found by:** SIGTERM to a run of 5 hosts with 4.7 GiB of buffers each, still there 9 s later.
- **Defect:** Every lane's thread faulted its buffers in though the run had been stopped.
- **Fix:** A lane that finds the run stopped makes none.
- **Evidence:** One process: 61 MiB at the signal, 4,888 at its end, 3.8 s before; 94 MiB and
  0.6 s after. That this was all of the 9 s is inferred.

## 83. `b200_load.py run` threw away the first tokens of replies longer than the drain, and called the run failed

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200_load.py`, `Load`, `summary`;
  `B200.md`.
- **Found by:** The kit read as the person who will run it once; the case's longest replies
  against the drain.
- **Defect:** A reply of 59,874 tokens takes 1,796 s at 30 ms a token, the drain is 900: a
  judged request still replying was counted as without a first token, the p99 as a lower bound,
  and the phase as FAILED, to be run again for 1.7 h to the same end. It is so at four of the
  seeds 1 to 6.
- **Fix:** The first token is noted as it comes, and each unfinished request has a row; only one
  without a first token is missing.
- **Evidence:** Exit 1 and no p99 before; exit 0 with it after, against a stand-in engine.

## 84. `b200_load.py compute` timed a decode batch that was never whole

- **Where:** `b200_load.py`, `compute`; `B200.md`, `DESIGN_REVIEW.md`.
- **Found by:** A stand-in engine whose step grows with its open streams.
- **Defect:** One process could not send 1,024 requests before the first replies had ended: at
  most 264 open at once, 16.5 to 18.3 ms reported for a step of 30, under `ok: 1024`.
- **Fix:** 16 processes, the interval with every stream open timed alone, the number open
  reported, and no median with the reason when the batch was not whole.
- **Evidence:** 1,024 open at once, 63.3 ms reported and 62.95 by that engine's own log, after.
  No GPU has run it.

## 85. `b200_load.py` drew the corpus's sessions while it timed the engine's replies

- **Where:** `b200_load.py`, `Load`.
- **Found by:** The draw of the corpus's largest sessions timed.
- **Defect:** Up to 46 s of Python in the process that stamps first tokens, against a lead of 20
  s: sessions began late, and a first token read up to 0.4 s late.
- **Fix:** All are drawn before the clock starts, and the summary gives the largest lateness.
- **Evidence:** The first request late by a slowed draw's 4 s before, on time after. The engine
  waits some minutes for the draw.

## 86. `b200.sh` counted `n[1-4]` in HOSTS as one node

- **Where:** `kit/b200.sh`, `nodes`.
- **Found by:** The plan printed for the forms `aeiou-launch` documents.
- **Defect:** `--replicas 1` for four nodes: three would have stood idle under a result that
  looks like four.
- **Fix:** `aeiou-launch` itself expands the list.
- **Evidence:** `--replicas 1` before, 4 after.

## 87. `b200.sh check` said nothing of the host memory G2 needs

- **Where:** `kit/b200.sh`, `check`; `B200.md`.
- **Found by:** Reading what the first engine asks for.
- **Defect:** 490 GiB, stated nowhere and first missed 1.2 h in.
- **Fix:** Compared with the free memory and the control group's limit, and stated.
- **Evidence:** Exit 0 at 400 GB before, refused after.

## 88. `b200.sh` loaded the engine for a floor phase whose seed is no number

- **Where:** `kit/b200.sh`.
- **Found by:** Mistyped phases.
- **Defect:** `floor-abc` emptied the tiers and loaded the model before the client refused the
  seed.
- **Fix:** Refused by its name; SEEDS is in the checks.
- **Evidence:** The engine started before; exit 2 with nothing started after.

## 89. Nothing said how small a G4 the KV abstract's `g4_stores` holds for

- **Where:** the READMEs of `lmcache-local-disk` and `agentx-tiered-g4`.
- **Found by:** Some 190 random parameter sets dry-run, the counts against the plan's own ops.
- **Defect:** With a G4 smaller than a burst of stores the chunks its books have no room for are
  written, not counted, and never unlinked. No case is near it.
- **Fix:** Documented, from about 20,000 chunks for this case; a change of the abstract would
  move published ids.
- **Evidence:** 28 counted of 739 written at 7 chunks; equal from 6,000 up at seeds 1 to 3.

## 90. `aeiou-build`'s `-o` that takes no file was a traceback, and a script that prints failed `--twice`

- **Where:** `builder/aeiou/cli.py`, the build.
- **Found by:** The documented commands run with ordinary mistakes.
- **Defect:** `FileExistsError` with its stack; a script's own output was read as the abstract
  under `--twice` and `--hermetic`: `JSONDecodeError`.
- **Fix:** One line for the first; the script's output is kept apart.
- **Evidence:** Both before; 4 new cases pass after.

## 91. `builder/README.md`'s build command took in a class's shared module and failed

- **Where:** `builder/README.md`.
- **Found by:** Every command of the documents run.
- **Defect:** Its `find` gave `lib/io500.py` to `aeiou-build`.
- **Fix:** `lib/` is left out, and a test holds the command.
- **Evidence:** The new test names the file before, passes after.

## 92. A run whose `--root` or `--results` was not UTF-8 panicked as its report was made

- **Where:** `runner/aeiou/src/main.rs`, `results.rs`.
- **Found by:** Paths with odd bytes; a sibling of the first review's bug 119.
- **Defect:** Exit 101 after the whole run, though datagen takes the same root.
- **Fix:** Named with the odd bytes replaced; over several hosts such a `--results` is refused
  before the start.
- **Evidence:** `path contains invalid UTF-8 characters` before; a report after.

## 93. A setting misspelled in LOAD_ARGS was ignored, and the engine's phase ran its full hour without it

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200_load.py`, `b200.sh`; `B200.md`.
- **Found by:** Fixing the bugs before it: what the client does with arguments nobody checked.
- **Defect:** `--set mesured_s=300` was taken in silence, and a mistyped flag was refused only
  once the engine had been loaded.
- **Fix:** The client's own parser reads both lists in `check` and before every phase, and
  refuses names it does not know, values that are no number, and files not there.
- **Evidence:** Taken, or refused after the engine's start, before; refused with nothing started
  after.

## 94. `b200.sh check` never tried the nodes in HOSTS

- **Where:** `kit/b200.sh`; `B200.md`; `tests/test_b200.py`.
- **Found by:** The same: an unreachable node showed at the end of the suite phase.
- **Defect:** `check` said all was well.
- **Fix:** `aeiou-launch` asks each node for its `aeiou --version`, with no prompt and a time
  limit; the silent ones and those of another version are named. A test of the budget that
  failed on a slow machine has a wider one.
- **Evidence:** Exit 0 before, each node named after, through a stand-in for ssh; no real ssh
  was used.

## 95. Under run order an eviction unlinked a file its store had not made yet, and the run ended on ENOENT

- **Where:** `runner/aeiou/src/vm.rs`, `Names`, `ticks`; REFERENCE; the mechanism's README.
- **Found by:** Random parameter sets of the KV abstract run on storage slowed by strace.
- **Defect:** A chunk is in a cache's books when its store is submitted, and its file is there
  only when the store has run; an eviction between the two unlinked nothing and failed the run.
- **Fix:** LMCache's own rule, read in its 0.5.5 source: a chunk whose store has not ended is no
  victim, and the next in order goes. An op that needs such a file waits for it, and a store
  waits for an earlier unlink of its file. Plans without a run's log are unchanged.
- **Evidence:** Seed 1124 failed at the first try before; it and 14 random sets pass after, each
  planned again from its log to the run's fingerprint. Scout and both tiered cases keep
  fingerprint and demand.

## 96. Tests sharing one process rewrote a parameter file another was reading

- **Where:** `runner/aeiou/tests/common/mod.rs`, `safetensors_args`.
- **Found by:** One failure of `report::` under `cargo test`: `not JSON: EOF`.
- **Defect:** Each call truncated and wrote the same path.
- **Fix:** Written once a process.
- **Evidence:** By reading: neither the old nor the new failed in 25 repeats. nextest, a process
  a test, never met it.

## 97. A run-ordered run that opened or stat'ed a dataset's or an input's file was always invalid

- **Where:** `runner/aeiou/src/gate.rs`, `Book::judge`.
- **Found by:** Random documents, run and then judged against their own plan.
- **Defect:** The gate after the run held a name present only after a create it had recorded,
  and those files were made before the run. An instance keeps the hash of an input name it found
  absent; there is no table of the files.
- **Fix:** They are there from the start, by a predicate over the name; a dataset's file absent
  is illegal, an input's name present throughout or absent throughout is legal, both together
  not.
- **Evidence:** `1 answers ... the run is invalid` before; valid after.

## 98. A cache's `capacity` could read the run's clock, and the ops then followed the wall clock

- **Where:** `clock.rs`, `schema/check.py` (V46).
- **Found by:** Random documents dry-run and run twice.
- **Defect:** V46 looked only in a cache's `on_evict`.
- **Fix:** Every value of a cache is looked at.
- **Evidence:** One plan, d17481ea, and two runs, e125d1ba and 0d36e626, before; refused by both
  checkers after.

## 99. A `barrier` or a `hook` beside a timeline passed `check` and the dry run, and failed the run

- **Where:** `validate.rs`, `schema/check.py` (V30).
- **Found by:** The same documents, checked and run.
- **Defect:** The run's planner takes none of nine statements in an actor with a timeline, and
  V30 did not say so.
- **Fix:** V30 refuses them. One golden of refusals gains the five lines.
- **Evidence:** `a barrier is not planned` from the run before; refused by `check` after.

## 100. `check.py` passed an open with DIRECT under `posix: mmap`, which the runner refuses

- **Where:** `schema/check.py`.
- **Found by:** Both checkers over the same random documents.
- **Defect:** The rule was the runner's alone.
- **Fix:** Added, in the runner's words.
- **Evidence:** Ok before, refused after.

## 101. `check.py` ended in a KeyError on `until_eof` of an object of an undeclared namespace

- **Where:** `schema/check.py`.
- **Found by:** The same.
- **Defect:** A traceback in place of the refusal.
- **Fix:** Passed by there; the handle's own refusal stands.
- **Evidence:** KeyError before, the refusal after.

## 102. The runner said an `answered` body had no answering op when a group in it held one

- **Where:** `validate.rs`.
- **Found by:** The same.
- **Defect:** It looked in the body's first level only; a false line beside true ones.
- **Fix:** It looks in every body.
- **Evidence:** One case, false before, gone after.

## 103. An `lseek` with `CUR` was issued from position 0 under every backend but `sync`

- **Where:** `backend.rs`, `run.rs`.
- **Found by:** One document run under each backend.
- **Defect:** Reads and writes there are at explicit offsets, so the descriptor's own position
  never moved: a wrong seek, or EINVAL for a negative one.
- **Fix:** Issued to the position the plan holds; the op and its hash are unchanged.
- **Evidence:** EINVAL under `io_uring` before; the plan's fingerprint under all five after.

## 104. A read after an open with APPEND was planned at the file's end, where the kernel reads from 0

- **Where:** `vm.rs`.
- **Found by:** Fixing the one before.
- **Defect:** The open put the position at the end, though only writes go there.
- **Fix:** The position is 0, and writes append.
- **Evidence:** The new test fails before, passes after.

## 105. A second `readdir` of one open directory was planned as the whole listing, and found nothing

- **Where:** `vm.rs`, `validate.rs`, `schema/check.py` (V24), the object engine.
- **Found by:** The same documents run.
- **Defect:** A descriptor listed to its end gives no more until it is rewound.
- **Fix:** Planned as 0 entries until `lseek 0 SET` or a new open; a `readdir` of an inherited
  handle is refused.
- **Evidence:** `expected 4 entries, found 0` before; the plan's fingerprint after.

## 106. A constraint could name no phase with a hyphen, and one over a name no run can give was found after the run

- **Where:** `case.rs`, `builder/aeiou/lock.py`; `schema/constraint-names.json`; REFERENCE §17.
- **Found by:** Constraints written over each result name that REFERENCE lists.
- **Defect:** `result.phase.ior-easy-write.wall_s` was refused, so almost no phase of IO500
  could be judged; `result.emit.nosuch` was taken, and ended the run with exit 1 after it.
- **Fix:** The longest phase declared is read, a name the abstract cannot give is refused at the
  lock and before the run, and one file of cases holds both programs.
- **Evidence:** Refused, and taken, before; the reverse after.

## 107. `--write-compress` was taken, as another workload, where it changes no byte

- **Where:** `main.rs`, `payload.rs` `no_ratio`.
- **Found by:** Options given where they do nothing.
- **Defect:** For an abstract that writes nothing, or declares its content, it moved the
  workload id alone.
- **Fix:** Refused, or passed over from the environment or a file. No committed lock has it.
- **Evidence:** Exit 0 before, 2 after.

## 108. A fingerprint that differed by the storage's `st_blksize` failed with no word of it

- **Where:** `main.rs`, `reported_differs`.
- **Found by:** `aeiou(1)`'s own example on ext4.
- **Defect:** `does not match the expected`, and no more, where one option of the dry run makes
  them equal.
- **Fix:** The message names the number and the option.
- **Evidence:** Tested on one host; the several-host path is the same code.

## 109. A dry run printed nothing, its options among it, until its walk was over

- **Where:** `main.rs`, `dryrun.rs`.
- **Found by:** The Scout case's dry run watched: 590 s of silence.
- **Defect:** Nobody could tell it from a hang, or see a wrong option.
- **Fix:** The options first, then a line on standard error every 10 s.
- **Evidence:** Empty before; standard output else the same bytes on three cases after.

## 110. `series` or `sqpoll-shared` in a shared configuration file refused a run that cannot use them

- **Where:** `main.rs`, `options.rs`.
- **Found by:** One file for several workloads, as `aeiou-config(5)` suggests.
- **Defect:** `--results ... (needed by --series ...)` for a run with no timeline.
- **Fix:** Passed over with a warning; typed, it is refused.
- **Evidence:** Refused before; a warning after.

## 111. Options that change nothing of the abstract were taken in silence

- **Where:** `main.rs`.
- **Found by:** The same sweep.
- **Defect:** `--on-certain-failure`, `--stale-window`, `--max-gap`, `--instances`, and
  `--expect-dataset-id` where nothing reads them.
- **Fix:** Refused when typed; passed over with a warning otherwise.
- **Evidence:** Taken before, refused after.

## 112. A dataset whose directory names two id fields was said to have no directories

- **Where:** `runner/aeiou/src/eval.rs`, `project.rs`.
- **Found by:** Review of the Python tools, which had the same fault (bug 62).
- **Defect:** `directories 0` for `d/{id div 100}/{id div 10}/{id}`.
- **Fix:** Counted: those that hold files.
- **Evidence:** 0 before, 100 after; ten patterns held against their names listed.

## 113. QUICKSTART's Parquet command and `aeiou-datagen(1)`'s examples lacked the values their jobs require

- **Where:** `QUICKSTART.md`, `man/aeiou-datagen.1.md`.
- **Found by:** Two reviewers, running the guides.
- **Defect:** `required parameters with no value`, since those parameters lost their defaults.
- **Fix:** The commands name a case, and a test resolves each command of the guide and of
  `aeiou(1)`.
- **Evidence:** Eight parameters missing before; each resolves after.

## 114. False or dated statements in the pages and READMEs

- **Where:** `README.md`, `QUICKSTART.md`, `man/`, two case READMEs.
- **Found by:** The documents read against the tools.
- **Defect:** A report file under a wrong name, `compare` still to come, options missing from
  `aeiou-config(5)`, and an old demand hash.
- **Fix:** Corrected; `aeiou-config(5)` is held to every `--help`.
- **Evidence:** The new test fails on the old page, passes after.

## 115. A namespace's root inside another's was taken for the other's leftovers

- **Where:** `runner/aeiou/src/run.rs`, `prepare_namespaces`; REFERENCE; `aeiou(1)`.
- **Found by:** An abstract with one namespace at the root and one in a directory of it.
- **Defect:** With the inner one prepared first the run was refused of an empty root for the
  directory it had just made, and with `--clean-namespaces` removed it and failed at its end on
  that root's manifest. The committed abstracts of that shape, IO500's two suites, prepare the
  outer first.
- **Fix:** An output root below another is its own namespace's to check and to empty, in a
  directory and in a bucket. In a directory, what lies beside a dataset's root is left alone as
  before.
- **Evidence:** Three tests fail before, pass after.

## 116. The strace reader looked at every request in flight at each completion once a thread had ended with one

- **Where:** `runner/aeiou/src/strace.rs`, `Flights`, `forget_done`.
- **Found by:** A fresh reading of this round's fixes; a synthetic trace of ended threads.
- **Defect:** Bug 70's fix asked, for each ended thread with a request still in flight, whether
  any request of all was its own, at every completion.
- **Fix:** Requests are counted by thread, and a completion asks of its own.
- **Evidence:** 200,000 requests at depth 256 with 64 ended threads: 2.35 s before, 0.57 s
  after, as with none; the output is the same bytes.

## 117. `b200.sh` refused a day's remaining phases for what only a finished phase needs, and took SEEDS with a leading blank

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200.sh`, `checks`, `check`;
  `tests/test_b200.py`.
- **Found by:** The same reading, walking the kit as its user: `all` run again with a node down.
- **Defect:** This round's checks of the nodes and of the memory (bugs 87 and 94) did not ask
  whether a phase that needs them was still to come: `nothing started`, with floor runs left
  that need neither. `SEEDS=" 1 2"` passed, and gave the first floor runs an empty seed.
- **Fix:** Each is asked only while such a phase is to come; blanks about the seeds are dropped,
  and no seed at all is refused.
- **Evidence:** Two new tests fail before, pass after.

## 118. The names a fed walk keeps cost its planner a fifth more time

- **Where:** `runner/aeiou/src/vm.rs`, `Names`.
- **Found by:** Timing the fix of bug 95 before it was pushed.
- **Defect:** Every submitted body's whole starting state was copied, though few are ever read.
- **Fix:** What a body leaves as it was is counted, not copied, and the `prev` slots are shared
  until changed. Three hundred random timelines, each run to its end, show no lane left waiting.
- **Evidence:** User time of the KV abstract's fed walk, median of 6: 4.56 s before bug 95's
  fix, 5.63 with it, 4.49 now.

## 119. safetensors-load lost the bytes of a tensor its tp does not divide

- **Where:** `workloads/model-loading/safetensors-load/safetensors_load.py`.
- **Found by:** Review of the workloads.
- **Defect:** Each rank read `n div tp` bytes or rows of a split tensor, so a table made at one
  degree and run at another lost the remainder, and nothing said so.
- **Fix:** Rank r reads from `n * r div tp` to `n * (r + 1) div tp`. This moves published ids,
  accepted by the user on 2026-12-30: five-tensors' lock bc0b0401 to afc79693 and workload id
  85ef9855 to c13356cc; gpt2-random's lock 90220470 to 7d43547d and workload id 0238a3fb to
  59b14419. Both divide evenly: their ops and fingerprints do not move.
- **Evidence:** `test_safetensors_load_reads_every_byte_whether_or_not_tp_divides_it` fails
  before and passes after.
