# Release-candidate 2 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The review started at tag `pre-rc2-review` (eaf84f4, 2026-12-29); `aeiou-datagen`, the
deprecated Python writer, is out of scope except where other code depends on it. Each entry:
where, how it was found, what was wrong, the fix, and the evidence, so the work can be replayed
from the tag. A fix that moves a published number is not here until the user has accepted it.

## 1. `b200.sh all` always stopped after a passed `b200.sh check`

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200.sh`, `check` and `all`; the stand-in
  `aeiou-trace` of `builder/tests/test_b200.py`.
- **Found by:** review of the B200 kit, its documented order run against a stand-in node.
- **Defect:** the check captures `true` into `OUT/check/cap`, and `aeiou-trace capture` refuses a
  directory that is not empty. Only `all` marked the check done, so `check` and then `all`, the
  order B200.md gives, checked twice and ended "the checks failed: nothing started". The tests'
  stand-in took any directory, which hid it.
- **Fix:** the check removes its own earlier capture and marks itself done; every `all` takes it
  again. The stand-ins now refuse what the real tools refuse.
- **Evidence:** `test_a_check_and_then_all_runs_every_phase` fails with the old script ("an eBPF
  capture of true failed", "nothing started") and passes with the new; test_b200.py: 16 passed.

## 2. A failed or interrupted floor run of the B200 kit could never be retried

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200.sh`, `phase` and `start`;
  `kit/b200_load.py`, `sample_metrics`.
- **Found by:** the same review; a first try made to fail, then run again.
- **Defect:** a retry reused the phase's directory, whose capture directory was not empty, so the
  engine never started; B200.md promises a restart after an interruption, and one request error
  marks a phase failed. The samples of `/metrics` were appended to the first try's.
- **Fix:** an earlier try is moved whole to `OUT/PHASE.try-N` before the phase starts from nothing;
  its raw trace is removed, with a line saying so, only when `OUT` lacks room for the traces still
  to come. The samples' file starts anew. B200.md says so.
- **Evidence:** `test_a_failed_phase_run_again_keeps_the_first_try_and_ends_done` fails with the old
  script (no `floor-1.try-1`) and passes with the new; test_b200.py: 17 passed.

## 3. `b200.sh` left G3 full, so the suite had no room after the floors

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200.sh`, `fresh`, `phase`, `ph_suite`,
  `check`; `B200.md`.
- **Found by:** review of the kit, with the sizes of the case's shape.json.
- **Defect:** Nothing emptied a phase's directory when it ended, and the next phase emptied only
  its own: about 6 TB of a floor's chunks stood while the suite wrote 6 TB beside them, on a
  disk B200.md said needs 7.68 TB.
- **Fix:** The kit's own directories on G3 and G4 are removed before and after every phase,
  failed ones too, once its metrics are made. What each phase needs is worked out; `check` fails
  on a tier too small and says what to set, and a phase without its room is skipped with the
  reason. B200.md's figures corrected.
- **Evidence:** `test_the_check_and_each_phase_hold_the_free_space_to_what_the_phase_needs`
  fails with the old script and passes with the new. The terabytes themselves were not written:
  the free space is a stand-in `df`'s.

## 4. `HF_HOME` and `HF_TOKEN` set in `b200.env` never reached vLLM

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200.sh`, the reading of the settings,
  and `pack_results`.
- **Found by:** the same review, a stand-in vLLM printing its environment.
- **Defect:** The file was read without exporting it, so vLLM looked for the gated model in
  root's own cache, with no token, while the capture watched the `HF_HOME` of the file.
- **Fix:** What the file sets is exported; the token's value is taken out of every log before
  the results are packed.
- **Evidence:** `test_what_b200_env_sets_reaches_vllm_and_a_token_is_in_no_result` fails with
  the old script and passes with the new.

## 5. `b200.env` overrode the environment, so the documented short try wrote into the real `OUT`

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200.sh`, the reading of the settings.
- **Found by:** the same review, B200.md's short try typed as written.
- **Defect:** The file was read over whatever the caller had set, so `OUT=... sh b200.sh` used
  the file's `OUT`; toy phases marked done there made the real `all` skip them.
- **Fix:** The environment wins over the file, which wins over the defaults; `B200_ENV` may be a
  bare name.
- **Evidence:** `test_the_environment_wins_over_b200_env_and_the_file_over_the_defaults` fails
  with the old script and passes with the new.

## 6. vLLM dying at its start was noticed only after an hour, in every phase

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200.sh`, `start`.
- **Found by:** the same review, a stand-in vLLM that exits at once.
- **Defect:** `start` watched only the stack, which waits for both of its processes, so vLLM
  gone with LMCache's server alive looked like an engine still loading, for `READY_S` (3,600 s).
- **Fix:** Each recorded process is looked at, and the rest of the stack is stopped at once.
- **Evidence:** `test_an_engine_that_dies_as_it_starts_is_noticed_at_once` (vLLM, LMCache) fails
  with the old script and passes with the new.

## 7. A single phase of `b200.sh` took no check, and without `G3_DIR` emptied and filled `/aeiou-b200-g3`

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200.sh`, `drop`, `checks`, `one`.
- **Found by:** the same review, a phase planned from a directory without `b200.env`.
- **Defect:** The checks were `all`'s alone, and the guard on what may be emptied accepted an
  empty `G3_DIR`: as root, the root file system.
- **Fix:** The checks that start nothing come before every phase, and nothing is emptied while
  `G3_DIR` or `G4_DIR` is unset.
- **Evidence:** `test_a_single_phase_takes_the_checks_first`, six phases, all fail with the old
  script and pass with the new.

## 8. `contest.py` with a relative `--aeiou` failed after IO500's whole first round

- **Where:** `workloads/benchmarks/io500/kit/contest.py`, `main`.
- **Found by:** review of the contest package, run with a stand-in IO500.
- **Defect:** The checks tested the path from the caller's directory, and the arms run in
  IO500's: a FileNotFoundError traceback once the first IO500 round was over.
- **Fix:** `--aeiou`, `--suite`, and a `--make` or `--mpirun` given as a path are made absolute,
  as `--io500` is.
- **Evidence:** `test_contest_takes_its_paths_relative_to_where_it_is_called` fails with the old
  script and passes with the new.

## 9. `contest.py --arms aeiou,io500` was a traceback

- **Where:** `workloads/benchmarks/io500/kit/contest.py`, `main`.
- **Found by:** the same review.
- **Defect:** The aeiou arm ran before the IO500 round that gives its counts.
- **Fix:** Io500 comes first in round 1 whatever the order given; later rounds rotate as before.
- **Evidence:** `test_contest_runs_io500_first_in_round_1_however_the_arms_are_given` fails with
  the old script and passes with the new.

## 10. Under eBPF a captured command started with SIGPIPE ignored

- **Where:** `runner/aeiou/src/capture.rs`, `spawn_held`.
- **Found by:** review of the capture tool; the command's `SigIgn` read under each source.
- **Defect:** Rust's runtime ignores SIGPIPE, and an ignored signal survives an exec; `Command`
  restores it, this fork and exec did not, so the application under study behaved otherwise than
  without the tool.
- **Fix:** The child starts with the signals the tool's own caller had.
- **Evidence:** `grep SigIgn /proc/self/status` under `--source ebpf`: `0000000000001000` with
  the old binary, `0000000000000000` with the new. The runner's suite on the merged fixes: 893
  passed.

## 11. Under eBPF a command the kernel could not execute ended 127 without a word

- **Where:** `runner/aeiou/src/capture.rs`, `spawn_held`.
- **Found by:** the same review.
- **Defect:** The child called `_exit(127)` and nothing gave the reason.
- **Fix:** The reason is printed.
- **Evidence:** A script with no `#!`: 127 and silence with the old binary; "cannot be executed:
  Exec format error" with the new. The runner's suite on the merged fixes: 893 passed.

## 12. A capture kept credentials: S3 Express and SSO tokens, and presigned URLs

- **Where:** `runner/capture-shim/src/lib.rs` (`KEEP`, `keep`, `SECRET_PARAMS`),
  `runner/aeiou/src/capture.rs` (`scrub_url`, `scrub_argv`), `requests.rs`.
- **Found by:** review of the library against the man page's promise never to keep a session
  token.
- **Defect:** Every `x-amz-` header but a few named ones was kept, so `x-amz-s3session-token`
  and `x-amz-sso_bearer_token` reached requests.bin and requests.jsonl, as did a redirect's
  `Location` with its signature; the recorded command line lost only a URL's password.
- **Fix:** Headers are kept by whole name alone, and one redaction of a URL
  (`runner/interpose/src/secret.rs`) serves the request line, `Location`, the copy source, the
  command line, the endpoints, and the anchors.
- **Evidence:** The review's script found SECRETSESSION, SECRETSSO, SECRETQ, and a signature in
  the log before, none after; the library's header tests fail on the old source and pass. The
  runner's suite on the merged fixes: 893 passed.

## 13. The capture's library could deadlock the application at its first SSL call

- **Where:** `runner/interpose/src/lib.rs`, `next`.
- **Found by:** review of the library's safety inside an application, then a stress program.
- **Defect:** `next` called `dlopen` from a `dl_iterate_phdr` callback, which holds one of the
  loader's locks and wants the other, while any thread in `dlopen` holds them in the other
  order.
- **Fix:** The loaded objects' own tables are read (`runner/interpose/src/elf.rs`), with no
  `dl*` call under the lock.
- **Evidence:** The stress program: 5 hangs in 19 runs before (0 in 100 without the library), 0
  in 100 after; the new test hung on the old library at its first run and passes. The runner's
  suite on the merged fixes: 893 passed.

## 14. With two libssls in a process, the capture's library sent one's calls to the other

- **Where:** `runner/capture-shim/src/lib.rs`, `real!` for the `SSL_*` functions;
  `runner/interpose/src/elf.rs`.
- **Found by:** the same review; opencv's wheel bundles its own libssl.
- **Defect:** One cached pointer a function, the first libssl loaded, served every caller: with
  `cv2` imported before `ssl`, the application's HTTPS request failed.
- **Fix:** Each call goes to the library its own SSL object belongs to, else to the caller's own
  dependency; a call whose target is a guess is passed on and not recorded.
- **Evidence:** `ssl.SSLEOFError` before and `b'ok'` after, in both import orders and with
  OpenSSL 3.0.13 and 3.5.4; the new test fails on the old library and passes. The aarch64
  entries were compiled and linked, not run. The runner's suite on the merged fixes: 893 passed.

## 15. A PUT sent with `Expect: 100-continue` was recorded as failed with status 100

- **Where:** `runner/aeiou/src/requests.rs`, `convert`; `runner/capture-shim/src/lib.rs`, `see`;
  `objectlog.rs`, `library_request`.
- **Found by:** review of the request pairing, then a real capture.
- **Defect:** The first response head was paired with the waiting request, a `100 Continue`
  included, so the 200 after it matched nothing and the export wrote the PUT as an open failed
  with EIO, its bytes lost.
- **Fix:** An informational response answers no request; when both arrive in one read the
  library records both; an older capture's 100 counts as unanswered.
- **Evidence:** The review's capture exported the PUT as `"ret":"EIO"` with the old binary;
  curl's PUTs, the two responses apart and in one read, are now recorded with status 200
  (`a_put_that_waits_for_100_continue_is_answered_by_its_final_response`). The runner's suite on
  the merged fixes: 893 passed.

## 16. A failed open was counted as an open and a touch, and flipped the digest's verdicts

- **Where:** `runner/aeiou/src/digest.rs`, the `open` event, `retire`, `finish`.
- **Found by:** review of the digest; 64 files read once, each open first refused with EMFILE.
- **Defect:** An open's error was not read: 128 touches of 64 files, `selection: choose` with
  `consume` refuted, and 64 opens left open.
- **Fix:** A failed open is a call on its path, counted in the ops and in nothing else. The test
  golden digest-6ec72e2c, which held a refused request as an open left open, is corrected.
- **Evidence:** On that trace the old binary says `choose; consume refuted`, `opens_not_closed:
  64`; the new says 64 touches, one pass, `undecided`, and no note. The runner's suite on the
  merged fixes: 893 passed.

## 17. A long chain of `x @ (i-1)` first read in a sub-actor overflowed the stack

- **Where:** `runner/aeiou/src/vm.rs`, `resume` and `at`.
- **Found by:** review of the VM; a loop whose fork reads the step before.
- **Defect:** A VM resumed for a fork, a lane, or a submitted body started with no kept value,
  so the first `x @ i` in it recursed to the loop's start: an abort past some 750 links under
  io_uring, and a cost that grew with the square of the loop.
- **Fix:** A snapshot carries the values its walk holds, in shared layers never copied for a
  fork, and past 256 KiB of nested evaluation the innermost `x @ i` is put off, so any chain
  takes a bounded stack.
- **Evidence:** `run` of 3,000 steps under sync, and a dry run of a timeline of 1,000, abort
  with the old binary ("stack overflow") and print their fingerprints with the new; three tests
  in run.rs. The runner's suite on the merged fixes: 893 passed.

## 18. Requests on a connection open across a vfork were no longer recorded

- **Where:** `runner/capture-shim/src/lib.rs`, `close`.
- **Found by:** Review of the library, a program that vforks with a connection open.
- **Defect:** A vfork's child shares the parent's memory, so its closing of the parent's socket
  before its exec unmarked the socket for the parent, whose later requests were lost.
- **Fix:** A socket is unmarked only when the process closing it is the one the library runs
  for.
- **Evidence:** A C program and Python's subprocess recorded requests 0 and 1 of four before,
  all four after; the new test fails on the old library and passes.

## 19. A full disk under the request log ended the application with SIGBUS

- **Where:** `runner/interpose/src/log.rs`, `create`; `runner/aeiou/src/requests.rs`,
  `create_log` and `convert`.
- **Found by:** Review of the mapped log, then a 3 MiB tmpfs.
- **Defect:** The log was a sparse file mapped into the application: a page the disk had no
  block for killed the application under study. `convert` also cut the log in place under any
  process that still had it mapped.
- **Fix:** Every block is reserved before the command starts, and a capture without the room is
  refused with nothing started; `convert` renames a shorter copy over the log. The default
  `--requests-buffer` is 256 MiB, 1 GiB before, since it is now really allocated.
- **Evidence:** On the tmpfs the application died with 135 ("Bus error") before; after, the
  capture is refused, and with `--requests-buffer 1MiB` it ends 0. The test of the cut died of
  signal 7 before and passes.

## 20. Passes over a sample set that overlap were called a draw with replacement

- **Where:** `runner/aeiou/src/digest.rs`, `selection`; `interview.rs`.
- **Found by:** Review of the digest; four shuffles of 64 files with one pair swapped at each
  boundary.
- **Defect:** A pass was taken to end at the first repeat, so passes a few files out of step, as
  a loader with several workers makes, had unequal lengths, which was read as refuting a
  permutation.
- **Fix:** Where the passes are unequal the evenness of the touches decides: too even for a draw
  with replacement (under 5 %) is `consume` with its `overlap` or undecided, too few touches is
  undecided with what would settle it, else `choose`.
- **Evidence:** That trace said `choose` before and `consume`, epoch 64, overlap 2 after; 156
  true draws and 39 weighted sets still say `choose`; the exact chance was checked against a
  separate count.

## 21. `aeiou-trace --exclude` was ignored on an exported trace file and an object log

- **Where:** `runner/aeiou/src/bin/aeiou_trace.rs`, `digest.rs`, `objectlog.rs`; new
  `exclude.rs`.
- **Found by:** Review of the options by kind of input.
- **Defect:** The option was accepted and only an strace's reader used it, so an excluded path
  stayed in the export and the digest.
- **Fix:** It holds for every input, and `metrics` refuses what does not apply to one, as
  `digest` did.
- **Evidence:** `exclude_and_the_refusals_hold_for_every_input` found `p/secret/a` in the export
  before and passes after.

## 22. A UUID in a path made a template of every file

- **Where:** `runner/aeiou/src/digest.rs`, `split`.
- **Found by:** Review of the path templates; 200 files named by UUID.
- **Defect:** A UUID was cut into up to sixteen fields at its dashes and digits, by where its
  letters fell, so files of one kind had many templates and sites; uppercase hex was not taken
  for hex.
- **Fix:** A dashed UUID in either case, and 16 or more uppercase hex digits, are one field.
- **Evidence:** `a_uuid_is_one_hex_field_and_uppercase_hex_is_hex` gave sixteen fields before;
  200 names are one template and one site after.

## 23. A trace read from a pipe could be left whole in the temporary directory

- **Where:** `runner/aeiou/src/bin/aeiou_trace.rs`, `Input`.
- **Found by:** Review of the tool's temporary files; `aeiou-trace ... | head`.
- **Defect:** The copy of standard input was removed at a normal end only, so a reader that went
  away, or a signal, left a trace of any size, and its paths, in the temporary directory.
- **Fix:** The copy's name is removed as soon as the file is open.
- **Evidence:** `nothing_of_a_piped_trace_is_left_when_its_reader_goes` found the copy before
  and nothing after.

## 24. `compare` judged the queue depth of a document that cannot have one

- **Where:** `runner/aeiou/src/compare.rs`, `judge`.
- **Found by:** Review of `compare` over every pair of kinds.
- **Defect:** An object log's or an exported trace's missing depth was judged as a difference,
  OUTSIDE its tolerance.
- **Fix:** Such a row is not judged, and says why.
- **Evidence:** `depth_is_not_judged_against_a_document_that_cannot_have_it` read OUTSIDE
  before; it passes after, in both orders.

## 25. `compare --only` with a name no metric has passed

- **Where:** `runner/aeiou/src/compare.rs`, `run`.
- **Found by:** Review of `compare`'s exit codes.
- **Defect:** A misspelt metric selected no row, and nothing compared was exit 0: a check that
  could not fail.
- **Fix:** An error, exit 1, that names the prefix and lists the metrics.
- **Evidence:** `an_only_that_names_no_row_is_refused` fails before and passes after. The test
  golden cli-76e2813f, which held the exit 0, is corrected.

## 26. `compare` described a capture's requests as a dry run's

- **Where:** `runner/aeiou/src/compare.rs`, `describe`.
- **Found by:** The same review.
- **Defect:** The heading of an object log read "aeiou-requests of None seed None gpus None".
- **Fix:** It is described as the request log it is.
- **Evidence:** `an_object_log_is_described_as_one` fails before and passes after.

## 27. A digest carried the path of the trace it was made from

- **Where:** `runner/aeiou/src/bin/aeiou_trace.rs`, `digest_cmd`.
- **Found by:** Review of the digest as a document to publish in place of a trace.
- **Defect:** Its `trace` was the path as typed: a user's name and directories in a document
  meant to be given away.
- **Fix:** The file's name alone, and the last parts alone of a capture set's; `--paths` keeps
  them as given. The man page says that names in templates stay.
- **Evidence:** Three tests of trace_tool.rs fail before and pass after.

## 28. The digest's memory and document grew with every turn between two templates

- **Where:** `runner/aeiou/src/digest.rs`, lanes and phases.
- **Found by:** Review of the memory rule (per open or path, never per call), then a generated
  trace.
- **Defect:** A lane that went back and forth between two files kept a phase a turn, in memory
  and in the document.
- **Fix:** Past 1,000 phases a lane's are folded, one a template and motif, with `phases_folded`
  saying how many there were; under that the document is unchanged.
- **Evidence:** 100,000 turns: 1,134 MB and a 79.4 MB document before, 62 MB and 12 KB after.
  Over 300 random traces 299 have the same lanes from both; the other is one whose clock steps
  backwards.

## 29. The release's check that the object engine is in the binary could not fail

- **Where:** `.github/workflows/release.yml`, the smoke test.
- **Found by:** Review of the workflows' shell.
- **Defect:** The step ran `! grep -aq ...`; `set -e` never ends a script for a command `!`
  inverts, so a release built without S3 would have shipped.
- **Fix:** An `if` that exits 1.
- **Evidence:** Builder/tests/test_workflows.py runs the step's own shell over a stand-in
  tarball: two of its tests fail with the old workflow and pass with the new. The release
  workflow itself has not been run.

## 30. The release's smoke test lost the failure of a tool at the head of a pipeline

- **Where:** `.github/workflows/release.yml`; `dev.sh`, `fetch`, `check abstracts`, `cov`.
- **Found by:** The same review: GitHub's shell has no `pipefail` when a workflow names none.
- **Defect:** `aeiou datagen | grep`, `dry-run | tail`, and `--help | head` passed whatever the
  tool's exit status. In dev.sh a download that did not unpack went on with whatever tool PATH
  held, `check abstracts` passed over no parameter file, and `cov` hid a failed combine.
- **Fix:** `bash` is named, with `pipefail`, for every step; a reader that stops early reads a
  file; the three of dev.sh stop with the reason.
- **Evidence:** Each tool of the smoke step made to fail: 8 tests fail with the old workflow, 3
  of test_dev.py with the old dev.sh; all pass with the new.

## 31. `aeiou-params lock` with a relative case wrote a wrong name, or refused a good case

- **Where:** `builder/aeiou/lock.py`, `make_lock`.
- **Found by:** Review of the Python tools, each run from other directories.
- **Defect:** The mechanism and the lock's name were read off the path as typed: `lock cases/zz`
  wrote the name `/zz`, and `lock .` looked for the abstract inside the case.
- **Fix:** The case's directory is resolved first.
- **Evidence:** `test_a_lock_is_the_same_whatever_directory_its_case_is_named_from`, one case
  named four ways, fails before and passes after. No committed lock changes.

## 32. The catalog kept a number's old class after the dictionary's bounds changed

- **Where:** `builder/aeiou/catalog.py`, `check` and `write`.
- **Found by:** Review of what `check` holds to what.
- **Defect:** A shape records each measure's class beside its number and nothing looked at it
  again, so a changed bound in attributes.toml left the catalog and the descriptions with the
  old classes, `check` passing.
- **Fix:** Both class the recorded numbers by the bounds as they are, with no dry run: `check`
  fails, `write` puts it right.
- **Evidence:** Two tests of test_catalog.py fail before and pass after. No committed file
  changes.

## 33. `contest.py` with drop-caches and no drop-caches-cmd was a traceback after IO500's first arm

- **Where:** `workloads/benchmarks/io500/kit/contest.py`, aeiou's hook.
- **Found by:** Review of the contest package against IO500's source.
- **Defect:** IO500 has a default command, which its own arms ran; aeiou's hook read the key
  without one.
- **Fix:** The hook takes IO500's default.
- **Evidence:**
  `test_contest_drops_caches_by_io500s_own_command_when_the_configuration_names_none` fails
  before and passes after.

## 34. `x @ i` gave the current step's value of what a cache holds, reached through another binding

- **Where:** `runner/aeiou/src/vm.rs`, `positional_only`; `validate.rs` and `schema/check.py`,
  `unpositional`; `schema/README.md`, V33.
- **Found by:** Review of the VM against V33, with abstracts that go around the checkers.
- **Defect:** V33 refuses `used`, `entries`, `run`, `below` under `@`, but only where they stand
  in the binding's own definition; through another binding they gave the current step's value as
  an earlier one's.
- **Fix:** The walk refuses them however they are reached, and an `elem` or `len` of an array
  bound in the loop too; both checkers refuse that direct form.
- **Evidence:** `used` under `@` gave `d/9, d/3, d/3` before and is refused after; the refusals
  corpus fails before and passes. No committed abstract uses the form.

## 35. A `prev` of a loop around a fork passed `check` and the dry run, and failed the run mid-way

- **Where:** `runner/aeiou/src/validate.rs` and `schema/check.py`; `vm.rs`, `prev`;
  `schema/README.md`, V31.
- **Found by:** The same review.
- **Defect:** Inside a `parallel` a `prev` of the loop around it has no value to read under a
  run; nothing said so before the run was under way.
- **Fix:** Both checkers and the walk refuse it, with one message that says to bind it before
  the fork.
- **Evidence:** `a_prev_of_a_loop_around_the_fork_is_refused_before_any_op` fails before and
  passes after.

## 36. `dry-run --order` left a measured group's joined bodies out of its D

- **Where:** `runner/aeiou/src/vm.rs`, `SpanEnd` and `judged_instance`; `dryrun.rs`,
  `write_windowed`.
- **Found by:** Review of the measured groups under a run's log.
- **Defect:** An instance was counted at its last statement, before the lane waited for the
  bodies it joined, so a group of joined bodies had a D of 0 by a run's log; and the line called
  it a floor.
- **Fix:** It is counted when the last body ends, and under `--order` the report says "by the
  run's log".
- **Evidence:** A group of three had D 0, 0, 0 before and 130, 0, 0 after. Without a log the
  report is byte for byte the same; `--instances` holds the same lines, some of one instant in
  another order.

## 37. An integer `div` or `ceil_div` by a negative divisor was neither the floor nor the ceiling

- **Where:** `runner/aeiou/src/eval.rs`, `floor_div`; `vm.rs`; `case.rs`;
  `builder/aeiou/describe.py`.
- **Found by:** Review of the arithmetic, integers against floats.
- **Defect:** Both used Euclid's division, the floor for a positive divisor alone; a case's
  constraint had the same `div`, and the describer another `mod`.
- **Fix:** One floor division for all; `mod` stays Euclid's, in the describer too.
- **Evidence:** 7 div -2 was -3 before and is -4 after, as over floats; three tests fail before
  and pass after. A positive divisor gives what it gave, and no committed fingerprint moves.

## 38. The Python tools' option lists, the config page, and QUICKSTART had fallen behind the runner

- **Where:** `builder/aeiou/options.py`; `man/aeiou-config.5.md`, `man/aeiou.1.md`;
  `QUICKSTART.md`; `README.md`.
- **Found by:** Review of the pages against the tools.
- **Defect:** The Python list of the config file's tables lacked `cases`, so `aeiou-datagen`
  refused a shared config file with that table and warned on the runner's own variables; the
  config page still had `gpus`; QUICKSTART's table lacked the capture library.
- **Fix:** Brought up to date, and tests hold them to the runner's.
- **Evidence:** The list's test and the page's fail before; 136 tests pass after.

## 39. A file renamed while open lost its position

- **Where:** `runner/aeiou/src/strace.rs`, the renames.
- **Found by:** Review of the paths' state, then 150 random traces a feature against a model of
  a file system.
- **Defect:** An open file was followed by its path, so after a rename its later calls went to
  an open made up at offset 0: a checkpoint written to a temporary name and renamed had wrong
  offsets and opens.
- **Fix:** The open file is followed through renames of files and directories, over a file, by
  exchange, and in flight, and NFS's `.nfs` names.
- **Evidence:** With renames in them nearly all of the 150 traces were wrong before and none is
  after. Not followed: a rename through a symlinked path or by io_uring.

## 40. An append after an unlink, a rename over a file, or a hard link was placed at another file's end

- **Where:** `runner/aeiou/src/strace.rs`, the known sizes.
- **Found by:** The same model.
- **Defect:** The size was kept by path, so a new file of an old name began at the old one's
  end, and a file's second name had none.
- **Fix:** The size is the file's, whatever its names.
- **Evidence:** The model's traces of unlinks, renames, and links: wrong before, 0 of 150 after.

## 41. A path a failed open had asked for was left out of the export's `creates`

- **Where:** `runner/aeiou/src/export.rs`; `strace.rs`.
- **Found by:** Review of what the replay is told the run makes.
- **Defect:** Any open, one that failed with ENOENT included, marked the path as there before,
  so a file an application probed for and then made was not in `creates`.
- **Fix:** Only a call that shows the path to exist marks it.
- **Evidence:** The test of three failures that say nothing and six calls that do fails before
  and passes after.

## 42. An append by io_submit, io_uring, or POSIX AIO was placed at the offset its request named

- **Where:** `runner/aeiou/src/strace.rs`; `export.rs`.
- **Found by:** Review of O_APPEND by interface.
- **Defect:** The kernel ignores a request's offset on such an open, and only the write calls
  did here.
- **Fix:** The request goes at the file's known end, those of one submission one after another.
- **Evidence:** Each interface's test fails before and passes after. The golden export-6586f993
  held a POSIX AIO append at 999999, now at 0.

## 43. A query parameter with no value hid the prefix of an object listing after it

- **Where:** `runner/aeiou/src/objectlog.rs`, `query_value`.
- **Found by:** Review of the request lines.
- **Defect:** The search ended at the first part with no `=`, so
  `?list-type=2&fetch-owner&prefix=p/` was a listing of the whole bucket.
- **Fix:** Such a part is passed over.
- **Evidence:** A unit case and a listing exported at its prefix fail before and pass after.

## 44. One record of S3's own work stopped the reading of a whole server access log

- **Where:** `runner/aeiou/src/objectlog.rs`.
- **Found by:** Review against AWS's page of the log format, which says that any field may be
  `-`.
- **Defect:** A request line that is `-`, unquoted, was an error for the whole file; so was one
  holding unescaped quotes, which the page also documents.
- **Fix:** Such a record is read by its operation and counted under
  `requests_without_request_line`; the field ends at the quote the status follows.
- **Evidence:** A log of both is refused before and read after.

## 45. A character past ASCII in a log's time, or after a `%` in its URL, panicked the reader

- **Where:** `runner/aeiou/src/objectlog.rs`, the time readers and `unquote`.
- **Found by:** Review of the slices of strings.
- **Defect:** A string was cut at byte offsets, inside a longer character.
- **Fix:** A time that is not ASCII is not a time, its record counted under
  `requests_without_time`; a `%` with no two hex digits after it is itself.
- **Evidence:** A MinIO time, an S3 time, and a path each panicked before; read after.

## 46. A trace with clock times that crosses midnight went back a day

- **Where:** `runner/aeiou/src/strace.rs`, the clock.
- **Found by:** Review of `strace -tt`, whose times have no date.
- **Defect:** The first call after midnight was 24 h before the last, so its gaps and depth were
  wrong.
- **Fix:** A step back of more than 12 hours is midnight.
- **Evidence:** The test fails before and passes after. A real step back of over 12 hours reads
  as midnight too, and a quiet day cannot be seen.

## 47. A run of several hosts hung when its changes of names passed one message

- **Where:** `runner/aeiou/src/coord.rs`, `Wire`, `frame`, `Server::judge`; `gate.rs`; `run.rs`.
- **Found by:** Review of the coordinator's messages against the sizes a KV run makes.
- **Defect:** Rank 0 sent every host all the changes in one message; past 256 MiB each host
  refused it unread, and rank 0, writing under the server's lock with no timeout, waited for
  ever.
- **Fix:** The changes go in pieces of at most 16,384; sending never blocks, and a host that
  takes nothing for 30 s is named and given up; a message past the limit is refused by its
  sender with its size.
- **Evidence:** `changes_of_names_past_a_frame_go_in_pieces` hung to its 60 s limit before and
  ends in 2.3 s after; two hosts with 24,000 files at the real limit both exit 0. Not run at the
  size of a many-node KV run.

## 48. `aeiou-launch` expanded only a name's first bracket range and took any port

- **Where:** `runner/aeiou-launch`.
- **Found by:** Review of the script, run with a stand-in ssh.
- **Defect:** `n[1-2]g[1-2]` kept its second range as text, a malformed range was launched on as
  a name, and a port was not looked at.
- **Fix:** Every range is expanded; a bad range or port is a usage error, exit 2.
- **Evidence:** Two tests of test_launch.py fail before; all pass after.

## 49. An instance stopped at a certain failure lost its answers and made the run invalid

- **Where:** `runner/aeiou/src/order.rs`, `Writer::stop` and `Feed::stop`; `run.rs`; `uring.rs`.
- **Found by:** Review of the gate after the run.
- **Defect:** An instance stopped early did not hand its answers and changes of names over, so
  other instances' answers that rested on them were judged illegal.
- **Fix:** It hands over what it has.
- **Evidence:** `a_stopped_instances_changes_are_judged_with` said "1 illegal", the run invalid,
  before (sync, one host); it passes after for sync and io_uring, one host and two.

## 50. A constraint that made a run invalid was told to rank 0 alone

- **Where:** `runner/aeiou/src/main.rs`.
- **Found by:** Review of the verdict's order.
- **Defect:** Rank 0 sent the verdict before it judged the constraints known only after the run,
  so the other hosts reported a good run.
- **Fix:** The verdict is sent after them.
- **Evidence:** The hosts' exit codes and reports disagreed before and agree after. Exit 3, a
  valid run that did not pass, stays rank 0's alone, as documented.

## 51. The lag ceiling crossed on several hosts was an invalid run on all but rank 0

- **Where:** `runner/aeiou/src/main.rs`.
- **Found by:** The same review.
- **Defect:** A run ended by `--lag-ceiling` is a valid run that did not pass; the other hosts
  took it for a failure.
- **Fix:** Every host treats it as rank 0 does, and prints why it ended.
- **Evidence:** Exit codes 3 and 1 before, 3 and 0 after.

## 52. Hosts running different versions of aeiou were merged in silence

- **Where:** `runner/aeiou/src/coord.rs`, `identity_differences`; `main.rs`; `capture.rs`.
- **Found by:** Review of what the hosts compare before the gate.
- **Defect:** The version was not in the identity, so an old binary left on one node was part of
  the result.
- **Fix:** It is, for a run, a datagen, and a capture; the refusal names both versions and
  hosts.
- **Evidence:** `a_host_of_another_version_is_refused` fails before and passes after, the other
  version a made-up one.

## 53. A rank 0 refused before the others connected left them 120 s without the reason

- **Where:** `runner/aeiou/src/coord.rs`, `Server::refuse`; `main.rs`; `capture.rs`.
- **Found by:** The same review.
- **Defect:** Rank 0 exited at its own refusal, and a host that came later retried a closed port
  for 120 s and said "Connection refused".
- **Fix:** Rank 0 stays, up to 120 s, to tell every host why, says so, and ends at Ctrl-C.
- **Evidence:** 122 s and no reason before; the reason at once after. Tested for a run; a
  datagen and a capture share the code.

## 54. `--expect-fingerprint` failed a stopped run on every host but rank 0

- **Where:** `runner/aeiou/src/coord.rs`, `Msg::Result`; `main.rs`.
- **Found by:** The same review.
- **Defect:** A run stopped by hand has part of the ops, and rank 0 does not judge its
  fingerprint; the other hosts did.
- **Fix:** They are told that it was stopped.
- **Evidence:** "fingerprint fdef80654c3053d1 does not match the expected" on the other host
  before, nothing after.

## 55. The coordinator's CPU time lost its ended threads, to 0 at the worst

- **Where:** `runner/aeiou/src/counters.rs`, `threads_cpu_ns` and `CountedThread`; `coord.rs`.
- **Found by:** A failure of
  `two_hosts_call_out_a_run_hook_on_rank_0_and_put_instants_on_its_clock`, 1 in 20 on a loaded
  machine, in this review's own runs.
- **Defect:** The time was the sum over the threads alive, so a thread there at the start and
  gone at the end took its time away, and a negative was printed as 0.
- **Fix:** A thread adds its time as it ends.
- **Evidence:** 4 zeros in 25 runs before, none in 40 after; printing the threads at both
  readings showed `coord-accept` gone.

## 56. A state datagen that was killed left the old plan's manifest complete over half-moved files

- **Where:** `runner/aeiou/src/state.rs`, `begin`, `settle`, `inspect`; `datagen.rs`, `Rounds`.
- **Found by:** Review of the state's order of writes, then a script that kills it at random
  instants.
- **Defect:** Nothing was written at a root before its files changed, so a killed move left the
  old manifest `complete`: a run accepted the root. A first fill killed left files and no
  manifest, refused for good.
- **Fix:** The manifest says `writing`, durably, before the first change, with the plan and the
  states whose files may be there; a run refuses it and the next datagen finishes it.
- **Evidence:** With the old binary killed roots were accepted wrong or could not be finished;
  after, 524 comparisons with a fresh fill in 160 kill rounds, on one host and two, are all
  good.

## 57. Resetting or moving a state several hosts share deleted files another host's state needs

- **Where:** `runner/aeiou/src/state.rs`, `agree` and `Work`.
- **Found by:** Review of the unlinks by host, then two hosts on one root.
- **Defect:** Each host unlinked every path its own table lacks, and on a shared root such a
  path may be another host's.
- **Fix:** The hosts tell each other, by hash and in bounded rounds, what they would unlink;
  what one of them wants stays, and every unlink is done before the first write.
- **Evidence:** 23 of 30 resets and 13 of 30 moves lost files before; 60 of 60 and 40 of 40 good
  after.

## 58. Resetting a dirty state to another plan missed the files the old plan's run made

- **Where:** `runner/aeiou/src/state.rs`, `plan` and `ran_names`.
- **Found by:** Review of a reset without an order log.
- **Defect:** The names the run may have changed were taken from the plan gone to, not the one
  run, so the old plan's files stayed under a complete manifest.
- **Fix:** They come from a walk of the manifest's own plan, and only when a root needs them.
- **Evidence:** 10 files under a manifest of 6 before; 6 after, as a fresh fill.

## 59. Ctrl-C and SIGTERM did not stop a state's fill, and the finished fill was thrown away

- **Where:** `runner/aeiou/src/state.rs`, `Work::each`; `datagen.rs`.
- **Found by:** Review of datagen's signals.
- **Defect:** The state's writers had a halt nothing set, so every file was written, no manifest
  left, and the message spoke of --resume, which does not know a state.
- **Fix:** They share the datagen's halt on every host, and the message says the same command
  finishes it.
- **Evidence:** All three files were written after the signal before; fewer than three after,
  exit 143, and the next datagen finishes it.

## 60. A state was reported complete with its files not flushed

- **Where:** `runner/aeiou/src/state.rs`; `datagen.rs`, `syncfs`.
- **Found by:** Review, the calls read with strace.
- **Defect:** The file systems were flushed before the state was made and never after, so after
  a power loss a complete manifest could stand over lost files.
- **Fix:** Each host flushes them once its share is written, before any manifest says complete.
- **Evidence:** Strace shows no syncfs between the last write and the manifest before, and one
  after. A power loss was not tried.

## 61. Datagen wrote a whole corpus and then failed on an endpoint that did not exist yet

- **Where:** `runner/aeiou/src/datagen.rs`, `flush`.
- **Found by:** Review of the flush.
- **Defect:** It opened every placed directory, an output namespace's among them, though datagen
  makes only the datasets'.
- **Fix:** It flushes the directories it wrote.
- **Evidence:** `datagen_does_not_open_a_place_it_wrote_nothing_in` exits 1 after writing the
  corpus before, and passes after.

## 62. A run refused before its first op left the state dirty, to be written whole again

- **Where:** `runner/aeiou/src/main.rs`, `run_connected`; `state.rs`, `unmark`.
- **Found by:** Review of what may refuse after the marker.
- **Defect:** The marker was written before the cold start, a case's constraints, and the check
  of the run's directory, any of which may refuse.
- **Fix:** It comes after every refusal the host makes alone, and is taken back when the gate
  does not open.
- **Evidence:** The marker was there after a refused run before; after, none, and the next
  datagen writes 0 files.

## 63. A host that started late was refused by the marker of its own run

- **Where:** `runner/aeiou/src/main.rs`; the test in `tests/state.rs`.
- **Found by:** Review of a run of two hosts from an empty state.
- **Defect:** A host that checked an empty state root after rank 0 had marked it found an
  unknown entry and refused, and rank 0 waited 120 s for it.
- **Fix:** Rank 0 marks the root once every host has connected, which follows that host's own
  check (the fix came with the entry before this one; this commit holds it with a test).
- **Evidence:** Rank 1 refused before; 30 of 30 runs pass after.

## 64. The space check ignored the state, whose fill then ran out of space partway

- **Where:** `runner/aeiou/src/state.rs`, `plan` and `Planned::needs`; `datagen.rs`,
  `check_space`.
- **Found by:** Review of the check.
- **Defect:** It summed the datasets alone.
- **Fix:** The state is planned before the gate, and what each root needs beyond what it holds
  joins the same sums, under the same --ignore-space.
- **Evidence:** The old binary began to write three files of 4 PB; the new refuses with 0 bytes
  written, 60 of 60 times.

## 65. An abstract with a dataset and a state could never have its state reset

- **Where:** `runner/aeiou/src/datagen.rs`, `kept`.
- **Found by:** Review of the reset, which is datagen again.
- **Defect:** Datagen refused the dataset's root as not empty.
- **Fix:** A dataset whole there under the same id is kept, and said to be, when datagen makes a
  state too.
- **Evidence:** "ds is not empty" before; 30 of 30 after.

## 66. Datagen did not make a directory the state's history made and left empty

- **Where:** `runner/aeiou/src/state.rs`, `Work::write`.
- **Found by:** Review of the directories.
- **Defect:** Only the directories of its files were made, so a run's first file in another
  failed with ENOENT.
- **Fix:** Every directory of the table is made, its time set last.
- **Evidence:** `a_directory_the_history_left_empty_is_made` fails before and passes after, a
  run too.

## 67. A settled bucket's totals left out the objects the settle found there

- **Where:** `runner/aeiou/src/datagen.rs`, the settle.
- **Found by:** Review of the manifest's sums.
- **Defect:** What the settle wrote was added to what the manifest had, without the objects
  already in the store.
- **Fix:** They are counted and recorded.
- **Evidence:** `files_written` 1 for a bucket of 8 before, 8 after, on MinIO.

## 68. Rank 0 could fail a state after every other host had been told all was well

- **Where:** `runner/aeiou/src/state.rs`, `Probes`; `datagen.rs`.
- **Found by:** Review of the verdict's order.
- **Defect:** A root only some hosts share was refused by rank 0 alone, after every file was
  written and the others had ended well.
- **Fix:** The hosts decide it together before the gate, and rank 0 writes the manifests before
  the verdict.
- **Evidence:** Ranks 1 and 2 exited 0 before; all three refuse, with nothing written, after.
  Sharing that leaves rank 0 out is still not seen.

## 69. The progress of a state's fill read 0/0 files, 0 B written, to its end

- **Where:** `runner/aeiou/src/state.rs`, `Watch`; `datagen.rs`, `Ticker`.
- **Found by:** Review of the progress line.
- **Defect:** It counted the datasets alone, and the writers' notes were never printed.
- **Fix:** Each host's share of the state is in it, and the notes are printed.
- **Evidence:** `0/0 files` before; files, bytes, and totals after, on one host and two.

## 70. Datagen's hosts could make the shares of two plans, given different `--seed`s

- **Where:** `runner/aeiou/src/main.rs`, datagen's identity and its error path.
- **Found by:** Review of what the hosts compare.
- **Defect:** The seed draws the state's keys and sizes and was not compared, so two seeds made
  a mixture that was complete under rank 0's. Also, rank 0 refusing a datagen could end before
  the others had read why.
- **Fix:** The seed is compared when a state is made, and rank 0 tells the others the reason
  itself.
- **Evidence:** Both hosts exited 0 before; refused, naming the seed, after. The lost reason:
  about half of 60 runs under load before, none of 60 after.

## 71. After a killed run datagen refused to reset the state

- **Where:** `runner/aeiou/src/state.rs`, `named_by_run` and `ended`.
- **Found by:** Review of the order logs a killed run leaves.
- **Defect:** An empty or cut log was read as another workload's and the reset stopped, while
  the next run was refused as dirty: only a person could go on.
- **Fix:** Such a log gives the names it can, the plan's are checked with them, and a warning
  says that a path only the run named may stay.
- **Evidence:** "its first line is ``" before; 30 of 30 after.

## 72. Private state roots whose hosts changed ranks kept the other rank's files

- **Where:** `runner/aeiou/src/state.rs`, `split_of`.
- **Found by:** Review of the roots by rank.
- **Defect:** What a root held was worked out for the host's rank now, not the one its files
  were made under.
- **Fix:** It is worked out from the ranks and rotation in the manifest.
- **Evidence:** The root held the other rank's files before; not after.

## 73. The half line a killed run left at its order log's end was read as a whole entry

- **Where:** `runner/aeiou/src/order.rs`, `Reader::line`.
- **Found by:** The test of the reset after a killed run.
- **Defect:** A line cut in a number or an error's name can still read as one, so the walk went
  on with a clock or an answer that never was.
- **Fix:** A line with no newline is where the log was cut, for a reset and for `dry-run
  --order`.
- **Evidence:** "answered E, which it does not expect" before; 30 of 30 after.

## 74. Instances that share names had two states at time zero, datagen's and the gate's

- **Where:** `runner/aeiou/src/state.rs`, `absorb`, `reconcile`; `main.rs`; `DESIGN_REVIEW.md`
  §3.100, the note of 2026-12-29.
- **Found by:** Review of the gate against datagen.
- **Defect:** Datagen applied the instances' histories one after another, the gate took each
  instance's own, so a run from a fresh state was invalid ("it surely existed"), and one host
  made another state than two.
- **Fix:** One definition, the histories merged by planned time, whatever the hosts. The
  manifest is `aeiou_state: 2`; an older state of several instances with a history is made
  again.
- **Evidence:** 3 files on one host where the state is 6 before; one, two, three, and five
  instances on one to three hosts agree with an independent merge after. No committed number
  moves: every committed case has a history of 0 s.

## 75. An array longer than 32 was cut under eBPF, and the capture still said complete

- **Where:** `runner/capture-ebpf/src/main.rs`, `record.rs`; `ebpf.rs`, `incomplete_because`;
  `ebpf_text.rs`.
- **Found by:** Review of the probes' fixed limits, then libaio calls of more than 32 requests.
- **Defect:** `io_submit`, `io_getevents`, and vectored calls were copied to 32 entries; the
  rest were counted in a corner of capture.json and `complete` stayed true, so an application at
  a depth over 32 lost requests silently.
- **Fix:** `io_submit` is copied in chunks by a tail-called program, to 7,920 requests; vectors
  to 1,024 parts; `io_getevents` to 1,000. Whatever is still cut makes the capture incomplete,
  with the reason in `incomplete_because`.
- **Evidence:** `an_io_submit_is_traced_whole_or_not_complete` fails before and passes after on
  the running kernel (6.18). POSIX AIO's lists still copy 32 and now say so; their probes need
  root and were not run.

## 76. Every process of a nested PID namespace was thread 0 of the eBPF trace

- **Where:** `runner/capture-ebpf/src/main.rs`, the record's head.
- **Found by:** Review of the thread ids, then a command run in a new PID namespace.
- **Defect:** The ids were asked for in the capture's namespace, where a process of an inner
  one, a container's, has none: all became thread 0 and their calls were paired with each
  other's.
- **Fix:** The inner processes' ids are read as the capture's namespace has them; one that
  cannot be is counted as a loss.
- **Evidence:** Of 659 calls 95 entries had no exit, 95 exits no entry, and 52 descriptors no
  file before; none of any after.

## 77. A byte escaped before a digit made another file's name under eBPF

- **Where:** `runner/aeiou/src/ebpf_text.rs`, `string` and `annotation`.
- **Found by:** Review of the text against strace's own printing.
- **Defect:** An octal escape was written at its shortest, so one followed by a digit read back
  as another byte.
- **Fix:** Three digits where a digit follows, as strace prints.
- **Evidence:** `a_name_with_an_escaped_byte_before_a_digit_reads_as_under_strace` fails before
  and passes after.

## 78. A descriptor closed by `close_range` and used again by a pipe kept its old file's path under eBPF

- **Where:** `runner/aeiou/src/ebpf_text.rs`, `convert`; `runner/capture-ebpf/src/main.rs`.
- **Found by:** Review of the calls that change the descriptor table.
- **Defect:** `close_range`, `pipe`, `socketpair`, and `unshare` were not followed, so reads of
  a pipe were counted as reads of the file that had its number.
- **Fix:** They are followed, and a descriptor that is no file prints its kind.
- **Evidence:** A read of a pipe was printed as one of `data/big` before and as `<pipe:[?]>`
  after, as strace has it.

## 79. Two captures given one directory wrote one trace over the other

- **Where:** `runner/aeiou/src/capture.rs`, `Claim`.
- **Found by:** Review of the ranks' directories.
- **Defect:** Nothing claimed the directory, so a second capture, or a second rank of one host,
  wrote into the first's files.
- **Fix:** Capture.json is made first, exclusively; a directory taken is refused, saying whether
  its capture runs, was killed, or is another host's.
- **Evidence:** Three tests fail before and pass after.

## 80. A trace strace could not write was recorded as complete

- **Where:** `runner/aeiou/src/capture.rs`, the record under strace.
- **Found by:** Review of what a full disk does.
- **Defect:** Strace's failed writes were not looked at, so a trace cut by a full disk had
  `complete: true`.
- **Fix:** What strace wrote is compared with the file's size, and a trace that does not end at
  a process's end is incomplete; the command's status is kept.
- **Evidence:** `complete` was true before and false after. Any warning of strace's own on
  standard error also makes a capture incomplete.

## 81. A full disk under the eBPF records lost the capture and the command's status

- **Where:** `runner/aeiou/src/ebpf.rs`, `read_loop`; `ebpf_text.rs`, `convert`.
- **Found by:** The same review.
- **Defect:** The first failed write ended the tool with no capture.json, and `--convert`
  refused a records file cut short.
- **Fix:** Whole records are kept, the rest counted (`losses.not_written`) with a warning at
  once; `--convert` reads to the cut and counts it.
- **Evidence:** "File too large (os error 27)" and no record before; the record, incomplete, and
  the command's own status 5 after.

## 82. A signal before the command started did not stop the capture

- **Where:** `runner/aeiou/src/capture.rs`, the signals' states.
- **Found by:** Review of the signals by stage.
- **Defect:** Ctrl-C while the ranks met or the anchors were asked was kept, the command run,
  and the signal then sent to it.
- **Fix:** Every wait before the start ends at a signal, and the command is not run.
- **Evidence:** 10.5 s under strace and 10.8 s under eBPF before, about 1.2 s after.

## 83. SIGHUP, SIGQUIT, SIGUSR1, and SIGUSR2 killed the capture and left the command

- **Where:** `runner/aeiou/src/capture.rs`.
- **Found by:** The same review; a closed terminal is a SIGHUP.
- **Defect:** Only SIGINT and SIGTERM were caught, so the others ended the tool with no record
  while the command ran on.
- **Fix:** All are passed to the command, and the record is written.
- **Evidence:** The tool died of signal 1 with no record before; the test passes under both
  sources after.

## 84. A capture whose command had ended could not be stopped while a process it left ran on

- **Where:** `runner/aeiou/src/capture.rs`.
- **Found by:** The same review; a command that leaves a daemon.
- **Defect:** The capture waited for every process, and a signal was sent only to the command,
  already gone.
- **Fix:** A signal then ends the capture: under eBPF at once, the processes running on; under
  strace it goes to them.
- **Evidence:** About 60 s, the daemon's whole life, before under both sources; the test passes
  after.

## 85. A path the eBPF probe could not read was counted, and the capture still said complete

- **Where:** `runner/aeiou/src/ebpf_text.rs`, `paths_not_copied`; `ebpf.rs`,
  `incomplete_because`.
- **Found by:** Found beside the arrays cut at 32, in the same counters.
- **Defect:** A path unreadable at the call and at its return is printed as an address, so its
  file is not known; it was counted, and `complete` stayed true.
- **Fix:** It makes the capture incomplete; a call the kernel itself failed for that address
  (EFAULT, the application's own) is not counted.
- **Evidence:** `a_path_not_copied_is_a_loss_unless_the_call_failed_for_it` fails before and
  passes after.

## 86. A libaio completion could be missing from a capture that said it was complete

- **Where:** `runner/capture-ebpf/src/main.rs`; `runner/aeiou/src/ebpf_text.rs`; `ebpf.rs`,
  `incomplete_because`.
- **Found by:** `libaio_completions_are_traced_and_read_as_the_calls_they_do` failed once in
  this review's own runs; its command repeated some 500 times under load on the commits before
  and after.
- **Defect:** The kernel does not run a probe that is already running on the CPU, so a
  completion that interrupted the recording of another was never recorded, and the converter
  freed its request without counting it.
- **Fix:** A second program on the same function records what the first is not run for; a
  completion lost all the same, a request the probes' table refused, and any other skipped probe
  make the capture incomplete, with the reason.
- **Evidence:** 1 of 520 captures lost a completion on the commit before this review's other
  eBPF fixes and 5 of 640 after them, the kernel's own count of skipped runs equal to the losses
  each time; none of 400 with the fix. The unit test of that order fails before and passes
  after.

## 87. The test of the shipped Scout case failed on a quick, quiet host

- **Where:** `builder/tests/test_trace.py`, `test_the_shipped_scout_case_runs_end_to_end`.
- **Found by:** It failed once in this review's own run and in one of three repeats; the same
  run then made five times with the binary of before this review and five with the new.
- **Defect:** It wanted reads of G3 from a run of ten seconds, whose loads follow the run's
  timing, by design.
- **Fix:** It asks for writes, evictions, and one read or write for each file opened.
- **Evidence:** No read in 3 of 5 runs of the old binary and in 3 of 5 of the new, so nothing
  this review changed; a smaller G2 or G1 did not make them certain either.

## 88. `x @ i` on a lane of a timeline keyed by its lanes was not `x`'s value

- **Where:** `runner/aeiou/src/vm.rs`, the evaluation of a definition bound around a timeline;
  the test in `runner/aeiou/tests/indexed.rs`.
- **Found by:** A follow-up of this review's own fixes to `x @ i`: a document read both ways at
  two replicas.
- **Defect:** In a timeline `keyed: lanes`, on every instance but the first, `x @ i` of a
  drawing `let` outside the timeline drew with the lanes' key, while `x` had been drawn with the
  actor's. One replica hid it.
- **Fix:** A definition bound around the timeline is evaluated with the actor's key.
- **Evidence:** Instance 1 read `x` as 115170 and `x @ i` as 773154 before; 115170 both ways
  after. No committed abstract uses `@` inside such a timeline, and the catalog's 39 dry runs
  give the same reports as before.

## 89. A `demand` of a draw or a handle that followed the run passed both checkers

- **Where:** `schema/check.py`, `fed_read`, `operands`; `runner/aeiou/src/validate.rs`,
  `fed_read`, `fed_handle`.
- **Found by:** Review of rule V37 against the expressions it must look into.
- **Defect:** The rule did not look into a distribution's operands, a handle, an `array`'s
  value, or an index whose loop's bounds follow the run, so a demand could differ between
  systems under test.
- **Fix:** Both checkers descend into every operand.
- **Evidence:** 11 documents the rule refuses were accepted by both before; refused by both
  after, held by 12 cases of `refusals.json`.

## 90. A `table` over a parameter array longer than its `values` panicked the runner

- **Where:** `schema/check.py`, `check_table`; `validate.rs`, `table`; `vm.rs`.
- **Found by:** Review of rule V52.
- **Defect:** An array given by a parameter was not measured against the values.
- **Fix:** Its default is judged by the check and the value given again at the run; what is left
  is an error of the run.
- **Evidence:** Both checkers accepted and the run panicked before; refused after.

## 91. A draw or a `prev` in a measured group's `key` or `close` was never given its site

- **Where:** `runner/aeiou/src/sites.rs`, the `group` arm.
- **Found by:** Review of the walk that names the sites.
- **Defect:** It walked the body alone, so the runner accepted a document rule V45 refuses.
- **Fix:** It walks the key, the close, and the body.
- **Evidence:** Accepted by the runner and refused by check.py before; refused by both after. No
  committed abstract draws there.

## 92. A field, a namespace, or an actor named for an expression's kind was taken for the expression

- **Where:** `schema/check.py`, `name_map`, `_reads_param`; `runner/aeiou/src/clock.rs`;
  `builder/aeiou/builder.py`, `_has_site`.
- **Found by:** Review with documents whose names are `ref`, `clock`, and the like.
- **Defect:** The walks looked for a key anywhere, names a person chose among them.
- **Fix:** They tell a map of names from an expression.
- **Evidence:** A field named `ref` crashed check.py and others were refused for their version
  before; accepted after, 10 cases.

## 93. A `permute` or a `table` in a namespace, a dataset, or a parameter was not seen by the version

- **Where:** `schema/check.py`, `_uses`; `runner/aeiou/src/clock.rs`, `uses`.
- **Found by:** Review of the lowest-version rule.
- **Defect:** Only the actors were searched, so a document that needs 0.42 or 0.43 passed as
  0.36.
- **Fix:** The whole document is searched.
- **Evidence:** Accepted at 0.36 before; told the version it carries after. The 26 committed
  documents keep theirs.

## 94. A `clock` in a namespace's `size` or an actor's `count` was accepted, and the run's ops followed it

- **Where:** `schema/check.py`, `v46_clock`; `runner/aeiou/src/clock.rs`, `v46`.
- **Found by:** Review of rule V46.
- **Defect:** The rule looked at the actors' bodies alone, so the run's clock could reach what a
  run issues.
- **Fix:** It looks at parameters, datasets, namespaces, and counts too.
- **Evidence:** Accepted before; refused by both after, 4 cases.

## 95. Rule V3 never ended on a `let` defined through itself, and doubled its work with each term of a sum

- **Where:** `schema/check.py` and `validate.rs`, `at_least`; `builder/aeiou/builder.py`,
  `_at_least`, `let`.
- **Found by:** Review, then sums of growing length.
- **Defect:** The bound of a name was worked out again at each use, with no check for a name
  inside its own definition.
- **Fix:** Each is worked out once, and a name in its own definition is out of scope.
- **Evidence:** The runner overflowed its stack and check.py its recursion before; refused
  after. A sum of 22 terms took check.py 16.3 s before, 0.03 s after.

## 96. check.py, and so `aeiou-build`, did not look at an `emit`'s value

- **Where:** `schema/check.py`, `n_emit`.
- **Found by:** The same documents through both checkers.
- **Defect:** The value was never walked.
- **Fix:** It is, as in the runner.
- **Evidence:** Four documents the runner refuses passed check.py before; the same message at
  the same path after.

## 97. An f-string over a symbolic value put its repr in the abstract, one name for every iteration

- **Where:** `builder/aeiou/nodes.py`, `__str__` and `__format__`.
- **Found by:** Review of what the builder does with a name built by Python.
- **Defect:** A node had Python's default text, so `f"run{i}"` was one file for every iteration,
  said by nothing.
- **Fix:** It is an error that says the value is symbolic and has no text at build time.
- **Evidence:** A file named `run<Index …>` before; refused after.

## 98. A parameter's default of `1.0` made an integer parameter

- **Where:** `builder/aeiou/builder.py`, `_param_value`, `_ast_value`.
- **Found by:** Review of the parameters' kinds.
- **Defect:** An integral float was written as an integer, so a later `--param ratio=0.5` was
  refused.
- **Fix:** A value keeps the kind it was given.
- **Evidence:** `--param ratio=0.5` refused before; accepted after. No committed script has such
  a default.

## 99. `name_matches` took a directory when a `let` stood between

- **Where:** `schema/check.py` and `validate.rs`, `nameless`.
- **Found by:** Review of rule V51.
- **Defect:** It looked at the handle written, not at what a `let` or a `cond` gives.
- **Fix:** It follows both.
- **Evidence:** Accepted by both before; refused after, 3 cases.

## 100. `aeiou-build --twice` did not see a workload that only its second build made

- **Where:** `builder/aeiou/cli.py`, `_build_one`.
- **Found by:** Review of the comparison.
- **Defect:** It compared the first build's workloads with the second's, and not the other way.
- **Fix:** The two sets of names are compared.
- **Evidence:** Exit 0 before; "not reproducible", with both lists, after.

## 101. `--hermetic` left most of numpy's unseeded draws open, and `secrets.randbits`

- **Where:** `builder/aeiou/hermetic.py`.
- **Found by:** Review against the functions numpy's global generator has.
- **Defect:** A few were named and the rest forgotten, so a build could differ from the next.
- **Fix:** Every function of that generator is closed, and the other sources of entropy found.
- **Evidence:** `numpy.random.exponential` built before; refused after, and seeded draws give
  the numbers they gave.

## 102. `mixture({w: dist})` lost an arm when two had one weight

- **Where:** `builder/aeiou/dists.py`, `mixture`.
- **Found by:** Review of the builder's distributions.
- **Defect:** The weights were the keys of a Python dict, which keeps one of two equal ones.
- **Fix:** That form is refused; the arms are pairs.
- **Evidence:** One arm of two in the abstract before; refused after.

## 103. The builder package's own example was refused by `aeiou-build`

- **Where:** `builder/aeiou/__init__.py`.
- **Found by:** Running it.
- **Defect:** It used a star import, which `aeiou-build` refuses, and wrote at import.
- **Fix:** Named imports, and the write under `if __name__`.
- **Evidence:** Refused before; a test builds it after.

## 104. The runner read JSON the schema refuses, and the two checkers read a `null` differently

- **Where:** `runner/aeiou/src/ast.rs`; `schema/check.py`, `without_nulls`;
  `schema/abstract-ast.schema.json`; rule V27.
- **Found by:** 3,627 documents, each a good one with a member made null, an optional key added
  as null, or an object made a list, through both checkers.
- **Defect:** The runner's reader took a list for an object and dropped some nulls that check.py
  refused, and the reverse.
- **Fix:** A `null` on an optional key is the key left out, as the rule says, in both; a list
  for an object is refused.
- **Evidence:** 701 verdicts and 14 messages differed before; none after.

## 105. The B200 load client's own CPU was in the time to first token it reports

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200_load.py`.
- **Found by:** Review of where the client takes its clock.
- **Defect:** Every session shared one Python process, so a token waited for that process before
  it was timed.
- **Fix:** The sessions run in eight processes (`--procs`), sending the same requests and
  writing the same rows.
- **Evidence:** On a loaded laptop with 170 streams the median went from 0.135 s to 0.08 and
  0.10 s and the requests issued about doubled; the p99 was not shown to be better there.

## 106. A B200 floor run idled up to 15 minutes after its last answer

- **Where:** `kit/b200_load.py`.
- **Found by:** Walking the kit phase by phase against stand-ins.
- **Defect:** It waited for the end of its window with nothing left to send.
- **Fix:** It ends when the last answer has come.
- **Evidence:** 4.02 s for 3.01 s of work before; no wait after.

## 107. `b200.sh stop` could kill a process that was not its own

- **Where:** `kit/b200.sh`, `stop`.
- **Found by:** Review of the pid files.
- **Defect:** It ended whatever now held an old process id.
- **Fix:** A process id is kept with its start time, and both must match.
- **Evidence:** An unrelated process was ended before; it lives after.

## 108. `b200_load.py summary` left unfinished requests out of the p99 without a word

- **Where:** `kit/b200_load.py`, `summary`.
- **Found by:** Review of what the percentile is over.
- **Defect:** A request with no first token had no row in it, so an overloaded engine looked
  better.
- **Fix:** They are counted and said beside the number.
- **Evidence:** Two tests fail before and pass after.

## 109. `b200.sh` gave LMCache a G3 of 8.25 TB where the case's is 7.68 TB

- **Where:** `kit/b200.sh`.
- **Found by:** Walking the kit against the case's parameters.
- **Defect:** A size in GB was handed to a setting in GiB.
- **Fix:** It is converted.
- **Evidence:** 7680 before, 7152 after.

## 110. `b200.sh` read a trace still being written when its conversion took over ten minutes

- **Where:** `kit/b200.sh`.
- **Found by:** Walking the kit.
- **Defect:** It waited a fixed 600 s and then went on.
- **Fix:** It waits for as long as the trace grows.
- **Evidence:** The stand-in's slow conversion was cut before; whole after.

## 111. `b200.sh` interrupted left its load, its engine, and the engine's workers running

- **Where:** `kit/b200.sh`.
- **Found by:** Walking the kit with Ctrl-C.
- **Defect:** Nothing ended them, and two scripts could share one OUT.
- **Fix:** An interrupt ends what the script started, and an OUT in use is refused.
- **Evidence:** The test hung on what was left before; passes after.

## 112. An engine that died under a load kept its phase going for the rest of its hour

- **Where:** `kit/b200.sh`; `b200_load.py`.
- **Found by:** Walking the kit with an engine that dies.
- **Defect:** Only the engine's start was watched.
- **Fix:** The phase ends, failed, when the engine does.
- **Evidence:** 29 and 65 s in a shortened phase before; at once after.

## 113. `b200.sh` packed no results, and said nothing, with a relative OUT or a log growing as it was read

- **Where:** `kit/b200.sh`, `pack`.
- **Found by:** Walking the kit.
- **Defect:** The path was read from another directory, and tar's warning ended the packing in
  silence.
- **Fix:** OUT is made absolute, and a file that grows is packed as it was.
- **Evidence:** No archive and no message before; the archive after.

## 114. `b200.sh stop` killed the suite's run across nodes without letting it end the other nodes' part

- **Where:** `kit/b200.sh`, `stop`.
- **Found by:** Walking the kit with several hosts.
- **Defect:** `aeiou-launch` was killed outright.
- **Fix:** It is told to end, and given the time to end the others.
- **Evidence:** The other hosts' part ran on before; ends after, on stand-ins.

## 115. With OUT on G3's file system the B200 suite failed at its gate, after hours, and nothing said so before

- **Where:** `kit/b200.sh`, `check`.
- **Found by:** Walking the kit.
- **Defect:** `aeiou run` refuses a results directory on the storage under test, and the check
  did not look.
- **Fix:** The check does.
- **Evidence:** `check` passed before; refused, with the reason, after.

## 116. `DRY=1 b200.sh` marked phases done that never ran, so the real run skipped them

- **Where:** `kit/b200.sh`.
- **Found by:** Walking the kit.
- **Defect:** The dry run wrote its marks in the real OUT.
- **Fix:** It writes none there.
- **Evidence:** `out/compute` existed after a dry run before; not after.

## 117. `B200.md`'s short try ran the whole suite, and its twelve hours were seventeen

- **Where:** `kit/B200.md`; `kit/b200.sh`, `SUITE`.
- **Found by:** Adding up the script's own estimates.
- **Defect:** No setting left the suite out, and the total was written by hand.
- **Fix:** `SUITE=0` leaves it out, the short try uses it, and the guide says 17 hours.
- **Evidence:** The short try listed corpus and suite before; neither after.

## 118. `b200.sh check` passed without access to the gated model, and every engine then failed

- **Where:** `kit/b200.sh`, `check`.
- **Found by:** Walking the kit.
- **Defect:** It never asked.
- **Fix:** It asks Hugging Face for the model's configuration with the token given.
- **Evidence:** Exit 0 with a 401 before; refused after. Only a stand-in was asked, not the real
  site.

## 119. Under a login shell's 1,024 open files the B200 kit's largest decode batch lost requests

- **Where:** `kit/b200.sh`.
- **Found by:** Walking the kit under the default limit.
- **Defect:** A batch of 1,024 connections does not fit in it.
- **Fix:** The soft limit is raised to what the batch needs, or the check refuses.
- **Evidence:** The engine saw 1,024 before; enough after.

## 120. `b200_load.py summary` was a traceback on a run cut short as it wrote a row

- **Where:** `kit/b200_load.py`; `b200.sh`, `status`.
- **Found by:** Walking the kit.
- **Defect:** The last line, half written, was parsed.
- **Fix:** It is left out and said to be.
- **Evidence:** JSONDecodeError before; a summary after.

## 121. The summary `B200.md` gives pooled the corpus's run and G4's, and a failed try's, with the floors

- **Where:** `kit/B200.md`; `kit/b200.sh`, `aside`.
- **Found by:** Walking the guide's own command.
- **Defect:** Its pattern `OUT/floor-*` matched them all.
- **Fix:** The pattern names the floors, and a failed try is kept as `OUT/try-N-PHASE`.
- **Evidence:** The test was written with the fix and not seen to fail first.

## 122. A run never said what it would write, and called a full disk a bad corpus

- **Where:** `runner/aeiou/src/space.rs` (new), `main.rs`, the error of a short write.
- **Found by:** Review of what `aeiou run` checks before the gate, against `aeiou datagen`; a 3
  MiB file system.
- **Defect:** Nothing compared what a run writes with the free space, and a short write was told
  as a corpus that does not match its definition.
- **Fix:** Each host adds up what its instances write by the plan before the gate, for at most
  10 s (`space::WALK`); a run that does not fit is refused on every host, one counted in part is
  told so, and `--ignore-space` skips it. A full file system is called one.
- **Evidence:** "No space left on device" after three writes before; "4.00 MiB to write, 3.00
  MiB free: the run does not fit", nothing written, after. The estimate was 730 MiB for a
  checkpoint of 731. The Scout case reaches its gate in 16 s, 6 s before this check. A cut count
  cannot promise that the run fits, and says so.

## 123. The dry run and the run could give one lock two workload ids

- **Where:** `runner/aeiou/src/main.rs`; `options.rs`.
- **Found by:** Review of the id's options in the two commands.
- **Defect:** Each built them in its own way, with other types.
- **Fix:** They are built in one place.
- **Evidence:** `--expect-workload-id` refused the dry run's own id for a lock with `time_scale:
  1` before; accepted after. The 40 runs of the 38 committed cases keep their ids.

## 124. A required identity option that was not given was not asked for

- **Where:** `runner/aeiou/src/main.rs`; `case.rs`.
- **Found by:** Review of a lock's `required` options.
- **Defect:** The run went on without it to its dataset.
- **Fix:** It is a usage error that names the flag.
- **Evidence:** Exit 1 at the dataset before; exit 2 naming the option after.

## 125. An option taken from the lock was shown as if it had been typed

- **Where:** `runner/aeiou/src/options.rs`.
- **Found by:** Review of the options block.
- **Defect:** Its layer was printed `cli`.
- **Fix:** It is printed `case NAME`, in the block and in the report.
- **Evidence:** `[cli]` before, `[case toy/job]` after.

## 126. A wrong `--expect-workload-id` or an output path that cannot be written was told only after the walk

- **Where:** `runner/aeiou/src/main.rs`.
- **Found by:** Review of the order of the checks.
- **Defect:** They were looked at after minutes of planning.
- **Fix:** They are checked before it, and the check creates and truncates nothing.
- **Evidence:** The walk's own failure came first before; the option's error comes first after.
  An unwritable output of `dry-run` is now exit 2, as a usage error.

## 127. Datagen ignored a case's options beside `--resume`, `--grow`, `--shrink`, and `--settle`

- **Where:** `runner/aeiou/src/main.rs`.
- **Found by:** Review of the options each form takes.
- **Defect:** `--case-run`, `--workloads`, and `--expect-case-sha` were dropped without a word,
  the manifest deciding.
- **Fix:** They are refused there.
- **Evidence:** Taken before; refused after.

## 128. The message for an unknown table of the configuration file left out `[cases]`

- **Where:** `runner/aeiou/src/options.rs`.
- **Found by:** Review of the list against the commands.
- **Defect:** The list was written by hand.
- **Fix:** It is made from the commands.
- **Evidence:** Four tables named before, five after.

## 129. The dry run's bytes a host were not a host's

- **Where:** `runner/aeiou/src/dryrun.rs`.
- **Found by:** Review of the `per host` line.
- **Defect:** It divided every actor by one count, whatever each template's own.
- **Fix:** Each template is divided by its own and summed.
- **Evidence:** "2 actors, up to 16.00 KiB" for a host with 18 and 144 KiB before; the host's
  own after.

## 130. `aeiou cases NAME` printed commands that could not run

- **Where:** `runner/aeiou/src/cases.rs`.
- **Found by:** Typing them.
- **Defect:** It printed `datagen` for cases with nothing to make, left out `--results` where a
  run needs it, and never named the run whose output a case reads.
- **Fix:** The commands are made from the case's abstracts.
- **Evidence:** A test types every command of all 38 cases; the four checkpoint loads were run
  whole after the saves it prints. `parquet/imagenet-rows` still fails in datagen, for a reason
  of its own kept for a decision.

## 131. A request that ended as the B200 load gave up on it was counted twice

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200_load.py`, `send` and `run`.
- **Found by:** A warning in the kit's own tests: a thread wrote to a closed file.
- **Defect:** A request still in flight at the end of the drain is counted unfinished; its row
  could be written after that, a second count, or fail on the file already closed.
- **Fix:** The row and the count are one step, and none is written once the run is over.
- **Evidence:** The row was written before; none after, and the request is in the counts once.

## 132. An engine that died under a B200 load was not named when the load failed first

- **Where:** `kit/b200.sh`, `load`.
- **Found by:** The kit's test of a dying engine failed on a quiet machine.
- **Defect:** Refused at every connection the load ended within the two seconds between looks at
  the engine, and the phase failed with no reason said.
- **Fix:** The engine is looked at once more when a load fails.
- **Evidence:** The test failed 3 of 4 times before, and passed 8 of 8 after.

## 133. Every draw in a dataset's container framing came out the same

- **Where:** `runner/aeiou/src/sites.rs`, `framing`.
- **Found by:** Noticed while fixing the group's `key`; both checkers accept a draw there.
- **Defect:** The walk that gives each draw its site did not enter `format.framing`, so all of
  them had one.
- **Fix:** It does, every field named so that a new one cannot be forgotten.
- **Evidence:** Four draws were all 437392 before, four values after. No committed abstract
  draws there.

## 134. The test of a corpus larger than the disk would have filled it

- **Where:** `runner/aeiou/tests/run.rs`; `tests/common/mod.rs`, `capped`.
- **Found by:** After the state's test of the same kind wrote 26 GB with the check it tests
  taken out.
- **Defect:** It asked for 976 PiB in its own process and relied on the check to be refused.
- **Fix:** It runs the command, held to 1 MiB a file.
- **Evidence:** Passes; without the check it can write 1 MiB a file at most, as shown for the
  state's test.

## 135. A joined body of an outer measured group ended an inner group's wait

- **Where:** `runner/aeiou/src/exec.rs`, `JoinBodies`; `vm.rs`, `Lane::bodies`.
- **Found by:** Review of nested measured groups.
- **Defect:** The bodies a group waits for were counted without saying whose they are: the run
  ended the inner wait early, and the walk held it for the outer's too.
- **Fix:** Each body carries its group.
- **Evidence:** The inner time was 143 µs of a true 173 ms under `sync` before; 173 ms after,
  under every backend.

## 136. Under `io_uring` and `libaio` an op's latency held the making of the loop's later ops

- **Where:** `runner/aeiou/src/uring.rs` and `aio.rs`, `Stamps`.
- **Found by:** Review of where an op's clock starts.
- **Defect:** Ops handed over together were stamped as each was made, so the first of a batch
  paid for the runner's work on the rest.
- **Fix:** The clock starts when the batch is handed to the kernel.
- **Evidence:** An op was stamped 100 µs before it was handed over before; at it after. Such
  runs report lower latencies than v0.10.0's. A completion that lands while the loop is busy is
  still seen late, and the reference says so.

## 137. The event loops' buffer pool kept a buffer of every size it had ever used

- **Where:** `runner/aeiou/src/uring.rs`, `Pool`.
- **Found by:** Review of the pool.
- **Defect:** A freed buffer served its own size alone and was never given back, past
  `--buffer-mib`.
- **Fix:** An op takes the smallest free buffer that holds it, and free ones are given back
  above the target.
- **Evidence:** 400 reads of 400 sizes held 1.89 GiB before and 19 MiB after.

## 138. The making of a write's bytes was in a measured group's D and in no lateness

- **Where:** `runner/aeiou/src/exec.rs`, `complete`; `run.rs`; `uring.rs`.
- **Found by:** Review of what a group's time holds.
- **Defect:** The time from an op being due to its call held the generating of its data, which
  is the host's work.
- **Fix:** A group's lateness holds it, and the report gives it as a number of its own. The 10
  ms limit judges what it judged before, without it (a commit after this one puts that back):
  whether it should make a run invalid is left open, dated, in `DESIGN_REVIEW.md`.
- **Evidence:** D and the sum of latency and lateness differed by 9.8 ms over a run before;
  equal to the nanosecond on five backends after. Five writes of 128 MiB are valid 10 of 10
  times, as before.

## 139. Under the event loops a timeline's clock ran while its first 10 s was planned

- **Where:** `runner/aeiou/src/uring.rs`, `TlDrive::start`.
- **Found by:** Review of a timeline's start.
- **Defect:** The start was taken when the driver was made, before the planning, so the first
  ops were late.
- **Fix:** It is taken when the first plan is ready.
- **Evidence:** The clock was set at creation before; after the planning now.

## 140. An actor whose ops are all inline kept an event loop from seeing Ctrl-C, SIGTERM, and its other actors

- **Where:** `runner/aeiou/src/uring.rs`, `TURN_STEPS`.
- **Found by:** Review of the loop's turn.
- **Defect:** A task ran until it waited, and `access`, `lseek`, `readdir`, and `close` never
  wait.
- **Fix:** A turn is 1,024 steps or 1 ms of such ops for one task.
- **Evidence:** Ctrl-C over 20 million `access` calls was not seen after 23 s before; the run
  ends in 26 and 116 ms after.

## 141. An event loop left open every file a sub-actor had not closed, a descriptor a fork

- **Where:** `runner/aeiou/src/run.rs`, `ActorState`.
- **Found by:** Review of what ends with a sub-actor.
- **Defect:** Its open files were let go without a close.
- **Fix:** They are closed when it ends, in every backend.
- **Evidence:** A run held to 256 descriptors failed with EMFILE before; ends well after.

## 142. An op did not wait for one on its path that the driver still held past its horizon

- **Where:** `runner/aeiou/src/exec.rs`, `done`.
- **Found by:** Review of the order of ops on one path.
- **Defect:** The record of a path was dropped by age while an op on it was still held.
- **Fix:** It is kept until that op is done.
- **Evidence:** After 1,500 other paths the op was planned 0.5 s too early before; in order
  after.

## 143. SIGTERM, Ctrl-C, or another actor's failure waited for the rest of a compute

- **Where:** `runner/aeiou/src/run.rs`, `sleep_until`.
- **Found by:** Review of the waits.
- **Defect:** A compute was one sleep.
- **Fix:** The wait ends when the run is told to stop.
- **Evidence:** 10 s after a SIGTERM before, 53 ms after.

## 144. In a timeline of run order a group's wait for its bodies was counted again in what its lane did next

- **Where:** `runner/aeiou/src/exec.rs`, `Lane::lag`.
- **Found by:** Testing the nested groups.
- **Defect:** The lane's lag was not brought up to date after the wait.
- **Fix:** It is.
- **Evidence:** The next op was planned 100 units late in the test before; on time after. The KV
  abstracts' lanes had no such lag, so their times did not hold it.

## 145. A timeline of many short lanes ran out of memory under a thread backend, and the limits line counted none

- **Where:** `runner/aeiou/src/limits.rs`, `Walk::timeline`; `run.rs`, `lane_buffers`.
- **Found by:** Review of the estimate, then 40,000 lanes.
- **Defect:** A timeline was taken for one thread, and each lane's thread took a read and a
  write buffer whatever its ops.
- **Fix:** The lanes are counted as planned and their buffers held against the memory available;
  a buffer is made only for a kind of op the timeline has.
- **Evidence:** The kernel ended the run for memory before; it ends well in 176 MiB after. A
  walk cut short in a timeline's history still sees no lanes, and says how far it came.

## 146. Under run order a thread backend started a lane's thread as its first op was due

- **Where:** `runner/aeiou/src/run.rs`, `SPARE_LANES`.
- **Found by:** Five tests failed for lateness once an op's whole lateness was counted.
- **Defect:** Such a timeline is planned no further than its clock, so a lane's thread, and its
  buffers' first touch, came with its first op: 10 to 30 ms on a busy host.
- **Fix:** Four threads are kept ready.
- **Evidence:** Five tests of `sync` failed before; they pass eight times over after.

## 147. An event loop that panicked left the abort flag down and its requests in the kernel

- **Where:** `runner/aeiou/src/uring.rs`; `run.rs`.
- **Found by:** Review of the error paths.
- **Defect:** The panic went out of `run`, the other actors not told and the kernel still
  writing into buffers let go.
- **Fix:** It is an error like another: the others are told, and the requests waited for.
- **Evidence:** The panic left `run` before; an error, with nothing in flight, after.

## 148. Under `--s3 async` a phase's CPU was reported from a thread many instances share

- **Where:** `runner/aeiou/src/run.rs`.
- **Found by:** Review of the CPU numbers.
- **Defect:** The thread's clock was read as if it were the instance's own.
- **Fix:** It is left out there, as for the event loops.
- **Evidence:** A number that was not the phase's before; none after.

## 149. `io_uring`'s `stat` and `fstat` asked the kernel for the size alone, where the calls ask everything

- **Where:** `runner/aeiou/src/uring.rs`, the `statx` entries.
- **Found by:** Reading, settled from the kernel's source (v6.12).
- **Defect:** An NFS client flushes a file's dirty pages, and asks the server again, by which
  attributes are asked, so a ring's `stat` could skip what the application's causes.
- **Fix:** It asks what `stat` asks.
- **Evidence:** The entry's mask was 512 before and is `stat`'s 2047 after. Not measured on an
  NFS mount.

## 150. The executor scanned every lane's timer to find the next

- **Where:** `runner/aeiou/src/exec.rs`, `next_wake`.
- **Found by:** Reading, beside the lanes' memory.
- **Defect:** It looked through a whole heap at each completion for the least, which is its top.
- **Fix:** It takes the top.
- **Evidence:** The same result with less work; no test of its own.

## 151. `dev.sh check` tested an old build of the runner in the job that builds none

- **Where:** `dev.sh`, `job_abstracts`; the test in `builder/tests/test_dev.py`.
- **Found by:** This review's own full check: one test failed against a binary built before its
  fix.
- **Defect:** The job leaves out what needs the runner, but the tests look for
  `runner/target/release/aeiou`, and a checkout that was ever built has one. CI has none, so it
  was never seen there.
- **Fix:** The job names a runner that is not there.
- **Evidence:** `test_the_abstracts_job_tests_no_build_the_checkout_already_has` fails before
  and passes after.

## 152. The test of the printed commands failed when two of its runs began in one millisecond

- **Where:** `runner/aeiou/tests/listing.rs`, `every_command_printed_is_one_that_runs`.
- **Found by:** This review's own full check.
- **Defect:** Its four threads gave their runs one `--results` prefix, whose directory is named
  by the millisecond, and the runner rightly refuses to write over another's.
- **Fix:** Each thread has its own prefix.
- **Evidence:** It failed once in the full check, on that refusal; passes 12 of 12 after.

## 153. `dev.sh cov` gave no report after two of this review's own tests

- **Where:** `runner/aeiou/tests/common/mod.rs`, `NO_PROFILE`; `capture.rs`, `capture_ebpf.rs`,
  `space.rs`.
- **Found by:** This review's own coverage run.
- **Defect:** The tests that hold a command to a file size held its coverage profile to it too,
  and one profile cut short stops the merge of all of them.
- **Fix:** Such a command's profile goes to /dev/null.
- **Evidence:** Two of 2,857 profiles were corrupt, 100,000 and 200,000 bytes long as the two
  tests' limits, before; the report is whole after: Rust 95.2 % of regions and 96.1 % of lines,
  Python 98 %.

## 154. The case `parquet/imagenet-rows` was a corpus no datagen could write

- **Where:** `workloads/input-pipeline/stream/parquet/cases/imagenet-rows/`.
- **Found by:** Review of the Python tools, the case's own printed `aeiou datagen` command.
- **Defect:** 1,281,167 samples at 1,024 a shard left a last shard of 143 rows whose third row
  group is short, and `aeiou datagen` refuses such a Parquet file, so the case could never be
  run.
- **Fix:** 1,281,024 samples, 1,251 whole shards. This moves published numbers, accepted by the
  user on 2026-12-29: files 1,252 to 1,251, bytes 159,724,993,133 to 159,706,702,760, lock
  dd43ce00 to 75935384, workload id e6a9fe75 to 2463e91c, and the dataset id. The plan's ops and
  fingerprint do not move.
- **Evidence:** A new test in test_formats.py frames every committed container case's whole
  corpus by its writer: fails on the old case, passes on the new.

## 155. `faiss-ivf-ondisk` dropped the lists its prefetch threads do not divide

- **Where:** `workloads/vector-search/faiss-ivf-ondisk/faiss_ivf_ondisk.py`.
- **Found by:** Review of the workloads.
- **Defect:** Each thread read `nprobe div threads` lists, so nprobe 48 over 32 threads read the
  lists of nprobe 32.
- **Fix:** Each thread takes its share, one more for the first of an uneven split. This moves
  published ids, accepted by the user on 2026-12-29: lock 6c7400ac to e9c7c7d0, workload id
  100de759 to 833f6364. The committed case divides evenly: its 2,572 ops and its fingerprint do
  not move.
- **Evidence:** `test_vector_search_reads_what_an_unequal_split_leaves` fails before and passes
  after.

## 156. `diskann-search`'s node cache left out its last submit, 5 of its 10,765 reads

- **Where:** `workloads/vector-search/diskann-search/diskann_search.py`.
- **Found by:** Review of the workloads, the case's README against its plan.
- **Defect:** The loop ran `node_cache div cache_batch` submits of 8, 10,760 reads of the 10,765
  the parameters hold.
- **Fix:** The last submit is the rest. This moves published numbers, accepted by the user on
  2026-12-29: sift1m-cache's fingerprint 0677a5b46305dddd to 1772e2d52a5cd159, ops 115,476 to
  115,481, bytes read 504,948,743 to 504,969,223, lock 0369e336 to 7f648e78, workload id
  f6158c2e to 55d56326; sift1m-nocache's lock 2fba5514 to bd173f59 and workload id c10a6ccb to
  e27e5ae9 alone.
- **Evidence:** `test_vector_search_reads_what_an_unequal_split_leaves` fails before and passes
  after.
