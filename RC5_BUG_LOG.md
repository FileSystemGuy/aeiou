# Release-candidate 5 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The fourth round of the big polishing step, started at 057669cb (v0.10.1, 2026-12-30), after
rounds 1 to 3 (`RC2_BUG_LOG.md`, `RC3_BUG_LOG.md`, `RC4_BUG_LOG.md`); `aeiou-datagen`, the
deprecated Python writer, is out of scope except where other code depends on it. Each entry:
where, how it was found, what was wrong, the fix, and the evidence, so the work can be replayed.
A fix that moves a published number is not here until the user has accepted it.

## 1. A rank 0 whose own name is loopback to itself listened where no other host is

- **Where:** runner/aeiou/src/coord.rs (listen, listen_everywhere, Server::listening), main.rs,
  capture.rs; builder/aeiou/coord.py (_listen)
- **Found by:** Review: a run on this machine, whose /etc/hosts has Debian's 127.0.1.1 line,
  rank 1 connecting by the machine's other address
- **Defect:** Rank 0 bound the first address its own name gave, 127.0.1.1, and every other host
  was refused for 120 s.
- **Fix:** A name that is a loopback address on rank 0's host is listened on at every address,
  IPv4's and IPv6's, and the line printed says so; an address, or localhost, is taken as given;
  a port in use is still refused. The pages say what is open and that the protocol has no
  authentication. The Python coordinator too.
- **Evidence:** Before: listening on 127.0.1.1, both ranks exit 1 at 120 s. After: both exit 0
  in 1.7 s, rank 1 through 172.19.32.200. New unit tests in coord.rs and test_coord.py pass.

## 2. The hosts' clock offsets were given with no bound, and measured once

- **Where:** coord.rs, gate.rs (Clocks), run.rs (Report.clocks), main.rs (run_connected),
  report.rs
- **Found by:** Review: a relay delaying one way by 200 ms, and a clock shim drifting 1e-3
- **Defect:** An offset 100 ms wrong was printed as true; with drift, 39 of 40 releases of a
  barrier fell under 0 and were shown as 0.
- **Fix:** Rank 0 measures again after every run of several hosts, once each has ended its
  share; clock_bounds_ns in the report, a 'clocks:' line in the text, and releases that came out
  under 0 counted (barrier_release_early). The bound is stated, nothing is corrected for drift,
  and nothing is sent in the timed part.
- **Evidence:** Before: the new test finds an offset of 50.08 ms and no clock_bounds_ns. After:
  it passes, the late trip before the gate or after it; at drift 1e-3 over 4 s the bound is 4.09
  ms and 35 of 120 releases are counted as under 0.

## 3. A host every other waited for was named by nobody

- **Where:** coord.rs (Late, missing, accept_loop)
- **Found by:** Review: messages Ready and Report kept back by a relay
- **Defect:** The connect window's error did not name the ranks missing; a host alive but stuck
  before the gate or after its last op held every other for ever, unsaid.
- **Fix:** Rank 0 says on stderr which ranks have not connected, are not ready, or have not
  ended their share, after 10 s and each time the wait has doubled. No new time limit.
- **Evidence:** Before: '1 of 2 hosts connected within 120s' and no name. After: the new test
  passes for all three waits.

## 4. Rank 0 counted one open file a host and used two, and waited after it could accept no more

- **Where:** limits.rs (coordinator_fds, room_for_hosts), coord.rs (start_held, accept_loop,
  refuse)
- **Found by:** Review: 24 ranks with rank 0 under ulimit -n 50
- **Defect:** The limit check passed, accept failed half way with EMFILE, and rank 0 then waited
  up to 119 s on a port nobody listened at.
- **Fix:** The count is two a host; a rank 0 of a run, a datagen, or a capture with no room for
  its hosts stops before it listens, naming ulimit -n; nothing waits once accept has failed.
- **Evidence:** Before: the new test (60 hosts, limit 120, --ignore-limits) ends after 120 s
  with '1 of 60 hosts connected'. After: refused at once, passes.

## 5. A rank started twice was refused as 'out of range or already connected'

- **Where:** coord.rs (serve_loop), builder/aeiou/coord.py
- **Found by:** Review: one rank started twice
- **Defect:** Two causes in one message, without the host that holds the rank.
- **Fix:** Two messages; the second names that host and the --rank given twice.
- **Evidence:** The text in cov_c3.rs and test_coord.py, changed with it, passes. Not run
  against the old text: it is the literal replaced.

## 6. Instances that passed a barrier unequal numbers of times were warned of only by chance

- **Where:** coord.rs (Local, Tcp, check_release), the warning's text in run.rs and report.rs
- **Found by:** Review: instances of 2, 5, 8, and 11 rounds on 1 to 7 hosts
- **Defect:** A release was counted only when an instance left while others waited: 0 of 12
  one-host runs warned.
- **Fix:** Every release without an instance, or a host, that has left is counted, whenever it
  left.
- **Evidence:** Before: the new test finds no warning on one host. After: 3 releases warned of
  on one host and on two. Three counts in two tests of cov_c3.rs held the old rule and were
  changed.

## 7. A run hook was called out by nobody when rank 0 held no instance

- **Where:** hook.rs (claims), run.rs, uring.rs
- **Found by:** Hooks tried under --rank-rotate, 1 instance on 3 hosts
- **Defect:** The hook was left to rank 0's first instance; rotated, rank 0 may have none, and
  the run passed with its sync never made.
- **Fix:** The host of instance 0 calls it: rank 0 in every run not rotated.
- **Evidence:** Before: the new test's log is empty. After: one call, on rank 2, under sync and
  io_uring.

## 8. a shape.json that was no shape ended aeiou-catalog in a traceback

- **Where:** builder/aeiou/catalog.py (_recorded)
- **Found by:** Review, this area: a merge conflict put into a shape.json
- **Defect:** _recorded read every shape.json before anything forgave it, so `write`, which
  would remake the file, and `check` ended in a traceback that named no file.
- **Fix:** A file that is no shape is reported stale as `not a shape`: check names it, write
  measures it again.
- **Evidence:** Red: json.decoder.JSONDecodeError and KeyError 'ast_sha256'. Green after;
  test_catalog.py 135 passed.

## 9. a changed tolerance left a shape's "seeds differ" as it was

- **Where:** builder/aeiou/catalog.py (_moving_now, _recorded, finish_recheck)
- **Found by:** Review, this area: a tolerance of attributes.toml changed in a copy of
  workloads/
- **Defect:** A shape's `moving`, `stable` and `spread` were held to nothing, so CATALOG.md's
  `seeds differ` stayed as it was after a tolerance changed, and check said ok.
- **Fix:** The recorded spreads are judged by the dictionary's tolerances now, with no new key
  in shape.json; a shape they change is stale and write measures it again; check with the runner
  compares spread and moving where its length is the case's own. The params file's name is held
  too.
- **Evidence:** Red: 2 tests failed (check exit 0, no word of the tolerance). Green: 2 passed;
  test_catalog.py 137 passed; the 30 committed runs under 3e5 ops re-measured, 0 differ.

## 10. the dictionary's `metadata` left out two of the calls it counts

- **Where:** workloads/attributes.toml, CATALOG.md
- **Found by:** Review, this area: the glossary against catalog.METADATA
- **Defect:** The words for `metadata` left out access and truncate, which the number counts.
- **Fix:** Both named; CATALOG.md regenerated with --no-shapes. Words alone, no number.
- **Evidence:** Red: the two lists differ at index 3. Green: 1 passed; the catalog's own checks
  4 passed.

## 11. a timeline's lanes were planned with the actor's open files and run without them

- **Where:** runner/aeiou/src/{vm,run,uring,validate}.rs, schema/check.py (V24)
- **Found by:** Review, this area: writing an abstract for another check
- **Defect:** An op in a timeline on a file the actor opened before it passed check and the dry
  run, then failed EBADF under every backend, after the run's writes: a lane's descriptor table
  began empty.
- **Fix:** The run does it: each lane starts with the actor's files open where the timeline
  begins, in the thread backends and the event loop (where the actor's own ops got a task of
  their own; they were on lane 0's). V24 holds there, in both checkers. A file another lane
  opened, and a close of the actor's file in a lane, are refused by the walk: no run ever did
  either.
- **Evidence:** Red: `Bad file descriptor (EBADF)`. Green under io_uring, libaio, sync,
  posix-aio, mmap; 396 of 397 of the area's runner tests (the other was M8's new test, its
  expected order wrong, since corrected); test_builder, test_checkers, test_man 299 passed.
  Every committed AST still passes. One refusals.json case (V39) given an offset so that it
  holds one error.

## 12. the dry run's metrics cut and joined runs across a timeline's lanes

- **Where:** runner/aeiou/src/metrics.rs (Stream)
- **Found by:** Review, this area: the dry run's metrics against those of its own emitted trace
- **Defect:** A timeline's lanes shared one table of runs and open files, by path, so two lanes
  each reading a file in order were 8 runs of one op.
- **Fix:** Each executor lane is a context of its own, starting with the actor's.
- **Evidence:** Red: [[1, 8]] for [[4, 2]]. Green, and equal to the emitted trace; 90 random
  timelines agree. Committed shapes: every one but agentx-scout-b200 re-measured with the fixed
  runner, see the last section.

## 13. a file made with O_TRUNC and read by another instance was two objects

- **Where:** runner/aeiou/src/metrics.rs (Metrics::ended)
- **Found by:** Review, this area: the same oracle, several instances
- **Defect:** A truncate to nothing gave the file a key of its maker's walk alone, so its
  readers in other instances found another object.
- **Fix:** A file this walk has not touched keeps its key.
- **Evidence:** Red: [[3, 1], [1, 1]] for [[4, 1]]. Green. Committed shapes: every one but
  agentx-scout-b200 re-measured with the fixed runner, see the last section.

## 14. a sub-actor's op on its parent's open of an unlinked file went to another file

- **Where:** runner/aeiou/src/metrics.rs (Stream::own_turn)
- **Found by:** Review, this area: the same oracle, names unlinked while open
- **Defect:** A sub-actor began with no open files, so a read through its parent's open of an
  unlinked file was of a new file.
- **Fix:** Sub-actors and loader workers begin with their parent's.
- **Evidence:** Red: [[1, 2]] for [[2, 1]]. Green (in the area's 176 runner tests, all passing).
  Committed shapes: every one but agentx-scout-b200 re-measured with the fixed runner, see the
  last section.

## 15. the metrics' depth ran on across a loader's batches

- **Where:** runner/aeiou/src/metrics.rs (own_turn, a worker's end of batch)
- **Found by:** Review, this area: a loader against the same written out with a put
- **Defect:** A chain of parallels ends at a put, and a loader's batch did not end it: depth 6
  for six batches of one.
- **Fix:** The chain ends at a batch's end.
- **Evidence:** Red: depth {6: 1} for {1: 6}. Green. Committed shapes: every one but
  agentx-scout-b200 re-measured with the fixed runner, see the last section.

## 16. `--metrics-block` took blocks of two files that had one name for one block

- **Where:** runner/aeiou/src/metrics.rs (block_key)
- **Found by:** Review, this area: random traces with block metrics on
- **Defect:** A name's n-th file and a block's number were mixed with one constant and
  cancelled, so a first touch was reuse.
- **Fix:** The file's key is hashed before the block's number is mixed in.
- **Evidence:** Red: first touch 1 write for 2. Green. Committed shapes: every one but
  agentx-scout-b200 re-measured with the fixed runner, see the last section.

## 17. `compare --tolerances` said an entry that matches a row matches none

- **Where:** runner/aeiou/src/compare.rs (judge)
- **Found by:** Review, this area: entries that overlap
- **Defect:** An unseen entry behind a broader one, and an outside entry of a row not judged,
  were noted as matching no row.
- **Fix:** The note is held to the rows.
- **Evidence:** Red: 5 notes for 2. Green; the compare tests pass.

## 18. a `p50_c50` bound was one rank too high at some odd counts

- **Where:** runner/aeiou/src/case.rs, builder/aeiou/catalog.py (bound_rank)
- **Found by:** Review, this area: the rank against exact integers
- **Defect:** Where the cumulative equals the confidence, the sum of logarithms fell a last bit
  short and the next rank was taken.
- **Fix:** Both take a sum within 1e-9 of the logarithm. Both are held to one table,
  tests/bound_ranks.json, 889 ranks by exact arithmetic.
- **Evidence:** Red: n = 5 gives 4, not 3. Green in both. The 108 floor ranks of the committed
  shapes, Scout's among them: 0 move.

## 19. an emitted trace put an append at the open's position, byte 0, not the file's end

- **Where:** runner/aeiou/src/emit.rs
- **Found by:** Review, second pass: random abstracts with datasets, loaders, appends, direct
  I/O and timelines against their emitted traces
- **Defect:** `dry-run --emit-trace` wrote an append without its offset; a reader of the file
  takes such a line at the open's position, so the digest counted appends from byte 0.
- **Fix:** Every read and write of an open with APPEND is written with the offset the walk put
  it at, as export does.
- **Evidence:** Red: distinct bytes 1400 for 2400; 15 of 60 random abstracts differed. Green;
  150 of 150 agree. No committed abstract appends.

## 20. `compare --pair` given one template of A twice dropped the second without a word

- **Where:** runner/aeiou/src/compare.rs (structure)
- **Found by:** Review, second pass: the structure half of compare
- **Defect:** A template of A given two of B's was compared with the first, the second dropped
  without a word; B's given twice was refused.
- **Fix:** Refused in the same words. The man page and reference now say --pair goes before
  identical text, as it does.
- **Evidence:** Red: exit 0 and no word. Green.

## 21. `compare --pair` could not name a template with an `=` in it

- **Where:** runner/aeiou/src/compare.rs (cut_pair), bin/aeiou_trace.rs
- **Found by:** Review, second pass: the structure half of compare
- **Defect:** A=B was cut at its first =, so a template under a partition's directory
  (year=2020/) could not be paired.
- **Fix:** Cut where A has the left and B the right.
- **Evidence:** Red: A has no template `year`. Green.

## 22. The B200 kit never sampled LMCache's metrics, and said nothing

- **Where:** kit/b200.sh (stack, start, check, listening), kit/b200_load.py (sample_metrics,
  run), kit/B200.md
- **Found by:** Review: the kit's own server command run with the installed LMCache 0.5.5
- **Defect:** `lmcache server` serves its metrics on its HTTP server alone; the kit asked the
  port of --prometheus-port, where nothing listens, and dropped the reason. Every floor would
  have come back without them. The HTTP server also took port 8080 on every address.
- **Fix:** PROM is now the HTTP server's port, on 127.0.0.1. A failed sample leaves its reason,
  a last sample is taken at the end, the summary counts each server's samples, and a server
  never sampled fails the run. The check refuses a port that something else listens on while a
  phase that needs it is to come.
- **Evidence:** Before: the new tests fail (no lmcache_mp_ line; the check passes on a taken
  port). After: they pass, and the kit's floor against the installed `lmcache server` 0.5.5
  takes 11 samples of it, and 12 of the stand-in vLLM.

## 23. A reply the engine broke off after its first token was counted as a whole one

- **Where:** kit/b200_load.py (stream, told)
- **Found by:** Review: a stand-in engine ending replies as vLLM's code does
- **Defect:** VLLM answers 200 and ends a failed reply with an `error` event and [DONE]; a
  closed connection just stops. After the first token neither was noticed: errors 0, the floor
  done.
- **Fix:** Both are errors with the engine's own message; the time to first token is kept; the
  event is no token of a decode.
- **Evidence:** The event's bytes come from the installed vLLM 0.30.0's own function. Before: 3
  tests fail (no error at all, or `no token streamed`). After: 3 pass.

## 24. Behind an HTTP proxy the B200 load sampled no metrics of the node's own servers

- **Where:** kit/b200_load.py (sample_metrics)
- **Found by:** Review: http_proxy set
- **Defect:** Urllib follows http_proxy even for 127.0.0.1; the requests themselves and
  b200.sh's probe go direct.
- **Fix:** The sampling goes direct too.
- **Evidence:** Before: the test finds 0 samples with http_proxy at a dead port. After: 1 of 1.

## 25. The B200 compute phase was done though no request of a length or a batch had worked

- **Where:** kit/b200_load.py (compute, sweep)
- **Found by:** Reviewer sibtools (F9) and this review: an engine failing one prompt length
- **Defect:** A failed prefill was left out of the fit, and a decode batch whose requests failed
  gave a null, both with exit 0, so `all` never tried again.
- **Fix:** Every failure is said. One at every try of a length, a context, or a batch fails the
  phase and is named in `failed`. A batch that answered but never streamed whole stays a result
  with its reason.
- **Evidence:** Before: exit 0 in both new tests. After: exit 1, the length and the batch named;
  one try failed of two still gives exit 0 and a line.

## 26. The B200 compute fit took a context for held that the engine had not held

- **Where:** kit/b200_load.py (sweep, compute)
- **Found by:** Review: an engine of known constants that keeps no prefix
- **Defect:** The prefill after a context was fitted at the tokens the client had sent before,
  though vLLM's answer says how many it found cached.
- **Fix:** The fit takes the engine's count, and a context held for less than nine tenths is
  said.
- **Evidence:** Before: a true 30 ms constant came out as 165 ms with exit 0. After: the three
  constants are right within 0.1 %, held or not.

## 27. b200.sh check passed settings of the wrong kind and lists without quotes

- **Where:** kit/b200.sh (kinds, checks, the reading of b200.env), kit/B200.md
- **Found by:** Review: a sweep of every setting with wrong values
- **Defect:** READY_S=60m made the wait for an engine endless, BUDGET_H=abc was no budget,
  G3_GB=7TB broke LMCache's JSON after an hour, SUITE=no ran the suite, and `HOSTS=n1 n2` in
  b200.env lost HOSTS: the check passed each.
- **Fix:** One reader of kinds, used by the check, each phase, and the plan, refuses each by its
  name; so is a line of the file that the shell takes for a command. A name that is no setting,
  and G3 and G4 on one file system, are warned of. B200.md shows the quotes.
- **Evidence:** Before: the check passes for the 16 values and 3 lines tried. After: 19 refusals
  by name, and the kinds that are right are taken.

## 28. b200.sh counted BUDGET_H from the first `all` ever typed, refused or not

- **Where:** kit/b200.sh (clock, hours_used, all, one), kit/B200.md
- **Found by:** Review: `all` refused by its checks, run again the next day
- **Defect:** OUT/started was written before the checks and never again, so a later `all`
  skipped every phase.
- **Fix:** The hours count from the `all`, or the phase run by name, at work, once its checks
  have passed. BUDGET_FROM=first keeps the count from the first `all`. B200.md says which.
- **Evidence:** Before: the test finds OUT/started after a refused `all`. After: with a start 13
  h old and BUDGET_H=12, every phase runs; with BUDGET_FROM=first it is skipped.

## 29. b200.sh refused the phases still to come for G4's room, its phase done

- **Where:** kit/b200.sh (check)
- **Found by:** Review: G4 filled after floor-g4 was done
- **Defect:** The check asked floor-g4's room whatever was done.
- **Fix:** G3's room is asked while a floor is to come, and G4's while floor-g4 is.
- **Evidence:** Before: `all` ends 1, `floor-g4-1 needs 6374`. After: floor-2 runs, exit 0; G3's
  own lack is still refused.

## 30. The B200 suite was done though its report across nodes was not in the results

- **Where:** kit/b200.sh (ph_suite)
- **Found by:** This review and reviewer sibtools, by reading
- **Defect:** A failed copy from RESULTS_SHARED was passed over.
- **Fix:** It fails the phase and says where the report is; so does a run that left no report.
- **Evidence:** Before: exit 0 with `cp` failing. After: exit 1 with the place named; a good
  copy is still done.

## 31. b200.sh all ended with 0 when the results were never packed

- **Where:** kit/b200.sh (phase, outcome), kit/B200.md
- **Found by:** Review: a tar that fails
- **Defect:** The status of pack_results was unused.
- **Fix:** The last packing's status counts in the exit status: 1.
- **Evidence:** Before: exit 0. After: exit 1, and 0 again once a later packing works.

## 32. b200.sh packed an earlier try's corpus into the small results after each phase

- **Where:** kit/b200.sh (pack_results)
- **Found by:** Review: the tarball's list after a failed corpus phase
- **Defect:** The pattern corpus/*.jsonl missed try-1-corpus/, some gigabytes compressed after
  every phase, and took every run.jsonl out of an OUT whose own name ends in `corpus`.
- **Fix:** traces.jsonl and trace.jsonl are left out by their names.
- **Evidence:** Before: the tarball holds try-1-corpus/traces.jsonl. After: the three run.jsonl
  and neither of the two.

## 33. An engine whose process id could not be written ran on, and the phase was done

- **Where:** kit/b200.sh (stack, unnoted, end_all, start, work, begin, lacks)
- **Found by:** Review: a full OUT, in a small tmpfs
- **Defect:** With no .pid file nothing stopped the engine, `stop` did not find it, and later
  phases met its port taken.
- **Fix:** What cannot be noted is ended with all under it, and the phase fails; corpus,
  compute, and the suite ask for room on OUT (5, 1, and 1 GB) as the floors do.
- **Evidence:** Before: floor-1 is done without stack.pid, and fails 26 s later with no such
  reason without vllm.pid or server.pid. After: FAILED at once with the reason, nothing left,
  for each of the 3.

## 34. b200.sh stop ended nothing in silence, and as another user waited for ever

- **Where:** kit/b200.sh (stop), kit/B200.md
- **Found by:** Review: `stop` typed in another directory; the other user by reading
- **Defect:** It looked at another OUT and ended with 0 while `all` ran on; without root its
  kill failed and its wait had no end.
- **Fix:** It asks for root, and says which OUT it looked at when nothing is at work there.
- **Evidence:** Before: exit 0 and no word. After: the message; exit 1 for a user who is not
  root (a stand-in `id`).

## 35. B200.md and the check gave commands that do not work as they are typed

- **Where:** kit/B200.md, kit/b200.sh (checks)
- **Found by:** Review: B200.md typed literally
- **Defect:** The short try had neither sudo nor the script's path; the check's advice lost the
  environment's PATH; `huggingface-cli` says that it no longer works; and the model was called
  gated, which is its owner's to change.
- **Fix:** Whole commands in each place, `hf download`, and the page says what the check asks
  Hugging Face and what to do when it is refused.
- **Evidence:** A test runs the check's advice through a sudo that replaces PATH, and reads
  every command of the page. Before: it fails. After: passes. huggingface_hub 1.33.0's own
  message seen. No request was made.

## 36. Ctrl-\ ended b200.sh all alone, and its engine kept the GPUs

- **Where:** kit/b200.sh (begin, stack)
- **Found by:** Reviewer sibtools, by reading
- **Defect:** QUIT was in no trap.
- **Fix:** Handled as TERM, INT, and HUP are.
- **Evidence:** Before: the shell dies of signal 3 and the engine runs on. After: exit 143 and
  nothing left. HUP to the whole group passes with and without.

## 37. One command that never ended held b200.sh for ever

- **Where:** kit/b200.sh (bound, is_dir, and every command that waits on a file system, a
  driver, or a tool), kit/B200.md
- **Found by:** Fixing pass: every external command looked at for an end
- **Defect:** Only a mute engine had a limit. An nvidia-smi of a wedged driver, a df or test -d
  of a shared file system that no longer answers, a datagen, or a tar had none.
- **Fix:** Each is given a time, is ended past it with all it started, and is named; the packing
  for as long as it writes; STEP_S (6 h, a new setting) for a phase's long commands. A dead G4
  costs floor-g4 and not the floors on G3 after it.
- **Evidence:** Before: a hung nvidia-smi still held the check after 40 s. After: ended and
  named at a limit of 3 s in 4 s. Tests: 4 commands that hang, G4 gone in the middle of `all`, a
  slow packing that is waited for. This commit also mends the short try's test, which 6d26cf5a
  had broken.

## 38. A B200 phase without vLLM's KV cache size was done like any other

- **Where:** kit/b200.sh (ph_compute, ph_floor, left_out), kit/B200.md
- **Found by:** Fixing pass: what a done phase may be without
- **Defect:** G1's real size is what the runs are to settle; when vLLM's log did not give it,
  only the phase's own log said so.
- **Fix:** The phase stays done, since vllm.log is kept, and `status` and the exit status (3)
  say what it is without.
- **Evidence:** Before: exit 0. After: exit 3 and `done, but:` in the status. vLLM 0.30.0's log
  line is read in its source: the pattern matches it.

## 39. aeiou-params safetensors refused an uneven --tp for a reason no longer true.

- **Where:** builder/aeiou/params.py safetensors_table; man/aeiou-params.1.md
- **Found by:** Reading the refusal against the abstract as RC3 119 left it.
- **Defect:** The message and the manual page said the last bytes of such a tensor are ones no
  rank would read; since RC3 119 the abstract's ranks read all of it between them.
- **Fix:** The refusal stands, for its true reason: an engine gives every rank an equal part, so
  it does not serve the model at that degree.
- **Evidence:** test_safetensors_refuses_a_tensor_the_tp_degree_does_not_divide failed on the
  old message and passes; test_params.py and test_man.py 99 passed.

## 40. diskann-build's README did not state how its lseeks a row are counted.

- **Where:** workloads/vector-search/diskann-build/README.md, Limits
- **Found by:** The lseeks of a pass counted from dry runs against twice the rows of the last
  block.
- **Defect:** The position queries are issued by the stream's fill, ceil(stream / row) rows
  each: 165,024 a pass for 164,992 in the case, 480 for 316 at 1,536 dimensions.
- **Fix:** Stated as a limit with its numbers; the abstract and its plan are unchanged.
- **Evidence:** The counts are of dry runs of the committed abstract; documentation only.

## 41. A read of more than planned was called a short read.

- **Where:** runner/aeiou/src/run.rs settle
- **Found by:** A checkpoint loaded with other parameters than it was saved with; also
  backends.md B5.
- **Defect:** "a short read, 99 of 98 bytes: the file ends there", of a file that goes on past
  the plan's end, blaming a dataset for a namespace's file.
- **Fix:** A read that gives more than planned says how many bytes were planned and that the
  file goes on past the plan's end. The place is shared by every backend and by a trace's
  replay.
- **Evidence:** faults::a_failed_call_is_told_as_it_is failed on the unfixed binary with "a
  short read, 99 of 50 bytes" and passes; area tests 148 of 148.

## 42. An array's sizes above its slot were cut to it with no word.

- **Where:** runner/aeiou/src/eval.rs DsMeta::cut_to_slot, main.rs, datagen.rs
- **Found by:** A faiss index of 300,000-byte lists planned at 262,144 bytes a list.
- **Defect:** The contract clamps an array's sizes to its slot, and no command said that the
  values in effect pass it.
- **Fix:** A dry run, a datagen, and a run warn when a size in effect can pass the slot. Not
  refused, since the clamp is the contract's.
- **Evidence:** report::an_array_whose_sizes_pass_its_slot_is_told (eleven sizes, three
  commands) failed on the unfixed binary and passes; no vector-search case, the only ones with
  arrays, warns; area tests 148 of 148.

## 43. A tier's directory whose removal hung was tried twice more, two hours each

- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh (bound, drop)
- **Found by:** Review of 56f1b17d's diff, this round's own fix, by the main session
- **Defect:** `bound` ended a hung `rm` and returned 124 without setting the status `drop`
  reads, so the status of the command before it was read, the hang was taken for an ordinary
  failure, and the removal was tried three times, each for its two hours.
- **Fix:** `bound` sets the status it returns.
- **Evidence:** test_a_directory_that_cannot_be_emptied_is_waited_for_once: before, three
  removals of one directory ended for hanging (9.3 s at a limit of 2 s); after, one (2.2 s). The
  kit's tests pass.

## 44. A write of no bytes was planned to move a file's end and the position

- **Where:** runner/aeiou/src/vm.rs, state.rs, trace.rs; runner/REFERENCE.md
- **Found by:** A search for siblings of the bugs in the three earlier logs (RC4 19 and 25);
  generated programs run against their dry run
- **Defect:** A write of length 0 past the end made the planned size longer, and on an APPEND
  open took the position to the end. Linux does neither, so later reads were planned to return
  what no read did and the run failed.
- **Fix:** Only a write that has bytes changes a size or a position, in the planner, a state's
  sizes, and a trace's extents.
- **Evidence:** run::a_write_of_no_bytes_leaves_the_size_and_the_position failed before (a short
  read, 0 of 4096 bytes) and passes under every backend. aeiou-catalog's check finds the shapes
  of dcp-save, diskann-build, and the IO500 class unmoved; lmcache-shared-fs was not checked
  (stopped for memory).

## 45. A write with an offset on an APPEND open was planned at its offset

- **Where:** runner/aeiou/src/vm.rs, writers.rs; runner/REFERENCE.md; schema/README.md;
  man/aeiou-abstract.7.md
- **Found by:** A search for siblings of the bugs in the three earlier logs (RC3 104); generated
  programs
- **Defect:** Linux's pwrite on an O_APPEND descriptor writes at the end of the file whatever
  the offset. Both checkers and the dry run passed the plan at the offset, the file came out
  larger, and a read after it failed.
- **Fix:** It is planned at the end, under every backend, and the position stays. No committed
  abstract opens with APPEND.
- **Evidence:** run::a_positioned_write_on_an_append_open_goes_to_the_end and the writers test
  failed before and pass after. A traced pwrite on an O_APPEND file replays at the end under
  four backends.

## 46. --require-cold passed a replay whose files were all in the page cache

- **Where:** runner/aeiou/src/cold.rs, trace.rs, main.rs; man/aeiou.1.md; runner/REFERENCE.md
- **Found by:** A search for siblings of the bugs in the three earlier logs (RC4 10)
- **Defect:** Only datasets and namespaces were sampled. A run of a trace alone sampled nothing,
  exited 0, and told the user to give the flag they had given.
- **Fix:** The files a trace reads and did not make are sampled too, and a run that reads
  nothing made before it says so.
- **Evidence:** trace::require_cold_samples_the_files_a_trace_reads failed before (exit 0) and
  passes.

## 47. --s3 async loops held far more than --buffer-mib of read buffers

- **Where:** runner/aeiou/src/uring.rs, run.rs; runner/REFERENCE.md
- **Found by:** A search for siblings of the bugs in the three earlier logs (RC2 137)
- **Defect:** A large read took the longest-free small buffer and grew it, uncounted, so in time
  every buffer was as large as the largest read.
- **Fix:** The POSIX loops' pool, which picks by size and keeps to its target, serves both.
- **Evidence:** object::small_reads_before_large_ones_leave_the_async_buffers_at_their_target:
  426 MiB resident before, under its bound of 250 MiB after, on MinIO.

## 48. The limits check added a loader's workers at each iteration of its loop

- **Where:** runner/aeiou/src/limits.rs; runner/REFERENCE.md
- **Found by:** While fixing the entry after this one
- **Defect:** A loader declared again replaces the last one, whose workers have ended, but 50
  epochs of 3 workers were counted as 150 threads and files, so a run that fits could be
  refused.
- **Fix:** Workers are counted by the loader's name.
- **Evidence:** limits::a_loader_in_a_loop_is_counted_once: 300 files and 302 contexts before, 6
  and 8 after.

## 49. The limits check counted no buffer of a thread but a timeline lane's

- **Where:** runner/aeiou/src/limits.rs, run.rs, main.rs; man/aeiou.1.md; runner/REFERENCE.md
- **Found by:** A search for siblings of the bugs in the three earlier logs (RC2 145, RC4 87)
- **Defect:** A parallel of 400 threads took 6.29 GiB of buffers and no line said so; with
  --buffer-mib 64 it needed 50 GiB, had 26, and began.
- **Fix:** The rings each thread holds at once are added up as the run takes them and held
  against the memory available, under the refusal and --ignore-limits the lanes have; a new line
  states them. Up to 16 more instances are looked at before the first one's need refuses a run.
- **Evidence:** The same run now says 6.25 GiB and is measured at 6.29; at 64 MiB it is refused.
  limits::the_threads_buffers_are_estimated_as_they_are_held tests the byte either side of the
  limit.

## 50. The JSON report's warnings lacked three of the text's

- **Where:** runner/aeiou/src/run.rs, report.rs, cold.rs, lib.rs, main.rs; runner/REFERENCE.md
- **Found by:** A search for siblings of the bugs in the three earlier logs (RC4 15 and 67)
- **Defect:** Pages found in the page cache, a trace's errors that did not recur, and a workload
  left nothing to do were warned of in the text, and the report a tool reads had an empty list.
- **Fix:** One function gives both.
- **Evidence:** The tests in trace.rs and report.rs failed before (an empty list) and pass;
  cold.rs has a new one.

## 51. The event loops' first buffers were faulted in inside a phase's time

- **Where:** runner/aeiou/src/uring.rs, aio.rs, run.rs; runner/REFERENCE.md
- **Found by:** A search for siblings of the bugs in the three earlier logs (RC4 3)
- **Defect:** Under io_uring, libaio, and --s3 async the first ops each took and touched a new
  buffer inside the first phase's wall time and the elapsed time, where a thread backend's are
  ready before.
- **Fix:** Each loop fills its pool, no further than --buffer-mib, with the sizes its instances'
  first ops have, and the run's time begins once every loop has. A timeline's ops are not looked
  at.
- **Evidence:** 64 cached reads, median of 9, before and after: io_uring 3.36 and 0.53 ms at 8
  MiB, 9.01 and 1.34 at 256; libaio 4.69 and 0.45, 6.21 and 1.30; sync, the control, 1.07 and
  1.26. uring::a_loop_takes_its_buffers_before_its_time_begins failed with its fix taken out and
  passes..

## 52. A fallocate's mode was read by three rules for a file's size

- **Where:** runner/aeiou/src/vm.rs, state.rs, trace.rs
- **Found by:** A search for siblings of the bugs in the three earlier logs (RC2 and RC3, sizes)
- **Defect:** A state's sizes ignored every mode but 0, and a trace took a range reserved with
  KEEP_SIZE as bytes that are there, so a file too short for it passed the check before the
  gate.
- **Fix:** The planner's rule serves the state, and a KEEP_SIZE range makes nothing in a trace.
- **Evidence:** trace::a_fallocate_that_keeps_the_size_makes_nothing_there_to_read and a test in
  state.rs failed before and pass.

## 53. fact.dataset_bytes was negative for a corpus past 2^63-1 bytes

- **Where:** runner/aeiou/src/case.rs, run.rs
- **Found by:** A search for siblings of the bugs in the three earlier logs (RC4 89)
- **Defect:** The sum wrapped, so a constraint that a corpus be large enough refused the
  largest.
- **Fix:** It stops at the most an integer holds.
- **Evidence:** case::a_corpus_past_8_eib_is_not_a_negative_one failed with its fix taken out
  and passes..

## 54. io_uring refused a worker thread did not name the limit on tasks

- **Where:** runner/aeiou/src/run.rs; runner/REFERENCE.md
- **Found by:** A test that failed once under coverage while other processes took the user's
  thread slots
- **Defect:** The kernel cancels a request it has no io-wq worker for, and the run ended with
  that op's ECANCELED alone.
- **Fix:** Aeiou cancels no request it still settles, so the error names the limits, as every
  other refused thread's does.
- **Evidence:** The cause shown by lowering a run's own RLIMIT_NPROC with prlimit during a
  compute: the next open ended ECANCELED with no reason before, and names the limits after.
  uring::a_request_cancelled_for_want_of_a_worker_names_the_limits failed with its fix taken out
  and passes..

## 55. A write larger than one call, of a namespace with content, aborted aeiou

- **Where:** runner/aeiou/src/vm.rs
- **Found by:** Every integer of small abstracts made extreme in turn (a search for siblings of
  RC4 90)
- **Defect:** The content's bytes were made as the write was planned, by a dry run too:
  mdtest-hard with an item of 1 TiB ended in `memory allocation of 1099511627776 bytes failed`
  and a core dump.
- **Fix:** No call moves so many bytes and such a write fails in any run, so it is refused with
  that reason before its bytes are made.
- **Evidence:** contract42::a_content_reads_the_written_object_s_fields has the case and passes;
  the abort was seen by hand with the binary before.

## 56. A number inside a distribution, 1 or 1.0, made two workload ids of one plan

- **Where:** runner/aeiou/src/payload.rs; schema/README.md
- **Found by:** A search for siblings of the bugs in the three earlier logs (RC4 16)
- **Defect:** Round 4 made an integer given for a float parameter that float, but not one inside
  a distribution: a hotset's weight of 1 and of 1.0 had one fingerprint and two workload ids.
- **Fix:** Sigma, s, fraction, and weight are written as floats, and weights as integers when
  all are: the forms every committed lock has, so no published id moves.
- **Evidence:** The two ids seen with the binary before.
  cases::a_distributions_numbers_are_one_however_they_are_written failed with its fix taken out
  and passes..

## 57. a command wrote its output over a file it was reading

- **Where:** runner/aeiou/src/main.rs dry_run; runner/aeiou/src/bin/aeiou_trace.rs metrics,
  digest, export; builder/aeiou/params.py, lock.py, cli.py
- **Found by:** Every output option of every tool was given one of the command's own inputs, by
  name and through a link.
- **Defect:** No output path was compared with the inputs or with the other outputs.
  `aeiou-trace export -o t t` left 3.6 KB of export where a 33 KB strace had been, `aeiou-params
  safetensors -o` replaced the model shard, `aeiou dry-run --metrics-json` the abstract, and two
  outputs of one name left one of the two, all with exit 0.
- **Fix:** One check for each language, `saved::apart` and `usage.apart`, before anything is
  opened: an output that is the same file as an input (by device and inode, so links count;
  standard input too) or as another output is refused, exit 2, both named. `aeiou-build`, which
  learns its outputs by running the script, fails that script with exit 1. `--results` makes a
  new directory and `capture -o` wants an empty one, so they need no check.
- **Evidence:** The four new tests fail before (input bytes replaced) and pass after:
  options::a_dry_run_writes_over_no_file_it_reads_and_no_output_of_its_own,
  trace_tool::no_output_replaces_a_file_the_command_reads,
  test_params::test_no_output_replaces_a_file_the_command_reads,
  test_lock::test_a_workload_is_not_written_over_the_script_that_authors_it.

## 58. a lock refused a lower layer's value the run does not use, and did not name the layer

- **Where:** runner/aeiou/src/main.rs case_option, run_checked
- **Found by:** A frozen lock was run with each identity option from the environment and from
  the config file.
- **Defect:** The lock was judged before the pass-over, so AEIOU_WRITE_COMPRESS=4 in a cluster's
  environment refused a locked pure reader that no value of it can change; and a refusal said
  `--time-scale 0.5` though nobody had typed it.
- **Fix:** The pass-over is decided first, in one loop, and the lock then judges what the run
  uses, its message ending with the layer the value came from.
- **Evidence:**
  cases::a_lock_judges_a_lower_layers_value_only_where_the_run_uses_it_and_names_the_layer fails
  before (refused by the lock) and passes after.

## 59. a coordinator's address and no --ranks was taken in silence

- **Where:** runner/aeiou/src/main.rs run and datagen; runner/aeiou/src/bin/aeiou_trace.rs
  capture
- **Found by:** Pairs of options: --coordinator without --ranks.
- **Defect:** Each host of a run started by hand did the whole workload alone, as rank 0 of 1,
  and called it good.
- **Fix:** --coordinator typed or from the environment with no --ranks in any layer is refused,
  exit 2; from a config file it is passed over with a warning, as RC3 110 and 111 have it.
  `--ranks 1` with an address stays legal: aeiou-launch gives both for one host.
- **Evidence:** options::a_coordinator_and_no_ranks_is_refused fails before (the run went on)
  and passes after; capture's refusal is in
  trace_tool::an_option_of_the_trace_tool_with_no_effect_says_so.

## 60. an option that changed nothing gave the run another workload id

- **Where:** runner/aeiou/src/main.rs run_checked (time_scale, rank_rotate)
- **Found by:** The workload id of runs with one fingerprint, each identity option given a value
  that has no effect.
- **Defect:** --time-scale on an abstract with no compute and no trace, and --rank-rotate K
  where K is 0 modulo the hosts (any K on one host), gave the same run another id, so equal
  results did not compare.
- **Fix:** The canonical value goes into the identity (1; K modulo the hosts) and a warning says
  so. A warning, not RC3 107's refusal, since the QUICKSTART and the kits give --time-scale 0 to
  any abstract. Defaults keep their ids and no committed lock holds either option, so no
  published number moves.
- **Evidence:** options::a_time_scale_of_no_compute_is_the_workload_at_1 and
  cases::a_rotation_that_rotates_nothing_is_the_same_workload fail before (another id) and pass
  after.

## 61. the tip for a value below zero did not work

- **Where:** runner/aeiou/src/usage.rs negative_values, used by both binaries
- **Found by:** --rank-rotate -1, a legal value, and then the tip followed to the letter.
- **Defect:** `--rank-rotate -1` was an unexpected argument, and the tip `-- -1` was refused
  too; the other numeric options gave the same tip in place of their range.
- **Fix:** Every option that takes a number takes one below zero, so a legal one works and an
  illegal one is refused by name and range.
- **Evidence:** options::a_value_below_zero_reaches_the_option_it_is_given_to fails before
  (unexpected argument '-1') and passes after.

## 62. rank 0 called good a run that another rank's expectation failed

- **Where:** runner/aeiou/src/main.rs, the verdict on --expect-fingerprint and --expect-demand
- **Found by:** Two ranks on localhost, the expectation given to rank 1 alone.
- **Defect:** Another rank's expectation was judged there after the verdict had gone out: rank 0
  exited 0 and rank 1 exited 1, where the manual says one verdict goes to every host.
- **Fix:** Rank 0 judges every host's expectation before the verdict and names the rank that
  gave it.
- **Evidence:** options::an_expectation_of_any_host_is_the_whole_runs fails before (rank 0 exits
  0) and passes after.

## 63. options that change nothing were taken without a word

- **Where:** runner/aeiou/src/main.rs, lower.rs, strace.rs, runner/aeiou/src/bin/aeiou_trace.rs
- **Found by:** Each option alone and in pairs on abstracts and traces where it can have no
  effect; --object-part-mib against a MinIO.
- **Defect:** Silent: dry-run --st-blksize with no such parameter, --instance-let of an unbound
  name, --steps past the end; datagen with nothing to make; AEIOU_WHERE beside `cases NAME`; a
  second --root that matches no call, which drops its part of the workload; capture
  --requests-buffer without the shim; digest --answered-by with nothing answered; run
  --object-part-mib of an abstract that uploads nothing.
- **Fix:** Refused where the option is the command's own mistake (--requests-buffer,
  --answered-by, --object-part-mib), a warning where kits and tests give it to any abstract,
  both through the options' one rule (RC3 111).
- **Evidence:** options::an_option_with_no_effect_says_so,
  trace_tool::an_option_of_the_trace_tool_with_no_effect_says_so and
  object::object_names_need_object_endpoints fail before and pass after.

## 64. a value typed that is the default was said to be the default's

- **Where:** runner/aeiou/src/main.rs datagen (replicas, dedupe, compress), dry_run (metrics)
- **Found by:** The printed option block compared with the command line.
- **Defect:** `datagen --replicas 1` showed [default], and beside --resume was taken where
  --replicas 2 is refused; `dry-run --metrics-json F --no-metrics` turned the metrics on.
- **Fix:** Whether an option was given is read from the option, not from its value; --no-metrics
  with --metrics-json is refused.
- **Evidence:** options::a_value_typed_is_the_command_lines_whatever_it_is fails before
  (default, not cli) and passes after.

## 65. a Python tool's full disk under its output was a traceback

- **Where:** builder/aeiou/usage.py tool, _Gone
- **Found by:** Every tool with stdout on /dev/full and with stdout closed.
- **Defect:** An OSError at the interpreter's exit: a traceback and exit 120; with stdout
  closed, an AttributeError.
- **Fix:** The output is flushed inside the tool's frame: one line naming the tool and the
  error, exit 1; a closed stream is /dev/null.
- **Evidence:** test_usage::test_output_a_full_disk_refuses_is_a_failure_said_in_one_line fails
  before (exit 120) and passes after.

## 66. messages of aeiou-trace digest did not name what was wrong

- **Where:** runner/aeiou/src/applications.rs, digest.rs, runner/aeiou/src/bin/aeiou_trace.rs
- **Found by:** Wrong values for --applications, --application and --root.
- **Defect:** --applications of a directory that holds no records said only `attributes.toml: No
  such file`; a dry run's own trace, whose root is empty, was refused under --root without
  saying to leave --root out; `--application @1` named no application.
- **Fix:** Each message names the option, the path, and the way out.
- **Evidence:** trace_tool::the_trace_tool_names_what_is_wrong_with_a_record_and_a_root fails
  before and passes after.

## 67. a record or abstract that is not UTF-8 or of the wrong shape was a traceback

- **Where:** builder/aeiou/emit.py, params.py, lock.py, catalog.py
- **Found by:** case.toml, rules, fragments, abstracts and the catalog's records each replaced
  by malformed ones (89 inputs); also reviewer sibtools, F7.
- **Defect:** aeiou-params lock, check, describe and aeiou-catalog ended in UnicodeDecodeError,
  AttributeError, TypeError or RecursionError, naming no file, and the catalog's check stopped
  at the first.
- **Fix:** One reader of a TOML or JSON record for all the Python tools, `emit.record`, whose
  refusal names the file and the reason in one line; the shapes below the top are checked where
  they are read.
- **Evidence:** Eight new tests of test_lock and test_catalog fail before (the tracebacks) and
  pass after; the 89 malformed inputs give no traceback.

## 68. aeiou-build and aeiou-catalog write ended in a traceback at a file they could not read or write

- **Where:** builder/aeiou/cli.py --check and _relock; builder/aeiou/catalog.py _main
- **Found by:** Broken and read-only targets given to the tools that write the workloads tree.
- **Defect:** `aeiou-build --check` over an .ast.json that is not JSON, the relock of a
  case.lock.json that is not text, and `aeiou-catalog write` with an unwritable CATALOG.md: each
  a traceback, the scripts and cases after it not looked at.
- **Fix:** The first two are that script's or case's FAIL line and the tool goes on; the third
  is one line naming the file, exit 1.
- **Evidence:** test_lock::test_a_build_names_the_committed_file_it_cannot_read and
  test_catalog::test_a_file_of_the_tree_it_cannot_write_is_named fail before (tracebacks) and
  pass after.

## 69. contest.py compared an IO500 that ran on other ranks than aeiou, and exited 0

- **Where:** workloads/benchmarks/io500/kit/contest.py (`launches`, `check_ranks`,
  `arm_counts`), QUICKSTART.md
- **Found by:** A stand-in IO500 whose result files say 1 task under `--ranks-per-host 2`: the
  report said 2 ranks and the exit was 0
- **Defect:** The ranks IO500's own files record were read and thrown away, so an mpirun of
  another MPI, which starts N separate runs of one rank, was scored against aeiou at N ranks
- **Fix:** A probe of the launcher before the first arm counts the ranks it starts; IO500's
  result.txt is read as it runs and the arm is stopped when it names another number; the files
  of every IO500 arm are checked before the next arm starts
- **Evidence:** 4 test cases failed before (exit 0, or the next arm started) and pass after; 22
  contest tests passed. A real mismatched MPI was not at hand: the ranks came from stand-ins

## 70. contest.py ran IO500's hours before aeiou's arm was refused for what stood there from the start

- **Where:** workloads/benchmarks/io500/kit/contest.py (`aeiou_needs`, `leftovers`)
- **Found by:** A contest after one whose aeiou arm had failed: both IO500 arms ran, then `aeiou
  run` refused the timestampfile left in DATADIR.results
- **Defect:** The checks before the first arm looked at the data directory alone
- **Fix:** Refused before the first arm: DATADIR.results not empty, a suite or an aeiou that is
  not there, hosts with unlike aeiou versions, a drop of caches that fails on a host, a
  coordinator port in use. Nothing the contest did not make is deleted
- **Evidence:** 3 tests failed before (the IO500 arm had started), pass after; 25 contest tests
  passed

## 71. contest.py put aeiou's timestamp file off the storage under test when the data directory is a mount point

- **Where:** workloads/benchmarks/io500/kit/contest.py (`aeiou_needs`)
- **Found by:** A tmpfs mounted on the data directory in a private mount namespace: both IO500
  arms ran, then aeiou refused at its gate
- **Defect:** DATADIR.results is DATADIR's neighbour, so beside a mount point it is on the
  parent's file system
- **Fix:** Refused before the first arm when the two are on unlike devices, saying to name a
  directory below the mount
- **Evidence:** The test failed before, passes after; 26 contest tests passed; the real mount is
  refused at once

## 72. contest.py lost every finished round when a later one failed

- **Where:** workloads/benchmarks/io500/kit/contest.py (`write_report`, `stands`)
- **Found by:** A stand-in IO500 that fails in round 2, and sibtools F6 (b): exit 1 and no
  contest.json, round 1's three arms complete on disk
- **Defect:** contest.json and contest.md were written once, after the last round; IO500 ending
  without result_summary.txt was a traceback
- **Fix:** Both files are written after each complete round, with the rounds done and asked for;
  a failure says which rounds stand; the missing summary and a lost host are named
- **Evidence:** 2 tests failed before (no contest.json), pass after; 28 contest tests passed

## 73. contest.py stopped by TERM, HUP, or Ctrl-C left its mpirun and its aeiou processes running

- **Where:** workloads/benchmarks/io500/kit/contest.py (`stop_on`, `start`, `end`)
- **Found by:** Each signal sent at each stage (IO500, aeiou, make) of a contest, and sibtools
  F6 (a)
- **Defect:** The contest ended and what it had started, on every host, went on loading the
  storage; Ctrl-C ended in a traceback
- **Fix:** Each program starts in a session of its own; a stop sends it TERM, KILL after 60 s,
  waits, names what is left on disk, and exits 128 + the signal; a signal ignored from the start
  (nohup) stays ignored
- **Evidence:** 11 test cases failed before (processes still running, or a traceback), pass
  after; 39 contest tests passed. With the real aeiou stopped mid-arm both ranks wrote reports
  `interrupted (SIGTERM)`, exit 143, nothing left running. Several real hosts over ssh were not
  at hand

## 74. The DiskANN build's and FAISS's params.py lost every call strace printed in two halves

- **Where:** workloads/vector-search/diskann-build/kit/params.py and
  workloads/vector-search/faiss-ivf-ondisk/kit/params.py (`whole`)
- **Found by:** The same 40 calls printed whole and with a third of them split: 81,920 bytes
  against 45,056, exit 0 both times
- **Defect:** `strace -f` prints a call another thread interrupts as `<unfinished ...>` and
  `<... resumed>`, and the patterns matched whole lines only
- **Fix:** The halves are joined by thread id before matching; two_servers.py joins them already
  and hops.py needs the first half alone
- **Evidence:** Tests failed before (`reads no shard graph`, no reads), pass after; 9 tests
  passed. The traces behind the committed parameters are not on this machine, so those could not
  be rechecked

## 75. heldout.py judge took one seed's row eight times for eight seeds

- **Where:** workloads/kvcache/lmcache-local-disk/kit/heldout.py (`judge`)
- **Found by:** By reading, then one row given eight times: the verdict was ok
- **Defect:** It counted rows, not seeds, and compared sides of unlike windows, or of unlike
  seeds where both hold the same sessions a seed
- **Fix:** Distinct seeds are counted, and a repeated seed, unlike windows, and unlike seeds of
  matched sides are refused with exit 2
- **Evidence:** The test failed before (did not raise), passes after

## 76. read_agentx.py stopped part way left a trace that trees.py fitted as the whole corpus

- **Where:** workloads/kvcache/lmcache-local-disk/kit/read_agentx.py (`convert`)
- **Found by:** A corpus whose fourth line is cut: exit 1, then `trees.py fit` on what was left:
  exit 0, 3 trees
- **Defect:** It wrote straight to the output's name
- **Fix:** It writes OUT.part and renames it at the end, and names the line that does not parse
- **Evidence:** The test failed before, passes after; 40 session-tree tests passed

## 77. read_delay.c delayed nothing under a root given with a slash at its end, and said nothing

- **Where:** workloads/kvcache/lmcache-local-disk/kit/read_delay.c (`under_a_root`)
- **Found by:** The same reads under a root with and without the slash: 0.00 s against 0.31 s
- **Defect:** The path was compared with the root's text, slash and all, and no log line was
  written when no file was delayed
- **Fix:** A root's trailing slashes are dropped, and the log line is written with 0 files too
- **Evidence:** The test failed before (0.0 s where 0.2 s was due), passes after

## 78. FAISS's params.py wrote NaN as the lists' popularity when the queries were few

- **Where:** workloads/vector-search/faiss-ivf-ondisk/kit/params.py (`params`)
- **Found by:** 20 queries over 256 lists: `s` NaN, exit 0
- **Defect:** The fit took the logarithm of lists never probed
- **Fix:** Refused, saying how many lists were probed and to give more queries, unless `--set
  list_pop=` gives the value
- **Evidence:** The test failed before, passes after; an existing test used 30 queries and so
  held the NaN: it now uses 400

## 79. agentx.py recorded the sessions asked for, not those it read, when --traces is past the corpus

- **Where:** workloads/kvcache/lmcache-local-disk/kit/agentx.py (`sessions_read`)
- **Found by:** 3 sessions with `--traces 50`: the fit said 50 sessions, 50 system prompts
- **Defect:** The option's number was written down unread
- **Fix:** The smaller of the two is written
- **Evidence:** The test failed before (100 == 2), passes after; 9 tests passed

## 80. agentx.py and gaps.py ended a small corpus in a division by zero

- **Where:** workloads/kvcache/lmcache-local-disk/kit/agentx.py and gaps.py
- **Found by:** Corpora of one to three sessions, of one label, and with no reply
- **Defect:** Ratios over an empty class, an empty held-out half, or a single label
- **Fix:** Empty classes are left out, and what cannot be fitted is refused by name
- **Evidence:** Tests failed before (ZeroDivisionError, ValueError), pass after; 27 tests passed

## 81. replay.py joined a ShareGPT conversation over a part the file does not hold

- **Where:** workloads/kvcache/lmcache-local-disk/kit/replay.py (`conversations`)
- **Found by:** Parts at messages 0 to 7 and 14 on gave one conversation of both
- **Defect:** A part was put at its place whether or not what comes before it was there
- **Fix:** A conversation with a part missing is left out
- **Evidence:** The test failed before, passes after. A new replay of a dataset with such holes
  sends other requests; no committed log was made again

## 82. cc_timing.py counted a second input typed before any reply as think time from the answer before the first

- **Where:** workloads/kvcache/lmcache-local-disk/kit/cc_timing.py (`measure`)
- **Found by:** An answer at 10 s and inputs at 30 s and 100 s: think times of 20 and 90 s
- **Defect:** The answer's time was kept after an input used it
- **Fix:** An input clears it
- **Evidence:** The test failed before ([20, 90, 5]), passes after ([20, 5]). No committed
  number is known to come from the difference

## 83. two_servers.py went on, and exited 0, when one of the two requests sent at once failed

- **Where:** workloads/kvcache/lmcache-local-disk/kit/two_servers.py (`both`)
- **Found by:** A stand-in for the second engine that refuses the connection
- **Defect:** The two are sent from threads, and an exception ends its thread alone, so the
  capture was a step short
- **Fix:** The scenario ends there, naming the request, the engine, and the error
- **Evidence:** The test failed before (the scenario went on), passes after; 4 tests passed

## 84. chat.py and replay.py --replay sent this server's own replies where the saved run had none

- **Where:** workloads/kvcache/lmcache-local-disk/kit/chat.py and replay.py
- **Found by:** Replies saved by a run of 2 turns replayed over 4
- **Defect:** A missing reply fell back to the present server's, so the requests were not the
  first run's byte for byte, with nothing said
- **Fix:** A missing reply is refused, naming its conversation and turn; chat.py checks before
  it sends anything
- **Evidence:** The test failed before (exit 0), passes after

## 85. replay.py ended in an IndexError when its requests used up the dataset's conversations

- **Where:** workloads/kvcache/lmcache-local-disk/kit/replay.py (`start`)
- **Found by:** 40 requests asked of nine conversations
- **Defect:** The next conversation was taken past the end of the list
- **Fix:** It says how many the dataset has and what to ask less of
- **Evidence:** The test failed before (IndexError), passes after; 130 kit tests passed

## 86. A Parquet projection planned reads pyarrow does not make

- **Where:** builder/aeiou/formats.py, Parquet.read_all
- **Found by:** A review of the round trip abstract to run to trace to digest to abstract: an
  abstract of parquet().read_all(columns=...) compared with the reads pyarrow makes of the file.
- **Defect:** Pyarrow reads ranges at most 8 KiB apart as one, within a row group and from one
  group to the next. The builder planned one range for each run of adjacent columns in every
  group: 10 or 20 reads where pyarrow makes 1.
- **Fix:** The ranges are worked out by pyarrow's rule from the framing, at the mean sample
  size, and pyarrow's two limits are checked against the installed library.
- **Evidence:** Ten projections held to the reads pyarrow itself makes: 7 failed before, all
  pass after; 17 further shapes compared by hand, all the same reads. test_formats.py passes.
  The one committed user reads every column, and its AST is unchanged.

## 87. The builder named arguments it does not have, and its reference's first example did not build

- **Where:** builder/aeiou/dists.py, builder.py; builder/REFERENCE.md section 1
- **Found by:** A review of the round trip abstract to run to trace to digest to abstract: the
  reference's example run as written, and the API misused.
- **Defect:** Table() asked for `else` and `from`, which are its `default` and `from_`. A
  namespace's size given as a distribution was refused by the schema after the script had ended,
  with no line. compute()'s documentation offered a draw that rule V45 always refuses. The first
  example of REFERENCE.md used four parameters it never declared and a name it never imported.
- **Fix:** The messages name the arguments, the size is refused where it is declared, the
  documentation is corrected, and a test now builds the example.
- **Evidence:** Three tests failed before and pass after; test_misuse.py and test_man.py pass
  (82); every committed script still builds to its AST.

## 88. aeiou-build --hermetic let an abstract take its numbers from the build host

- **Where:** builder/aeiou/hermetic.py
- **Found by:** Seventeen scripts, each reading one fact of the host into a parameter, built
  with --hermetic --twice.
- **Defect:** Only opens were judged. A count of the files in any directory, a file's size, the
  file system's blocks, the number of CPUs, the memory, and the host's name all built, and since
  both builds of --twice run on one host the abstract was recorded as built twice identical.
- **Fix:** A listing is judged by the path as an open is, so are os.stat, lstat, access,
  readlink, and statvfs, and the functions that describe the host are refused by name.
- **Evidence:** Fourteen parameters refused by new tests, all of which built before; a script
  may still list and measure its own directory; test_hermetic.py and test_man.py pass (77); all
  26 committed abstracts build hermetically, twice, to the same hashes.

## 89. A real capture of aeiou run was judged as another workload than its own plan

- **Where:** runner/aeiou/src/digest.rs, Survey (the runner's own lanes)
- **Found by:** A review of the round trip abstract to run to trace to digest to abstract: runs
  of the released binary captured under strace and compared with their dry run.
- **Defect:** The digest sets aside the lane of the runner's own thread, which it knew by a list
  of the calls that thread makes. A namespace's root is now opened without O_DIRECTORY to be
  flushed, --clean-namespaces empties directories, and the cold check opens dataset files, so
  the lane was kept as the workload's: 9 to 12 differences and `not accepted` for a run of its
  own plan.
- **Fix:** A lane with any call on a .aeiou name is the runner's whole: no workload's name is
  one (V13), and a run issues every op on threads that do nothing else.
- **Evidence:** A test captures the real binary under strace, plain and with --clean-namespaces,
  and compares its structure with its plan's; it and the older synthetic test failed before and
  pass after. Four captures made by hand, 9 to 12 differences before, are now `structure: same`
  with only the actors' lanes. `metrics` still counts the runner's calls, a decision of G28 that
  stands, so --judge still refuses a run of a few files.

## 90. Two passes over a few files were called a permutation where a draw makes them as often as one time in three

- **Where:** runner/aeiou/src/digest.rs, selection_of; new runner/aeiou/src/odds.rs
- **Found by:** A review of the round trip abstract to run to trace to digest to abstract:
  digests of simulated draws and permutations over 2 to 100 files.
- **Defect:** Greedy passes of equal length decided `consume`, whatever their number: draws with
  replacement over 2 to 4 files were called so in 12 to 36 % of traces, over 6 to 9 files in 5
  %. And even touches over a few files by many workers were called a draw.
- **Fix:** Decided only where a draw that touches those files makes such passes less than 5 % of
  the time (counted exactly for small sets), else undecided, with the number of passes that
  would settle it.
- **Evidence:** Two unit tests failed before and pass after. Draws called consume, before and
  after, by files and touches: 2/4 36 % to 0, 2/6 16 to 3.5 %, 3/6 7 to 1 %, 4/8 6 to 0.7 %, 6/9
  5 to 0.7 %. Real epochs over 100 and 1,000 files, in 1 and 4 lanes: every rate as before. One
  golden digest updated.

## 91. Scans in turn, and a scan from the end, were called a shuffle

- **Where:** runner/aeiou/src/digest.rs, order_verdict; odds.rs, p_shuffled
- **Found by:** A review of the round trip abstract to run to trace to digest to abstract:
  digests of known orders.
- **Defect:** An order was `permuted` when about half of its steps ascend. Two scans in turn, a
  zigzag, and an order from both ends have that too and were called a shuffle every time; and
  true shuffles of 9 to 11 files were called `other` in 22 to 26 % of traces.
- **Fix:** The ascents, the turns, and the commonest step are each compared with a shuffle's:
  `permuted` where a shuffle makes them 5 % of the time or more, or past 40 pairs, `other` below
  one in 10,000, undecided between.
- **Evidence:** The unit test failed before and passes after. Zigzags and scans in turn over 9
  to 40 files: called a shuffle 100 % before, never after; true shuffles: permuted 92 to 98 %,
  undecided otherwise, never other. Two golden digests updated.

## 92. A skew was decided from reads that cannot show one

- **Where:** runner/aeiou/src/digest.rs, Within and within_of; odds.rs
- **Found by:** A review of the round trip abstract to run to trace to digest to abstract:
  digests of simulated reads, even and skewed.
- **Defect:** Even reads of four offsets were `skewed` every time, since a tenth of four offsets
  is one of them and a uniform spread gives it 25 %, not 10 %. A hot tenth taking half of 100
  reads over 100,000 offsets was `uniform` every time, since no offset was met twice.
- **Fix:** The uniform share is that of the offsets there are, and each verdict is decided only
  where the other spread would show the like less than 5 % of the time.
- **Evidence:** The unit test failed before and passes after. Even reads of 4 offsets skewed 100
  % before, 0 after; a hot tenth over 100,000 offsets uniform 100 % before, 0 after; at 400
  reads over up to 1,000 offsets an even spread is still decided. Nine golden digests and one
  interview updated.

## 93. One file read twice with the same size decided that size is the file's

- **Where:** runner/aeiou/src/digest.rs, size_of; odds.rs, p_agree
- **Found by:** A review of the round trip abstract to run to trace to digest to abstract:
  digests of simulated sizes drawn at every open.
- **Defect:** One repeat that agreed made the size `per-path`: with two sizes drawn at every
  open that is wrong 50 % of the time, with eight sizes 15 %.
- **Fix:** Decided only where sizes drawn from those seen would agree at every repeat less than
  5 % of the time.
- **Evidence:** The unit test failed before and passes after. Wrong per-path over 400 traces,
  for 2 sizes and 1, 2, 4 repeats: 50, 20, 6 % before, 0 after; for 8 sizes 15 % before, at most
  1.5 % after. Four golden digests updated.

## 94. A key read and then written in one open was called traced

- **Where:** runner/aeiou/src/digest.rs, keyed_of
- **Found by:** Digests of made traces of keyed stores, one order of calls at a time.
- **Defect:** Reads and writes were put in order by their opens. An open that reads a key's old
  bytes and then writes it counted as a read after the write, so the digest said, decided, that
  every byte read was written in the trace; so did a read made while a writer was open and had
  not written.
- **Fix:** The reads and writes are put in order by when the bytes moved.
- **Evidence:** The unit test failed before (traced, write_then_read) and passes after
  (undecided, no_read_after_write). One golden digest, two keys read and then written in one
  open, updated.

## 95. A checkpoint's deletions were called unsafe where its saves were too near one another to tell apart

- **Where:** runner/aeiou/src/digest.rs, retention_of
- **Found by:** Digests of simulated checkpoints: ranks, files, saves kept, and the pause
  between saves varied.
- **Defect:** Saves a pause shorter than a save apart are read as one burst. Each file deleted
  after the next save was written was then deleted before any later burst, and the digest said
  `unsafe`, which contradicts a checkpoint, in every such trace.
- **Fix:** Undecided where other files of the deleted file's burst were opened after it closed
  and were closed before its deletion, with what would settle it.
- **Evidence:** The unit test failed before and passes after; the two simulated checkpoints with
  short pauses, unsafe in 12 of 12 seeds before, are undecided, and the six others are
  unchanged.

## 96. One accented key ended the digest's interview

- **Where:** runner/aeiou/src/interview.rs, Terminal::ask
- **Found by:** A review of the round trip abstract to run to trace to digest to abstract: the
  interview driven on a pseudo-terminal.
- **Defect:** A line that is not UTF-8 was read as the end of the input: the interview stopped
  with its questions unasked and wrote the answers so far.
- **Fix:** The line is said to be no text, and the question is asked again.
- **Evidence:** On a pseudo-terminal, a bad line and then 30: one answer kept and the interview
  over before; asked again and both answers kept after. A unit test holds it.

## 97. Version 1.20.0 was not covered by the record of 1.20

- **Where:** runner/aeiou/src/applications.rs
- **Found by:** A review of the round trip abstract to run to trace to digest to abstract: the
  interview's version question.
- **Defect:** Versions were compared number by number with 1.20 below 1.20.0, so a record that
  ends at 1.20 claimed 1.20.0, and one that begins at 3.0.0 did not claim 3.0.
- **Fix:** Trailing zeros count for nothing in the comparison.
- **Evidence:** The test failed before (no record for 3.0) and passes after.

## 98. An object log given the endpoint's URL as its root said only that nothing matched

- **Where:** runner/aeiou/src/objectlog.rs, check
- **Found by:** A run on MinIO captured and exported.
- **Defect:** The capture takes --endpoint s3://BUCKET and the other tools --root BUCKET; with
  --root s3://BUCKET they said `no request under --root` and not why.
- **Fix:** Refused with the form the root takes and the root to give.
- **Evidence:** The test's new lines failed before (`no request under --root s3://bkt`, nothing
  more) and pass after, for metrics and digest.

## 99. A read of a file made shorter under its mapping was a SIGBUS

- **Where:** runner/aeiou/src/backend.rs, Mmap::mapping
- **Found by:** Backends review, B2: a file collapsed, then read, under --posix mmap
- **Defect:** With the size not known (after a COLLAPSE_RANGE, or a write at the position after
  an ftruncate) a read inside the old mapping used it without asking the size, and touched pages
  past the end; since c3324dc5
- **Fix:** A size that is not known is asked before any mapping is used
- **Evidence:** backend::tests::mmap_asks_a_shortened_file_its_size: signal 7 before, passes
  after

## 100. --emit-trace failed on a file that its lanes and its opener each close

- **Where:** runner/aeiou/src/emit.rs, open_of
- **Found by:** Backends review, B4
- **Defect:** A lane's close of an inherited file ended the opener's open in the emission; the
  next op on it was refused with 'no open of it' and no trace was written
- **Fix:** Such a close is a close line of the opener's id, which stays open until its own close
- **Evidence:** emit::a_file_closed_by_each_lane_and_by_its_opener_is_emitted: 'close of `o0`
  with no open of it' before; after, the trace is written and its replay runs

## 101. The limits check took a trace's open files for the most in line order

- **Where:** runner/aeiou/src/trace.rs, index (peak_open)
- **Found by:** Backends review, B3: 300 lanes under ulimit -n 60 ended in EMFILE after the gate
  had passed them
- **Defect:** Lanes run beside one another at the storage's pace, so more files are open than in
  line order
- **Fix:** The estimate is each lane's most, summed; an id another lane lets go last counts to
  the end
- **Evidence:** limits::a_trace_s_open_files_are_every_lane_s_most: 1 for 8 before; one
  expectation in tests/trace.rs went from 2 to 3

## 102. A lane's file read back by its parent was planned empty where one lane wrote it

- **Where:** runner/aeiou/src/writers.rs, Writers::size; vm.rs, size_now; main.rs
- **Found by:** Backends review, B1; the third fault of this rule (RC4 25 and 122)
- **Defect:** A write under a parallel that one lane could issue (width 1, or a lane a condition
  chose) was taken for the reader's own, so the read was planned to return nothing and the run
  stopped there with exit 1
- **Fix:** The rule is written down at Writers::size and decided by the loops and lanes the
  write and the read share, the walk's own last truncation, and the barriers; a size the
  document does not settle is said by dry-run and by run before the gate
- **Evidence:** M4 with one lane and m5c: planned 0 bytes and exit 1 before, planned whole and
  exit 0 after. 40,000 drawn small documents against an interpreter of their files: no read
  planned wrong without a word. 618 tests of the area pass. 44 dry runs of the cases with an
  as_written namespace: no fingerprint moved, no warning

## 103. aeiou-launch ended by a closed terminal left every rank running.

- **Where:** runner/aeiou-launch, its traps
- **Found by:** Review F1: signals sent to a launch over a stand-in ssh
- **Defect:** SIGHUP and SIGQUIT were not trapped, so the launcher died and its ranks, local and
  remote, ran on.
- **Fix:** HUP and QUIT end the ranks as TERM does, through ssh too.
- **Evidence:** New tests: 2 failed and 2 passed before, test_launch.py 19 passed after.

## 104. aeiou-launch's output was held open up to a minute after it ended.

- **Where:** runner/aeiou-launch, the process that holds the ranks' input open
- **Found by:** The test of the fix before, whose read of the launcher's output waited a minute
- **Defect:** A background `sleep 60` inherited stdout and stderr, so whatever read them waited
  for it.
- **Fix:** The holder gives up the launcher's output.
- **Evidence:** test_nothing_the_launcher_leaves_behind_holds_its_output failed before;
  test_launch.py 20 passed after, four times in 21 to 25 s.

## 105. the builder said an actor's default count is `gpus`; it is `replicas`.

- **Where:** builder/aeiou/builder.py (docstring), and a comment of runner/aeiou/tests/trace.rs
- **Found by:** Review F11: the builder's words against the runner's rule V2
- **Defect:** The words kept the default from before contract 0.32.
- **Fix:** The words say `replicas`.
- **Evidence:** Words only; no test. The code already did so.

## 106. check.py passed a `repeat` word the runner refuses.

- **Where:** schema/check.py; cases in runner/aeiou/tests/refusals.json
- **Found by:** Review F13: documents changed at random, judged by both checkers
- **Defect:** A `repeat` that is a string other than the known word passed the Python checker
  and was refused by the runner.
- **Fix:** check.py refuses it; three shared refusal cases hold both to it.
- **Evidence:** The shared-refusals test failed before; test_builder.py and test_checkers.py 280
  passed after; every committed abstract still passes; the runner refuses all three (area run
  636 passed, 0 failed; capture_ebpf 24 passed).

## 107. aeiou-trace capture wrote a secret under a short name into its record.

- **Where:** capture.rs, SECRET_LAST
- **Found by:** Review F4: the names of common secrets put through the redaction
- **Defect:** `--pass X`, `DB_PASS`, `PASSPHRASE`, `SIG`, `HMAC`, `BEARER` and the like were not
  taken for secrets, so the record of a capture held them.
- **Fix:** A name whose last word is one of them is redacted; `PWD` alone is the directory. The
  man page lists them.
- **Evidence:** a_secret_under_a_short_name_is_redacted failed before for that reason, passes
  after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 108. one process whose name is not UTF-8 hid every process from the checks.

- **Where:** counters.rs proc_text, and its callers in capture, cold, ebpf, limits, results, run
- **Found by:** Review F5: a process renamed to bytes that are not UTF-8
- **Defect:** One /proc file holding a process name that is not UTF-8 failed to be read as text,
  and the error was taken for nothing there: the checks saw no process at all.
- **Fix:** These reads replace what is not UTF-8.
- **Evidence:** a_process_whose_name_is_not_utf8_is_seen failed before for that reason, passes
  after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 109. an io_uring open that reused a closing descriptor lost its name.

- **Where:** ebpf_text.rs, Text::takes
- **Found by:** The backends reviewer (B6), handed over; reproduced with the records in that
  order
- **Defect:** io_uring can close a descriptor and open a file at the same number in one
  submission. Where the open's completion was recorded first, the close's then took the new
  file's name away and its I/O was under no root.
- **Fix:** A close in flight is of the file before; the number given again clears it.
- **Evidence:** a_descriptor_reopened_before_its_closes_completion_keeps_its_new_name failed
  before for that reason, passes after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 110. eBPF: a file opened through /proc/self/fd or /dev/fd was under no root.

- **Where:** ebpf_text.rs, behind_proc
- **Found by:** Strace and eBPF captures of one program making every call both readers know,
  compared with each other and with the kernel's answers
- **Defect:** A file opened through /proc/self/fd/N, /dev/fd/N, or /proc/self/cwd was named
  /proc/PID/fd/N, under no root, and its reads were lost from the metrics.
- **Fix:** The name is resolved by the descriptor table, as strace -yy prints it.
- **Evidence:** a_file_opened_through_proc_self_fd_has_its_own_name failed before for that
  reason, passes after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 111. eBPF: an openat2 with RESOLVE_IN_ROOT was named as the host's file.

- **Where:** ebpf_text.rs, in_root
- **Found by:** Strace and eBPF captures of one program making every call both readers know,
  compared with each other and with the kernel's answers
- **Defect:** An openat2 with RESOLVE_IN_ROOT of an absolute path was named as the host's file,
  under no root.
- **Fix:** Its `/`, and a `..` past it, are the directory it is opened from.
- **Evidence:** an_openat2_in_a_root_of_its_own_is_of_a_file_there failed before for that
  reason, passes after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 112. eBPF: a renameat2's flags were printed as a number, so an exchange was read as a rename.

- **Where:** ebpf_text.rs, args
- **Found by:** Strace and eBPF captures of one program making every call both readers know,
  compared with each other and with the kernel's answers
- **Defect:** Renameat2's flags were printed as 0x2 or NULL, so an exchange was read as a rename
  and a plain renameat2 was not exported.
- **Fix:** They are printed by strace's names, as F_SETFL's are now.
- **Evidence:** a_renameat2_and_an_f_setfl_print_their_flags_by_name failed before for that
  reason, passes after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 113. relative paths were skipped until a chdir, though the trace names the directory.

- **Where:** strace.rs, call
- **Found by:** Strace and eBPF captures of one program making every call both readers know,
  compared with each other and with the kernel's answers
- **Defect:** Rename, unlink, mkdir, and stat by a relative path were skipped until a chdir,
  though the trace names the directory at AT_FDCWD.
- **Fix:** The working directory is taken from the first AT_FDCWD</dir> of a thread that has
  none known.
- **Evidence:** a_relative_path_is_in_the_directory_the_trace_has_named failed before for that
  reason, passes after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 114. the arrow of a connected socket ended its annotation.

- **Where:** strace.rs, split_args and ret_split
- **Found by:** Strace and eBPF captures of one program making every call both readers know,
  compared with each other and with the kernel's answers
- **Defect:** The arrow in `5<TCP:[a->b]>` ended the annotation and merged the arguments after
  it, so a sendfile or splice to a socket was not noted and moved no position.
- **Fix:** An annotation that is no path ends at a `>` that no `-` precedes.
- **Evidence:** a_socket_s_arrow_does_not_end_its_annotation failed before for that reason,
  passes after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 115. a statx of a descriptor with no path was not counted, and a memfd's name was taken for a file.

- **Where:** strace.rs, call and not_counted
- **Found by:** Strace and eBPF captures of one program making every call both readers know,
  compared with each other and with the kernel's answers
- **Defect:** `statx(fd, NULL, AT_EMPTY_PATH)`, taken since Linux 6.11, was not counted, and a
  memfd's name was taken for a file under the root.
- **Fix:** The first is an fstat, the second is no file.
- **Evidence:** a_statx_of_no_path_is_an_fstat_and_a_memfd_is_no_file failed before for that
  reason, passes after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 116. a NUL in a trace's path crashed digest.

- **Where:** trace.rs no_nul; export.rs, digest.rs, strace.rs
- **Found by:** Review F8, then every other way a path enters: rename targets, `creates`, the
  runner's loader, an strace's text
- **Defect:** The digest marks a template's fields with a NUL, so one in a path crashed it;
  metrics and the runner took the path.
- **Fix:** An exported file's path, rename target, or `creates` holding a NUL is refused with
  its line by every reader; in an strace's text the path ends there, as the kernel's does.
- **Evidence:** an_exported_path_with_a_nul_is_refused_with_its_line,
  a_path_outside_root_is_refused_at_load_and_nothing_outside_is_touched failed before for that
  reason, passes after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 117. a control character in a file's name was printed raw by the digest.

- **Where:** digest.rs render, interview.rs
- **Found by:** Looking for the siblings of the NUL: a path with a newline and an escape
- **Defect:** A newline in a file's name began a line of the digest's report and an escape
  reached the terminal.
- **Fix:** Both are printed escaped, in the report and the interview; the document holds the
  path as it is.
- **Evidence:** a_path_s_control_characters_are_escaped_in_the_report failed before for that
  reason, passes after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 118. capture panicked where the kernel refused the thread that watches the clock.

- **Where:** capture.rs, waited
- **Found by:** Review F12: RLIMIT_NPROC of 0, as RC4 86's tests do
- **Defect:** Capture panicked where the kernel refused the thread that watches the clock.
- **Fix:** It says so and waits without the watch.
- **Evidence:** a_wait_goes_on_without_the_thread_the_kernel_refuses failed before for that
  reason, passes after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 119. a call left out of the counts was not noted in a trace without -y.

- **Where:** strace.rs, fds_of, may_name_a_path, names_a_root_fd
- **Found by:** One program traced with -yy, with -y, and with neither, its metrics compared
- **Defect:** In a trace without -y, copy_file_range, sendfile, fchmod, and the like were not
  noted, and a copy moved no position, so reads after it were exported at the offsets before it.
- **Fix:** Their descriptors are looked up by the opens the trace shows.
- **Evidence:** a_call_left_out_is_noted_without_annotations_too failed before for that reason,
  passes after (area run 636 passed, 0 failed; capture_ebpf 24 passed).

## 120. The capture library crashed an application that sends from a small stack

- **Where:** runner/capture-shim/src/lib.rs, runner/interpose/src/pool.rs (new), log.rs
  append_with
- **Found by:** Review: a client whose signal handler sends on an 8 KiB sigaltstack
- **Defect:** Sendmsg, writev, readv, and recvmsg gathered an iovec into 8 KiB of the caller's
  stack, and other calls kept 2 KiB of head there.
- **Fix:** A head is measured and written where it stays in the log; an iovec is gathered into
  one of 64 static buffers taken with an atomic. No allocation.
- **Evidence:** Red: a_handler_on_a_small_signal_stack_sends_and_receives with the unfixed
  library ends by a signal. Green with the fix. objdump: the largest frame of a hook of ours is
  344 bytes (see_vec had over 8 KiB, see 2200).

## 121. An uploaded object whose bytes look like a request was logged as one

- **Where:** capture-shim lib.rs (Carried, seen), interpose capture.rs (PLACED, Place),
  aeiou/src/requests.rs (Waiting)
- **Found by:** Review: a PUT of a file beginning "GET "
- **Defect:** Anything that began like a head was a head, and every later answer on the
  connection went to the wrong request.
- **Fix:** The library records where each head stood in the bytes of its connection; one inside
  a body still owed is none (heads_in_bodies).
- **Evidence:** Red, run against the unfixed aeiou-trace and library: 7 requests for 5, answers
  shifted by one. Green. MinIO audit log as second witness (curl, 56 requests): before, 3
  requests only in the library's log and 1 only in the audit; after, the two agree on every
  request and on both byte sums (200,400 read, 6,005,084 written), over HTTP; over TLS on every
  request.

## 122. Requests and answers that did not begin a call were lost with no word

- **Where:** the same three files
- **Found by:** Review: pipelined requests, a head in pieces
- **Defect:** A second head in one call, or one in pieces, was not seen, and later answers went
  to the wrong requests.
- **Fix:** Every head is followed by its message's length; what still cannot be seen is known by
  the bytes that went, counted (answers_not_seen, requests_not_seen) and said, and shifts no
  other answer.
- **Evidence:** Red, run against the unfixed aeiou-trace and library: 4 requests for 6, two
  answers crossed. Green, with unit tests of the pairing.

## 123. Under eBPF a path read at the return of a call was printed as an address

- **Where:** aeiou/src/ebpf_text.rs cut, taken, return_ahead
- **Found by:** Review: paths in a mapping not yet touched
- **Defect:** A record between entry and return cut the line with the address in it; mkdir,
  stat, rename, unlink were lost and the capture complete.
- **Fix:** The return's strings are taken from the file before the line is cut; a path read at
  neither, in a call that never returned too, is counted and the capture incomplete.
- **Evidence:** c/pg.c under eBPF (granted copy), before: mkdir(0x7e13..., metrics count open,
  write, close; after: mkdir("..."), and metrics count mkdir, rename, rmdir, stat, unlink too.
  Unit test of the cut by a thread, by a fault, and past the window (green; seen red only
  through the program above, not on the unfixed source).

## 124. Under eBPF touch, cp -p, and futimens made a capture incomplete

- **Where:** ebpf_text.rs Pending::not_copied
- **Found by:** Review: every capture with a touch in it
- **Defect:** A null path pointer counted as a path not copied.
- **Fix:** A null pointer names no path.
- **Evidence:** Touch and cp -p under eBPF, before: THE TRACE IS INCOMPLETE: 2 path(s) not
  copied; after: complete. Assertion in the converter's unit test.

## 125. Requests lost to a full request log were said only in one warning

- **Where:** requests.rs incomplete_because, objectlog.rs plan, compare.rs, strace.rs
- **Found by:** Review; reviewer sibtools F2, F3
- **Defect:** No verdict on the requests in capture.json, nothing in metrics, digest, export, or
  compare.
- **Fix:** requests.complete and incomplete_because in capture.json and the first line of
  requests.jsonl; notes.capture_incomplete in each document; compare warns.
- **Evidence:** Red, run against the unfixed aeiou-trace and library: complete null. Green.

## 126. A request log could never be converted after the capture

- **Where:** capture.rs convert_again, requests_failed; requests.rs converted; interpose log.rs
  read
- **Found by:** Review: kill -9 of a capture; a disk full at its end
- **Defect:** A failed conversion lost the record; --convert read only syscalls.bin.
- **Fix:** The failure is recorded; --convert converts requests.bin under either source, refuses
  a running capture; a log cut short is read as far as it goes and called incomplete.
- **Evidence:** Red, run against the unfixed aeiou-trace and library: "no syscalls.bin ... one
  under strace has nothing to convert". Green: a killed strace capture converted, its request
  there. Unit test of a log cut in its third record: 2 requests, complete false.

## 127. An incomplete capture set was read without a warning, and no document said a capture was incomplete

- **Where:** capset.rs Set.incomplete, bin/aeiou_trace.rs capture_incomplete, export.rs
- **Found by:** Review; the coordinator's addition
- **Defect:** A set with a rank missing or a node incomplete read as whole; a single capture's
  documents silent.
- **Fix:** Warned at each reading, notes.capture_incomplete in metrics, digest (its metrics
  too), and export header; compare repeats it.
- **Evidence:** Red, run against the unfixed aeiou-trace and library: (note, warning) = (false,
  true) for a single capture. Green over a capture and a set, whole and not. Every committed
  capture is complete: no committed file moves.

## 128. strace -yy made each new connection cost milliseconds

- **Where:** capture.rs strace_line, and every line documented
- **Found by:** Review: a client of a connection a request
- **Defect:** For a socket's address, which no reader uses, strace lists every TCP socket of the
  host at each new one.
- **Fix:** -y in the line. History: -yy was taken on 2026-10-01 for the path behind descriptors
  (DESIGN_REVIEW 3.42), which -y prints too; an SCM_RIGHTS descriptor is known by its path;
  fd_arg drops what -yy adds. The one capture of both compared line by line differs in socket
  and device descriptions alone.
- **Evidence:** 300 connections, before 5.39 ms each, after 1.68 (review, quiet: 19 against 3.3;
  87 against 4.5 with 20,000 idle sockets). The line's unit test; the readers' tests of -yy text
  stay and pass.

## 129. Requests sent through an HTTP proxy were under no bucket

- **Where:** aeiou/src/objectlog.rs library_request
- **Found by:** Review: curl -x
- **Defect:** The bucket of http://HOST/b/k was "http:".
- **Fix:** Scheme and host are left out of the target.
- **Evidence:** Curl -x, before: no request under --root b (1 request(s) read); after: 1 read of
  5000 bytes. Unit test.

## 130. A chunked body counted as 0 bytes with no word

- **Where:** objectlog.rs library_request, pass
- **Found by:** Review: chunked GET and PUT
- **Defect:** No Content-Length was 0 bytes, unsaid.
- **Fix:** Counted under sizes_unknown; a chunked range answer takes its length from
  Content-Range.
- **Evidence:** Chunked GET and PUT, before no note, after sizes_unknown 2. Unit test. The bytes
  themselves are still 0: nothing in the log holds them.

## 131. Two containers' processes of one pid took each other's answers

- **Where:** interpose log.rs number, capture.rs Stamp.process; shim process; requests.rs
- **Found by:** Review: two unshare -Urpf clients
- **Defect:** The library's getpid is the namespace's; one table for two processes, and a false
  warning that both were missed.
- **Fix:** A number for each process from the log's header, in the stamp's bits no id reaches
  (older logs read as before); programs matched by id and path, then path.
- **Evidence:** Before: 3 of 12 requests with no or another's answer, and "2 process(es) began
  without the library"; after: 12 of 12 right, no warning. Unit test.

## 132. A socket closed by fclose, close_range, or closefrom stayed a socket

- **Where:** capture-shim lib.rs closed
- **Found by:** Review (c/stdio.c)
- **Defect:** A file with the number next, written request-like bytes, was logged.
- **Fix:** The three are hooked.
- **Evidence:** The test's program, unfixed: GET /file logged after each; fixed: never.
  close_range with CLOEXEC still a socket.

## 133. A receive with MSG_TRUNC logged the last answer again

- **Where:** capture-shim lib.rs whole
- **Found by:** Review (c/trunc.c)
- **Defect:** The buffer, which the flag leaves alone, was read again.
- **Fix:** Only the bytes are counted.
- **Evidence:** Red with the unfixed library: 11 answers logged for each request. Green: one.

## 134. How the library can meet the application's own limits was not written

- **Where:** man/aeiou-trace.1.md, CAPTURE.md
- **Found by:** Review
- **Defect:** Ulimit -v, mlockall with ulimit -l, and a strict seccomp filter can fail the
  application under the capture.
- **Fix:** Documented, with what to do. No check added: what the application will set itself is
  not known before it starts.
- **Evidence:** Documentation; the man tests.

## 135. A command path that is not there made a directory of nothing

- **Where:** capture.rs find_program
- **Found by:** Fixing: output directories tried in every state
- **Defect:** Only a bare name was looked for first; ./no-such ran strace, said the trace was
  incomplete and to find a disk with room.
- **Fix:** A path that is not there or no executable file is refused before anything is made.
  Under eBPF such a command now exits 1, not 127.
- **Evidence:** Red, run against the unfixed aeiou-trace and library. Green.

## 136. A strace capture of a command that crashed was called incomplete

- **Where:** capture.rs strace_wrote_besides
- **Found by:** Fixing: signals tried at each stage
- **Defect:** Strace ends by its command's signal, and where cores are piped to a program its
  own core counted as messages of a trace it could not write.
- **Fix:** Not counted once the kernel says CoreDumping, nor at an end by a core's signal.
- **Evidence:** Before, 5 of 5 SIGSEGV: complete false, "strace wrote 61440 byte(s)"; red in the
  test; green. Shows only where core_pattern is a pipe, as here and under systemd-coredump or
  apport.

## 137. A capture's -o naming a file was said to be a directory not empty

- **Where:** capture.rs capture
- **Found by:** Fixing: the same trials
- **Defect:** -o trace.txt: "is not empty: a capture directory is new or empty".
- **Fix:** It says -o names a directory.
- **Evidence:** Red, run against the unfixed aeiou-trace and library ("is not empty: a capture
  directory is new or empty"). Green, the file untouched.

## 138. two datagens begun together on one state root both succeeded over files the other removed.

- **Where:** runner/aeiou/src/claim.rs (new); state.rs plan, settle, finish; object.rs put_new,
  put_over
- **Found by:** Reviewer lifecycle, L1: st_race2.py, two state datagens begun 0.1 s apart
- **Defect:** Nothing said whose a state root was. Both datagens exited 0 and the manifest said
  complete, 300 files, over 144 on disk.
- **Fix:** A claim file .aeiou-claim made by link() (O_EXCL without links, a conditional PUT on
  an object store), one owner for all hosts of a datagen, held from before the root is looked at
  to its end; a dead owner on the same host is taken over, another host's is given up by one
  command the refusal names.
- **Evidence:** Test of_two_datagens_of_one_state_one_is_refused: with the claim made to respect
  nobody it fails, passes with it. claim.rs one_of_many_wins (8 threads, 60 rounds) and
  a_dead_owner_is_told_where_it_can_be. st_race2.py after: the second exits 1, 300 of 300 files
  right.

## 139. of two runs begun together on one state, the refused one took back the other's dirty marker.

- **Where:** runner/aeiou/src/state.rs mark, Marked
- **Found by:** Reviewer lifecycle, L2: run_race2.py, two runs begun together on one state
- **Defect:** The run that was refused removed the dirty marker of the run that went on, so a
  changed state passed as clean (8 of 8 pairs).
- **Fix:** A run takes the root's claim before it writes there and reads the manifest and marker
  again under it.
- **Evidence:** Test of_two_runs_of_one_state_one_marks_it: fails with claims not respected,
  passes with them. run_race.py after: 8 pairs, one runs and one is refused in each.

## 140. a datagen reset a state while the run that had marked it was still at work.

- **Where:** runner/aeiou/src/state.rs Marked::still_held, at_work; main.rs run_connected
- **Found by:** Reviewer lifecycle, L3: run_race.py, a datagen during a run
- **Defect:** A datagen reset a state while the run that marked it was still at work; what the
  run changed afterwards stayed under a complete manifest.
- **Fix:** The run holds the claim to its end, so datagen refuses and names it. A run whose
  claim was taken over by hand is invalid and marks the root dirty again. No op is added between
  the gate and the last op.
- **Evidence:** Test a_state_is_not_reset_under_a_live_run fails on 0.10.1's binary (the datagen
  succeeds), passes now.

## 141. two runs begun together on one empty output namespace shared it, and both passed.

- **Where:** runner/aeiou/src/run.rs mark_namespaces, prepare_marked, Marks; main.rs
- **Found by:** Reviewer lifecycle, L4: run_race2.py, two runs begun together on one empty root
- **Defect:** Both found the root empty, wrote into it, and passed: one manifest over 601
  entries of two seeds. On S3 the same (3 of 3 begun together passed, 10 rounds of 10).
- **Fix:** The mark .aeiou-namespace.started is the run's claim, taken before the root is looked
  at; a second run is refused with --clean-namespaces or without, told whose the root is, and
  not told to give the flag. A store without conditional PUT is asked once and refuses by a
  look.
- **Evidence:** Tests a_root_a_run_is_at_work_on_is_no_other_run_s and
  object::a_prefix_in_use_is_refused fail on 0.10.1's binary, pass now. run_race2.py after: 6 of
  6 pairs, one passes. s3ns.py after: 10 of 10.

## 142. --clean-namespaces deleted the files of a live run above or below its root.

- **Where:** runner/aeiou/src/run.rs foreign_manifest, live_below, Marks::sign
- **Found by:** Reviewer lifecycle, L5, and its sibling found while fixing: a live run above or
  below the root
- **Defect:** --clean-namespaces took the files of a live run in a directory below its root, or
  in one that holds it, for leftovers and deleted them.
- **Fix:** A clean looks for claims below its root and above it and is refused where one is
  live.
- **Evidence:** Test a_clean_leaves_a_live_run_above_or_below_alone fails on 0.10.1's binary,
  passes now.

## 143. a --clean-namespaces killed halfway left the old manifest over what was left of the files.

- **Where:** runner/aeiou/src/run.rs prepare_marked, check_input_namespaces
- **Found by:** Reviewer lifecycle, L6: nsclean.py, SIGKILL during a clean of 20,000 files
- **Defect:** The old manifest stayed over what was left (6 of 8 tries); a reader passed the
  gate and died of a missing file.
- **Fix:** The manifests are deleted first, files and keys; a run refuses an input root that
  holds a mark (one lookup more a root, before the gate).
- **Evidence:** Test an_input_root_with_a_mark_is_not_whole fails on 0.10.1's binary, passes
  now. nsclean.py after: 8 of 8 kills leave no manifest, and the reader is refused.

## 144. a run stopped short of its plan wrote the manifest of a whole namespace.

- **Where:** runner/aeiou/src/main.rs, the verdict closure
- **Found by:** Reviewer lifecycle, L7: ceil.py, --lag-ceiling
- **Defect:** A run stopped short of its plan wrote the manifest of a whole namespace: 2 of 20
  objects there, and its reader died of ENOENT.
- **Fix:** A stopped run writes no manifest and says so; its mark stays, so a reader is refused
  and the next writer uses --clean-namespaces. REFERENCE has no use that reads a stopped run's
  objects.
- **Evidence:** Test the_lag_ceiling_stops_a_run_that_then_did_not_pass, extended, fails on
  0.10.1's binary, passes now.

## 145. a datagen killed at its start left an empty manifest that no command could go on from.

- **Where:** runner/aeiou/src/datagen.rs claim_root, still_claimed
- **Found by:** Reviewer lifecycle, L8: claim.py, SIGKILL at each system call; s3ns.py
- **Defect:** RC4's claim of an empty root was an empty .aeiou-dataset.json; a datagen killed
  there left a root no command could go on from. Datagens at one S3 prefix were not guarded: all
  succeeded.
- **Fix:** Datasets are claimed by claim.rs too, on S3 as in directories, for the whole datagen;
  another host's claim is taken over where the live check says its datagen is dead.
- **Evidence:** Tests a_datagen_killed_at_its_start_is_no_obstacle and
  object::of_datagens_begun_together_at_a_prefix_one_writes fail on 0.10.1's binary, pass now.
  s3ns.py: 8 of 8 rounds wrong before, none after.

## 146. a --resume was refused for space it did not need.

- **Where:** runner/aeiou/src/datagen.rs check_space, written_unnoted
- **Found by:** Reviewer lifecycle, L9: space.py, a tmpfs of 64 MiB
- **Defect:** A --resume counted what the killed datagen had written past its last note as still
  to come, and refused a corpus that fits (50 MiB to write, 20 free).
- **Fix:** Where it would not fit otherwise, the sizes on disk of the unfinished files up to the
  mark are taken off.
- **Evidence:** Test a_resume_counts_what_is_there_already: fails with the count made 0, passes
  with it. space.py after: 7.23 MiB to write, 21.22 free, exit 0.

## 147. a datagen that failed offered commands that would be refused.

- **Where:** runner/aeiou/src/datagen.rs goes_on, unfinished_corpus, the failure's message
- **Found by:** Reviewer lifecycle, L10: full.py, a tmpfs of 32 MiB
- **Defect:** A datagen that failed offered --settle where that is refused (an array, or no run
  handed out), and on a full disk commands that fail for want of room, with no word of it.
- **Fix:** --settle is named only where it has something to keep; on a full disk the message
  says that each command needs room for the manifest first.
- **Evidence:** Test a_command_that_would_be_refused_is_not_offered fails on 0.10.1's binary,
  passes now. coord::an_unfinished_corpus_points_at_resume_and_settle's fixture now records runs
  handed out.

## 148. A long dry run of short instances said 0 ops so far

- **Where:** runner/aeiou/src/dryrun.rs
- **Found by:** The entries of the earlier logs not yet searched for siblings (RC2 69); a dry
  run of 10^9 instances
- **Defect:** The progress line counted an instance's ops a thousand at a time and dropped the
  rest, so instances of fewer than 1024 were never in it.
- **Fix:** The rest is added as each instance ends.
- **Evidence:** dryrun::tests::short_instances_are_in_the_progress: `0 of 3000 ops` without the
  fix; passes.

## 149. Datagen refused to reset a state beside a dataset an earlier aeiou made

- **Where:** runner/aeiou/src/datagen.rs
- **Found by:** Siblings of RC2 65 and RC4 117
- **Defect:** A dataset already whole beside a state is kept, and was known by its id, so one
  whose manifest writes an equal number the other way (100 and 100.0) was `not empty`, though a
  run takes it since round 4.
- **Fix:** Its definition is compared by value, as a run's is.
- **Evidence:** state::a_state_is_reset_beside_a_dataset, its new part: `is not empty: it holds
  this dataset, complete` without the fix; passes.

## 150. Hosts whose dataset root was not one place made a corpus that said complete

- **Where:** runner/aeiou/src/state.rs, datagen.rs; runner/REFERENCE.md; man/aeiou.1.md
- **Found by:** Siblings of RC2 68 and RC4 83; each datagen option given to one of two hosts
- **Defect:** With a mount missing on one host, or another path or bucket given to it, each host
  wrote its share to its own place, every one exited 0, and rank 0's manifest said `complete`
  over 39 files of 40.
- **Fix:** Before the gate, once every host is there, each looks for a probe rank 0 leaves in
  the root, or in the nearest directory above that exists, and all refuse, naming the host. In
  an object store a host that finds no manifest of rank 0's after the gate fails the datagen
  before it writes.
- **Evidence:** coord::hosts_whose_roots_are_not_one_place_write_nothing and
  object::hosts_of_two_places_in_a_store_make_no_corpus: every host exited 0 without the fix;
  pass. Two existing tests changed: one had used two roots to make a host fail, the other plays
  a host by hand and now takes part in three more rounds. A probe left by a killed datagen does
  not make a root `not empty`
  (coord::a_datagen_killed_as_it_waits_for_its_hosts_leaves_no_probe, red without that part).

## 151. A trace written to a device or a pipe replaced it with a file

- **Where:** runner/aeiou/src/saved.rs, emit.rs, main.rs, bin/aeiou_trace.rs;
  man/aeiou-trace.1.md
- **Found by:** Sibling of RC4 39: every place that writes a file beside its name and renames it
- **Defect:** dry-run --emit-trace and aeiou-trace export renamed a file over whatever the name
  was: a pipe, a symbolic link, and by the same call /dev/null for root (that one reasoned, not
  tried).
- **Fix:** A link is followed, and what is no file is written to.
- **Evidence:** faults::a_trace_files_name_that_is_no_file_is_not_replaced: the link was
  replaced without the fix; passes for both tools. The pipe seen replaced by hand.

## 152. A dry run refused a thread for a dataset's projection ended there

- **Where:** runner/aeiou/src/project.rs
- **Found by:** Sibling of RC4 82: every tool under `ulimit -u` 1 to 13
- **Defect:** The walk goes on with the threads the kernel starts since round 4; the sum of a
  dataset's drawn sizes, a thread a core, ended the command.
- **Fix:** The calling thread sums too, beside as many as are started.
- **Evidence:** limits::a_dry_run_that_can_start_no_thread_projects_all_the_same: `starting a
  thread for a projection` without the fix; passes, and the two projection tests of bounds.rs.

## 153. A run under io_uring short of threads was told to use io_uring

- **Where:** runner/aeiou/src/limits.rs
- **Found by:** The same sweep
- **Defect:** What does not fit named an event-loop backend as the way out to a run that had
  one.
- **Fix:** Such a run is told of --threads.
- **Evidence:** limits::what_does_not_fit_names_its_limit: `use an event-loop backend` for an
  event loop without the fix; passes.

## 154. A state beside a larger dataset, run with --subset, could not be reset

- **Where:** runner/aeiou/src/datagen.rs, run.rs; man/aeiou.1.md
- **Found by:** Sibling of RC2 65
- **Defect:** Datagen keeps a dataset already whole beside the state it resets, but only at the
  count asked for: the larger corpus that run --subset takes was `not empty`, so a state its run
  left dirty stayed so.
- **Fix:** The larger corpus is kept too, and said to be.
- **Evidence:** state::a_state_is_reset_beside_a_dataset, its last part: `is not empty (10
  entries)` without the fix; passes, a --subset run after it included.

## 155. Ctrl-C in b200.sh's check waited for a hung command for ever, and `pack` left its tar at work.

- **Where:** kit/b200.sh (bound, work, cut)
- **Found by:** Review of 56f1b17d: Ctrl-C sent to a stand-in under dash and bash
- **Defect:** `bound` starts each command in the background and waits; inside `$(...)` or a
  pack, a signal ended the waiting shell's parent alone or waited for the command: Ctrl-C in the
  check waited for a hung nvidia-smi or df as long as it hung, and a stopped pack left its tar
  at work.
- **Fix:** The subshell that waits has its own trap: it ends the command and exits 143.
- **Evidence:** Six tests (dash, bash; nvidia-smi, df, tar): 6 failed before (95 s), 6 pass
  after (3.4 s).

## 156. a suite's run ended for hanging left its run across nodes out, refused as `refusing to empty KILL`.

- **Where:** kit/b200.sh (signal)
- **Found by:** Review: a stand-in run that hangs in `suite` with two HOSTS
- **Defect:** The new end of a hung command writes the signal's name into `s`, which is
  ph_suite's directory: the run across nodes was refused, `refusing to empty KILL`, and never
  began.
- **Fix:** A name of its own.
- **Evidence:** The test failed before on that message, passes after with the other run's report
  kept.

## 157. a corpus phase ended at work left its half-made trace in the small results.

- **Where:** kit/b200.sh (pack_results)
- **Found by:** Review: read_agentx.py's new OUT.part (1a80a30d) against the packing (f08854e7)
- **Defect:** A corpus phase ended at work leaves trace.jsonl.part, gigabytes, which the packing
  did not know: it went into the small tarball after every later phase.
- **Fix:** trace.jsonl* is left out.
- **Evidence:** The test failed before (the file in the tarball), passes after.

## 158. b200.sh's check gave the first import a limit and the next ones, and the look into HF_HOME, none.

- **Where:** kit/b200.sh (checks)
- **Found by:** Review: a Python and an `ls` that hang
- **Defect:** The first import had a limit; the second, the two `b200_load.py --check`s, and the
  look into HF_HOME had none, so the check waited for ever.
- **Fix:** Each has one; no second import after a hung one; a cache that does not answer is
  named.
- **Evidence:** Both cases failed before (51 s for two with hangs of 12 s), pass after.

## 159. A corpus another datagen was writing was said to be unfinished, to resume or remove

- **Where:** runner/aeiou/src/claim.rs (in_use_but), datagen.rs (check_unclaimed,
  dead_by_manifest), run.rs (dataset_manifest), main.rs (read_at_root)
- **Found by:** Second reading of the claim: five commands begun beside a live `aeiou datagen`
- **Defect:** With a datagen at work at a root, a second datagen, `--grow`, and `aeiou run` read
  its `writing` manifest before its claim and said that a datagen did not finish the corpus:
  resume it, or remove it first. Followed, that deletes the corpus under the live datagen.
- **Fix:** Those commands, `--resume` and `--settle` too, ask the claim first and name who is at
  work. An owner on a host this one cannot see counts as at work until its manifest has not
  moved for two windows, the rule the claim itself has. REFERENCE.md says so.
- **Evidence:** cov_c3::a_corpus_being_written_is_not_called_unfinished: with the check disabled
  the first command answered 'holds a corpus a datagen did not finish ... or remove it first';
  passes with it. The far-host half checked by hand with the binary before and after.
  a_corpus_being_resumed_is_not_taken_up_again now expects the claim's words.

## 160. On a file system without links, two commands could both take one root's claim

- **Where:** runner/aeiou/src/claim.rs (At::make, take)
- **Found by:** Second reading: the question whether two can win an empty claim
- **Defect:** Without links a claim is made with O_EXCL and is empty until it is written, and an
  empty claim is one given up: a command that looked in between took it over, and the first
  never looked again.
- **Fix:** An empty claim in a directory is left 1 s to be filled before it is taken over, and
  one made with O_EXCL is read back. REFERENCE.md says so.
- **Evidence:** claim::tests::a_claim_being_filled_is_its_makers: with the wait disabled the
  second command took a claim filled 0.2 s later; refused ('in use by') with it, and one that
  stays empty is still taken. Not reproduced with whole processes (24 rounds of three runs, 12
  of two datagens, links refused by an LD_PRELOAD shim: one winner each, before the fix).

## 161. The command that gives a claim up did not run for a root with a quote in its path

- **Where:** runner/aeiou/src/claim.rs (give_up, quoted)
- **Found by:** The refusal's command typed as printed, for a root named it's
- **Defect:** The path was printed between bare single quotes: `sh: Syntax error: Unterminated
  quoted string`.
- **Fix:** Every path, bucket, and key in a command a claim's refusal prints is one word of a
  shell's.
- **Evidence:** claim::tests::a_dead_owner_is_told_where_it_can_be runs the printed command:
  'Unterminated quoted string' before, and the root is free after it now.

## 162. One failed request in thousands failed a whole floor of the B200 kit

- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200_load.py (run_status, run), b200.sh
  (load, ph_floor), B200.md
- **Found by:** The after-review of the kit; the rule decided by the user, 2026-12-30
- **Defect:** VLLM's kv_load_failure_policy is `fail` by default, so a chunk evicted between a
  request's lookup and its load ends that request on a sound engine; any failed request failed
  the phase, and its hours were run again.
- **Fix:** No more than one failed request in 1,000 (a judgement, not a measurement), every
  judged one with its first token, ends the run with 3 and the phase as `done, but`, with how
  many. An engine that ended, metrics that failed, a server never sampled, a lost process, or a
  judged request with no first token still fails it.
- **Evidence:** Nine of eleven new test cases failed before (the table of counts, and a floor
  with 2 of 7,000 failed, exit 1 for 3); all pass after, a floor whose engine ended or whose
  metrics failed still FAILED.

## 163. A file made again under a name taken away was planned to hold what a lane wrote to the last.

- **Where:** runner/aeiou/src/vm.rs, `Vm::take_away`; writers.rs, `shared`
- **Found by:** Second reading of the round's fixes (after1): the code against REFERENCE.md §2's
  removal
- **Defect:** An unlink or rename forgot the walk's own writes but not when, so a lane's writes
  to the removed file counted in the new one: a read planned to return 100 bytes of a file of
  10, no warning, and the run stopped there.
- **Fix:** The walk remembers when it took the name away, where another walk had written to it
  (at most 32 names).
- **Evidence:** writers::a_file_made_again_holds_nothing_a_lane_wrote_to_the_one_before and the
  drawn documents, widened (names made again, writes of no bytes, fallocate, APPEND), failed
  before; the run of the document stopped before and completes now.

## 164. An emitted trace gave a lane its sibling's open of a file, not the one it inherited.

- **Where:** runner/aeiou/src/emit.rs, `open_of`; dryrun.rs, `new_lane`
- **Found by:** Second reading of the round's fixes (after1): two fixes merged there
- **Defect:** A lane with no open of its own on a path took the instance's latest, which may be
  a sibling's, and its close ended that descriptor before the sibling's read.
- **Fix:** The walk records which context forked each lane; the nearest one's open is taken.
- **Evidence:** emit::a_lane_names_the_open_it_inherited_not_a_sibling_s, failed before.

## 165. The estimate of the threads' buffers copied a lane for every lane it had not walked.

- **Where:** runner/aeiou/src/limits.rs, `Held::pool`, `Walk::subs`
- **Found by:** Second reading of the round's fixes (after1): 7a611dc3 on a wide nested fork
- **Defect:** 65,536 lanes of 65,536 aborted at 7.9 GB on an allocation of 2.6 GB; v0.10.1
  refuses the run in a line. And a lane the budget cut before its write stood for the rest, as
  if they held nothing.
- **Fix:** A pool is runs of threads that hold the same; the last lane walked whole stands for
  the rest.
- **Evidence:** a_fork_too_wide_to_walk_is_estimated_in_little_memory (tests/limits.rs), failed
  before; the document is refused in 0.43 s and 65 MB.

## 166. An eviction's lane could read at the position of the actor's file.

- **Where:** runner/aeiou/src/validate.rs and schema/check.py, V24
- **Found by:** Second reading of the round's fixes (after1): 04a6c92a's neighbour
- **Defect:** V24 was applied to a timeline's body and not to its caches' `on_evict` bodies,
  whose lanes have the actor's open files too.
- **Fix:** Both checkers walk an `on_evict` body under it.
- **Evidence:** Two cases of refusals.json, held by both checkers; the refused one passed both
  before.

## 167. A dry run of an as_written file was 7% slower than v0.10.1's.

- **Where:** runner/aeiou/src/vm.rs, `Vm::target`
- **Found by:** Second reading of the round's fixes (after1): timed against v0.10.1
- **Defect:** An op's target cloned the handle just made for it, with the name its size is asked
  by.
- **Fix:** The handle is moved.
- **Evidence:** ior-hard, 40 runs in turn, least time: v0.10.1 0.489 s, before 0.527 s, now
  0.504 s; no test, a time being the machine's.

## 168. A shared prefix of whole chunks lacked its last in lmcache-shared-fs.

- **Where:** workloads/kvcache/lmcache-shared-fs/lmcache_shared_fs.py
- **Found by:** The chunks looked up counted in dry runs at prefixes of 255 to 4,096 tokens.
- **Defect:** A prefix's bytes were counted without its chunks' 28-byte headers and divided by
  the file's size with one: 1,024 tokens gave three chunks of 256, 256 tokens none.
- **Fix:** A prefix is sized with the headers of its whole chunks.
- **Evidence:** The new test failed (0 chunks for 256 tokens) and passes at five lengths for
  both abstracts; every case's plan is the one recorded; dataset ids of sysp and subp move.

## 169. lmcache-shared-fs charged the prefill by the step, not by the prompt.

- **Where:** workloads/kvcache/lmcache-shared-fs/lmcache_shared_fs.py
- **Found by:** The compute of one prompt of 49 chunks at several prefill steps.
- **Defect:** A step stores whole chunks but was charged for all its tokens: 12.5 s at a step of
  8,192, 18.4 s at 511; a step below a chunk divided by zero.
- **Fix:** Each step is charged for the chunks it stores, one at least.
- **Evidence:** The new test failed (division by zero at 100) and gives 12.544 s at five steps;
  the plan of both cases is the one recorded.

## 170. A faiss list above 256 KiB was cut to 256 KiB whatever the index.

- **Where:** workloads/vector-search/faiss-ivf-ondisk/faiss_ivf_ondisk.py
- **Found by:** An index of 300,000-byte lists planned at 262,144 a list.
- **Defect:** The lists' slot was a literal in the abstract.
- **Fix:** The slot is the parameter slot_bytes, its default the 256 KiB it was; the runner
  warns above it (6cde19d7).
- **Evidence:** The new test failed (no such parameter) and reads 300,000 bytes a list in a 512
  KiB slot; the case's plan is the one recorded.

## 171. npy-per-sample read past the end under a buffer that is no multiple of 256 KiB.

- **Where:** workloads/input-pipeline/map/npy-per-sample/npy_per_sample.py
- **Found by:** Reads and position queries of one archive counted at nine sizes and sixteen
  buffers.
- **Defect:** A fill was taken to hold buffer div 256 KiB whole chunks: at 384 KiB an 8 MiB
  archive had 32 fills, ten of 0 bytes, where it has 22.
- **Fix:** The fills are counted in bytes, a position query falling to the fill that ends its
  chunk.
- **Evidence:** The new test failed (a read of 0 bytes at 192 KiB) and passes at eight buffers;
  the sweep of 144 is clean; the plans of all five cases are the ones recorded.

## 172. safetensors-load ran a wrong tensor table as if it were whole.

- **Where:** workloads/model-loading/safetensors-load/safetensors_load.py
- **Found by:** Dry runs with a table wrong in one place each.
- **Defect:** A tensor of a shard the model has not, or past a shard column cut short, was never
  read, and a split misspelled was read whole, all with exit 0.
- **Fix:** The rows are the longest column's, a tensor's shard must be one of the model's, and
  an unknown split is an index outside its array: each refused at its row, with no contract
  rule.
- **Evidence:** The new test failed (exit 0) and passes for four wrong tables and a right one;
  both cases' plans are the ones recorded.

## 173. agentx.py simulate let a preemption free blocks the request being admitted had found

- **Where:** workloads/kvcache/lmcache-local-disk/kit/agentx.py (`simulate`); figures in
  DESIGN_REVIEW.md
- **Found by:** An independent model of the pool on 4,000 random schedules: 44 of the 969 with a
  preemption differed, none without one
- **Defect:** The room a request needs was counted before the blocks it found were held, so the
  request preempted for that room freed the ones both use, and a block was evicted and held at
  once
- **Fix:** What a request finds is held first, as vLLM's `touch` does. MOVES NUMBERS, in prose
  alone: at 2 GiB on the engine's timeline 189 to 193 preemptions, holds within a chunk 80 to 84
  %, 36,643 to 36,589 reads; paced 33,414 to 33,648; rounds 37,689 to 37,518
- **Evidence:** The test failed before (1 preemption for 2), passes after; the model now agrees
  on all 4,000; nearer the measured engine in all four 2 GiB captures. The 500k replay and the
  generator grids were not rerun

## 174. heldout.py judge's interval of a count by no demand was of its mean a session, not a seed

- **Where:** workloads/kvcache/lmcache-local-disk/kit/heldout.py (`judge`), the Scout case's
  point.verdict.json and README.md
- **Found by:** 60 sessions a seed against 30: +110 % beside an interval of -12 % to +29 %
- **Defect:** A resampled sum was divided by the sessions drawn, so how many sessions a side has
  was left out of the number the interval is of
- **Fix:** It is divided by the side's seeds. MOVES NUMBERS, reported and never judged: link 2's
  intervals in point.verdict.json, G3 loads [-0.0421, 0.0727] to [-0.0374, 0.0779], stores
  [-0.0269, 0.1068] to [-0.0222, 0.1122]; no verdict moves
- **Evidence:** The test failed before (an interval of -0.5 to -0.5 for two equal sides), passes
  after. The verdict's 24 rows were made again and the old code gave the committed means and
  intervals digit for digit. Intervals quoted for earlier fits were not made again, and
  DESIGN_REVIEW.md says so

## Note of 2026-12-30 on entries 12 to 16

Their "last section" was one of the fixer's own notes, left out of this log. It said: every
committed shape but agentx-scout-b200's was measured again with the fixed runner by what
`aeiou-catalog check` compares, 37 shape.json files, 39 runs, and 0 differ. agentx-scout-b200 was
then measured by the full catalog check before the push (20 mechanisms, 38 cases: ok): unmoved.
