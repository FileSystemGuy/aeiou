# Release-candidate 4 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The third round of the big polishing step, started at 29f2a403 (2026-12-29), after rounds 1 and
2 (`RC2_BUG_LOG.md`, `RC3_BUG_LOG.md`); `aeiou-datagen`, the deprecated Python writer, is out of
scope except where other code depends on it. Each entry: where, how it was found, what was
wrong, the fix, and the evidence, so the work can be replayed. A fix that moves a published
number is not here until the user has accepted it.

## 1. A phase's CPU left out its first op

- **Where:** run.rs, ActorState::record and switch_phase; REFERENCE 12
- **Found by:** A run of one large write a phase, its CPU against getrusage's.
- **Defect:** The thread's time was given to the next phase only once that phase's first op had
  completed, so the op's CPU and the making of its bytes went to the phase before, or to none on
  a sub-actor's thread. A phase of one 128 MiB write showed 0 s, the open before it 0.24 s.
- **Fix:** The switch is made as the op is about to be issued (ActorState::enter), at every
  place a thread issues one: an actor, a trace lane, a timeline lane, the ops around a timeline.
- **Evidence:** a_phase_s_first_op_is_in_its_cpu, alone and in a parallel: failed before, passes
  after.

## 2. The bytes made for a trace's grouped writes were in no count under the thread backends

- **Where:** run.rs, Runner::trace_group
- **Found by:** The same trace under four backends, fill compared with the bytes written.
- **Defect:** Each member of a submit group makes its bytes on a thread with a state of its own,
  whose statistics were dropped: fill 0 under sync and posix-aio, 8 MiB under io_uring and
  libaio.
- **Fix:** The member's statistics are merged into its lane's, its phase's CPU with them.
- **Evidence:** a_groups_writes_are_in_the_bytes_made, five backends: failed before, passes
  after.

## 3. The runner's own buffers were faulted in inside a phase's wall time

- **Where:** run.rs, Ring, reserve, run_with; vm.rs, Loop; REFERENCE 4
- **Found by:** One phase run twice in one run: 16 instances under sync took 50 to 83 ms, then 2
  to 22.
- **Defect:** Under the thread backends the first read and the first write of an instance each
  faulted in --buffer-mib, in no op's latency but in result.phase.NAME.wall_s and elapsed.
- **Fix:** An instance's own thread takes what a look at its body finds it needs, and only that,
  before the run's time begins, and gives it back after it ends. The look is 4,096 ops, each
  loop at its first iteration. What it does not meet, a parallel's other sub-actors, and a
  loader's workers take theirs as before, which REFERENCE says. elapsed over several hosts is
  from the first one ready to the last one's end, and a manifest's finished counts from the gate
  as before.
- **Evidence:** With 256 MiB of buffers the phase took 154 ms before and 0.04 after;
  an_instance_is_ready_with_the_buffers_its_ops_need holds that an instance that never reads
  takes no read buffer. elapsed no longer holds the starting of the threads: 1.95 s to 0.16 with
  1,500 instances. hosts_ready_at_different_times_are_in_one_runs_time.

## 4. A hook under the event loops held up every instance of its loop

- **Where:** uring.rs, Loop::step (libaio's too), Hooks; run.rs, callout; REFERENCE 4
- **Found by:** A hook of 0.3 s beside instances that read and compute, --threads 1.
- **Defect:** The callout ran on the loop's thread: another instance's read took 310 to 333 ms,
  against 7 under sync, and a compute of 5 ms as long.
- **Fix:** It runs on a thread of its own whose end wakes the loop's eventfd; only its instance
  waits. A loop that fails waits for its hooks, as a thread does.
- **Evidence:** a_hook_holds_no_other_instance: an iteration of 2 ms took 1,016 ms before, under
  700 after; a failing hook still fails the run and names its instance.

## 5. A run stopped at a failure that was not certain passed, short of its plan

- **Where:** main.rs, case::watches; REFERENCE 2
- **Found by:** Two instances of one group, one slow, a constraint on the pooled window p99.
- **Defect:** The watch judged each instance's own spans while the constraint is over every
  instance's. One instance above the limit stopped the run, the rest passed the constraint, and
  the run exited 0 with a fingerprint that was not judged.
- **Fix:** The window is watched only of a group that one instance of the whole run holds in its
  timeline; the maximum is watched as before. A stopped run never passes (exit 3).
- **Evidence:** verdict::a_window_lost_by_one_instance_of_two_is_not_lost: failed before, passes
  after.

## 6. Past --lag-ceiling no constraint was judged, so an invalid run was only one that did not pass

- **Where:** main.rs, the verdict after the run; REFERENCE 2
- **Found by:** A run past the ceiling with a constraint marked invalid.
- **Defect:** The verdict returned at the ceiling before the constraints known after the run
  were judged.
- **Fix:** They are judged and reported whatever the ceiling says; one that makes the run
  invalid (exit 1) wins over what did not pass (exit 3).
- **Evidence:** verdict::the_lag_ceiling_hides_no_constraint: failed before, passes after.

## 7. A lock that froze the identity options and required a seed took no seed but 0

- **Where:** main.rs, case_option; REFERENCE 17
- **Found by:** A property test of lock.py, the runner, and a model of both: 3 of 2,500 cases
  disagreed.
- **Defect:** The freeze was applied over the option's own state, so an option left to the
  submission was held to its default.
- **Fix:** The freeze is applied to the options the lock does not name.
- **Evidence:** cases::a_required_identity_option_is_not_frozen_at_its_default: failed before,
  passes after. The property test's 500 cases of another seed all agree.

## 8. A sound run failed as an error where a constraint read a name it gave no value

- **Where:** case.rs, absent and check_result_names; lock.py, check_names;
  schema/constraint-names.json
- **Found by:** Constraints over a phase not reached, an emit never made, a lag with no op, a
  busy fraction with one take.
- **Defect:** RC3 gave groups and counts a reason for no value; every other name still ended the
  run as `not known here`, exit 1.
- **Fix:** Each has its reason and the constraint does not pass, exit 3.
  fact.min_samples_per_replica of an abstract that consumes no dataset is refused when the lock
  is made or read.
- **Evidence:** verdict::a_name_this_run_gave_no_value_is_said_and_not_an_error: failed before,
  passes after. test_lock.py holds the shared file.

## 9. A dataset on another file system below --root was in no report, and results beside it were called apart

- **Where:** results.rs, below; main.rs, other_file_systems and results_gate; REFERENCE 12
- **Found by:** A link below --root to another file system, with --results on that one.
- **Defect:** Only --root and the endpoints were looked at.
- **Fix:** Every dataset's and namespace's own directory, and a mount below it, is looked at;
  one on another file system is named in the text and in the report's other_file_systems, and
  the results are checked against it. No layout is refused for it. Links below a name's own
  directory are not followed.
- **Evidence:** results_dir::a_file_system_below_the_root_is_said_and_refused_the_results:
  failed before, passes after.

## 10. --require-cold did not look at input namespaces or states, and said it would have

- **Where:** cold.rs, namespace_residency; --help, man, REFERENCE
- **Found by:** An input namespace wholly in the page cache under --require-cold.
- **Defect:** An input namespace was judged by the host names in its manifest alone.
- **Fix:** The first 256 files its directories list are asked of mincore, as a dataset's sample
  is, and a state's too.
- **Evidence:** results_dir::require_cold_samples_an_input_namespace: failed before, passes
  after.

## 11. A run with other parameters than its lock's was given the lock's floor

- **Where:** main.rs, not_the_locks; REFERENCE 12
- **Found by:** A case run with --param.
- **Defect:** shape.json's floor was matched by abstract and replicas alone.
- **Fix:** A run of any other value has no floor, and says which parameter differs.
- **Evidence:** cases::a_run_of_other_values_has_no_floor: failed before, passes after.

## 12. A use case's fragments were each judged with the abstract's defaults for what the others give

- **Where:** lock.py, resolve_run; params.py, check
- **Found by:** Two fragments giving a distribution's minimum and maximum.
- **Defect:** Two that fit together were refused, and two that do not made a lock the runner
  refused.
- **Fix:** The rules over several values are judged once, on the case's values.
- **Evidence:**
  test_lock.py::test_a_rule_over_several_values_is_judged_of_the_case_not_of_a_fragment: failed
  before, passes after.

## 13. A lock could name one abstract in two runs, the second reached by no --case-run and in no workload id

- **Where:** case.rs, Lock::parse; lock.py, make_lock; REFERENCE 17
- **Found by:** Two runs of one abstract in a case.toml.
- **Defect:** A run is named by its abstract, and nothing refused a second of one name.
- **Fix:** Refused by aeiou-params lock and when the runner reads the lock.
- **Evidence:** cases::a_lock_names_an_abstract_once and
  test_lock.py::test_a_case_names_an_abstract_once: failed before, pass after.

## 14. aeiou-params lock refused param.tp and param.pp where the abstract declares neither

- **Where:** lock.py, check_param_names
- **Found by:** REFERENCE 17 against the tool.
- **Defect:** The runner reads them as the run's scale, 1; the lock's maker called them
  undeclared.
- **Fix:** They are taken.
- **Evidence:** test_lock.py::test_a_cases_own_constraints_read_its_parameters: failed before,
  passes after.

## 15. REFERENCE 12 lacked sixteen fields of the report, and a run that failed gave no start time

- **Where:** REFERENCE 12; main.rs
- **Found by:** Real reports' keys against the block.
- **Defect:** The block had drifted from the document; `started` was set only once the run had
  ended well.
- **Fix:** The block is brought to the report, and `started` is set when the gate opens.
- **Evidence:** verdict::a_reports_keys_are_the_references holds the one to the other: passes
  after; it was written with the fix and not run without it.

## 16. An integer given for a float parameter made another workload id than that float

- **Where:** eval.rs, keep_number; payload.rs, param_values; params.py; schema/README 8
- **Found by:** --param x=1 and x=1.0.
- **Defect:** A value kept its parameter's kind only where the kind is an integer, so one plan
  had two ids.
- **Fix:** Where the kind is a float, an integer is that float, in the runner and in
  aeiou-params (keep_int renamed keep_number). No committed abstract declares a float parameter,
  so no committed lock or id moves.
- **Evidence:** The two ids differed on the binary before and are one after. test_params.py's
  test failed before and passes after; cases::an_integer_given_for_a_float_is_that_float passes
  after, not run without the fix.

## 17. --sqpoll with --coop-taskrun failed as the kernel's EINVAL once the run had begun

- **Where:** run.rs, UringOpts::check; main.rs; REFERENCE 8; man
- **Found by:** Every option of run, dry-run, and datagen given odd values.
- **Defect:** The kernel refuses the pair, as it does --sqpoll with --defer-taskrun, and only
  the latter was refused before a ring was built.
- **Fix:** A usage error.
- **Evidence:** usage.rs's test failed before and passes after, uring_knobs.rs's passes after.

## 18. A large --dedupe took all of a host's memory for a few files

- **Where:** payload.rs, MAX_DEDUPE; main.rs; man
- **Found by:** The same survey: --dedupe 1000000000 for four files of 4 KiB under an 8 GB limit
  ended in an aborted allocation.
- **Defect:** A writer of one-sample files orders the size draws of 8 x D ids at once, whatever
  the count.
- **Fix:** --dedupe is at most 65536, 12 MiB a writer.
- **Evidence:** usage::a_meaningless_number_is_a_usage_error: failed before, passes after.

## 19. A run whose first read or write was of 0 bytes ended in a segmentation fault

- **Where:** `runner/aeiou/src/run.rs`, `Ring::slice`
- **Found by:** Random datasets written and run under every backend.
- **Defect:** An actor thread's buffer has no pointer before its first allocation, and a slice
  of 0 bytes was made of the null one, which `io::Result<&mut [u8]>` reads as an error. sync,
  posix-aio, and mmap crashed with no message and no report.
- **Fix:** A slice of 0 bytes is an empty one. The event loops' pools were looked at: they
  always allocate.
- **Evidence:** Before: `r.ast.json under sync: signal: 11 (SIGSEGV)`. After: 0-byte first reads
  and first writes pass under all five backends (`a_first_op_of_no_bytes_goes_on`).

## 20. A state reset after a stopped run kept what the run changed past an op in flight

- **Where:** `runner/aeiou/src/order.rs`, `Writer::stop`, `Feed`; `runner/aeiou/src/state.rs`,
  `named_by_run`
- **Found by:** Random declared states, filled, run, stopped, and reset, against an independent
  model.
- **Defect:** A stopped run's order log ends at the first op not completed. The reset took such
  a log for all the run did when the run had left its reports, so files other lanes had changed
  stayed so under a manifest that said `complete`.
- **Fix:** A run that stops, by a signal, an error, or a certain failure, ends its log with the
  paths of the ops the log lacks, and the reset reads them. A log that ends early without them,
  a killed run's, is never taken for whole: the plan's names and the old files are checked, with
  the warning there was.
- **Evidence:** 8 of 30 stopped runs reset wrong before, 0 of 30 after. With an op held in
  flight the old binary left two extra files, the new one none
  (`a_reset_after_a_run_stopped_with_an_op_in_flight`, `a_stopped_log_names_what_it_lacks`).

## 21. A corpus being resumed was open to a second --resume or --settle for its first window

- **Where:** `runner/aeiou/src/datagen.rs`, `datagen`, `check_not_live`
- **Found by:** A settle run beside a resume.
- **Defect:** The manifest kept `progress.stopped` until the resume's first progress window
  ended, 30 s by default, so the live check let a second datagen in, and a settle left
  `complete` over missing files.
- **Fix:** A resume rewrites the manifest before the gate, as a grow, shrink, or settle does,
  and it is put back when the gate does not open. Each reads the manifest again just before, and
  is refused when it has changed.
- **Evidence:** Before: a manifest of 40000 files over 39300; the test failed with `the resume
  ended and never said it was writing`. After: both are refused
  (`a_corpus_being_resumed_is_not_taken_up_again`).

## 22. Two datagens begun together in one empty root both wrote it

- **Where:** `runner/aeiou/src/datagen.rs`, `claim_root`
- **Found by:** Pairs of datagens of two seeds started at once.
- **Defect:** Both found the root empty before either had written its manifest, and the end was
  a `complete` manifest over files of both seeds.
- **Fix:** The first manifest is made with `O_EXCL`, so one of the two is refused. An object
  store is not guarded, and the reference says so.
- **Evidence:** Before: 1 of 12 pairs both succeeded, and with both held at `aeiou-header` the
  test failed with `[(true, ""), (true, "")]`. After: 0 of 12, and the test passes
  (`of_two_datagens_begun_together_one_is_refused`).

## 23. A Parquet dataset whose column names no footer could hold passed every check

- **Where:** `schema/check.py` and `runner/aeiou/src/validate.rs`, `parquet_footer`
- **Found by:** Column names lengthened in a random Parquet dataset.
- **Defect:** The framing's footer margins count the columns and not their names, so `aeiou
  check` passed a dataset that `aeiou datagen` refused.
- **Fix:** Both checkers refuse names whose least footer, a file of empty samples', is past what
  the framing holds (rule V9), where the framing's numbers are literals. datagen still judges
  each file's own footer.
- **Evidence:** Before: `aeiou check` exit 0. After: `the Parquet footer takes 642 bytes or more
  ... the framing holds 544: shorter names (V9)` from both, in the same words, and the least
  footer is held to pyarrow's by a test.

## 24. --dedupe of an array with gaps gave less than asked and nothing said so

- **Where:** `runner/aeiou/src/datagen.rs`, `gaps`; the help, `man/aeiou.1.md`,
  `runner/REFERENCE.md`
- **Found by:** 4 KiB blocks hashed over many layouts.
- **Defect:** An array repeats 1 MiB blocks of its file, and the gaps its records leave in their
  slots fall at other places in each: 1.54 for 2 in the shape of `faiss_ivf_ondisk`, 1.00 for
  slots of 5000 bytes holding 4500.
- **Fix:** Documentation, with the measured ratios, and a line from datagen that the ratio is
  below the one asked. No byte and no dataset id changes.
- **Evidence:** The line is printed for an array with gaps, and not for full slots or without a
  ratio (`an_array_with_gaps_says_its_dedupe_ratio_is_below`).

## 25. ior-hard's read-back on several hosts was planned to end at the reader's own last block, and the run stopped there

- **Where:** vm.rs (reads, size_of, lseek END), new writers.rs, eval.rs Model::writers;
  REFERENCE 2, schema/README V4
- **Found by:** suite/standard-toy, ior_hard, and contest.py run on two and three local hosts,
  against their dry runs.
- **Defect:** The size of an as_written object was, for a walk, the end of its own furthest
  write. On several hosts IO500's shift makes a rank read another rank's blocks in the one file,
  past its own last: the dry run counted fewer bytes than are read and the run stopped with
  'expected 0 bytes, got 47008', in ior_hard, suite, suite_extended, and the contest's aeiou
  arm. The rule dates from 82bf0c09 (2026-09-30), reachable since ior_hard (2026-12-14).
- **Fix:** Who writes an object is read off the document once a model: the same answer for every
  instance and host count. A read that states its length and passes its walk's own writes, of an
  object others write, returns all it asks for. size, until_eof, and lseek END are refused, with
  the path, on an object every instance writes where an offset, length, or count may differ
  between them, or that is appended to.
- **Evidence:** tests/writers.rs, 5 tests failed with the classification off and pass now; 535
  Rust tests of the area pass. ior_hard on 1, 2, 3 hosts under sync, io_uring, libaio,
  posix-aio, and both suites under sync, io_uring, and posix-aio, exit 0 with the fingerprint of
  dry-run --ranks N. The contest's own test on two hosts failed before, passes now. No committed
  as_written case's plan moves at one host.

## 26. b200.sh marked a floor run done when its capture had failed

- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh, ph_floor and new whole(); B200.md
- **Found by:** A stand-in capture that ran out of disk.
- **Defect:** Neither the capture's record nor a failed metrics was looked at: a floor run
  without its trace was DONE and never run again.
- **Fix:** The phase fails unless capture.json says complete and trace.txt is not empty, or when
  the metrics fail; the reason is logged.
- **Evidence:** test_a_floor_whose_capture_is_not_whole_has_failed_and_runs_again: 'floor-1:
  done' before, FAILED and then run again after.

## 27. an engine that took a connection and never answered held b200.sh for ever

- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh, start and AEIOU_RSH; b200_load.py
  compute; B200.md
- **Found by:** A stand-in engine that takes a connection and stays silent, READY_S 5.
- **Defect:** READY_S was counted between calls of a curl with no limit, so it never acted. The
  compute sweep waited an hour for each of some 45 requests in turn on an engine that hangs.
  aeiou-launch's ssh had no limits and could ask for a password.
- **Fix:** Each probe ends after 10 s and the wait goes by the clock; only a refused connection
  means a free port; the sweep stops at the first request without a byte for 600 s and the phase
  fails; ssh in batch mode with connect and keep-alive limits.
- **Evidence:** Four tests. On the old code: the silent engine never ended (stopped by hand
  after 10 minutes), the silent port never ended (cut at 90 s), the sweep sent 192 requests and
  more where one is right, the ssh options were empty. All pass now.

## 28. a corpus download that stood still held b200.sh's first phase for ever

- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh, ph_corpus
- **Found by:** A server that sends three bytes and stops.
- **Defect:** Curl --retry acts only on a transfer that has ended, so a stalled download held
  the first phase for ever.
- **Fix:** Connect limit of 30 s; a transfer under 0.2 MB/s for 120 s is ended and tried again,
  three times.
- **Evidence:** test_a_download_that_stalls_fails_its_phase: cut at 60 s before, FAILED within
  13 s after.

## 29. b200.sh left vLLM's workers running when its main process had died first

- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh, stop_in, start, load, new
  family()
- **Found by:** A stand-in worker that outlives an engine that dies.
- **Defect:** The processes to end were listed from vLLM's main process as it was stopped: dead
  already, it gave none, and its workers went on holding the GPUs for every later phase.
- **Fix:** The list is kept in a file from the engine's start on, each process with the time it
  began, and what of it still runs is ended.
- **Evidence:** test_the_workers_of_an_engine_already_dead_are_ended_too, three cases: a worker
  left running before, none after.

## 30. b200.sh passed over every phase in silence when a tier could not be emptied, and ended with 0

- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh, phase, clear_tiers, drop,
  ph_suite, all, status; B200.md
- **Found by:** An rm that fails on G4, as NFS's 'Directory not empty'.
- **Defect:** Every phase was passed over with no mark and no word, and all ended with 0. all
  ended with 0 after failed and skipped phases too, and a suite whose run across nodes was left
  out was only 'done'.
- **Fix:** A directory that cannot be emptied is tried three times and said; a phase that starts
  from it is FAILED with the reason and the others run. all, and a phase by its name, end with 1
  when one failed, 3 when one was skipped or left a part out, else 0; status says what was left
  out.
- **Evidence:** Two new tests and one changed (it asserted exit 0 for a failed corpus): all
  three fail before, pass after.

## 31. a phase run after b200.sh's `all` left SHA256SUMS false for the results tarball

- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh, pack_results, pack_traces, new
  sum()
- **Found by:** All, then floor-2, then sha256sum -c.
- **Defect:** Only the packing of the traces wrote SHA256SUMS, while every phase packs the
  results again: the receiver was told the results were damaged.
- **Fix:** Each tarball's packing renews its own line.
- **Evidence:** test_the_checksums_are_the_tarballs_own_after_a_later_phase: results FAILED
  before, both OK after.

## 32. a packing cut short left its part of a tarball in OUT/pack for good

- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh, new no_parts()
- **Found by:** All stopped as it packed the traces.
- **Defect:** The part of the tarball, up to the traces' size, stayed in OUT/pack for good.
- **Fix:** Each packing first removes its own parts and those of a process that has ended, on
  this host's name; a live process's is kept.
- **Evidence:** test_a_pack_cut_short_leaves_no_part_of_a_tarball: three parts left before, the
  live one's alone after.

## 33. an HF_HOME with a blank passed b200.sh's check and failed every traced phase

- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh, checks and start
- **Found by:** HF_HOME with a blank.
- **Defect:** It passed the check and failed every traced phase: the capture's roots are split
  at blanks. By reading: a MODEL given as a directory was not among the traced roots, which
  B200.md says it is.
- **Fix:** A blank in HF_HOME or MODEL is refused by the check; a MODEL directory is a root;
  both are made absolute.
- **Evidence:** test_a_model_s_directory_is_traced_and_one_with_a_blank_refused_by_the_check:
  the check passed before, refuses now.

## 34. two KV cases' READMEs gave an older demand's latencies as current

- **Where:** cases/agentx-scout-b200/README.md and BENCHMARK_DESIGN.md,
  cases/agentx-tiered/README.md
- **Found by:** The READMEs' numbers against shape.json and point.verdict.json.
- **Defect:** Scout's turn latency (468 judged, 107 s, 963 s, 114 open) and agentx-tiered's wait
  for a slot (52 s) were an older demand's; Scout's floor p99 1.02 s and D 0.011 were rounded
  wrong.
- **Fix:** Struck and restated: 654, 33.3 s, 1,095.7 s, 140; 59.4 s; 1.01 s; 0.010. No measured
  number moves.
- **Evidence:** test_the_kv_cases_latencies_in_their_readmes_are_their_shapes, in
  test_catalog.py: fails before, passes after.

## 35. A write-back error seen by a datagen's progress flush was only a line of text, and the corpus was marked complete

- **Where:** runner/aeiou/src/datagen.rs (flush, Ticker::tick, Plan::note, datagen's window
  thread), state.rs (Planned::make)
- **Found by:** Round 4 review of what aeiou does when the storage fails: a FUSE passthrough
  that fails chosen calls, strace's inject, and LD_PRELOAD, against the real binary. Reproduced
  with a real write-back error: exit 0, complete, one file 0 bytes.
- **Defect:** The kernel reports a lost write once, at a flush, without naming the file. An
  error at a progress window's syncfs was printed and forgotten. An error at the last one failed
  the datagen but left nothing unfinished in the manifest, so --resume then called an emptied
  file complete.
- **Fix:** Any failed flush ends the datagen with exit 1. The rank that saw it counts nothing it
  wrote, so rank 0 lists every run it was handed as unfinished and a resume writes them again.
  Dataset and state roots are flushed through descriptors opened before the first write, so an
  error is not missed or taken by another process. A kernel before 5.8 reports no such errors,
  which REFERENCE now says.
- **Evidence:** faults::a_lost_write_ends_the_datagen_and_no_file_counts and
  faults::a_lost_write_on_one_host_ends_every_host (either of two hosts, at a window or at the
  last flush). Before: exit 0 where 1 is wanted. After: pass, and a file emptied by hand is byte
  for byte right after --resume. coord:: and state:: pass.

## 36. Datagen ignored the error of a file's close, and counted the file as written

- **Where:** runner/aeiou/src/datagen.rs (write_share, WholeWriter, write_container,
  write_inventory), payload.rs (replace_durably), new saved.rs
- **Found by:** Round 4 review of what aeiou does when the storage fails: a FUSE passthrough
  that fails chosen calls, strace's inject, and LD_PRELOAD, against the real binary. 200 failing
  closes, exit 0.
- **Defect:** NFS and FUSE clients can report a full or failed storage only at close. Dropping a
  Rust File discards that error, so the corpus or state was marked complete.
- **Fix:** Every file datagen writes is closed through saved::close and its error is the file's:
  exit 1, file unfinished.
- **Evidence:** faults::a_close_that_fails_fails_the_datagen: whole files, an array, a state,
  and a TFRecord container. Before: exit 0. After: exit 1 naming the file, and the resume (for a
  state, the same command again) makes the right bytes.

## 37. A run whose report, order log, or other results were lost ended with exit 0

- **Where:** runner/aeiou/src/order.rs, gate.rs, report.rs, results.rs, main.rs (run_cmd,
  tee_to), run.rs (series), emit.rs, interview.rs, capture.rs, requests.rs, ebpf_text.rs,
  bin/aeiou_trace.rs
- **Found by:** Round 4 review of what aeiou does when the storage fails: a FUSE passthrough
  that fails chosen calls, strace's inject, and LD_PRELOAD, against the real binary. report.json
  of 0 bytes and an order log of NULs, both exit 0.
- **Defect:** These files were written and dropped, with the close's error unread and nothing
  flushed.
- **Fix:** Each file's close is checked and its error names the file. Before the report is
  written the run's directory is flushed with syncfs, on a descriptor opened when the directory
  was made, and the report itself is fsynced. A loss makes the run fail with exit 1 and is in
  the report.
- **Evidence:** faults::a_close_that_fails_fails_what_wrote_the_file and
  faults::a_run_whose_results_are_lost_fails. Before: with the unfixed binary, no failing close
  of 25 tried gave an error about a results file and a failing syncfs gave exit 0. After: pass.
  The answers file and the capture's converters use the same function but have no failure test
  of their own.

## 38. One failed stat of a dataset's root made datagen write over a complete corpus

- **Where:** runner/aeiou/src/datagen.rs (datagen, free_space), state.rs (Probes::place,
  Work::act, plan), results.rs (probe_apart)
- **Found by:** Round 4 review of what aeiou does when the storage fails: a FUSE passthrough
  that fails chosen calls, strace's inject, and LD_PRELOAD, against the real binary. strace
  injected EIO into one statx: exit 0 and the corpus overwritten.
- **Defect:** Path::exists() is false for any error, so a root answered EIO or ESTALE was taken
  as not made yet and the check that it is empty was skipped.
- **Fix:** The root is read, and only NotFound means there is none. Sibling uses that decide
  where free space is asked, which directories a refused datagen removes, whether a host shares
  a state root, and which file system --results is compared with now use try_exists.
- **Evidence:** faults::a_root_that_cannot_be_looked_at_is_not_empty fails each of the first
  five statx and openat calls on the root in turn. After: exit 1 naming the root, corpus
  unchanged. The overwriting itself was shown in the review; the test's run before the fix
  stopped earlier, at an error message without a path, which is fixed too.

## 39. A manifest's temporary file left by a failed write or a killed datagen made the next datagen refuse the root as not empty

- **Where:** runner/aeiou/src/payload.rs (replace_durably, temporary_age,
  remove_killed_manifests), datagen.rs
- **Found by:** Round 4 review of what aeiou does when the storage fails: a FUSE passthrough
  that fails chosen calls, strace's inject, and LD_PRELOAD, against the real binary. The
  killed-datagen case came from the s3hosts reviewer.
- **Defect:** A failed fsync or rename, or a kill, left .aeiou-dataset.json.tmp.PID. In a new
  root the next datagen was refused with no manifest for --resume to use. In an existing corpus
  the file stayed for good.
- **Fix:** A write that fails removes its temporary file. A leftover at least 60 s old is
  removed by the next datagen of that root, including resume, grow, shrink and settle. A younger
  one is left alone because another datagen may be writing it, and a new corpus beside it is
  refused with a message saying so.
- **Evidence:** faults::a_manifest_that_cannot_be_written_leaves_nothing and
  faults::a_killed_datagens_temporary_manifest_goes_with_the_next. Before: 1 entry left where 0
  is wanted, and 'is not empty (1 entries)'. After: pass.

## 40. Under io_uring one slow close held up every actor on the event loop

- **Where:** runner/aeiou/src/uring.rs (LoopIo::issue, the trace lane's close), backend.rs
  (last), run.rs (ActorState::give_up)
- **Found by:** Round 4 review of what aeiou does when the storage fails: a FUSE passthrough
  that fails chosen calls, strace's inject, and LD_PRELOAD, against the real binary. 16 actors
  on one loop with 50 ms closes.
- **Defect:** Close was called on the loop's own thread. A client that sends its data at close
  (NFS, FUSE) then blocked all other actors, inflated their latencies, and could make a timeline
  invalid for host lateness.
- **Fix:** The last reference's descriptor is closed by IORING_OP_CLOSE (Linux 5.6), and inline
  where the kernel lacks it. An earlier or inherited reference makes no call, as before. Trace
  lanes close the same way. No recorded decision for the inline close was found.
- **Evidence:** uring::tests::a_close_is_the_rings. Before: the close was not pending on the
  ring. After: pass, including the descriptor being gone and the kernel's error returned. End to
  end, a FUSE file system whose closes take 50 ms, 80 files by 16 actors on one loop, two runs
  each: 4.06 and 4.11 s before, 0.27 s after; mean write latency 67 to 90 ms before, 0.5 ms
  after; same fingerprint.

## 41. A run's text file rank-R.txt stopped at a write the storage refused, and nothing said so

- **Where:** runner/aeiou/src/main.rs (Tee, tee_to, run_cmd)
- **Found by:** Round 4 review of what aeiou does when the storage fails: a FUSE passthrough
  that fails chosen calls, strace's inject, and LD_PRELOAD, against the real binary. exit 0 with
  a 19-byte text file and no message.
- **Defect:** The error of each write to the text file was thrown away, and a failure of the
  first, held text ended the run with an error that named no file.
- **Fix:** The first refused write is kept and reported as a warning on stderr and as
  results.text_lost in the report. It does not fail the run.
- **Evidence:** faults::a_text_file_cut_short_is_said fails each of the run's writes in turn.
  Before: nothing on stderr. After: pass.

## 42. Several failed calls were reported with the wrong cause, or none

- **Where:** runner/aeiou/src/payload.rs (Manifest::read, NamespaceManifest::read), run.rs
  (dataset_manifest, prepare_namespaces, leftovers, settle), datagen.rs (write_share)
- **Found by:** Round 4 review of what aeiou does when the storage fails: a FUSE passthrough
  that fails chosen calls, strace's inject, and LD_PRELOAD, against the real binary.
- **Defect:** A manifest that could not be read was reported as missing, with advice to run
  datagen. --clean-namespaces gave a bare errno, and ended if a file was already gone. A short
  read of a file the run itself wrote blamed the corpus. A manifest failure at a claim named its
  dataset twice.
- **Fix:** Each message now says what failed and on which file. A file already gone counts as
  cleaned.
- **Evidence:** faults::a_failed_call_is_told_as_it_is checks each message. Before: it failed at
  the first check, the doubled name; the others were shown in the review. After: pass.

## 43. A datagen that ended because it could not write a manifest could not be resumed for a minute

- **Where:** runner/aeiou/src/datagen.rs (datagen: take_back, and the last manifests)
- **Found by:** Sweep of --grow and --shrink with each rename and fsync failed in turn, while
  fixing the bugs above.
- **Defect:** Its last manifest did not say the datagen had stopped, so --resume refused because
  another datagen might still be writing.
- **Fix:** A failure at the first manifest takes back what was written, as a start gate that
  does not open already did. A failure at the last manifest or the inventory leaves the manifest
  with nothing unfinished and marked stopped.
- **Evidence:** faults::a_datagen_that_failed_at_a_manifest_is_finished_at_once: every rename
  and fsync of a datagen and of a grow failed in turn, and the next command works at once.
  Before the fix the test stopped at the leftover of the previous bug; the refusal itself was
  shown by the sweep. After: pass.

## 44. A trace that closed one descriptor of an open and used another hung the run for ever

- **Where:** trace.rs (OpenInfo, index, check_root), run.rs (OpenTable), uring.rs (the loop's
  slots); REFERENCE 13
- **Found by:** A replay of a shell loop's strace (`echo hello > f`).
- **Defect:** The last close line of an open waited for every use of it in the file, one later
  on the same lane among them, so the lane waited for itself.
- **Fix:** A close waits only for the uses before it; the last use after it closes the
  descriptor, and the peak of open files counts the open until then. A trace that writes an
  object after its last close, or never closes it, is refused before the gate.
- **Evidence:** Passes after (a_close_waits_for_no_use_later_in_the_trace,
  an_object_left_open_to_the_exit_is_refused_before_the_gate); before: killed after 20 s under
  sync, exit None.

## 45. The digest dropped every call after an open's first close

- **Where:** digest.rs (event, late_of, Sink), export.rs (Late); builder REFERENCE 7
- **Found by:** The digest's sums per template against the export of the same trace: a shell
  loop's 8 writes were missing.
- **Defect:** An open was retired at its first close line, so what a duplicate or another
  process's copy did later was in the metrics and in no template.
- **Fix:** An open ends at the last line that names it: the exporter's first pass, or a cheap
  first pass over an exported file, says which opens are used after a close.
- **Evidence:** Passes after (a_digest_counts_the_calls_after_a_first_close); before: ops {close
  3, open 3} for {close 3, fsync 3, open 3, write 3}.

## 46. A file read and then renamed over was listed as created, and --clean-namespaces removed it

- **Where:** export.rs (learn, create), trace.rs (made, check_root, clean); REFERENCE 13
- **Found by:** A replay of an atomic replace: the run asked for the input's removal, then
  failed with ENOENT.
- **Defect:** Create() took every rename's destination and every mkdir's path, whatever an
  earlier call had shown there.
- **Fix:** A path seen before is not a create, an rmdir counts as seeing it, and the run skips a
  listed path that is an input or holds one. Item 60's CREAT opens are as they were.
- **Evidence:** Passes after (an_input_listed_in_creates_is_neither_refused_nor_removed,
  a_path_the_trace_found_there_is_no_create); before: creates held latest and old; the run
  refused the input as one it creates.

## 47. An eBPF capture's descriptors, working directories, and mappings kept a renamed file's old name

- **Where:** ebpf_text.rs (apply, renamed, real_dir)
- **Found by:** Random programs captured with eBPF against their own logs: 12 of 27 with renames
  differed, none without.
- **Defect:** The converter had no arm for rename: calls after a checkpoint published by a
  directory rename were placed under the old name and lost their opens.
- **Fix:** A successful rename (exchange too) moves every descriptor, directory, registered
  file, and mapping at or below the name; a file unlinked or renamed over moves no more. A
  directory gone since is resolved by the part still there.
- **Evidence:** Passes after (a_rename_moves_what_is_open_below_it); before:
  write(3</w/ck.tmp/part> for write(3</w/ck/part.0>.

## 48. A replay ordered an op by the name its open was made with alone

- **Where:** trace.rs, path_order; REFERENCE 13
- **Found by:** A log rotated under its writer, read by its new name in another lane.
- **Defect:** After a rename, writes through the old open and reads by the new name shared no
  path, so the read ran before the write.
- **Fix:** An op through an open is ordered on its file's name now as well, carried through the
  trace's renames.
- **Evidence:** Passes after (an_open_s_ops_are_ordered_by_its_files_new_name); before:
  posix-aio run failed, the read got 0 of 4096 bytes.

## 49. A mapping longer than its file made the replay refuse the application's own data

- **Where:** strace.rs (mmap), export.rs (mapping), trace.rs (LineOp::Read, index), run.rs
  (settle_line), uring.rs; REFERENCE 13
- **Found by:** A 10000-byte file mapped with 12288.
- **Defect:** The export held the mapping's read to its whole range, which a file may end inside
  of.
- **Fix:** The read is marked `mapped`, its ret stops at the size where the trace knows it, no
  input is held to it, and the run takes the bytes there are.
- **Evidence:** Passes after (a_mapped_read_past_the_files_end_replays,
  a_mapping_s_read_ends_at_the_files_end); before: ret 12288, 8192, 4096 for 12288, 50, 0,
  unmarked.

## 50. One object key with `..` or a leading `/` aborted a whole request log

- **Where:** objectlog.rs, pass
- **Found by:** Synthetic MinIO audit records with odd keys.
- **Defect:** Such a key reached the exporter's path check, an internal error with no line
  number, and nothing was exported.
- **Fix:** The request is left out and counted (`requests_key_not_a_path`), a listing's prefix
  too.
- **Evidence:** Passes after (a_key_that_is_no_path_is_left_out_and_counted); before: internal
  error: "b/../x" is not a normalized path under the root.

## 51. A GET range's end past the largest offset gave a negative length or aborted the log

- **Where:** objectlog.rs, place
- **Found by:** Synthetic records with `bytes=0-9223372036854775807` and one past it.
- **Defect:** The length was the end less the start plus one, unchecked, and an end that did not
  fit was an error for the whole log.
- **Fix:** Such an end is open-ended, an end before the start is no range (RFC 9110).
- **Evidence:** Passes after (a_range_s_end_past_the_largest_offset_is_open_ended); before:
  number too large to fit in target type.

## 52. aeiou-trace panicked on application text that looks like a call's end, and lost `strace -Y`'s lines

- **Where:** strace.rs (prefix, ret_split)
- **Found by:** Traces with flags -Y and with a program's own output mixed in.
- **Defect:** The return value was looked for before the call's `(`, so a slice ran backwards;
  `10<comm>` was not read as a process's number.
- **Fix:** The return is looked for after the `(`, and the name `-Y` prints is read past.
- **Evidence:** Passes after (text_that_only_looks_like_a_call_and_strace_y_are_read); before:
  panicked at strace.rs:1928: byte range starts at 13 but ends at 4.

## 53. A trace with CRLF line ends lost every unfinished call, unsaid

- **Where:** strace.rs, line
- **Found by:** A CRLF copy of a trace: 170 of 173 ops.
- **Defect:** Only the newline was cut off, so no line ended with `<unfinished ...>`.
- **Fix:** The carriage return is cut off too.
- **Evidence:** Passes after (crlf_line_ends_lose_no_call); before: the CRLF export lacked the
  read.

## 54. copy_file_range, sendfile, and splice moved positions the reader did not follow

- **Where:** strace.rs, copied
- **Found by:** A program that writes, copies, and writes again: the export's second write was
  at 4096, not 69632.
- **Defect:** The calls are not counted, as documented, but the later sequential reads and
  writes on their descriptors were placed as if they had not been made.
- **Fix:** Each descriptor given no offset is moved by what was copied, and its later calls
  carry their offsets.
- **Evidence:** Passes after (a_copy_moves_the_positions_it_uses); before: writes at 4096, 8192,
  ... for 69632, 74728, ....

## 55. Without -y, fchdir was ignored and later relative paths went to the old directory

- **Where:** strace.rs, call
- **Found by:** A hand-written trace without annotations.
- **Defect:** Only the annotation was read, never the descriptor table.
- **Fix:** The table's path is used; where there is none the directory is unknown, and what
  follows is skipped and noted.
- **Evidence:** Passes after (fchdir_without_annotations_moves_the_directory); before: b/t twice
  and again, for b/t, a/t.

## 56. DELETEs and listings of SDKs that add x-id to the query were left out

- **Where:** objectlog.rs, library_request
- **Found by:** Synthetic requests.jsonl records; the SDKs' habit is from knowledge, not a
  capture.
- **Defect:** A bucket listing and a DELETE were matched only with an empty query.
- **Fix:** `x-id` is dropped from the query before the request is named; other sub-resources are
  as they were.
- **Evidence:** Passes after (an_x_id_changes_no_request); before: no unlink for DELETE
  /b/k?x-id=DeleteObject.

## 57. An ftruncate did not make an unknown file size known

- **Where:** strace.rs, call
- **Found by:** Fuzzed traces whose replays failed with `expected 0 bytes, got 23`.
- **Defect:** A truncate by path set the size, an ftruncate only changed a known one, so later
  appends were placed from 0.
- **Fix:** It sets the size of a file under a root as truncate does.
- **Evidence:** Passes after (an_ftruncate_makes_an_unknown_size_known); before: appends placed
  from 0, not at 100 and 123.

## 58. The eBPF source printed openat2's mode and resolve in a form the reader did not know

- **Where:** ebpf_text.rs (args, sqe), strace.rs
- **Found by:** One program under both sources; io_uring's OPENAT2 the same, from a random
  io_uring program.
- **Defect:** `mode=0o644, resolve=0x0`: the mode was lost and every openat2 noted as `resolve
  0x0`.
- **Fix:** Both print as strace does (`0644`, `0`), and the reader takes an older capture's
  `0x0` as none.
- **Evidence:** Passes after (ebpf_text.rs's unit tests, their old text corrected); before: the
  unit test asserted the wrong text; captures noted openat2:resolve 0x0.

## 59. A file name holding `) = ` lost its open

- **Where:** strace.rs, ret_split
- **Found by:** Fuzzed names under both sources.
- **Defect:** The last `) = ` of the line was taken for the call's end, one inside the return's
  path.
- **Fix:** Of several, the one outside every string and annotation is the call's.
- **Evidence:** Passes after (a_name_that_holds_a_return_value_keeps_its_open); before: an extra
  synthesized open.

## 60. Names that are not UTF-8 were merged into one file

- **Where:** strace.rs (name_text, under), ebpf_text.rs (str_of)
- **Found by:** Files a\377 and a\376.
- **Defect:** Each bad byte became the same replacement character.
- **Fix:** A bad byte is written `\xff`, in its hex, and the names are counted
  (`names_not_utf8`).
- **Evidence:** Passes after (names_that_are_no_utf_8_stay_apart); before: both names a\ufffd,
  no note.

## 61. Every eBPF capture of libaio said it had a context without requests

- **Where:** strace.rs, io_setup
- **Found by:** A random libaio program captured with eBPF.
- **Defect:** That source prints where io_setup put the context, not the context, so no
  io_submit ever matched it.
- **Fix:** Only a context printed as strace does, in brackets, is noted.
- **Evidence:** Passes after (an_io_setup_of_an_ebpf_capture_is_not_a_context_without_requests);
  before: not run on the unfixed build; captures by the old binary show
  aio_contexts_without_io_submit: 1.

## 62. --clean-namespaces deleted another workload's dataset, and anybody's files

- **Where:** runner/aeiou/src/run.rs, prepare_namespaces, mark_namespaces; main.rs, what it
  prints and when it marks
- **Found by:** Following QUICKSTART's first dataset at a root, then an IO500 case at the same
  root.
- **Defect:** A namespace whose root is --root itself took another abstract's complete dataset
  for a leftover. The refusal named it and offered the one flag that deletes it; the line after
  said `namespace root / emptied`.
- **Fix:** Every root is judged before anything is deleted. A root holding, at any depth, a
  dataset's or a state's manifest that is not this workload's is never emptied, nor is one with
  no sign that a run of aeiou wrote there; the refusal names what it found and offers a root of
  its own first, the flag second. Rank 0 marks each root before the gate
  (.aeiou-namespace.started), so a run that dies leaves the sign. Links are not followed;
  buckets are judged by key. The emptied line gives the real place.
- **Evidence:** clean_namespaces_deletes_only_what_runs_wrote and
  a_run_that_dies_leaves_its_roots_to_be_emptied failed with the binary of main and pass now;
  the bucket cases in tests/object.rs pass against MinIO.

## 63. A state run from an empty root could never be reset

- **Where:** runner/aeiou/src/state.rs, mark, put_empty, empty_state; main.rs, the order of
  marking and the clocks; coord.rs, others_checked
- **Found by:** Running a state workload with no history, then the datagen its report names.
- **Defect:** The run marked an empty root dirty and left no manifest beside the mark, so
  datagen refused the root as unknown and the next run as dirty.
- **Fix:** The empty state's manifest is written before the dirty mark: by each host on a root
  of its own, by rank 0 alone on a shared one, where the others learn by a link that it is
  shared. The first form left a temporary file, since a rename between two links of one file
  does nothing; the test found it.
- **Evidence:** a_run_from_an_empty_root_is_reset, one host, two on a shared root, and two on
  their own, twice each: failed before, passes after.

## 64. aeiou-launch could not start a run on user@host

- **Where:** runner/aeiou-launch
- **Found by:** Launching with user@host, and with a host file written on Windows.
- **Defect:** The coordinator's address was user@host:PORT, which no rank can resolve; a host
  file with CRLF line ends gave hosts whose names end in a carriage return.
- **Fix:** The user part is left out of the coordinator's address and of %h, and the carriage
  return is dropped.
- **Evidence:** Two new tests in test_launch.py failed on the old script and pass on the new
  one.

## 65. A failed datagen did not say how to go on

- **Where:** runner/aeiou/src/datagen.rs, go_on and the settle message
- **Found by:** A datagen into a full tmpfs, then --settle at once.
- **Defect:** A stopped datagen names --resume and --settle, a failed one named neither, nor
  said that its manifest could not be written. --settle then spoke of a process to stop where
  none ran.
- **Fix:** A failure names both commands, and says so when the last manifest could not be
  written. --settle of a manifest that handed out nothing says that this is what the manifest
  shows.
- **Evidence:** a_failing_datagen_host_fails_the_others_with_its_reason and
  a_failed_datagen_whose_manifest_cannot_be_written_says_so failed before, pass after.

## 66. The report did not say that its percentiles are the lower edges of buckets

- **Where:** runner/aeiou/src/run.rs, LatHist::quantile and write_report; aeiou(1); REFERENCE 12
- **Found by:** Comparing the report's p50 with latencies known from outside.
- **Defect:** A latency percentile is its bucket's lower edge, up to a fifth under the true one,
  and nothing said so.
- **Fix:** The latency header and aeiou(1) say it, and no percentile is printed above the
  maximum. How one is computed does not change.
- **Evidence:** a_percentile_is_never_over_the_maximum_and_says_what_it_is: failed before,
  passes after.

## 67. A wrong --param value was refused without its name, and one that leaves nothing to do in silence

- **Where:** runner/aeiou/src/eval.rs, keep_int; builder/aeiou/params.py; lib.rs, did_nothing
- **Found by:** Typing --param batch=32K, batch=abc, steps=0.
- **Defect:** The refusal was the JSON pointer of the expression that read the parameter. A
  batch or a step count of 0 ran, read nothing, and exited 0 with no word.
- **Fix:** The refusal names the parameter, its kind, and the value, in both tools. A run or dry
  run that has no op, or no read and no write, says so in a WARNING line; nothing is refused
  where the abstract declares no bound.
- **Evidence:** a_workload_left_nothing_to_do_is_told failed before, passes after; the parameter
  tests of cases.rs and test_params.py pass. Three existing assertions that held the old wording
  were changed: two in golden.rs, one in test_builder.py.

## 68. Fourteen messages that sent a person the wrong way, or came too late

- **Where:** main.rs, results.rs, run.rs, datagen.rs, dryrun.rs, emit.rs, eval.rs, capture.rs,
  aeiou_trace.rs, aeiou-launch, nodes.py, builder.py, describe.py, aeiou-abstract(7),
  aeiou-catalog(1)
- **Found by:** The first-use journeys, one mistake at a time.
- **Defect:** Examples: a fingerprint cut short in a paste was refused only after the whole run;
  --results DIR/ made the run's directory beside what was meant; dry-run --gpu printed an open's
  flags as the runner's own bits; a mistyped command under strace left a capture directory that
  is then taken; a compute of 0.323 computed nothing.
- **Fix:** Each is refused at once or says what to do; the commit lists them.
- **Evidence:** a_mistake_is_refused_before_the_run_and_by_its_cause and
  a_mistyped_command_takes_no_directory_and_a_relative_root_is_said failed before, pass after;
  new cases in coord.rs, cov_c1.rs, test_builder.py, test_describe.py, and test_launch.py pass.
  test_kits.py held the hexadecimal flags of two opens and now holds their names.

## 69. QUICKSTART's first run failed for a user who is not root

- **Where:** QUICKSTART.md, step 3
- **Found by:** Pasting the block as an ordinary user.
- **Defect:** Step 3 drops the caches, which needs root; the page said so only three paragraphs
  below the block.
- **Fix:** The block says it, with the sudo line that finds the binary and --no-drop-caches.
- **Evidence:** By reading; the_guides_commands_have_every_value_they_need passes.

## 70. No shipped page said what the lines of a run's report mean

- **Where:** man/aeiou.1.md, THE RUN'S REPORT; the last section of every page
- **Found by:** Looking up step delay, stall/take, io-time, and tasks peak in the tarball's
  pages.
- **Defect:** The terms were in no page, and the pages cited files by path that the tarball does
  not hold.
- **Fix:** Aeiou(1) gives each line's meaning and unit, and every page that cites such files
  says they are in the repository, with its address.
- **Evidence:** tests/man.rs and test_man.py pass.

## 71. aeiou-trace digest called a checkpoint renamed over the last one kept, written once

- **Where:** runner/aeiou/src/digest.rs, renamed, bulk_of
- **Found by:** Capturing a program that saves ckpt.tmp, syncs it, and renames it over ckpt,
  four times.
- **Defect:** The file a rename replaces is another template's, so the save's site did not see
  it: retention kept, rewrite new_names.
- **Fix:** Such a site's rewrite is `replaced`, with how many names and how often, and its
  retention `keeps` 1. It is no evidence against a checkpoint.
- **Evidence:** The same capture with main's tool: kept, new_names; now: keeps 1, replaced (1
  path, 3 times). A new case in the digest's unit test passes. No golden of tests/digest moves;
  no committed file holds the old verdict.

## 72. An endpoint of the config file for a name the abstract lacks was refused without its layer

- **Where:** runner/aeiou/src/main.rs, placed_by; aeiou-config(5)
- **Found by:** aeiou-config(5) against behaviour, statement by statement.
- **Defect:** The page says that a refused layered option names its layer, and that one the
  abstract cannot use is passed over. Neither held for endpoint.
- **Fix:** The refusal names the layer. A placement stays refused, since passing it over would
  put data elsewhere, and the page says so.
- **Evidence:** A new case in tests/options.rs passes.

## 73. aeiou-trace blamed --root where --exclude or --instance-root had left every call out

- **Where:** runner/aeiou/src/strace.rs, nothing_counted, and its three callers
- **Found by:** aeiou-trace's options one by one.
- **Defect:** With a right --root and --exclude '*', or a process id that is not in the trace,
  the advice was to check --root.
- **Fix:** The message names the options given that leave calls out.
- **Evidence:** nothing_counted_is_a_failure_naming_why_and_writes_nothing: its new cases failed
  before, pass after.

## 74. contest.py took an earlier contest's report for its own aeiou arm's

- **Where:** workloads/benchmarks/io500/kit/contest.py, preflight; QUICKSTART.md
- **Found by:** Reading run_arm, then two contests in one directory with stand-ins.
- **Defect:** The output directory is meant to be used again, as the rebuilt IO500 is kept in
  it, and the arm's report was the first that a glob of run-*/report.json gave: the earlier
  contest's or this one's.
- **Fix:** A directory that holds an earlier contest's rounds is refused before any arm, with
  the other checks.
- **Evidence:** test_contest_runs_every_arm_and_reports_them: a second contest in the directory
  ran before, is refused after; the 17 contest tests pass.

## 75. --clean-namespaces removed a dataset whose place was spelled another way

- **Where:** run.rs, prepare_namespaces and leftovers; endpoint.rs, resolved; REFERENCE 4
- **Found by:** A dataset inside an output namespace's directory, the two endpoints spelled
  eight and four ways.
- **Defect:** The places kept were compared as written, so a dataset given by a relative path,
  through a symbolic link, or with a .. matched nothing and was deleted (300 files of 300). The
  comparison of dataset roots took a .. after a link lexically.
- **Fix:** Places are compared as the file system resolves them, each entry of the root by where
  it is or, for a link, where it leads.
- **Evidence:** a_dataset_inside_an_output_root_is_kept_however_the_places_are_spelled: failed
  before (2 entries, the dataset one of them), passes after.

## 76. --clean-namespaces deleted an S3 dataset whose endpoint had an empty component

- **Where:** object.rs, Store::open and full; REFERENCE 16
- **Found by:** The same with s3://BUCKET/job//ds, listing the bucket after the run.
- **Defect:** A key drops an empty component of the prefix and the names compared kept it: the
  dataset was deleted, and a namespace spelled so was refused as still there after its DELETE.
- **Fix:** The prefix loses its empty components when the store is opened.
- **Evidence:** endpoints_in_one_bucket_share_its_keys, three spellings added: the dataset's
  object was gone (404) before, passes after.

## 77. --results judged a relative root not made yet by the file system of /

- **Where:** results.rs, probe_apart
- **Found by:** Reading every place that compares or walks up a path, after the two above.
- **Defect:** The nearest existing directory above new/data was searched to the empty path and /
  taken, so results on the storage under test could pass or good ones be refused.
- **Fix:** The search starts from the absolute path.
- **Evidence:** one_file_system_is_refused_another_passes_and_an_object_store_is_not_probed: /
  before, the working directory after.

## 78. A settled shrink on S3 kept a short file as a whole one

- **Where:** datagen.rs, datagen (the names taken off `present`)
- **Found by:** A shrink of a TFRecord corpus killed after its first write, settled, compared
  object by object with a fresh corpus.
- **Defect:** The shrink's new last file, short, was found present by the settle and counted
  whole: a complete manifest over an object of 61221 bytes for 71321.
- **Fix:** The last file of the count the change was going to is written again too.
- **Evidence:** a_shrink_settled_at_the_old_count_writes_the_short_file_whole_again: one object
  short before, the corpus equal after.

## 79. A store that does not answer held a stopped host for ever

- **Where:** object.rs, issue, block, block_until, abort_dropped, put_parts; uring.rs;
  datagen.rs; main.rs; REFERENCE 16
- **Found by:** A proxy that takes a request and never answers, then Ctrl-C or the other host's
  end.
- **Defect:** Under --s3 blocking and in every datagen the thread waiting for an answer looked
  at nothing else, so a stop did not end the host; an abort of an upload was waited for without
  a bound.
- **Fix:** An op's request is dropped when the run is stopped; any other has 10 s from the stop;
  the aborts 10 s in all. No request gets a deadline of its own.
- **Evidence:** a_stop_ends_a_host_whose_store_does_not_answer: a held read and part stayed
  until killed at 60 s before; reads, parts, and listings under both APIs, rank 0 gone, and a
  datagen's file and part end after.

## 80. A completion whose answer was lost failed the run though the object was made

- **Where:** object.rs, done_before, RangedService, Upload::finish, send_parts; REFERENCE 16
- **Found by:** A proxy that passes the CompleteMultipartUpload on and drops its answer, or
  answers 500.
- **Defect:** The completion sent again is answered 404 NoSuchUpload, since the first was done,
  and the op or the datagen failed; an answer cut in its body was not sent again at all.
- **Fix:** After a 404 to a second sending the object is looked at and taken when it is this
  upload's: its size, its parts, a date not before the upload was begun.
- **Evidence:** a_completion_whose_answer_was_lost_is_done: NoSuchUpload before; reset, 500, and
  a cut body pass after under both APIs and in a datagen, and an older object of the name still
  fails.

## 81. A capture waiting for the other ranks could not be stopped

- **Where:** capture.rs, finish and waited; aeiou-trace(1)
- **Found by:** Four SIGINT and a SIGTERM to a rank whose command had ended.
- **Defect:** Its record written, a rank waited for the others with every signal caught and none
  looked at, and said nothing.
- **Fix:** It says what it waits for after a second; a signal ends the wait, its own capture
  whole and the set incomplete with the reason. A rank told the set is incomplete says so and
  exits 1.
- **Evidence:** a_signal_ends_a_rank_s_wait_for_the_others, on rank 1 and rank 0: alive after
  five signals before (review's script), ends after.

## 82. A writer's panic, or a thread that could not start, hung the datagen on every host

- **Where:** datagen.rs, the write phase, write_share, thread_in; state.rs, Work::each;
  project.rs; formats.rs; REFERENCE 5
- **Found by:** A DeleteObjects answer that panics object_store, on two hosts; and prlimit
  --nproc (the races review).
- **Defect:** The panic waited in the thread scope for the progress and the stop watch, which
  end only when told after the writes, so the host stayed and the others with it. A thread the
  host's limit of tasks refuses is such a panic.
- **Fix:** The threads are told however the scope is left, a panic is the host's error with its
  message, and a thread that cannot be started is an error naming ulimit -u and pids.max.
- **Evidence:** a_writers_panic_ends_a_datagen_on_every_host, and
  a_datagen_that_cannot_start_a_thread_fails_on_every_host at each of the first eight threads
  and on two hosts: hangs before (both reviews' scripts), pass after.

## 83. Hosts pointed at different object stores were not told apart

- **Where:** object.rs, server; run.rs, host_facts; main.rs; REFERENCE 12
- **Found by:** Two hosts with two AWS_ENDPOINT_URLs.
- **Defect:** They ran as one without a word, and rank 0's report named its own server for every
  host.
- **Fix:** Each host's facts carry its server and region, and rank 0 prints them by rank when
  they differ. Not refused: a gateway a host may serve one store.
- **Evidence:** hosts_whose_servers_differ_are_reported: no such line before (review's script),
  passes after, and none when they are one.

## 84. A short run under a shared SQPOLL thread could fail at its start

- **Where:** runner/aeiou/src/uring.rs, Gate and run
- **Found by:** Reading every descriptor passed between threads, then short io_uring runs with a
  shared SQPOLL thread: 7 of 140 failed (review area races, finding 2).
- **Defect:** Loop 0 published its ring as a bare descriptor number. When its few ops ended, the
  ring was closed before a later loop had built its own ring attached to it, and the setup
  failed with EINVAL, or ENXIO where the number was another file's.
- **Fix:** The gate holds a duplicate descriptor of loop 0's ring until every loop has ended.
- **Evidence:** uring::tests::a_ring_is_there_to_attach_to_after_loop_0_has_ended failed with
  'No such device or address' before, passes after. Whole aeiou test package: 1102 run, 1099
  passed; the 3 that failed need the user's sudo password (capture_ebpf ... as_root).

## 85. A capture stopped before its command started waited for ever

- **Where:** runner/aeiou/src/capture.rs, spawn_held
- **Found by:** Following each pipe end across the fork (review area races, finding 3).
- **Defect:** The held child kept its own copy of the write end of the pipe it reads, so when
  the tool closed its end to let the child go unrun, the read never ended and the tool waited
  for the child for ever.
- **Fix:** The child closes its copy of the write end first.
- **Evidence:** capture::tests::a_held_command_let_go_unrun_ends failed before ('still there 10
  s after its pipe was closed'), passes after. Whole aeiou test package: 1102 run, 1099 passed;
  the 3 that failed need the user's sudo password (capture_ebpf ... as_root).

## 86. A thread the kernel refused was a panic, or a run that never ended

- **Where:** run.rs (instances and their start gate, the pool of a parallel, loader workers,
  trace lanes and submit members, timeline lanes), uring.rs, aio.rs, coord.rs, main.rs, space.rs
- **Found by:** Running under a lowered RLIMIT_NPROC (review area races, finding 1).
- **Defect:** Every thread start in a run panicked on a refusal (exit 101), and threads already
  started waited for the missing one at a barrier, a start gate or an open, so the run hung.
- **Fix:** A refusal is an ordinary error that names ulimit -u, pids.max and kernel.threads-max,
  sets the abort flag and stops every host. The start gate can be called off, and the space
  check goes on with the threads it gets.
- **Evidence:** Limits a_thread_the_kernel_refuses_ends_the_run_and_names_the_limit: against the
  old binary, libaio still running after 20 s four times and exit 101 everywhere else; after the
  fix it passes on five documents and on two hosts. Whole aeiou test package: 1102 run, 1099
  passed; the 3 that failed need the user's sudo password (capture_ebpf ... as_root).

## 87. A trace's submit members were in no count of its threads

- **Where:** limits.rs, trace.rs (TraceFile::members), run.rs (trace_group)
- **Found by:** A run of 600 threads that the limits line called 6 (review area races, finding
  4).
- **Defect:** A member of a submit has a thread of its own under a blocking backend, but the
  limits check, the report's threads and their peak counted the lanes alone; the check also left
  out the actor's own thread.
- **Fix:** The check counts the actor, the lanes and every lane's widest submit; the report
  counts the members started.
- **Evidence:** Limits the_estimate_holds_a_trace_s_submit_members: 2 for 63 before, 63 after,
  and 70 threads started in the report. Whole aeiou test package: 1102 run, 1099 passed; the 3
  that failed need the user's sudo password (capture_ebpf ... as_root).

## 88. Rank 0 passed a run it had told the other hosts was interrupted

- **Where:** coord.rs, Server::end; main.rs
- **Found by:** Signals to two-host runs near their end: in 314 interrupted runs, 3 ended with
  rank 0 at exit 0 and rank 1 failed with 'rank 0: interrupted'.
- **Defect:** A signal, or another host's end, between the run and rank 0's verdict sent Stop to
  every host, which failed; rank 0 then wrote a passing report and exited 0.
- **Fix:** Server::end looks, under its lock, at whether a failure came first, and gives it to
  rank 0 as the run's error: one verdict on every host.
- **Evidence:** coord::tests::a_run_stopped_before_its_verdict_fails_on_every_host: rank 0 Ok,
  rank 1 Err before; the same on both after. 214 more interrupted two-host runs after the fix:
  none with two verdicts. Whole aeiou test package: 1102 run, 1099 passed; the 3 that failed
  need the user's sudo password (capture_ebpf ... as_root).

## 89. a timeline's sums wrapped past 2^63-1, and a store took a size below 0.

- **Where:** runner/aeiou/src/vm.rs, schema/README.md section 1
- **Found by:** An independent interpreter written from the documents, and random and mutated
  documents run through both checkers and the walk.
- **Defect:** What a cache holds, what a waiting store needs, a resource's units in use, a
  count's total and a cat's length were plain 64-bit sums, so a resource of capacity 2^63-1 was
  granted to two lanes at once, a store of size -5 let more into a cache than its capacity, and
  a compute with its recompute saturated in silence.
- **Fix:** Each sum is checked, or compared so that it cannot wrap, and refused by name; merged
  tallies saturate.
- **Evidence:** The new test
  tiers::a_timelines_sums_are_checked_and_a_store_has_no_negative_size failed before (the
  document walked) and passes. A tiered KV dry run at 10 sessions a copy, four interleaved runs
  each, takes 4.45 to 5.13 s of CPU before and 4.62 to 4.95 s after, with the same output.

## 90. a count in a document could panic the process or take memory without end.

- **Where:** runner/aeiou/src/{ast,vm,dryrun,pattern,seq,validate}.rs, schema/check.py,
  schema/README.md
- **Found by:** An independent interpreter written from the documents, and random and mutated
  documents run through both checkers and the walk.
- **Defect:** An array's or key range's count, a chunk's blocks, and a pattern's width went
  straight to a reservation or to format!, which panicked or aborted; a cache's count, a
  resource's count, and a timeline's parallel width grew until the process was killed; a dry run
  listed every instance before it walked one.
- **Fix:** Each has a limit (2^24 items, 2^20 members or lanes, a width of 255), refused with
  the limit and the value, by both checkers where the document shows it and by the walk where it
  is computed; the dry run finds an instance from its number.
- **Evidence:** Before: capacity overflow, memory allocation of 17592186044416 bytes failed, and
  of 6442450944 bytes. bounds.rs's four tests and five cases of test_checkers.py failed before
  and pass.

## 91. a key written with a JSON escape passed the clock rule and the version rule.

- **Where:** runner/aeiou/src/ast.rs
- **Found by:** Mutated documents through both checkers.
- **Defect:** The parser looked for clock, hosts, permute and the like in the document's text
  before it ran the passes that judge them, so a key with a JSON escape (cl\u006fck) skipped the
  clock rule and the version rule.
- **Fix:** A text with a \u escape runs every pass.
- **Evidence:** bounds::an_escaped_key_is_the_key_it_spells, seven words, failed before and
  passes.

## 92. a negative `repeat` or `answered` count walked none, silently.

- **Where:** runner/aeiou/src/vm.rs
- **Found by:** An independent interpreter written from the documents, and random and mutated
  documents run through both checkers and the walk.
- **Defect:** A read's or write's repeat below 0 and an answered's count below 0 were taken as
  0, where an array's or a key range's is refused.
- **Fix:** Refused by the walk by name; 0 is still none.
- **Evidence:** bounds::a_negative_repeat_is_refused_and_one_of_0_is_none failed before (the dry
  run succeeded) and passes.

## 93. three expressions passed both checkers whatever their kind.

- **Where:** schema/check.py, runner/aeiou/src/validate.rs, schema/README.md (V27)
- **Found by:** The review found two; a test that walks the schema for every expression found
  the third.
- **Defect:** A cache's evict when, an answer's plan, and a phase's name were judged by neither
  checker's kind rule, so a string for a condition passed the check and failed the walk.
- **Fix:** Both checkers judge them, with one wording.
- **Evidence:** builder/tests/test_kinds.py puts a string and a float at every place the schema
  has an expression and holds the two checkers to one refusal; it failed on those three before
  and passes. The checkers agree on all 26 committed abstracts.

## 94. `ceil_div` refused -2^63 whatever it was divided by.

- **Where:** runner/aeiou/src/vm.rs
- **Found by:** An independent interpreter written from the documents, and random and mutated
  documents run through both checkers and the walk.
- **Defect:** ceil_div negated its first operand, so -2^63 was refused whatever it was divided
  by.
- **Fix:** It divides and rounds up, and refuses only -2^63 by -1.
- **Evidence:** bounds::ceil_div_of_the_least_integer failed before and passes. One case of
  golden.rs asserted the refusal of -2^63 by 1; it asserts that by -1 now.

## 95. a dataset's projection walked every file of one size, and called it the walk of the ops.

- **Where:** runner/aeiou/src/{project,eval,lower,main,dryrun}.rs, runner/REFERENCE.md
- **Found by:** Dry runs of a dataset of 2^40 samples of one size.
- **Defect:** The projection summed every file even where one size was given, and the dry run
  called it walking ops while aeiou run said nothing; a run whose constraint had read the
  projections summed them again after the run.
- **Fix:** One size is a product; drawn sizes are still summed one by one, under a line of their
  own every 10 s; a model's projections are summed once.
- **Evidence:** 2^40 files of one size: no end in 15 s before, 7 ms after. 1.5e9 lognormal files
  print 'summing the sizes of dataset `d`, 10 s, 132998144 of 1500000000 so far'. Two tests of
  bounds.rs.

## 96. the schema gave an actor's default count as `gpus`; it is `replicas`.

- **Where:** schema/abstract-ast.schema.json, runner/aeiou/src/vm.rs
- **Found by:** Reading the schema against the walk.
- **Defect:** The schema gave gpus as an actor's default count; it has been replicas since
  contract 0.32.
- **Fix:** The schema's default and the comment corrected.
- **Evidence:** A test in test_checkers.py holds the schema's default to the instances the
  runner walks where tp is 4.

## 97. the reference left out what a second implementation of the draws needs.

- **Where:** runner/REFERENCE.md section 2, schema/README.md, builder/REFERENCE.md
- **Found by:** Writing the independent interpreter: what it needed and the documents did not
  state.
- **Defect:** The hashes' seeds and encodings, the words, the distributions, the permutation's
  round, and the op kinds were not stated, and five sentences were untrue (consume's batch
  frame, zipf's law, no clock in the schema, the rules both checkers enforce, namespace roots
  inside a dataset at the top of the root).
- **Fix:** The definitions written as paragraphs that open with Exactly; the sentences
  corrected.
- **Evidence:** The interpreter of the next entry uses those definitions and gives the runner's
  fingerprints.

## 98. a run listed the sub-actors of a wide `parallel` or `loader` before anything refused them.

- **Where:** runner/aeiou/src/{limits,run}.rs, runner/REFERENCE.md
- **Found by:** Looking for siblings of the count bug in aeiou run.
- **Defect:** A loader of 10^12 workers aborted aeiou run (memory allocation of 48000000000000
  bytes failed), and so did the count of threads before the gate for a wide loader or parallel.
- **Fix:** The limits before the gate refuse a parallel or loader of more than 2^20 sub-actors
  at once, and a workers x prefetch past 2^63-1, by name.
- **Evidence:** bounds::a_run_of_more_sub_actors_than_a_host_starts_is_refused_before_the_gate,
  four documents under two backends; the unfixed binary aborts on two of them.

## 99. read_delay.c delayed a pipe or a socket that got a stored file's descriptor

- **Where:** workloads/kvcache/lmcache-local-disk/kit/read_delay.c, opened() and new close();
  captures/agentx-mp/read-delay/capture.toml
- **Found by:** Running the library under a script that writes and closes a file under a root,
  then reads a pipe.
- **Defect:** A descriptor opened under a root stayed marked until a read, so a chunk stored and
  closed left its mark, and the first read of the pipe, eventfd, or socket given that number
  next slept and was counted as a file.
- **Fix:** The library interposes close and forgets the file there. The captures made with the
  old library say so; how many of their reads were hit was not recorded.
- **Evidence:** The kit's read_delay test reads a pipe on a written file's descriptor: 0.2 s
  before, under 0.1 s after.

## 100. a prompt trace with a null session, node, or start time was read as valid

- **Where:** workloads/kvcache/lmcache-local-disk/kit/prompt_trace.py, _check()
- **Found by:** Reading the format's rules against the checks, then a trace with each null.
- **Defect:** The format says the three cannot be null, but nothing checked: a null session or a
  null start on a session's only request passed, and a null node ended in a TypeError with no
  line.
- **Fix:** Each is refused with its line, as every other break of the format is.
- **Evidence:** Three cases added to
  test_a_prompt_trace_that_breaks_the_format_is_refused_with_its_line, all failing before;
  test_session_trees.py 37 passed.

## 101. aeiou-build judged each abstract three times and more

- **Where:** builder/aeiou/validate.py validate, op_counts; builder/aeiou/params.py load;
  schema/check.py Check.kind (elem)
- **Found by:** A profile of aeiou-build on the KV generator (RC4 performance review)
- **Defect:** A build checked an abstract as it was made, again for the op counts it prints, and
  again for each case it locked; every use of an element of a parameter array read the whole
  array for its elements' kind; every parameter file built its schema's validator anew.
- **Fix:** A document found valid is remembered by the hash of its JSON for the process's life
  (a refused one is judged each time); an array's kind is read once a check; the parameter
  files' validator is made once.
- **Evidence:** test_a_document_is_checked_once failed (1241 elements read of a 60-element
  array) and passes. aeiou-build of lmcache_local_disk_tiered.py, user CPU, two runs each: 67.4
  and 53.7 s before, 38.2 and 34.5 s after; the two trees of outputs identical by diff -r.
  Python area tests: 582 passed, then 418 passed after the params.py part.

## 102. every op of a trace woke every lane waiting on its tables

- **Where:** runner/aeiou/src/run.rs OpenTable, PathOrder; runner/aeiou/src/uring.rs TraceInst,
  step_lane, lane_finish; new runner/aeiou/src/waits.rs
- **Found by:** A trace replay timed with 0, 64 and 256 lanes waiting for one late file, and
  strace counts of futex calls (RC4 performance review)
- **Defect:** Waits for an open, for a descriptor's last use, and for path order shared one
  condition variable (one parked list on the loops), and every op woke them all: a futex call an
  op with nobody waiting, a storm with many.
- **Fix:** A lane parks under the one event it needs and the op that brings it wakes it and no
  other; condition and parking, change and taking out, are under one lock; an abort is still
  seen every 50 ms.
- **Evidence:** a_waiting_lane_is_woken_once_and_not_by_every_op failed (28,103 wakes for 13
  waiting lanes and 3,000 ops) and passes under sync, io_uring and libaio. 100,000 reads with 64
  lanes waiting, sync: 39.5 and 28.4 s before, 0.88 and 1.10 s after; control with none waiting
  0.53 to 0.66 s for both.

## 103. a digest's table of a template's lanes was read from the start at every call

- **Where:** runner/aeiou/src/digest.rs Template::count, saves_of
- **Found by:** A digest timed on traces of 20, 80 and 160 thousand lines with a task a file,
  then sampled (RC4 performance review)
- **Defect:** The call's lane and op kind were looked for in a list of all lanes, and a write's
  lane in its burst's, so the time was quadratic in the tasks.
- **Fix:** Both are looked up by a hash; the lists, and so the document, are as they were.
- **Evidence:** a_call_looks_up_its_lane_and_never_walks_the_lanes failed (49,800 entries looked
  at for 100 lanes, 799,200 for 400) and passes. 160,000 lines: 13.2 and 13.8 s user before, 3.2
  and 4.3 s after, the documents identical by cmp; also identical on a 200,000 line trace of 32
  lanes.

## 104. each random temporary name was a template of its own in a digest

- **Where:** runner/aeiou/src/digest.rs split_tmp, Digester::split_seen, Field;
  builder/REFERENCE.md section 7; man/aeiou-trace.1.md
- **Found by:** A digest of files written under Python tempfile names and renamed (RC4
  performance review)
- **Defect:** Tmp and eight random characters were split at their digits, so each name was a
  template: 34 KB of memory and 1.8 KB of document each, and no site.
- **Fix:** The eight characters are one field of kind text, tmp{a:s8}, once a second name
  differs from the first there in more than its numbers; the first one's template becomes the
  template of all.
- **Evidence:** a_temporary_name_is_one_field_once_a_second_is_seen failed (205 templates) and
  passes (6). 20,000 names: 688 MB and 36.9 MB of document before, 84 MB and 10 KB after. The
  digest corpus's goldens are unchanged, and no file under workloads/ or the tests holds a name
  of the shape.

## 105. dry-run --gpu walked every instance on one thread and held its lines until the end

- **Where:** runner/aeiou/src/dryrun.rs Filter, Lines, run_ordered, write_report;
  runner/aeiou/src/main.rs dry_run; man/aeiou.1.md; runner/REFERENCE.md section 1
- **Found by:** dry-run timed with and without --gpu, and its memory against the lines printed
  (RC4 performance review)
- **Defect:** --gpu forced one thread for the walk of all instances while the last line gave the
  threads asked for, and every line was kept in memory until the walk was over.
- **Fix:** The instance is walked alone and its lines written as they are walked; the report is
  of it alone and says so (its part of the fingerprint). --ranks, --metrics, --metrics-json,
  --emit-trace and --instances still walk every instance, on every thread. The threads printed
  are those that walked.
- **Evidence:** a_dry_run_of_one_instance_walks_it_alone failed (6 instances reported on 3
  threads) and passes; a_dry_runs_lines_go_out_as_they_are_walked is new with the fix. jpeg-50m,
  20 replicas: 6.3 and 6.7 s before, 2.8 and 2.3 s after. unet3d-h100, 2.5 million lines: 935 MB
  before, 16 MB after, the lines identical by diff.

## 106. a dry run resolved its parameters again at each place it prints the run's scale

- **Where:** runner/aeiou/src/eval.rs scale_of (removed); runner/aeiou/src/main.rs, its callers;
  runner/aeiou/src/validate.rs Checker::kind (elem)
- **Found by:** A profile of a small dry-run of agentx-tiered whose walk took 36 ms of 2 s (RC4
  performance review)
- **Defect:** scale_of resolved the whole parameter set and judged the whole abstract against it
  at each use, and the checker read a whole parameter array for its elements' kind at every use
  of one of them.
- **Fix:** The resolved set's own scale is used; a run resolves again only where the storage
  reports a parameter; an array's kind is read once a check.
- **Evidence:** a_dry_run_resolves_its_parameters_once failed (8, not 1) and passes;
  an_arrays_kind_is_read_once failed (20,000 elements read, not 500) and passes. The small
  dry-run: 2.45, 2.26, 2.18 s before, 0.89, 1.08, 1.02 s after, its output the same.

## 107. aeiou-build gave a second class's script the first class's shared module

- **Where:** builder/aeiou/cli.py, _run_script and main
- **Found by:** Reading the plain mode's import path, then building three scripts of two classes
  in one call
- **Defect:** A class's lib/ stayed on the import path and its modules stayed imported for the
  scripts after it, so a script of another class with a shared module of the same name was built
  from the first class's.
- **Fix:** Each script sees only its own class's lib, and what an earlier script imported from
  its lib is cleared (_importing_from).
- **Evidence:** test_each_script_sees_its_own_class_s_shared_modules: before, all three
  abstracts had the first class's value; after, each its own; 23 area tests pass and 7 committed
  abstracts still check as generated.

## 108. A script that called sys.exit ended aeiou-build, with status 0 for sys.exit(0)

- **Where:** builder/aeiou/cli.py, _run_script and the child of --hermetic and --twice
- **Found by:** Running scripts that end early in each mode
- **Defect:** SystemExit went through the tool: plain mode ended with the script's status and
  never built or named the later scripts; the hermetic mode failed to read an empty output, with
  a JSON traceback.
- **Fix:** A script that exits is an error with its line, the later scripts are still built, and
  a child that ends without an answer is said to have.
- **Evidence:** test_a_script_that_exits_is_a_failure_and_the_others_are_built in three modes,
  and two more: before, status 0 and no output, or a JSONDecodeError; after, 67 area tests pass.

## 109. A failed script of aeiou-build named no line, or printed the tool's own traceback

- **Where:** builder/aeiou/cli.py, _run_script, the child, and main
- **Found by:** Comparing what each mode prints for the same broken script with what the manual
  page promises
- **Defect:** A builder's error gave no line of the script, and under --hermetic and --twice an
  ordinary exception was the last twelve lines of the child's traceback, the tool's own frames
  among them.
- **Fix:** Every failure is one line with the author's file and line, in the script or in the
  shared module and the script's call of it, in every mode.
- **Evidence:** test_a_failed_script_is_one_line_with_the_author_s_line (five failures, three
  modes): failed before; after, 265 tests of the builder, hermetic, usage, and man files pass.

## 110. aeiou-params lock took a rules file of the wrong shape, or ended in a traceback on it

- **Where:** builder/aeiou/lock.py, load_rules
- **Found by:** Rules files with a value of another type for each key
- **Defect:** Only the version and the key names were looked at: freeze as text was an
  AttributeError, constraints null a TypeError, rules_version true was taken as 1, and a doc or
  name that is no text was taken.
- **Fix:** Each key's kind is checked, and a wrong one is refused by the file's name and the
  key's.
- **Evidence:** Eight such files in
  test_the_rules_freeze_by_state_and_copy_their_constraints_in: before, five were taken, two
  were tracebacks, one was refused in unclear words; after, all are refused and the 25 lock
  tests pass.

## 111. The tests left files behind in /tmp, /dev/shm, and the build's directory, a failed one everything it made

- **Where:** runner/aeiou/tests/common/mod.rs and capture_ebpf.rs, some twenty test modules of
  runner/, the kit's b200.sh (check), dev.sh
- **Found by:** Counting what each of 1066 Rust tests left in a temporary directory of its own,
  and reading the tests' cleaning up
- **Defect:** Two fixtures were written once a process and never removed (3400 directories in
  target/tmp), some thirty tests cleaned up only on a last line a failure never reaches, the
  eBPF tests kept 130 MB a build for good, and 130 MB a process where the grant is refused;
  b200.sh's check left aeiou-launch's directory when a node hangs, and dev.sh its own when a
  step fails.
- **Fix:** One fixture file for all processes, put in place by a rename; a guard removes a
  test's files on a failure's unwind too; the user's own copies and fixture directories unused
  for a day are swept, never one a process runs; b200.sh and dev.sh remove theirs.
- **Evidence:** The b200 test saw one directory left before and none after. 843 Rust tests with
  a TMPDIR of their own pass and leave it empty; before, the parameter files and the order
  directory stayed. The 24 eBPF tests that need no root pass, and tests of the guard, the shared
  fixtures, and both sweeps pass.

## 112. A dry run or a digest refused a thread by the kernel panicked

- **Where:** runner/aeiou/src/dryrun.rs, Progress::start and run_ordered;
  runner/aeiou/src/export.rs, strace_with_metrics
- **Found by:** Looking for every thread start left that panics on a refusal, then runs under a
  lowered RLIMIT_NPROC (area races, second leg).
- **Defect:** Both started their threads with a call that panics when the kernel refuses one
  (ulimit -u, a cgroup's pids.max): exit 101 and a panic message.
- **Fix:** A dry run walks on its own thread and as many more as it gets, without its progress
  lines if that thread is refused. A digest of an strace ends with the error that names the
  limits.
- **Evidence:** Limits a_dry_run_goes_on_with_the_threads_it_gets: exit 101 at each of 6 rooms
  before, exit 0 at all after. limits a_digest_refused_a_thread_names_the_limit: exit 101 at
  each of 3 rooms before, passes after. Whole aeiou test package on rc4-next5 plus these three
  commits: 1210 run, 1207 passed; the 3 that failed need the user's sudo password (capture_ebpf
  ... as_root).

## 113. An object engine refused a thread hung the run

- **Where:** runner/aeiou/src/object.rs, runtime and build (imp); block, block_until, spawn;
  uring.rs, the object issue
- **Found by:** The same search; then a run against a server given by name at every room from 0
  to 13 (area races, second leg).
- **Defect:** Tokio panics when its first thread is refused and says nothing of a later one: the
  worker, or the thread that looks up the server's name, stays in its queue, and the request
  waited for ever.
- **Fix:** The kernel is asked for that many threads first, the runtime's own are counted as
  they start (asked again for up to 10 s), the one for lookups is kept, and a refusal is an
  ordinary error of the first request that names the limits.
- **Evidence:** Limits an_object_engine_refused_a_thread_names_the_limit: against the old
  binary, one room panicked and two were still running after 20 s; after the fix it passes, and
  60 repeats of it (840 runs) had no hang and no panic. Whole aeiou test package on rc4-next5
  plus these three commits: 1210 run, 1207 passed; the 3 that failed need the user's sudo
  password (capture_ebpf ... as_root).

## 114. A datagen that failed waited for ever for a store that does not answer

- **Where:** runner/aeiou/src/datagen.rs, write_share and the write phase's scope (Over)
- **Found by:** Reading where the start gate and stop_with meet: which flag ends which request
  (area races, second leg).
- **Defect:** A writer's failure, or a refused thread, told the other writers through a flag
  their requests did not look at, and the thread that writes the progress manifest through none.
  Only a stop from outside ended a request the store never answers.
- **Fix:** The writers' requests look at that flag too, and a write phase left other than well
  stops the datagen, so the requests still out end within 10 s.
- **Evidence:** Object a_failed_datagen_does_not_wait_for_a_store_that_does_not_answer (one
  object's answer bad while the other writers' objects, then the progress manifest, are held):
  both cases still running after 60 s before, passes after. Whole aeiou test package on
  rc4-next5 plus these three commits: 1210 run, 1207 passed; the 3 that failed need the user's
  sudo password (capture_ebpf ... as_root).

## 115. A digest ended in a panic where a numbered name stood beside temporary ones

- **Where:** digest.rs, split_tmp and Template::name
- **Found by:** A hostile reading of the merged fixes: tmp1.pt beside tmpk3j9x_2a.pt and
  tmpq8w7e6r5.pt.
- **Defect:** The random part of a temporary name (round 3's 5939d94d) was marked in a
  template's key as a number is, so tmp1.pt had the key of the temporary names' template and was
  taken as one of its paths: a panic at digest.rs:617 on a trace the digest took before.
- **Fix:** The random part has a mark of its own. Two names with it in different components are
  two templates too.
- **Evidence:** a_numbered_name_beside_temporary_ones_is_its_own_template and
  every_path_is_of_its_template (generated mixes of temporary, numbered, hexadecimal, and plain
  names) failed before and pass after; the second also ran for 249 s, about half a million
  mixes, with no failure. The digest's goldens are unchanged.

## 116. run and datagen refused an array's own default of an integer and then a fraction

- **Where:** ast.rs and payload.rs, one_kind; eval.rs, keep_number; schema/check.py;
  builder/aeiou/params.py; schema/README 8
- **Found by:** The new binary against the old over parameter defaults of every kind.
- **Defect:** An array's elements were of its first one's kind, and since round 3's 93e8b442 the
  default itself was held to that, so [1, 2.5], which check and dry-run took, was refused: the
  default is an integer, the value 2.5 is not.
- **Fix:** An array's default that holds a float is of floats, wherever it stands, in the
  runner, check.py, and aeiou-params. Text given for one of its elements is refused by the
  parameter's name, as an integer array's is.
- **Evidence:** an_array_default_with_a_fraction_is_of_floats (Rust and Python) failed before
  and pass after; datagen of such an abstract exits 0. One golden's expected message changed
  (its array default is [1, 2.5]).

## 117. A corpus made earlier with an integer for a float parameter was refused

- **Where:** payload.rs, same and diff; run.rs; datagen.rs; state.rs; REFERENCE 4, schema/README
  6
- **Found by:** A corpus of the old binary with --param s=100 given to the new one.
- **Defect:** Since an integer given for a float parameter is that float, the definition says
  100.0 where the manifest says 100, and the two were compared as text: size.normal.sd: 100.0 vs
  100.
- **Fix:** A dataset's definition, a namespace's, its writer's parameters under same_run, and a
  state's plan are compared number by number, by value. Numbers of different value never are
  one, an integer past 2^53 and the float nearest it included. No id changes: such a corpus
  keeps its own.
- **Evidence:** a_manifest_s_numbers_are_compared_by_value failed before and passes after (run,
  --subset, grow, shrink, a second datagen, same_run). a_state_s_plan_is_compared_by_value
  passes after; the binary before refused the same case by hand, made for another plan
  (params.f: 100 vs 100.0).

## 118. An abstract of compute alone was told its parameters leave it nothing to do

- **Where:** lib.rs, Loaded::did_nothing
- **Found by:** A dry run of an abstract with no op.
- **Defect:** The warning of round 3's 6a5c7d26 asked only whether an op was issued.
- **Fix:** It is given only where the abstract holds an op or a trace.
- **Evidence:** a_workload_left_nothing_to_do_is_told, with such an abstract added, failed
  before and passes after.

## 119. One trace with lost libaio records had two metrics documents

- **Where:** strace.rs, the io_submit after one whose records were lost
- **Found by:** The old and new binaries over 420 mutated traces: one differed from itself.
- **Defect:** The requests the next io_submit shows to be lost were counted in a hash map's
  order.
- **Fix:** They are counted in the order of their call's array.
- **Evidence:** lost_libaio_requests_are_counted_in_their_order failed before and passes after.

## 120. A request log with a NUL in a key ended the digest in a panic

- **Where:** objectlog.rs, no_path; man/aeiou-trace.1.md
- **Found by:** Odd keys in a request log.
- **Defect:** NUL is the mark of a template's field, so a key that holds one had more fields
  than values: index out of bounds. The binary before round 3 did the same.
- **Fix:** No path holds a NUL: such a key is left out and counted under
  requests_key_not_a_path, as ../x is.
- **Evidence:** a_key_that_is_no_path_is_left_out_and_counted, with such a key added, failed
  before and passes after.

## 121. A sentence of the replay's order had lost its end, and three comments named a function that is gone

- **Where:** runner/REFERENCE 13; payload.rs, describe.py, datagen.py
- **Found by:** Reading the merged documents.
- **Defect:** Round 3's 65a64c0c cut 'on it.' from the rule of a reading op; scale_of was
  removed by 2b247529 and still named.
- **Fix:** The words are back, and the comments name eval::Scale.
- **Evidence:** Documents and comments only.

## 122. A read that ends at its own file's end was planned whole when anything else wrote the namespace, and the run stopped there

- **Where:** runner/aeiou/src/writers.rs (writers, others), vm.rs (Node::Read, size_of, Lseek);
  REFERENCE 2, schema/README V4
- **Found by:** Round 3's fixes read as a whole, then a rank's data file beside rank 0's
  metadata file run under the binary of before and after.
- **Defect:** Round 3's own (39aa04a0): a namespace two statements write under different names
  was taken for one of several writers, so a read clipped by its own file's end was planned to
  return all it asked for. A run that had always passed ended in 'a short read, 451424 of
  1048576 bytes'.
- **Fix:** Writers are judged an object at a time: which writes of the document can name it, by
  the ranges of the instances and indices narrowed by its fields and the conditions, and where
  the furthest one of another walk ends. That is its size. What is not shown to write the same
  object counts for nothing, as before 39aa04a0, nor does a write past a later barrier. ior-hard
  on several hosts is read to its true end.
- **Evidence:** Five tests of tests/writers.rs, one of 400 drawn abstracts judged by the writes
  of every instance walked: failed before, pass after. Outside the suite, over 5,000 drawn
  abstracts on the final code: none that the binary of before round 3 planned right is planned
  wrong. 39 plans of the catalog's cases (all but Scout's, whose abstract has no as_written
  object) are unchanged; ior-hard runs on 1, 2, and 3 hosts under five backends.

## 123. A --clean-namespaces that was stopped or failed left a root that no later one would empty

- **Where:** runner/aeiou/src/run.rs, prepare_namespaces; REFERENCE 3, aeiou-abstract(7)
- **Found by:** A clean of 60,000 files killed part way, and run again; the same on MinIO.
- **Defect:** Round 3's own (b389c562): the manifest, which says that a run wrote the files, was
  deleted among the first, and a root without it is nobody's, so what was left was refused for
  ever.
- **Fix:** Every root to be emptied is signed with .aeiou-namespace.started before anything is
  deleted, on a directory and on an object store, and the sign it wrote is taken back once the
  root is empty.
- **Evidence:** a_clean_that_fails_part_way_is_done_by_the_next and
  a_folder_marker_is_the_directory_it_marks: failed before, pass after. Killed with 27,216 files
  left, the next clean emptied the root.

## 124. A run with --results was refused when a dataset was a read-only mount

- **Where:** runner/aeiou/src/results.rs, judge; REFERENCE 12, aeiou(1)
- **Found by:** A dataset on a file system mounted read-only below --root, in a mount namespace,
  under the binary of before and after.
- **Defect:** Link() into a read-only mount answers EROFS before the two mounts are compared,
  which was taken for 'cannot verify'. Since round 3 (a56be5b2) a dataset mounted below --root
  is probed too, so a set-up that had always run was refused; one at an --endpoint always had
  been.
- **Fix:** EROFS with two devices is apart, as EXDEV is; with one device it is the same file
  system, as before.
- **Evidence:** The unit test of judge: failed before, passes after. The run passes below --root
  and at an --endpoint; results on that same file system are still refused.

## 125. A trace's close that failed inside a submit hung the thread backends

- **Where:** runner/aeiou/src/run.rs, Runner::trace_group
- **Found by:** A trace of two opens of one file, the first closed before its last use, that
  close made to fail.
- **Defect:** Two of round 3's fixes met (7c13c569 and 1ca93e91): a member that closes the
  descriptor after its last use returned the close's error without completing its path's order
  and told nobody, so a later member on that path waited for ever under sync, posix-aio, and
  mmap. A member's panic, by the code, did the same.
- **Fix:** The order is completed whatever the close answered, and a member that fails or panics
  aborts the run before its thread ends. The lane's own path and the event loops were right
  already.
- **Evidence:** a_close_after_the_last_use_that_fails_ends_the_run, five backends, in a submit
  and on a lane: ran until it was killed before, passes after. A submit whose members wait for
  one another was added to the test of refused threads.

## 126. An object engine that lost its thread slots to another process did not name the limit

- **Where:** runner/aeiou/src/object.rs (build)
- **Found by:** The full local check on the round's last commit: entry 113's test failed there once.
- **Defect:** The engine asks the kernel for its threads first, then has tokio start its own. Where
  another process of the user took the slots in between, tokio panicked at its first, and the run
  ended with "panicked: OS can't spawn worker thread", exit 1, and not with the limits to raise.
- **Fix:** That panic is the refusal it is: the error names `ulimit -u`, `pids.max`, and
  `kernel.threads-max`. tokio's own line is still printed before it, which the test allows.
- **Evidence:** limits::an_object_engine_refused_a_thread_names_the_limit: failed once in the full
  check; after, 40 of 40 beside a loop that starts and ends 40 processes at a time. That load did
  not show whether it met the moment itself.

## 127. prefix_source.py credited an ancestor's part of a shared prefix to other branches

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/prefix_source.py`
- **Found by:** Review of the workloads, its counts against a brute-force count of the corpus.
- **Defect:** Where an enclosing agent had sent more of a sub-agent's prefix after the spawn, the
  walk met that request first, called the agent concurrent, and never looked at what it had sent
  before the spawn.
- **Fix:** The walk goes on up the prefix for an enclosing agent. This moves figures in the
  mechanism's README and DESIGN_REVIEW.md alone, accepted by the user on 2026-12-30: a
  sub-agent's blocks an ancestor's 0.12 to 0.55 %, a finished branch's 1.28 to 1.08 %, a
  concurrent one's 0.76 to 0.52 %. No abstract or case reads them.
- **Evidence:** The new case in test_kits.py gave 0 ancestor and 5 concurrent blocks before, 3
  and 2 after; the 48 rows that move over the corpus each equal the brute-force count.
