# Release-candidate 6 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The fifth round of the big polishing step, started at abb3bb5e (v0.10.2, 2026-12-30), after rounds
1 to 4 (`RC2_BUG_LOG.md` to `RC5_BUG_LOG.md`). New in this round: each bug has a level, S1 (wrong
results or lost data), S2 (a crash, a hang, or a valid run refused), S3 (misleading), or S4
(cosmetic), and a reach, common (an ordinary user meets it) or rare. S1 and S2 are fixed and stand
here; S3 and S4 are only listed, in `RC6_MINOR.md`. The documented paths were looked at first, as a
user of the release's tarball takes them, then the code rounds 1 to 4 changed. A fix that moves a
published number is not here until the user has accepted it.

## 1. The B200 kit's check passed a G4_DIR root cannot write in, and floor-g4 failed hours later

- **Level:** S2, common
- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh (check, takes)
- **Found by:** A walk through B200.md on a stand-in node, asking what a real NFS mount does
- **Defect:** An NFS export makes root nobody unless it says no_root_squash; the check asked
  only that G4_DIR is a directory, and floor-g4 failed on its first mkdir about 4.6 hours into
  an unattended `all`.
- **Fix:** `check` and `all` make and remove a directory in G3_DIR, and in G4_DIR while floor-g4
  is to come; the message names root_squash.
- **Evidence:** The new test failed for both tiers (exit 0, or no word of G4_DIR) and passes;
  the squash is stood for by a directory of mode 555, not tried on a real export. test_b200.py
  passes whole.

## 2. The B200 kit's check never asked whether HF_HOME can take the model it is to fetch

- **Level:** S2, rare
- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh (checks), B200.md
- **Found by:** The same walk
- **Defect:** A model not held is fetched by the first engine start, about 110 GB; a full or
  read-only HF_HOME passed the check and every engine phase failed.
- **Fix:** The check fails when the nearest directory there is cannot be written, or, for the
  kit's model, has under 110 GB free; B200.md states the room. The models' place is HF_HUB_CACHE
  where that is set, else HF_HOME's hub, a link followed.
- **Evidence:** The new test failed (exit 0) and passes for no room, no right to write, and a
  model already held.

## 3. aeiou-build made a lock again without its rules, and a run that did not pass then did

- **Level:** S1, rare
- **Where:** builder/aeiou/cli.py (_relock), man/aeiou-build.1.md, builder/REFERENCE.md
- **Found by:** Round 5's review of the planning code: a lock with rules at the default place,
  then a build of its abstract
- **Defect:** aeiou-build locks every case of what it wrote again, and a lock made with
  `aeiou-params lock --rules` at the default place lost its freeze and its constraints: the same
  run went from exit 3 to exit 0, the workload id the same, with only `relocked FILE` said.
- **Fix:** Such a lock is left alone, named in a FAIL line with the command that makes it, and
  the build exits 1. A lock whose abstract has not changed is passed over.
- **Evidence:** test_lock.py test_aeiou_build_leaves_a_lock_made_with_rules_alone: the old code
  exits 0; the new passes, with the file's other 36 tests.

## 4. Another actor's writes between a loop's barriers were planned as made, and the run stopped

- **Level:** S2, rare
- **Where:** runner/aeiou/src/writers.rs (others)
- **Found by:** Round 5's review of the planning code: about 3,100 random abstracts through real
  runs
- **Defect:** A barrier inside a loop is not counted, and an uncounted one was taken as passed:
  the other actor's writes of every turn were in the plan (9 MiB read where 6 are there), with
  no word, and the run stopped at a short read that blamed the storage.
- **Fix:** Where the barriers are not counted the write may or may not be made, and the plan
  says that the size is not sure.
- **Evidence:** writers::another_actors_writes_between_a_loops_barriers_are_not_taken_as_made
  failed (3 MiB planned at each turn, no word) and passes; 13 of 13 there. 36 shipped cases
  dry-run before and after, all but Scout and chat-64-slots: the same, no warning.

## 5. A KV run's report showed nothing of a host that stood still

- **Level:** S1, common
- **Where:** runner/aeiou/src/exec.rs (Exec::waits, Stats::waited), run.rs, report.rs,
  runner/REFERENCE.md
- **Found by:** Round 5's review of the run code: agentx-tiered-g4 at toy size with aeiou
  stopped 0.15 s of every 0.3
- **Defect:** A measured group's lateness is that of its own lane's ops, and a KV request waits
  for ops on the file workers' lanes, so its budget, late_p99_s <= 0.2, reads 0 and cannot fail;
  the 10 ms limit is not applied to a timeline with a window, though brief item 102 said that it
  was.
- **Fix:** By the user's decision a number and not a limit: each group's report gives the host's
  time in its waits for the file workers, that of the worker lane that ended each wait, from the
  submission on, the queue ahead included. The brief is corrected.
- **Evidence:** The new unit test (a clock of its own: 30 ns of a D of 110). The toy run, plain
  and stopped half of the time: p50 4.7 ms and 19.7, p99 20.5 and 183.0, 0.65 % and 5.62 % of
  the time to first token, where the old number says 0.00 % of both. An independent reading then
  found that what was late before a submission could be counted (37 for 30, up to 0.9 % of the
  sum in a fuzz); mended before the push, with a test of its own.

## 6. Under mmap every read faulted in a buffer it never used, inside the phase's time

- **Level:** S1, common
- **Where:** runner/aeiou/src/run.rs ring_need, issue_blocking, lane_moves; backend.rs Mmap
- **Found by:** Round 5's review of the run (findings/run.md); reproduced on v0.10.2's code.
- **Defect:** A read that only touches the mapping's pages was handed a slice of the read ring
  as long as itself, so the ring grew to the largest read inside the phase; the limits check
  counted it too and refused 300 replicas of gpt2-random for 36 GiB.
- **Fix:** Such a read is Backend::touch, which takes a length and no buffer; ring_need and a
  timeline's lanes take nothing for it. --mmap-consume copy and an object's read are as they
  were.
- **Evidence:** run::tests::a_read_that_touches_a_mapping_takes_no_buffer. gpt2-random warm, 6
  alternated pairs: wall 0.062-0.069 s before, 0.024-0.025 after; resident 263 MiB before, 138
  after; --replicas 300 runs.

## 7. A thread backend's buffer was sized by the first read and write, and grew inside the phase's time

- **Level:** S1, common
- **Where:** runner/aeiou/src/run.rs Look, Runner::ready; REFERENCE.md section 4
- **Found by:** Round 5's review of the run (findings/run.md); reproduced on v0.10.2's code.
- **Defect:** The look before the run stopped at the first read and the first write, so
  dcp-load, 1 MiB and then up to 32, faulted its larger rings in inside its phase; the event
  loops' look takes the sizes it meets. REFERENCE said a smaller --buffer-mib lessens it, which
  is not so.
- **Fix:** The look keeps the largest of each kind, over each loop's first iteration and then
  over the first 4,096 steps as they come. The sentence is corrected.
- **Evidence:** run::tests::an_instance_is_ready_for_the_largest_of_its_ops. dcp-load/four-items
  warm, 6 alternated runs: wall 0.037-0.054 s before, 0.014-0.018 after; gpt2-random under sync
  0.139-0.150 before, 0.087-0.095 after.

## 8. A read that asks far past its file had the whole length it asks faulted in

- **Level:** S1, rare
- **Where:** runner/aeiou/src/run.rs Ring, read_room, ring_need; uring.rs Pool, Chunk; aio.rs;
  object.rs issue
- **Found by:** Round 5's review of the run (findings/run.md); reproduced on v0.10.2's code.
- **Defect:** A read of 0x7ffff000 bytes of a 625 KiB file took 2 GiB, inside the phase under a
  thread backend, and on an event loop inside the latency of the other ops in flight.
- **Fix:** Past --buffer-mib only what the plan has the read return is faulted in and counted;
  the call's length and the buffer's are as asked. Unchanged under O_DIRECT, where the kernel
  takes every page of the buffer, and for an object's read under --s3 async.
- **Evidence:** run::tests::a_read_asking_far_past_its_file_faults_in_what_it_returns,
  limits::a_read_that_asks_far_past_its_file_takes_what_it_returns. diskann-search with n=20000
  under sync: elapsed 1.08-1.64 s before, 0.26-0.29 after, resident 2,116 MiB before, 77 after.
  The reviewer's replayed trace under io_uring: fsync mean 3-94 ms before, 2-8 after.

## 9. Ctrl-C on aeiou-launch did not stop a run started with sudo -n

- **Level:** S2, common
- **Where:** runner/aeiou-launch, the watcher before the remote command
- **Found by:** Round 5's review of several hosts, driven with v0.10.2 and this machine's sudo.
- **Defect:** The watcher that sends the signal was in the command's process group, and sudo
  passes on none sent from there; the run went on to its end. A sudo is also root's process,
  which a plain user may not signal (from sudo's source; the reviewer's user was root of a
  namespace).
- **Fix:** The watcher runs in a process group of its own (setsid, else the shell's job control,
  else as before) and falls back on `sudo -n kill`; the remote line is run by sh, whatever the
  login shell.
- **Evidence:** test_launch.py::test_the_remote_command_is_signalled_and_leaves_nothing (30
  cases), test_ctrl_c_stops_ranks_under_sudo; 7 fail with the old launcher. The machine's sudo
  1.9.15p5: both ranks stopped within a second.

## 10. aeiou-launch waited without end for a host that hung or was gone, and no signal ended it

- **Level:** S2, rare
- **Where:** runner/aeiou-launch, stop() and the wait loop
- **Found by:** Round 5's review of several hosts, one rank stopped with SIGSTOP.
- **Defect:** It waits for every rank's ssh and trapped every signal but SIGKILL; nothing said
  which rank was out.
- **Fix:** The third signal names the ranks still out, kills their ssh, and exits; the second
  names them too. Ten seconds after rank 0 has ended the ranks still out are named.
- **Evidence:**
  test_launch.py::test_a_rank_that_never_ends_is_named_and_a_third_signal_ends_the_launch (INT
  and TERM) fails with the old launcher; the whole file also passes with the launcher under bash
  --posix.

## 11. A run whose output root was not one place on every host was called valid

- **Level:** S1, rare
- **Where:** runner/aeiou/src/main.rs run_connected; run.rs shared_outputs; state.rs one_place
- **Found by:** Round 5's review of several hosts: a mount missing on one of two hosts,
  dcp-save, v0.10.2.
- **Defect:** Rank 0 alone looked at the output namespaces' roots; the other host wrote its
  share to its own disk, with the right fingerprint, a rate of two storages, and a manifest of
  files that are not there.
- **Fix:** Datagen's check of one place covers them, before the gate, on the hosts whose
  instances use them. It looks for 10 s, opening the directories above again for an NFS client's
  old listing, before it refuses; datagen's check does so too now.
- **Evidence:** hosts::a_run_whose_hosts_write_to_unlike_places_is_refused, which fails with the
  old binary. The reviewer's scenario: both ranks exit 1, naming the host and path, no file
  written.

## 12. --clean-namespaces on a full file system said only No space left on device

- **Level:** S2, rare
- **Where:** runner/aeiou/src/run.rs mark_namespaces
- **Found by:** Round 5's review of several hosts, a 200 MiB tmpfs filled by a run.
- **Defect:** The run's mark is written before anything is emptied and needs room, so the flag
  meant to free the space was refused for want of it, with no way on.
- **Fix:** The refusal says why and what to do: remove a file or two of the last run's by hand,
  not its mark or manifest, and run again.
- **Evidence:** hosts::a_clean_of_a_full_file_system_names_the_way_on: fails with the old
  binary; after the rm it names, the same command passes.

## 13. compare called a digest different from itself where the application stats its root

- **Level:** S1, common
- **Where:** runner/aeiou/src/compare.rs structure
- **Found by:** Round 5's trace review, its programs traced and digested; reproduced on v0.10.2.
- **Defect:** The root's stat was set aside from B as the runner's own even where A has the
  root's template, which then had no partner: exit 1.
- **Fix:** It is set aside only where A has no template of the root.
- **Evidence:** compare_tool::a_digest_with_the_roots_stat_is_the_same_as_itself, every golden
  digest against itself too. Eight captured runs of shipped cases against their plans: same,
  where they differed.

## 14. Under a root reached through a symbolic link, half the calls were dropped with no word

- **Level:** S1, common
- **Where:** runner/aeiou/src/strace.rs links, relink_line, call; capset.rs; bin/aeiou_trace.rs
  Input::relink
- **Found by:** Round 5's trace review, its programs traced and digested; reproduced on v0.10.2.
- **Defect:** Strace prints a descriptor's path resolved and a call's as the application wrote
  it, and --root was compared as text: under the link's name no byte was counted, under the
  resolved one no mkdir, rename, or unlink, exit 0.
- **Fix:** A capture is read with the path and resolved of each root of its capture.json as one
  name, the one --root is of; a node of a set by its own record. A trace with no record notes
  and warns of the opens a link led out of or into the roots.
- **Evidence:** trace_tool::a_root_reached_through_a_link_is_counted_under_both_its_names,
  strace::tests::a_line_is_relinked_by_whole_names. The reviewer's checkpoint: 88 calls and
  25,172,040 bytes under either name.

## 15. A checkpoint written under a temporary name, renamed, and pruned was called kept

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs Digester::wrote, renamed, retention_of
- **Found by:** Round 5's trace review, its programs traced and digested; reproduced on v0.10.2.
- **Defect:** The retention read only the unlinks of the written names, so a save's removal
  under its final name was nobody's, and the owner's true answer was refused.
- **Fix:** The open that wrote a file is carried through the file's renames and its directory's,
  and its removal, or its replacement in a rotation, is that open's save's.
- **Evidence:** trace_tool::a_save_renamed_into_place_and_pruned_is_kept_so_many: six ways to
  name a save, each keeps 2; unsafe stays unsafe.

## 16. An open that moved no data was judged as a save, or as a sample's read

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs parts_of, moving
- **Found by:** Round 5's trace review, its programs traced and digested; reproduced on v0.10.2.
- **Defect:** Of a template whose data goes one way every open was judged, so a file opened
  again for a stat, an fsync, or cp made twice the saves, half of them synced, and a look over
  the files a second pass.
- **Fix:** Only the opens that moved data are judged, and those that read or made an empty file;
  an fsync by a later open is counted for the open that wrote the file.
- **Evidence:** trace_tool::an_open_that_moved_no_data_is_no_save_and_no_read.

## 17. A log appended to by a shell's >> was called overwritten

- **Level:** S1, rare
- **Where:** runner/aeiou/src/digest.rs Digester::data
- **Found by:** Round 5's trace review, its programs traced and digested; reproduced on v0.10.2.
- **Defect:** The shell opens the file and its child writes it, so an append to a file of
  unknown size is exported with offsets from 0, and each open's bytes were written again.
- **Fix:** An APPEND open's write to a file whose size the trace does not show is an append
  whatever its offset.
- **Evidence:** trace_tool::a_log_appended_by_another_lane_than_opened_it_is_not_rewritten.

## 18. A metadata site's directories removed were counted 0 removed

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs Digester::read
- **Found by:** Round 5's trace review, its programs traced and digested; reproduced on v0.10.2.
- **Defect:** Only a successful unlink was an item's removal.
- **Fix:** A successful rmdir is one.
- **Evidence:** trace_tool::a_directory_removed_is_counted.

## 19. capture.json kept secrets inside an argument's text and under Hydra's +

- **Level:** S1, common
- **Where:** runner/aeiou/src/capture.rs plain_name, scrub_text; CAPTURE.md; aeiou-trace(1)
- **Found by:** Round 5's trace review, its programs traced and digested; reproduced on v0.10.2.
- **Defect:** Only a whole argument was read as NAME=value, so a token exported in a bash -c
  text, a password in a connection string or JSON, and +wandb.api_key=X stayed in the record,
  which the guide says holds none.
- **Fix:** A text is read for every name of a secret, its value replaced and the name kept;
  Hydra's prefixes are taken off; the guide says what cannot be recognized. One place serves
  both sources.
- **Evidence:** capture::tests::a_secret_in_a_text_is_redacted,
  capture::no_secret_reaches_a_strace_capture_and_argv_none_keeps_the_program_alone.

## 20. A linked root still lost the calls by names relative to a directory above the link

- **Level:** S1, common
- **Where:** runner/aeiou/src/strace.rs links, real, Tracer::resolved, under, led, finish;
  capset.rs; bin/aeiou_trace.rs; capture.rs (command.pwd)
- **Found by:** Round 5's second reading of the trace fixes (findings/trace2.md, 1); reproduced
  with its captures.
- **Defect:** Mends ada4b97b, unpushed: it undid a link in a line's text, so a name joined to
  its directory after that kept the other spelling: 6 of 13 calls, and a pruned checkpoint
  called kept. A relative --root had its logical name nowhere in the record.
- **Fix:** Links are undone in the whole name, joined and normalized, and paths are reported by
  the --root given; the capture records $PWD where a link leads to the working directory; a root
  whose every open led out of it, with no record, is refused. Only a root whose own name is the
  link is refused: a directory of links to files elsewhere (a Hugging Face snapshot) is counted
  with a warning, as before.
- **Evidence:** trace_tool::a_linked_root_is_counted_by_the_relative_names_of_it,
  a_root_reached_through_a_link_is_counted_under_both_its_names,
  capture::a_directory_reached_by_a_link_is_recorded_by_both_names,
  strace::tests::a_name_is_undone_of_the_links_its_capture_tells_of. The reader's captures home
  and rel: 13 of 13 calls by the link's name and the resolved one.

## 21. A checkpoint pruned through a link inside the root was called kept, with no word

- **Level:** S1, rare
- **Where:** runner/aeiou/src/strace.rs Tracer::led; digest.rs by_other_names
- **Found by:** Round 5's second reading of the trace fixes (findings/trace2.md, 3); reproduced
  with its captures.
- **Defect:** An open a link inside the root led elsewhere in it was not noted, and the removals
  by the link's name are of no file the trace wrote. Partly older than this round.
- **Fix:** Noted and warned of (opens_linked_within_root); where such an open may write, a
  retention of kept is undecided.
- **Evidence:** trace_tool::a_save_pruned_by_a_link_s_name_in_the_root_is_not_called_kept.

## 22. A rotation's deletions were counted twice in the digest

- **Level:** S1, rare
- **Where:** runner/aeiou/src/digest.rs Digester::renamed
- **Found by:** Round 5's second reading of the trace fixes (findings/trace2.md, 4); reproduced
  with its captures.
- **Defect:** Mends 7a5b94c3, unpushed: a rename over a save counted it by the open that wrote
  it and by its name, 6 for 3.
- **Fix:** Counted once where both are of one template, as an unlink's is.
- **Evidence:** trace_tool::a_rotation_s_deletions_are_counted_once.

## 23. A file several lanes wrote and one open synced was fsynced for its last writer alone

- **Level:** S1, rare
- **Where:** runner/aeiou/src/digest.rs Digester::read, wrote
- **Found by:** Round 5's second reading of the trace fixes (findings/trace2.md, 5); reproduced
  with its captures.
- **Defect:** Mends 4406d744, unpushed: one writer a file was kept, so four lanes' shared file
  was fsync on 25%.
- **Fix:** Every open that wrote the file since its last fsync or truncation is marked by the
  next fsync, whichever open's.
- **Evidence:** trace_tool::an_fsync_is_of_every_open_that_wrote_the_file.

## 24. A save linked from its temporary name, and that name removed, was a save deleted unsafely

- **Level:** S1, rare
- **Where:** runner/aeiou/src/digest.rs by_other_names
- **Found by:** Round 5's second reading of the trace fixes (findings/trace2.md, 6); reproduced
  with its captures.
- **Defect:** A hard link is noted, not followed, and the removal of the temporary name was the
  save's. Older than this round.
- **Fix:** An unsafe retention in a trace with such links is undecided, and says why.
- **Evidence:** trace_tool::a_temporary_name_linked_and_removed_is_no_save_deleted.

## 25. A secret in a list, a call, SQL, or a list of variables was still in capture.json

- **Level:** S1, rare
- **Where:** runner/aeiou/src/capture.rs one_value, bracket_ends, value_at, value_of, scrub_text
- **Found by:** Round 5's second reading of the trace fixes (findings/trace2.md, 2); reproduced
  with its captures.
- **Defect:** Mends 6f7fa554, unpushed: an unquoted value ended at its first blank, also inside
  its brackets, and of "name": "HF_TOKEN", "value": "X" the word value was redacted.
- **Fix:** A value goes to its closing bracket or the text's end, and over a + that adds to it;
  the value after "value": is the name's; NAME 'X' is read too. CAPTURE.md lists what is not
  recognized. A list of variables may have other members between a name and its value, or call
  the name `key`.
- **Evidence:** capture::tests::a_secret_in_a_text_is_redacted, 14 strings more.

## 26. A Host header with a user's password in it was kept in requests.jsonl

- **Level:** S1, rare
- **Where:** runner/capture-shim/src/lib.rs filter
- **Found by:** Round 5's second reading of the trace fixes (findings/trace2.md, 7); reproduced
  with its captures.
- **Defect:** Only a password after :// was taken out, and Python's http.client sends Host:
  u:PASSWORD@h. Older than this round.
- **Fix:** A Host's part before its @ is dropped.
- **Evidence:** aeiou-capture-shim tests::a_host_loses_its_user_and_password.

## 27. aeiou-catalog write recorded another plan of ior-easy and ior-hard under AEIOU_RANKS, with no word

- **Level:** S1, rare
- **Where:** builder/aeiou/catalog.py (_dry_run)
- **Found by:** Round 5's review of the builder: the catalog written with each AEIOU_ option set
- **Defect:** The plans of IO500's phases follow the number of hosts, and the catalog's dry run
  took it from the environment or a configuration file: with AEIOU_RANKS=2 ior-hard's recorded
  fingerprint became 06135901 for d138c62e, exit 0.
- **Fix:** The dry run is told --ranks 1.
- **Evidence:** The new test (AEIOU_RANKS=2, ior-hard's recorded fingerprint) fails on the old
  code and passes.

## 28. A case that locks its length or the seed stopped aeiou-catalog write for every case

- **Level:** S2, rare
- **Where:** builder/aeiou/catalog.py (_load_case)
- **Found by:** Round 5's review of the builder: a new mechanism taken through build, lock, and
  catalog
- **Defect:** A shape is measured at three seeds and at shorter lengths, which the runner
  refuses of a locked value: write stopped at that refusal and wrote no case, and check named
  write as the way on.
- **Fix:** A record problem names the locked value and what to do; write and check both say it.
- **Evidence:** The new test, a locked length and a locked seed, fails on the old code and
  passes. No shipped case locks a value.

## 29. diskann_search read one sector of a node that takes several

- **Level:** S1, rare
- **Where:** workloads/vector-search/diskann-search/diskann_search.py (read_node)
- **Found by:** Dry runs of the shipped case at dim 128 and 1,536: the index grew tenfold and
  the reads did not change
- **Defect:** A node of dim*4 + 4 + degree*4 bytes takes two sectors from 960 dimensions at
  degree 64 and more above; every read was one sector, and any of the node's. A user's own index
  of large vectors was searched with half its bytes or less, with no word.
- **Fix:** Each read is the node whole, from its first sector, as PQFlashIndex's
  read_len_for_node (by the source of the Knowhere fork, not a trace). It moves published
  workload ids; merged by the user's decision, 2026-12-30.
- **Evidence:** The new test failed at 1,536 and 3,072 dimensions and passes; at 128 both
  shipped cases keep ops, bytes, and fingerprint (545ac578779f7194, 978ce83aac3590f7). Moved:
  the AST hash b201f802, both locks (bd173f59 to 9b752a07, 7f648e78 to 7124711f), both workload
  ids (361b660a to 8f5f4c2f, e7f659c9 to e8b59472).

## 30. hops.py divided by zero on an index whose nodes take several sectors

- **Level:** S2, rare
- **Where:** workloads/vector-search/diskann-search/kit/hops.py (main)
- **Found by:** The adversarial review of entry 29, by an agent that neither found that bug nor
  fixed it
- **Defect:** DiskANN's header says 0 nodes to a sector where a node is bigger than one (960
  dimensions at degree 64, and more). The kit divided by it, so no trace of such an index could
  be fitted, which is what entry 29 lets the abstract run.
- **Fix:** A medoid's sector is then its node's first. Entry 29's test also covers the node
  cache's reads, which it left out, and the README and ABSTRACTS.md no longer say every read is
  4 KiB.
- **Evidence:** A new test of a 1,536-dimension index fails on the old kit with
  ZeroDivisionError and passes; entry 29's test at a node cache of 2,000 fails where that site
  alone reads one sector. No abstract, lock, or plan moves.

## 31. hops.py stopped on every index DiskANN built in one shard

- **Level:** S2, common
- **Where:** workloads/vector-search/diskann-search/kit/hops.py (main)
- **Found by:** The adversarial review of entry 30
- **Defect:** DiskANN removes the medoids file after a build in one shard, any whose memory
  budget holds the whole graph, and the kit always opened it: no trace of a search of such an
  index could be read or fitted. The traced example was built in 13 shards.
- **Fix:** Without the file the one medoid is the index header's, as DiskANN's loader takes it
  (pq_flash_index.cpp at 0.7.0). That loader then reads the medoid once itself, which is counted
  as load and not as a query. An index with its centroids file and no medoids file has lost one,
  and is refused.
- **Evidence:** A new test, the index without the file, fails on the old kit with
  FileNotFoundError and passes. No abstract, lock, or plan moves.
