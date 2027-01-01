# Release-candidate 8 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The seventh round of the big polishing step, started at 975491e8 (v0.10.4, 2026-12-31), after rounds
1 to 6 (`RC2_BUG_LOG.md` to `RC7_BUG_LOG.md`). It is limited to where every bug an ordinary user
would have met in round 6 was: the trace tools, and the kits' scripts that turn an application's data
into parameters, compared with the real applications on data unlike the examples. Levels and reach
are those of `RC6_BUG_LOG.md`: S1 (wrong results, lost data, or a secret in a file that is shared)
and S2 (a crash, a hang, or a valid run refused) are fixed and stand here; S3 and S4 are only listed,
in `RC8_MINOR.md`. As in round 6, every fix was attacked before its push by an agent that neither
found the bug nor wrote the fix, and again after each mending. A fix that moves a published number is
not here until the user has accepted it.

## 1. cc_timing.py ended a human's turn at a compaction and dropped the rest of its requests

- **Level:** S1, common
- **Where:** kit/cc_timing.py (measure)
- **Found by:** Review, round 7 (kv)
- **Defect:** A compaction's summary may repeat its turn's origin, which ended the turn; the
  requests after it were counted nowhere, with no word.
- **Fix:** A summary line does not end a turn.
- **Evidence:** test_cc_timing_counts_a_turn_over_a_compaction: [1, 1] steps before, [3, 1]
  after, the same with a summary of any origin and with none.

## 2. aeiou-build stopped in a bare AssertionError on fits of few human waits

- **Level:** S2, rare
- **Where:** kit/trees.py (traits, tree), lmcache_local_disk_tiered.py (_library)
- **Found by:** Review, round 7 (kv)
- **Defect:** The wait and human shapes of a fit of few waits differed in length; so did it stop
  on sub-agents listed out of the order they start in, and on a request of 8 side calls.
- **Fix:** Both shapes are written at 101 when they differ, sub-agents are taken as they start,
  and 8 side calls are refused in words.
- **Evidence:** Three tests, each failing before with the bare assertion or another order; the
  whole corpus's fit is byte for byte the committed one.

## 3. A fit without side calls built an abstract every dry run refused

- **Level:** S2, rare
- **Where:** lmcache_local_disk_tiered.py (_library)
- **Found by:** Review, round 7 (kv)
- **Defect:** A node with no helper draws a helper group all the same, from an empty range when
  the corpus has none of its class.
- **Fix:** Such a class has one group of no helper.
- **Evidence:** test_a_fit_without_side_calls_plans: four fits refused with an empty range
  before, planned after; aeiou-build --check ok.

## 4. A retrained gaps.json moved where a turn ends and not where a human's wait begins

- **Level:** S1, rare
- **Where:** lmcache_local_disk_tiered.py, kit/gaps.py
- **Found by:** Review, round 7 (kv)
- **Defect:** The script read the boundary from gaps.json and the fit has it as a constant:
  turns ended at waits drawn as a tool's, with no word.
- **Fix:** A table with another boundary is refused, with both numbers and what to do; gaps.py's
  guide says so.
- **Evidence:** test_a_classifier_of_another_boundary_is_refused: no refusal by name before,
  refused after for a lower, a higher, and no boundary.

## 5. two_servers.py merge passed over every call of a process id under 10000

- **Level:** S1, rare
- **Where:** kit/two_servers.py (merge)
- **Found by:** Review, round 7 (kv)
- **Defect:** Strace pads the id to five columns and the patterns wanted one space: a
  container's calls were all dropped, with exit 0.
- **Fix:** Any number of spaces is read; a trace with no call in it, or none on the directories
  named, is refused.
- **Evidence:** test_two_servers_merge_reads_the_padded_ids_of_a_container: no call before, the
  unpadded trace's counts after; a real capture in a pid namespace gives its 10 calls.

## 6. heldout.py judge divided by zero where the reference loads nothing from G3

- **Level:** S2, rare
- **Where:** kit/heldout.py (judge, report)
- **Found by:** Review, round 7 (kv)
- **Defect:** The ratio to a reference of no loads, or to a bootstrap draw of none, ended the
  judging in a traceback.
- **Fix:** A side is ok against none only when it has none too, and the verdict says so in
  words; no interval where a draw is 0.
- **Evidence:** test_heldout_judge_of_a_reference_that_loads_nothing: ZeroDivisionError before;
  after, ok for a side of no loads and OUTSIDE for one of a single load, under either band.

## 7. dcp-load's params.py ordered a nested state dict's items by name

- **Level:** S1, common
- **Where:** dcp-load/kit/params.py
- **Found by:** Review, round 7 (kits)
- **Defect:** `dcp.load` sorts a state dict's top-level keys alone; the kit sorted every name,
  which is right for a flat one only. An FSDP2 model of `{"model": …}` was planned at 72 reads
  of 67.1 MB for the 61 of 55.6 MB a real load makes.
- **Fix:** The order is the checkpoint's `planner_data`, its top-level keys sorted; without it
  the names are sorted as before.
- **Evidence:** test_dcp_load_params_reads_a_nested_state_dict_in_its_own_order, failing before.
  Real torch 2.13 loads: 61 of 61, 136 of 136, and 72 of 72 reads at 1 MiB; a mix of lists and
  dotted names visited in the planned order.

## 8. dcp-load's params.py said nothing of what an HSDP rank reads from its replicas' files

- **Level:** S1, common
- **Where:** dcp-load/kit/params.py (elsewhere)
- **Found by:** Review, round 7 (kits)
- **Defect:** Only tensors of one chunk were counted. Under HSDP 50 of a rank's 75 items, half
  its bytes, were left out of the plan with no word.
- **Fix:** Every part at offset zero that is in another rank's file is counted and said, with
  what the metadata cannot tell apart.
- **Evidence:** test_dcp_load_params_from_a_checkpoint_s_metadata, extended and failing before.
  Real saves on 2x2 meshes and over 3 ranks unevenly.

## 9. diskann-build's params.py took a mips or pq_disk_bytes build for a plain one

- **Level:** S1, rare
- **Where:** diskann-build/kit/params.py
- **Found by:** Review, round 7 (kits)
- **Defect:** Such a build's disk index does not hold the base's vectors: the degree came out
  one too high, below zero, or, with codes as many as the dimensions, plausible and wrong; exit
  0.
- **Fix:** Refused where the disk index's dimensions are not the base's, and where the trace
  names the pivots file such a build writes.
- **Evidence:** test_diskann_build_params_from_a_trace_and_the_files_the_build_left, extended
  and failing before. Real builds of both refused; a plain build, over such a build's leftovers
  too, gives the parameters it did.

## 10. diskann-build's params.py summed every build of a trace whose prefix ended alike

- **Level:** S1, rare
- **Where:** diskann-build/kit/params.py
- **Found by:** The attack on 161db1b3
- **Defect:** With `ann` and `my_ann` built in one trace, `--prefix ann` counted both: twice the
  shard graphs' and the merged graph's bytes, exit 0. A directory built again since the trace
  could give a degree below zero.
- **Fix:** The prefix is matched whole; a node with no room for a vector and a neighbour is
  refused.
- **Evidence:** The same test, extended and failing before; the real trace of two builds gives
  each build's own parameters.

## 11. aeiou-params npz planned a read of every member, where a load of one reads that one

- **Level:** S1, common
- **Where:** builder/aeiou/params.py (npz_past_member)
- **Found by:** Review, round 7 (kits)
- **Defect:** npy_per_sample reads an archive to its end: an image with its mask beside it was
  planned at 25 to 100 % more bytes than a load of the image alone reads, with no word.
- **Fix:** The archive cannot say which members are loaded: the parameters are written, and
  stderr says how much lies past the member, the largest others, and what a load of the one
  reads less. (The round's first fix refused such an archive, which a loader of both needs.)
- **Evidence:** test_npz_says_what_lies_past_the_member_and_writes_the_parameters, failing
  before. strace at 1 MiB: a load of both 8,127,142 bytes, the plan's; of one 5,243,068.

## 12. A capture of a command that crashed was now and then called incomplete

- **Level:** S2, rare
- **Where:** capture.rs (strace_wrote_besides)
- **Found by:** A test that failed once under load, round 7
- **Defect:** Strace ends by its command's signal, and its own core, where cores go to a
  program, was taken for messages of a failed write when looked at between the core's last byte
  and the process's end: 3 of 2,544 captures, each whole and recorded as incomplete.
- **Fix:** What strace wrote counts as messages only until it has met the signal (the kernel's
  PF_SIGNALED), which holds to its end.
- **Evidence:** a_core_is_never_taken_for_messages: a core of 462,848 bytes taken for messages
  before, none after; 2,169 real captures, none wrong.

## 13. Calls begun in one microsecond were ordered by their names

- **Level:** S2, common
- **Where:** runner/aeiou/src/digest.rs Template::count, metadata_of, Digester::data
- **Found by:** The finder of area trace, round 7
- **Defect:** A life's stages were sorted by time and then name, and eBPF stamps tie: cat was
  open > fadvise > fstat. A write and then a read in one open and one microsecond was a read
  first.
- **Fix:** Each time is kept with its call's place in the trace; a read begun with its open's
  write counts as after it.
- **Evidence:** digest::tests::stages_begun_at_one_time_keep_the_traces_order failed before and
  passes; the eBPF captures cp-e and git-e now give those calls in the order they were made.

## 14. A bulk write several processes made in turn was said to have one writer

- **Level:** S2, common
- **Where:** runner/aeiou/src/digest.rs bulk_of, saves_of; export.rs Exporter::cloned,
  lanes_processes; strace.rs Tracer::child, line; objectlog.rs pass
- **Found by:** The finder of area trace, round 7
- **Defect:** Each burst was judged by its own lanes, and bursts of one lane each were
  one_writer whoever the lane was: four processes, a shard each, were "one writing lane, as
  plain DDP's rank 0", and staggered once two of their writes overlapped.
- **Fix:** One writer is one process, learned from CLONE_THREAD in the export's first pass. A
  thread a save stays one_writer; several processes alive, and lanes of no known process, are
  staggered. Mended after the review: processes each ended before the next one's first write are
  one writer (a fork a save, a job restarted); requests.jsonl names the process of its threads;
  an export's header carries the processes and their ends.
- **Evidence:** digest::tests::one_writer_is_one_process failed before with one_writer and
  passes; of 129 captures and small traces, those that moved were written by several processes,
  and ckasync (a thread a save) kept its verdict. The mends:
  digest::tests::writers_that_end_before_the_next_are_one,
  objectlog::tests::a_request_s_thread_is_its_process_s; the reviewer's afork, restart, and
  s3pool are one_writer again.

## 15. A trace without times, or of whole seconds, was digested as if every call were at once

- **Level:** S2, common
- **Where:** runner/aeiou/src/digest.rs Reader::line, bulk_of, keyed_of, metadata_of; export.rs;
  strace.rs Tracer::line; bin/aeiou_trace.rs
- **Found by:** The finder of area trace, round 7
- **Defect:** With no stamps or strace -t, eight checkpoints were one or two saves, a bulk write
  became a keyed site, and lives were alphabetical, with no warning.
- **Fix:** A warning on stderr and the note times_not_told; orders are the lines'; saves, and a
  retention with deletions, are undecided until -ttt; lags and lifetimes are left out. Whole
  seconds are told by the stamps' text. Mended after the review: where 5 s or more tell every
  burst of a -t trace from the next, the saves, their interval, retention, and one writer are
  said again.
- **Evidence:** digest::tests::a_trace_without_times_says_so_and_keeps_the_lines_order failed
  before; trace_tool::a_trace_of_whole_seconds_is_warned_of_by_digest. Six programs traced with
  and without times now have the same site kinds. The mend:
  digest::tests::whole_seconds_tell_saves_that_are_minutes_apart; the reviewer's long.t.t reads
  as its -ttt twin.

## 16. A save whose files a pause parted was counted as two

- **Level:** S2, common
- **Where:** runner/aeiou/src/digest.rs saves_of, new a_directory_a_save
- **Found by:** The finder of area trace, round 7
- **Defect:** Bursts are parted by time alone: rank 0 writes its rng_state file after the model,
  so 8 checkpoints with 2 kept were 16 saves (17 by eBPF) keeping 5 or 6, and the owner's keep 2
  and passes 8 were refused.
- **Fix:** The bursts of one directory are joined before the verdict, interval, and retention,
  where the directories tell the saves apart, each is written in one stretch, and no process or
  file is in two of its bursts.
- **Evidence:** digest::tests::a_save_parted_by_a_pause_is_one failed before with 16 saves,
  mixed; the real capture rng2 is now 8 saves, staggered, keeps 2 from strace and from eBPF. The
  second commit adds the cases that hold each guard against a wrong join.

## 17. Files the trace wrote and renamed into place were noted as never written

- **Level:** S2, common
- **Where:** runner/aeiou/src/digest.rs Digester::renamed, Analysis::document
- **Found by:** The finder of area trace, round 7
- **Defect:** A keyed store that writes KEY.tmp and renames it had its set noted "read and never
  written: a keyed store written elsewhere fits it as well".
- **Fix:** The note names the template the files were written under, or had before the rename.
  The sites' kinds are unchanged. Mended after the review: the renamed files are counted (10 of
  794), and the rest keep the old sentence.
- **Evidence:** digest::tests::a_set_renamed_into_place_is_not_never_written failed before and
  passes; git's pack files, in two captures, show the new note.

## 18. `dry-run --emit-trace` refused a trace that closes one open twice

- **Level:** S2, rare (beside an actor's own open of the path, S1)
- **Where:** emit.rs (open_of), metrics.rs (trace_walk)
- **Found by:** The attacker of round 7's digest fixes, on a Hugging Face capture
- **Defect:** Of a `trace` node whose program used a duplicate of a descriptor (Python's
  `shutil.rmtree`, a shell's `>`), the writer forgot the open at its first close and stopped at
  its next op: "close of `checkpoint-500` with no open of it". With the node beside an actor's
  own open of the same path it did not stop, and wrote ops on the wrong open without a word.
- **Fix:** Each op of a `trace` node is written on the open its file names, which the walk
  holds. A first fix, by path and lane (the open last let go), put 1,061 of 2,404 ops of four
  shells on one log on another's open; the review caught it and it was not pushed.
- **Evidence:** a_traces_op_names_the_open_its_file_names and
  a_trace_nodes_emitted_ops_are_on_the_traces_opens: refused before. The capture's 944 lines are
  written, each on its own open.

## 19. A MinIO audit log stopped at an entry with no name

- **Level:** S2, common
- **Where:** runner/aeiou/src/objectlog.rs, minio_request
- **Found by:** Finder replay, pyarrow writing to MinIO
- **Defect:** An audit entry whose api object has no name (a request MinIO answers before it
  knows which, as pyarrow's probe of a bucket name that cannot be) ended the export, metrics,
  and digest of the whole log.
- **Fix:** Counted under requests_not_exported:unnamed where the api object has a status; an api
  with neither, or no api, is refused as before.
- **Evidence:** trace_state::a_minio_entry_with_no_name_does_not_stop_the_log, red before; the
  real pyarrow log exports, its three such entries counted.

## 20. A trace that read back a file the kernel had copied was replayed on an empty one

- **Level:** S1, common
- **Where:** runner/aeiou/src/strace.rs, Shown and read_back; export.rs; trace.rs, load
- **Found by:** Finder replay, safetensors after shutil.copy, cp then cat, zip
- **Defect:** copy_file_range, sendfile, splice, and FICLONE have no line, so their file is
  empty in a replay: a read stopped the run and a mapped read moved half the bytes and passed.
- **Fix:** The header's unfilled names each file read where only such a copy wrote it; export
  warns, and the run refuses it. Mended by the coordinator's decision: aeiou check and dry-run
  warn and give the plan; only aeiou run refuses, before it cleans or issues anything.
- **Evidence:** trace_state::a_read_of_what_a_left_out_copy_wrote_is_said (18 cases),
  trace::a_trace_that_reads_a_left_out_copy_is_refused, red before; of 28 captures the four that
  read a copy back are flagged. Mend: the refusal test changed, red before.

## 21. A mapped read that ended short of the trace's was not reported

- **Level:** S2, common
- **Where:** runner/aeiou/src/run.rs, settle_line
- **Found by:** Finder replay, the same safetensors trace
- **Defect:** A mapped read may end with its file, and how much it lacked was never said.
- **Fix:** One ending a page or more short is counted in the report (mapped_short) and warned of
  after the run. Mended after the attack: only a mapping that got no byte is counted, since
  ld.so maps a library past its file's end.
- **Evidence:** trace::a_mapped_read_past_the_files_end_replays, red before; v0.10.4's export of
  the safetensors trace now warns of 6.11 MiB. Mend: the same test, red before; a library under
  the root replays with no warning.

## 22. A trace that kept a symbolic link of its own could not be replayed

- **Level:** S2, common
- **Where:** runner/aeiou/src/strace.rs, through and links_moved; trace.rs, check_root
- **Found by:** Finder replay, the latest link of a trainer, cp and tar
- **Defect:** Symlink has no line, but the link's rename, removal, and stat were exported, so
  the replay missed an input; and the refusal hid that a left-out call made it.
- **Fix:** Those are left out and noted, a path through the link is the one it led to at that
  moment, and the refusal names the left-out calls again. Mended after the attack: an open
  refused at the link itself (ELOOP, EEXIST) is left out and noted too.
- **Evidence:** trace_state::a_symbolic_link_the_trace_made_is_left_out_and_seen_through,
  trace::a_missing_input_the_trace_renames_may_still_be_a_links, red before; four real scenarios
  captured again and replayed to the same tree but for the links. Mend: the same test, red
  before; grep -r and gzip on a made link now replay.

## 23. A person's log that a trace appended to was deleted by --clean-namespaces

- **Level:** S1, common
- **Where:** runner/aeiou/src/export.rs, learn and held; strace.rs, held_bytes; trace.rs,
  check_root
- **Found by:** Finder replay, Python logging and a shell's >>
- **Defect:** An O_CREAT open without O_EXCL or O_TRUNC was taken to have made its file, so a
  log there before was in creates.
- **Fix:** Bytes found through that open before any call may have written them un-list the file;
  an O_APPEND open with nothing to tell by goes to the new header key in_doubt, never removed
  and refused as perhaps the person's own. Mended after the attack: no doubt where the file is
  in a directory the trace's mkdir made, was seen absent before, or was empty when that open
  made it; and whatever refuses a run for what is under the root is decided before
  --clean-namespaces removes anything, in every trace. Mended after the second attack: the first
  mending took an ENOENT at a directory above for the file's absence, and Python's stat("")
  deleted the person's log again; an ENOENT now counts only of the file's own path named whole,
  no evidence counts in a set of several nodes or where the trace does not show all, and bytes
  found by fstat keep the doubt; a file the clean removes by another right is not refused for.
  Mended after the last look: bytes shown by a read, an lseek, or an fstat through any open of
  the trace before any call of it changed the file take it off creates whatever the open's
  flags, or put it in doubt where the trace may not show what wrote them; the refusal says that
  another trace of the abstract may make the file.
- **Evidence:** trace_state::a_file_appended_to_is_the_traces_only_where_it_shows_so (17 cases),
  trace::a_file_in_doubt_is_never_removed, red before; of 28 captures exported again, creates
  changed only for files opened to append. Mends: the same test's new rows,
  trace::a_refused_clean_removes_nothing, red before; the attacker's trainlog, dl, cache,
  logfresh, hfcache, logrotfresh replay again with the option, and ownout loses nothing. Second
  mends: 13 more rows and trace::a_clean_s_other_rights_are_not_refused; all the attacker's 46
  harness programs, with a log below the root after `python -c "import json"` and stat(""), and
  `cat nodir/../run.log`: no such log in creates. Third mends: 12 more rows;
  os.fdopen(os.open('state.json', O_WRONLY|O_CREAT)) over a file there replays to the program's
  own tree with and without the option; files 4 processes and 8 threads make together stay in
  creates and replay twice.

## 24. A replay wrote over the person's files and did not say so

- **Level:** S1, common
- **Where:** runner/aeiou/src/trace.rs, index and changes
- **Found by:** Finder replay, SQLite, h5py, and an in-place edit
- **Defect:** The warning of a trace that changes what it did not make counted removes and
  renames, not writes, truncates, holes, or O_TRUNC opens.
- **Fix:** These count in the same one warning, before the dry run and the run, on a file a
  CREAT open found there too. A file such an open found keeps its name for later opens,
  truncates, removals, and renames (before its last commit, `touch s; echo x >> s` over a
  person's log gave no warning).
- **Evidence:** trace::a_trace_that_writes_to_what_was_there_says_so, red before; of 28 captures
  exported and planned again, the ones that write to a file there before warn (one false, a lock
  file several processes raced to make). Its last commit: new rows of the same test, red before;
  `touch s t; echo x >> s` traced and replayed on the tree before it warns.

## 25. file_per_sample read a file a buffer at a time under a small st_blksize

- **Level:** S1, common
- **Where:** file_per_sample.py
- **Found by:** Review, round 7 (kits)
- **Defect:** Pillow's decoder reads 64 KiB at a time, which a smaller buffer (st_blksize 4096:
  ext4, XFS, tmpfs) passes to the file whole; the abstract planned 3,720 reads of 4 KiB for the
  536 reads of a real loader.
- **Fix:** The parameter `decode` (64 KiB) gives a fill, the rest of the first 64 KiB, and 64
  KiB reads to end of file. Buffers of 64 KiB and more plan what they did. The docs say that
  `open()` has such a buffer up to Python 3.13 only, and what a 3.14 loader takes.
- **Evidence:** test_file_per_sample_reads_a_jpeg_as_pillow_does_under_a_small_buffer, 3 of its
  7 cases failing before. Reads and seeks of 12 JPEGs equal to Pillow 12.3's at five buffers,
  and of 30 more at 4096.

## 26. contest.py stopped in the instant it starts a program left that program running

- **Level:** S2, rare
- **Where:** workloads/benchmarks/io500/kit/contest.py (start, main)
- **Found by:** The full check before v0.10.5:
  test_contest_stopped_by_a_signal_ends_what_it_started[make-SIGINT] failed once on a busy
  machine
- **Defect:** The signal's exception came from inside Popen, once the program ran and before the
  caller had it, so nothing ended it: a `make`, an `mpirun`, or an aeiou left on the storage
  under test.
- **Fix:** A stop that comes as a program starts waits until the program is recorded, and main
  ends every program recorded.
- **Evidence:** test_contest_stopped_as_it_starts_a_program_ends_it, a signal at the end of
  Popen's constructor: the program was left before, and is ended after.
