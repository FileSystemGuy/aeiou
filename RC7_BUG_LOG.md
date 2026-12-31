# Release-candidate 7 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The sixth round of the big polishing step, started at 10d6960b (v0.10.3, 2026-12-31), after rounds
1 to 5 (`RC2_BUG_LOG.md` to `RC6_BUG_LOG.md`). The trace tools and the kits were looked at first,
then the code earlier rounds had covered least. Levels and reach are those of `RC6_BUG_LOG.md`: S1
(wrong results, lost data, or a secret in a file that is shared) and S2 (a crash, a hang, or a valid
run refused) are fixed and stand here; S3 and S4 are only listed, in `RC7_MINOR.md`. New in this
round: every fix was attacked before its push by an agent that neither found the bug nor wrote the
fix, and again after each mending, until it found no S1 or S2 worth holding the push for. A fix that
moves a published number is not here until the user has accepted it.

## 1. aeiou-header under a noexec or full TMPDIR failed with the loader's message alone

- **Level:** S2, rare
- **Where:** runner/aeiou/src/formats.rs (run_header_tool), man/aeiou-header.1.md,
  DESIGN_REVIEW.md
- **Found by:** Release tarball under a noexec tmpfs, round 6 (data)
- **Defect:** The release's one-file tool unpacks its libraries into $TMPDIR at each start;
  under a noexec /tmp no HDF5 dataset could be written, and the error named neither the
  directory nor a remedy.
- **Fix:** An exit past the tool's own 1 and 2 says to set TMPDIR to a directory with 200 MB
  free, not noexec; the man page has it.
- **Evidence:** header_tool_output_is_split_and_checked with stand-ins exiting 1, 2, 127, 255:
  red before, green after; by hand the release's tool on a noexec tmpfs and tmpfs of 1 and 60
  MiB (said) and 100 to 200 MiB (written).

## 2. aeiou-trace capture kept a URL's password that has a / in it

- **Level:** S1, rare
- **Where:** runner/interpose/src/secret.rs (passwords)
- **Found by:** Adversarial review of the first fix, round 6 (data)
- **Defect:** The host was ended at the first /, so s3://KEY:SEC/RET@BUCKET and
  http://user:p/w@host were kept whole in capture.json.
- **Fix:** What stands before that / is no host unless it reads as a port; then all up to the
  last @ is the password.
- **Evidence:** New cases of a_signed_url_keeps_its_object_and_loses_what_signs_it (the old code
  not run on them; the adversary showed v0.10.3 keeping both); by hand, a capture's argv and
  endpoint.

## 3. A failed request's error carried the password of AWS_ENDPOINT_URL into report.json

- **Level:** S1, rare
- **Where:** runner/aeiou/src/object.rs (io_err, said, Store::open, check_uri, check_dir),
  endpoint.rs (parse), main.rs
- **Found by:** Release binary against a closed port, round 6 (data)
- **Defect:** object_store names a failed request by its URL, user and password included; io_err
  passed it to the terminal and the report, under both --s3 modes, for run, datagen and
  --resume. An endpoint s3://KEY:SECRET@BUCKET was taken as a bucket's name and repeated in the
  options, the texts and the report.
- **Fix:** Every library error is said without the user, the password and the signing parameters
  of its URLs. A bucket's name with an @, or a : and an @ after it, and an endpoint of another
  scheme, are refused and not repeated, for --endpoint, --resume, --settle, --grow, --shrink,
  --root and --results.
- **Evidence:** a_failed_request_is_reported_without_the_servers_password: 24 cases, all red
  before, green after; credentials_in_an_endpoint_are_refused_and_not_repeated: ten URIs over
  each option; the first fix let a secret with a / and another scheme through (the adversary's
  review).

## 4. AWS_ENDPOINT_URL with an unescaped / in its password was read as another host, and repeated or a panic

- **Level:** S1, rare
- **Where:** runner/aeiou/src/object.rs (from_env, used, unusable, hide, Store::open)
- **Found by:** Adversarial review of the first fix, round 6 (data)
- **Defect:** http://joe:12/SECRET@h was taken for the host joe with a path, the secret in the
  terminal and report.json; other such URLs panicked in object_store (exit 101).
- **Fix:** A URL variable the run will use is refused, by name and unrepeated, where the library
  fails on it or where its password's end cannot be told; an empty or unused one is let be. What
  stands before the host is left out of every error by its value.
- **Evidence:**
  a_url_of_the_environment_that_does_not_parse_cleanly_is_refused_and_not_repeated: seven
  variables, six URLs; and a_url_of_the_environment_that_works_or_is_not_used_is_left_alone:
  what the first form of the fix had stopped, now passing against MinIO.

## 5. A --hook's command was shown with its secrets in the report and in its failure

- **Level:** S1, rare
- **Where:** runner/aeiou/src/hook.rs (shown, identity, call, parse), main.rs
- **Found by:** Adversarial review of the first fix, round 6 (data)
- **Defect:** options.hooks, the options, a failing or unbound hook's message and the refusal of
  two hosts whose hooks differ held the command as given.
- **Fix:** It is shown as a capture keeps a script, and without its SHA-256 where anything was
  redacted; hosts compare by the SHA-256 over the coordinator, and a difference in the hidden
  part alone is said.
- **Evidence:** a_hooks_command_is_shown_without_its_secrets: passing, failing, misnamed, two
  hosts alike, and two that differ in the secret alone; red before, green after.

## 6. Two commands could own one root where a third had been killed as it took a dead claim over

- **Level:** S1, rare
- **Where:** runner/aeiou/src/claim.rs (At::replace)
- **Found by:** A test of claim.rs that failed under load in another fix's suite run, round 6
- **Defect:** Taking a dead claim over goes through a second name, .aeiou-claim.next. One killed
  at that step leaves it, and the next command removed it by name after reading that it was
  dead; by then it could be the .next of a live command, whose rename then moved a third one's
  file over the winner's claim, and both went on. In v0.10.2 and v0.10.3.
- **Fix:** It is taken over as the claim itself is, by a step only one can win; nobody removes a
  file of the protocol that is not its own. A v0.10.3 command beside a newer one can still do
  it.
- **Evidence:** one_of_many_wins under load: two winners in 18 of 1,746 runs before, none in
  1,828 after; a_dead_takeover_is_taken_over_not_removed fails before and passes after. A model
  of the protocol, one system call a step with a pause or a kill anywhere, finds the defect in
  the old code with three commands and nothing in the new with four.

## 7. The FAISS kit stopped on an index with a transform before its IVF

- **Level:** S2, rare
- **Where:** workloads/vector-search/faiss-ivf-ondisk/kit (search.py, params.py, faults.py,
  mkindex.py)
- **Found by:** Review, the real application, round 6 (smallkits)
- **Defect:** An OPQ or PCA index is an IndexPreTransform, which has no invlists or nprobe:
  every script stopped in an AttributeError.
- **Fix:** ivf_of takes the IVF index inside, and the queries through its transforms.
- **Evidence:** OPQ32_64,IVF256,PQ32 and PCA32,IVF256,Flat run through the whole kit; the probed
  lists' sizes sum to faiss's own ndis. test_faiss_kit_takes_an_index_behind_a_transform.

## 8. dcp-load's params.py stopped on an item that is no tensor

- **Level:** S2, common
- **Where:** workloads/checkpointing/dcp-load/kit/params.py
- **Found by:** Review, the real application, round 6 (smallkits)
- **Defect:** An epoch or an lr in rank 0's file has no size in the metadata, and the kit
  stopped in a TypeError.
- **Fix:** Such an item is kept by its length in storage_data, as the tensor whose item in the
  file is nearest that length.
- **Evidence:** Real torch 2.13 checkpoints with an epoch first, and a one-rank optimizer's, now
  fit; the kit's test holds a non-tensor item.

## 9. dcp-load's params.py left out what a rank reads from other ranks' files, without a word

- **Level:** S1, common
- **Where:** workloads/checkpointing/dcp-load/kit/params.py, README.md
- **Found by:** Review, the real application, round 6 (smallkits)
- **Defect:** Replicated state is saved once, in one rank's file, and every rank reads it there;
  the abstract's ranks read their own file only.
- **Fix:** A warning on stderr names the items and their share of a rank's bytes and reads; the
  parameters are still printed; the README's Limits say so. The abstract is not extended.
- **Evidence:** DDP: 3 of 4 items, 33.4 % of the bytes; FSDP2 with AdamW: 16 of 28, 0.1 %; an
  FSDP2 model alone: no warning.

## 10. diskann-build's params.py took an int8 or uint8 base for fp32

- **Level:** S1, rare
- **Where:** workloads/vector-search/diskann-build/kit/params.py
- **Found by:** Review, the real application, round 6 (smallkits)
- **Defect:** A base of one byte a value was read as four: degree -64 and 3.6 times the reads,
  exit 0.
- **Fix:** A base whose size is not 8 + n * dim * 4 bytes is refused with both sizes; the
  README's Limits say fp32 only.
- **Evidence:** test_diskann_build_params_from_a_trace_and_the_files_the_build_left; the output
  for a real fp32 build is byte for byte what it was.

## 11. hops.py counted part of the node cache's load of a one-shard index as a query

- **Level:** S1, common
- **Where:** workloads/vector-search/diskann-search/kit/hops.py
- **Found by:** Review, the real application, round 6 (smallkits), checking RC6 entry 31 on a
  real index
- **Defect:** Before the first query DiskANN reads the one medoid alone twice, in its loader and
  as the cache's first level; the second began a query that held the rest of the load. A marked
  search with no load lost its first query instead.
- **Fix:** All before the first mark is the load, and nothing after it is.
- **Evidence:** Real one-shard index, cache of 1,000: 1,001 queries, beam 32, node_cache 921
  before; 1,000, 4, 1,954 after, of 1,000 real queries.
  test_hops_counts_as_queries_what_follows_the_first_mark_and_nothing_before_it.

## 12. dcp-load's params.py left out half of what a rank saved in several files, without a word

- **Level:** S1, rare
- **Where:** workloads/checkpointing/dcp-load/kit/params.py, README.md
- **Found by:** The adversarial review of the fixes, round 6 (smallkits)
- **Defect:** FileSystemWriter(thread_count=2) gives rank 0 __0_0 and __0_1; the kit read the
  first alone, exit 0, or called the second another rank's.
- **Fix:** Such a checkpoint is refused, its files named: the abstract's ranks read one file
  each. The message on other ranks' files says some may be that rank's alone.
- **Evidence:** Real torch 2.13 checkpoints of two threads on one and two ranks are refused, of
  one thread taken. Both test_dcp_load_params tests fail before.

## 13. FAISS's params.py planned the threads' multiple of a search's reads

- **Level:** S1, common
- **Where:** workloads/vector-search/faiss-ivf-ondisk/kit/params.py
- **Found by:** Review, the real application, round 6 (smallkits)
- **Defect:** The abstract's threads each issue their own calls, and the kit took search.py's
  --threads and --batch as if they were the abstract's: a search of 4 threads was planned at 4
  times its reads (40,966 for 10,246).
- **Fix:** The kit takes search.py's own --threads, --batch and --queries and converts them to
  the slices faiss makes; --calls is gone; slices of unequal length are refused unless given by
  --set. After the review: --set stands in for --threads only if it gives both threads and
  batch, and a call has no more queries than there are.
- **Evidence:** Real faiss-cpu 1.15.1 touches 10,240 lists for 320 queries, planned 10,246 with
  the index's 6 reads. test_faiss_kit_builds_searches_fits_and_faults_the_case_s_index fails
  before. The review's two cases, 2,560 and 16,000 list reads planned for 640, are in the same
  test and fail before 6ceeb2cf.

## 14. hops.py fitted a cached search at a beam of 1 as one without a cache

- **Level:** S1, rare
- **Where:** workloads/vector-search/diskann-search/kit/hops.py
- **Found by:** The adversarial review of the fixes, round 6 (smallkits)
- **Defect:** A search whose every query starts with one read was taken as uncached, and at a
  beam of 1 every one does: node_cache 0, the load left out.
- **Fix:** With marks, such a search is uncached only if every first read is a medoid's sector.
- **Evidence:** Real searches at beam 1, cache 500: node_cache 534 on one shard and 718 on
  seven, 0 before; without a cache 0 as before; five earlier traces give the same parameters.
  test_hops_counts_as_queries_what_follows_the_first_mark_and_nothing_before_it.

## 15. A read past the end of a file another instance or lane wrote was planned whole without a word, and the run stopped there

- **Level:** S2, rare
- **Where:** vm.rs (Node::Read), writers.rs (note_past, unsure), run.rs (settle, the words of a
  short read), REFERENCE.md §2 and §11
- **Found by:** Review, own abstracts run against their plans, round 6 (core2)
- **Defect:** A walk that wrote nothing to an as_written file does not know its size and plans a
  read for all it asks. The dry run and the run's space check did not say that the writes shown
  end before that, and the run's stop spoke of a dataset's corpus.
- **Fix:** Both warn, once a read of the document, and say to state the length. The run cannot
  tell such a read from one the storage cut, so its stop says both, the storage first. No plan
  changes.
- **Evidence:**
  writers::a_read_past_the_end_others_gave_a_file_is_said_where_the_reader_wrote_nothing and
  a_run_says_before_its_gate_that_it_will_stop_at_such_a_read, failing before and passing after;
  a_file_the_storage_cut_is_not_laid_to_the_abstract, for what a first form of the fix, found in
  review, told the reader of a cut file.

## 16. With OUT a link, b200.sh packed the link and none of the results

- **Level:** S1, rare
- **Where:** kit/b200.sh (pack_results)
- **Found by:** Review, a stand-in node, round 6 (b200kit)
- **Defect:** Tar was given the last part of OUT's name, so a linked OUT made a tarball of one
  link, said to be packed, its checksum OK.
- **Fix:** The files are packed by name from the directory OUT leads to.
- **Evidence:** test_results_on_a_linked_directory_are_packed_and_not_the_link: the tarball held
  `out` alone before; it holds compute/compute.json after.

## 17. b200.sh rewrote b200.env in OUT, and no later engine, status, or stop worked

- **Level:** S2, rare
- **Where:** kit/b200.sh (redact)
- **Found by:** Review, a stand-in node, round 6 (b200kit)
- **Defect:** The token's value was replaced in every file under OUT; HF_TOKEN=<redacted> is a
  syntax error to the shell that reads b200.env.
- **Fix:** Only the files that are packed are cleaned.
- **Evidence:** The same test: `all` ended with 1, both floors failed, before; exit 0 and the
  person's files unchanged after.

## 18. A phase, its cap, or b200.log moved to another disk and linked was packed as the link alone

- **Level:** S1, rare
- **Where:** kit/b200.sh (leads, files, unfollowed, pack_results, pack_traces), B200.md
- **Found by:** Adversarial review of rc7-b200, round 6
- **Defect:** Tar packs a link as a link: a floor's results or its 75 GB of trace were missing
  from the tarballs, with "results packed" and exit 0. In v0.10.3 too.
- **Fix:** Those links are followed, but none to a directory that holds OUT; any other link is
  named in the log and not followed.
- **Evidence:** test_a_phase_or_a_capture_moved_to_another_disk_and_linked_is_packed: both
  tarballs' names listed in full; it held the links before.

## 19. HF_TOKEN stayed in a packed log that holds a NUL byte

- **Level:** S1, rare
- **Where:** kit/b200.sh (redact)
- **Found by:** Adversarial review of rc7-b200, round 6
- **Defect:** Grep -I passes over a file with a NUL byte as no text, so the token went into the
  tarball to send, with no word. In v0.10.3 too.
- **Fix:** Every file that is packed is searched, whatever its bytes (-a).
- **Evidence:** test_a_token_in_a_log_with_a_nul_byte_is_taken_out: the token in the tarball
  before; after, taken out and every other byte as it was.

## 20. A corpus or a fit of blocks other than 64 tokens was replayed as other prompts

- **Level:** S1, rare
- **Where:** kit/heldout.py (of_blocks, load_fit, Corpus), kit/b200_load.py (run), kit/b200.sh
  (ph_corpus, checks)
- **Found by:** Review, a stand-in node, round 6 (b200kit)
- **Defect:** A block was counted as 64 tokens whatever the header said: 4,545 tokens recorded,
  2,304 sent, with no word.
- **Fix:** Such a trace or fit is refused by name, by the corpus phase, and (mended after its
  review) by the check, before an engine is loaded.
- **Evidence:**
  test_a_trace_or_a_fit_of_other_blocks_is_refused_and_not_sent_as_shorter_prompts: not raised
  before, raised after; 64 passes. test_a_corpus_or_a_fit_of_other_blocks_stops_the_check failed
  on the first fix; each caller of load_fit undone in turn fails
  test_every_command_of_heldout_refuses_a_fit_of_other_blocks.

## 21. An interrupt just as a phase of b200.sh began left the phase running, and stop could not find it

- **Level:** S2, rare
- **Where:** kit/b200.sh (interrupted, work, halt)
- **Found by:** A test that failed 2 times in 30, looked into; the fixer of b200kit, round 6
- **Defect:** Work starts a phase and then notes its process in work.pid; a signal in between
  was acted on at once, halt found no phase, and it ran on, with the engine it starts, unknown
  to stop. In v0.10.3 too.
- **Fix:** The signal is kept until the process is noted, and halt is given the process itself.
- **Evidence:** test_an_interrupt_before_the_phase_s_process_is_noted_ends_it_too, the moment
  held open 3 s, dash and bash, three kinds of interrupt: all 6 failed before and pass after;
  the test that failed at times passed 30 of 30.

## 22. b200.sh packed everything under OUT, HF_HOME's token and model among it

- **Level:** S1, rare
- **Where:** kit/b200.sh (is_ours, ours, others, pack_results, pack_traces), B200.md
- **Found by:** Review, a stand-in node, round 6 (b200kit)
- **Defect:** All of OUT less a few names went into the tarball to send: with HF_HOME there, its
  token file in clear and the model, after each phase. Any DIR/cap went into the traces.
- **Fix:** Only what the script makes is packed, by name; the log names what else lies in OUT
  and was left out. (Mended after its review: those names go to the terminal, not into b200.log,
  which is sent; status lists the phases alone.)
- **Evidence:** test_only_what_the_script_made_is_packed_or_changed, failing before and passing
  after; a phase's files are all there.

## 23. b200.sh's check took a download of the model cut short for the model

- **Level:** S2, rare
- **Where:** kit/b200.sh (model_held, fetched, checks), B200.md
- **Found by:** Review, a stand-in node, round 6 (b200kit)
- **Defect:** Any directory under snapshots/ counted as the model held, so neither the room nor
  the right to fetch the rest was asked for.
- **Fix:** Held means every file the weights' index names, or as many as their own names say, is
  in the snapshot, where huggingface_hub names a file only once it is whole. (Mended after its
  review: the snapshot is that of --revision, and what the cache holds already is taken off the
  110 GB.) The room asked for is 115 GB, the weights being 114.6 (110 before).
- **Evidence:** test_a_model_whose_download_was_cut_short_is_not_held: the check passed before,
  exit 1 with both reasons after. A plain directory still passes.
  test_the_rest_of_a_model_needs_the_room_of_the_rest,
  test_the_snapshot_that_vllm_is_told_to_read_is_the_one_looked_at, and
  test_weights_without_an_index_are_held_as_their_names_say failed on the first fix.

## 24. A store's log counted the capture's own anchors as the application's requests

- **Level:** S1, rare
- **Where:** runner/aeiou/src/objectlog.rs `pass`
- **Found by:** Round 6 finder (trace), finding 4
- **Defect:** The two HEADs `aeiou-trace capture --endpoint` sends to mark its start and end
  were read as two stats of the application in metrics, export, and digest of the store's log.
- **Fix:** A HEAD of a key whose last part is aeiou-anchor-ID-start or -end is left out and
  counted under `anchors_left_out`.
- **Evidence:** the_captures_anchors_are_not_the_applications_requests: 4 stats before, 2 after,
  names like an anchor's kept.

## 25. An export could list a refused mkdir before the one that made the directory, and its replay failed

- **Level:** S2, common
- **Where:** runner/aeiou/src/export.rs `Exporter::made`, `ids`
- **Found by:** Round 6 finder (trace), finding 5
- **Defect:** Of calls racing to make a path, one refused with EEXIST can return first; in that
  order the replay made the path by it and the call that had made it failed the run.
- **Fix:** The call that made it is written before those refused for it, or they after it where
  it would pass its own lane's lines.
- **Evidence:** a_call_that_made_a_path_is_written_before_those_refused_for_it; raced mkdirs on
  two nodes, 4 of 4 replays exit 1 before and 0 after; a DCP save exits 0.

## 26. Files spread over directories by their hash were a template a directory

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs `FansSeen`, `fan_marks`; export.rs `Ahead`
- **Found by:** Round 6 finder (trace), finding 3
- **Defect:** A directory of two hex digits was read as digits and letters, so `ab/<sha256>.kv`
  made 44 sites and two runs of one program were 56 differences apart.
- **Fix:** Such names are a hex field where the paths of the trace, all read in the pass before
  the digest's, show them to be the first digits of the hashes below.
- **Evidence:** a_directory_of_a_hashs_first_digits_is_a_field (10 layouts, both orders);
  kv2a/kv2b 3 templates each, accepted with 0 differences; a real git repository reads
  .git/objects/{a:x2}/{b:x38}.

## 27. The dry run of a trace took an unlinked, still open file for the new one of its name

- **Level:** S1, rare
- **Where:** runner/aeiou/src/metrics.rs `trace_walk`, `Stream::record`
- **Found by:** Round 6 finder (trace), finding 6
- **Defect:** Each open's file was kept by its path, so an open of a file made again under its
  name replaced the first open's file.
- **Fix:** A trace's files are kept by open id, as the trace's own metrics keep them.
- **Evidence:** a_dry_run_of_a_trace_knows_a_file_by_its_open: the two documents differed (12488
  distinct bytes against 8392), now equal; dl.py deleted now equal.

## 28. Two processes that held the same descriptor were given one descriptor table

- **Level:** S1, common
- **Where:** runner/aeiou/src/strace.rs `Tracer::file`, `forget`
- **Found by:** Round 6 finder (trace), finding 1
- **Defect:** A task whose first descriptor another task held too (Python's fstat of its
  standard input) took that task's whole table, though the trace shows whose child each is, or
  they are two nodes of a capture set.
- **Fix:** Tables are joined only within a node and where neither task's clone is shown; a kept
  table remembers its node.
- **Evidence:** two_processes_that_hold_the_same_descriptor_keep_a_table_each (9 layouts); a
  three-node set 716 descriptors_without_open to none; par2 32 runs of 1 op to 2 of 16; no
  committed or published trace moves.

## 29. A file written under a Rust temporary name was a template and no save

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs `split_tmp`, `split_seen`
- **Found by:** Round 6 finder (trace), finding 2
- **Defect:** Safetensors writes under `.tmp` and six random letters or digits before its
  rename: a template a file, no save site, two runs of one program unlike.
- **Fix:** Those six are a text field once a second name confirms it, two all-lowercase names
  confirming nothing.
- **Evidence:** a_rust_temporary_name_is_one_field_once_a_second_is_seen; the pairs st_a/st_b
  and hs_a/hs_b now accepted with 0 differences.

## 30. An export's creates could name a file that was there before the trace, and --clean-namespaces removed it

- **Level:** S1, rare
- **Where:** runner/aeiou/src/export.rs `learn`, `made`
- **Found by:** The adversarial review of rc7-trace, F2
- **Defect:** A path a call was refused for (EEXIST) and the trace then made again, its
  directory renamed away or its removal returning late, was listed; a mkdir's EEXIST never
  showed a path, in v0.10.3 too.
- **Fix:** Whatever a call showed there is not listed, nor a path whose removal began before its
  making returned; a rename or a removal forgets the calls refused below it.
- **Evidence:** a_path_a_call_showed_there_is_not_created (8 cases, 2 orders); rot.py replayed
  with --clean-namespaces: the person's model.pt gone before, kept now; 12,000 fuzzed races: no
  input listed where v0.10.3 listed none, and no replay (by a model of the lines) that fails
  where v0.10.3's passed.

## 31. A trace of today's `mv` could not be replayed

- **Level:** S2, common
- **Where:** runner/aeiou/src/strace.rs (renameat2's flags), trace.rs `check_root`
- **Found by:** The adversarial review of rc7-trace, P4
- **Defect:** `renameat2` with RENAME_NOREPLACE was left out of the export, so the names it made
  were taken for inputs that must exist, and the replay was refused.
- **Fix:** It is a `rename` line, but where refused with EEXIST or EINVAL. A `link` has no op:
  the refusal names the calls left out.
- **Evidence:** export_notes_and_leaves_out_what_the_trace_file_cannot_say,
  a_missing_input_is_said_to_be_perhaps_a_links; a real mv script replayed, v0.10.3 refuses it.

## 32. `--clean-namespaces` removed what was there before the trace, where the trace had renamed it

- **Level:** S1, rare
- **Where:** runner/aeiou/src/export.rs `renamed`, `shown`; trace.rs `made`, `check_root`,
  `clean`
- **Found by:** The fixer, beside the review of rc7-trace; decided 2026-12-31
- **Defect:** `mv out out.old; mkdir out`: the export listed `out.old` in `creates`, so after
  one replay a second with the option deleted the person's data; and a listed directory was
  removed with all that was in it. And where the trace then wrote the same names in the
  directory made again (`out/model.pt`), they were listed: the first replay of a faithful tree
  was refused, and the option deleted the person's file.
- **Fix:** A rename's destination is listed only where the trace made its source, with each path
  it made below; another is in the header's new `moved_to`, needed absent and never removed. A
  listed directory is removed only when empty. An older file's renamed inputs are kept too. A
  second replay may need the tree put back (DESIGN_REVIEW.md §3.58). Nothing at or below a path
  renamed away that the trace had not made is listed, nor cleaned from an older file's list.
- **Evidence:** clean_namespaces_keeps_what_the_trace_did_not_make (v0.10.3's header too),
  a_path_a_call_showed_there_is_not_created; 10,000 random traces, one listing a person's item
  (two racing renames of one name, a stated limit). The reviewer's 39 programs and 5 more, three
  replays each: 8e93d9f3's export loses nothing by --clean-namespaces but a file opened with
  O_CREAT alone that no call shows (stated).

## 33. An eBPF capture killed outright lost its last 8 MiB of records, a slow program's all of them

- **Level:** S1, rare
- **Where:** ebpf.rs (read_loop)
- **Found by:** Review, strace and eBPF captures of one program compared, round 6 (ebpf)
- **Defect:** The reader wrote syscalls.bin when 8 MiB were buffered or at the end.
- **Fix:** It writes what it holds once a second; CAPTURE.md says what is still lost.
- **Evidence:** a_killed_capture_of_a_slow_program_keeps_all_but_its_last_second: no call in the
  converted trace before; all 100 reads after.

## 34. A 32-bit program's calls were read with the 64-bit call table, the capture complete

- **Level:** S1, rare
- **Where:** capture-ebpf main.rs (sys_enter), ebpf.rs (base_layout, incomplete_because)
- **Found by:** Review, strace and eBPF captures of one program compared, round 6 (ebpf)
- **Defect:** The probes went by the call's number alone, so an ia32 read was a close.
- **Fix:** The probe asks the task whether its call is a 32-bit one, leaves it out and counts
  it; the capture is not complete and says why.
- **Evidence:** a_32_bit_program_s_calls_are_said_not_traced: complete true before; false, with
  2 calls counted, after.

## 35. contest.py with its output inside the IO500 directory copied the copy into itself

- **Level:** S2, rare
- **Where:** io500/kit/contest.py (patch_io500)
- **Found by:** Review, a stand-in IO500, round 6 (ebpf)
- **Defect:** Copytree went down into the directory it was making until the path was too long.
- **Fix:** That directory is left out of the copy.
- **Evidence:** test_contest_s_output_inside_the_io500_directory_is_not_copied_into_itself:
  shutil.Error before; built after.

## 36. io_uring completions past a full completion ring were lost with no word

- **Level:** S1, rare
- **Where:** capture-ebpf main.rs (io_uring_cqe_overflow), ebpf.rs, ebpf_text.rs (cqe, sqe)
- **Found by:** Review, strace and eBPF captures of one program compared, round 6 (ebpf)
- **Defect:** The kernel says them at another tracepoint than io_uring_complete.
- **Fix:** That tracepoint is traced too, the request found by its user_data; several with one
  user_data, or a request lost, make the capture incomplete.
- **Evidence:** io_uring_completions_past_a_full_ring_are_whole_or_not_complete: 409,600 of
  1,048,576 bytes and complete before; all of them after.

## 37. io_uring reads and writes that skip their completions were in no number, unsaid

- **Level:** S1, rare
- **Where:** ebpf_text.rs (sqe, skipped), ebpf.rs (incomplete_because), strace.rs (finish)
- **Found by:** Checking the mended fixes, round 6 (ebpf)
- **Defect:** One that succeeds under IOSQE_CQE_SKIP_SUCCESS posts no completion, and bytes are
  counted at the completion; those last in flight were taken as done.
- **Fix:** They and the bytes they asked for are counted as uring_skipped, which makes the
  capture incomplete; none of their bytes is counted.
- **Evidence:** A program of 256 such reads and others: complete with 163,840 of 1,048,576 bytes
  before; not complete, 131,072 counted and 917,504 said, after. Two tests, failing before.

## 38. Files registered with io_uring by the ring's registered index were unknown, unsaid

- **Level:** S1, rare
- **Where:** ebpf_text.rs (register)
- **Found by:** Review, strace and eBPF captures of one program compared, round 6 (ebpf)
- **Defect:** The converter dropped such a registration, so reads of the files named none.
- **Fix:** It is the one ring the calling thread can have registered; where that is several, the
  capture is not complete.
- **Evidence:** files_registered_by_a_ring_s_index_are_known_or_not_complete: 0 of 1,048,576
  bytes and complete before; all of them after.

## 39. Reads of a file received over a socket were left out with no word

- **Level:** S1, rare
- **Where:** ebpf_text.rs (moves_data, sqe, iocbs), capture.rs, aeiou_trace.rs (note_unnamed)
- **Found by:** Review, strace and eBPF captures of one program compared, round 6 (ebpf)
- **Defect:** A call on a descriptor the trace saw no open of was counted in the conversion
  alone.
- **Fix:** One only a file takes makes the capture incomplete; a plain read or write is noted by
  the capture, metrics, and digest; a map is counted in capture.json. pidfd_getfd's descriptor
  is treated the same.
- **Evidence:** reads_of_a_received_descriptor_are_said: complete true and no note before; not
  complete, and noted, after; a pipe's and shared memory's stay complete.

## 40. A capture of a program with a sparse table of registered files was always incomplete

- **Level:** S2, rare
- **Where:** ebpf_text.rs (register)
- **Found by:** Adversarial review of round 6's fixes, part three (ebpf)
- **Defect:** IORING_RSRC_REGISTER_SPARSE gives a count and no array, and the converter took the
  count for elements not copied.
- **Fix:** Its count is 0.
- **Evidence:** a_slot_changed_out_of_sight_is_of_no_known_file, and the reviewer's chain and
  alloc: 16 elements not copied, incomplete, before; complete and whole after.

## 41. A registered io_uring slot changed out of the trace's sight kept its old file's name

- **Level:** S1, rare
- **Where:** ebpf_text.rs (register, sqe, cqe)
- **Found by:** Adversarial review of round 6's fixes, part two (ebpf)
- **Defect:** IORING_OP_FILES_UPDATE, a file passed by IORING_OP_MSG_RING, and an update by the
  index of one of several rings left the slot a file it does not hold; the capture was complete.
- **Fix:** Such slots are of no known file from there, and a read or a write of one, at any
  offset, makes the capture incomplete. An open into a slot, still in flight when something else
  read or changed the slot, was taken at the wrong moment too (the round's own fixes did that;
  v0.10.3 did not).
- **Evidence:** reads_of_a_slot_changed_out_of_sight_are_of_no_file: the same programs under the
  binary before credit 5,000 bytes to the wrong file, complete; none, and not complete, after.
  While a request that changes a slot is in flight only its own chain is told what is there:
  a_slot_with_an_open_in_flight_is_its_chain_s_alone.

## 42. dcp_load read each item's end in one fill under a 4 KiB buffer

- **Level:** S1, common
- **Where:** workloads/checkpointing/dcp-load/dcp_load.py
- **Found by:** Review, the real application, round 6 (smallkits)
- **Defect:** With st_blksize 4096 (ext4, XFS, tmpfs) the zip reader's fill at an item's last
  4,096 bytes ends at its end, so each later step back is a fill; the abstract had them for the
  file's last item only, 60 reads for 89.
- **Fix:** The steps back are fills for every item longer than a buffer of 4,096 or less; an
  item that ends within 4,096 bytes of the buffer goes on from the buffer's end.
- **Evidence:** The same seeks and reads in the same order as torch 2.13 at 4096 for four
  checkpoints; no op moved at 5000 bytes to 4 MiB.
  test_dcp_load_steps_back_through_each_item_s_end_under_a_4096_byte_buffer.

## 43. diskann_build read a base of one block or less row by row

- **Level:** S1, rare
- **Where:** workloads/vector-search/diskann-build/diskann_build.py
- **Found by:** Review, the real application, round 6 (smallkits)
- **Defect:** DiskANN's reader caches the smaller of 64 MiB and its file; the abstract planned a
  small base as a last partial block, 2,000,375 seeks and 46,435 reads for 192 and 15,210.
- **Fix:** A base no longer than a block is one read and three seeks a pass.
- **Evidence:** Every pass over the base is the real build's at 51 MB; a 77 MB base is planned
  as before. test_diskann_build_reads_a_base_no_longer_than_a_block_in_one_read.
