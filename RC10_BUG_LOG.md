# Release-candidate 10 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The ninth round of the big polishing step, started at dc2e9fd0 (v0.10.6, 2027-01-01), after rounds
1 to 8 (`RC2_BUG_LOG.md` to `RC9_BUG_LOG.md`). Its scope is round 8's, since that round found eleven
bugs there that an ordinary user would have met: the trace tools, and the scripts that turn an
application's data into parameters. Levels and reach are those of `RC6_BUG_LOG.md`: S1 (wrong
results, lost data, or a secret in a file that is shared) and S2 (a crash, a hang, or a valid run
refused) are fixed and stand here; S3 and S4 are only listed, in `RC10_MINOR.md`. Every fix was
attacked before its push by an agent that neither found the bug nor wrote the fix, and again after
each mending. A fix that moves a published number is not here until the user has accepted it.

## 1. aeiou-params safetensors refused a vocabulary its --tp does not divide, which vLLM serves

- **Level:** S2, common
- **Where:** `builder/aeiou/params.py` (`safetensors_table`); aeiou-params(1),
  `builder/REFERENCE.md`, safetensors-load's README
- **Found by:** Tables of small models saved by transformers: a vocabulary of 49,155, and a
  Llama with one token added.
- **Defect:** Every split tensor had to divide by `--tp`, but vLLM pads the vocabulary's rows to
  a multiple of 64 and its last ranks read fewer, so such a model got no table at any usual
  degree.
- **Fix:** The token embedding and the LM head, known by name, are taken where `--tp` divides
  the padded rows, and stderr gives vLLM's rows rank by rank beside the plan's equal parts.
  Whisper's `decoder.embed_tokens`, told from OPT's by the encoder beside it, is whole on every
  rank in vLLM: refused as before, and named on stderr where `--tp` divides it. Every other
  uneven tensor is refused as before.
- **Evidence:** test_safetensors_takes_a_vocabulary_the_tp_degree_does_not_divide and
  test_safetensors_does_not_take_a_speech_decoder_s_embedding_for_a_split_vocabulary fail before
  and pass after; the ranks' total is vLLM 0.30's own loader's for models of 260 and 32,001
  tokens.

## 2. aeiou-params safetensors counted a model twice where its directory holds it twice

- **Level:** S1, rare
- **Where:** `builder/aeiou/params.py` (`model_twice`); aeiou-params(1), `builder/REFERENCE.md`
- **Found by:** A glob over a directory with the sharded files and consolidated.safetensors.
- **Defect:** Both copies went into the table, 68.79 MiB planned for 34.28, with exit 0 and
  nothing on stderr.
- **Fix:** Files the index does not name that hold the same tensors by name and shape, or
  consolidated*.safetensors that does by shape, are refused beside the others, since vLLM 0.30
  and transformers read different ones. The message gives the `--column` and `--row` Mistral's
  names need. Files that hold other tensors are counted as before, and stderr says so.
- **Evidence:** test_safetensors_refuses_a_model_given_twice fails before and passes after; with
  the options as the message gives them the plan of a consolidated file at tp 2 is vLLM's
  loader's to the byte, 36,312,064.

## 3. aeiou-params safetensors planned every rank to read Mixtral's experts whole and did not say so

- **Level:** S1, common
- **Where:** `builder/aeiou/params.py` (`safetensors_table`); aeiou-params(1),
  `builder/REFERENCE.md`
- **Found by:** Small models of some twenty shapes, those vLLM 0.30 loads on a CPU against its
  own loader, after the attack on this round's fix.
- **Defect:** A tensor whose name matches neither default regex is replicated: 86 % of a small
  Mixtral's weight matrices were planned whole on every rank, where vLLM reads 0.1 % so, with
  nothing on stderr. Known until now as a minor finding: RC7_MINOR.md's line on names that are
  not Llama's, RC8_MINOR.md's on Mixtral, and RC9_MINOR.md's on gpt-oss.
- **Fix:** At `--tp` over 1, where a tenth or more of the weight matrices' bytes (the
  vocabulary's aside) is planned whole on every rank, stderr gives the share and the largest
  such tensor. The man page gives the `--column` and `--row` for Mixtral and OPT. No default
  changes, so no table does.
- **Evidence:** test_safetensors_says_what_every_rank_is_planned_to_read_whole fails before and
  passes after; with the man page's options, as typed, the ranks' total is vLLM's loader's to
  the byte at tp 2, 4, and 8 for both models (Mixtral at 8: 40,162,304).

## 4. cc_timing.py counted a sub-agent's transcript as a session

- **Level:** S1, common
- **Where:** `workloads/kvcache/lmcache-local-disk/kit/cc_timing.py` (`measure`)
- **Found by:** The README's own command on a directory of recent transcripts, the files counted
  apart.
- **Defect:** A sub-agent's file also holds lines with a timestamp and no `isSidechain`
  (`api-request`), so it was not empty once its marked lines were dropped, and `sessions` was
  several times too large.
- **Fix:** A file is a session when it holds a user's or an assistant's line of the main
  agent's.
- **Evidence:** test_cc_timing_counts_the_sessions_and_not_the_sub_agents_files fails before and
  passes after; on real transcripts the count is the main sessions' and no other number of the
  output changes.

## 5. heldout.py stopped in the middle with a KeyError ('mainFb', 'subFb') on a fit of few sessions

- **Level:** S2, rare
- **Where:** `workloads/kvcache/lmcache-local-disk/kit/heldout.py` (`generate`)
- **Found by:** `heldout.py check` with the fits of each half of forty AgentX sessions
  ('subFb'); the attacker's 81 fits of 1 to 8 sessions.
- **Defect:** The fit held no step after a fresh prompt of some size, most often the main
  agent's (`mainFb`), and the generator looked that row up; check lost its remaining cases.
- **Fix:** The step is an extension, what `agentx.py sessions` itself gives a class of no steps.
  A fit with the row draws as before.
- **Evidence:** test_heldout_draws_a_step_after_a_fresh_prompt_that_the_fit_never_saw_one_follow
  fails before and passes after; the check that stopped after 8 of 16 cases ends with all 16; of
  81 fits of 1 to 8 corpus sessions 19 stopped on such a missing row before and none after (2
  still stop on another, 'z_sub', listed in RC10_MINOR.md).

## 6. A prompt trace whose block ids hold over all its sessions was fitted as if each session's were its own

- **Level:** S1, rare
- **Where:** `workloads/kvcache/lmcache-local-disk/kit/trees.py` (`fit`), `heldout.py`
  (`of_blocks`), and `agentx.py` (`own_ids`) beside it; `builder/REFERENCE.md`
- **Found by:** Sixty chat sessions behind one system prompt, its block ids the same in all,
  `blocks: "trace"`.
- **Defect:** Nothing read the header's `blocks` (or the corpus's `hash_id_scope`): a shared
  prompt no agent went back to after a cut was planned stored once a session, 5,166 chunk writes
  for about 966, and heldout.py agreed.
- **Fix:** Refused by name, with what to write in the file to fit it, and what is then lost:
  anything the sessions share but their main agents' prefix and their sub-agents'.
  prefix_source.py, which looks within a session only, takes either scope (refused by the first
  commit, mended by the second).
- **Evidence:** test_a_trace_whose_block_ids_hold_over_all_its_sessions_is_refused fails before
  and passes after; twelve AgentX sessions give the same bytes as before from every command
  changed, and the whole corpus the committed trees.fit.json and sessions.fit.json.

## 7. A strace capture that was killed was read as whole

- **Level:** S1, common
- **Where:** runner/aeiou/src/bin/aeiou_trace.rs, capture_incomplete
- **Found by:** R10 trace finder, finding 2
- **Defect:** The record written at the start names trace.txt but has no sum of it, and the
  missing sum was taken for another trace's: no warning and no note.
- **Fix:** A record without a sum is of the trace.txt beside it, as it was for the eBPF source.
- **Evidence:** a_killed_strace_capture_is_read_as_incomplete (a real capture killed) and
  an_incomplete_capture_is_said_so_in_every_document_made_of_it (metrics, digest, export,
  compare; the cases that must not warn), both red before; the real captures kg, kgx, k_strace.

## 8. Saves deleted through io_uring were kept, decided

- **Level:** S1, rare
- **Where:** runner/aeiou/src/digest.rs, by_other_names
- **Found by:** R10 trace finder, finding 3
- **Defect:** The notes count a ring's UNLINKAT and RENAMEAT, which name no path, but retention
  was decided without them and the owner's keep refused.
- **Fix:** Where the notes count them retention is undecided, a rename leaves new_names
  undecided too, and a ring's LINKAT counts as linkat does.
- **Evidence:** a_removal_the_trace_cannot_place_leaves_retention_undecided, red before; the
  real capture rt_io_uring_ebpf takes the answer keep 2.

## 9. A capture set that lost a node was refused

- **Level:** S2, rare
- **Where:** runner/aeiou/src/capset.rs, Set::open, left_out
- **Found by:** R10 trace finder, finding 4
- **Defect:** A rank lost during the capture ends the coordinator before any node's end is
  recorded, so the set's record holds no node and every reader stopped.
- **Fix:** The nodes are found by their own records: rank 0's, and those beside its directory of
  the same capture: a node let go between rank 0's coming to the start and its command's end, by
  the records, within the clocks' bounds (0.2 s at the least), since a coordinator has its
  address to itself; the warning names the ranks missing.
- **Evidence:** a_set_that_lost_a_rank_is_read_from_the_others (three real ranks, one killed)
  and a_set_that_lost_a_node_is_read_by_the_nodes_there_are, both red before; the real set s2
  reads ranks 0 and 2. A real job killed and started again 1 s later on the same port: ranks 0
  and 2 read, rank 1 said to be missing.

## 10. A loader that opens a shard for each record was decided a draw of shards

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs, selection_of's caller site_of, fact_bound,
  Parts::judged, selection_by_parts, alike_but_a_few, come_to_once
- **Found by:** Round 9's review of the trace tools (MosaicML's MDSReader, numpy's mmap_mode);
  the attack on the first version of the fix (an indexed tar, a shard's index read by each
  worker, nanoGPT's get_batch, one Parquet file)
- **Defect:** Selection was judged by the files alone, so a shard opened again for another
  record read as a file drawn again: choose, decided, and the true answer consume and the true
  count of passes refused. An indexed tar was refused the same way, and one file mapped anew for
  each batch (nanoGPT) was hundreds of whole passes, decided.
- **Fix:** Each open keeps where its data began. Where a file's opens read different parts of it
  or mapped it, a draw stands only where the parts come again as a draw's do, without each
  file's first and last part and a lane's second touch running of one part; else undecided, or
  consume, and a least number of passes only where the parts are consume. One file's parts never
  decide choose; a file each process comes to once is judged by its passes as before. A part of
  an epoch with a row group or a whole file read for each record is still choose, as before: the
  trace does not tell it from a draw (RC10_MINOR.md).
- **Evidence:** a_shard_opened_for_each_record_is_no_draw_of_shards,
  what_is_read_again_for_other_records_is_no_draw and
  a_file_each_process_loads_once_is_passes_over_it, each red before its part of the fix. Of 45
  real captures v0.10.6 refuses the true selection or passes in 43, this in 3 (Parquet row
  groups smaller than the reader's 64 KiB read of the foot). No shape of a table of 115 orders
  and 60 selections moved.

## 11. The keys of an S3 server access log were decoded once, and S3 writes them encoded twice

- **Level:** S1, common
- **Where:** runner/aeiou/src/objectlog.rs, s3_key
- **Found by:** Round 9's review of replay, finding 3
- **Defect:** date%3D2026-01-01/part%20000.parquet was a key's name in metrics, digest, and
  export, and a listing and the objects it listed were in two directories.
- **Fix:** The key is the one the request line names, in either host style, whether its field
  was encoded once or twice. Where that names none, the field's, decoded twice, or once for
  BATCH. and S3. operations.
- **Evidence:** an_s3_log_s_key_is_the_one_its_request_line_names, red on v0.10.6; the finder's
  three logs (requests.jsonl, encoded twice, encoded once) export the same paths

## 12. A program that only opened an io_uring had its appended logs in doubt under strace, and no tree replayed

- **Level:** S2, common
- **Where:** runner/aeiou/src/strace.rs, ring_works, held_bytes; export.rs, sized; trace.rs,
  check_kept; exclude.rs
- **Found by:** Round 9's review of replay, finding 2
- **Defect:** Any io_uring_setup, a refused one too, put every log a program appends to in
  doubt, and a run refuses a file in doubt wherever it is. Node and torchrun open a ring for
  epoll.
- **Fix:** A ring casts doubt only once something is submitted to it, or where the kernel polls
  it or its flags are not told. Where doubt stays, the header's in_doubt_sizes has the size the
  log had before the trace's first append, and a run takes a file of exactly that size and never
  removes it. The refusal names both sizes, the ring, and --source ebpf.
- **Evidence:** a_ring_casts_doubt_only_where_it_may_have_written_and_the_size_before_is_told
  and a_file_in_doubt_of_the_size_the_trace_found_is_taken_for_it, red on v0.10.6; real Node and
  torchrun captures replay on the tree from before, and the same tree results

## 13. A file another process found before the call that made it returned was no tree's

- **Level:** S2, common
- **Where:** runner/aeiou/src/export.rs, made, met, empty_at, may_precede, renamed; strace.rs,
  shows_else, nothing_at
- **Found by:** Round 9's review of replay, finding 1
- **Defect:** A poller's stat or open can return before the rename, mkdir, or creating open that
  made the file does. The export took the name for the application's own data: in no list, and
  every replay refused.
- **Fix:** Where nothing of a person's can have been at the name, the finder's call overlapped
  the maker's, and nothing else shown or hidden may have made it, the name is the trace's and
  the maker's line goes before the finder's. What proves a name empty is one rule, empty_at:
  told ENOENT, or made by the trace, or below a directory it made, before; nothing not the
  trace's shown there since; none ever brought there or above by a rename, none in flight. Not
  for an open with O_CREAT and neither O_EXCL nor O_TRUNC. Two siblings in the same window: a
  second poller, and a stat that returned after another worker removed the file.
- **Evidence:** a_name_found_before_the_call_that_makes_it_returned_is_the_traces, red on
  v0.10.6, and a_persons_file_is_not_the_traces_by_a_call_told_earlier_that_none_was_there, red
  on the fix's first form, which listed a person's file renamed to the name, and another
  program's log (adversary), and another program's file renamed on (the fixer's simulator).
  Captures of pollers, flags, mkdirs, claims and loops replay under strace and eBPF, and again
  with --clean-namespaces on what the first left, the adversary's six among them. The simulated
  races are with the bug of a rename that returned late, below.

## 14. A rename that returned after its name was made anew was taken to have moved what was made

- **Level:** S1, rare
- **Where:** runner/aeiou/src/export.rs, renamed, make, carried_on, disown; strace.rs, the
  renames in flight
- **Found by:** The attack on this round's fixes, finding 3; two more orders by the fixer's
  simulator
- **Defect:** Mv out out.old in one process, mkdir out in another that returned first:
  out/result.txt, a person's, was in creates, the refusal advised --clean-namespaces, and that
  removed the file. In v0.10.6 too. Possible on a real kernel, never seen there.
- **Fix:** A rename moves the trace's own only where it cannot have met another at the name, not
  where it overlapped the call that made it; what two overlapping calls put at one name is the
  trace's only if both are. What a rename brought is known once it returns: refused, it brought
  nothing; done, with its name renamed on meanwhile, its file is followed there and is the
  application's, or in doubt as it was. The first form took any rename in flight to have brought
  a person's file, a regression, never released: in a queue whose workers claim files by rename,
  a loser still in flight took the winner's done/N out of creates, and the second replay with
  --clean-namespaces was refused. Renames that overlapped may have been done in another order
  than they returned in, so it is looked for again until no new name comes, 16 times at most:
  mine>a>b>c told in the reverse order left c in creates, in v0.10.6 too.
- **Evidence:** a_rename_that_returns_after_its_name_was_made_again_moved_what_was_there_before,
  red before. 24 captures of two real queues (Python's rename, mv), 6 each by strace and eBPF:
  names lost from creates in none, and every replay v0.10.6 passes passes, twice. 126,000 random
  races, queues, losers, NOREPLACE, EXCHANGE, links, and kills in them: in the 36,000 of queues
  no name of a person's listed and no replay of v0.10.6's lost (25 % more pass both); in the
  others a person's file listed in 11, each listed by v0.10.6 too (353), 3 by a hard link and 8
  by a process killed in its call; 6 replays newly refused with no exchange in them, the file in
  doubt or a person's. The 6 orders of three overlapping renames and the 24 of four: c, or d, in
  creates in none

## 15. A name the trace exchanged with a person's was listed as its own, and a replay removed the person's file

- **Level:** S1, rare
- **Where:** runner/aeiou/src/export.rs, exchanged, list; strace.rs; trace.rs, check's refusal
- **Found by:** The attack on this round's fixes, finding 5
- **Defect:** Mkdir cur.new; write cur.new/a; renameat2(cur.new, cur, RENAME_EXCHANGE): the
  exchange has no line and the export forgot it, so cur.new and cur.new/a stayed in creates. On
  the tree the program left they are the person's old cur, and aeiou run --clean-namespaces
  removed them, exit 0. In v0.10.6 too.
- **Fix:** What is listed at either name or below it, and what the trace makes or brings there
  later, is in in_doubt: it must be absent and is never removed. Not where both names were shown
  to be the trace's own and no rename was in flight to either. The refusal names
  RENAME_EXCHANGE. Nor a name a call had shown there before the exchange and the trace had not
  made, an input, or any shown where neither side held the trace's: in no list, as in v0.10.6.
- **Evidence:** what_two_exchanged_names_hold_is_in_doubt_unless_both_are_the_traces, red
  before; a real capture of the exchange, replayed with the option on the tree it left: v0.10.6
  removes the person's cur.new/a and exits 0, now refused, the file kept; 36,000 random races
  with exchanges: a person's file listed in 0 (v0.10.6: 339). y4, a cur read, exchanged, and
  written: served on the tree from before as in v0.10.6, and on the tree after refused for
  cur.new, both files kept, where v0.10.6 cut both. 126,000 more races on fresh seeds: a
  person's file listed in 4 (v0.10.6: 334), in none of the 36,000 with exchanges alone
