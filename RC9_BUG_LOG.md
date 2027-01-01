# Release-candidate 9 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The eighth round of the big polishing step, started at e5fe5b91 (v0.10.5, 2026-12-31), after rounds
1 to 7 (`RC2_BUG_LOG.md` to `RC8_BUG_LOG.md`). Its scope is round 7's, since that round found sixteen
bugs there that an ordinary user would have met: the trace tools, and the scripts that turn an
application's data into parameters. Levels and reach are those of `RC6_BUG_LOG.md`: S1 (wrong
results, lost data, or a secret in a file that is shared) and S2 (a crash, a hang, or a valid run
refused) are fixed and stand here; S3 and S4 are only listed, in `RC9_MINOR.md`. Every fix was
attacked before its push by an agent that neither found the bug nor wrote the fix, and again after
each mending. A fix that moves a published number is not here until the user has accepted it.


## 1. `aeiou-params safetensors` held each shard whole in memory

- **Level:** S2, common
- **Where:** builder/aeiou/params.py, file_sha256
- **Found by:** A reviewer of the kits, on real applications against the dry run.
- **Defect:** The shard's hash was made of read_bytes: a shard as large as the free memory was a
  MemoryError and no table. transformers 5 saves shards of up to 50 GB.
- **Fix:** hashlib.file_digest streams the file; the hash is the same.
- **Evidence:** test_safetensors_hashes_a_shard_without_holding_it: a sparse 1.5 GB shard under
  1 GB of address space, a MemoryError before. A real Llama-shaped model's file is as before.

## 2. `aeiou-params npz` said the defaults describe archives the abstract cannot plan

- **Level:** S1, common
- **Where:** builder/aeiou/params.py, the npz command
- **Found by:** A reviewer of the kits, on real applications against the dry run.
- **Defect:** npy_per_sample gives a sample at least 1 MiB, so a corpus of 307,698-byte archives
  was planned and generated at 1 MiB a file (3.3 times the bytes), while the tool said the
  defaults describe it.
- **Fix:** The least size is read from the abstract, and stderr says how many archives are under
  it, their mean, and what the plan and datagen use; the sentence is then of framing and cd_len
  alone. The abstract does not change.
- **Evidence:** test_npz_says_that_archives_are_smaller_than_any_sample_the_abstract_plans,
  failing before; an abstract with no such least size gives the old output.

## 3. dcp-load's params.py did not say its table is a load of every key

- **Level:** S1, rare
- **Where:** workloads/checkpointing/dcp-load/kit/params.py
- **Found by:** A reviewer of the kits, on real applications against the dry run.
- **Defect:** A job that loads the model alone of a {model, optim} checkpoint read 30 times and
  31 MB a rank where the plan had 79 and 75 MB, and nothing said so.
- **Fix:** One sentence on stderr with the bytes under each top-level key, where all but the
  largest hold a hundredth or more; the README's Limits. The parameters are unchanged. Mended
  after the review: the sentence spoke of the whole checkpoint, which under DDP is mostly in
  other ranks' files.
- **Evidence:** test_dcp_load_params_says_the_bytes_under_each_key_of_a_checkpoint_of_several
  (the function did not exist before); three real FSDP2 checkpoints give the same JSON as
  before.

## 4. b200.sh, interrupted just as a phase ended by itself, left the engine running and packed nothing

- **Level:** S2, rare
- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh, halt
- **Found by:** CI, one failure of a test of an interrupt (run 53091001395, on a push that did
  not touch the kit).
- **Defect:** Halt read a name that is set only where the phase still has a process to ask;
  under set -u the shell ended there with status 1 (dash 2), before the engine was stopped and
  the results packed.
- **Fix:** The name is set empty first.
- **Evidence:** test_an_interrupt_as_a_phase_ends_by_itself_still_stops_and_packs, under dash
  and bash: status 2 and 1 before, 143 and a packed result after. The same signal sent to a
  whole terminal's processes can itself be what ends the phase, as in the CI run.

## 5. A fit of a prompt trace whose blocks are not 64 tokens planned the wrong I/O

- **Level:** S1, rare
- **Where:** workloads/kvcache/lmcache-local-disk/kit/trees.py, fit
- **Found by:** A reviewer of the vector and KV kits, against real applications.
- **Defect:** The abstract makes a chunk of four blocks whatever a block holds. The same prompts
  in 256-token blocks planned a quarter of the writes and none of the reads, with no word.
- **Fix:** trees.py fit refuses a trace whose block_tokens is not 64, in heldout.py's words. The
  abstracts are untouched.
- **Evidence:** test_a_fit_of_blocks_other_than_64_tokens_is_refused (16, 256, null), failing
  before. The whole AgentX corpus fits to the committed trees.fit.json byte for byte.

## 6. diskann_build wrote the vectors' rows in 8 KiB calls at every dimension

- **Level:** S1, common
- **Where:** workloads/vector-search/diskann-build/diskann_build.py and kit/params.py
- **Found by:** A reviewer of the vector and KV kits, against real applications. The older
  library's rule by the reviewer of the fix.
- **Defect:** DiskANN writes a row at a time and libstdc++ hands on whole rows, so the calls
  depend on the dimension: 37,200 writes planned for 24,909 real at 1,536 dimensions. Rows
  longer than the buffer are read singly too: 43,195 reads planned for 28,861 at 3,072.
- **Fix:** The writes of rows are the least whole number of rows that fills 8,191 bytes, or a
  row each from `write_alone` bytes on (8191; 1024 under a libstdc++ of before GCC 13, which
  params.py takes from the trace); the reads of rows the larger of 8,191 bytes and a row. Moved:
  the AST, sift1m-13-shards' lock and workload id, not its plan.
- **Evidence:** test_diskann_build_writes_the_rows_in_whole_rows and
  test_diskann_build_params_take_the_library_s_write_of_rows_from_the_trace, failing before.
  Against 17 real builds at 11 dimensions, four of them under GCC 12.3's stream, the planned
  writes are within 0.1 %; at 128 the plan is op for op what it was.

## 7. A call on the empty name was replayed on the working directory

- **Level:** S2, common
- **Where:** runner/aeiou/src/strace.rs, on_no_name
- **Found by:** Finder replay, cmake -B build below --root
- **Defect:** A refused mkdir(""), unlink(""), rmdir(""), or open("") was exported on the
  working directory. The replay of a cmake build stopped in the middle (EEXIST), and that of an
  rmdir "" removed the person's empty directory.
- **Fix:** Such a call, by either name of a rename too, is on nothing: the export, the metrics,
  and the digest leave it out alike and note it. With AT_EMPTY_PATH it is the descriptor's, as
  before.
- **Evidence:** trace_state::a_call_on_the_empty_name_is_on_nothing (18 cases), red on v0.10.5;
  cmake, rm -f, rmdir, a redirection, and os.makedirs replay to the program's own tree under
  sync and io_uring.

## 8. A replay of dd oflag=direct stopped at its last, partial block

- **Level:** S2, common
- **Where:** runner/aeiou/src/export.rs, direct; trace.rs, Built::undirect; backend.rs; run.rs;
  uring.rs
- **Found by:** Finder replay, dd of a file that is no multiple of its block size
- **Defect:** GNU dd takes O_DIRECT off its descriptor (F_SETFL) before its last, partial block.
  The export only noted it, so the run wrote that block with the flag on and stopped after the
  gate, EINVAL.
- **Fix:** The reads and writes after the change carry "direct": false, and the run takes the
  flag off its descriptor before the first of them, as no op and in no number. Putting O_DIRECT
  on stays noted only.
- **Evidence:** trace_state::a_call_after_o_direct_is_taken_off_is_marked, red on v0.10.5;
  trace::a_write_after_o_direct_is_taken_off_runs_with_it_off under four backends; dd and a
  Python writer replay to the program's own tree under each.

## 9. A trace that appended to a log and then read it could be replayed on no tree

- **Level:** S2, common
- **Where:** runner/aeiou/src/export.rs, held and wrote; strace.rs, held_bytes
- **Found by:** Finder replay, echo >> results.txt and grep in dash, and bash under eBPF
- **Defect:** After the trace's own first append, what a read of the file showed was not asked,
  so a log there before stayed in in_doubt: refused where it was, and short by its old bytes on
  a copy without it.
- **Fix:** The exporter keeps the most the file can hold if the trace made it. A read, an lseek
  to the end, or an fstat that shows more, in a trace that shows all that may have written
  there, makes it the person's, in no list; any doubt leaves it as it was. The most it can hold
  is the end of its furthest write at an offset and the lengths of all appends, in whatever
  order they were shown (the first bound followed the order reported, and the trace's own file
  could be in no list); a file shown absent or empty first stays the trace's.
- **Evidence:** trace_state::a_file_shown_to_hold_more_than_the_trace_wrote_was_there_before (36
  cases and two runs), red on v0.10.5; 66 captures of 18 threads racing on the same files: no
  file of the trace's own changed its list.
  trace_state::a_file_of_the_traces_own_is_listed_in_whatever_order_its_writes_are_reported, red
  before the mending.

## 10. An export of a trace with two tasks in the same rename at once panicked, or was not the same twice

- **Level:** S2, rare
- **Where:** runner/aeiou/src/strace.rs, rename_seen and the rename's return
- **Found by:** The fixer's fuzzer on 344ed4fc; v0.10.5 does the same
- **Defect:** Which unfinished rename explains a descriptor's new name was taken by a hash map's
  order, another in each pass: one capture panicked in 7 exports of 40 (index out of bounds) and
  gave three different files in the others.
- **Fix:** The renames are taken in the order of their tasks, and the name is changed once,
  whichever of two tasks in the same rename did it.
- **Evidence:** trace_state::a_rename_two_tasks_are_in_is_done_once (4 orders, 8 exports each),
  red on 344ed4fc with the same panic; the capture: 40 exports, one file.

## 11. A file saved over itself kept every one of its saves

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs retention_of, fact_bound
- **Found by:** A reviewer of the trace tools, on real applications counted another way first.
- **Defect:** last.pt saved six times and then removed was `keeps 5`, and without the removal
  all 6 were kept; the owner's answer, 1, was refused.
- **Fix:** A save whose every path a later save wrote again is held no more from then on. Under
  `kept` the saves left are said (`held`), and the fact keep is bound by them.
- **Evidence:** digest::tests::a_save_written_over_is_held_no_more failed before (5 for 1).
  Keras's BackupAndRestore and torch.save over last.pt: keeps 1.

## 12. Epochs stopped early were decided to be a draw with replacement

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs selection_of, new p_passes_as_long and
  epochs_of_one_length; odds.rs p_as_few
- **Found by:** A reviewer of the trace tools, on real applications counted another way first.
- **Defect:** Three epochs of 160 files of 1,000 from DataLoader(shuffle=True) were `choose`,
  decided, and the true answer was refused: any unequal greedy passes were called a draw.
- **Fix:** The draw is refuted, and consume left undecided, where one from the corpus its
  distinct paths imply (or --candidates, where smaller) would make so few passes less than once
  in 1,000. Both are undecided up to 5 %, or where passes of any one length of 16 files or more,
  counted from the first touch or the last, would hold no path twice: a draw is decided only
  where every such length is refuted.
- **Evidence:** digest::tests::epochs_stopped_early_are_no_draw failed before. The finder's
  lim5, lim6, and lim7 are undecided; 12 seeds each of torch's own RandomSampler with
  replacement, WeightedRandomSampler, and DistributedSampler: 83 of 84 draws `choose`, no
  stopped epoch `choose`. The mending's test, 40 epochs of 160 of 100,000 files, 30 of 16 of
  1,000, and a few files read before the first epoch, failed before the mending; the reviewer's
  five real captures of 40x160 of 100,000 are undecided.

## 13. A checkpoint whose header is filled in before the close was decided not to be one

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs Digester::data, Digester::retire, bulk_of
- **Found by:** A reviewer of the trace tools, on real applications counted another way first.
- **Defect:** A byte written again counted as a rewrite though the same open had written it. Zip
  and HDF5 writers go back to fill in a header, so Keras, npz, and h5py saves of a new name each
  were `overwrite` and `output`, and the answer checkpoint was refused.
- **Fix:** Only bytes another open wrote count. Where one open wrote half its file or more
  again, each byte counted once, the rewrite is undecided.
- **Evidence:** digest::tests::a_header_filled_in_by_its_own_open_is_no_rewrite failed before.
  Real captures of .keras, .weights.h5, np.savez, and h5py: new_names, label undecided and
  asked. The mending's cases (a save in place synced between, 64 chunks with a header rewritten
  after each) failed before the mending.

## 14. A mapped file was digested as read whole, with nothing said

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs Digester::data, size_of, render, new mapped_not_read;
  bin/aeiou_trace.rs
- **Found by:** A reviewer of the trace tools, on real applications counted another way first.
- **Defect:** np.memmap of a token file for a few pages a batch read "3.0 GiB", `offsets whole`,
  size constant, where the program asked for 4.9 MB. Nothing warned.
- **Fix:** Mapped ranges are counted and said apart, the offsets of their opens are `mapped`,
  the size is undecided, a warning says why, and an eBPF capture's faults are shown. The export
  is unchanged.
- **Evidence:** digest::tests::a_mapped_range_is_said_apart_from_what_was_read (it calls a
  function that did not exist; the release's report on the capture nano shows the defect). nano
  and nanoe warn; transformers' safetensors load keeps its selection and order. The warning now
  allows for a mapping that was only written.

## 15. A resume by one process was an index search

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs half
- **Found by:** A reviewer of the trace tools, on real applications counted another way first.
- **Defect:** A restore of one open that read at many positions, as torch.load does, became a
  `within` site, asked how many queries it will run; one read in one run was no site at all.
- **Fix:** A restore of one open is a restore where it read three quarters of the bytes it spans
  or more and came back to an offset three times at most, or at under a quarter of its reads;
  else a `within` site, its note saying, as every one read before the first write, that it may
  be a restore.
- **Evidence:** digest::tests::a_restore_of_one_file_is_a_restore failed before. Real captures
  res2 and resb2: restore, 1 file, 3.0 and 30.2 MiB. An index searched by 300 random reads, then
  added to, failed before the mending, where it was a restore. A torch.load of one tensor and a
  one-process DCP load failed before the mending in the reviewer's real captures, now restores;
  every search there stays `within`.
