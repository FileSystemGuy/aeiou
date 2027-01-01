# Release-candidate 11 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The tenth round of the big polishing step, started at 910a638b (v0.10.7, 2027-01-01), after rounds
1 to 9 (`RC2_BUG_LOG.md` to `RC10_BUG_LOG.md`). Its scope is round 9's, since that round found eight
bugs there that an ordinary user would have met: the trace tools, and the scripts that turn an
application's data into parameters. Levels and reach are those of `RC6_BUG_LOG.md`: S1 (wrong
results, lost data, or a secret in a file that is shared) and S2 (a crash, a hang, or a valid run
refused) are fixed and stand here; S3 and S4 are only listed, in `RC11_MINOR.md`. Every fix was
attacked before its push by an agent that neither found the bug nor wrote the fix, and again after
each mending. A fix that moves a published number is not here until the user has accepted it.

## 1. `aeiou-params safetensors` refused a file with a tensor of a dtype it did not list

- **Level:** S2, rare
- **Where:** builder/aeiou/params.py: `safetensors_table`, `DTYPE_BYTES` (removed)
- **Found by:** Round 10's kits finder, saving a tensor of each dtype with safetensors 0.8
- **Defect:** A tensor of C64, F8_E4M3FNUZ, F8_E5M2FNUZ, F8_E8M0, or F4 gave "unknown dtype" and
  no table, though the width looked up was used for nothing: the bytes come from data_offsets.
- **Fix:** The lookup and its list are gone. A split tensor of a dtype narrower than a byte
  whose ranks' parts are not whole bytes is refused with the uneven ones.
- **Evidence:** `test_params.py::test_safetensors_takes_every_dtype` fails without the fix and
  passes with it; files of the five dtypes written by safetensors 0.8 give tables at tp 1 and 4;
  17 other files' tables are the same to the byte as v0.10.7's.

## 2. `aeiou-params safetensors` refused a file with a tensor of no rows

- **Level:** S2, rare
- **Where:** builder/aeiou/params.py: `safetensors_table`
- **Found by:** Round 10's attacker of 30d6d336, with torch.zeros(0, 8) saved by safetensors 0.8
- **Defect:** A tensor of shape [0, 8] gave "0 bytes do not divide into 0 rows" and no table at
  any --tp and split, where shapes [0] and [8, 0] were taken.
- **Fix:** A tensor of no rows and no bytes is taken; split by row it has no pieces. Bytes in no
  rows are still refused.
- **Evidence:** `test_params.py::test_safetensors_takes_a_tensor_of_no_rows` fails without the
  fix and passes with it. Over 1,950 combinations of shape, name, width, and tp only shapes of
  no rows differ from before; such a table passes `check`, and its run's fingerprint is its dry
  run's.

## 3. A training set of files a loader reads whole at many places was digested as a search inside one file

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs: `reads_apart`, `Within`, `files_not_asked`
- **Found by:** Round 10's trace finder, with a torch DataLoader over one .pt, .npz, or .h5 file
  a sample, its truth counted from the strace; that one population was parted by chance, by the
  attacker of 819f4779, with whole Parquet files read on Arrow's threads and .h5 shards of
  shuffled samples
- **Defect:** Every open that only read at eight places or more was taken out of its set as a
  `within` site, so such a training set, the shards of a model loaded by two processes, and a
  resume run twice had no selection, order, or passes, and the true answers were refused.
- **Fix:** The opens that read three quarters or more of their file are the set's, all of them
  or none: where three in four of the files read at many places have one, and half or more of
  them went over their file five times at most or had under a third of their runs going back.
  One in no order past doubt, as IO500's rnd4K (some 1,500 times over its file), stays a
  `within` site. Left, the true answers still refused: a few columns of Parquet files, whole
  ones of many column chunks on threads, .h5 files of many datasets, LZW TIFFs; such a site over
  several files now says in its note that selection, order, and epochs are not asked of it and
  are to be described by hand.
- **Evidence:**
  `digest::tests::a_file_a_loader_reads_whole_is_a_sets_however_many_places_it_reads` and
  `opens_of_one_population_are_not_parted_by_their_order` (69 opens a set and 11 a search with
  the opens judged singly) fail without the rule and pass with it. Of 501 kept captures 21
  differ from v0.10.7's, each a file read whole, and the second commit changes none but by the
  note; the attacker's parted captures of Parquet and .h5 are each one set with every epoch
  whole.

## 4. A person's file opened to read and write was listed as the trace's after an ioctl, and a replay with --clean-namespaces removed it

- **Level:** S1, rare
- **Where:** runner/aeiou/src/export.rs: `fd_op`, `asks`, `sized`; strace.rs: `call`
- **Found by:** Round 10's replay finder, with bash's `exec 9<>counter; read -u 9 n` and perl's
  `sysopen`
- **Defect:** Every ioctl, and a refused ftruncate or fallocate, was taken to change the file in
  ways not told, so the read that showed the person's bytes told nothing and the file stayed in
  `creates`.
- **Fix:** An ioctl whose request is on a list known to change nothing, and a truncate or
  allocate refused before it began, are passed over; any other is as before. A size asked for
  while an append returned is no longer taken for the size before the trace, which the first
  change would have made matter.
- **Evidence:** `trace_state::a_call_that_changes_nothing_does_not_hide_whose_a_file_is` fails
  without the fix and passes with it; the finder's rw, rw1, rw2, cnt, and perlrw captures replay
  to the program's tree. Over 1,000 random programs of 4 processes, v0.10.7 listed 150 persons'
  files, this branch 22, none of them new.

## 5. A log followed by `tail -f` while the job appended to it could be replayed on no tree

- **Level:** S2, common
- **Where:** runner/aeiou/src/trace.rs: `index`
- **Found by:** Round 10's replay finder, with `tail -f train.log &` beside Python's logging, a
  shell's `>>`, and `tee -a`
- **Defect:** An open with O_CREAT made the name the trace's, so what was written through it was
  not counted to the file the follower had open, and that file was held to its size at the end
  of the run.
- **Fix:** Such a write counts as the trace's to that reader, unless the name was removed or
  renamed away before. Where no offset is told, the person's file is held to the read's end less
  the bytes so appended.
- **Evidence:** `trace::what_a_creat_open_adds_to_an_input_is_not_asked_of_it` fails without the
  fix and passes with it; the finder's tail1, tail2, tail3, and tailf captures replay to the
  program's tree, and a file one byte short is still refused before the gate.

## 6. An existing log appended to was in doubt where another process's stat, access, or execve was in flight

- **Level:** S2, common
- **Where:** runner/aeiou/src/strace.rs: `held_bytes`, `only_looks`
- **Found by:** Round 10's replay finder, with 4 mpi4py ranks logging to the last run's files
- **Defect:** A call in flight was passed over only if a short list had its name or its text
  named a descriptor; `stat("/path")`, `access`, `readlink`, `execve`, and an anonymous `mmap`
  are neither, so the replay on the tree from before was refused.
- **Fix:** The list has the calls known to make, move, and remove no name and to change no file,
  whatever their path. rename, link, mkdir, unlink, truncate, and msync are not on it. mremap
  and madvise with advice on huge pages or read-ahead are on it too; MADV_REMOVE and MADV_FREE
  are not.
- **Evidence:** `trace_state::a_call_in_flight_that_only_looks_casts_no_doubt` (17 calls that
  look, 10 that do not) fails without the fix and passes with it; the finder's ranks and logst
  captures, refused before, replay to the program's tree.

## 7. An object log in which the program lists a prefix it fills was refused for the prefix missing

- **Level:** S2, common
- **Where:** runner/aeiou/src/trace.rs: `index`, `check_kept`, `RootCheck::unshown`
- **Found by:** Round 10's replay finder, with obstore against MinIO; the half where the listing
  comes first, by the attacker of 5957c8e1, with pyarrow's `write_dataset` and
  `write_to_dataset`
- **Defect:** A LIST is an open of a directory nothing in the trace made, so it was an input,
  and the run wanted the prefix there before.
- **Fix:** In an object store a listed prefix below which the trace writes a key, and reads,
  stats, and removes nothing it did not write that the trace file shows (a server-side copy's
  source and a bulk delete's keys are not in it), is no input, whichever came first. Where it is
  not there the run prints a WARNING that what else it held is not shown. Another's key that is
  read or looked at, a prefix only listed, and any directory outside an object store are judged
  as before.
- **Evidence:** `object::a_prefix_only_the_traces_keys_make_is_no_input` fails without the fix
  and passes with it, under both S3 modes. Captures of pyarrow's two writers run twice each in
  both modes with exit 0; a pyarrow reader of a dataset the trace did not write is refused where
  the data is missing and runs where it is there; the finder's two obstore exports and its
  pyarrow capture run; its pyarrow MinIO log is past the prefix and stops at a multipart upload
  whose parts came out of order (V18, a stated limit).

## 8. FAISS's params.py wrote a list popularity the abstract refuses when every list is probed

- **Level:** S2, rare
- **Where:** workloads/vector-search/faiss-ivf-ondisk/kit/params.py: `params`
- **Found by:** Round 10's vectorkv finder, --nprobe at the list count
- **Defect:** Every list is then probed equally often, the fitted slope is 0, and the file held
  zipf s = -0.0, which every run refuses. A rounded sigma of 0, lists of one size, was refused
  the same way.
- **Fix:** A uniform draw over the lists is written in place of a Zipf of slope 0; the least
  sigma written is 0.01, its min and max holding the size.
- **Evidence:**
  `test_kits.py::test_faiss_params_of_an_exhaustive_search_are_ones_the_abstract_takes` fails
  without the fix; with it the file passes the parameter check and a dry run.

## 9. One edited message in one session made the KV fit share every session's first prompt

- **Level:** S1, common
- **Where:** workloads/kvcache/lmcache-local-disk/kit/agentx.py: `cuts`, `most_kept`,
  `main_blocks`; read by trees.py, heldout.py, replay_agentx.py
- **Found by:** Round 10's vectorkv finder, fitting made chat and document sessions of its own
- **Defect:** The length a main agent's cut keeps most often was taken as the prefix all
  sessions share, whatever its count. One edit in 616 requests made 157 blocks of each session's
  own document one shared prefix: 1,806 judged stores planned for 3,483, with no word, and
  heldout.py agreed.
- **Fix:** A length counts only when it stands out: kept in at least 4 sessions, or by at least
  50 cuts in 2, and 3 times the next length's; else 0. The sessions are asked first. The line
  printed says it is a judgement, from which cuts, and names `--main-prefix`, which states a
  shared prompt the cuts do not show. The first commit asked for 10 cuts and dropped a prompt
  that 8 sessions of 8 showed shared; the second mends that. A prompt cut to in under 4 sessions
  still gives 0, where v0.10.7 took it. A false length can still be taken: chats over a context
  cut to a fixed size, with edits; one edited session forked to several ids; two prompts in one
  trace. So can it where two sessions have 50 cuts or more to one length and too few others cut
  to theirs.
- **Evidence:** `test_session_trees.py::test_the_main_prefix_is_a_length_that_stands_out` has
  both errors; the finder's trace plans 3,483 stores for 1,806, and one whose 8 cuts all keep
  500 blocks plans 1,535, as v0.10.7; the whole AgentX corpus's fit is byte for byte the
  committed trees.fit.json (511, from 134 cuts).
