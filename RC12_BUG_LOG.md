# Release-candidate 12 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The eleventh round of the big polishing step, started on v0.10.8 (2027-01-01) and the digest change after it, after rounds
1 to 10 (`RC2_BUG_LOG.md` to `RC11_BUG_LOG.md`). Its scope is round 10's, since that round found five
bugs there that an ordinary user would have met: the trace tools, and the scripts that turn an
application's data into parameters. Levels and reach are those of `RC6_BUG_LOG.md`: S1 (wrong
results, lost data, or a secret in a file that is shared) and S2 (a crash, a hang, or a valid run
refused) are fixed and stand here; S3 and S4 are only listed, in `RC12_MINOR.md`. Every fix was
attacked before its push by an agent that neither found the bug nor wrote the fix, and again after
each mending. A fix that moves a published number is not here until the user has accepted it.

## 1. A case's `[[constraints]]` was dropped without a word, and a run that should not pass exited 0

- **Level:** S1, rare
- **Where:** builder/aeiou/lock.py, make_lock
- **Found by:** Round 11's kits finder, on two cases that differ by the one letter
- **Defect:** `aeiou-params lock` read `[[constraint]]` and `[[run]]`'s `ast` and `params` and
  checked no other key. A criterion written `[[constraints]]` was in no lock, so the run judged
  nothing. A `[[run]]`'s misspelled `params` and an attribute written below `[[run]]` were lost
  the same way.
- **Fix:** lock.check_case_keys refuses a `[[run]]` key but `ast` and `params`; a list or table
  whose name begins with `constrain`, or is a slip of `constraint` and has an `expr`; and
  `[[runs]]` with an `ast` or `params`. Any other top-level key is still the case's own.
- **Evidence:** Test test_what_a_case_says_and_no_lock_would_hold_is_refused, 11 cases, each of
  which v0.10.8 locks without a word; test_a_cases_own_attributes_are_its_own holds what must
  still pass. The 38 committed locks are byte for byte the same.

## 2. A job that reads some files several times a pass had its true number of passes refused

- **Level:** S2, common
- **Where:** runner/aeiou/src/digest.rs, passes_shown
- **Found by:** The attacker of 3d20e432, on torch DataLoader traces
- **Defect:** Where files were not read evenly, the least number of passes was the most-read
  file's count less one, or the greedy passes. With files validated on several times an epoch
  beside those trained on, 3 epochs were refused: "the trace shows 8 full passes over the set; 3
  is fewer". A DistributedSampler's padding did the same.
- **Fix:** Unless the passes are all of one length, the least number is no more than the
  least-read file's count. So some traces lose it, and a false 1 is taken there: epochs that
  each stop after another part of the set, one traced rank of a DistributedSampler, a set with
  one file read once more. Left: full validations before training and after each half epoch, of
  more than half as many files as are trained on, still refuse the truth.
- **Evidence:** Test files_read_several_times_a_pass_raise_no_least_number_of_passes, failing
  before. Real traces of validation (Parquet, npz) and of 4 padded ranks now take the truth and
  refuse one less. Of 797 kept traces 25 changed, each only in this number; no verdict moved.

## 3. A system prompt that every cutting session went back to was planned as each session's own

- **Level:** S1, common
- **Where:** workloads/kvcache/lmcache-local-disk/kit/agentx.py, cuts, most_cut, most_kept
- **Found by:** The round's finder, on a made RAG chat whose documents are not kept in its
  history
- **Defect:** A length counted only with 3 times the sessions of the next. The third prompt of
  such a chat keeps the system prompt and one turn, and with short turns that is one of few
  lengths: 46 blocks in 191 of 191 cutting sessions, 48 in 98, gave 0. The line named
  --main-prefix 46, but the fit, the plan, and heldout.py took 0, 29 to 40 % more judged writes.
  v0.10.7 had it right.
- **Fix:** Where no length stands out among all the sessions, the same bounds are asked of the
  sessions whose first prompt begins with the blocks kept, before the way by cuts. A prompt's
  own history is not in the first prompt, so 48 no longer counts against 46. The line for a
  length taken, and REFERENCE.md, now say that a document or a profile of one size in each
  session looks the same, and to check the number against the system prompt.
- **Evidence:** test_the_main_prefix_of_every_shape_known: 25 shapes of the reviews with the
  truth of each; 7 fail without the fix, 5 of them a lost prompt. On the finder's trace 1,567,
  1,457, and 1,640 judged g3_stores at seeds 1 to 3, as with the prefix stated (2,194, 1,919,
  2,113 before). The AgentX corpus whole: the same line, 511 blocks, before and after. A false
  length is still possible, and in one case is new: where sessions each pin a document of their
  own, cut at one size, and each prompt ends in text the next drops, v0.10.8 gave 0 and this
  takes system prompt and document as shared. On the attacker's trace the judged stores are then
  about half the truth (961, 642, 659 for 1,803, 1,229, 1,445), where v0.10.8 was about 35 %
  over. Ids that are each session's own cannot tell the two apart.

## 4. A `latest` link moved by a rename put every log appended to in doubt

- **Level:** S2, common
- **Where:** runner/aeiou/src/export.rs (renames_left_out, linked_over), strace.rs (the rename
  of a made link)
- **Found by:** Finder replay, finding 2
- **Defect:** Any rename left out of the export made the evidence of what a log held before
  count for nothing, the rename of the trace's own link too. A set of two nodes was refused on
  the tree from before.
- **Fix:** The rename of a link the trace made is passed over. What the trace makes later at a
  name that link was renamed over is in `in_doubt`, a file opened with O_TRUNC too, which
  v0.10.8 had in `creates`: safe, but a second replay needs it moved by hand. A link exchanged
  with a file is treated as the exchange.
- **Evidence:** a_link_s_rename_puts_no_other_file_in_doubt fails before and passes after; the
  finder's lnsfn, dashln, linkck, mpil, and nodeck captures have no log in doubt and replay to
  the program's tree, and no person's file entered `creates` in any strace capture of the
  finder's but one that the release lists too.

## 5. A replay of pyarrow's directory markers hid the data under them, or was refused

- **Level:** S1, common
- **Where:** runner/aeiou/src/objectlog.rs (pass), export.rs (marked), trace.rs (Header.marked),
  bin/aeiou_trace.rs
- **Found by:** Finder replay, finding 1
- **Defect:** An empty object with a key ending in `/` was exported as a file, and the object
  engine's keys have no last `/`: `run/tab/` was put as `run/tab`, `run/` as the endpoint's
  prefix itself. MinIO then listed nothing below, exit 0; from an audit log the run was refused.
- **Fix:** A replay's export leaves out the GET, PUT, HEAD, and DELETE of such markers, counted
  under `directory_markers_left_out` and warned of; a key shown with bytes is kept, counted
  under `keys_end_in_slash` and warned of. The header's `marked` lets a run list a prefix that
  held only a marker, there or below it. `metrics` and `digest` count these requests as v0.10.8
  did, since they say what the program asked. A log of markers alone is refused, and the refusal
  says why.
- **Evidence:** a_directory_marker_of_an_object_log_hides_nothing_in_a_replay and
  a_key_that_ends_in_a_slash_is_a_marker_only_where_it_is_empty fail before and pass after; the
  finder's pyarrow capture replays from both logs under both APIs with its three parts listed at
  98021 bytes. The attacker found that 4582a878 alone refused a listed prefix with only a marker
  below it, which v0.10.8 replays, and had moved the metrics: f5f4288a, with the first test
  grown and a_directory_marker_is_counted_where_nothing_is_replayed.

## 6. A multipart part the store refused stopped the replay half way

- **Level:** S2, rare
- **Where:** runner/aeiou/src/objectlog.rs (pass, plan)
- **Found by:** Finder replay, finding 3
- **Defect:** A refused part was exported as a failed write of its length; the replay's store
  took it, and what came next, the same part again or the next one, was out of order (ESPIPE).
- **Fix:** A replay's export leaves out every refused part, counted under
  `multipart_parts_refused` and warned of; `metrics` and `digest` count them as failed writes,
  as v0.10.8 did. A part taken twice is as it was.
- **Evidence:** a_part_refused_is_not_replayed and a_part_refused_is_left_out_of_a_replay fail
  before and pass after; the finder's boto3 capture through the 503 proxy replays to a
  20971520-byte object under both APIs. The attacker found that c49e63b2 alone still stopped
  where a part was refused at every try and the upload begun again: 3d27836d.

## 7. A scan of files in the order of their names as text had the order other, and its true answer was refused

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs: order_by_name, as_a_set
- **Found by:** Round 11's trace finder, with torchvision's ImageFolder and sorted(glob) over
  unpadded names
- **Defect:** The paths were ranked by the numbers in their names alone, so img_10 before img_2,
  as Python's sorted and ImageFolder read them, looked like jumps: order other, decided,
  sequential refused, and compare with the right abstract DIFFERENT.
- **Fix:** The names are judged as text too, whole paths and a directory at a time, and that
  order is taken only where its steps are a scan's and the numbers' are not, or go back more
  often; the document says sorted: text. An order that is no scan is judged by the numbers
  alone.
- **Evidence:** digest::tests::a_scan_in_the_order_of_the_names_as_text_is_one failed before
  (other); in it 1,000 shuffles of 12 to 110 files are never sequential. ImageFolder with 0 and
  2 workers is sequential and its answer taken; compare of the two scans of 150 files says same.
  In 10 kept captures 14 sets went from other to sequential, none another way.

## 8. A job that resumed from its checkpoint had its checkpoints digested as a KV cache

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs: parts_of, resumes_of, bulk_of, retention_of
- **Found by:** Round 11's trace finder, with torch.save, Lightning, Hugging Face, and Megatron
  layouts and DCP on two ranks, each job stopped and started again in one capture
- **Defect:** Every template whose writes and reads interleave was keyed, so a job started again
  after a failure or a time limit lost its checkpoints' saves, retention, and label, was asked
  how many keys its cache holds, and had every true answer refused.
- **Fix:** The job's starts are told apart by their processes' ends. Where each reads only
  before its own first write, a start that writes read one save alone (a file, or all those one
  field of the name marks) of the last two before it, one of the starts that loaded or were
  loaded from saved twice, no path is written once read, and no name is a key's hash, the reads
  are a restore (a reader, where a start that writes nothing read several saves) and the writes
  one bulk write; else the site is keyed, as before. The first commit asked only for reads of
  the last two saves, and took an embedding cache run again, a block store, merges, and stages
  for resumes; the second mends that.
- **Evidence:** digest::tests::a_job_started_again_reads_its_checkpoint_and_goes_on_saving
  failed before (keyed), and its four false shapes failed on the first commit. New captures of
  the finder's programs and of 2, 3, and 4 starts, a killed job, a save cut short, and retention
  have the true saves and keep. Of 841 listed captures (86 unread by both) one keyed site
  changed, the finder's DCP job. Still keyed: a job of one save a start. Still wrong, and new: a
  store started again whose hits are exactly one file, or all of one field's files, is read as a
  restart (4 % of 2,668 random numbered stores), and the label's support says a restart, or a
  step that takes the last one's output.

## 9. An empty object boto3 puts was recorded as unanswered, so a replay never made it

- **Level:** S2, rare
- **Where:** runner/capture-shim/src/lib.rs (seen, record, Carried.join),
  runner/interpose/src/pool.rs (keep, kept)
- **Found by:** Finder delete, finding 4
- **Defect:** Botocore sends `put_object(Body=b'')` with `Expect: 100-continue` and reads the
  answer's status line a byte a call; with no 100 before it (an empty body, an early 403 or 503)
  the capture's library saw no head, so the request stood as unanswered and the export left the
  key out.
- **Fix:** After a request with `Expect`, and only then, the library joins the pieces of the
  answer's head in one of its own buffers until the head is whole; a 100 or 103 leaves the next
  answer awaited.
- **Evidence:** Two tests that fail with the old library: the five receive calls a byte and
  three at a time, and botocore's way over HTTP and TLS with the export. boto3 1.43.123 on
  MinIO: 404 of 415 requests unanswered before, none after, and the replay made all 405 keys. A
  64-byte read on a socket costs the same within the noise.

## 10. A file the program kept by a hard link was lost in the replay under a warning that all went as the program did

- **Level:** S1, rare
- **Where:** runner/aeiou/src/trace.rs (changes)
- **Found by:** Round 11, findings/delete.md 3
- **Defect:** After `ln f f.bak; mv n f` a replay makes no link, so the person's bytes are in no
  file, exit 0. The warning said that each replay changes the files as the program did.
- **Fix:** The warning says that a replay writes bytes of its own, and that what the program
  first kept by a copy or a hard link (with how many it made) is not kept.
- **Evidence:** trace::a_file_kept_by_a_link_or_a_copy_is_said_not_to_be_kept failed before and
  passes; d.py hardbak prints it.

## 11. --clean-namespaces removed a person's file that the trace also found under another name

- **Level:** S1, rare
- **Where:** runner/aeiou/src/trace.rs (check_two_names)
- **Found by:** Round 11, findings/delete.md 2; the mend: reviews/delete.md R1, R2 (the
  attacker)
- **Defect:** With `results -> big/results` the export lists big/results/res.csv in `creates`
  and renames results/res.csv. The clean compared spellings, removed the person's file, and the
  run was then refused for its other name. Without the option the refusal offered the option.
- **Fix:** The files of `creates` that are there are compared with the inputs and the files in
  doubt by where their directories' links lead, before anything is removed, and the run is
  refused; without the option too, in place of the advice. Mended: af9ae0e5 compared device and
  inode, and so refused in place what v0.10.8 ran, `rm latest; ln -s run_1 latest` and a hard
  link to what the trace made. An input that is a link is followed only where the trace goes
  through it before it makes what it leads to.
- **Evidence:** trace::a_file_of_two_names_is_not_removed_by_the_one_the_trace_made and
  trace::a_link_the_trace_removes_and_a_hard_link_are_no_second_name failed before and pass.
  d.py plink2: the old binary removed the file, the new one leaves the tree untouched. In place
  with the option: twolatest runs to the program's tree; latest, where v0.10.8 removed run_N and
  stopped half way, is refused with the tree untouched.

## 12. A replay on a copy followed a symbolic link out of --root and removed the original's files

- **Level:** S1, common
- **Where:** runner/aeiou/src/trace.rs (check_links, Led), main.rs, endpoint.rs (Place::base),
  run.rs
- **Found by:** Round 11, findings/delete.md 1; the mends: reviews/delete.md G1, G4, G5, G6 and
  cost (the attacker), and the random trees (the fixer)
- **Defect:** A person's `ck -> /scratch/ck` is copied by `cp -a` as it is. The run joined the
  trace's path to --root and the kernel followed the link, so an unlink, a rename, or a mkdir on
  the copy changed the original, exit 0, with the option or without. The checks looked at the
  spelling only.
- **Fix:** Before anything is removed or made, and on every host before rank 0 cleans, the links
  are walked for each path the trace changes, by the names as they stand at that line, and for
  each path of `creates` that is there. One that ends outside --root and its endpoint is
  refused, by the link and where it leads, with what to do, a namespace with an --endpoint among
  it. Mended: a link that one execution of a trace moves is followed by the executions that may
  come after it (a loop, a later trace of the actor, another actor's); a rename, a mkdir, or a
  creating open that failed in the trace with ENOENT is refused unless what refuses it again is
  so here; what a directory resolved to is kept, so the calls grow with the directories. Reads
  through such a link run.
- **Evidence:** trace::a_link_that_leads_out_of_the_root_is_not_followed_to_change_what_is_there
  (33 cases, with the option and without), a_link_below_an_endpoint_is_held_to_it,
  a_link_that_leads_out_is_followed_from_one_execution_to_the_next (7 cases), and
  a_link_that_leads_out_on_one_host_stops_the_clean_of_another. The cases of each mend failed
  before it. The finder's abs/go.sh: v0.10.8's original lost two files, now none. The attacker's
  random trees on the last build, 930 of one trace and 367 of loops and pairs: v0.10.8 changed a
  file outside in 119, the last build in none; before 38d48671 one such tree of 247 did. 80,000
  lines through a link inside the root: 120,067 readlinks became 99, 0.65 s became 0.37 s
  (v0.10.8 0.24 s). The attacker's random trees: v0.10.8 changed a file outside in 174 of 1,885
  runs and in 408 of 1,000 of swapped names, the new one in none. Left: RC12_MINOR.md.
