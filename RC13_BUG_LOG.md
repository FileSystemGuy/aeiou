# Release-candidate 13 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The twelfth round of the big polishing step, started on v0.10.9 (2027-01-01), after rounds
1 to 11 (`RC2_BUG_LOG.md` to `RC12_BUG_LOG.md`). Its scope is round 11's, since that round found seven
bugs there that an ordinary user would have met, the trace tools and the scripts that turn an
application's data into parameters, and, by the user's word, trace collection. Levels and reach are those of `RC6_BUG_LOG.md`: S1 (wrong
results, lost data, or a secret in a file that is shared) and S2 (a crash, a hang, or a valid run
refused) are fixed and stand here; S3 and S4 are only listed, in `RC13_MINOR.md`. Every fix was
attacked before its push by an agent that neither found the bug nor wrote the fix, and again after
each mending. A fix that moves a published number is not here until the user has accepted it.

## 1. `capture.json` said `interrupted: null` after most Ctrl-Cs

- **Level:** S1, common
- **Where:** `runner/aeiou/src/capture.rs`, `capture()`, after the wait loop
- **Found by:** The strace finder, finding 1
- **Defect:** A terminal's signal reaches the command and the tool at once; the wait loop left
  at the command's end before it read the signals caught, so the record said null. No reader of
  the suite uses the field. With several ranks on one terminal the unread signal then ended the
  wait for the other ranks, and `capture-set.json` was incomplete.
- **Fix:** The signals caught are read once more after the loop, for both sources; there is no
  one left to pass them on to.
- **Evidence:** By hand on a pty: 20 of 30 records null before, 0 of 40 after; two ranks, 12
  Ctrl-Cs: 8 sets incomplete before, 0 after.
  `a_ctrl_c_the_command_ends_at_once_by_is_in_the_record` fails before and passes after. The
  eBPF source's path, the same lines, was read and not run.

## 2. Under eBPF a Ctrl-C that ended a script ended the capture before its workers had saved, `complete: true`

- **Level:** S1, rare
- **Where:** `runner/aeiou/src/capture.rs`, `capture()`'s wait loop and its record,
  `convert_trace`
- **Found by:** The fixer of `interrupt.json`'s row by reading, its attacker by running
- **Defect:** A signal read in the turn that reaped the command counted as one sent after its
  end, which ends an eBPF capture: a worker that saved 100 blocks after the Ctrl-C had 0 or 1 of
  them in the trace, and nothing said so. A capture ended on purpose while a daemon ran said
  `complete: true` too.
- **Fix:** Only a signal read in a later turn ends the capture. Where processes of the command
  still run at its end, `complete` is false with the reason, the box is printed, and --convert
  keeps it.
- **Evidence:** `a_ctrl_c_leaves_the_workers_of_a_script_traced_to_their_end`, and the daemon's
  test grown, in `capture_ebpf.rs`: compiled, not run by the fixer. The same steps under strace
  pass; that source was not wrong.

## 3. An eBPF capture named a file opened through a link the job moves for where the link led at the conversion

- **Level:** S1, common
- **Where:** runner/aeiou/src/ebpf_text.rs (resolve, opened, link, links_renamed, convert);
  capture.rs, ebpf.rs, bin/aeiou_trace.rs (the note); man/aeiou-trace.1.md
- **Found by:** Finder ebpf: a job that saves step-N, moves latest, and loads latest/model.pt,
  under strace and eBPF; the attacker of the first mend found that a link the job made and
  another program moved was still named by the job's own calls
- **Defect:** Every load through latest/ was named for the last step, with
  links_changed_since_opened 0 and complete true: objects' counts, reuse, the digest's verdict,
  and the export were wrong, and a later --convert changed the names again.
- **Fix:** The converter keeps the links that the trace's own symlink, rename, and unlink calls
  made, by time, and names each open by them. A link that stood before the trace changed it
  leaves the open the link's name, counted and said by capture, --convert, metrics, and digest.
  Where such a link holds something else now than the trace left in it, changed before the
  trace's last call, opens from its change time on are of the disk's target, and those before
  it, since the trace's last change, are counted.
- **Evidence:** Two unit tests failed on the old code and pass. On five programs captured by
  both sources the eBPF names are strace's, but for the one load before the first move of a link
  that stood already, which is counted; replays of the exports leave the trees strace's do. The
  attacker's program out has its second open right again; 47 other captures convert as with the
  first mend.

## 4. An async client's requests in flight at once were replayed one at a time, unsaid

- **Level:** S1 or S3, common
- **Where:** runner/aeiou/src/objectlog.rs (in_flight, pass), bin/aeiou_trace.rs (one_at_a_time)
- **Found by:** w-object finder, round 12
- **Defect:** A lane is a client thread, or a host in a store's log, and has its requests one
  after another; nothing said that the program had sixteen at once.
- **Fix:** Digest and export warn with the count and the most at once (requests_overlapping,
  requests_in_flight_most); the manual states the limit. Modelling it is left for later, as
  decided.
- **Evidence:** requests_in_flight_at_once_on_one_lane_are_said failed before. On the finder's
  captures: aiohttp 285 of 300, up to 16 at once, its true limit; no warning for any sequential
  client checked.

## 5. Two stores with one bucket name were read as one, unsaid

- **Level:** S1, rare
- **Where:** runner/aeiou/src/objectlog.rs (store_of, pass), bin/aeiou_trace.rs (several_stores)
- **Found by:** w-object finder, round 12
- **Defect:** A job that copies between two stores under one bucket name was digested as reading
  and overwriting the same objects.
- **Fix:** Metrics, digest, and export warn and name the hosts, or the MinIO deployments; the
  two host styles, any Amazon S3 host, a proxy, and a redirect are one store.
- **Evidence:** a_bucket_of_several_hosts_is_said failed before; the finder's two-store capture
  is warned of, its virtual-host and proxy ones are not.

## 6. A bucket of S3 Express One Zone was refused

- **Level:** S2, rare
- **Where:** runner/aeiou/src/objectlog.rs (named_by, library_request, none_under)
- **Found by:** w-object finder, round 12
- **Defect:** Only `s3.` and `s3-` hosts were read as virtual-hosted, so the key's first
  directory was taken for the bucket.
- **Fix:** `s3express-` hosts are read too, ?renameObject is no empty write, and a refusal for
  no request under --root names the buckets and hosts the log has.
- **Evidence:** an_express_bucket_is_read_and_a_wrong_root_is_told_the_buckets failed before;
  the finder's rewritten capture gives 188 ops. No real S3 Express log was at hand.

## 7. A large copy inside an object store was replayed as an empty object

- **Level:** S1, common
- **Where:** runner/aeiou/src/objectlog.rs (library_request, minio_request, pass, plan),
  trace.rs (check_kept)
- **Found by:** w-object finder, round 12
- **Defect:** The library's log had each UploadPartCopy as a part of 0 bytes, and every log's
  export kept the open and close of the upload, so the replay made an object of 0 bytes and
  exited 0; a later read of it stopped the replay half way and blamed the store.
- **Fix:** An upload with a copied part is left out of an export whole, counted under
  multipart_copies_left_out, and warned of with its first key. The header's `copied` names what
  copies made, a small CopyObject's too, and a run that needs one that is absent or too short is
  refused before the gate for that cause. Its attacker found that the check refused the delete
  of an absent copied object, which a store answers as any other, and looked up every copied
  object first (19.6 s for 20,000). The second commit refuses such a delete only under a
  directory or of an input, looks up the inputs alone, and says where a placed object can stand:
  under a data set's root.
- **Evidence:** an_upload_of_copied_parts_is_left_out_of_a_replay (three logs) and
  an_object_copied_in_the_store_is_not_replayed_as_an_empty_one (MinIO, both object APIs) failed
  before. The finder's three real logs of copybig export no ck.pt. Second commit: that test
  failed at the first of its three new replays, and
  only_the_copied_objects_a_trace_needs_are_looked_up failed. The attacker's jobs, 25, library
  and audit logs: every one v0.10.9 replays is replayed; 20,000 copies and one PUT start in 0.1
  s, as in v0.10.9.

## 8. Requests over a client's own TLS were missing in silence beside ones that were seen

- **Level:** S1, common
- **Where:** runner/capture-shim/src/lib.rs, runner/interpose/src/capture.rs,
  runner/aeiou/src/requests.rs, runner/aeiou/src/capture.rs
- **Found by:** Object review, finding 1
- **Defect:** v0.10.9 judged a process by whether it showed any request, so boto3's listing hid
  pyarrow's or obstore's reads over https in the same process, or Java's beside it, and
  requests.jsonl said complete.
- **Fix:** The library records a connection's ClientHello and its first data no hooked SSL call
  wrote, or HTTP/2's beginning; the converter counts such connections by server, and one to the
  store leaves the requests incomplete, which every reader says. The store is what the endpoints
  name, by name, by address (an IPv6 socket's too), and by other names at these; another
  server's is a note.
- **Evidence:** v0.10.9 on the test's program: complete, 4 requests, no warning. Now incomplete,
  the peer named; so for obstore and Java over TLS to the store, by name and by IP. boto3,
  aiohttp, curl, and a Rust client of another server: complete. 40,000 connections convert in
  0.45 s, 225 MB (v0.10.9 0.37 s, 213 MB). Tests in preload.rs, requests.rs,
  capture_requests.rs.

## 9. A GET whose client closed the connection early counted the whole object

- **Level:** S1, rare
- **Where:** runner/capture-shim/src/lib.rs (close, SSL_free), runner/interpose/src/capture.rs,
  runner/aeiou/src/requests.rs, runner/aeiou/src/objectlog.rs
- **Found by:** Object review, finding 3
- **Defect:** v0.10.9 kept only the length the answer states, so five looks of 1000 bytes at a
  64 MiB object were 320 MiB read.
- **Fix:** The library writes the bytes it counted at close, where a body is still owed, and at
  SSL_free; the converter keeps what came of the last answer as `received`, and metrics, digest,
  and export count it (gets_closed_early). Where the kernel says more left the socket than was
  counted (splice, a forked child, a system call of the program's own), the stated length stays.
- **Evidence:** On MinIO, five looks at 64 MiB: 335544320 bytes by v0.10.9, 37735 now over HTTP
  and 14565 over TLS; 3,000,000 by splice stay whole. 40,000 connections closed early take the
  application as long as under v0.10.9. Tests in capture_requests.rs, requests.rs, objectlog.rs.

## 10. A file named after a presigned URL, or one with a token, put the secret into the export and the digest

- **Level:** S1, rare
- **Where:** runner/interpose/src/secret.rs, runner/aeiou/src/strace.rs,
  runner/aeiou/src/export.rs, runner/aeiou/src/capture.rs, runner/aeiou/src/trace.rs
- **Found by:** Object review, finding 4
- **Defect:** v0.10.9 kept the name of a download wget names x.tar?...&Signature=... or
  install.sh?token=... whole in trace.txt and in all that is made of it, with no warning.
- **Fix:** Metrics, digest, and export write REDACTED-N for the value of a parameter that signs
  a URL, or of a credential's that is long and not words and numbers; doc?key=17 stays. One name
  in, one out. Capture warns that trace.txt, not rewritten, holds such a name
  (trace.secret_in_a_name), and a replay refused for want of a file so named says what to do.
- **Evidence:** v0.10.9: three lines of the export had the signature, and no warning; now none
  has it, nor the tokens of GitHub's, GitLab's, and Civitai's names. doc?key={id}: captured,
  exported, and replayed, exit 0. Test only_what_lets_its_holder_in_is_taken_out_of_a_name, both
  lists; trace.rs, capture.rs.

## 11. Metrics, digest, and export said nothing of a process the library had not reached, and capture warned of ones that never connect

- **Level:** S2, rare
- **Where:** runner/aeiou/src/requests.rs, runner/aeiou/src/objectlog.rs,
  runner/aeiou/src/capture.rs, runner/aeiou/src/bin/aeiou_trace.rs
- **Found by:** The adversary's review of the fixes (reviews/shim.md)
- **Defect:** v0.10.9's capture alone warned of a statically linked client, whose requests are
  in no requests.jsonl. It warned the same of ldconfig, which Python's ctypes.util.find_library
  runs, in ordinary jobs.
- **Fix:** The first line of requests.jsonl has the warning, and each reader gives it once and
  notes it (processes_not_reached). A process the trace shows opened no connection is recorded
  (connected: false) and not warned of, nor is ldconfig where the trace cannot tell. complete
  stays true.
- **Evidence:** A static client beside boto3: v0.10.9's metrics was silent, each reader now
  names it once. find_library: a warning in v0.10.9's capture, none now. Tests in requests.rs
  and capture_requests.rs.

## 12. `--clean-namespaces` stopped at a name that was a directory and is a file

- **Level:** S2, rare
- **Where:** `runner/aeiou/src/trace.rs`, `clean()`; `runner/aeiou/src/export.rs`, `renamed()`
- **Found by:** The replay finder, finding 2
- **Defect:** What the directory had held is below a file by then, and the removal took "Not a
  directory" for a failure with part already removed. Where the file came by a rename, the
  export did not list what the directory had held, so what an interrupted replay left was
  refused.
- **Fix:** "Not a directory" is passed over as "not there" is. What the trace made in a
  directory that its own file or directory then replaced stays listed, unless what replaced it
  holds anything not the trace's. The second fix: only where the trace had made that directory.
  The first also kept a person's file that the trace rewrote in place in their own directory,
  and the advised option removed it.
- **Evidence:** `a_directory_that_becomes_a_file_is_cleaned_at_any_point` fails before and
  passes after, a person's file in the directory still refused and nothing removed. The finder's
  two jobs replayed again, and after an INT and two KILLs each: the program's tree. 240 random
  programs, each replayed, and those that passed again with the option: the same tallies of
  results as v0.10.9. `a_person_s_directory_the_trace_replaces_is_not_listed_by_what_it_held`
  fails on the first fix and passes after the second. 400 random programs that swap directories,
  each stopped at six points and then run with the option: in the 132 that differed from
  v0.10.9, no file of the person's that the program keeps was lost, and none is newly listed.

## 13. After a `cd` through a symbolic link, renames, removals, and mkdirs by relative names were dropped with no word

- **Level:** S1, common
- **Where:** `runner/aeiou/src/strace.rs`, `chdir` in `Tracer::call()`, and `cwd_of()`
- **Found by:** The replay finder, finding 1
- **Defect:** Strace prints `chdir("/data/x")` as called and every `AT_FDCWD<...>` after by the
  directory's own name; the tool kept the first, so calls with no directory argument went
  outside --root (6 renames and 4 unlinks of 10 gone from metrics, digest, and export, and the
  replay left another tree with exit 0), or, for a link inside the root, to a second name no
  tree has.
- **Fix:** The directory is the one the trace names it by, at the first call that does (without
  -y, at a `getcwd`, where that brings it to a root). Names given before that, and whole names
  by the link, are counted and warned of (`names_through_a_link`), and so is a directory led out
  of a root (`directories_linked_out_of_root`). The first fix looked through every link for each
  directory; the second looks up each link's names, and its warning gives the first name and
  counts only calls that made, renamed, or removed something.
- **Evidence:** Twelve real jobs (bash, pushd, subshell, Python, a thread, `fchdir`), straced
  with and without -y: with -y every rename and unlink by a relative name is counted in the
  eleven whose --root is the real name, and the twelfth, --root by the link, is refused; the
  replay leaves the program's tree in nine, and the other two (a mkdir right after the chdir,
  and a mkdir and an mv by the link's whole name) are warned of and not replayed right.
  `a_cd_through_a_link_leaves_relative_names_under_the_directory_s_own` and
  `a_directory_s_other_name_that_no_link_gave_is_no_link` fail before and pass after. A trace of
  1,000,000 lines with 125,000 directories each entered by a link: metrics 76 s after the first
  fix, about as v0.10.9 after the second;
  `many_directories_entered_by_a_link_are_read_in_a_time_that_grows_with_them` took 197 s before
  it and passes after.

## 14. A person's file renamed or removed by a link's name was listed as the trace's when it was made again

- **Level:** S1, rare
- **Where:** `runner/aeiou/src/strace.rs`, `by_link()`; `runner/aeiou/src/export.rs`,
  `finish()`; `runner/aeiou/src/trace.rs`, `check_kept()`
- **Found by:** The attacker of this round's replay fixes, twice
- **Defect:** `os.chdir(link); os.rename("in", "in.old"); open("in", "w")`: the rename is left
  out of the export, with a warning, but `in` was listed in `creates`, so the run was refused
  and advised --clean-namespaces, which removed the person's `in`. Older than this round.
- **Fix:** After a rename or removal by a link's name that is outside the root, and so left out,
  all that the trace made goes to `in_doubt`: the option removes none of it, and the refusal
  names the paths, up to ten, and says what to do by hand. Where the link's name is under the
  root, only what is at or below the file's own name (the first fix doubted all, also for a link
  to a file). A link changed while a process stands in it is told when the directory is next
  shown. Not closed: a link that only the rename or removal itself names, for no trace shows
  where it leads (the second fix asked the disk, which the third took out: an export is of its
  capture and options alone); aeiou(1) and aeiou-trace(1) say so, and to use the option on a
  copy.
- **Evidence:** `a_file_taken_by_a_link_s_name_is_never_the_trace_s` (relative, by `..`, and
  whole names, a link gone since, and four traces that must not be in doubt) fails before and
  passes after, and a run with the option leaves the person's file. The attacker's job, by a
  link outside the root and one inside: refused, the file there.
  `a_file_removed_by_a_link_s_name_under_the_root_leaves_the_rest_the_trace_s` fails on the
  first fix and passes after the second.
  `an_export_asks_nothing_of_the_disk_and_a_refusal_names_all_in_doubt` passes after the third.
  The attacker's 32 link jobs by three names: no file lost by the option with a new export, but
  for `ch_rot_rplus`, which the plain replay overwrites too, warned of, and, since the third
  fix, `wh_rot_realopen` and `wh_rot_realcd`, the case not closed.

## 15. A validation split's order, the same each epoch, was decided to be no shuffle once the trace was long enough, and the true answer was refused

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs, order_verdict, order_of, first_steps; odds.rs,
  p_shuffled
- **Found by:** The digest finder, on real DataLoader traces of a random_split folder
- **Defect:** The same file after the same file was counted as new evidence in each epoch, so a
  step seemed to repeat and the order was `other`; `permuted` was refused. Three epochs of the
  same job were `permuted`.
- **Fix:** The order is `other` only where the steps no earlier pass had taken show it alone;
  where only the repeats do, it is undecided and asked. So `other` is lost for small sets read
  many times and for a fixed order by size.
- **Evidence:** Test an_order_kept_from_pass_to_pass_is_no_new_evidence, failing before. 133
  generated shapes and 54 real programs, v0.10.9 against the fix: every refused truth is taken,
  no right verdict is refused.

## 16. Even lookups by key in an SQLite file were called skewed, and `uniform` was refused

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs, within_of, Within::of
- **Found by:** The digest finder, with Python's sqlite3
- **Defect:** SQLite reads 16 bytes at offset 24 before each transaction; that one offset was
  nearly half of the reads, so the hottest tenth was.
- **Fix:** `skewed` asks that the hottest tenth of the offsets have its share of the bytes too;
  else the skew is undecided and the line gives both shares. A small hot index beside large
  records is now asked.
- **Evidence:** Test a_small_read_before_each_record_is_no_hot_set, failing before; 3 real
  SQLite programs take `uniform`; hot keys behind the same small read are `skewed` still only
  where the hot set reaches the file: SQLite's own cache takes the hot pages of one connection,
  and then the skew is undecided.

## 17. A scan split among ranks and their workers by a small batch had the order `other`, and `sequential` was refused

- **Level:** S1, common
- **Where:** runner/aeiou/src/digest.rs, order_verdict, two_steps, order_by_name
- **Found by:** The digest finder, with torchrun and DistributedSampler(shuffle=False); the
  attacker found that the first version took rounds over 12 equal folders or more for a scan,
  and then that the second still did where the folders are of two sizes or the list begins
  midway
- **Defect:** The rule for a scan split by the batch asked for steps of one within a batch;
  ranks make them two or more.
- **Fix:** The two commonest steps are taken, whatever they are, and a scan begun again is found
  by the commonest. A lane that climbs to the end and then starts from another file has begun
  the scan again only where some lane had read a file of that second climb before; in rounds
  over folders none had. That also ends a false `sequential` of v0.10.9: rounds over 8 to 12
  folders or more read by one process, and every other file and then the rest, are now
  undecided. A step back is excused only where the set was read, during the climb before it, at
  least half as often as it has files between that climb's ends, so a round's last file, reached
  by the other step, no longer passes for one out of its turn. Lost to undecided: scans in order
  by 2 or 4 ranks that leave out another fifth of the files each epoch. And one scan of 1,126 by
  4 ranks of 2 workers that drift far apart.
- **Evidence:** Tests a_scan_split_by_ranks_and_batches_is_sequential and
  rounds_over_folders_are_no_scan, each failing before. Of 2,052 settings of rounds none goes
  from `other` to `sequential`; of 1,480 real scans by ranks, workers, and threads none that was
  `sequential` is lost, and 444 refused ones are now right. Of 300 lists over folders of two
  sizes or from midway on, 39 went from `other` to `sequential` before the last change and none
  do now; of 900 mixed lists 22 did and none do, and 4 false `sequential` of v0.10.9 are left.
