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
