# aeiou-trace(1)

## NAME

aeiou-trace - locality metrics of a real application from an strace of it, the trace file of the runner's `trace` node, the structural digest a fit is made from, the comparison of the application's with its abstract's, and the capture of the trace with its record

## SYNOPSIS

```
aeiou-trace metrics [OPTIONS] [--root DIR]... [-o FILE] TRACE
aeiou-trace export [OPTIONS] --root DIR -o FILE TRACE
aeiou-trace compare [OPTIONS] A B
aeiou-trace digest [OPTIONS] --root DIR [-o FILE] [--answers FILE] [--no-questions] TRACE
aeiou-trace capture [OPTIONS] (--root DIR | --endpoint URL)... -o DIR -- COMMAND [ARGS]...
aeiou-trace --help | --version
```

## DESCRIPTION

An abstract's fingerprint proves which operation stream ran; the locality metrics are for
proving it is the *right* stream, by comparison with the same numbers taken from a trace of
the real application the abstract models. `aeiou dry-run --metrics-json` (**aeiou**(1))
gives the abstract's numbers; **aeiou-trace** gives the same numbers, by the same
definitions and in the same document (`aeiou_metrics: 2`, with `"source": "strace"`),
from an `strace` of the application. It also exports an strace as the file the runner's
`trace` node executes literally, digests one into the structural summary an abstract is
fitted from, and compares the application's document with the abstract's: two digests'
structure by equality and the numbers of any two documents by distance.

**aeiou-trace** is a binary of the runner's crate, built and shipped beside **aeiou**(1).
`metrics` and `export` are its own (Rust, since 2026-10-29), and so is `digest`: its
document and report, its questions, the application records, and the answers file
(since 2026-10-31); and `compare` (since 2026-11-01): no Python is needed for any of it
(`DESIGN_REVIEW.md` §3.89). The trace is read in a stream, and the state kept is per open, per
thread, and per path under the root, never per call, so a trace of several gigabytes is read
in the time it takes to read it.

The trace is taken by `capture` (below), which runs the line that follows (with `%network`)
after checking the node, and keeps the record of the capture beside the trace; or by hand,
with

```
strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%process,sync,msync,madvise,munmap,mremap,mlock,mlock2,io_setup,io_submit,io_getevents,io_pgetevents,io_cancel,io_destroy -o trace.txt <command>
```

Start the command under `strace`, never attach to it running (`strace -p`): a descriptor
the command opened before `strace` attached has no open in the trace (see **What counts**).
Add `%network` to `-e trace=` when the application passes descriptors over a socket
(`SCM_RIGHTS`), so the `recvmsg` that delivers one is seen.

`-f` follows threads and children; `--seccomp-bpf` (strace 5.3 and later) stops a thread only
at the calls traced, where `strace -f` otherwise stops it at every call, traced or not (3.6
times slower without it on a microbenchmark, `DESIGN_REVIEW.md` §3.96; the trace is the same,
and where the filter cannot be installed `strace` proceeds without it); `-y` puts the path behind every descriptor on the
line (not `-yy`, which adds a socket's addresses, that no reader uses, by asking the kernel for
all of the host's sockets at each new one, and on NFS a GETATTR at each READ; a trace made with
it reads the same), which is how a call is known to be on the storage under test; `%process` records the
`clone`s, so descriptor tables and process trees are followed; the AIO calls are named
because `strace` classes none of them in `%desc`, and without them every libaio read and
write is lost (a context `io_setup` made and no `io_submit` named is noted,
`aio_contexts_without_io_submit`); `sync` and the calls on a mapping (`msync`, `madvise`,
`munmap`, `mremap`, `mlock`, `mlock2`) are named because `strace` classes them in no class or
in `%memory`, which records every `brk` and `mprotect` of the allocator as well, and each is
noted by name, a call on a mapping when its address is in a range an `mmap` of a file under
the root returned; `-v` prints whole arrays, where `strace` otherwise cuts
one at 32 elements and the requests of a larger `io_submit`, the results of an
`io_getevents`, and the iovecs of a `readv` or `writev` past the 32nd are lost (noted,
`aio_requests_truncated`, `aio_events_truncated`, `iov_arrays_truncated`, with
`arrays_truncated` saying to trace again); `-e 'verbose=!execve,execveat'` prints
`execve`'s argument list and environment as their addresses, where `-v` would print them
whole, and `-s 0` no call's bytes (a read's, a write's, a `sendto`'s: `""...`), where strace
otherwise prints the first 32 of each, so neither a password on a command line, a token in
the environment, nor a credentials file read, nor a header sent, reaches the trace; no reader
uses either (paths, `-y`'s, and arrays are printed whole). A trace that prints them is
noted (`execve_arguments_printed`, `buffer_contents_printed`, counted by call, with
`trace_may_hold_secrets` saying not to send it), and `metrics` and `digest` warn on standard
error once their output is written; the trace's digest holds none of it. `-ttt -T` are needed
for `--chain-gap-us`, for `export`'s timings, and for what `digest` makes of times (`-tt` serves it
too): without times, or with whole seconds (`-t`), it warns on standard error and in its notes
(`times_not_told`), takes every order from the lines, and leaves a bulk write's saves and what it
keeps of them undecided and lags and lifetimes out; whole seconds still tell how many saves there
were, their interval, and what was kept where every save and every pause told them apart by five
seconds or more, and that one process wrote them, never whether lanes began together. A trace with clock times (`-t`, `-tt`) may
run past midnight: a time more than twelve hours before the latest is the next day's.
The command names `-Y` puts behind process numbers are read past.

**What counts.** Calls on paths under `--root`, less `--exclude`. Library loading, `/proc`,
pipes, and sockets are not the workload. `open`, `openat`, `creat` are `open`; `read`,
`pread64`, `readv`, `preadv` are `read` and likewise for `write`; `fstat` and `statx` on a
descriptor are `fstat`, on a path `stat`; `getdents64` is `readdir`, once per listing;
`unlinkat` with `AT_REMOVEDIR` is `rmdir`; `lseek`, `ioctl`, `fsync`, `fdatasync`,
`truncate`, `ftruncate`, `fallocate`, `mkdir`, `rename`, `fadvise64`, and `close` by name. Any
other call that names a path or a descriptor under the root is not counted and is noted by
name (`not_counted:readlink`; an `fcntl` by its command, `F_SETFL` with the flags it set, and
none for a command that changes nothing on the file), as is every `io_uring_setup`, whose
ring's I/O no `strace` shows (unless the trace holds the ring's requests, an eBPF capture's,
below). The bytes `copy_file_range`, `sendfile`, and `splice` copy are not counted, but the
positions they move are followed, and `export` writes the later calls on those descriptors with
their offsets. A failed call counts as its op, but for one refused (`ENOENT`) for an empty name, which
is on nothing, not on the working directory (`rm -f "$UNSET"`, `mkdir("")` of cmake's, Python's `stat("")`):
`metrics`, `digest`, and `export` leave it out, noted `not_counted:mkdir:the empty name`, in an export
`not_exported:mkdir:the empty name`. Nothing that frees or moves a file's space is left out: `export`
writes a `truncate` with its length and a `fallocate` with its mode by flag name, and a mode
with a bit no flag names is left out and noted, never written as another. A descriptor used
without the open that made it, held from before `strace` began (attached with `strace -p` to
a running process, inherited from the shell, received over a socket), is a trace that is
incomplete: its calls are counted from position 0, `export` writes an open of it at its first
use (`"synthesized": true`, its flags `RDONLY`, `WRONLY`, or `RDWR` as the calls on it read
and write) so a `trace` node replays them, the header lists each such open
(`missing_opens`), and `export`, `digest`, and `metrics` print a warning on standard error
naming them, and go on. A descriptor with no path to open (a trace without `-y`) is left
out, noted by name; after an `fchdir` to one, relative paths are left out too, as they are
where the trace has named no working directory (`relative_paths_skipped`; `-y` names it at
`AT_FDCWD`, and since 2026-12-30 it is the directory of the calls that print none, `rename("a", "b")`). A byte of a name that is no UTF-8 is written `\xff`, in its hex, so names that differ
there stay apart; the names are counted (`names_not_utf8`), and a replay that reads such a file
needs it under the name as written. A name that holds a secret of a URL's (since 2027-01-01: a download that `wget` without `-O` named after a
presigned URL, `x.tar?...&Signature=...`, or one with a token, `install.sh?token=...`) is read with `REDACTED-N` for each, `N` the name's own, so two
names stay two; they are counted (`names_redacted`), and `export` warns. What is taken is the value of a parameter that signs a URL
(AWS's, CloudFront's, Google's), and of one whose name ends as a credential's does (`token`, `key`, `signature`, `sig`, `authorization`,
`password`, `secret`, ...) or that is a URL with one of these in it, where it is 16 characters or more and not words and numbers alone: `doc?key=17` stays. The name may be the URL escaped, once or twice (`k%3Ftoken%3D...`), or have
`@` for the `?`, as wget for Windows writes it. A replay that reads such a
file needs it under the name as written, and is refused without it: give it a hard link to the file, or a copy, so named. The position of a sequential `read` or `write` is tracked per open file
description from `open`, `lseek`, and the bytes each call moved, shared by `dup`ed
descriptors, by threads, and across `fork`, and kept whatever the file's name does while it is
open (a rename of it or of a directory above it, an unlink); a file renamed out of the root is
outside it from there on. An `O_APPEND` write, and a `pwritev2` with
`RWF_APPEND`, goes to the end of the file, moving the position there only if the call names no
offset (a `pwrite` never moves it), wherever the trace knows the file's size (from an open that truncated or created it, or a `truncate` or `ftruncate`, kept
through every call that changes it, whatever names the file has or loses); where it cannot, the write is counted from 0 and noted
(`append_to_unknown_size`). An append through `io_submit`, `io_uring`, or POSIX AIO goes to that
end too, whatever offset the request names, those submitted together one after another. The requests of one `io_submit` are a fan-out,
reaped by the matching `io_getevents`: its reads and writes, vectored ones by their iovecs'
bytes, among the first as many as the call returned (the kernel takes no request past them);
any other request, a sync, a poll, a no-op, is noted (`aio_requests_not_counted`). Not visible to `strace`: `io_uring` submissions and
page faults on a mapping; an application that reads through a mapping leaves every row
unseen. An eBPF capture's trace holds the `io_uring` requests (`DESIGN_REVIEW.md` §3.98):
after a header line, `--- aeiou: trace format 1, records aeiou_uring_sqe aeiou_uring_cqe ---`,
each request is an `aeiou_uring_sqe(ring=R, id=N, op=IORING_OP_NAME, ...)` record when the
kernel takes it and an `aeiou_uring_cqe(ring=R, id=N, ...) = RES` at each completion, paired by
`id` (`runner/REFERENCE.md` §13 gives the grammar). A read or write counts at its completion
with the bytes it moved, at its offset (or the file's position, which it moves); the reads and
writes one `io_uring_enter` submits are a fan-out, exported as one `submit` line (a vectored
one, whose length the record does not hold, and a multishot's results are left out of the
export and noted); an open, a close, an fsync, and a statx count as the calls they do; an
open into the ring's table is noted (`uring_direct_opens_not_counted`), and any other
operation by name (`not_counted:aeiou_uring_sqe:IORING_OP_NAME`) on a file under the root, and
always on paths the record does not hold. An eBPF capture's trace also holds the faults on
mappings of files (`DESIGN_REVIEW.md` §3.98 "Phase 4 step 2"; `aeiou_fault` in the header's
records): a thread's faults on one file, one after another at one stride and no quieter
between than the capture's `--fault-gap`, are one `aeiou_fault(path="P", off=N, stride=S,
count=C, major=M, write=0|1, in_call=0|1, page=B, span_ns=T, gap_max_ns=G, addr=A) = 0 <DUR>`,
stamped with its first fault's start, `off` the first fault's page in the file, `major` the
faults that read the disk, `in_call` a call's copy of a mapped buffer, `span_ns` from the first
fault's start to the last's end, `gap_max_ns` the longest quiet time inside it, and `<DUR>`
the time its faults took. And libaio's completions (`DESIGN_REVIEW.md` §3.98 "Phase 4 step 3";
`aeiou_aio_issue aeiou_aio_complete` in the header's records): after an `io_submit`'s line an
`aeiou_aio_issue(ctx=0xC, id=N, member=M) = 0` for each request it took, `member` its place in
the line's array, and an `aeiou_aio_complete(ctx=0xC, id=N, data=0xD, in_submit=0|1) = RES`
when the kernel posted its result, `in_submit=1` before the call returned; a read or write then
counts at its completion with the bytes it moved, paired by `id`, not `aio_data`, and
`io_getevents` only collects (notes `aio_completed_in_submit`, `aio_completed_never_reaped`).
And POSIX AIO (`DESIGN_REVIEW.md` §3.98 "Phase 4 step 4"; `aeiou_aio_read aeiou_aio_write
aeiou_aio_fsync aeiou_lio_listio aeiou_aio_serve aeiou_aio_suspend aeiou_aio_return
aeiou_aio_cancel aeiou_aio_refused` in the header's records): each request at its issue,
`aeiou_aio_read(id=N, aiocb=0xA, fd=F, off=O, len=L, notify=K) = 0` (`aeiou_aio_write` the same,
`aeiou_aio_fsync(id=N, aiocb=0xA, fd=F, op=O_SYNC|O_DSYNC, notify=K) = 0`,
`aeiou_lio_listio(mode=LIO_WAIT|LIO_NOWAIT, list=[{id=N, aiocb=0xA, op=LIO_READ|LIO_WRITE, fd=F,
off=O, len=L, notify=K}, ...], nent=E) = 0`); `aeiou_aio_serve(id=N) = 0` under the glibc
helper thread, just before its call that serves the request (its line as strace prints it);
`aeiou_aio_suspend(ids=[N, ...], timeout=T) = RET <DUR>`, `aeiou_aio_return(id=N) = RES`,
`aeiou_aio_cancel(fd=F, aiocb=0xA|NULL, canceled=[N, ...]) = RET <DUR>` at their return,
stamped with their call; `aeiou_aio_refused(id=N) = -1` for an issue glibc could not queue. A
request counts once, in the thread that issued it, when the helper's call returns, with the
bytes it moved (notes `posix_aio_refused`, `posix_aio_canceled`, `posix_aio_never_served`,
`posix_aio_never_collected`); `export` leaves a request refused, canceled, or never served out
of its `submit` (`not_exported:posix_aio:WHY`).
`metrics` counts the faults apart from the calls, in `faults` (FILES; the
note `faults_kernel_observed` says what they are: the kernel's view of first touches, weaker
evidence than a call), `export` keeps a mapping as one read of its range (`mmap_as_read`) and
notes the faults it does not replay (`faults_not_replayed`), and a capture whose
`fault-around` check was waived, or failed when taken again at the command's end, says so in a
line, `--- aeiou: faults: a first touch of a page may not fault (WHY) ---`, noted as
`faults_first_touch_unseen`. A record of a kind a reader does
not know is skipped and noted by name, and a header of a newer format noted
(`trace_format_newer`).

## COMMANDS

### metrics

Computes the metrics document of a trace: the read/write mix, request sizes, reuse
distance (per instance, in the order the calls returned), sequential run lengths (per
thread, per path), popularity of blocks and objects, and, where the trace shows a fork,
fan-out and depth. An exported trace file (`export`'s output) measures too, with a lane as
the context and the file as one instance; the header is sniffed.

### export

Writes the runner's trace file for a `trace` node: JSON Lines, a header, then one op per
line in the order the calls returned (a call that made a path before those refused with
`EEXIST` for it, and before those that found it though nothing was there before, as a poller does, whichever returned first), a lane per traced task, opens by id, paths relative
to the one `--root`. A sequential read or write on an open that more than one lane used is
written positioned at the offset the trace shows it used, as is every read and write on an
open whose `O_APPEND` write went to a known end of the file; an `mmap` of a file range is one
positioned `read` of the range (`"mapped": true`), as much of it as the file holds; a call the schema has no op for is dropped and counted by
name in the header's `notes` (a `link`, so a trace that uses the name it makes, git's, cannot be
replayed; a `renameat2` with a flag other than `RENAME_NOREPLACE`, `mv`'s, which is a rename; a `symlink`, with every rename, removal, stat, and refused open of the link it made, a
path through that link being the one it leads to; a `copy_file_range`, a `sendfile`, a `splice`, a
`FICLONE`: a trace that later reads what only such a copy wrote is warned of, its header lists the files under
`"unfilled"`, and `aeiou run` refuses it (`aeiou dry-run` warns), since a replay's files would be empty there: `--exclude` leaves them out). An `O_PATH` open (a handle on the path that moves no data) and an
`O_TMPFILE` one (an unnamed file in the directory it names) are left out and noted
(`not_exported:open:O_PATH`), never written as an open of the file or the directory, and the
calls on the descriptor with them; a flag of an open the trace file has no name for is left
out and noted by name (`open_flags_dropped:O_NONBLOCK`). A read or a write after the program took
`O_DIRECT` off its open (`fcntl` with `F_SETFL`, as `dd oflag=direct` does before its last, partial block)
is written with `"direct": false`, and a run takes it off its descriptor before the first of them; `O_DIRECT` put on
by `F_SETFL` is not followed, only noted (`not_counted:fcntl:F_SETFL ...`), and an open it is taken off and then
put on again is marked nowhere. The file's sha256 is printed, for the abstract's
`w.trace("app.jsonl", sha256)`; the runner refuses the file when it differs. The trace is read
twice (the first pass learns which opens several lanes shared, the earliest start, and what each
AIO request returned; the second writes), so standard input is first copied to a temporary
file; the trace file is written beside *FILE* and renamed into place, so a failure leaves none; a
symbolic link there is followed, and a device or a pipe is written to.

### compare

Compares two observation documents, *A* the application's and *B* the abstract's. Each is a
digest (`aeiou_digest: 2`) or a metrics document (`aeiou_metrics: 2`, or 1, a capture's from
before 2026-10-22), which has numbers and no structure; the abstract's digest is the digest of
`aeiou dry-run --emit-trace` (**aeiou**(1)), or of an strace of `aeiou run`, which checks that
a backend issues the abstract's calls.

**Structure**, when both are digests, by equality. *B*'s own I/O is set aside first and
listed: a name beginning `.aeiou` (no workload name may, V13) and, where *A* has no template of the root, one of it that
is only stats; the runner's checks before the gate (a `stat` of a dataset's file) are not, and
show on an strace of `aeiou run`. Templates pair by `--pair`, then by identical text, then by
shape (the same fields with the same kinds and widths, and the same kinds of site) where one
template of each side has it. A template of *A* that nothing pairs is a difference; one of *B*
is listed. Per pair, each aspect is `same`, `DIFFERENT`, `not compared`, or `shown`: the fields
(kind and width); per site, by phase, its kind and each verdict (a phase holding a set and a
`within` site on either side compared as two, the second's aspects named `(PHASE, within)`), a set on one side and a `within` site on the other `DIFFERENT`, and
the verdicts both have compared; a side's undecided verdict
not compared and its owner's asserted answer compared in its place (labelled `assertion`);
the set of op kinds; the set of motifs (a motif that depends on file size is structure, so the
run takes the trace's sizes); where either side's template has a `space`, the kinds of what
its calls did to the space its files hold (truncating opens, of a path written before,
`truncate`, `ftruncate`, to length 0, `fallocate` by mode), never their counts, which grow with
the scale; the peak of lanes at once on the template (each phase an
interval of its lane); and the lanes on it and in all, shown and never judged, the peak
noted as the run's timing where it differs. A set's `shares` is judged unless one side has
one lane, which is the run's. Then each pair's counts, shown and never a difference: paths,
opens, bytes written and read, and its units a lane; a count that differs is `set by the
run` (a stonewall or a load sets it: a parameter of the abstract, not a fact to fit), and a
split of one total among the lanes otherwise is `split by the run`; the last line of the
structure says how many of each. A difference of structure exits 1, and under `--judge` it
decides the verdict whatever the rows.

**Numbers**, one row per metric
with both values and a distance in [0, 1]: the difference of two shares (mix, ops by kind,
first touches, bytes in multi-op runs, popularity of the top 0.1 %, 1 %, 10 %), the largest
difference between two histograms' cumulative shares (request size, run length, reuse
distance), or the total-variation distance of two exact distributions (fan-out, depth).
`--max-distance` is one bound for every row; `--judge` is the rule by class: each row's
allowed distance is the tolerance of its class plus the row's largest distance between *B*
and each `--self` document, the same abstract at another seed, so an abstract is not asked
to be nearer the trace than it is to itself. Rows with nothing on either side, popularity
rows over fewer than 10 units, and `depth` where a side cannot have it (an strace read
without `--chain-gap-us`, an exported trace file, an object log) are not judged. The
class tolerances built in are the repository's defaults: 0.05 for `mix`, `ops`,
`request size`, and `popularity`; 0.10 for `run length`, `reuse`, `reuse distance`,
`fan-out`, and `depth`. A tolerance file replaces them.

### digest

Writes the digest document (`aeiou_digest: 2`) of a trace, the structural summary a fit is
made from, without the trace leaving its owner: no raw path unless `--paths` asks, no data
bytes ever. It reads the same calls `export` writes, through the same resolver, or an
exported trace file. **Path templates**: every run of digits in a path under the root is a
field (`train/{a:05}/sample_{b:09}.npz`; a run of 16 or more hex digits of one case with a letter in it a
hex field, `{a:x32}`, and so a UUID with its dashes, `{a:x36}`; the random characters of a
temporary name of Python's or Rust's `tempfile`, once a second one is seen, a text field,
`tmp{a:s8}` or `.tmp{a:s6}`; a directory named for the first digits of the hashes in it, once a
second one is seen, a hex field, `{a:x2}/{b:x64}`), with how many values each field took and their range, and per
template the op mix, bytes, request sizes, and how each open moved through its file
(`whole`, one sequential run from offset 0; `sequential`, one run from elsewhere;
`positioned`, more than one run; `mapped`, by a mapping, in whole or in part, where nothing says
which of its bytes were touched: the ranges are counted apart, `mapped`, their files' *size* is
undecided, and a warning on standard error says so, with the faults an eBPF capture saw). **Lanes and phases**: a lane is a traced task; a unit is
the calls on one open from `open` to `close` (a path call, an open that failed, or an
`io_submit` is a unit of one op, and a failed open touches nothing: no site counts it); a unit's motif is its op sequence with repeats collapsed (`read+`, `(lseek
read)+`); a phase is a run of units of one motif on one template, with the repeat counts
and the think time between units. A lane that turns from one phase to another more than 1,000
times (an image and its label, open by open) has them folded, one for each template and
motif in the order each first came, `phases_folded` saying how many there were. **Space**: per template, only where something happened,
what its calls did to the space its files hold, a load of the filesystem's own (taking a
file's extents apart and reclaiming them, deferred): its opens with `TRUNC`, of them those on a
path an earlier open had written and those on a path the trace had not seen before, its
`truncate` and `ftruncate` calls and those to length 0, its `fallocate` calls by mode, and the
bytes of the ranges `PUNCH_HOLE` freed and `COLLAPSE_RANGE` removed, and the bytes its
truncates discarded where the trace shows the size (set by a truncate and moved by every write
and allocation after it, carried through a `rename`, of the file or of a directory above it), with the truncates of a size it does not
show counted apart, never guessed; an open with `TRUNC` reads
nothing where one without may read the whole file. **Sites**: what the digest judges, a template or, where
a template is two phases, the opens of one (`0/write`, `0/read`), of six kinds; an open that moved
no data (for a stat, an fsync, an advice, or a copy in the kernel) is no save and no sample's read
where the others' data goes one way. A
*metadata* site is a template that moves no data, opened twice or more or of two items or
more (empty files made, statted, and removed; directories walked): its items; its *life*,
each lane's order of stages (each kind of call but `close`, `open > stat > unlink`; calls begun
at one time in the order of the trace's lines), the
lanes' distinct orders joined by `;`, with the stages over all lanes shown as *phases*
(`then` where one began after every one before it ended, `with` where it overlaps one), the
run's and never judged; the items each lane made, shown; how long an item lived, from its
first call to its removal; one fact, how many items at scale; and no question. A
*set*, a template opened at least twice and read (a sample set), has the three verdicts
below; read-only names with a hex field are a set, noted that a keyed store written
elsewhere fits as well; where the trace renamed files to some of those names, how many, from which
template, and that a store that writes under another name first fits them, the rest as before. A *keyed* site is a template whose writes and reads interleave
(a read of a path before a later write, or an open both read and written; a KV cache); a
hex field in its name supports it and never makes it alone. It counts its keys, the reads
after a write and before any, the re-reads and the share of reads the top tenth of the
keys take, and the lag from a key's write to each later read, in time and in touches; its
verdicts are *origin* (`traced` when every key read was written in the trace, else
undecided between an earlier run's warm cache and another writer), *reuse* (`repeated`
when a key is read again, else undecided), and *size*. All of a template's writes before
all its reads is two phases, a *bulk write* and a reader (a vector database's leaves,
written by a build and read by a search); reads before its first write, of paths it never
writes, starting in the trace's first quarter (from its first call to its last), are a
*restore* (a load of an earlier checkpoint, of one file or many, one file read at many positions only where
three quarters of the bytes it spans or more were read and three reads at most, or under a quarter
of them, came back to an offset, which a search seldom does, else a *within* site, its `note`
saying, as that of every *within* read before the first write does, that it may be a restore, of a
part of the file or late, after the application's start-up I/O and its
model) and the writes after it a bulk write; starting later, they are a reader. A job started again in the
trace, its processes begun once those before had all ended, is told from a keyed store where each start that
writes read, before its own first write, one save alone, the last or the one before it: one file, or all the files
one field of the name marks (`step-{a}/`); where no path is written once it was read; and where a start that
loaded a save, or the one it loaded from, wrote two saves or more. Its reads are then a *restore*, which counts
the later starts that loaded a save (`resumed`), and its writes one bulk write; a path that only a later start
writes again is no evidence against a checkpoint. Where a start that writes nothing read several saves, as an
evaluation of them all does, the reads are a reader instead. Anything else stays *keyed*: a cache or a store
started again that finds several of its files, a merge, stages that each take the last one's output, a job of one
save a start, names with a hex field of more values than starts, an evaluation beside the training, a process
whose end is not in the trace, a file saved over after it was loaded. A store whose hits were exactly one file,
or one such save, has a restart's shape and is read as one. A *bulk write* site, opened at least twice and only written (a checkpoint, an index
build), finds its *saves*: bursts of opens, each starting within the burst's own length of
the one before, and bursts a pause parted in one save's directory (`checkpoint-{a}/`) joined, where
the directories tell the saves apart and other ranks wrote other files of it in each (rank 0's file
written once the model is); `simultaneous` when every save's lanes open their first files within a
quarter of its length (a distributed checkpoint), `one_writer` when one process writes them
all, one lane a save (plain DDP's rank 0, whose writer count at scale is asked; a thread started
for each save is of its process where the trace shows the `clone` that made it or the request
library its process; and several processes are one writer where each had ended before the next
one's first write, as one forked for each save or a job started again, a process whose end is not
in the trace taken as alive), `staggered` when a save's lanes start apart or several processes alive
side by side write a save each, whether or not two of their writes met,
`mixed` otherwise, and their interval; every field of its name, `varies`, `constant` once a second
save keeps it, else undecided until one; its *rewrite* (a checkpoint is never overwritten,
so a byte of a path written again, by any other open, truncated or unlinked between or not, is
evidence against one; bytes one open wrote again itself are a header filled in before the close,
unless they come to half its file or more, each byte counted once, when *rewrite* is undecided
(zeros written first, or a save over the last); several opens writing apart, `writers`, are not; and a save written under
another name and renamed over the one before it, `replaced`, is not either), the share of opens with an `fsync`, their own or one of another open of the file after they wrote;
*retention*, from its unlinks, a file followed through its renames and its directory's:
`kept` (nothing deleted; `held` how many are left where a later save wrote over every file of an
earlier one, which is then held no more), `keeps` N (saves deleted only once
a later one was stable; N the most held after a deletion, and 1 where each save replaced the
one before it by a rename), or `unsafe` (a save deleted
before the next was stable), undecided where saves so near one another that a burst holds
several may have been the later one, a hard link gave files second names, or the application removed
or renamed files through `io_uring`, whose names the trace does not hold (a strace shows no request of a
ring, so a removal by one is not seen: `not_counted:io_uring_setup` says there was a ring); *label*, `checkpoint` or `output`, which a rewrite or a read
after the first write decides as `output` and nothing in a trace decides as `checkpoint`,
with the evidence that supports it listed (so the saves of a job that starts again and loads one,
but ends before its next save, are `output` too, and the answer `checkpoint` is refused: an index built
and then searched looks the same); and *size*. A *within* site is one open of
eight or more reads in more than one run (an index traversal), or, where the template has
other opens, every open of it that only reads so, however many, the rest judged apart (a file
read whole and then at random positions is a set and a within site; `opens` says how many), but
for the opens that read their file whole as a loader does (`torch.load`, an `.npz`, `h5py`),
which are the set's, all of them or none: three quarters or more of what any open read of the
file, few reads coming back to an offset, in three in four or more of the files read so often,
where half or more of those opens went over their file five times at most, or forward at two
jumps in three, as reads in no order do not. Files read whole in more parts and in less order
(Parquet of many column chunks on Arrow's threads, an HDF5 file of many datasets), a few columns
of each, or a mapped TIFF's directory read again and again, are a *within* site still. One over
two files or more may be an index of several files or a data set read in passes, so it has a
set's passes, *selection*, *order*, *shares*, and *size* too (below), and a set's facts; its `note` says
how many files, how often each was opened, and to answer what applies and "don't know" to the rest; and,
where files of one template lie on both sides of eight reads (Parquet files of one to six row groups), how
many others are the set beside it, where the two share no file, each site's passes and files then its own. Of a *within* site it gives
the reads, the distinct offsets (each open's own) and the share that revisit one, the span read, the sequential runs, *skew* (the top
tenth of the offsets' share of the reads against a uniform spread's; undecided under fifty
reads, where that tenth has no such share of the bytes, as the few that SQLite reads before each
lookup have not, and where a uniform spread would show such a share, or one whose hottest tenth takes half
of the reads would look as even, 5 % of the time or more), and two verdicts no trace decides, *memory* (does the file fit at scale) and
*dependency* (does each offset depend on the last read). For a set, its
*selection* verdict says what the sequence of paths decides between a permutation pass
over the set (`consume`, each path once per pass) and a draw with replacement (`choose`): a
repeat before the set is exhausted refutes a pass that ends before the next begins; two or
more passes of equal length refute the draw where one would make them less than 5 % of the
time (over a few files it makes two or three by chance, and the verdict is then undecided
with the number of passes that would settle it); where passes overlap (prefetch, several
workers) the paths' touches decide, every path touched equally often, or once less with the
last pass cut short, a permutation where a draw would touch them that evenly less than 5 %
of the time, the verdict saying by how much the passes overlap, and undecided where it may,
where no pass is to be seen, or where the lanes are too many for the set, four files a lane or
fewer, for their passes to show; passes that each take a part of the set, as epochs stopped
early do, refute the draw where one from the corpus its distinct paths imply (or `--candidates`,
where smaller) would make so few passes less than once in 1,000, `consume` then left undecided
with the steps an epoch as what settles it, and both are left undecided where a draw would up to
5 % of the time, or where passes of some one length, of 16 files or more, would hold no path
twice, counted from the first touch or back from the last. So `choose` is decided only where
every such length finds a path twice within a pass: a draw that repeats too seldom to show it
(1,600 touches of 20,000 files) stays undecided; and a file that comes again for another part of it is no
draw of files: where the opens of one file began their reads at different offsets (a loader that
opens a shard for each record), or mapped it, which shows no part, the draw stands only where the
parts, each a file and where in it (`parts` how many), come again as a draw's do, each file's first and last
part (a head or an index, which each worker may read) left aside, and are not blocks that may hold several records, else the verdict is the
parts'; no draw of several files either where most of the files, or of their parts, were touched the same number of times and the
rest fewer, as a loader that reads a whole file or row group for each record of it makes them in a whole epoch
(in a part of one a trace cannot tell it from a draw, and the verdict is
still `choose`); and one file opened again for other parts of it, or mapped again, is no pass over a set, nor is it
shown to be a draw: its parts that come again leave the verdict `undecided`, `choose` refuted only where they come too evenly for one, while a file each
process comes to once (a second open made while the first is held counted with it, as safetensors
loads a file) is judged by its passes, `consume` from six opens on; no repeat at all decides nothing unless the corpus (`--candidates`) is
small enough that a draw would have repeated (the birthday bound, at 5 %), and then the
verdict says how many touches would decide it. *Order* within a pass (`sequential`,
`permuted`, `other`) and the bytes per open (`constant`, `per-path`, `drawn`) are judged
the same way, each decided only where chance would show the like less than 5 % of the time, each `undecided` with what settles it. The order is each lane's, over the
lane's own passes and the paths' natural order (a number in a name as the number, a hex key
as text), or, where that shows no scan and the names sorted as text do (`f.10` before `f.2`, by their bytes, as
Python's `sorted` of whole paths or a directory's names at a time give them), that one, `sorted` then `text`; a sort
by a locale's rules, as `ls` may give it, by time, or by a directory's own order is in neither. So lanes that each scan their share are `sequential`, with the `step` a lane takes
through the set (1 a scan; more where lanes split one scan; 1 with a `skip` where they split it by
the batch, or the ranks' step with one where ranks split it and their workers then do, each taking some in a row and passing over the others', never going back but to begin
again, as a scan resumed midway does, one whose first file an epoch misses, or a rank's share padded
with the set's first file, or for one file out of its turn: blocks of neighbours read in a shuffled
order, or rounds over folders, the first file of each and then the second, go back otherwise, and are `other`, or undecided where the blocks are long or few, as a scan
of three pieces or more out of their order is). A step taken again in a later
pass, from the same file to the same, is no new evidence: where only such steps tell an order from a shuffle (a
validation split shuffled once and read so in each epoch, a sort the trace does not show), it is `undecided`; the lanes' interleaving, the
run's, is shown as `merged` and never the verdict. `shares` says how the lanes share the set:
`one_lane`, `disjoint`, `same`, or `overlapping`, with each lane's touches. **Facts**: every site lists the facts a
person can give about it at scale (below, under asking), each with its question and, where the
trace bounds it, the least value the trace allows and what it shows. **Metrics**: the document
`metrics` writes of the same input under the same `--instance-root`, `--chain-gap-us`, and
`--metrics-block` (`aeiou_metrics: 2`), so one document carries a trace's structure and its
numbers: of an strace, the strace's own reading, taken beside the export's first pass (every
call under the root counted, a libaio request when it is reaped); of an exported trace file or
an object log, its exported lines (a lane is a context, the whole input one instance). **Open**: every undecided verdict as a
question in the application's terms, its candidate constructs, what evidence settles it,
and the candidates' divergence at `--epochs` passes (the share of the set a draw with
replacement never reads, e^-N, against zero for a pass), ranked largest first. **Asking**:
on a terminal, before it writes, the digest asks the trace's owner what the trace cannot
decide. First the application: when a path matches a record's signature (`applications/`,
see FILES) it asks "this looks like X, is that right?", X the application whose signatures
match a path of the most templates (IO500's run holds mdtest's names, and IO500 explains
them all), otherwise which application from the list, then the version, in the form the
record states when the product's are not dotted numbers (IO500's `sc26_v4` is 26.4), then the record's options, the few that change the storage
workload, each a list with the default marked and "don't know" present; the record's
assertions then answer what they can, with the record as their provenance, and the blind
spots the choices cause (mmap, io_uring, an object store) are said and noted. A version no
record claims gets the nearest lower record, its assertions offered one by one for the
person to confirm. Then, facts first and the open questions in rank order: for every site with an open
question, the facts of its kind (a set: how many files of its kind exist at the scale the
application runs and how many passes the benchmark will make; a keyed site: the keys it
holds at scale and the requests the benchmark serves; a bulk write: every field's count of
values at scale (ranks or steps) unless two saves showed it constant, how many times the
benchmark writes this kind of file, how many saves the application keeps, and, for one
writing lane, how many processes write each save at scale; a within site: the file's size at scale and the queries the benchmark runs, and, over two files or
more, a set's two as well, its `note` shown first;
Enter for don't know; a fact decides what it can, so a corpus small enough refutes a draw
and no behavioral question follows), then each open item
on one screen, the evidence, the question in the application's terms, numbered choices with
"don't know" always among them, and what the choice changes at scale; an answer the trace
contradicts is shown the evidence and asked again, never recorded. Every answer is recorded
in the document under `asserted` with who gave it and when, beside the verdict it answers,
which stays the trace's (`undecided`), never as a measurement; an optional "how do you know?"
note goes with it; an answered item leaves the open list, a "don't know" stays on it, marked.
The answers are also written as an answers file (`aeiou_answers: 1`), given with `--answers`
or named after the document, which a later run replays without a terminal, so trace file plus
answers file reproduces the digest. Without a terminal, or with `--no-questions`, nothing is
asked and every undecided verdict stays open. An answer a replayed file carries against a
verdict the trace decides is rejected with the evidence and listed under `rejected`; one
agreeing with it is redundant and noted. The trace is read as a file, never from stdin: the
comparison after the fit and a re-run with answers read it again.

### capture

Start *COMMAND* under a trace and write the capture directory (`-o DIR`): `trace.txt`, the
strace text every other subcommand reads (`aeiou-trace metrics DIR/trace.txt --root ...`),
and `capture.json`, the record of what was captured and how (FILES). The source is strace,
`strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=...,%network,... -o DIR/trace.txt --
COMMAND`, the line above with `%network` always (an owner cannot know whether descriptors
pass over a socket), or eBPF (below); `--source auto` takes eBPF where this binary can load
its probes and strace elsewhere, and says why. The command
is always started, never attached to (no `-p`), as the invoking user in their environment;
the tool never prompts. It exits with the command's status, and when a signal ended the
command, the tool ends by the same signal once the record is written, as strace does. The
command starts with the signals ignored and blocked that the tool was started with, as it
would without the tool (since 2026-12-29: before, it started with `SIGPIPE` ignored under
eBPF). A
`SIGHUP`, `SIGINT`, `SIGQUIT`, or `SIGTERM` sent to the tool alone (by `kill`,
**aeiou-launch**(1), a scheduler's time limit) is passed to the command, and the record says the
capture was interrupted; a `SIGUSR1` or `SIGUSR2` is passed to it too, and interrupts nothing
(since 2026-12-29 `SIGHUP`, `SIGQUIT`, and these two, which ended the tool and lost the
capture). A sender that signals the tool and the command both has the command take it twice. A
terminal's Ctrl-C already reaches the command's process group. One that comes before the
command is started (at the checks' end, the barrier, an anchor) ends the tool, and nothing is
run (since 2026-12-29: the command was started first, and then sent it). Once the command has
ended and processes it started run on, `SIGHUP`, `SIGINT`, `SIGQUIT`, or `SIGTERM` ends the
capture (since 2026-12-29: it went on until they ended): under eBPF they run on untraced, which
the record says (`complete` false), and under strace, which cannot leave them, they are sent
the signal, and `SIGKILL` at a second one.
Messages go to standard error,
prefixed, so the command's standard output stays its own.

**The eBPF source** (`--source ebpf`, `DESIGN_REVIEW.md` §3.96 "Phase 3"). Probes this binary
carries on the raw tracepoints `sys_enter` and `sys_exit` record the same calls as the strace
line (its classes and named calls, strace 6.8's set for this architecture, x86_64 or
aarch64) for the command's process tree only, followed from its first instruction through
every fork (`sched_process_fork`) to every thread's end (`sched_process_exit`; a process
leaves the tree when the last of its threads ends, so a later program given its recycled pid
is not traced; `DESIGN_REVIEW.md` §3.98): a record at
each call's entry with its arguments and the paths it names, copied by the probe (a path whose
page is not resident is read again at the return, and every one never read is counted), and
one at its return. A probe cannot make the application wait, so it costs a fraction of
strace's stop per call, and a ring buffer (`--buffer`, 256 MiB by default) holds the records
until a reader thread copies them to `DIR/syscalls.bin`; when the buffer is full the records
are lost, counted per CPU with their times. After the command, the records are converted to
`trace.txt` in strace's own lines (`-f -ttt -T -y`: unfinished and resumed calls, each
descriptor's path from the opens, `dup`s, forks, `chdir`s, and `exec`s before it, `+++` lines
at each thread's end), so every subcommand reads it unchanged; what the readers never use is
printed as the address strace prints when it cannot read a buffer (a read's bytes, a `stat`'s
structure, and `execve`'s arguments and environment, which are not copied: no secret in them
reaches the trace). **No secret in a capture** (brief item 62, `DESIGN_REVIEW.md` §3.97): under either
source `trace.txt` holds no `execve` argument list or environment and no call's bytes (the
line above), `requests.jsonl` no header that carries one (Object requests, below), and
`capture.json` the command line with the value of every option or variable named as a secret
(an option `password=X`, or `token` followed by `X`, written with its dashes, or
`AWS_SECRET_ACCESS_KEY=X`; a name holding password, passwd,
secret, token, key, credential, auth, signature, session, or cookie, or, since 2026-12-30,
whose last word is pass, pwd, passphrase, passcode, cred, creds, sig, hmac, or bearer:
`DB_PASS=X`; Hydra's `+NAME=X` and `++NAME=X` too), of a header
(`Authorization: X`, also joined to an option's name by `=`), and the password of every URL (`scheme://user:password@host`, in
`--endpoint` too) and what signs a presigned one (`X-Amz-Signature`, `X-Amz-Credential`, a
SAS's `sig`, and any parameter so named) replaced by `<redacted>`, the places listed. Such a name is found inside an argument too, a
script's text (`bash -c "export HF_TOKEN=X; run"`), a connection string
(`host=h password=X`), or a document (`{"password": "X"}`), its value replaced and the name
kept; where the text can be read two ways, more is replaced than less: a list, a call, or `$(...)` to
its closing bracket, and a `"name": "HF_TOKEN", "value": "X"` in its value. A secret passed by
position (`login X`, `-u USER:X`, `-pX`), under a name that says nothing (an option `pat`),
beginning with `-` after an option, as a bare word after a bare name (`password X`), or before
its name, is not
recognized: `--argv none` keeps the program's name alone. A file's name is left in `trace.txt` as it is: where one holds
what signs a URL, or a token, the capture warns, `trace.secret_in_a_name` in the record, and the digest and the export
write `REDACTED-N` in its place. `--convert DIR` writes `trace.txt` again from `syscalls.bin`
(and `requests.jsonl` from `requests.bin`). It needs
root, or the file capabilities `cap_bpf,cap_perfmon` (`cap_sys_admin` before Linux 5.8) granted
once by an administrator on a node-local copy of `aeiou-trace` (`setcap
cap_bpf,cap_perfmon+ep`; not over NFS, which carries no capabilities), and a kernel with BTF
(`/sys/kernel/btf/vmlinux`), from which it takes the offsets it reads in kernel structures.
**`io_uring`'s requests** (`DESIGN_REVIEW.md` §3.98, brief item 54 phase 4): where the kernel
has the tracepoints `io_uring_submit_req` and `io_uring_complete` (`capture.json`'s `uring`
says whether, and why not; the capture goes on without them), probes there record each
request of the command's processes as the kernel takes it, after it reads the submission
entry (the descriptor, offset, length, and an open's or a statx's path), and each completion on
a ring they submitted to, whoever posts it (an interrupt, the kernel's SQPOLL thread); the
ring a descriptor is, at `io_uring_setup`'s return, and the files `io_uring_register`
registers, so a registered file's index names its path. They are written as the
`aeiou_uring_sqe` and `aeiou_uring_cqe` records above. Under SQPOLL a request is the kernel
submission thread's, not the thread's that asked for it; a completion reaped from the ring's
memory shows no reap; `IORING_OP_URING_CMD`'s contents are not decoded; each request is two
records in the buffer.
**Paths** are those of the recorded opens, their symbolic links resolved when the capture is
converted, after the command has ended: an open through a link is of the file it leads to, as
under strace, and `--root` on that file's directory finds it (since 2026-12-29: before, it had
the link's name). A link that the command's own calls made or moved (`latest -> step-N`) led where
they say when the open was made; any other, a directory on the way or the file's own name, where
it leads at the conversion. One of those changed since, by the command (which link stood before
its first move is not recorded) or by anyone before a later `--convert`, leaves the open the link's name (`latest/model.pt`), counted
(`links_changed_since_opened`) and said by `capture`, `metrics`, and `digest`, and one removed since does so uncounted.
A link that the command made and something its trace does not show then moved (another program,
another node, an `io_uring` request) is the one the disk has for the opens after its change time;
those between the command's last change and that time have the link's name, counted. Nothing tells of such a
move that the command's own next change, or a move after its last call, has covered, nor
of a directory or a file put in the place of a link the command made: the opens go by the
command's own calls, uncounted.
**Faults on mappings** (`DESIGN_REVIEW.md` §3.98 "Phase 4 step 2"): where the kernel can attach
programs to functions (BPF trampolines) and its BTF has what they read (`capture.json`'s
`faults` says whether, and why not; the capture goes on without them), an `fentry` and an
`fexit` of `handle_mm_fault` record each page fault of the command's processes that an
exception raised (a load or a store, or a call's copy of a mapped buffer; not the pinning of
an `O_DIRECT` buffer) on a mapping of a file that is not code: the file offset from the
mapping's own, whether it read the disk, whether it was a store, and how long it took, a
fault the kernel retries summed with its retry. The converter names each fault's file from
the mapping its address is in (the `mmap`s, `munmap`s, and `mremap`s before it; a fault on a
mapping the trace never showed, the program's own text and data mapped at its `exec`, is
counted, `faults_unresolved`) and writes a thread's faults as runs, `aeiou_fault` above, a run
ending at the thread's next record of another kind, at a fault on another file, of another
kind, or off the stride, or after `--fault-gap` of quiet (the application's think time:
measured from one fault's end to the next's start, so the disk's time is not counted in it).
A page faults at its first touch only, and only where the kernel's fault-around (65,536
bytes by default) does not map the cached pages beside a faulting one: the `fault-around`
check (below) makes a capture where it does not, or says why not. And a fault maps the whole
folio its page is in, up to 2 MiB, as the file happened to be cached (by large writes, or by
readahead on a cold read), which no setting changes: an `aeiou_fault` is where the touches
began, at the granularity the kernel mapped, and the pages each fault mapped are not recorded
(brief item 67). What a fault shows is the kernel's view of the application's touches; the
readahead it starts is the kernel's own I/O and is not in the trace.
**libaio's completions** (`DESIGN_REVIEW.md` §3.98 "Phase 4 step 3"): where the kernel's BTF
has `aio_prep_rw` and `aio_complete` (every request's completion as it is posted) or
`aio_complete_rw` (reads' and writes' alone), and the kernel can attach to them
(`capture.json`'s `aio` says which, or why not; the capture goes on without them), an `fentry`
of `aio_prep_rw` (and of `aio_fsync`, where the BTF has it) records each request of the
command's threads as `io_submit` prepares it, in its array's order, and one of the completion's
function records that request's completion, whoever posts it (an interrupt, a worker), paired
by the kernel's own request, never printed (the application's `struct iocb` is copied by the
kernel, and its address may be reused at once). A poll request is not traced. They are
written as the `aeiou_aio_issue` and `aeiou_aio_complete` records above.
**POSIX AIO** (`DESIGN_REVIEW.md` §3.98 "Phase 4 step 4"): as root alone (the kernel attaches
a uprobe only for `CAP_SYS_ADMIN`; under file capabilities `capture.json`'s `posix_aio` says so
and the trace's POSIX AIO is strace's, brief item 68), where the C library the tool runs on
(the system's `libc.so.6`, and `librt.so.1` beside it before glibc 2.34) exports them, a uprobe
and a uretprobe of `aio_read`, `aio_write`, `aio_fsync`, `lio_listio`, `aio_return`,
`aio_suspend`, and `aio_cancel` record each call of the command's threads with the `struct
aiocb`s it names (`capture.json`'s `posix_aio` says which libraries, or why not; the source
line names them). glibc serves a request on a helper thread of its own, by an ordinary
`pread64`, `pwrite64`, `fsync`, or `fdatasync`; the converter matches that call to the request
by descriptor, buffer, length, and offset, and writes the records above. `aio_error`, which
applications poll in a loop, is not traced. A program linked statically, or on another C library
(musl's, a container's), is not traced: its helpers' calls are its own, as under strace, and
`conversion.posix_aio_libraries_not_traced` names the C libraries the command mapped that the
probes were not on.
The probes are attached and every capability given up for good before the command is
started; the command runs as the invoking user, in the environment the tool was started with
(a binary with capabilities is secure-exec, and the variables glibc strips from it,
`LD_PRELOAD`, `LD_LIBRARY_PATH`, `TMPDIR`, are passed on as they were). The tool waits for
every process of the tree, as `strace -f` does, and exits with the command's status. Under
either source a program outside the command's tree (a daemon, a cron job, an agent) is never
traced, whatever it touches; and a program that does the job's own I/O but was started apart
(a server, work handed to `systemd-run` or `docker exec`) is not traced either, so start it
under the capture.

**Lost events are loud.** One lost `openat` leaves every later call on its descriptor without
a path, so any loss, however small, ends the capture with a box on standard error: how many
events, on which CPUs, in which windows, and what to do: a `--buffer` computed from the
reader's busiest second, `-o` on faster local storage when the reader's write rate was the
limit, or `--source strace`, which loses nothing and slows the application. A child the
probes' table of 65,536 live processes could not hold is not traced, and is counted and boxed
the same way (`untraced_processes`; only `--source strace` helps), and so is an array longer
than the probes copy (since 2026-12-29 the first 7,920 requests of an `io_submit`, 1,000 events
of an `io_getevents`, every segment of a vectored call, and 32 entries of a `lio_listio` or
`aio_suspend`; before, 32 of each) and a vectored libaio request. A full disk under the
records loses those it has no room for, said when it happens; the command runs on, its status
kept, and what was written is converted (since 2026-12-29). `capture.json`
says `complete: false`, and `trace.txt` has a line at each window, `--- aeiou: N event(s) lost
on cpu C from T to T: the ring buffer was full ---`. The readers still read the trace and
count those lines (`events_lost` in the notes of `metrics`, `export`, and `digest`, with
`trace_incomplete` saying what it means), a descriptor whose open fell in a window is printed
without a path, never guessed, and `compare` says first that a side is incomplete. Not
implemented yet: the `sudo -n` helper for hosts where file capabilities cannot be granted
(phase 3b of brief item 54), and the request heads by uprobe (phase 4, after `io_uring`,
mapping faults, and libaio's completions, built 2026-11-04, and POSIX AIO, built 2026-11-05);
a `trace` node that replays faults as touches through a mapping (brief item 65).

**Object requests.** With an `--endpoint`, the command also runs with the capture's library
preloaded (`--requests shim`, the default then; `--requests none` leaves it out), put in the
command's environment alone (by strace's `-E`, or by the tool under eBPF), before any
`LD_PRELOAD` of the user's:
`libaeiou_capture.so`, which records the head of each HTTP request the application's object
client sends and of each response it gets, where it can see them in plaintext, through a
shared libssl (`SSL_write`, `SSL_read`, their `_ex` forms, and `SSL_free`, a connection's end) or libc's calls on a socket a
`connect` made, or on a duplicate of one (`dup`, `dup2`, `dup3`, `fcntl`; since 2026-12-29) (`send`, `write`, `recv`, `read`, their vector and fortified forms). It only
observes: every call passes on unchanged, and a request is recorded once the kernel has taken
it, not at each refused try (since 2026-12-29). It records into a log in the capture directory
(`requests.bin`, sized by `--requests-buffer`, its blocks reserved before the command starts, so
a disk that fills never reaches the application through it) that each process maps once, so a
request costs no system call the trace would show; what the trace shows of it is each
process's start: `openat`, `fstat`, `mmap`, and `close` of `requests.bin` (named to it by
`AEIOU_CAPTURE_LOG`), and the dynamic loader's open of the library, outside every `--root`, so
no reader counts them. Three limits of the application's own can turn that against it: the log
is that much more of each process's address space, so under a `ulimit -v` its own allocations may
fail, and a `mlockall` locks it too, and fails past `ulimit -l` (a smaller `--requests-buffer`
helps both); and a thread under a seccomp filter that ends it at any call not on its list must have
`gettid` and `getpid` there, which the library asks at a thread's first request and a socket's
close. `--requests none` leaves the library out. A head keeps its request line, with a presigned URL's signature,
credential, and token redacted, as in a redirect's `Location`, and only the headers that
describe the request, each by its whole name (`Host`, `Range`, `Content-Length`,
`Content-Range`, `Content-Type`, `ETag`, the conditionals, and of the `x-amz-` ones the copy's
source, the decoded length, the date, the store's request ids, the version, and a few more):
never `Authorization`, a session token, an encryption key, a cookie, user metadata, or a header
the library does not know. After the command, the tool pairs each
response with its request, in order on each connection as HTTP/1.1 answers them (an
informational response, the `100 Continue` a PUT sent with `Expect: 100-continue` waits for,
passed over for the answer after it; a request a connection ended without answering keeps no
answer, and none sent later on the same descriptor is given to it, since 2026-12-29; an object
whose own bytes look like a request or an answer is neither, `requests.heads_in_bodies`, since
2026-12-30), and writes `requests.jsonl` (FILES). It cannot see TLS inside the program (python-build-standalone's
Python, the AWS CRT's s2n, rustls, the JVM), Go's clients (no libc), HTTP/2, or a static or
setuid binary: every process the trace saw begin that the library did not is named
(`requests.processes.not_reached`, each with whether it, its threads, and its children opened a connection,
`connected`, null where the trace cannot tell; a warning but for one that opened none, and, where that is not known, for `ldconfig`). Nor, in a process it reaches, a request on a
socket connected before an `exec` or received from another process (`SCM_RIGHTS`), or connected
by no `connect` of libc's, nor any of a thread once it has left an SSL call by `siglongjmp` (a
timeout by signal), nor one sent or answered through OpenSSL's BIO functions, stdio, `sendmmsg`,
or `io_uring`. A head is seen where one call carries its first line whole, at that call's
beginning or where a message of a stated length ended (pipelined requests in one write, since
2026-12-30), and the answer to a request sent with `Expect` in pieces (since
2027-01-01, the line of a `100 Continue` and the blank line after it both whole or both in pieces; botocore reads it a byte at a time, the answer to an empty `put_object` or to a
refused one); any other in smaller pieces is not, and is counted by the bytes that went
(`requests.answers_not_seen`, its request kept as unanswered, and `requests_not_seen`; a
warning), the answers after it still their own requests'. A connection that carried data in TLS of the program's own, or HTTP/2, is
counted beside those seen (`requests.connections_not_seen`, since 2027-01-01), by the server its handshake names, else
its address. One to the store leaves the requests incomplete, with a warning. The store is the servers the `--endpoint`s name,
by name, by the addresses the name had (`addresses`, recorded with the anchors), and by any other name a request seen asked for at one of these (and
every name of Amazon S3's, where an endpoint is Amazon's); only where there is no endpoint, or one is `s3://BUCKET`, which names no host, is it
any server that was sent a request the library saw. One to another
server (a logging service) is noted, and so is a process that connected and showed no head; a connection opened and
never used is not counted. A proxy that runs inside the capture is counted for the requests it passes on. A log that fills drops what does not fit and counts it (a warning; capture again with a
larger `--requests-buffer`). Requests lost to it, or not seen as above, leave
`requests.complete` false with `requests.incomplete_because` saying why (since 2026-12-30), and
so says the first line of `requests.jsonl`; `complete` is the trace's alone. `metrics` and
`digest` repeat it as a warning and in their documents (`notes.capture_incomplete`), `export` in
its header, and `compare` of either side. The processes not reached leave `complete` as it is (any small static tool is one),
and these three repeat that warning too, in `notes.processes_not_reached` and as the first line of `requests.jsonl` has it. Not implemented yet: joining the requests to the system calls
under them, and replaying them as an object namespace (brief items 49 and 61).

**Anchors.** For each `--endpoint` given as an `http://` or `https://` URL, the tool sends an
unsigned `HEAD` of `aeiou-anchor-ID-start` under the URL's path just before the command starts
and of `aeiou-anchor-ID-end` after it ends (*ID* the `--capture-id`, else the host and the
tool's pid), and records when each was sent and answered (`anchors`): the store refuses them
(a 403 in MinIO's audit log, or the S3 access log) and logs them with its own times, which
aligns the store's log with the capture's clock. An `s3://BUCKET` URL names no host and sends
none (`not_sent`, and why).

**The checks** are the first step of every capture: when one fails, and is not waived by
name with `--accept`, nothing starts and the exit status is 1. Each node checks itself:

- `source`: the source can trace a child here: for strace, `strace -V`, then a trace of `true`
  with the line's filter (`kernel.yama.ptrace_scope` 3 forbids it); for eBPF, root or the file
  capabilities, the kernel's BTF, and the probes loaded and passed by the kernel's verifier.
- `root`: every `--root` is a directory with a mount in `/proc/self/mountinfo`; its file
  system, source (an NFS server and export), and options are recorded.
- `clock`: the kernel says the clock is synchronized (`adjtimex`), with its error bounds.
- `output-local`: `-o` is not on a network or FUSE file system (a trace written to shared
  storage is load on it).
- `output-outside-roots`: `-o` is under no `--root` (the trace's writes would be traced).
- `space`: at least 1 GiB is free under `-o`, and the request log's `--requests-buffer` with
  `--requests shim`.
- `alone`: no other capture runs on the host, but captures of the same `--capture-id`
  (every probe and tracer slows every traced call on the host).
- `cold`: with `--cold`, the tool can drop the page cache (root).
- `requests`: with `--requests shim`, the library is found: in a build tree beside the
  binary (`target/release/deps/`, `target/release/`), else in the release's `lib/` beside its
  `bin/`, at a path without a space or a colon, where the dynamic loader ends a name in
  `LD_PRELOAD` (since 2026-12-29). Waived, the capture runs without it and the record says why.
- `fault-around`: under eBPF where faults are traced, the kernel's fault-around maps no page
  beside a faulting one: the check maps a file of its own (unnamed, under `-o`'s nearest
  directory, written a page at a time so its folios are a page and only fault-around decides),
  touches a page and the one beside it, and counts the second's faults (`getrusage`). Where it
  does not fault, root sets
  `/sys/kernel/debug/fault_around_bytes` to one page for the capture, checks again, and puts the
  value back when the command ends (`faults.fault_around` in the record); anyone else is told
  to set it as root beforehand, or to capture as root. Waived, the capture goes on, its faults
  shaped by the host's fault-around, and the record and the trace say so. Passed, it is taken
  again when the command ends (before root puts the value back), since the setting is the
  host's: where another capture as root or an administrator changed it, the capture warns, and
  the record (`faults.first_touch_at_end`, `first_touch_observed` false), `not_seen`, and the
  trace say so. Setting it costs every
  program on the host more faults while it lasts; a capture that cannot put it back says so.

With `--ranks` above 1, rank 0 compares the nodes as well and prints one table:

- `release`: one `aeiou-trace` version on every node.
- `same-source`: one source and version, and one `--requests`, on every node (one node under a slower source slows a
  synchronized job and distorts every node's trace).
- `mounts`: every `--root` mounted alike on every node, file system, source, and options, a
  client's own address (`clientaddr`) aside: a node mounted with another `vers`, `rsize`, or
  `nconnect` is the classic bad node.
- `clock-offset`: every node's clock within 10 ms of rank 0's beyond what the measurement can
  tell (each rank's offset is measured over its coordinator connection, eight round trips,
  the shortest kept; the bound is half of it).

A check failing on any node starts no node: every rank prints the table naming the node and
the check, and exits 1. The checks run again at the end: a change of a root's mount or of the
clock's state is printed and recorded (`changes_at_end`).

**Several nodes.** With password-less ssh, **aeiou-launch**(1) starts one capture per host and
puts `--ranks`, `--rank`, and `--coordinator` after `capture`: `aeiou-launch HOSTS --
aeiou-trace capture --source strace -o /local/cap-%h --root /mnt/data -- COMMAND`. Inside an
application's own launcher (`mpirun`, `srun`), the capture goes in its line and the three flags
come from its environment. Rank 0 runs the runner's coordinator in-process (no MPI); every node
connects, sends its checks, has its clock measured, and waits; rank 0 judges, and either stops
every node or releases them; each node then makes its directory (and drops its cache with
`--cold`), and every command starts at one barrier, after every node is ready. At the end each
node sends rank 0 a summary, rank 0 measures the clocks again and writes `capture-set.json` in
its directory; the traces stay on each node's disk. A node whose command has ended waits for the
others', and says so after a second; `SIGHUP`, `SIGINT`, or `SIGTERM` ends the wait, its own
capture kept, the set `incomplete` with the reason, and the exit status 1. One capture per node is the rule, since
every probe slows every call on the host; several (one per `mpirun` rank) share a
`--capture-id`, and the record counts them (`captures_on_host`). `--source` is named with
several nodes. Not implemented yet: a capture's command stopping when another node's is
interrupted (each node stops on its own signal, which **aeiou-launch**(1) sends to every rank),
and the comparison of per-node records made afterward for captures taken without a
coordinator.

## OBJECT LOGS

An strace never shows an application's object requests (TLS, or another process), but the
store's own log does, one line per request, and so does the capture's library. `metrics`,
`export`, and `digest` read three such logs in place of an strace, told apart by the first line, and turn each request into the
calls the runner's object engine issues for it (`runner/REFERENCE.md` §16): a GET is an
open, one read (where the response's `Content-Range` says, else at the start of the
`Range` asked for, else from 0), and a
close; a PUT an open that creates, one write, and a close; a HEAD a stat; a DELETE an
unlink; a listing an open of the prefix, a readdir, and a close, once however many pages
it took (the engine's readdir lists every page; a page carrying a `continuation-token` or a
`marker` is counted under `list_pages_folded`), a prefix not ending in `/` listing the
directory it filters (`list_prefix_partial`), and a listing without a delimiter, which S3
answers with every key below the prefix where the engine lists one level, counted under
`list_recursive`; a multipart upload an open
at its start, a write per part (`export` leaves out those the store refused, counted under
`multipart_parts_refused` and warned of), and a close at its completion. An upload with a part
the store copied itself (UploadPartCopy, as `s3.copy` of boto3 sends above 8 MiB) is left out of an `export` whole,
counted under `multipart_copies_left_out` and warned of; `metrics` and `digest` have its open and its close, and no write for such
a part. The header's `"copied"` has each object a copy inside the store made, a small CopyObject's too, and a run
that needs one that is not there, or is shorter than what the trace reads, is refused before it starts: put the object there, under a data set's root
(an output namespace starts empty, and `--clean-namespaces` deletes what is put in one), or leave the calls on it out with `--exclude`.
A delete of one that is not there is answered as any other. A runner of v0.10.9 or before ignores `"copied"`: it refuses such an object as data missing
under `--root`, or stops at the read that comes up short, and names no copy. In a MinIO log the object a copy made is named by the entry's `requestPath`, its `object` being the one read. A lane is a client host,
since the log knows no thread; `--root` is `BUCKET[/PREFIX]`, one, no `s3://` before it, and requests outside it
are counted and left out, as are the requests with no call of the engine behind them
(bucket operations, copies), by name under `notes`. The exported trace file of an object
log is an ordinary trace file: the `trace` node runs it against the declared endpoint.

- **MinIO audit log** (JSON lines with an `api` object: `name`, `bucket`, `object`,
  `statusCode`, `rx`, `tx`, `timeToResponseInNS`; the `Content-Range` response header,
  which places a suffix range (`bytes=-N`, a Parquet footer) and a `partNumber` GET, and
  the `Range` request header in its absence; the `prefix`, `uploadId`, and `partNumber`
  query parameters). Without a `Content-Range`, a suffix range, a part GET, or a request
  for several ranges is read from offset 0 and counted under `ranges_suffix_unknown`,
  `ranges_part_unknown`, or `ranges_multiple`, and a range whose end passes the largest offset
  is as long as what was sent. An entry's `time` is taken as when the
  response completed, the request starting `timeToResponse` earlier (noted as
  `time_is_response_end`; `timeToResponseInNS`, else the Go duration `timeToResponse` of an
  older MinIO, else a duration of 0 counted under `durations_unknown`). A PUT's or a
  part's bytes are its `X-Amz-Decoded-Content-Length` when it has one: the aws-chunked body
  most AWS SDKs send is counted in `rx` with its chunks' framing. A request a replication
  target took from its source (`X-Minio-Source-Replication-Request`) or one with a
  `trigger` other than `incoming` (work MinIO did itself) is exported like any other and
  counted under `requests_replicated` or `requests_internal:<trigger>`. An entry with no `name`
  (a request MinIO refused before it knew which) is counted under
  `requests_not_exported:unnamed`. Enabled as MinIO's
  audit webhook or Kafka target, or its audit event queue, in MinIO's own documentation.
- **Amazon S3 server access log** (space-delimited records: bucket owner, bucket, `[time]`
  to the second, remote IP, requester, request id, `REST.<METHOD>.<RESOURCE>`, key,
  "request URI", status, error, bytes sent, object size, total time in milliseconds, ...).
  The key is the one the request line names, in either host style: the key field is encoded twice for
  most operations and once for others, which Amazon's page of the format does not say (Yelp,
  "S3 server access logs at scale", 2025); where the request line names no such key, or there is none,
  the field is decoded twice, or once for a `BATCH.` or an `S3.` operation.
  It carries no Range, so a GET that sent fewer bytes than the object holds is read from
  offset 0 and counted under `ranges_unknown`; a record with `-` for its request line (work S3
  did itself, as a lifecycle expiry or a checksum job, or a request whose line it did not have)
  is read by its operation and counted under `requests_without_request_line`; its times are to the second. AWS delivers
  these logs best-effort and late; CloudTrail data events are the complete source.
- **The capture's requests** (`requests.jsonl`, written by `capture --requests shim`; FILES).
  Each request is named as the S3 REST API names it from its method, path, query, and headers
  (`GetObject`, `PutObjectPart`, `ListObjectsV2`, ...), its bucket the path's first segment,
  or the host's first label under an `s3.` host or an S3 Express zone's, `s3express-` (virtual-hosted style), the `x-id` some SDKs add
  to the query left aside; a GET is placed by
  the response's `Content-Range`, else the request's `Range`, as MinIO's are; a request never
  answered is left out and counted under `requests_unanswered`; a target that names the store
  itself, as one sent to a proxy does (`http://HOST/bucket/key`), is read without its host; a GET
  or PUT whose body has no stated length in either head (`Transfer-Encoding: chunked`), or whose
  head was cut before it, has 0 bytes and is counted under `sizes_unknown`. A lane is a client thread
  (`pid/tid`, and the process's number in the capture where two processes had the id, as in two
  containers); a request's end is when its response's head arrived, the body's end not seen
  (`end_is_response_head`). A GET's bytes are the length its answer states; where the client closed the connection
  before they had all come (a look at an object's beginning), those it had taken from the connection (the store may have sent some MB more, which the
  socket's buffers held and the close dropped; only where the kernel's count of what left the socket agrees, so a body
  taken by `splice`, `io_uring`, stdio, a system call of the program's own, or a forked child has the whole length; so has
  one on a socket that is not TCP),
  counted under `gets_closed_early` (since 2027-01-01). A connection never closed before its process ended, or
  closed by another call than `close` (`fclose`, `close_range`), does not show it, and its GET has the whole length.

`--root` names a bucket and no store. Where the requests under it went to several hosts (`Host`, without a bucket in front of it
and a default port, all of Amazon S3's one), or a MinIO log has those of several deployments (`deploymentid`), their objects of one name are
read as one: `metrics`, `digest`, and `export` warn, naming them, and count them under `stores_or_their_hosts`; the exported file's header
has them in `"stores"`. Several hosts may be one store's, which the log does not tell.

A limit: a lane has its requests one after another, so those an async client (aiohttp, s3fs, a
tokio client) has in flight at once on one thread, or the threads and processes of one host in a store's log, become one
sequential lane, in `digest` and in a replay, whose concurrency is then not the program's. Those that began before an earlier one of their lane
had ended are counted under `requests_overlapping`, with the most at once under `requests_in_flight_most`, and `digest` and
`export` warn of them. The count is of what the log shows, and may be low: by the capture's requests a request ends
with its response's head; in a MinIO log an overlap of under 0.1 ms is not counted, as the store
stamps an end after the client may have the answer; and an S3 access log, its times whole seconds, is never counted.

A request for a key that is no path below the root (a `..` component, a leading `/`, a NUL) is left out
and counted under `requests_key_not_a_path`; so are the anchors of a capture (a `HEAD` of a key whose last
part is `aeiou-anchor-ID-start` or `-end`, "Anchors" below), under `anchors_left_out`, and the requests
(`GET`, `PUT`, `HEAD`, `DELETE`) on directory markers, the empty objects with keys ending in `/` that pyarrow and
consoles make, under `directory_markers_left_out`: a replay makes none, since its names are paths, and the
header's `"marked"` lists where they were put, which a run need not find there. `metrics` and `digest`, which replay nothing, count them
as the requests they are. An object of such a
key that the log shows with bytes is kept, named without the `/`, and counted under `keys_end_in_slash`. `export` warns of both.

A log is read in the order of its lines, which the trace file keeps: a record whose own
time (MinIO's `time`, S3's `[time]`) is earlier than one before it is counted under
`records_out_of_order`, the largest step back under `records_out_of_order_max_back_us`,
and a GET listed before the PUT it read replays as `ENOENT`. Sort such a log by its time
first. The time fields do not sort as text (MinIO drops a fraction's trailing zeros, S3
writes `dd/Mon/yyyy`); with `jq` and GNU `sort`:

    jq -rc '"\(.time | sub("Z$"; "") | if test("\\.") then . else . + "." end
        | (. + "000000000") | .[0:29])\t\(tojson)"' audit.log |
      LC_ALL=C sort -s -t"$(printf '\t')" -k1,1 | cut -f2- > sorted.log
    LC_ALL=C sort -s -t' ' -k3.9,3.12n -k3.5,3.7M -k3.2,3.3n -k3.14,3.21 access.log > sorted.log

Not read yet: Ceph RGW's ops log, a lab proxy's log (`PROJECT_BRIEF.md` item 49).

## CAPTURE DIRECTORIES

`metrics`, `export`, and `digest` take a capture directory (`capture -o DIR`) in place of a
file: its `trace.txt` when every `--root` is a directory (an absolute path, one beginning with
`.`, or one that exists), its `requests.jsonl` when every `--root` names a bucket; roots of
both kinds at once are a usage error, and a directory without `capture.json` is refused. The
command's working directory in the record (`command.cwd`) is the default `--cwd`; `command.pwd` is its name by a symbolic link, where the
shell had reached it by one.

When the record's command is `aeiou run` (`command.argv`), `digest` sets aside the runner's own
lanes before the analysis: a lane with a call on a `.aeiou` name, by path or through an open,
whichever lane made it, and whatever else it calls (no workload's name is one, and a run issues
every op on threads that do nothing else, so the rest of that lane is the runner's: a namespace's
root made, listed, and flushed, a dataset's file looked at for its `st_blksize` or its pages in
the cache), or a lane whose every call is on the root; the note `runner_lanes` says how
many, and `metrics` counts their calls. A capture of anything else, `aeiou` doing something else among
them, keeps every lane; a capture of `--argv none`, which keeps the program's name alone, is not known to be one.

A capture set's directory, rank 0's capture with its `capture-set.json` (several nodes, or one
capture a rank inside a launcher's line), is read as one capture: every node's `trace.txt`,
where the set recorded it or, collected from the nodes, beside rank 0's directory under its
own name, each checked to be the trace the set recorded. A set whose coordinator failed, a node
lost during the capture, records no node: rank 0's capture is read, and those beside its
directory whose own records say they are of the same capture, with a warning that names the ranks missing. The nodes' lines merge by time on
rank 0's clock, each node's stamps less the offset rank 0 measured at the start, each node's
own lines in their order; a node's pids, a clone's result among them, become `rank ×
10,000,000 + pid`, so a lane's pid names its node; and each node's first process is an
instance unless `--instance-root` names others. The documents carry `capture_set`: each node,
its offset and bound at the start and at the end (a difference is the drift its later calls
were not corrected for), and where its pids begin; the digest's `trace_sha256` is the set's,
of each node's trace and offset. A set's requests are not read as one: read a node's
`requests.jsonl` from its own directory.

## OPTIONS

### aeiou-trace metrics

- *TRACE*

  The strace output file, an exported trace file, an object-store request log (OBJECT
  LOGS), a capture directory (CAPTURE DIRECTORIES), or `-` for stdin.
- **--root** *DIR*

  Count only calls on paths under *DIR*. Repeatable. Required for an strace, not for an
  exported trace file, which carries its root: one that is not it is refused. A root no path
  of an strace is under is warned of (and noted, `roots_with_no_path`). A root reached through a
  symbolic link has two names in a trace, a descriptor's resolved and a call's as the application
  wrote it: given a capture (its directory, or the trace in it), either name counts both,
  whatever name the application made of it (relative, or with `..`), by the names `--root` and
  the working directory had when it was captured (`capture.json`'s `roots` and `command.pwd`;
  a set's node by its own), in `export` and `digest` too. Without that record only the name
  given counts, and the opens a link led out of the roots or into one are warned of (and noted,
  `opens_linked_out_of_root`, `opens_linked_into_root`), as are those a link inside a root led
  elsewhere in it (`opens_linked_within_root`); where a file was written through such a link
  (`opens_linked_to_write`), `digest` calls no save `kept`. A root whose every open led out of it is
  refused. A working directory entered by a link's name (`cd /data/x`) has its own from the first
  call after that shows it: every one with `-y` that names a file by `AT_FDCWD`, as each program's
  start does, or, without `-y`, a `getcwd`; relative names are then that directory's. What
  calls made, renamed, or removed by a relative name before that, or by the link's whole name
  (`mkdir /data/x/out`), is left out, or counted under the link's name, and warned of with the first
  such name (and noted, `names_through_a_link`). Where a rename or a removal of these was of a name
  outside the root, and so is left out (`renames_and_removals_through_a_link`), an export lists all
  that the trace made as `in_doubt`, so `--clean-namespaces` removes none of it, for a person's file
  may have been taken; where its name is under the root too (`latest/stale`;
  `renames_and_removals_by_a_link_s_name`), only what the trace made at that file's own name or
  below it. A link that only a rename or a removal names, each other call going by the directory's
  own name, no trace shows and no warning tells of. **Then `--clean-namespaces` can remove a file of yours that the
  program had renamed or removed by the link and made again: use it on a copy.** A directory
  entered by a name that leads to the root, and led out of it, is warned of too
  (`directories_linked_out_of_root`).
- **--exclude** *GLOB*

  Leave out paths whose part below the root matches *GLOB*, whatever the trace is: an
  strace, an exported trace file, or an object log (its keys below the prefix). Repeatable;
  `*` crosses `/`.
- **--cwd** *DIR*

  Resolve relative paths against *DIR* when the trace does not say (no `-y`).
- **--metrics-block** *BYTES*

  The block metrics too, reuse and popularity in blocks of *BYTES*, as captures taken
  before 2026-10-22 have them; the extent metrics, over byte ranges, are always there.
- **--instance-root** *PID*

  The process tree under *PID* is one instance; what is under none is left out.
  Repeatable; needs `clone` in the trace. Default: the whole trace is one instance. An
  strace's alone: refused for an exported file or an object log.
- **--chain-gap-us** *US*

  Report depth: consecutive `io_submit` rounds of a thread form a chain until more than
  *US* microseconds pass between a round's end and the next submit. There is no default,
  because the think time that separates one search from the next is a property of the
  application; without the flag no depth is reported. An strace's alone, as `--instance-root`.
- **-o**, **--out** *FILE*

  Write the JSON document to *FILE* instead of stdout.

### aeiou-trace export

- *TRACE*

  The strace output file, an object-store request log (OBJECT LOGS), a capture directory
  (CAPTURE DIRECTORIES), or `-` for stdin.
- **--root** *DIR*

  Required. Export only calls on paths under *DIR*, written relative to it.
- **--exclude** *GLOB*

  As for `metrics`.
- **--cwd** *DIR*

  As for `metrics`.
- **-o**, **--out** *FILE*

  Required. The trace file to write; its sha256 is printed.

### aeiou-trace compare

- *A*

  The application's document: a digest (`aeiou_digest: 2`), or a metrics document
  (`aeiou_metrics: 2`, or 1 from before 2026-10-22: numbers only).
- *B*

  The document *A* is compared with, the abstract's: the digest of its `aeiou dry-run
  --emit-trace`, or its `aeiou dry-run --metrics-json`.
- **--template-a** *NAME*

  Use this actor template's metrics of *A* instead of its total.
- **--template-b** *NAME*

  Use this actor template's metrics of *B* instead of its total.
- **--max-distance** *X*

  Exit 1 if any distance exceeds *X*. One number for every row.
- **--judge**

  Judge each row against the tolerance of its class and exit 1 if any is outside. The
  comparison exits 0 only when at least one row was judged and none is outside.
- **--tolerances** *FILE*

  A tolerance file (`aeiou_tolerances: 1`): `tolerances` replaces the class values;
  `unseen` lists rows the trace cannot show, with the reason (not judged); `outside` records
  rows known to be outside, with the reason (judged, still outside, the reason printed). An
  entry that matches no row, or that records as outside a row that is within, is reported.
  Implies `--judge`.
- **--self** *FILE*

  A metrics document (or digest) of *B*'s abstract at the same parameters and `--replicas` and
  another seed. Repeatable; a row's tolerance is raised by its largest distance between *B*
  and these. The abstract's hash, `--replicas`, block, and source are checked; the parameters
  cannot be. A digest of an emitted file names its dry run, so its numbers are checked as a
  dry run's. Implies `--judge`.
- **--only** *PREFIX*

  Only the rows whose metric name starts with *PREFIX*. Repeatable. One that starts none is
  an error that lists the names.
- **--pair** *A*`=`*B*

  Pair *A*'s template *A* with *B*'s template *B*, written as the digests write them
  (`train/{a:05}.npz`), when neither their text nor their shape pairs them. Repeatable, a
  template in one pair only; two digests only. An `=` in a template's own text
  (`year=2020/{a:05}.npz`) is part of it.
- **--json**

  Print the comparison as one JSON document (`aeiou_compare: 1`): `a` and `b` (path and
  description), `structure` (`pairs` with their `aspects`, `unpaired_a`, `unpaired_b`,
  `set_aside`, `lanes`, `differences`; null unless both are digests), `rows` (`metric`, `a`,
  `b`, `distance`, and under `--judge` `allowed`, `verdict`, `note`), `selfs`, `notes`, and
  `verdict` (`same` or `different`; under `--judge` `accepted`, `not accepted`, or `nothing
  judged`). The exit status is the text's.

### aeiou-trace digest

- *TRACE*

  The strace output file, an exported trace file, an object-store request log (see
  OBJECT LOGS), or a capture directory (CAPTURE DIRECTORIES). A file, never stdin (`-` is
  refused): the comparison after the fit and a re-run with answers read it again. Its SHA-256 is recorded in the document and in the
  answers file.
- **--root** *DIR*

  Digest only calls on paths under *DIR*, written relative to it. Required for an strace;
  an exported trace file carries its root, and a `--root` that is not it is refused. For an
  object log, `BUCKET[/PREFIX]`.
- **--exclude** *GLOB*

  Leave out paths whose part below the root matches *GLOB*. Repeatable; `*` crosses `/`.
- **--cwd** *DIR*

  Resolve relative paths against *DIR* when the trace does not say (no `-y`).
- **--epochs** *N*

  Project the open questions over *N* passes over the set (default 1): a draw with
  replacement never reads a share e^-N of the set, a permutation pass reads all of it; the
  open list is ranked by that divergence. At least 1.
- **--candidates** *N*

  The files the application could have chosen among, the corpus. Default: the distinct
  paths the trace touched. With no repeat in the trace, a corpus of fewer than
  *k*(*k*-1)/(2 ln 20) files, *k* the touches, refutes a draw with replacement (no repeat
  would have had under 5 % probability); a larger one leaves the verdict undecided and the
  digest counts the touches that would decide it. Fewer than the paths seen is noted and
  the seen count used. At least 1.
- **--paths**

  Include every raw path under each template, and the trace's own path as it was given.
  Without it the document carries templates, counts, the root, and the trace's file name,
  which is what leaves the trace's owner. A template keeps the letters of its names, all but
  the digits and the hex keys: a name that says something by itself (`patients/alice.dcm`)
  is in the document, so read the templates first and leave such paths out with `--exclude`.
- **--metrics-block** *BYTES*

  The block metrics too in the `metrics` section, as `metrics --metrics-block` computes
  them. At least 1.
- **--instance-root** *PID*

  The `metrics` section's instances, as `metrics --instance-root` makes them. Repeatable.
  An strace's alone: for an exported trace file or an object log, which carry no process
  tree, it is a usage error.
- **--chain-gap-us** *US*

  The `metrics` section's depth, as `metrics --chain-gap-us` reports it. An strace's
  alone: an exported trace file or an object log does not show where a round of
  `io_submit` ends, and it is a usage error there.
- **--text**

  Print the text report instead of the JSON document.
- **-o**, **--out** *FILE*

  Write the JSON document to *FILE* and print the text report.
- **--answers** *FILE*

  The answers file (`aeiou_answers: 1`). When it exists it is replayed and nothing is asked:
  its facts and answers are checked against the trace and recorded, with the file's `by`
  and `at` as their provenance, and a file answered on another trace is applied and noted.
  When it does not exist and there is a terminal, the questions are asked and the answers
  written there; without a terminal that is an error. Without this option an interactive
  run with `-o` writes the answers beside the document, `NAME.answers.json` for
  `NAME.digest.json` (else `FILE.answers.json`), and prints the command line that replays
  them; without `-o` they live in the document only.
- **--no-questions**

  Ask nothing even on a terminal: every undecided verdict stays open.
- **--answered-by** *NAME*

  Record *NAME* as the one who answered. Default: `user@host`. Refused where nothing
  is asked or answered.
- **--applications** *DIR*

  The application records, `applications/` (see FILES). Default: the records built into the
  tool, the checkout's `applications/` it was built from.
- **--application** *NAME*[@*VERSION*]

  State the traced application instead of being asked, by the name of its record directory
  (`pytorch-dcp@2.14.1`). Without a terminal, the record's options take their defaults and
  its assertions apply with the record as their provenance; on a terminal, the identification
  is skipped and the options are still asked. A name no record has is a usage error.

### aeiou-trace capture

- *COMMAND*

  After `--`: the command and its arguments, started under the trace as the invoking user.
  Not with `--check`.
- **--source** *SOURCE*

  What traces the system calls: `strace` (any user, slower, loses nothing), `ebpf` (root or
  the file capabilities `cap_bpf,cap_perfmon`; can lose events when its `--buffer` fills; The
  eBPF source, above), or `auto`, eBPF where this binary can load its probes and strace
  elsewhere; for one host only, so with `--ranks` above 1 the source is named. Default `auto`.
- **--root** *DIR*

  A directory the application's data is under. Repeatable. Its mount is recorded and, with
  several nodes, compared. At least one `--root` or `--endpoint`.
- **--endpoint** *URL*

  An object store the application talks to, as a URL (`s3://BUCKET/PREFIX`,
  `http://HOST:PORT[/BUCKET]`, `https://...`). Repeatable. Recorded with its scheme; an
  `http://` or `https://` one is sent the anchors; any makes `--requests shim` the default.
- **--requests** *MODE*

  `shim`: preload the capture's library into the command, recording the heads of its HTTP
  requests and responses into `requests.jsonl` (Object requests, above). `none`: no library.
  Default `shim` with an `--endpoint`, else `none`.
- **--requests-buffer** *SIZE*

  The size of the library's log, in bytes or with `KiB`, `MiB`, or `GiB` (at least 4160
  bytes), all of it reserved on the disk before the command starts and cut to what was
  recorded after it; nothing starts when it cannot be. A request and its response take about
  half a KiB. Default `256MiB`, about half a million requests. Refused where no library
  is preloaded.
- **--buffer** *SIZE*

  The eBPF source's ring buffer, a power of two from `64KiB` to `2GiB`, in bytes or with
  `KiB`, `MiB`, or `GiB`. A full buffer loses events, and the capture says so and suggests a
  larger one. Default `256MiB`, about two seconds of one thread's cached calls; not with
  `--source strace`.
- **--fault-gap** *DURATION*

  The eBPF source's runs of faults: a thread's faults on a file, one after another at one
  stride, are one `aeiou_fault` record until one starts more than *DURATION* after the last
  ended, with its unit (`ns`, `us`, `ms`, `s`; `0` for none), so a pause in the application
  ends a run and two bursts that happen to be contiguous stay two. Recorded in the header of
  `syscalls.bin` and in `capture.json` (`faults.gap_ns`). Default `1ms`; not with
  `--source strace`.
- **--argv** *MODE*

  What `capture.json` keeps of the command line (`command.argv`, and the command in
  `source.line`): `recorded`, every argument, with the value of an option or a variable named
  as a secret and a URL's password replaced by `<redacted>` (No secret in a capture, above);
  `none`, the program's name alone, for a command that takes a secret by position. Default
  `recorded`.
- **--convert** *DIR*

  Write `DIR/trace.txt` again from `DIR/syscalls.bin` with this binary's converter, and
  `DIR/requests.jsonl` from `DIR/requests.bin` (since 2026-12-30), each where the capture has
  the records, and update `DIR/capture.json` (`trace`, `conversion`, `requests`,
  `converted_again`); starts nothing and takes no other option. A converter's fix reaches a
  capture without asking its owner for another, and a capture that was killed, or found its disk
  full at its end, is read as far as it had recorded. One still running is refused.
- **--cold**

  `sync`, then `3` into `/proc/sys/vm/drop_caches` before the command starts (root only; the
  `cold` check fails otherwise). The record says `dropped`, with the drop's sizes, or `not
  dropped`.
- **--accept** *CHECK*

  Start although *CHECK* failed. Repeatable, one check by name each; printed and recorded
  (`waivers`). A name that is no check is a usage error.
- **--check**

  Run the checks, on every node and across them with `--ranks`, and start nothing: `-o` is
  checked and not made. Exit status 0 when every check passed or was waived. Never required:
  every capture runs the checks first anyway.
- **--capture-id** *ID*

  The capture this node joins, the same on every node; recorded, compared at the
  coordinator (a node of another capture is refused), and what lets several captures share a
  host (`alone`). Default `$SLURM_JOB_ID` when set.
- **--ranks** *N*

  Number of nodes of the capture. With more than 1, `--rank`, `--coordinator`, and
  `--source` too; **aeiou-launch**(1) appends the first three.
- **--rank** *R*

  This node's index, 0 to *N*-1. Rank 0 runs the coordinator, compares the nodes, and writes
  `capture-set.json`.
- **--coordinator** *HOST:PORT*

  With `--ranks` above 1, the coordinator's address: rank 0 listens on it, every rank
  connects to it. Where a name given is a loopback address on rank 0's host, rank 0 listens on every address
  of its host, with no authentication, and says so (**aeiou**(1), `--coordinator`).
  Refused with no `--ranks`.
- **-o**, **--out** *DIR*

  The capture directory: new or empty (a directory with anything in it is refused, and of
  captures started together with one `-o` one takes it and the others start nothing), on a
  node-local disk, outside every `--root`. `%h` expands to the host name, `%p` to the tool's
  pid, `%%` to `%`, so one line serves every node.

### Common

- **-h**, **--help**

  Print the help of the command or subcommand.
- **-V**, **--version**

  Print the version.

## ENVIRONMENT

- **AEIOU_TRACE**

  Read by the Python package's tests, which run the binary for every digest document: the
  path of **aeiou-trace**. Default: the one beside `AEIOU_RUNNER`, else the one on
  the `PATH`, else the checkout's release build.

## FILES

- `*.metrics.json`

  A metrics document, `aeiou_metrics: 2` (or 1, a capture's from before 2026-10-22), from this tool or from `aeiou dry-run
  --metrics-json`. The histograms are in full, per actor template and in total.
- `*.digest.json`

  A digest document, `aeiou_digest: 2`: `trace` and `trace_sha256`, `templates`, `lanes`
  with their `phases`, `sites` with their kind's verdicts, their `facts` (`name`, `ask`, and,
  where the trace bounds it, `least` and `why`), and a `projection` (the facts the site was
  judged at, and which of them were asserted), `open`, the ranked questions, `asserted`, every fact and answer recorded with
  `site`, `template`, `by`, `at`, and its `note`, and `rejected`, every answer the trace
  contradicted, with `why`. Times are nanoseconds from the first exported call; histograms
  are the metrics' quarter-octave buckets. `metrics` is the metrics document of the same
  calls (`aeiou_metrics: 2`; its `notes` count, as `lines_not_counted`, the lines of an
  exported file the runner would refuse, such as an op on an open no line made, which the
  structure notes and the numbers leave out).
- `applications/`

  The application records (`applications/README.md`): one directory per application,
  `application.toml` with its kind (`library`, `service`, `managed`, `program`), path
  signatures, catalog mechanisms, and how its versions are named when not as dotted
  numbers, and
  `<version>.toml` per version range read, with the options that change its storage
  workload, the blind spots, and the assertions it makes, each with its source and
  confidence. Built into the binary from the checkout it was built from; `--applications DIR`
  reads another tree, which is how a record is tried before it is committed.
- `*.answers.json`

  An answers file, `aeiou_answers: 1`: `trace`, `trace_sha256`, `by`, `at`, `application`
  (what the owner said the application is, its record, options, and blind spots), and `answers`,
  a list of facts (`{"template", "fact", "value", "note"}`, the fact one of the site's kind's:
  `candidates`, `passes`, `keys`, `requests`, `size`, `keep`, `writers`, `values:<field>`) and
  answers (`{"template", "question", "answer", "note"}`, the question one of `selection`,
  `size`, `order`, `origin`, `reuse`, `skew`, `memory`, `dependency`, `label`, the answer one
  of its candidates or `unknown`), either with `phase` (`write` or `read`) when its template is
  two sites, and with `kind` (`set` or `within`) when one phase holds a set and a `within` site over
several files that both have it; without a phase it answers every site of the template that has the fact or question,
and without a kind the set, not the `within` site beside it. An open item and an `asserted` entry carry `kind` in the same case. Written by an interactive
  `digest`, replayed by `--answers`; a hand-off, not a thing to edit.
- `*.tolerances.json`

  A tolerance file, `aeiou_tolerances: 1`, kept beside a capture kit's trace document.
- `DIR/capture.json`

  A capture's record, `aeiou_capture: 1`: `tool` and its version; `host` (name, kernel,
  distribution, CPUs, memory); `source` (`name`, `version`, `why` it was chosen, and the exact
  `line` run, its command as `command.argv` keeps it, and under eBPF the `privilege` it loaded with); `command` (`argv`, its secrets redacted, `redacted`, their indices, `argv_kept`, `recorded` or `none`, `cwd`, `uid`, `gid`, `as_root`); `environment`, a fixed list
  only (`SLURM_JOB_ID`, `SLURM_NODEID`, `SLURM_PROCID`, `RANK`, `LOCAL_RANK`, `WORLD_SIZE`,
  `MASTER_ADDR`); `inherited_descriptors`, the descriptors the command inherited, which no open
  in the trace made; `capture_id`, `rank`, `ranks`, `coordinator`, `captures_on_host`;
  `barrier` (`arrived`, `released`), `start` and `end` (`realtime`, Unix seconds, and
  `realtime_minus_monotonic`, which tells a step of the wall clock); `exit` (`status`, or the
  `signal` that ended the command), `interrupted` (the signal the tool passed on, or null);
  `roots` (each `--root`'s mount: `mount_point`, `fs_type`, `source`, `server` and `export` for
  NFS, `options`, `super_options`); `endpoints` (`url`, `scheme`); `cache` (`dropped` or `not
  dropped`) and `cache_drop`; `losses` (`events`, 0 under strace, which slows the application instead; under eBPF
  `per_cpu`, `windows`, each `cpu`, `events`, `first_ns` and `last_ns` on the monotonic clock,
  `buffer`, `suggested_buffer` when any was lost, and `untraced_processes`, children the full
  tree could not hold, `untraced_rings`, `untraced_aio`, `calls_32_bit` (calls of 32-bit programs, not traced), `skipped` (the times the kernel did not run a
  probe since it was running on that CPU already, by its name; since 2026-12-29), and `unidentified`, records of threads whose ids could
  not be read, and `not_written`, records the reader had no room for, with `not_written_why`);
  `complete`, false when any event was lost, any process untraced
  or, under eBPF, still running at the capture's end, any
  path or element of a call's array not copied, or any request left out, and under strace when it wrote
  anything to its own standard error (all it says of a trace it could not write) or its trace
  does not end with the last process's end, `incomplete_because` saying which;
  while the capture runs, and when it was killed, the record has `in_progress` (`pid`,
  `started_ticks`, `host`, `began`), `complete` false, and what was known at the start alone
  (since 2026-12-29), and the readers of its `trace.txt` warn of it as of any incomplete capture;
  under eBPF `processes_traced_at_end`, the processes still in the tree when the command has
  ended (0: every one has left it); `paths_not_copied`, those the probe could not read though the kernel did (since 2026-12-29 they
  make the capture incomplete); under eBPF `reader` (`records`, `bytes`, `seconds`,
  `peak_records_per_s`, `peak_bytes_per_s`, `file`) and `conversion` (`records`, `calls`,
  `exits_without_entry`, `entries_without_exit`, `descriptors_unresolved`,
  `files_unnamed`, `calls_unnamed`, and `maps_unnamed` (calls that moved data on descriptors the trace saw no open of, received over a
  socket: those only a file takes, which make the capture incomplete, and reads and writes a pipe takes too, which
  `metrics` and `digest` note as `calls_on_unnamed_descriptors`, `metrics` in a line on stderr too, and maps, shared memory most often, counted here alone), `uring_completions_lost`, `uring_skipped` (reads and writes of files that asked for no completion and posted none, which make the capture incomplete), `uring_skipped_bytes` (what they asked for), `uring_skipped_vectored`, `uring_registrations_unknown`, `uring_files_unknown`,
  `links_changed_since_opened` (which `metrics` and `digest` note as `opens_through_links_changed_since`, and say on stderr), `vectored_aio_left_out`, `array_elements_not_copied`, `aio_completions_lost`, `bytes_not_read`, `error`), and after `--convert`, `converted_again`; `not_seen`, what the source cannot see; `mountstats`, never from a traced
  run; `clock` (the start's state, the end's, and `offset_to_rank_0`, `offset_s` and
  `bound_s`); `checks` (every check's `name`, `node`, `ok`, `waived`, `detail`, of every node
  with several), `waivers`, `changes_at_end`; `trace` (`file`, `bytes`, `sha256`, and `secret_in_a_name`, whether a file's name in it holds what signs a URL);
  `requests` (`source`, `shim` or `none`, and `why` when none; with the library: `library`,
  its `path` and `sha256`; `file`; `requests`, `answered`, `unanswered`,
  `responses_unpaired`, `heads_cut`, `heads_in_bodies`,
  `answers_not_seen`, `requests_not_seen`; `connections_not_seen`, where there are any (each `pid`, `exe`, `peer`, `connections`, and
  `store`, whether it is the object store's); `complete`, and `incomplete_because` when false; `log`, `requests.bin`'s `capacity`, `used`, `records`,
  `dropped`, `dropped_bytes`, `torn`, `unreadable_bytes`; `processes`, `reached`, `forked`,
  `not_reached` (each `pid`, `exe`, and `connected`; null when the log filled, `not_reached_unknown` saying
  why), `connected_without_heads`; and `visible_calls`); and `anchors` (each `url`, `name`,
  `target`, `sent`, `addresses`, those of its host, `received`, `status`, or `error`, or `not_sent`).
- `DIR/syscalls.bin`

  The eBPF source's records, as the reader copied them: `AEIOUSC1`, a JSON line (`arch`,
  `kernel`, `realtime_minus_monotonic`, `seed`, the command's pid, `cwd`, and `inherited`), then
  the records (`runner/capture-ebpf/src/record.rs`). Kept so `--convert` can write `trace.txt`
  again.
- `DIR/requests.jsonl`

  The requests the capture's library saw, `aeiou_requests: 1` in the first line (with
  `clock`, `CLOCK_REALTIME` seconds, and `requests`), then one request a line in the order
  they were sent: `start` (its head sent), `end` (its response's head arrived), `pid`, `tid`,
  `process` (only where two processes had the `pid`, each in its own container),
  `via` (`ssl` or `socket`), `fd` (the socket, learned under an SSL call), `peer` (its
  `connect`'s address), `method`, `target`, `version`, `request` (the kept headers, names in
  lower case), `status`, `reason`, `response`, `received` (since 2027-01-01, the bytes of the body
  that had come when the client closed the connection, only where the answer states more), `truncated`.
- `DIR/requests.bin`

  The library's log as it was written, cut to what was recorded (whole where the disk has no
  room for the shorter copy), kept so that a converter's
  bug is fixed by converting again, never by asking the owner for another capture.
- `DIR/capture-set.json`

  Rank 0's record of a capture on several nodes, `aeiou_capture_set: 1`: `capture_id`,
  `ranks`, `coordinator`, `nodes` (each rank's `host`, `directory` on that host, `source`,
  `losses`, `clock_offset_s`, `clock_bound_s`, `exit`, `interrupted`, `trace_sha256`,
  `requests`, `requests_dropped`, `waived`, `changes_at_end`), `clock_end` (the offsets measured again at the end), and `status`
  (`complete`, or `incomplete:` and why).
- The exported trace file

  JSON Lines: a header `{"aeiou_trace": 1, "source", "root", "lanes", "lines", "opens",
  "creates", "notes"}` (`creates`, the paths the trace made, which `aeiou run --clean-namespaces`
  may remove;
  where a lane is another's thread or its process ended, `"processes"`, each lane's
  `[process, when it had ended or null]`, which `digest` reads and a run does not;
  where an open that would have made or found its file (`O_CREAT`, no `O_EXCL` or
  `O_TRUNC`) was then shown with bytes in it (by a read, an `lseek` to its end, or an `fstat`) that no call
  of the trace wrote, or with more of them than the trace had written to it by then (`echo x >> results.txt; grep x results.txt`),
  the file was there before and is not listed; where the trace may not show what
  wrote them, or where it was opened to append and nothing tells (that it is in a directory the trace
  made, that nothing was at its own path before, or that it was empty when opened), it is in `"in_doubt"` instead, which
  must not exist before a run either and is never removed: a log the trace did make, and says nothing of (`echo x >> run.log`
  of `dash`, or of `bash` in an eBPF capture, which does not record the size `fstat` gave; `touch run.log`, then `>>`), is so refused
  on a second replay, with `--clean-namespaces` too, until you remove it. Where the trace shows the size the file had before its
  first write to it, `"in_doubt_sizes"` has that (`{path: bytes}`), and a run accepts a file there of exactly that size, the one the trace found.
  A `renameat2` with `RENAME_EXCHANGE`, which a replay leaves out, puts in `"in_doubt"` what the trace made at either name, or below it, and what it makes there
  later, unless both names were the trace's own; a name it had found there before the exchange is the application's data, and in no list.
  So is what it makes at a name that a symbolic link of its own was renamed over, which a replay, making no link, leaves as it was.
  Under `strace` an `io_uring` that was submitted to puts every such log in doubt, Node's and torchrun's own too, for what it was given is not
  shown: `--source ebpf` shows it. A file opened neither to append nor to truncate, with no size
  shown (`truncate -s`, `dd conv=notrunc`, `fallocate -l`), is taken as made and listed, a person's too, which the option then
  removes: replay such a trace on a copy; and, where it renamed what was there before it, `"moved_to"`, those new names,
  which must not exist before a run and are never removed; where an object log's export left out directory markers,
  `"marked"`, the prefixes they were put at; where the store copied objects itself, `"copied"`, each with the request that did; a trace that writes to, cuts, removes, renames,
  or renames over what it did not make does so at each replay, so replay it on a copy, with a copy of what it leads to
  in the place of each symbolic link of yours that leads out of the tree: a run refuses a trace that would change a file through one), then lines `{"lane", "t", "dur", "op", "fd", "path", ...}` with the
  schema's field names and enum words, `t` the call's start in nanoseconds from the
  earliest start of an exported call, `fd` an open id (the ordinal of the `open` line),
  `ret` the traced result (a count, or an errno name that becomes the op's `expect`), and
  `submit` lines holding the members of one `io_submit`. Defined in `runner/REFERENCE.md` §13.
  The file `aeiou dry-run --emit-trace` writes is one too, its header with `source: dry-run`
  and the dry run's `abstract`, `sha256`, `seed`, `gpus`, `fingerprint`, and `order`, which
  `digest` keeps as the source of its document and copies into its `metrics`.
- `workloads/<category>/…/<mechanism>/kit/`, `…/cases/<case>/captures/<capture>/`

  The capture kit of each real application traced so far (the traced script, the corpus
  writer, the fitting script), and per capture the trace's metrics document, its
  tolerance file, and the parameters fitted to it.

## EXIT STATUS

- **0**

  Success (for `capture`, the command's status, below). For `compare`, the structure of two digests is the same; with `--judge`, at
  least one row was judged and none is outside; with `--max-distance`, no row exceeds it.
- **1**

  A difference of structure, a row outside its bound, a document the tool cannot read, a `--self` document for
  another abstract or shape, a trace with no counted call (a `--root` that none of its
  paths is under, or an input that is not an strace; `export` then writes no file).
- **2**

  A usage error, in the frame every tool of the suite shares; a `--max-distance` or
  `--chain-gap-us` that is negative or not a finite number is one, and so is an
  `--instance-root` or `--chain-gap-us` for an input that is not an strace.
- For `capture`

  The command's exit status, or the signal that ended it; 1 when a check failed (nothing
  started), the capture directory is not empty, or the coordinator failed; 2 a usage error.

## EXAMPLES

Measure a trace of the application, measure the abstract at its fitted parameters, and judge
the abstract against three other seeds of itself:

```
strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%process,sync,msync,madvise,munmap,mremap,mlock,mlock2,io_setup,io_submit,io_getevents,io_pgetevents,io_cancel,io_destroy -o trace.txt python train.py /mnt/data/train
aeiou-trace metrics trace.txt --root /mnt/data -o trace.metrics.json
aeiou dry-run x.ast.json --replicas 1 --params-file fitted.params.json --seed 1 --metrics-json abstract.metrics.json
for s in 2 3 4; do aeiou dry-run x.ast.json --replicas 1 --params-file fitted.params.json --seed $s --metrics-json self$s.json; done
aeiou-trace compare trace.metrics.json abstract.metrics.json --judge --self self2.json --self self3.json --self self4.json
```

Export the same trace for the runner's `trace` node, and check that the exported file
measures as the strace did:

```
aeiou-trace export trace.txt --root /mnt/data -o app.jsonl       # prints the sha256
aeiou-trace metrics app.jsonl -o app.metrics.json
aeiou-trace compare trace.metrics.json app.metrics.json --max-distance 0
```

Hold an abstract fitted to a digest against it: emit the abstract's operations at the trace's
scale, digest them like a trace, and compare structure and numbers, the abstract's dry run at
three other seeds its own spread:

```
aeiou dry-run x.ast.json --replicas 1 --params-file fitted.params.json --seed 1 --emit-trace abstract.jsonl
aeiou-trace digest abstract.jsonl --no-questions -o abstract.digest.json
for s in 2 3 4; do aeiou dry-run x.ast.json --replicas 1 --params-file fitted.params.json --seed $s --metrics-json self$s.json; done
aeiou-trace compare trace.digest.json abstract.digest.json --judge --self self2.json --self self3.json --self self4.json
```

Digest a trace for a fit, projecting its open questions over the four passes the benchmark
will run, and send the document rather than the trace:

```
aeiou-trace digest trace.txt --root /mnt/data --epochs 4 --candidates 168 -o trace.digest.json
aeiou-trace digest trace.txt --root /mnt/data --answers trace.answers.json -o trace.digest.json
```

Capture a job on four nodes over ssh, each trace on the node's local disk, and measure one:

```
aeiou-launch n[1-4] -- aeiou-trace capture --source strace --root /mnt/data -o /local/cap-%h -- python train.py /mnt/data/train
aeiou-trace metrics /local/cap-n1/trace.txt --root /mnt/data -o n1.metrics.json
```

## SEE ALSO

**aeiou**(1), **aeiou-build**(1), **aeiou-params**(1), **aeiou-launch**(1),
**aeiou-abstract**(7), **strace**(1). `CAPTURE.md`, the trace owner's guide in the release
tarball.

The documents named here and above by a path are in the repository, <https://github.com/FileSystemGuy/aeiou>, and not
in the release tarball. The reference: `builder/REFERENCE.md` §7 (the tool, the tolerances, the capture kits),
`runner/REFERENCE.md` §10 (the definitions of the metrics) and §13 (the `trace` node and
its file).
