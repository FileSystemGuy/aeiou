# Lessons from analysing traces: notes to our future selves

Started 2026-12-29 (brief item 98). These are things we learned the hard way, while tracing real
applications and fitting abstracts to them, on every workload in `workloads/`. **Some of these
may be valuable to our next analysis; your mileage may vary.** We do not yet know which lessons
will carry to which new traces, so they are kept together in one place, not filed under the
workload that taught them. Read the list before starting on a new trace, take what fits, and
ignore what does not.

Each entry is a piece of advice, then the episode behind it (the workload, the numbers, the date),
then where the full story is. The reasoning stays in `DESIGN_REVIEW.md` (DR below) and
`IO500_REGISTER.md`; this file only points at it. Nothing here is a rule: a rule is decided in
the brief or the design review, and a lesson that becomes one says so there.

Add to it as we learn. A lesson that turns out wrong is struck through with the date and why,
never deleted, so the next reader sees that it was tried.

## 1. Capturing a trace

1.1. **Take the call sequence from the traced run and the wire counts from an untraced repeat.**
`strace -yy` looks at every descriptor it prints, and on NFS that adds about one GETATTR per
READ: the `np.load` capture gave 561 READs and 559 GETATTRs under `-f -yy`, against 561 and 10
untraced (2026-10-02). The same thing explained extra WRITEs on the LMCache shared-store pair
(235 traced, 188 untraced). Say which run each count came from. *DR §3.53, §3.44.* Since
2026-12-30 the capture's line has `-y`, which gives the same paths without them (561 and 6 in
the same table), and without `-yy`'s listing of every socket of the host at each new connection.

1.2. **Run strace with `--seccomp-bpf`.** Without it, a DiskANN build with 20 OpenMP threads did
1/16 of its PQ training in 20 minutes; with it, the whole build took 407 s, against 161 s
untraced. *DR §3.50, §3.96; `CAPTURE.md`.*

1.3. **A strace capture gives the shape, never the speed.** ptrace stretches think times and save
intervals and lowers concurrency, and an asynchronous client can change what it does: the AWS CRT
ran 7.1× slower under strace, and bimodally. Take gaps and rates from an untraced run or from the
application's own log. *DR §3.96, "The pause is a fidelity cost"; `CAPTURE.md`.*

1.4. **An eBPF capture loses events when its reader falls behind, and says so.** At bpftrace's
default 64 pages a CPU, a 100,000-`pread` run lost 40 to 52 % of its events; at about 2.9 M
events/s even 16,384 pages lost 3 %. A bigger buffer only delays the loss. Check the record's
`complete` before trusting the trace. *DR §3.96, "eBPF's losses".*

1.5. **Find out which API the application really uses before choosing a tracer.** strace sees
neither page faults on a mapping nor `io_uring` requests. FAISS IVF issued no call on its lists
file after mapping it (the draft's "a thread pool issues preads" was wrong), and safetensors'
`from_pretrained` never calls `read`; the evidence came from `mincore`, the index's metadata, and
mountstats. *DR §3.47, §3.49; the Fidelity sections of `faiss-ivf-ondisk` and `safetensors-load`.*

1.6. **When tracing faults, the capture host's memory policy shapes the trace.** Fault-around maps
cached neighbours so they never fault (set `fault_around_bytes` to 4096 for the capture); large
folios hide first touches (one large write: 8 faults for 4,096 pages; written a page at a time:
4,096); a host with more memory hides re-touches a smaller one would fault again. *DR §3.98,
"Found at the grant: large folios"; `CAPTURE.md`, "The eBPF source".*

1.7. **Watch the host's clock.** On 2026-12-16 this laptop's clock stepped back 0.81 s in the
middle of an IO500 capture, and a digest that sorted by time put one phase after a later one; the
same fight between two timekeepers left every duration on the host 6 % long. Keep a trace's line
order, and check the clock before timing anything. *`IO500_REGISTER.md` G18.*

1.8. **Capture everything that does the job's I/O; a trace cannot tell you what it missed.**
Servers started separately, work run through `docker exec` or `systemd-run`, and FUSE or cache
daemons are invisible to a capture of the command. Start the command under the tracer (never
attach with `-p`, which misses earlier opens), and keep its output off the storage under test.
*`CAPTURE.md`, "Before you start".*

1.9. **Capture less rather than scrub afterwards.** strace's default `-s 32` prints the first
bytes of every buffer, credentials files and `Authorization` headers included. *DR §3.97.*

1.10. **Real traces are gigabytes.** The SNIA AIWD TWG's run 3.5 to 7 GiB; the first Python digest
needed about 52 GB of memory for one. A tool that reads traces keeps state per open or per path,
never per call, and is measured on a trace of realistic size before anyone claims it scales.
*DR §3.89 (the measured table).*

## 2. Reading a trace

2.1. **Audit the parser before believing "the application doesn't do X".** The 2026-11-02 sweep
found `truncate(2)` dropped, `fallocate`'s punch-hole about to be replayed as an allocation, every
call on an unlinked or `O_TMPFILE` file lost to strace 6.8's `(deleted)` suffix, AIO requests
misparsed (1 of 4 exported in one case, 0 of 2 in another), and calls outside a fixed list dropped
without a note. *`FS_API_SWEEP.md` §2, S-1 to S-10; DR §3.92.*

2.2. **Match asynchronous results; submitted is not transferred.** The first `aeiou-trace` counted
201 MB for 11.5 MB really read, because reads past the end of a file are requested at full
length. *DR §3.42.*

2.3. **Timestamps alone do not recover a thread pool's fan-out or a query's boundaries.** For
DiskANN, a chain-gap threshold between 30 and 200 µs swung from "every round a chain" to "chains of
hundreds". Cut at something the application does (its first read of a query) or at a marker the
capture script issues between queries. *DR §3.50, §3.42.*

2.4. **Judge a rank's order on its own lane, never on the interleaving of all of them.** Four
mdtest ranks, each creating its files in order, read as `permuted` under strace and `other` under
eBPF, by timing alone, which would have led an author to write a shuffle. Sort names naturally
(`file.mdtest.1.10` after `.9`). *`IO500_REGISTER.md` G24.*

2.5. **Small parser assumptions can make up patterns.** Several ranks writing disjoint stripes of
one file read as a rewrite; an exported `lseek` with no return value read as no move, so one block
a rank looked read twice when the trace showed nothing of the kind. *`IO500_REGISTER.md` G19, G20,
G21.*

2.6. **Record what the application saw from the storage, such as `st_blksize`; don't assume it.**
One spike saw 4 KiB on ext4 where the dry run assumed 1 MiB, and the two issued different reads;
the committed pairs passed only because they were traced on NFS. One trace cannot tell "derived
from `st_blksize`" from "hard-coded 4096". *DR §3.91.*

## 3. What the application really did

3.1. **Treat every drafted access pattern as a guess until it is traced.** Of eight drafts written
from the papers, one was nearly right. `np.load` reads one member, reads the first MiB twice, and
probes for zip64, with four calls in five seeks; a DCP restore made 6 reads and 34 seeks an item
where the draft had 2 reads; DiskANN's search makes 28 rounds where the draft had 3 to 8, and its
build reads the base 20 times, not 3, and has no `fsync` at all. *DR §3.43 to §3.50.*

3.2. **Trace the application, never an emulator of it.** The MLCommons DLIO fork reads each `.npz`
whole (one read against the real loader's 1,108 reads and 562 seeks), and its pre-warm reads the
corpus 1.32 to 2.50 times over; 15 of 21 judged rows were outside (2026-10-28). *DR §3.46.*

3.3. **Read the primary sources before fitting.** For AgentX's prompts, two models fitted to the
trace failed; Anthropic's prompt-caching and sub-agent documentation and LMCache's source
explained the structure in one pass (2026-10-08). Tag each claim with its source and how far it
is trusted (source code over documentation over write-ups over inference from the trace), and
say so when a source disagrees with the trace. *DR, "Two prefixes", 2026-10-08.*

3.4. **Read the benchmark's or application's source as well as its documentation, configuration
included.** IO500's `[mdworkbench-create] run = FALSE` is ignored; mdtest prints the configured
file count, not the count it ran. *`IO500_REGISTER.md` F22, G6.*

3.5. **Library internals make orders nobody expects.** `dcp.load` sorts its keys, so a restore
reads `layer1`, `layer10`, …, `layer2`, while `dcp.save` wrote them in dict order; found by
taking a third trace "to see what a run of small items longer than the buffer does". *DR §3.48.*

3.6. **Check exact byte counts; two errors can cancel.** The DCP kit's smallest item was 2,096
bytes but recorded as 2,048, and the byte totals agreed only because a second error cancelled the
first. *DR §3.48.*

3.7. **The same code traced on two file systems makes two traces.** NumPy's 256 KiB chunk became
a 4 KiB fill plus a 252 KiB read on ext4 and 1 MiB fills on NFS. *DR §3.46.*

3.8. **Order within a structure, and how many threads copy, both show on the wire.** FAISS sums a
list's ids before its codes, so read-around covers the rest (62 READs against 109 to 112 for the
abstract reading from the list's start, 71 once it read the ids first). safetensors with one copy
thread made 1,648 READs of about 260 KiB, torch's parallel copy 2,629 to 2,848 of about 160 KiB.
*DR §3.47, §3.49.*

3.9. **Keep the metadata load and the local calls.** If the real job walks its tree, stats every
file, or seeks before every read, so does the abstract, on by default; measure what a local call
costs rather than argue it (13,500 seeks cost nothing measurable). *DR §3.44; the metadata rule, §3.54.*

## 4. Fitting the model

4.1. **Separate what the run sets from what the workload sets, and never fit the first as fact.**
IO500's counts doubled between stonewalls of 1 s and 2 s, and ior-easy wrote fewer transfers at
the longer one (809 against 586, writeback throttling the second run). *`IO500_REGISTER.md`, the
third round, G26, G27.*

4.2. **A passing comparison does not prove the structure.** Two abstracts with the wrong loop
nesting can both pass; a positional dependency and a fitted reuse distribution can agree at one
scale and part at another. *DR §3.86.*

4.3. **Independent draws understate real locality.** Real FAISS queries shared lists (607 distinct
in 1,280 probes, about 730 if independent) and favoured larger lists. Random is the null model,
never the model. *DR §3.49.*

4.4. **Correlated traits drawn apart break one link at a time; take the unit whole.** AgentX's
sessions fitted trait by trait (length, pace, prompt growth, sub-agents) kept failing on whatever
had been drawn last; a session drawn whole as one of the corpus's trees, its events drawn fresh,
held every band (2026-12-19). *DR, "Item 74: a session drawn as a tree of the corpus, approved".*

4.5. **Look for distinct populations before fitting one distribution.** A main agent's waits are
a tool's seconds or a person's minutes, two modes with a classifier between them (2026-12-21);
sessions come in three classes, a main agent, its sub-agents, and helpers, and a detour is a
child session, not a pause. *DR, "Item 74: a main agent's waits in two modes, designed".*

4.6. **Fit by the position that drives the behaviour, and check the fit where it is judged.**
AgentX's prompt growth was fitted by tenth of a session, and by tenths it held within ±10 %; the
corpus's growth really follows the request's index (large in the first ten or so requests, then
less). A run sees only a session's first 7 h, mostly its first 200 requests, so the generator's
overshoot at requests 20 to 99 (+8 to +13 %) made prompts 4 % longer and G3's stores 22 % too
many (2026-12-28). *DR, "Item 74: the generator's stores bias, found".*

4.7. **Look for content one actor sends that another sent first.** The AgentX corpus sends 13 % of
its new chunks a second time past what a request keeps: a sub-agent continuing the main agent's
prompt, a helper repeating an earlier helper's, and a sub-agent's first prompt repeating its
previous sibling's (55 % of its new blocks). *Same note.*

4.8. **A few giant units can set the answer.** Two AgentX trees open with prompts of 664,000 and
764,000 tokens; each holds the one prefill engine for about 5 s, and taking trees whole moved
Scout's calibrated sessions from 190 to 145. *DR, "Item 74's session trees, step 4".*

4.9. **Ask how long a unit lives against the window you run.** AgentX sessions last 2.8 h at the
median and 47 h at p90; a run issues only their first 7 h, so 52 % of the corpus's new blocks
never appear. Say what the window leaves out. *DR, "Item 74: the generator's stores bias, found";
brief item 97.*

## 5. Judging fidelity

5.1. **Compare matched sides.** When the generator, the abstract, and the corpus are each judged,
give every side the same units (`heldout.py --match`), or a difference in which sessions arrived
swamps the difference you are looking for; and know what the match does not cover (inside a
session, each side draws its own). *DR, "Item 74: every side of the verdict holds the same
sessions"; "Item 74: the build judged".*

5.2. **Know what each link of a verdict can show.** Link 1 (the abstract against the generator it
was written from) shows the abstract says what the generator says; link 2 (the generator against
the corpus) shows the generator is the corpus. Neither alone says the abstract is the corpus, and
a failure is found on the link where it starts. *`workloads/kvcache/lmcache-local-disk/
BENCHMARK_DESIGN.md` §10.*

5.3. **Use enough seeds, and suspect a result on few.** A causal test on 6 seeds (stores 1.06)
was luck, and 24 said 1.125; a calibration ladder on 12 seeds was not even monotone (130 sessions
1.00 s, 120 1.59 s), and 12 seeds said 180 where 48 said 175 (2026-12-29). Corpus halves can
differ as much as a model's error (+66 % on stores). *DR, "Item 74's time-zero calibration over 48
seeds"; brief item 74.*

5.4. **Give every patch its own random stream.** A prototype that drew from the generator's stream
reshuffled every later draw of the session; pooled requests moved 3 % and stores 5 %, and the
patch's own effect was lost in it. *DR, "Item 74: the generator's stores bias, found", Lessons.*

5.5. **Rule causes out before ruling one in, and say what each check excluded.** The stores bias
was shown not to be timing, not G3's cliff (the excess flat from ×0.9 to ×2 of G3), not G2, and
not a few huge sessions, before the demand was found to be its cause. *Same note, "What it is
not".*

5.6. **A cache cliff amplifies a small difference of demand.** Against G3's size the corpus's
stores run 4.70 at ×0.5 to 0.50 at ×2 of the case's size, so 4 % more prompt became about 20 %
more stores near the knee. Measure the curve before judging a difference near it. *Same note.*

5.7. **Read a judgement mechanically.** Link 1 was first read as holding at +7.2 % ± 18.3 %
against a band of 7 %; it did not, and the documents said otherwise for a day. *DR, "Item 74: the
build judged".*

5.8. **Measure noise from the abstract's own seeds and give each metric its own tolerance.** Op
mix, sizes, and popularity barely move with the seed; reuse distance moves with the corpus's size
(self-distance 0.027 on 3,200 files, 0.31 on 16). *DR §3.55.*

5.9. **A known difference still fails; a row the trace cannot show is declared, not guessed.**
The DiskANN build stays not accepted with nine rows outside though its calls and bytes agree to
0.1 %. *DR §3.55.*

5.10. **Check what the comparison could not see.** A share-based comparison can lose an op kind
under 5 % (dcp-save still passes without its six `fsync`s); flat popularity is equal by
construction; a corpus that fits in memory never reaches the server, so the case an abstract
exists for may go unmeasured (the DiskANN build's 20 base reads were one READ on the wire).
*`FS_API_SWEEP.md` S-37, S-38; DR §3.43, §3.50.*

5.11. **A run-level criterion has its own miss rate even on ideal storage.** Scout calibrated so
the pooled floor's p99 bound meets 2.0 s still sees about 1 in 10 runs of four miss T at 4.0 s on
ideal storage, by the draw of sessions alone; a pass/fail rule has to allow for it. *DR, "Item
74's time-zero calibration over 48 seeds"; brief item 97.*

## 6. The storage and the tools

6.1. **Learn the NFS client's artefacts before reading wire counts.** Close-to-open costs a
GETATTR an open; buffered reads merge and direct reads do not; mountstats counts direct bytes as
requested and buffered ones as returned; the attribute cache and negative dentries hide changes
for up to `acdirmax`; a "backend difference" in GETATTRs was the attribute timeout and the gap
between runs. *DR §3.26, §3.30; `IO500_REGISTER.md` F25.*

6.2. **Account for delayed allocation before claiming fragmentation.** XFS and ext4 allocate
extents at flush, with the written range known, so a file written in small calls lands
contiguous. *DR §3.18.*

6.3. **When two load generators differ in rate, profile the CPU before blaming the storage.**
aeiou's find ran at 0.15× IO500's rate because its name test cost about 5.6 µs a name (27 s of
CPU for 1.4 s of I/O); pfind's find-hard was bound by its own message round trips. *`IO500_REGISTER.md`
G33, F24.*

6.4. **Prototype in scratch, then build in the repo.** Every AgentX finding above came from a
script in scratch judged on the same verdict as the build; the repo got the change only once the
user had seen the numbers, and the design note was written before the code. *DR, item 74's notes.*
