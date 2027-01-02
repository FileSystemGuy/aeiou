# The KV-cache workload's benchmark design: how it is built, and why

Written by hand on 2026-12-22 (as `RATIONALE.md`, renamed 2026-12-26), and kept true as the
workload changes. It is the design of a **workload configured on aeiou**, not of aeiou: how the
mechanism's two abstracts, `lmcache_local_disk_tiered` (G3) and `lmcache_local_disk_tiered_g4`
(G3 and G4), are built to represent agentic inference on vLLM with LMCache (fidelity), and to
judge storage by what it adds while the workload's own variance is evened out. aeiou's own design
is `ARCHITECTURE.md`, `runner/REFERENCE.md`, and `schema/README.md`; a runner feature this
workload uses is named here and explained there.

This file holds what every case of the mechanism shares. Each use case has its own
`cases/<case>/BENCHMARK_DESIGN.md`, "as the mechanism's, plus:" its configuration (model,
accelerator, tier sizes, compute constants), its calibration, its fidelity verdict, and its own
threats; `cases/agentx-scout-b200/BENCHMARK_DESIGN.md` is the first. The measurements quoted here
were made on that case unless a sentence says otherwise. Example cases, made to be traced and
tested rather than judged, have none.

It describes the design of brief item 74 as it stands, the two-mode waits (4.3) built on the
branch `item74-two-mode-wip` and not yet merged. Each section gives a claim, the reason for it,
and the evidence with its source. Text tagged **[Decided]** is decided and not yet built;
**[Proposed]** is under debate and not decided; **[To Do]** is queued; **[Under study]** is being
measured; **[WG]** marks a value or rule that is the working group's to set (`PROJECT_BRIEF.md`
§8). The dated reasoning behind every decision is in `DESIGN_REVIEW.md` (§3.100 and the notes it
names); the decided and queued work is `PROJECT_BRIEF.md` §6 item 97. The other documents split
as follows:

- `README.md`: what the I/O looks like, and the evidence that it matches the application
  (*Characteristics*, *Fidelity*); this file is the argument for the design, and cites it.
- `cases/*/DESCRIPTION.md`: the abstract in prose, generated.
- `~/MLPerfStorage/criteria-2026-12-22/`, outside the repo: the measurements behind §6 and §7,
  with their code (to be brought into the repo before publication).

## 1. The workload

**What it represents.** Agentic LLM sessions, coding agents in the manner of Claude Code, are
served by vLLM engines. LMCache moves each engine's KV cache across a hierarchy of tiers:

| tier | what it is | model |
|---|---|---|
| G1 | the GPUs' HBM | vLLM's KV pool |
| G2 | host DRAM | LMCache's L1 |
| G3 | node-local storage, the storage under test | LMCache's L2 |
| G4 | shared storage, in the second abstract | |

**What a request does.** It looks up its prompt's reused prefix across the tiers and loads what
G2 lacks before its prefill. It then stores its new 256-token chunks. Each tier evicts when full.

**The question it answers.** How many inference engines can a storage system keep supplied with
KV cache? Supplied means that storage adds no more to their requests than recomputing would have,
and never stalls a request past a limit set outside the system.

**What a result means.** "This storage system carries N engines of this use case, with every
gate of §7.3 holding over their pooled requests." N is the score (7.4); the gates' measures, the
floor, and the counts of §7 are reported beside it.

**Who sets each value.**

| Value | Set by | Why |
|---|---|---|
| The demand: the corpus's trees, the fitted parameters, H_eq, the seeds' rule | this design | it is the workload; the same for every system under test |
| The model, accelerator, TP and PP, tier sizes, `slots`, compute constants | the use case, **[WG]** | they change which ops are issued (§2) |
| `sessions_copy` (the load an engine), h | derived: calibration (§9), G3's turnover (6.4) | from the case's values and the design's rules |
| T, α, the gates' E₀ and cap C, the minimum sample | **[WG]** | what counts as good enough is the working group's |
| The engine count, the hosts, W's length above its minimum | the submitter | they scale and warm the run; they do not change the demand |
| The storage, its configuration, the backend within the declared API | the submitter | the system under test (§2) |

**What storage sees.** Every call is on a whole file:
- reads and writes of a chunk's share for one KV rank, one file a rank (6 MiB, 8 files a chunk,
  for Scout at TP 8);
- a `stat` of every key looked up;
- a write to a temporary name, then a `rename` into place;
- batches of `unlink` when a tier evicts.

For Scout the mix is 0.87 of bytes read and 3.5 metadata calls for each data call. Nearly every read is a
re-read of a file the run wrote.

## 2. Scope and boundary

**Modelled.** The sessions; vLLM's scheduler, slots, and its pool in G1; LMCache's multi-process
server, 0.5.5, with its `fs_native` adapters.

**Not modelled:**
- expert parallelism (Scout is served at tensor-parallel 8 instead);
- LMCache's layer-by-layer loading;
- decode's own traffic;
- several models on one node;
- any reaction to timing in the system's own software, such as client timeouts or a router
  balancing on queue depth. These are reported or make a run invalid, never modelled.

**Boundary** (the interposition test, `PROJECT_BRIEF.md` §5). What an unmodified application does
belongs to the workload; anything a shim beneath it could change belongs to the system under test.
The tiers' capacities change which ops are issued, so the working group fixes them **[WG]** (`g1_bytes` to
`g3_bytes`, `slots`); submitters do not choose them.

**Comparability is at the level of the demand.** vLLM reorders requests whose KV is still loading
(read in its scheduler). So the order of events that touch shared cache state follows the run,
and with it which tier holds a chunk and what is loaded, stored, and unlinked. The demand never
follows the run: the sessions, their arrivals, each prompt and its keys, and every wait. A run is
checked in three ways:
- its demand fingerprint must equal the dry run's (`--expect-demand`);
- its order log is recorded;
- a dry run fed that log reproduces the run's ops.

This is the one input the rule "never learn from the run" allows, decided on 2026-11-27.

## 3. Evidence and its grade

| Input | Grade | Source |
|---|---|---|
| The calls on a chunk file, their order and sizes | traced | `strace` of LMCache 0.5.5's multi-process server, two `fs_native` adapters, under vLLM and the corpus's replay (2026-11-22; `kit/captures/agentx-mp/`) |
| The lookup, load, and store rules; vLLM parking a request while its KV loads | read from source | LMCache 0.5.5 and vLLM's scheduler (2026-11-23, 11-27) |
| G1 under vLLM's hybrid allocator; `max_num_seqs` | read from source | vLLM (brief item 85) |
| The model's sizes (KV bytes a token, layers, weights) | read from the model's files | the use case's model, e.g. Llama-4-Scout's `config.json` and safetensors index [7] |
| The sessions | fitted to a corpus | AgentX: 393 Claude Code sessions [1] |
| A wait labelled as a human's or a tool's | a classifier trained on a labelled corpus | `kit/gaps.py` on `cc-traces-0` [2], whose licence is unstated: 89 % right on held-out sessions |
| Prefill and decode times | the use case's; for Scout on B200 **interim**, a roofline | the case's `BENCHMARK_DESIGN.md` |

The prefill and decode times are the weakest inputs, and §9 says why they must be measured. No
capture exists of LMCache under a model of TP > 1.

## 4. The demand: session trees

**4.1 A session is a corpus tree, taken whole.** An earlier generator drew each trait of a session
from its own table. That broke correlations the corpus has:
- a sub-agent's mean prompt and its number of requests: rank correlation 0.01 in the corpus,
  against 0.26 in the generator;
- the share of sub-agents of six or more requests that ever wait over 20 s: 29 % against 63 %.

Mending the links one at a time did not converge. Now a synthesized session takes one of the 393
trees whole, and fixes:
- each branch's start, and which requests wait for it;
- each node's count of requests;
- each node's traits: its means, deviations, and bounds.

Its events are drawn fresh from those traits: every wait, reply, and prompt increment, where its
irregular steps fall (extensions, cuts, starts over), and its arrival. The claim is limited
accordingly. The generator reproduces these 393 sessions; it is not claimed to carry over to
other sessions. Fitted on each half of the corpus and judged against the other half, it fails
both ways, and the corpus's two halves are as far apart as that (requests +28 %, loads W1 11.7 %).
The source is `DESIGN_REVIEW.md` §3.100, "Item 74: a session drawn as a tree of the corpus,
approved".

**4.2 Three classes of branch, one node structure.**

| Class | What it is | Starts from | Waits it meets | Waited for by its parent |
|---|---|---|---|---|
| **main** | the agent that talks to the person | the shared system prompt (`mb` blocks) | a human's and tools' (two modes, 4.3) | (the root) |
| **sub-agent** | an agent the main agent starts for a task | its session's shared prefix, or the main agent's context | tools' only | 54 % |
| **helper** | a *detour*: requests of the agent's software that share no block with the context, at most 10 requests, after which the parent's context goes on | nothing shared | tools' only | 96 % |

**Why helpers are a class.** In the corpus, 94 % of main agents' detours of two or more requests
overlap in time, and 97 % of sub-agents'. The earlier model played them one after another. Taken
as child sessions:
- they number 6,979;
- 97 % are one request, with a median of 46 blocks;
- they hang off either class, mostly off sub-agents, which gives the tree a third level;
- they inherit no context and have no children.

Modelling them so moves the corpus's counts by 1.2 % at most. The gain is a simpler model, not a
closer one. That detours are tools' own requests is a guess: the corpus has no text.

**Parameters.** All are fitted, by `kit/trees.py fit`, into `kit/trees.fit.json`:
- `trees`: the trees.
- `tree_nodes`: a row a node. It holds the node's requests, first prompt, irregular steps, a plain
  step's growth, its waits' and replies' log mean, deviation, and bounds, its helper groups, and
  as a branch: its context, the request it follows, its delay, whether it is waited for, and
  `open` (built 2026-12-28 on `item74-two-mode-wip`), the blocks its first prompt repeats of its previous sibling's (4.6).
- `steps`: the irregular steps.
- `pool` and `pool_n`: the helper groups.
- `shapes`, `shape_at`, `shape_n`: each class's standardized shape of waits, replies, and growth.
- `opening` and `pos_edges`: the mean by a request's position.
- ~~`tenths`: the main agent's growth by tenth of its session.~~ `growth_edges` and `growth_bands`
  (built 2026-12-28): the main agent's growth by its request's index (4.5).
- `cap`: the longest prompt.
- `mb`: the blocks of the shared system prompt. ~~Fitted~~ stated to the fit (`--main-prefix`, 511 for this corpus;
  since 2027-01-01), since a trace whose block ids are each session's own cannot show it.
- `human_ms`: the boundary between the two modes, 4.3.

**4.3 A main agent's waits come in two modes** (built on `item74-two-mode-wip`, not yet merged). The waits between a main agent's requests mix a
tool's time (seconds) with a person's think time (minutes). One log-normal per node filled the
valley between the modes: 15.7 % of waits from 10 to 32 s, against the corpus's 8.6 %. Now the
fit does three things:
- It splits a main agent's waits at `human_ms` = 10^1.5 s, the boundary of the `gaps.py`
  classifier.
- It keeps the positions of the human waits exactly. Where a person speaks is the session's turn
  structure, which the `turn` measure needs.
- It fits each mode its own distribution, with its own opening by position.

A drawn wait is held to its own side of the boundary. Sub-agents and helpers keep one mode,
because no person waits there.

**Why the waits matter to storage.** A wait decides how long a session's prefix sits idle, and so
whether it is still in G1, G2, or G3 when the session returns. At a steady state G3 turns over in
about 15 minutes (§6), so a person's pause of several minutes is what turns a cheap hit into a
load from storage, or into a recompute.

**4.4 The demand clock.** Each lane keeps a clock that only its compute advances. It is a function
of the demand, the same on every system under test. A request is judged when its demand-clock
start lies in the judged window [W, W + M], so every system is judged on the same requests,
whatever its speed. The pairing in §7 depends on this.

**4.5 Where a main agent's growth falls** (decided and built 2026-12-28 on `item74-two-mode-wip`, not yet merged). A main agent's
plain step adds new blocks drawn from its node's mean growth and the class's shape, times a factor
for where the step falls. ~~The factor was the session's tenth (`growth_tenths`).~~ The factor is
the request's index, in bands (from 0: 0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1,000), each
band's growth in the corpus against its node's mean; a node's mean is stored with its bands' mean
over its positions divided out, so each tree keeps its total.

**Why.** The corpus's main agents add most in their first ten or so requests, whatever the
session's length, then less. By tenths a long session had its opening ramp stretched over hundreds
of requests and a short one compressed: against the corpus, the generator sent 6 to 38 % too
little at requests 1 to 9, 8 to 13 % too much at 20 to 99, and 6 to 10 % too little from 200 on,
while each tree's total was right. A run issues a session's first hours only, mostly its first
200 or so requests, so the overshoot dominated the judged window: new blocks +6 %, and, since
what a main agent adds stays in every later prompt, prompts +4 % and G3's stores +22 %, outside
the 7 % band. By index, in scratch: stores +2.7 %, bootstrap [−4.8, +5.9] (`DESIGN_REVIEW.md`
§3.100, "Item 74: the generator's stores bias, found"). Built with 4.6, at the 6 h steady state on
24 seeds: stores +5.5 %, bootstrap [−2.0, +9.1], each request's stores W1 4.2 % ("Item 74: the
build judged").

**4.6 A sub-agent's first prompt repeats its sibling's** (decided and built 2026-12-28 on
`item74-two-mode-wip`, not yet merged).
In the corpus, 55 % of the new blocks of a sub-agent's first prompt past what it keeps are its
previous sibling's: sub-agents of one kind are given the same opening, and siblings form chains.
The tree carries each sub-agent's own count (`open`), and its first prompt is its previous
sibling's to its `kept` plus `open` blocks, the rest new. Those blocks are already in a cache when
it starts, a hit across agents that a storage system sees. The abstract builds each sub-agent's
first prompt in the session's main lane, in tree order, so its content never follows the run.

## 5. The system model

- **Engines.** An engine is one copy of the model at TP × PP GPUs. Engines are data-parallel and
  independent. A node holds max(1, `gpus_node` div (TP × PP)) of them, one for Scout at TP 8 on
  eight B200s (the case's).
- **The engine.** `slots` (1,024, vLLM's `max_num_seqs`) requests at once, and **one prefill at a
  time**.
  - The one-at-a-time rule is a resource in the abstract. That it is vLLM's behaviour for an
    engine bound by prefill is an assumption to check against its scheduler, since chunked
    prefill may interleave a giant prompt with small ones. This rule is where the floor's tail
    comes from.
  - A request is admitted only when G1 has room for it.
- **LMCache.**
  - *Lookup.* Every key past G2's hit is `stat`ed in every adapter. The hit is the leading run of
    chunks that some tier holds.
  - *Load.* Every chunk of the hit that G2 lacks is loaded from G3, the GPU's own chunks included.
    All of them are loaded when G2 has room, none when it does not. Loads start only once every
    adapter's lookup has answered.
  - *Store.* On 4 workers: `stat`, then `open` `NAME.tmp`, one `write`, `close`, `rename`.
  - *Eviction.* `unlink`s in batches of 20 % of the tier's files when it reaches 0.8 of its
    capacity, checked every second.
- **Compute.**
  - Prefill of n new tokens after a context of ctx takes a + b·n + c·n·(ctx + n/2).
  - Decode takes a fixed time a token at the design batch.
  - Tokens no tier holds are recomputed in the prefill.

## 6. Load and time

**6.0 The end of a run** (built 2026-12-29, GitHub issue 3). No step starts at or past W + M on
the demand clock, so a wait that would pass it is cut there (`pause` in the script): the corpus's
think times reach days, and the run used to sit through the last one. The demand states each gap
whole, so its fingerprint did not move. A reply still decoding at W + M is not cut: its end gives
back its slot, which a request already waiting, and judged, may be waiting for.

**6.1 Load.** `sessions_copy` sessions an engine. Sessions arrive uniformly over [−H, W + M] on
the demand clock, `sessions_copy` × (H + W + M) ÷ `life_s` of them an engine, so that about
`sessions_copy` are alive at W. `life_s` is E[min(L, H + W)], where L is a session's length.
Engines are nested: engine c serves the sessions numbered from c × `sessions_copy`. A run of N + 1
engines is exactly a run of N plus one more. This was measured on 2026-12-22: every judged request
of one replica appears, unchanged, in a run of two. It is exact when one engine fills a node, as
for Scout. With several engines on a node, a new one changes its neighbours' cache hits but not
their demand.

The arrival rate is flat. The workload models a steady peak hour, not a daily cycle: a cycle
would need one site's day of arrivals, which a corpus of many users' sessions cannot give.

**6.2 The warm-up W and the judged window M** (each 1,800 s in the use case). W is load that is issued but not
judged. It exists for two reasons:
1. *The model's caches.* G1 to G3 must reach the state that steady traffic leaves before anything
   is judged.
2. *The system under test's own caches.* Metadata caches, server DRAM, and tiering policies warm
   only on real traffic. The history (6.3) is never issued at any H, so W is the only warm-up the
   system under test gets.

M is the judged window. Requests are judged by their demand-clock start (4.4).

**6.3 The history H** (`history_s`, now 0). The history is walked but never issued. `aeiou datagen`
makes the files G3 and G4 hold at time zero as the history would have left them. The run's startup
and the dry run walk the history in memory. The history is needed because the corpus's sessions
are long:
- their lengths have a mean of 62,709 s and a median of 12,782 s;
- 87 % last longer than 1,800 s.

So with H = 0 the population is still filling throughout the window. The measured consequences
(`DESIGN_REVIEW.md`, the note "Pass and fail criteria"):
- **The load grows over M.** Requests a second grow 45 % over an M of 1,800 s, and 123 % over
  7,200 s. The model's prediction matches the runs (16,700 and 23,000 requests an hour, against
  17,000 and 22,800 measured).
- **Sessions are young.** There are 18.3 cold first prompts a thousand requests at H = 0, against
  5.0 with a day of history.
- **The capacity pressure is hidden.** At H = 7,200 s and the same request load:
  - 13 times the recompute;
  - 59 % more loads from G3;
  - G3 turning over in about 15 minutes;
  - requests waiting for room in G1;
  - the floor's p99 from 1.73 to 7.11 s by seed, against 0.42 to 4.33 s.

- **Even H = 7,200 s is young.** A population whose arrivals span 6 hours, at the same request
  rate and with about the same 300 sessions sending, holds older sessions with longer contexts
  (2026-12-24, seeds 1 to 4): a working set of 1.8 to 2.0 times G3 against 1.3 to 1.4, 5 to 15
  times the recompute a request, and an engine whose prefill demand exceeds its time. Today's
  `sessions_copy` was calibrated on the young population (§9).

The request rate steadies with H of about 10 hours, but the sessions' ages need days: 19 % of
sessions last longer than a day, and a 6-hour span still leaves out 39 %. The history is walked three times,
by datagen, by the run's startup, and by the dry run. Two hours already cost 3.2 to 3.5 times a
run without history, CPU-bound in the interpreter with no single hot spot.

**6.4 [Decided 2026-12-26] Starting at a steady state.** Draw the population that is alive at time zero
directly instead of growing into it. By renewal theory, a session alive at a random instant of a
steady state has an age with density P(L > a) ÷ E[L] [5].
The state at time zero has four parts, computed by one function that datagen, the run's startup,
and the dry run share; datagen's manifest would carry its hash, so the run checks they agree.
- *The demand's state.* Each live session's age, and with it its turn, context, and any wait in
  progress. This is a function of the demand. Those turns are never walked; they only set the
  context of its first walked request. Draws stay keyed by position, so engines stay nested.
  Not yet expressible: a prompt is defined only through the turns before it, so a session
  started at an age needs the runner to start a lane partway through its loop, or a closed form
  of that state.
- *The model's caches,* G1 to G4, their contents and their recency order alike, which decide the
  next evictions. A cold start is wrong: in a prototype that started the population with empty
  caches, every resuming session recomputed its whole context, and the backlog was still
  draining at the end of M (the floor's p50 128 s against 0.045 s). The caches need a walk only
  as long as they remember: the requests of the last H_c do their cache work alone (no queue,
  lookups, loads, or recompute), and the last h are walked in full, which also fills the engines'
  queues and in-flight requests at time zero. Measured against a full walk of the same 6-hour
  population at a realistic load (2026-12-25, seeds 1 to 4, the floor's p99 4 to 6.5 s): with
  H_c of 1 hour the pooled p99 was +24 % at h 5 minutes, +15 % at 15 minutes, and +8 % at 30
  minutes (per seed −8 to +9 %, no consistent sign), while recompute, G3's loads and stores were
  within about ±10 % at every h. At 60 minutes it was +33 %, so there is no trend in h. The tail
  is chaotic within a seed (7.1): the same full walk with only its first 10 minutes of history
  changed moved the pooled p99 by +21 %, and the full walk's seeds 5 to 8 pooled 47 % above seeds
  1 to 4. Every B variant lies within that noise; the means are what it reproduces. At h 30
  minutes the cost is 0.38 times the full walk's. Longer H_c changed nothing. (An earlier comparison at an overloaded load
  had hidden h's bias.) G3's turnover, the time to replace what it holds, was 790 to 1,500 s at
  that load and moved sixfold with the load, so h is tied to it rather than to W.
- *The files in G3 and G4.* `aeiou datagen` already writes them oldest first, by their last write
  in the history, and sets their times. **[Proposed]** After a fill or a reset: a sync, the
  client's caches dropped, then every live file read whole, in order of its last read in the plan
  (never the system's atimes, which `noatime` may lack), through the run's backend. This leaves
  every run, the first after a fill and the fifteenth after a reset alike, starting from one known
  cache state, exact for a cache that keeps what was used last and close for one that also counts
  use (a stated limit, §11). It is needed only for a tier that turns over more slowly than W.
- *The system under test's own state.* W stays, now at the full steady load with the real access
  pattern. The ramp, by contrast, warms the system under a lighter load than the one it is
  judged on. Two rules would be added:
  - W must be at least the time the load takes to turn the working set over once, and a submitter
    may lengthen W with M unchanged. That also gives the system a turnover of real churn.
  - A drift check: the paired measures (7.3) over M's two halves must agree within their noise,
    or the run is invalid. Whether the warm-up was long enough is then for the system's builders
    to get right, not for us to guess.

Starting at a steady state buys stationarity more than speed: walking the cache history still
builds every prompt, so it costs about what today's two-hour walk does, until the demand's state
can be drawn directly.

**[Decided 2026-12-26] This start is adopted,** with arrivals over the last H_eq = 6 hours,
H_c ≥ 1 hour, and h = max(W, 2 × T_G3), T_G3 being G3's turnover measured on a full walk at
the calibrated point and recorded with the case's calibration (h = 2 × W until it is
measured), a conservative default rather than a measured requirement. Any change to this start
or to the history is judged over at least 8 seeds, against a perturbed walk's spread. The cache-only
mode is a modelling choice, not LMCache's behaviour, justified by its measured agreement with a
full walk. H_eq is part of the workload's definition: the population still lacks the sessions
longer than it (§11), and moving H_eq, or drawing ages directly, moves the calibration. Before
it replaces today's start the fidelity verdict (§10) is rerun on it, and then `sessions_copy` is
calibrated on it (§9).

*Built 2026-12-26, off by default.* The generator's `history_cache_s` (H_c) and `history_full_s`
(h): before −H_c a request keeps its demand's time alone; in [−H_c, −h) it does its caches' work
alone (G1 held, G2 and each adapter's stores and their writes, the touches), with no slot, prefill
queue, or recompute, and on G3 no lookup or load; from −h everything. At their default of 0 the
history is walked whole as before, and the plans of all three cases are unchanged (checked
against the abstracts before the change: fingerprint, demand, counts, and floor). On the G4
abstract the cache-only stretch keeps G4's lookups and loads, whose answers bind what follows;
before time zero they are planned and never issued. Held by `builder/tests/test_trace.py`,
`test_kv_history_starts_at_a_steady_state_with_its_caches_warm`. The use case turns it on with
its recalibration (brief item 74's step C).

## 7. What is judged, and why

**7.1 The variances, and what evens each out.** A verdict must move with the storage, not with the
draw of the workload [4, 8].

| Source | What varies | Measured size | What evens it out |
|---|---|---|---|
| Which sessions an engine draws (the seed) | the giant cold prompts an engine gets, and their timing | the floor's p99 on ideal storage, one engine: 0.42 to 4.33 s (H 0), 1.73 to 7.11 s (H 7,200) | pooling engines (0.56 to 0.87 s at 6 pooled); pairing cancels it |
| The compute's tail | giant prefills; queueing behind the one-at-a-time prefill | dominates the absolute p99 | pairing: it is on both sides |
| The order of history (same demand, a small change before time zero) | which giant prompts find their prefix evicted | the floor's pooled p99 +21 % over 4 seeds; 12 to 48 % of the slowest 1 % the same requests | pooling seeds (at least 8); pairing; a real run's completion order perturbs it the same way |
| The event draw (same sessions, events drawn again) | each request's loads | KS D 0.017 between two draws | sets the floor of the fidelity bands (§10) |
| The storage's own events over time | pauses, garbage collection, rebuilds, contention among engines | correlated across engines | duration (M), and the drift check (6.4) |
| Run to run on one system | the system's own noise | not yet measured on real storage | repeated runs; **[To Do]** sample-aware statistics (7.4) |

Engines even out the workload's variance, because each engine draws its own sessions. Only
duration evens out the storage's variance, because one pause hits every engine at once. A delay
is charged to the request that saw it, whatever inside the system under test caused it. Its
architecture is unknown to us, and contention and background work are part of what is being
judged.

**7.2 Why the absolute p99 of TTFT is being replaced.** The case's current SLA is `ttft` p99, its
95 % upper bound, at most T = 4.0 s, where T is a placeholder. That measure is mostly the compute
model's and the seed's, not the storage's. In a replay of 12 seeds' dry runs with a storage queue
of fixed bandwidth in front of the engine (`criteria-2026-12-22/code/queue_sim.py`; at infinite
bandwidth it reproduces the dry run's TTFT exactly on every request):
- ideal storage fails 4 s on 1 seed in 12;
- 84 GB/s a node passes exactly as often as infinite bandwidth;
- at H = 7,200 s, ideal storage passes on only 5 seeds in 12.

A verdict that is partly a draw of the seed breaks the rule that a backend is charged only for
its own costs.

**7.3 [Decided 2026-12-26] The paired gates.** A submission is judged only on what its storage adds.

*The definitions.*
- **Added latency.** a = the request's TTFT in the run, less its TTFT planned on ideal storage.
  - The ideal time is the `planned D` of a dry run fed no order log, at the same seed,
    parameters, and replicas, matched request by request; a is never below 0.
  - The planned time includes the waits for a slot and for the prefill that ideal storage also
    has, so those are not charged to the storage. The demand-clock time leaves them out, which
    is why it is not used.
  - This is the method of common random numbers [4]: the seed's luck and the compute's tail are
    on both sides and cancel. A slow load's knock-on delay to the requests queued behind it stays
    on the run's side.
- **Value.** v = the time to recompute the tokens the request loaded from storage's tiers, on the
  prefill curve. It is 0 for a request with no load.

*The gates*, each over every engine's judged requests pooled:

| Gate | Test | What it asks | Where its zero or limit comes from |
|---|---|---|---|
| 1, worth having | efficiency E = 1 − Σa ÷ Σv ≥ E₀ | is storage, on average, better than recomputing? | E₀ = 0 is break-even with recompute, set by the GPUs' cost; **[WG]** may set it higher. E is reported as training's AU is. |
| 2, the tail's body | p99(a) ≤ p99(v) over requests with a load | at the tail, does storage cost no more than the recompute it replaces? | the workload's own recompute; no seconds chosen by anyone |
| 3, the outliers | no request with a > C | does any request stall past a limit? | **[WG]**, from outside the system: a client's timeout, or attention's limit of about 10 s [3]. On ideal storage every a is 0, so this gate has no noise from the seed. |

*Each gate catches a failure the others miss.* This was measured in the replay at 224 GB/s a node
with faults added to G3's loads (`code/q1_tail.py`):

| Storage | Gate 1 | Gate 2 | Gate 3 (C = 10 s) |
|---|---|---|---|
| healthy | pass (E 0.72) | pass | pass |
| 0.1 % of loads stall 120 s, others unaffected | pass (0.20) | pass | **fail** |
| every load +0.2 s | **fail** (−0.09) | pass | pass |
| 2 % of loads stall 10 s | **fail** | **fail** | **fail** |
| a stall that blocks the storage's queue | **fail** | **fail** | **fail** |

*They are stable where the absolute p99 is not.* Across 12 seeds the share passing goes from none
to all between adjacent bandwidths: paired p99 ≤ 1 s passes 8 % of seeds at 84 GB/s and 100 % at
112. Efficiency's spread across seeds is 0.005 to 0.05, and pooling engines narrows both further.

*Not judged.* The absolute TTFT on ideal storage, the *floor*, is reported. It is the working
group's calibration fact (§9), never a gate in a submission.

*Caveats.*
- v rests on the compute constants (§9), so the gates' zero points are provisional until those
  are measured.
- v counts recompute on an idle engine. Under load it understates the cache's worth, and so judges
  storage the more strictly.
- The evidence so far is from replays of dry runs with a simple storage model: a FIFO of fixed
  bandwidth, open loop. It does not yet come from real systems.

**7.4 The score.** The number of engines carried with every gate holding, judged on the pooled
requests.
- **[To Do]** A minimum number of engines or judged requests **[WG]**, and sample-aware statistics: with
  fewer samples the bound to meet is computed conservatively, in the manner of MLPerf Inference's
  early-stopping rule [6]. With that, any engine count and duration is valid, and a small run
  pays a margin.
- **[Under study]** Dealing each engine its share of the corpus's sessions by size, stratified,
  rather than drawn independently. This removes the luck of the draw, not the giant prompts. It
  will be measured before it is decided.
- **[Later]** A curve fitted over the load points a submitter's search runs anyway. Because the
  engines are nested, the points share their randomness, and the curve's shape is smooth even
  where its level is not.

**7.5 The cliff and the chaos.** Two effects make a marginal system's verdict extreme, and they
are treated differently.
- *The cliff* is signal. Near the knee (9) recompute feeds on itself: a slow load delays its
  prefill, the one-at-a-time queue grows, more sessions are in flight, G1 and G2 run short of
  room, more prefixes are evicted, and more must be recomputed. 10 % more load took the floor's
  p50 from 0.06 s to 3.3 s. A slower system pushes a run towards the knee as more load does, so a
  marginal pass becomes a large failure, monotonically in the storage's speed. This is
  realistic: a deployment near capacity collapses the same way, and preventing that collapse is
  what storage for a KV cache is bought for. Three cautions. The model has no adaptive behaviour
  to soften the cliff (no preemption policy, admission control, or client timeouts, §2), and one
  prefill at a time is an assumption (§5), so the model's cliff may be steeper than vLLM's; the
  compute constants measured on the target GPU partly test it (§9). Systems a few percent apart
  can land on opposite sides, which a pass/fail verdict accepts but a ranking would exaggerate.
  And a submitter near the line can flip the verdict with a small change.
- *The chaos* is noise. The tail is sensitive to small changes of order (7.1): a perturbation
  moved the p99 by +36 to +43 % on two seeds and not at all on two. It does not push towards
  failure; it makes a marginal verdict depend on which giant prompts lost their prefix. Paired
  gates (it is on both sides), pooled engines and at least 8 seeds, and sample-aware statistics
  (7.4) even it out.
- **[Proposed, To Do]** Report the margin to the cliff beside the verdict: the largest factor by
  which the run's measured storage times could be scaled before a gate fails, computed by
  replaying the run's own service times scaled (the scoring after the run of 7.4's curve, at
  one point). "Passes with 1.4× margin" or "fails, needs 0.8×" keeps the cliff's power to
  discriminate and removes its harshness near the line.

## 8. What the dry run is for

`aeiou dry-run` walks the whole plan on ideal storage without I/O (`runner/REFERENCE.md`, which
explains its options). This workload uses it to:

1. **Give the floor and the baseline for pairing,** each judged request's planned TTFT (7.3).
2. **Fix the demand,** whose fingerprint every run must match (§2).
3. **Check a run,** by reproducing its ops from its order log (§2).
4. **Calibrate** `sessions_copy` over seeds (§9).
5. **Judge fidelity:** the abstract's requests against the generator's (§10), and the shapes in
   the catalog.
6. **Analyse:** each request's loads and prefix, which the replay studies of §6 and §7 read.

Its cost is the walk's: about 2 minutes for a run without history, and about 7 to 18 minutes
with two hours of history or with the steady-state start (6.4), a seed.

## 9. Calibration

The rules are the mechanism's; the values they give are each case's (its `BENCHMARK_DESIGN.md`).

- **`sessions_copy`** is the largest N whose ideal-storage floor, `ttft` p99 with its
  95 % upper bound, is at most α·T over seeds 1 to 12 pooled, where α and T are **[WG]** (0.5 and 4 s, placeholders, in the use case).
  Pooling at least 8 seeds is necessary: at the steady state of 6.4 the pooled p99 of seeds 5
  to 8 was 47 % above that of seeds 1 to 4.
  - Seeds 1 to 12 turned out to be a lucky block for Scout: by 12-seed block, the pooled bound
    is 0.74, 0.74, 1.78, and 1.38 s.
  - The two-mode waits require a recalibration (step C of brief item 74).
  - **[Decided 2026-12-26, with 6.4]** Calibrate on the pooled floor, at the minimum engine
    count and at the steady state of 6.4, not one seed at a time. At H = 7,200 s and 300 sessions an engine, the pooled
    floor's p99 is about 4.9 s, so that load is over a 4 s SLA at that state.
  - **[Under study]** At a steady state the same request rate overloads the engine (6.3). A
    search over the arrival rate of the 6-hour population (2026-12-25, seed 1, confirmed on
    seeds 1 to 4) found the floor's p99 rising slowly to about 8 s and then breaking within about
    10 % of the rate, where recompute feeds back on itself: p50 jumps from 0.06 s to 3.3 s. A p99
    of 4 to 5 s comes at 2.2 to 3.2 judged requests a second an engine and a working set of 1.0
    to 1.1 times G3, against 5.0 requests a second for Scout's 145 at H = 0: today's calibration
    lets an engine take about twice the requests a second a steady state can. Calibration should
    therefore be done at the steady-state start of 6.4, report requests a second and the working
    set over G3 beside `sessions_copy` (whose value depends on the history's convention), and
    keep headroom from the knee so that no seed falls off it. Below the knee the p99 is set by
    the giant prompts, not by how busy the engine is (busy 18 to 27 %).
  - **[Decided 2026-12-28]** At the steady state the rule above is not used: its p99 is the giant
    prompts', 4 to 6.5 s by seed well below the knee, so α·T = 2.0 s is met at no useful load.
    `sessions_copy` is **0.85 of the knee** (the margin **[WG]**, 0.85 until it is set), the knee
    N_knee the lowest rate at which the pooled floor's p50 more than doubles over its value at low
    load, and no seed of 48 past its own knee. The floor's p99, requests a second, and the working
    set over G3 are reported beside it. A case switches to the steady state with the paired gates
    (7.3): under the absolute SLA ideal storage would fail it. Until then a case keeps the rule
    above at H = 0, over 48 seeds pooled.
- **The compute constants** (a, b, c, and decode) define the workload: they set how long a
  request computes between its I/Os, and where storage breaks even with recompute.
  - The break-even bandwidth scales with them. Under the interim constants it is 33.5 GB/s a node
    at the median of loaded bytes without queueing, and between 84 and 112 GB/s with queueing.
  - They must be measured for each case: prefill times of its model on its accelerator under
    vLLM, over a grid of new tokens and context length, fitted to a, b, and c. The same runs would
    settle whether prefills run one at a time.
- **The tiers' sizes and `slots`** are fixed by the working group **[WG]** (§2).

## 10. Fidelity

**Two links**, judged by `kit/heldout.py` with every side holding the same sessions:
1. *The abstract against the generator:* does the abstract express the generator?
2. *The generator against the corpus:* does a tree, its events drawn, give that session's own
   requests?

**The measures:**
- the count of requests;
- the chunks loaded from and stored to G3;
- the distribution of each request's loads and stores, judged by W1 at most 10 % of the mean and
  KS D at most 0.05.

**The verdict** is each case's (its `BENCHMARK_DESIGN.md`), to be rerun on the steady-state
start (6.4) over at least 8 seeds before that start replaces today's. Held out, the generator
fails (4.1).

**The bands.** **[Proposed]** Set each band between two objective limits, rather than by choice:
- *the noise below it:* the same sessions with their events drawn again. A band tighter than
  that fails a perfect generator.
- *the consequence above it:* how far an error of that size moves the storage's verdict. A looser
  band lets the error move the verdict as much as a change of seed does.

For the bytes loaded both limits are near 5 %, so the bytes each tier is asked for deserve the
tightest band. Today's bands are looser than that: the count bands' "2 sd" is about 3.5 times
looser than a test of the means, and the generator differs from the corpus by D 0.045, against
0.017 between two draws of its events.

## 11. Threats to validity

- **One corpus.** 393 sessions of one agent (Claude Code), whose prompts were sized by Claude's
  tokenizer and context, are served here by another model (Scout, in the use case). Generalising to other agents or
  users is not claimed (4.1). More corpora are sought (`README.md`, "please send us yours").
- **Content another agent sent, in part.** The corpus sends 13 % of its new chunks a second time
  past what a request keeps of its own group. The sub-agents' openings (4.6) are modelled. Not
  modelled: a helper repeating an earlier helper of its kind (the corpus names no kind), and a
  sub-agent's later requests that extend the main agent's prompts (the main conversation going on
  under a sub-agent's label, inferred from block ids). The second is the largest share; regrouping
  requests by which prompt they extend undershot in scratch, so the trace's labels are kept.
- **Sessions outlive the window.** Half the corpus's sessions last over 2.8 h and a tenth over
  47 h, with idle gaps of hours; 52 % of the corpus's new blocks come after a session's seventh
  hour, which a run never issues. A session resumed after a long idle, its context long gone from
  every tier, is absent from the demand (6.4's steady state, below, has the same root).
- **The human label is inferred** by a classifier that is right 89 % of the time [2].
- **The compute constants** are each case's, and interim until measured (§3, §9). Every zero
  point and the calibration depend on them.
- **One prefill at a time** is an assumption about vLLM's scheduler (§5).
- **Untraced at scale.** No capture exists of LMCache with TP > 1. The traced calls are from a
  small model on an 8 GB GPU.
- **The criteria's evidence is from replays,** with a simple storage model, not from real systems
  (7.3).
- **No steady state yet.** The current H = 0 is non-stationary, and even two hours of history
  leave the population young and the load understated (6.3). The remedy (6.4) matches a full
  walk of a 6-hour population, but that population still lacks the 39 % of sessions longer than
  6 hours, so the true steady state is heavier still; reaching it needs the demand's state drawn
  directly.
- **The system under test's media start fresh.** Datagen writes files without the churn of a long
  history. For 48 MiB files written whole, filesystem fragmentation is a trivial skew; a fresh SSD
  is not, since it writes faster than one in steady state, in the system's favour. **[Proposed]**
  **[WG]** a rule to precondition a device that holds only the benchmark's data, as SNIA's
  solid-state performance test does (`WGRulesToDo.md`), and W's own turnover (6.4).
- **A cache that counts use** may keep files the reset wrote, so the reread in order of last read
  (6.4) brings it close to the known state, not exactly to it.
- **Engines share storage.** Their delays are correlated, so pooling engines overstates the
  confidence about the storage's own variance (7.1).

## References

[1] SemiAnalysis, `semianalysisai/cc-traces-weka-062126`, Hugging Face, published
    2026-06-21 (revision 23f152f6), its card titled "CC Traces — Weka, With Subagents, v7 only
    (Jun 21 2026)". The card's licence is Apache-2.0, checked 2026-12-22. It contains 393
    Claude Code sessions, 98,827 model requests, with timestamps, think times, reply lengths,
    and each prompt's 64-token KV blocks as hash ids. It is the dataset of SemiAnalysis's AgentX
    v1.0 benchmark, part of InferenceX. SemiAnalysis describes the sessions as opt-in, with the
    prompts, code, and tool arguments and results removed. That description, and the name
    AgentX, are from SemiAnalysis's announcement and its benchmark pages, not from the card, so
    they should be read in the original before being quoted.
[2] SemiAnalysis, `semianalysisai/cc-traces-0`, Hugging Face, 2026-04-16 (revision 4229631),
    `data/train.jsonl`. It has Claude Code sessions with tool results marked, so human and tool
    turns can be labelled. **No licence is stated:** there is no card and no licence tag
    (checked 2026-12-22). It is used only to fit the wait classifier's bin labels, and is not
    redistributed. Its permission must be settled before publication.
[3] J. Nielsen, *Usability Engineering*, Academic Press, 1993, ch. 5 (the 0.1, 1, and 10 s
    limits), drawing on R. B. Miller, "Response time in man-computer conversational
    transactions", AFIPS Fall Joint Computer Conference, 1968.
[4] A. M. Law, *Simulation Modeling and Analysis*, 5th ed., McGraw-Hill, 2015: common random
    numbers (variance reduction), and the initial transient and warm-up deletion;
    P. D. Welch, "The statistical analysis of simulation results", in *The Computer Performance
    Modeling Handbook*, Academic Press, 1983.
[5] S. M. Ross, *Stochastic Processes*, 2nd ed., Wiley, 1996, ch. 3: renewal theory, the
    equilibrium distribution of age and residual life.
[6] V. J. Reddi et al., "MLPerf Inference Benchmark", ISCA 2020; the MLPerf Inference rules for
    the LLM latency bounds and the early-stopping criterion (to be read in their current
    official text before being cited for a number).
[7] Meta, Llama 4 Scout (Llama-4-Scout-17B-16E), model card and configuration, 2025.
[8] R. Jain, *The Art of Computer Systems Performance Analysis*, Wiley, 1991: experimental design
    and the comparison of systems.
[9] W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with
    PagedAttention" (vLLM), SOSP 2023; LMCache, source at 0.5.5 (`github.com/LMCache/LMCache`),
    with its paper to be identified and cited.
