# Trace of the real server behind ~~`lmcache_local_disk`~~ this mechanism (2026-10-02; captured again 2026-11-05)

**Retired 2026-11-14** (`DESIGN_REVIEW.md` §3.99, the addendum "The slot model retired"; brief item
72 (7)): the slot-model abstract `lmcache_local_disk` (`keep` and `retain` drawn, no timeline) and
its four cases, `sharegpt-chat`, `agentx`, `agentx-odirect`, and `chat-64-slots`, are gone; the
mechanism's abstract is `lmcache_local_disk_tiered` (below, the last section), now run by `aeiou
run`. The captures the cases held are kept as the kit's evidence, `kit/captures/<case>/<capture>/`,
outside the catalog: no pair is judged, and each capture's `capture.toml` records the pair it was
judged as against the retired abstract. Each fit the cases ran is beside them as `fitted.json` (a
case's `params.json` was `kit/captures/<case>/fitted.json`, a capture's `fitted.params.json` its
`fitted.json`; renamed so that no parameter file names an abstract that is gone). The kit is
whole: `fit.py` and `agentx.py fit` still write parameters of the retired abstract, which
`git show 274b578:workloads/kvcache/lmcache-local-disk/lmcache_local_disk.ast.json` gives. The
text below is as it was, its paths moved; a dry run of the retired abstract is struck.

## Characteristics

Both abstracts, `lmcache_local_disk_tiered` (G3 alone) and `lmcache_local_disk_tiered_g4` (G3 and
G4), as of 2026-12-04 (contract 0.37); the cases give their own numbers.

- *Files.* A chunk (256 tokens of every layer's KV) is one file a KV rank (`tp × pp`, `pp` under
  MLA), `chunk_bytes` divided among them, no header: 32 MiB at Llama 3.1 8B and TP 1, 6 MiB at
  Llama-4-Scout and TP 8. G3 is one flat directory a LMCache server (`kv/SERVER/`, private by its
  names); G4 one flat directory, `kv4/`, the same names on every server (shared). Names are
  content hashes, so placement in the namespace is random; every call is a whole file.
- *Calls.* A store: `stat` (absent), `open` `NAME.tmp` `O_WRONLY|O_CREAT|O_TRUNC`, one `write`,
  `close`, `rename` to `NAME.data`. A load: `open` `O_RDONLY`, one `read`, `close`. A lookup: a
  `stat` of every key past G2's hit, in every adapter. An eviction: `unlink`s in batches of 20 %
  of the tier's files when it is at 0.8 of its capacity, checked every second. No `fsync`, no
  listing, no `O_DIRECT`.
- *Mix.* Read-mostly (0.88 to 0.94 of the bytes read), metadata-heavy (4 to 6 metadata calls a
  `read` or `write`, about half of them `stat`s), every file read one this run wrote, nearly every
  read a re-read, the reads skewed; one `mkdir` a G3 directory at the start.
- *Concurrency.* A node's copies (`max(1, gpus_node div (tp × pp))`), each with `sessions_copy`
  sessions and their sub-agents as lanes of one timeline, `slots` requests at once an engine,
  ~~each prefill as if alone~~ one prefill at a time an engine (a `prefill` resource, since
  2026-12-04: vLLM's chunked prefill when the engine is prefill-bound);
  each adapter's lookups, loads, and stores on its own `store_lanes` (4) workers, its unlinks on
  `evict_lanes` (4). A load point (brief item 83 (i), stage 4): sessions arrive uniformly over
  [−H, W + M] on the demand clock, `sessions_copy × (H + W + M) ÷ life_s` a copy, about
  `sessions_copy` of them alive at W; no step starts at or past W + M; the requests whose start
  lies in [W, W + M] are judged. H is 0 until the state at time zero is made (stage 5).
- *Time.* A session is turns of steps: a step one request, its compute (prefill of the tokens it
  adds and of the stored tokens no tier found, decode of its reply; P3's interim constants), and
  the gap after it, a tool's time, or at a turn's end the human's think time.
- *Scaled by* `--replicas` (copies of the model), `sessions_copy`, the tier sizes (`g1_bytes` to
  `g4_bytes`), the model (`chunk_bytes`, `tp`, `pp`, `mla`, G1's per-token bytes).
  *The smallest G4 (2026-12-29):* give `g4_bytes` at least five times the chunks a server stores in any
  one second, 20,000 × `chunk_bytes` for one prompt of a million tokens. An adapter evicts once a
  second, down from 0.8 of its capacity, so only a fifth of it is sure to be free in between. A chunk
  G4's books have no room for is written all the same (G3 drops it), but `count` leaves it out of
  `g4_stores` and nothing ever unlinks it, so the files can pass `g4_bytes`. In dry runs of
  `agentx-tiered-g4` at seeds 1 to 3 the count was the writes from 6,000 chunks (201 GB) up, and
  0.04 to 3.4 % below them at 4,000; the case has 228,881. Which of the two rules is LMCache's when
  an adapter is full has not been read in its source.
- *Started* at time zero from the history `history_s` walked before it, never issued; with
  `history_cache_s` and `history_full_s` (built 2026-12-26, off by default) from a steady state:
  the oldest history the demand's time alone, then the caches' work alone, then the last stretch
  in full ([`BENCHMARK_DESIGN.md`](BENCHMARK_DESIGN.md) §6.4).

The category's README, [`../README.md`](../README.md), places it among the KV mechanisms, and
[`CATALOG.md`](../../CATALOG.md) gives each case's measured attributes. How and why the workload is
built, the demand, the load and its steady state, what is judged, the calibration, and the
threats to validity, is [`BENCHMARK_DESIGN.md`](BENCHMARK_DESIGN.md); each use case adds its own.

## Fidelity

**Kind.** Three cases, all `unsettled`, each at 1 replica: `agentx-tiered`, `agentx-tiered-g4`,
~~`agentx-scout-h100`~~ `agentx-scout-b200` (the H100 case retired 2026-12-04). No example or use case.

**Evidence.**
- *Traced:* the calls on a chunk file, from an `strace` capture of LMCache 0.5.5's multi-process
  server with two `fs_native` adapters under vLLM 0.30.0 and the AgentX replay (2026-11-22,
  Qwen2.5-0.5B on an 8 GB GPU, the KV passed through shared memory because CUDA's interprocess
  sharing fails under WSL2; `kit/captures/agentx-mp/replay-two-adapters-strace`, below); two
  such servers on one directory (2026-11-29, `kit/captures/agentx-mp/two-servers`); the same rig
  with loads delayed (2026-11-27 to 29, `kit/captures/agentx-mp/read-delay`, `DESIGN_REVIEW.md`
  §3.100, "The throttled capture"). None of them is a pair judged by `aeiou-trace compare`: no
  abstract was fitted to their counts.
- *Read from source, not traced:* vLLM 0.30.0's scheduler parking a request while its KV loads and
  admitting others (2026-11-27); LMCache 0.5.5's lookup rule, its load rule (every chunk of the
  hit G2 lacks, the GPU's own included), the load all or nothing by G2's room, the loads only
  after every adapter's lookup (2026-11-23); the behaviour of one adapter alone (captured with
  two); G1 under vLLM's hybrid allocator (brief item 85, E6).
- *Fitted:* the session generator, to SemiAnalysis's AgentX corpus (393 Claude Code sessions). **Since
  2026-12-19 a session is one of the corpus's session trees taken whole** (brief item 74; `kit/trees.py
  fit`, `kit/trees.fit.json`; `DESIGN_REVIEW.md` §3.100, "Item 74's session trees, step 3, built"): the main
  agent, its sub-agents, and the helpers of either, with each one's requests, irregular steps, and what
  waits for what; its waits, replies, growth, and places drawn. The abstract against the generator at
  Scout's load point, 12 seeds the library was not chosen on: requests +1.0 %, G3's chunks loaded −1.8 % and
  stored +1.3 %, each request's loads W1 2.9 % of the mean, D 0.012, every band held. A wait is a human's by
  the classifier below: 16.2 % of the generator's main-agent waits, 18.6 % of the corpus's (not the helpers':
  0.9 % of main-agent waits, in both, are timed from a helper's end, and timed from the main and
  sub-agents' ends alone the shares are 16.6 and 18.8 %, 2026-12-21). ~~The figures
  against the corpus and held out are being measured again (item 74's steps 4 and 5)~~ Judged by the
  case's tolerance file at Scout's point, 145 sessions a copy, seeds 1 to 12 (2026-12-21, item 74's
  step 5; `cases/agentx-scout-b200/point.verdict.json`): **the generator holds against the corpus's own
  sessions on every measure for the first time** (requests −0.3 %, G3's chunks loaded +4.5 % and stored
  +4.5 %, each request's loads W1 6.3 % of the mean and D 0.035, its stores W1 7.7 % and D 0.041); ~~the
  abstract against the generator is outside on one measure, each request's loads D 0.0519 against 0.05
  (W1 9.7 %), every count inside, and on fresh seeds 13 to 24 holds on every measure (W1 1.9 %, D 0.016;
  24 seeds pooled W1 5.3 %, D 0.026), so seeds 1 to 12 drew apart~~ the abstract against the generator
  was outside on one measure, each request's loads D 0.0519 against 0.05, because the sides drew
  different sessions. **Since the same day every side holds the same sessions** (`kit/heldout.py point
  --match`: each session's arrival and tree the abstract's at the seed, the corpus's session of that
  place, tree k being session k), and the verdict holds on every measure: the abstract against the
  generator requests +0.5 %, G3's chunks loaded +2.3 % and stored +1.0 %, each request's loads W1 2.6 %
  and D 0.012 (seeds 13 to 24: W1 6.3 %, D 0.042; 24 pooled: W1 2.0 %, D 0.019); the generator against
  the corpus requests +3.6 %, loaded +0.4 % and stored +6.0 % (band 7 %), each request's loads W1 8.6 %
  and D 0.038, its stores W1 6.0 % and D 0.033. The second link now asks whether a session's tree, its
  events drawn, gives that session's own requests, and no longer which sessions each side drew; whether
  the fit carries to other sessions is the held-out check's. Held out, each half's fit against the
  other half over 24 seeds, outside both ways (each request's loads W1 15.2 and 18.6 %, requests +33.6
  and −23.2 %), and the corpus's two halves are as far apart (requests +28.0 %, loads W1 11.7 %, D
  0.067): 393 sessions do not split into halves alike, so the claim is that the generator reproduces
  these 393 sessions, not that it carries to others. **Since 2026-12-28** (a main agent's waits in two
  modes, `DESIGN_REVIEW.md` §3.100, "Item 74: a main agent's waits in two modes"; its growth by its
  request's index and a sub-agent's opening from its sibling's, "Item 74: the generator's stores bias,
  found", built on `item74-two-mode-wip`), the case's verdict rewritten, seeds 1 to 12: both links hold
  on every measure, the abstract against the generator requests +0.8 %, loaded +1.6 %, stored +0.3 %,
  each request's loads W1 1.3 % and D 0.017; the generator against the corpus requests +3.3 %, loaded
  +1.9 % and stored +4.4 %, each request's loads W1 6.8 % and D 0.044, its stores W1 5.9 % and D 0.019.
  At the 6 h steady state (brief item 97 (b), off by default, 24 seeds) the second link holds (stored
  +5.5 %, bootstrap −2.0 % to +9.1 %; before these changes +22.4 %, outside) and the first fails on
  G3's stores alone, +8.3 % against 7 %, as it did before them; a full positional match of the
  generator's draws to the abstract's, which would judge the first link on equal demand, is proposed
  ("Item 74: the build judged"). Those that follow are of
  the generator it replaced (
  `kit/agentx.py sessions`, `kit/sessions.fit.json`); since 2026-12-04 its timing too, each main
  agent's gap labelled a human's or a tool's by a classifier on the gap alone trained on the
  labelled `cc-traces-0` corpus (`kit/gaps.py`, `kit/gaps.json`: 89 % right on held-out
  sessions, a human input found 62 % of the time and right 74 % of the time when called human;
  the boundary falls at 10^1.5 s), think time, tool time, ~~and steps a turn~~ and a human's
  share, by the band of the prompt before the gap (since 2026-12-05, item 83 (e): the corpus's gap
  grows with the context), from `062126` so labelled; ~~a class's per-session draws its values,
  not a table on the shared grid (item 83 (e))~~ since 2026-12-09 a class's sessions' rows, one
  drawn whole (main requests, sub-agents, batches, their shared prefix, and the session's pace: its
  mean reply and its gaps' geometric mean, divided out of the reply and gap tables), the main
  agent's opening by the position of its request (a session's first reply 0.16 of its mean, the
  gap before its second request 0.07 of its gaps'), and a batch synchronous by its size (0.87 of
  single sub-agents to 0.27 of six or more). `life_s` from the same corpus (`kit/agentx.py
  life`). Held out (brief item 71) by `kit/heldout.py`: the generator fitted to each half of the
  corpus against the other half's sessions replayed on an engine, chunk reads and writes under
  the pool model (since 2026-12-05). The whole fit on the whole corpus, 12 seeds: reads ~~−15 ± 20 %
  (6M tokens), +12 ± 15 % (12M), −13 ± 20 % on the ramp; ramp writes −4 ± 4 %, held out −1 ± 5 %
  and −3 ± 5 %; steady writes +13 ± 7 %~~ −22 ± 18 % (6M tokens), −0 ± 14 % (12M), −6 ± 22 % on
  the ramp; ramp writes −2 ± 4 %, held out −0 ± 5 % and −1 ± 5 %; steady writes +14 ± 8 % (since
  2026-12-07, the generator's pools each agent's own as the abstract's), a stated band (the generator's median session is 8,050 s
  against the corpus's 10,135 s, so steady runs start more sessions); reads still not carried
  between halves (the odd half's fit on the even half ~~−66 % and −67 %~~ −68 % and −62 %: a few huge
  sessions on one side). The abstract against that generator at Scout's load point (brief item 74,
  2026-12-07, `kit/heldout.py point`, 12 seeds, a seed's counts by its own demand): G3's chunks
  loaded +0.6 ± 4.4 % and stored −0.2 ± 2.4 %. Judged by the case's tolerance file (brief item
  74's step 3, `cases/agentx-scout-b200/point.tolerances.json`, `kit/heldout.py judge`, the verdict
  `point.verdict.json`): the abstract holds against the generator on every measure; the generator
  is **outside** against the corpus's own sessions on the same engine, ~~G3's stores +22.8 % against
  ±7 % and each request's loads and stores by their distributions (loads +17.5 %, inside two
  standard deviations), about 8 points of the stores the corpus's reuse of prompts across agents,
  which the generator forbids; being chased~~ ~~since the main agent's shared prefix and prefix
  breaks (2026-12-08) by less: G3's stores +8.5 % against ±7 % (bootstrap −3.2 % to +15.5 %), loads
  +3.6 % inside two standard deviations, and each request's loads (W1 11.4 % of the mean, D 0.065)
  and stores (W1 14.0 %, D 0.030 within 0.05) against W1 10 % and D 0.05; the abstract against the
  generator holds (loads −1.4 %, stores −0.7 %)~~ ~~since the second prompt's fix (2026-12-09, at
  160 sessions a copy) only on each request's distributions, its loads (W1 12.6 % of the mean, D
  0.053) and stores (W1 10.1 %, D 0.033) against W1 10 % and D 0.05; every count inside (G3's
  stores +2.0 %, bootstrap −8.3 % to +7.5 %, loads −1.8 %); the abstract against the generator
  holds (loads +1.3 %, stores +0.0 %)~~ since a session's traits are drawn together with its pace
  (2026-12-09, at 190 sessions a copy) only on each request's loads (W1 14.0 % of the mean, D
  0.057, against W1 10 % and D 0.05; 12.1 % at 160), sub-agent steps 6+ loading about half again
  the corpus's at equal prompts and main step 21+ 16 % of the window against 23 %; every count
  inside (G3's loads −8.4 %, bootstrap −13.5 % to −0.7 %; stores −6.4 %) and each request's stores
  inside (W1 7.9 %); the abstract against the generator holds (loads +0.6 %, stores −1.5 %). The D
  bound sits below the corpus's own noise: two halves of it differ by D 0.066.
- *Estimated, not measured:* a request's compute, P3's prefill and decode constants for Scout on
  ~~eight H100s~~ eight B200s in FP8 (since 2026-12-04; the two `agentx-tiered` cases keep the
  H100's) from a roofline (`compute_interim` 1), until a capture calibrates them; no measurement of
  Scout on B200 was found published (`DESIGN_REVIEW.md` §3.100, "Scout's variance, and the case
  moved to B200"). The in-process connector's captures
  (2026-10-02 to 11-06, `kit/captures/`) are evidence of the retired form only; its tiers were
  held to LMCache's `LRUEvictionPolicy` request by request, and that was not repeated for this form.

**Matches.**
- The store, load, lookup, and eviction calls above and their workers (four an adapter, each
  adapter its own): the 2026-11-22 capture; held in a dry run by `builder/tests/test_trace.py`
  (`test_kv_tiered_g4_calls_on_a_chunk_file_are_the_native_adapters`).
- A chunk written to all lower tiers at once: every chunk G2 newly took is stored in each
  adapter that lacks it, G3 and (in `_g4`) G4, each on its own workers (`submit`), as the
  capture shows (an adapter's first store of a chunk within 10 ms of the other's).
- A lookup asks every adapter whatever the other answers; a load from G3 before G4, nothing
  promoted: the capture. On shared G4 (contract 0.34) a server whose `stat` finds the file
  writes nothing: the two-server capture; a load answered `ENOENT` (another server unlinked
  it) ends the hit there: read from the source, no delete racing a load having been captured.
  The same on G3 since 2026-12-29 (GitHub issue 4; until then the run ended there): this server's
  own eviction may unlink a chunk between its lookup and its load, since 0.5.5's L2 eviction passes
  over no locked key (`eviction_controller.py`) and a failed load trims the hit to the leading run
  (`prefetch_controller.py`): source, not traced; held by `runner/aeiou/tests/fed.rs`
  (`a_g3_chunk_gone_before_its_load_shortens_the_hit`).
- A chunk is no victim of G3 or G4 while its store is queued or running (2026-12-29, RC3; until
  then a run whose stores fell behind G3's turnover ended on the `unlink` of a file not yet
  there): a key enters 0.5.5's LRU when its store completes (`native_connector_l2_adapter.py`,
  `_demux_loop`, to `eviction_policy/lru.py`): source, not traced; the runner's rule under run
  order, held by `runner/aeiou/tests/fed.rs` (`no_g3_chunk_is_unlinked_before_its_store_has_run`).
  **Not matched:** the server counts a chunk's bytes, and gives it its place in the LRU, at that
  completion too, where the books do both at its submission, so with stores in flight an adapter
  here reaches 0.8 of its capacity sooner.
- A wait of the demand (a think time, a tool's, a sub-agent's delay) is cut at W + M (2026-12-29,
  GitHub issue 3): no step starts past it, so nothing issued or judged differs, and the run ends
  with the requests in flight instead of days later.
- Scheduling that responds to storage: `order: "run"` on the timeline (contract 0.30), so the
  order of the events on the shared cache state follows the run's completions, as vLLM's
  scheduler reorders; the rig showed its own order and stores following the loads' speed at two
  and four sessions (the throttled capture).

**Reproducibility.** The demand (sessions, arrivals, prompts and their keys, replies, think and
tool times) is a function of the abstract, its parameters, the seed, and the replicas, and is
fingerprinted: ~~`625f8b5e2e2c5331` for all three cases at seed 1 and one replica (2026-12-02,
`DESIGN_REVIEW.md` §3.100, "Item 87: the group statement")~~ since stage 4 (2026-12-04,
`DESIGN_REVIEW.md` §3.100, "Stage 4, built") ~~`60e7a718e0ca2d3b` for `agentx-scout-h100` (13 sessions a copy) and `82bf35b206736a5d` for both
agentx-tiered cases (40)~~ since contract 0.40's sites and the B200 case (2026-12-04)
~~`3e4e6fda16a3fb5f` for `agentx-scout-b200` (160 sessions a copy) and `0f49020058fa858e` for both
agentx-tiered cases (40)~~ since item 71's held-out rerun fixed the fit's tables (2026-12-04)
~~`fdc24c1e9b492b5a` for `agentx-scout-b200` (140 sessions a copy) and `c6d67d47927fcb8b` for both
agentx-tiered cases (40)~~ since item 83 (e) (2026-12-05) ~~`3df0395e37792767` for
`agentx-scout-b200` (140 sessions a copy) and `984fcfff5e16e943` for both agentx-tiered cases (40)~~
since the main agent's shared prefix and prefix breaks (2026-12-08, brief item 74)
~~`bbf9a96992e9aa6e` for `agentx-scout-b200` (120 sessions a copy) and `f8066dfa8c321d9d` for both
agentx-tiered cases (40)~~ since sessions are drawn as whole corpus trees (2026-12-21, brief item
74) ~~`d8336d06cccfc123` for `agentx-scout-b200` (145 sessions a copy) and `25982de704b94efa` for
both agentx-tiered cases (40)~~ since a main agent's waits come in two modes, its growth falls by its
request's index, and a sub-agent opens with its sibling's prompt (2026-12-28, brief item 74)
~~`41548fa4cd662015`~~ `5b3806ddaa4308e9` for `agentx-scout-b200` (~~145~~ 175 sessions a copy, by 48 seeds pooled, 2026-12-29) and `decd46145c71ad8d` for both
agentx-tiered cases (40) at seed 1 and one replica. The ops follow the run; the plan a
dry run gives with no log (what storage that answers at once would be asked) repeats exactly.
Across seeds every case's `shape.json` has `stable = false`, ~~`read_share`, `metadata`, and `skew`
moving~~ ~~`read_share` moving in Scout's~~ `read_share` and `skew` moving in Scout's (2026-12-28), and
`read_share`, `metadata`, `reread`, and `skew` in both agentx-tiered cases' (2026-12-21, again
2026-12-28). How much an `aeiou run`'s ops vary from run to run on one system has not been measured.

**Comparability.** Demand-level: every system under test is asked the same demand (`aeiou run
--expect-demand`), `aeiou run` needs `--results PREFIX` and writes each lane's clocks and the
storage's answers in the run's directory, and `aeiou dry-run --order RUN` fed that log reproduces the run's ops and
fingerprint. The gate after the run judges every `stat`, `open`, `unlink`, and `rename` answer
against every host's changes of names: an answer no order of the calls explains, stale past
`--stale-window` (default 60 s), makes the run invalid, a chunk found missing on a private G3
among them (`runner/REFERENCE.md` §2). The abstracts declare no backend, so CLOSED is `sync`.

**Limits.**
- Every case is `unsettled`; neither tiered case is held to a capture judged by compare.
- The load rule (5.6 times the reads of the in-process form), one adapter alone, the default
  (CUDA) transfer mode, and `fs_native`'s `O_DIRECT` option are not traced; an adapter's unlinks
  run on eviction lanes of their own, not its workers.
- Not built or not measured: an engine of TP > 1 against a capture (a chunk's rank files are
  counted, stored, and evicted together, a stated assumption), LMCache's layer-wise mode, what an
  engine holds derived from its pool (brief item 83 (c)), MoE lockstep, a run at a case's size
  (the plan at seed 1 ran 51.9 hours of planned time when measured 2026-11-23), a run on several
  real hosts, ~~the WG's operating point and ramp (40 sessions on 16 slots is the scratch port's
  load; item 74), and the score by load point at an SLA (brief item 83 (i))~~ the WG's threshold,
  α, W, M, and H (the Scout case's are placeholders: T 4.0 s, α 0.5, W and M 1,800 s, H 0), ~~the
  state at time zero (stage 5), and the report's remaining fields (stage 6)~~ (both built
  2026-12-04), ~~the turns' latencies (a turn is several steps of the session's loop; a measured
  group over it means restructuring that loop, which moves the demand), and the count of "G2 has
  no room" with the tokens recomputed (a counter statement, deferred; recompute's time is
  reported)~~ (both built the same day, contract 0.39, no draw moved: the measured group `turn`,
  from a human's input to the first token of the turn's last request, a turn the cut at W + M
  leaves open reported and not counted; the counts `requests`, `recompute_tokens`, and
  `g2_no_room`; since 2026-12-07 each adapter's chunks loaded and stored, `g3_loads` and
  `g3_stores`, and `g4_loads` and `g4_stores` in the G4 abstract, brief item 74's, no draw
  moved). The agentx-tiered
  cases keep 40 sessions a copy on 16 slots, saturated on the interim compute. ~~The Scout case's
  13 sessions a copy at one seed~~ The Scout case's load point is `sessions_copy` ~~160~~ ~~140~~ ~~120~~ ~~160~~ ~~190~~ 175 on B200,
  calibrated over ~~twelve~~ forty-eight seeds pooled (brief item 90, 2026-12-04; ~~120 since the prefix breaks,
  2026-12-08, a re-send's whole prefill holding the engine's one prefill~~ ~~160 since the second
  prompt's fix, 2026-12-09~~ ~~190 since a session's traits are drawn together, 2026-12-09~~ 175 since
  2026-12-29, over forty-eight seeds, the case's `README.md` giving its history).
- **On a real engine (brief item 99, 2026-12-29; not yet run).** `kit/B200.md` is the recipe for
  a B200 node, `kit/b200.sh` its hands-off driver, and `kit/b200_load.py` the load client: the
  case's sessions (`heldout.point_sessions`, the abstract's own at a seed) sent to vLLM with
  LMCache, each request's time to first token measured, closed-loop on the engine; the compute
  constants measured in place of the roofline; G1 read from vLLM's log; every engine run traced
  with eBPF. Shipped in the release tarball.
- ~~A request's service time is the corpus's measured time, not a model of prefill and decode; a
  miss costs no GPU time~~ A request's compute is P3's interim curve, prefill ~~as if alone~~ one
  request at a time an engine (since 2026-12-04; never slowed by the decodes it shares a step with)
  and decode a fixed time a token at a full batch; G1 holds a running request's whole window of the
  local layers with its blocks (since 2026-12-04, in place of a window reserved for every slot),
  whatever the request's length, and keeps the window's blocks as unheld entries after it;
  G2's room is the plan's at the request's instant. The classifier's labels are 89 % right on
  `cc-traces-0`, and `062126`'s tool gaps are 2.3 times `cc-traces-0`'s, of unknown cause.

## The ShareGPT capture of the retired form (2026-10-02; captured again 2026-11-05)

`ABSTRACTS.md` §11, row 8: vLLM with LMCache's local-disk backend on the loopback NFS mount
of `runner/REFERENCE.md` §7, under a replay of public chat conversations (`replay.py`, ShareGPT).
What was read off the trace is in `ABSTRACTS.md` §8 and `DESIGN_REVIEW.md` §3.51 (the call
sequence, from the synthetic load of `chat.py`) and §3.56 (the replay and the distributions).

Versions: Python 3.12, vLLM 0.30.0, LMCache 0.5.5, torch 2.13.0; one 8 GB GPU. The model is
`Qwen/Qwen2.5-0.5B-Instruct` (24 layers, 2 KV heads of 64, bf16: 12,288 bytes of KV per
token, so a 256-token chunk is 3,145,728 bytes).

```
export PYTHONHASHSEED=0 KV_BYTES=100663296     # from this directory; lmcache.yaml's local_disk, /mnt/aeiou-nfs/kv, is the directory under test
S=ebpf; C=kit/captures/sharegpt-chat/2026-11-05      # or S=strace; C=kit/captures/sharegpt-chat/2026-11-05-strace
# --accept fault-around: LMCache maps no file of the store (CAPTURE.md, "The eBPF source")
mkdir /mnt/aeiou-nfs/kv
aeiou-trace capture --source $S --accept fault-around --root /mnt/aeiou-nfs/kv -o /local/cap -- sh kit/serve.sh > serve.log 2>&1 &
python kit/replay.py ShareGPT_V3_unfiltered_cleaned_split.json --requests 300 --active 8 \
    > $C/replay.log                                                # once /health answers
kill -TERM %1; wait            # the capture's SIGTERM reaches the server; the record says it was interrupted
aeiou-trace metrics /local/cap/trace.txt --root /mnt/aeiou-nfs --metrics-block 4096 -o $C/trace.metrics.json
cp /local/cap/capture.json $C/trace.capture.json
grep "Inference Engine computed" serve.log > $C/lmcache.log        # the server's output, colors stripped
python kit/fit.py $C/replay.log $C/lmcache.log --set chunk_bytes=3145728 \
    --set prefill_per_token=40000 --set decode_per_token=12000000 --set prefill_step=8192 \
    --set 'sys_pop={"zipf": {"s": 1.1}}' -o kit/captures/sharegpt-chat/fitted.json   # not fitted: the replay does not measure them
# retired 2026-11-14: aeiou dry-run lmcache_local_disk.ast.json --replicas 1 \
#    --params-file kit/captures/sharegpt-chat/fitted.json --metrics-json abstract.metrics.json
```

- The capture of 2026-11-05 under each source gives the 2026-10-02 strace capture's counts
  and bytes exactly (6,753 calls on the store, 2,375,024,640 bytes read, 1,163,919,360
  written; 755 chunks loaded and 370 stored), the model's replies byte for byte the same,
  and `fit.py` on either capture's logs gives `params.json`'s values; the two sources differ
  only in what the threads' timing orders. LMCache 0.5.5's local-disk backend reads and writes
  with plain calls from a thread pool: no `io_uring` request of the store, the only ring
  libuv's in the API server (939 `IORING_OP_EPOLL_CTL`; `DESIGN_REVIEW.md` §3.98, note of 2026-11-05). The 2026-10-02 capture's raw trace was
  not retained; that capture was under `strace -f -yy` directly, its root `/mnt/nfs`.

- `kit/replay.py` sends the users' turns of ShareGPT (the file vLLM's own benchmarks use,
  672,837,942 bytes, SHA-256 `35f0e213…f6479ba4`; its parts joined back into 50,142 whole
  conversations) and asks for replies of the dataset's lengths. The dataset has no
  timestamps: 8 conversations are open and are served in turn, a load parameter. Its
  docstring has the rest. `chat.py` is the synthetic load the call sequence was first
  traced with; `replay.py` takes its system prompts from it.

- `KV_BYTES` limits vLLM's own KV memory (96 MiB here, ~~7,800~~ 8,192 tokens, vLLM's log 2026-10-08). Without a limit the
  engine keeps every conversation of a small load in GPU memory and LMCache is never read.
- `serve.sh` sets `VLLM_USE_FLASHINFER_SAMPLER=0`: that sampler compiles its kernels at
  first use and needs the CUDA compiler, which a machine with only the driver lacks.
- ~~`%network` is left out: the server's HTTP and IPC traffic would be most of the trace.~~
  The capture traces it (2026-11-05; `aeiou-trace capture`'s set has `%network`, for descriptors passed over sockets); `metrics` counts only the calls under `--root`.
- LMCache's log (`Stored … tokens`, `Retrieved … tokens`, `LMCache hit tokens: …, need to
  load: …`) gives per request what the trace gives per file.

The case `sharegpt-chat`: its `params.json` is `kit/fit.py` on the capture's two logs: `replay.log`
(the load's line per request, with the server's `usage` figures) and `lmcache.log` (LMCache's
line per request, which has what the engine still held). The lengths and the share of new
conversations come from the first, `keep` from the second. `builder/tests/test_trace.py` repeats
the fit.

The wire counts in `ABSTRACTS.md` §8 are from the synthetic load (`chat.py`, 40 requests):
a repeat without `strace`, the mount's block of `/proc/self/mountstats` before and after,
against the `rpcs` line of `aeiou run` on the same mount (datagen first, for the system
prompts). They were not taken again under the replay.

Not captured: when users send their turns (no public dataset found with both the turns and
their times), so the number of open conversations is a load parameter; and system prompts,
which ShareGPT does not have.

`builder/tests/test_trace.py` repeats the dry run and the judgement against the committed metrics.

## The agentic load: AgentX (2026-10-02)

A second fit of the same abstracts, from a public corpus and not a replay: SemiAnalysis's
InferenceX AgentX traces (`semianalysisai/cc-traces-weka-062126` on HuggingFace, Apache-2.0,
1.8 GB, not committed), 393 Claude Code sessions, the case `agentx` whose requests carry a timestamp, a think
time, the reply's length, and the prompt's 64-token KV blocks as hash ids. `agentx.py`'s
docstring says how each parameter is read off it; `DESIGN_REVIEW.md` §3.59 what changed in
the abstracts because of it (`turns`, `prefill_step`, `trim`, `think`).

```
curl -L -o traces.jsonl https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/resolve/main/traces.jsonl
python kit/agentx.py fit traces.jsonl --main-prefix 511 --set chunk_bytes=33554432 --set prefill_per_token=40000 \
    --set decode_per_token=12000000 --set prefill_step=8192 --set 'sys_pop={"zipf": {"s": 1.1}}' \
    --set 'keep={"empirical": {"values": [0, 1000000], "weights": [91, 9]}}' -o kit/captures/agentx/fitted.json   # the --set values not fitted
python kit/agentx.py reference traces.jsonl -o kit/agentx.reference.json      # the corpus's chunk accounting
# retired 2026-11-14: aeiou dry-run lmcache_local_disk.ast.json --replicas 1 --seed 1 --params-file kit/captures/agentx/fitted.json
```

`--main-prefix` is the system prompt and tool definitions that every session starts with, in blocks of 64 tokens: 511
(32,704 tokens) for this corpus, an inference from what its main agents keep when they cut a prompt (`DESIGN_REVIEW.md` §3.63). The
commands that need it ask for it where it is not given, with the likeliest lengths (since 2027-01-01; ~~they chose one~~):
for a trace of your own, give your own.

The dry run's `write` count against the reference's `chunks_stored` and its `read` count
against 0.91 × `chunks_hit` (the default `keep`) is the check `builder/tests/test_trace.py` makes.
What the corpus lacks is `keep` and the call sequence under this load: `replay_agentx.py`
sends the corpus's requests to a vLLM server (a block's tokens generated from its hash id, so
the prefix structure is the corpus's) for the `strace` and LMCache's log, as `replay.py` does
for ShareGPT. ~~Written for the trace box; not run yet.~~ Run 2026-10-07 (below).

The corpus's chunk accounting keys a session's chunks by model, as LMCache does (2026-10-15,
`DESIGN_REVIEW.md` §3.59): 187 of the 393 sessions mix models, and until then a request
counted hits on another model's chunks. `params.json` and `agentx.reference.json` were
refitted; the replays' fits are not changed (the replay serves one model, and its store is the
server's).

## The AgentX replay on a GPU (2026-10-07; captured again 2026-11-05)

`DESIGN_REVIEW.md` §3.63. Qwen2.5-0.5B at 128k context (YaRN), 2 GiB of engine KV, the first
8 sessions at once, 300 requests (220 sent; the rest over the context are skipped), back to back.
~~(225 sent; 75 over the context are skipped)~~ The buffered run was made again 2026-10-08
with each session's own tokens: the first run's sessions shared chunks by accident (the
corpus's ids are local to a session, and the replay seeded a block's tokens by its id alone).
The `O_DIRECT` run (the case `agentx-odirect`) is still the first replay's. Run again the same day
with both prefixes, the main agent's and the sub-agents', shared by the sessions (219 sent;
`DESIGN_REVIEW.md` §3.63, "Two prefixes").
Captured again 2026-11-05, every run under the eBPF source and under strace with the same load
(`captures/<capture>` and `captures/<capture>-strace`), by the replay as the kit has made it
since 2026-10-15: each session plays its own share of the 300 requests, so the 2 GiB and the
6 GiB runs send the same 233 and write the same 5,663 chunks, and a request the server would
refuse is skipped, not lost. The `O_DIRECT` run is now the buffered run's replay too. The two
sources give the same calls and bytes in the buffered runs, and in the `O_DIRECT` run the
engine held other prefixes as the timing fell (39,406 reads under the eBPF source, 38,818
under strace, the buffered runs' count); the fits differ only in what the engine held
(`keep` at 6 GiB; `keep`, `sys_held`, and `sub_held` under `O_DIRECT`) and in the replay's
seconds per token (strace's own cost).
LMCache's store must not evict (the corpus reference assumes it): 18 GB of chunks, so the
export is a directory on disk, not the 8 GB tmpfs of `runner/REFERENCE.md` §7.

```
export PYTHONHASHSEED=0 KV_BYTES=2147483648 MAX_MODEL_LEN=131072 LMCACHE_CONFIG_FILE=kit/lmcache.agentx.yaml
export VLLM_ARGS='--hf-overrides {"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000.0}}'
S=ebpf; C=kit/captures/agentx/replay-2gib-pool          # or S=strace; C=kit/captures/agentx/replay-2gib-pool-strace
mkdir /mnt/aeiou-nfs/kv                                   # empty: kit/lmcache.agentx.yaml's local_disk
aeiou-trace capture --source $S --accept fault-around --root /mnt/aeiou-nfs/kv -o /local/cap -- sh kit/serve.sh > serve.log 2>&1 &
python kit/replay_agentx.py traces.jsonl --main-prefix 511 --sessions 8 --requests 300 --max-context 131072 > $C/replay.log   # once /health answers
kill -TERM %1; wait
aeiou-trace metrics /local/cap/trace.txt --root /mnt/aeiou-nfs --metrics-block 3145728 -o $C/trace.metrics.json   # a block per chunk
cp /local/cap/capture.json $C/trace.capture.json
python kit/agentx.py log serve.log -o $C/lmcache.log      # the lines of the server's log the fit reads
python kit/agentx.py fit traces.jsonl --main-prefix 511 --replay $C/replay.log $C/lmcache.log --context 131072 \
    --set chunk_bytes=3145728 --set prefill_step=2048 --set sys_local=false \
    --set prefill_per_token=40000 --set decode_per_token=12000000 --set 'sys_pop={"zipf": {"s": 1.1}}' \
    -o $C/fitted.json
python kit/agentx.py holds traces.jsonl --main-prefix 511 --replay $C/replay.log $C/lmcache.log [--pool TOKENS] [--timeline engine|paced|serial|rounds]   # and the storage LMCache would see
```

- vLLM 0.30 reads `rope_parameters` (Transformers 5) and wants `max_position_embeddings`
  already scaled for YaRN; the text the model generates past 32k does not matter here (the
  prompts are tokens drawn from hash ids, the replies `ignore_eos`).
- LMCache logs a lookup at every step a request waits for KV memory, its held prefix falling
  as the running requests evict it. `agentx.py fit --replay` takes the last lookup before the
  request's first load or store. The capture's `lmcache.log` keeps ~~just those two lines per request
  (441 lines of the server's 32 MB; `agentx.replayed` parses both the same)~~ those two lines,
  each request's first lookup, and the lines that give the fit's conditions (`agentx.py log`,
  2026-10-08: 580 lines; `agentx.replayed` parses it and the whole log the same). The fit
  writes those conditions (the model, the engine's KV pool, LMCache's CPU tier, the slots,
  the replay's seconds per token) as the parameter file's `provenance`: what the engine
  holds stands for that pool (`DESIGN_REVIEW.md` §3.64).
- Its metrics are in blocks of one chunk: every access is one whole chunk, so the shares and
  distances are those at 4 KiB with counts 768 times fewer (checked row by row, 2026-10-07;
  only the top-0.1 % row turns "not judged", as the objects' already was), and the pair's dry
  runs take the trace's block, a fraction of a second against twelve.
- The capture's pair (`trace.metrics.json`, `fitted.json`) is judged in
  `builder/tests/test_trace.py` and ~~accepted~~ not accepted since the corrected run (~~one row outside,
  read-after-read reuse distance~~ four rows outside since the same day, each with its reason in the capture's
  `trace.tolerances.json`; under the replay of 2026-11-05 read after read is within, and the extents' read
  after write, measured since 2026-10-22, outside; since the side runs of 2026-11-06, read after write
  p50 3 GiB against 4, 2.5 before); the corpus is not committed, so the fit is repeated by
  the command above, not by the tests.
- A session's requests go in time order, and its main agent's chain waits while its sub-agents and side
  calls run, served in turn, then goes on; a chain resumed after them is read back after their traffic
  (at 6 GiB nearly every read is one). The abstract's side runs (`side`, `side_lanes`, `side_turns`,
  `side_kind`, 2026-11-06) are those runs; `agentx.lanes_of` takes them from the session order
  (`DESIGN_REVIEW.md` §3.64, note of 2026-11-06).
- The same replay with `KV_BYTES=6442450944` (6 GiB, 524,288 tokens, three times the pool;
  2026-10-08) is the capture `kit/captures/agentx/replay-6gib-pool`, fitted the same way: ~~5,112 chunks written and 6,770 read,
  against 5,454 and 33,804 at 2 GiB~~ 5,663 chunks written and 2,321 read, against 5,663 and 38,818
  at 2 GiB (2026-11-05, the same requests at both pools). Its pair ~~is accepted~~ was accepted with only `keep`, `sys_held`, and
  `sub_held` refitted; the 2 GiB values give three to five times its reads (`DESIGN_REVIEW.md`
  §3.64). Under the replay of 2026-11-05 the fits differ in those three alone, and the pair is
  ~~not accepted: read after write (blocks and extents) outside, as at 2 GiB~~ accepted again since the side runs
  (2026-11-06). `agentx.py holds` simulates vLLM's prefix cache under either replay: on the
  engine's timeline it gives the measured holds within 14 % at 2 GiB and 2 % at 6 GiB. With
  `--timeline serial` (one request at a time, the sessions in turn, as an abstract's slots take
  theirs) and the pool's size alone, the storage LMCache would see is the replay's: 39,881 chunk
  reads against 38,945 at the measured holds at 2 GiB, 2,865 against 2,455 at 6 GiB, the reuse
  distances near (`DESIGN_REVIEW.md` §3.64, note of 2026-11-06).
- `kit/lmcache.agentx.odirect.yaml` is the same with LMCache's `use_odirect`, the second run
  (the case `agentx-odirect`, another workload under CLOSED, fitted with `--set direct=true` added; its
  `params.json` is the fit to its replay): its calls are the abstract's
  `direct` path. That pair is not accepted, ~~one row recorded outside with its reason in
  its capture's `trace.tolerances.json` (the server's admission order, §3.63)~~ captured again 2026-11-05
  under the buffered run's replay (`params.json` refitted to it: it differs from the buffered fit in
  `keep`, `sys_held`, `sub_held`, and `direct` alone), the buffered pair's four rows outside, each
  with its reason in the capture's `trace.tolerances.json` (and under strace, since the side runs, the
  top tenth's popularity just outside, the case being the eBPF capture's fit).


## The cache hierarchy on a timeline: `lmcache_local_disk_tiered` (2026-11-13)

`lmcache_local_disk_tiered.py` is the second abstract of this mechanism (`DESIGN_REVIEW.md` §3.99,
the note "The tiered abstract committed"; brief items 71, 72, 75). It replaces the older
abstract's `keep` and `retain` draws with the planned walk of one engine: sessions from the
generator fitted to the AgentX corpus, each a lane of one timeline with its sub-agents; the
engine's slots; G1, vLLM's pool, as a held tier; and LMCache 0.5.5's G2 and G3 with their timed
eviction, a G3 victim unlinked on the connector's four delete workers. Its chunk calls are the
ones traced above. ~~`aeiou run` refuses a timeline until item 72 (7) is built, so it is checked
and dry-run only, and the older abstract and its cases stay until then.~~ `aeiou run` runs it since
item 72 (7) (2026-11-13/14), and the older abstract and its cases were retired 2026-11-14 (the note
at the top).

```
# from this directory; the corpus as in the AgentX section
python kit/read_agentx.py traces.jsonl -o trace.jsonl                   # the common prompt trace, which heldout.py reads
python kit/trees.py fit trace.jsonl -o kit/trees.fit.json --main-prefix 511   # 393 session trees, which the script reads; 511 is this corpus's
                                                                        # shared system prompt in blocks, another trace's is its own
aeiou-build lmcache_local_disk_tiered.py
aeiou dry-run --case agentx-tiered --workloads ../.. --replicas 1
```

Since 2026-11-22 the script emits a second abstract, `lmcache_local_disk_tiered_g4` (brief item
78; contract 0.25): the same engine with LMCache's two L2 adapters active together, G3 in namespace
`kv` and G4 in `kv4`, each placed by `--endpoint` (G3 on the node's drive, G4 on the shared
system). Every chunk G2 newly takes is written to both; a lookup past G2's hit is ~~one `probe` over
both tiers~~ written from what each layer holds (sets since contract 0.28; the `probe` over tiers left the contract in 0.29), each chunk of the hit read from the first that holds it; each tier evicts and unlinks
on its own. ~~Read from LMCache 0.5.5's source, not traced~~ Read from LMCache 0.5.5's source and,
since 2026-11-22, held to a capture of its multi-process server (the next section); its case,
`agentx-tiered-g4`, says what is not settled. The first abstract's contents are as they were (its
file records the script's new hash).

```
aeiou dry-run --case agentx-tiered-g4 --workloads ../.. --replicas 1
aeiou run --case agentx-tiered-g4 --workloads ../.. --replicas 1 --root /mnt/nvme --endpoint kv4=/mnt/shared/kv4
```

The fit equals the scratch's `gen5.8.json`, and the abstract's chunk reads, writes, and unlinks
equal, key for key, those of the scratch port held to LMCache's own `LRUEvictionPolicy`
(`gen10_lmc`, less the marker files it writes for that comparison), at three configurations.

## LMCache's multi-process server, two adapters (2026-11-22)

Brief item 74's check, `DESIGN_REVIEW.md` §3.100, the note "The multi-process server captured".
Two L2 adapters exist only in LMCache's multi-process server (`lmcache server`), which vLLM reaches
through `LMCacheMPConnector`; the traced process is that server, not vLLM. Its `fs_native` adapter
(C++, four workers an adapter) is the one with a capacity, so the one that evicts.

```
# from this directory; the corpus as in the AgentX section; D3 and D4 two empty directories under test
export PYTHONHASHSEED=0 KV_BYTES=2147483648 MAX_MODEL_LEN=131072 L1_GB=4 G3_GB=2 G4_GB=6
export VLLM_ARGS='--hf-overrides {"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000.0}}'
C=kit/captures/agentx-mp/replay-two-adapters-strace
aeiou-trace capture --source strace --root $D3 --root $D4 -o /local/cap -- sh kit/serve_mp.sh server $D3 $D4 > server.log 2>&1 &
sh kit/serve_mp.sh engine > vllm.log 2>&1 &                        # once port 5555 listens
python kit/replay_agentx.py traces.jsonl --main-prefix 511 --sessions 8 --requests 300 --max-context 131072 > $C/replay.log   # once /health answers
kill -TERM %2; wait %2; kill -TERM %1; wait
aeiou-trace metrics /local/cap/trace.txt --root $D3 --root $D4 --metrics-block 3145728 -o $C/trace.metrics.json
aeiou-trace metrics /local/cap/trace.txt --root $D3 --metrics-block 3145728 -o $C/trace.g3.metrics.json   # and $D4, trace.g4.metrics.json
cp /local/cap/capture.json $C/trace.capture.json; sed -E 's/\x1b\[[0-9;]*m//g' server.log > $C/lmcache.log
```

The capture ran these commands from scratch scripts; `kit/serve_mp.sh` is their tidied form and
has not itself been run under a capture. On the lab's machine (WSL2) CUDA's interprocess sharing
fails, so the KV was passed through shared memory, `SERVER_ARGS="--supported-transfer-mode
engine_driven --shm-name aeiou_kv"` and `LMCACHE_MP_TRANSFER_MODE=engine_driven`; the server's
filesystem calls come after that hand-off, but the capture cannot show the default mode's to be
the same. Both programs' usage reports were off (`serve_mp.sh` sets the three variables).

Two such servers on one shared directory, each with an engine, were captured 2026-11-29
(`kit/serve_two.sh`, `kit/two_servers.py`, `kit/captures/agentx-mp/two-servers/`): what each does
with a chunk the other stored, counts, and unlinks is in `DESIGN_REVIEW.md` §3.100, the note "Two
servers on one directory" (brief item 84). No abstract models it yet.

What the trace shows (234 requests, 63,422 chunks of prompt, 4,134 distinct chunks stored, a
chunk file 3,145,728 bytes with no header; G3 a 2 GB directory, G4 6 GB):

| | G3 | G4 |
|---|---|---|
| `stat` | 41,497 | 41,497 |
| files written (`rename`) | 6,066 | 5,327 |
| files loaded | 3,726 | 6,038 |
| `unlink` | 5,529 | 3,947 |
| eviction batches | 50, of 109 to 115 files | 12, of 327 to 331 |

- *A store:* `stat NAME.data` (absent), `openat NAME.tmp` with `O_WRONLY|O_CREAT|O_TRUNC`, mode
  0644 and no `O_CLOEXEC`, one `write` of the chunk, `close`, `rename` to `NAME.data`. No
  `fsync`, none of Python's `fstat`, `ioctl`, `lseek`. A chunk the adapter holds is left: no
  rename of the 11,393 landed on a file that was there. Both adapters store a new chunk at once
  (their first stores of a chunk within 10 ms of each other).
- *A lookup:* one `stat` a key in each adapter, both asked whatever the other answers (the same
  count in each), a miss `ENOENT`, and no stop at the first miss. About 35,500 of an adapter's
  stats are lookups (103 bursts of more than 8) and about 6,000 the stores' checks (8 a store
  call). The keys a lookup stats are those past G2's hit, every one, in every adapter (0.5.5's
  `storage_manager.py`, "Keys from chunk l1_hit_chunks onwards are candidates for L2", read
  2026-11-23), which is why the lookups are fewer than the prompts' 63,422 chunks; the trace
  does not show G2's hits, so the count itself is not checked against that rule.
- *A load:* `openat` with `O_RDONLY`, one `read` of the chunk, `close`. From G3 when G3 holds
  the chunk, from G4 only when G3 does not (all 6,038 of G4's loads); no load was followed by a
  store of the chunk into G3, so nothing is promoted. Which chunks are loaded is read from the
  source (2026-11-23, `prefetch_controller.py`; `DESIGN_REVIEW.md` §3.100, the note "What the
  multi-process server loads"), not shown by the trace: every chunk of the hit that G2 lacks,
  the ones the GPU already holds too, since the connector's lookup is the whole prompt and the
  server loads before the connector says what vLLM had computed. The server's log agrees as far
  as it goes: its prefetches retained 42,754 chunks where the engine retrieved 25,450. The load is
  all or nothing, by the room G2 has (the same source; contract 0.27 in the G4 abstract). Since
  contract 0.28 the G4 abstract writes this lookup from sets (`holds` of each tier, the hit the
  leading run of their union, each adapter's load a difference), the rules its own lines.
- *One cache a layer* (2026-11-23, contract 0.29, brief item 82 stage 2): both abstracts
  declare G1 to G4 as caches of their own, `g2`, `g3`, `g4` (when it is on), and `g1`, where
  one cache `lm` held G2 to G4 as tiers and another, `gpu`, G1; G2's own hit is a `holds` and
  its `run`, and G2's room is read by the expression `used: g2`. The script writes them as
  objects (`LAYER["g2"].used`). Nothing in the plan changed: both cases' fingerprints at seeds
  1 and 2 are what they were (`f5eb1fc05c198957` and `8edc49c45a97b621` at seed 1); their
  locks and workload ids changed with the contract's version.
- *The order follows the run, and the demand is stated* (2026-11-29, brief item 83 (i);
  `DESIGN_REVIEW.md` §3.100, the notes "Decided: the rule weakened by one input" and "The
  planner fed by the run"): the timeline is `order="run"`, contract 0.30. In `aeiou run` a
  lane's clock after an op is the time the op completed, so a request whose loads are slow
  goes on later and the lookups, stores, and evictions of the lanes beside it go ahead of it:
  which tier holds a chunk when it is asked for, and with it the loads, the repeated stores,
  and the unlinks, follow the storage under test, as vLLM's scheduler makes them (a request
  runs when its KV is loaded). What every system under test is asked is the demand, stated
  where each prompt's turn ends (`demand`: its length, its reply, tool, and idle times, and
  the key of its last whole chunk, which names its blocks) and where each session ends (its
  class). A run is given `--results PREFIX` and writes the clocks it fed in its directory's
  `order/`; `aeiou dry-run --order RUN` walks that run and gives its fingerprint; `aeiou run --expect-demand HEX` holds
  a run to the demand the dry run prints. A dry run with no log is the plan as before, the
  cases' fingerprints unmoved: the statements stand last in their bodies, since a draw's site
  is its place in the document. Results of two systems are compared by what they carried of
  the same demand, never by their operations' counts.
- *An agent's own pool* (2026-11-29, brief item 83; `DESIGN_REVIEW.md` §3.100, the note "The
  generator's pool narrowed to the agent's own prompts"): a fresh prompt re-sends the start of
  one of its own agent's earlier prompts, and a sub-agent's first prompt the start of one the
  main agent had sent when it spawned the batch; until then both drew from every prompt the
  session had sent, a sub-agent's beside it included. Each agent's prompts are a timeline group
  of their own (the session, the batch, the member), and the main agent's count is taken on its
  own lane at the spawn, so nothing a lane asks for depends on when a lane beside it ran. The
  corpus (`kit/prefix_source.py`): a sub-agent's blocks are 93.94% its own and ~~0.12%~~ 0.55% an
  ancestor's; the ~~1.28%~~ 1.08% from a sub-agent already finished and the ~~0.76%~~ 0.52% from one running are
  not modelled (corrected 2026-12-30: the script credited an ancestor's part to the others).
  Both abstracts drew another sample (the cases' READMEs); no contract change.
- *The main agent's shared prefix and its prefix breaks* (brief item 74, 2026-12-07 and 12-08;
  `DESIGN_REVIEW.md` §3.100, "Item 74: the main agent's shared prefix and its prefix breaks"): the
  main agent's shared prefix is `mb` blocks, its tools and system prompt, the same in every
  session (31 distinct over the corpus's 393 sessions): a first prompt that long opens with it, a
  shorter one is a side call sharing nothing (293 sessions of 393), and a second prompt that long
  after it opens with all of it (276 of 276), ~~the first prompt's first `mb` blocks~~, a shorter
  one is the prefix's start (17 of 17 write nothing), each sized by a class's `t2` alone; a second
  prompt after a first that long is all of the first, kept, and `t2_ext` new (82 of 82; since
  2026-12-09, ~~a share of the first and `t2_new`'s new blocks~~, the second prompt's writes 344
  blocks a session against the corpus's 342, from 440). From its
  third prompt the main agent breaks its prefix by the band of the prompt before (`brk_edges`):
  a cut (a summary, 0.24 a session in the corpus), a re-send (the context again after a change near
  its start, 0.65), or a grow (0.19), each kept to a depth drawn from the corpus's (at or just past
  the shared prefix) with every block past it new, a block's hash covering every token before it
  (not one of the corpus's 863,992 blocks past its 427 breaks reuses an id); a prompt at `cap` is
  cut. ~~A compaction at a threshold drawn from `dfrom`, drawn again after each, keeping a share
  `keepC` of the prompt~~ (1.16 a session against the corpus's 0.73 compactions, the corpus's
  re-sends counted among them). Which change causes a re-send the corpus cannot tell; it is
  measured, not explained. The breaks spread over too many sessions (46 % break against the
  corpus's 37 %, each break drawn apart): the totals match, a session's variance does not.
- *One adapter* (2026-11-23, brief item 70): `lmcache_local_disk_tiered` is the same code path
  with G3 alone, in place of the in-process connector's calls it had (their captures stay in
  `kit/captures/` as evidence, and `kit/lmcache.agentx.odirect.yaml`'s `O_DIRECT` run with
  them: the abstract has no `direct` parameter now, `fs_native`'s own option not traced). A
  server with one adapter was not captured; that it does as each of two does is read.
- *An eviction:* `unlink`, in batches of 20 % of the files at 0.8 of the capacity, each adapter
  by its own count.
- *Threads:* an adapter's four workers issue all of its calls, stats, stores, loads, and
  unlinks; the two adapters' workers are separate.
- One flat directory an adapter, the file `MODEL@0x%08x@GROUP@HASH.data`, no listing, no scan
  at start.

A first run the same evening with G2 at 1 GB (341 chunks, under one 131k prompt's 512) is not
kept: retrieval failed to allocate 129 times and the engine recomputed and stored again (3,935
store calls against 49 retrieves); its calls on a file were the same.

`lmcache_local_disk_tiered_g4` has the store, the load, the eviction, and the chunk left when
held, since 2026-11-23, and since the same day the stats: a lookup's, every key past G2's hit in
each adapter; and a store's, each chunk G2 newly took, on the adapter's workers ahead of the
writes (a chunk's stat and its write are separate submissions, so they may run on different
workers, where the adapter does them back to back on one). The lookup and the loads are on the
adapter's workers too (contract 0.26, the same day): worker q of an adapter takes every fourth
key from the q-th, and the request's spans wait for them, so each one's D is the wait behind
whatever those four lanes already hold, stores included, and the two adapters work at once.
The stats are a span `lookup` and the loads a span `load` after it (2026-11-23, later the same
day; the server's load phase, read from its source, not traced): the loads are submitted only
once every adapter's lookup has answered, so a slow adapter's lookup holds the other's loads,
and a run reports the two waits by name; nothing planned moved.
**Not in it:** the unlinks on those same workers (they are on eviction lanes of their own, where
a run times each batch); ~~the loads submitted only once the lookup has answered (both are
submitted at the request's instant, each lane's stats ahead of its reads)~~ (built, above). The `fs` adapter (Python, no capacity, never
evicting under LRU) was traced alone with `lmcache bench l2`: the same store and load with
Python's `fstat`, `ioctl`, `lseek` after each open and `O_CLOEXEC`, on one thread; not kept.

## Agentic sessions' timing: please send us yours (2026-12-03)

The AgentX corpus has the gaps between a session's requests but not which of them a human made,
so the generator cannot yet tell a person's think time from a tool's time, or count the model
requests a human turn takes (`DESIGN_REVIEW.md` §3.100, the note "Load points and the SLA, under
debate"). Claude Code's own transcripts mark both. `kit/cc_timing.py` reads them and writes only
timings:

```sh
python kit/cc_timing.py -o cc.timing.json            # every transcript under ~/.claude/projects
python kit/cc_timing.py DIR_OR_FILE... -o cc.timing.json
```

It reads a line's type and timestamp, a tool call's name and id, and the input's `promptSource`
and `turnOrigin`, and whether it is a compaction's summary; never the text of a message, a command, or a tool's output. It writes counts and,
for think time, each tool's time, a question the agent asked you, model requests per turn, a
turn's length, and a model request's length, their quantiles and histograms in quarter decades of
seconds; an MCP server's tools are counted as `mcp`. No path, date, or session id. Read the file,
and if you are content to share it, send it to the project. One user so far (68 transcripts, a
large engineering project, often in auto mode): a tool's time a median of 0.46 s, think time after
an answer a median of 288 s, 4 model requests a turn. Transcripts of other people and other kinds
of work are what the generator needs.
