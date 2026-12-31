# `agentx-scout-b200`: an unsettled case of `lmcache_local_disk_tiered`

The AgentX sessions (`kit/agentx.py sessions`, `kit/sessions.fit.json`) served by
Llama-4-Scout-17B-16E in FP8 on vLLM with LMCache, one engine of TP 8 a node of eight B200s (brief
item 85, E6; `DESIGN_REVIEW.md` §3.100, the notes "The case's model: a 1M-context engine,
Llama-4-Scout proposed", "Item 85's stage B: the nodes and the rank files built", and "Scout's
variance, and the case moved to B200"). The sessions are a 1M-context Claude's; Scout serves them
at vLLM's documented 1,000,000-token `max_model_len` (the corpus's longest prompt is 989,824
tokens). This was `agentx-scout-h100` until 2026-12-04, when the user moved the reference to B200 in
FP8 (an H100 too old to load a strong system under test) and retired the H100 case.

Scout is a mixture-of-experts model served here with tensor parallelism, not expert parallelism:
the engine's 8 GPUs split every layer and step together, each holding the KV of its attention
heads, so a chunk is 8 rank files and a request's prefill waits for all 8 loads; the engines are
data-parallel copies that run independently. A request's KV is loaded whole before its prefill by
LMCache's multi-process server, asynchronously, so a late load delays that request's first token
and stalls no other request. Not modelled: expert parallelism (data-parallel attention, tokens
exchanged with their experts every MoE layer, the ranks of an EP group stepping together), and
LMCache's layer-by-layer loading, whose smaller reads a stalled step waits on (`DESIGN_REVIEW.md`
§3.100, "Tensor parallel, not expert parallel", 2026-12-05).

## Characteristics

At seed 1 and one replica (one engine of TP 8 on one node, ~~145~~ 175 sessions a copy alive at W on
1,024 slots, W and M 1,800 s, H 0; [`shape.json`](shape.json), measured ~~2026-12-21, sessions
drawn as whole corpus trees~~ 2026-12-28, a main agent's waits in two modes, its growth by its
request's index, and a sub-agent's opening from its sibling's, brief item 74, at 175 sessions a copy since 2026-12-29): ~~68,404,177~~
~~73,438,665~~ 91,216,161 ops, every chunk call issued for each of its 8 KV-rank files of 6 MiB: ~~19,327,816~~
~~21,387,600~~ 26,245,040 `stat`, ~~15,412,504~~ ~~16,438,192~~ 20,421,568 `open` and as many `close`, ~~13,552,288~~ ~~14,678,752~~ 18,087,424
whole-file reads (~~77.5~~ ~~84.0~~ 103.5 TiB, about ~~24~~ ~~26~~ 32 GB/s over the hour), ~~1,860,216~~ ~~1,759,440~~ 2,334,144
files written and renamed into place (~~232,527~~ ~~219,930~~ 291,768 chunks, ~~10.6~~ ~~10.1~~ 13.4 TiB), ~~978,632~~
~~977,048~~ 1,372,272 `unlink` (G3, a 7.68 TB drive, fills and evicts within the hour), one `mkdir`. 0.87 of
the bytes read, 3.5 metadata calls a data call, nearly every read a re-read of a file this run
wrote, the reads close to uniform (skew ~~0.098~~ 0.094, ~~`skewed`~~ `uniform` since 2026-12-28, at the
boundary 0.1). [`DESCRIPTION.md`](DESCRIPTION.md) is the whole
abstract at these parameters, and the case's row of [`CATALOG.md`](../../../../CATALOG.md) its
attributes beside the others'. How and why the case is configured and calibrated is
[`BENCHMARK_DESIGN.md`](BENCHMARK_DESIGN.md), beside the mechanism's.

## Fidelity

As the mechanism's (`../../README.md`, "Fidelity"), plus:

**Kind.** `unsettled`, at 1 replica (the reasons at the end).

**Evidence.** No capture of LMCache with Scout, of any engine of TP > 1, or of anything on a B200.
The model's numbers are read from its `config.json` and `model.safetensors.index.json` (unsloth's
mirror; the FP8 weights' size from RedHatAI's FP8-dynamic checkpoint) and vLLM's Llama 4 post; G1
under vLLM's hybrid allocator, and `max_num_seqs`, are read from vLLM's source, not traced. The
compute constants are a roofline with a chosen utilization, no measurement of Scout on B200 having
been found (`b200x8.params.json`'s doc names each source and what it is worth).

**Tolerances** (brief item 74, 2026-12-07). [`point.tolerances.json`](point.tolerances.json), the
bands at this case's load point for the abstract against the generator and the generator against
the corpus, written before any result; [`point.verdict.json`](point.verdict.json), `kit/heldout.py
judge`'s verdict over 12 seeds a side: ~~the first link holds, the second is outside (~~ ~~G3's stores
+22.8 %, each request's loads and stores~~ ~~since the main agent's shared prefix and prefix breaks,
2026-12-08, G3's stores +8.5 % against ±7 %, its bootstrap −3.2 % to +15.5 %, and each request's
loads, W1 11.4 % and D 0.065, and stores, W1 14.0 %, against 10 % and 0.05~~ ~~since the second
prompt's fix, 2026-12-09, at 160 sessions a copy, only on each request's distributions: its loads,
W1 12.6 % of the mean and D 0.053, and its stores, W1 10.1 %, against 10 % and 0.05; every count
inside, G3's stores +2.0 %, its bootstrap −8.3 % to +7.5 %~~ ~~since a session's traits are drawn
together with its pace, 2026-12-09, at 190 sessions a copy, only on each request's loads, W1 14.0 %
of the mean and D 0.057 against 10 % and 0.05; every count inside, G3's loads −8.4 % and stores
−6.4 %, and each request's stores, W1 7.9 %)~~ since sessions are drawn as whole corpus trees,
2026-12-21, at 145 sessions a copy: the second link holds on every measure (requests −0.3 %, G3's
loads +4.5 % and stores +4.5 %, each request's loads W1 6.3 % and D 0.035, stores W1 7.7 % and D
0.041), ~~the first is outside on one, each request's loads D 0.0519 against 0.05 (W1 9.7 %, every
count inside), and holds on fresh seeds 13 to 24 (W1 1.9 %, D 0.016) and on 24 seeds pooled (W1
5.3 %, D 0.026)~~ the first outside on one, each request's loads D 0.0519 against 0.05, the sides
drawing different sessions; since every side holds the same sessions, the abstract's at each seed
(`kit/heldout.py point --match`, the same day), **both links hold on every measure**: the first
requests +0.5 %, G3's loads +2.3 % and stores +1.0 %, each request's loads W1 2.6 % and D 0.012; the
second requests +3.6 %, loads +0.4 % and stores +6.0 %, each request's loads W1 8.6 % and D 0.038,
stores W1 6.0 % and D 0.033; held out, outside both ways (the mechanism's README, "Fidelity").
Since a main agent's waits come in two modes, its growth falls by its request's index, and a
sub-agent opens with its sibling's prompt (2026-12-28, brief item 74; `point.verdict.json` rewritten,
seeds 1 to 12, H 0, 145 sessions a copy), **both links hold on every measure**: the first requests
+0.8 %, G3's loads +1.6 % and stores +0.3 %, each request's loads W1 1.3 % and D 0.017; the second
requests +3.3 %, loads +1.9 % and stores +4.4 % (bootstrap −3.9 % to +10.9 %), each request's loads
W1 6.8 % and D 0.044, stores W1 5.9 % and D 0.019. At the 6 h steady state (brief item 97 (b), off
by default; 24 seeds, scratch) the second link holds too (stores +5.5 %) and the first fails on G3's
stores alone, +8.3 % against 7 %, as it did before (`BENCHMARK_DESIGN.md` §3). At 175 sessions a copy
(2026-12-29, the 48-seed calibration; `point.verdict.json` rewritten, seeds 1 to 12, H 0) **both links
hold on every measure**: the first requests −0.6 %, G3's loads +0.7 % and stores +1.5 %, each
request's loads W1 1.2 % and D ~~0.011~~ 0.010; the second requests +2.6 %, loads +2.0 % and stores +4.4 %
(bootstrap ~~−2.7 % to +10.7 %~~ −2.2 % to +11.2 %, corrected 2026-12-30: this link's intervals had been of the
mean a session, not a seed, and those quoted above for earlier fits still are), each request's loads W1 5.8 % and D 0.024, stores W1 5.4 % and D 0.021.

**Matches.** The mechanism's; a chunk's 8 rank files, named by rank, is LMCache 0.5.5's keying
read from its source; vLLM's startup check is a constraint judged at resolve.

**Reproducibility.** Demand ~~`3e4e6fda16a3fb5f`~~ ~~`fdc24c1e9b492b5a`~~ ~~`3df0395e37792767`~~
~~`bbf9a96992e9aa6e`~~ ~~`13a9ab389f3be74c`~~ ~~`d8336d06cccfc123`~~ ~~`41548fa4cd662015`~~ `5b3806ddaa4308e9` at seed 1 and one replica (2026-12-29, 175 sessions a copy by the 48-seed calibration; 2026-12-28, the two-mode waits, growth by index, and openings; 2026-12-21, brief item 74's
session trees, 145 sessions a copy; 2026-12-09, its
session rows and pace, 190 sessions a copy; 2026-12-08, its shared prefix and prefix breaks, 120; before it 2026-12-05, item 83 (e), and 2026-12-04, contract 0.40's sites,
~~160~~ 140 sessions a copy, the fit's tables fixed); plan fingerprint ~~`9354ac8eac5e5bbf`~~
~~`43146bfc91e48fdb`~~ ~~`fd8832a1474f4e49`~~ ~~`a79928c7cafec545`~~ ~~`28d57386bd1fff62`~~ ~~`bc019f73b04f2dc7`~~ ~~`eca1a090faab680c`~~ ~~`ae2ed30a18e8ffd7`~~ `2a4917832ca3373f` (2026-12-29, brief item 101: a load takes one loop index, not two; the ops the same); across seeds `stable = false`, ~~`read_share`,
`reread`, and~~ ~~`skew`~~ `read_share` and (since 2026-12-28) `skew` moving.

**The load point** (brief items 83 (i) and 90; `DESIGN_REVIEW.md` §3.100, "Stage 4, built" and
"Scout's variance, and the case moved to B200"). Its SLA, `result.group.ttft.p99_c95_s <= 4.0`, and
the host's lateness budget, `late_p99_s <= 0.2` (invalid past it; it reads 0 today and cannot fail, `PROJECT_BRIEF.md` §6 item 102; the report gives the host's time in a request's waits beside it, judged by nothing), both placeholders until the
WG's; `alpha = 0.5`. `sessions_copy` ~~160~~ ~~140 (since item 71's held-out rerun fixed the fit's
tables, a sub-agent's tool time among them, 2026-12-04; `DESIGN_REVIEW.md` §3.100, "Brief item
71's held-out check rerun, and a table's top point")~~ ~~120 (since the main agent's prefix breaks,
2026-12-08; `DESIGN_REVIEW.md` §3.100, "Item 74: the main agent's shared prefix and its prefix
breaks")~~ ~~160 (since the second prompt's fix, 2026-12-09; `DESIGN_REVIEW.md` §3.100, "Item 74: the
main agent's second prompt by the first's length")~~ ~~190 (since a session's traits are drawn
together with its pace, 2026-12-09; `DESIGN_REVIEW.md` §3.100, "Item 74: a session's traits drawn
together, its pace, and the main agent's opening")~~ ~~145 (since a session is drawn as a whole corpus
tree, 2026-12-21; `DESIGN_REVIEW.md`, "Item 74's session trees, step 4: Scout recalibrated")~~ 175
(since a main agent's waits come in two modes, its growth falls by its request's index, and a
sub-agent opens with its sibling's prompt, calibrated 2026-12-29 over **forty-eight** seeds pooled,
484,140 judged requests; `DESIGN_REVIEW.md`, "Item 74's step C") is the largest whose floor on
ideal storage has its p99's 95 % bound under α × T = 2.0 s: 1.771 s (p99 1.685 s; 130 sessions
0.710 s, 145 1.076 s, 160 1.453 s, 180 2.074 s, 185 2.449 s, 190 2.510 s, 210 2.824 s over 22
seeds). On ideal storage at 175 a run meets T in 77 % of one-engine runs (37 of 48 seeds), 90.6 %
of runs of four, and 94.7 % of runs of six (20,000 combinations of the 48 seeds sampled for
each); at 145 the same measure gives 85 % (41 of 48), 91.1 %, and 93.7 %, so the twelve-seed
shares below were lucky, and a run of four on ideal storage misses T about one time in ten at
either point, its p99 a few seeds' cold prefills of over 600,000 tokens. Before it, ~~190~~ 145, over twelve
seeds pooled (~~70,931~~ ~~91,514~~ ~~75,794~~ ~~101,410~~ ~~115,852~~ 102,004 judged requests), had its p99's 95 % bound under α × T = 2.0 s:
~~1.901 s (p99 1.810 s; 120 sessions 1.457 s, 160 2.139 s)~~ ~~1.547 s (p99 1.470 s; 120 sessions
1.301 s, 160 2.005 s; recalibrated 2026-12-05 after item 83 (e), the knob unchanged)~~ ~~1.629 s (p99
1.444 s; 100 sessions 0.749 s, 130 2.091 s, 140 3.011 s), the demand's
own prefill about ~~0.27 s~~ 0.30 s of it at p99, the rest one prefill at a time on the engine, a
re-send's whole prefill holding it (only 0.04 % of requests need over 2 s of prefill alone)~~ ~~1.424 s
(p99 1.329 s; 120 sessions 0.923 s, 140 1.266 s, 170 2.644 s, 180 2.369 s, 200 5.444 s, the floor
noisy at the edge; the prefill's share not measured again)~~ ~~1.920 s (p99 1.802 s; 160 sessions
1.293 s, 180 1.856 s, 200 2.711 s)~~ 1.579 s (p99 1.396 s; 120 sessions 1.594 s, 130 1.003 s, 140
1.914 s, 150 2.541 s, 170 2.740 s, 190 3.897 s, the floor noisy at the edge). Its p99 is small
requests queued behind a few cold prefills of over 600,000 tokens, which hold the engine about 5 s:
two of the corpus's 393 sessions open with a prompt that long (664,000 and 764,000 tokens), and a
whole tree brings it in. ~~So the knob
stands at α × T's edge, as the rule puts it:~~ On ideal storage a run meets T in ~~92 %~~ ~~83 %~~ ~~75 %~~ ~~83 %~~ 67 % of
one-engine runs (~~10~~ ~~9~~ ~~10~~ 8 of 12), ~~95 %~~ ~~every run of four~~ ~~91 % of runs of four (450 of the 495 combinations of the twelve seeds)~~ ~~494 of the 495~~ ~~all 495~~ 483 of the 495 runs of four (combinations of the twelve seeds), and ~~every run
of six~~ ~~920 of 924~~ ~~all 924~~ 923 of the 924 runs of six (WGRulesToDo 52, a minimum run size). At seed 1 alone the floor's p99 is ~~1.87 s~~ ~~1.31 s~~ ~~0.67 s~~ ~~0.61 s~~ ~~0.60 s~~ ~~0.81 s~~ ~~0.82 s~~ ~~1.02 s~~ 1.01 s
(2026-12-29 at 175; over `shape.json`'s twelve seeds pooled 1.23 s, its bound 1.30 s). **The twelve-seed ladder and shares from "Before it" on are of 2026-12-21's
demand**; the demand has moved since (a main agent's waits in two modes, its growth by index, a
sub-agent's opening), and `sessions_copy` is to be calibrated again on 48 seeds pooled before
this branch is merged (brief item 74): done 2026-12-29, above.
Each turn's latency on ideal storage at seed 1: ~~648 judged, p50 0.50 s, p99 897 s, 109 left
open by the cut~~ ~~448 judged, p50 112 s, p99 931 s, 144 left open by the cut~~ ~~671 judged, p50
82 s, p99 954 s, 165 left open by the cut (a turn now runs more steps: a human's gap is 10 % of
the main agent's gaps after a small prompt)~~ ~~468 judged, p50 107 s, p99 963 s, 114 left open by
the cut~~ 654 judged, p50 33.3 s, p99 1,095.7 s, 140 left open by the cut (2026-12-29, the demand of
2026-12-28 at 175 sessions a copy; since 2026-12-21, a human's wait is the kit's classifier's threshold on a wait drawn from the
tree's shapes, 16.2 % of the main agent's waits against the corpus's 18.6 %). A run of the case reports the time to first token's p50, p90, p99, and the p99's
95 % bound, what the storage added past the demand, the host's lateness share, the recompute
time, each cache's fill at W and at the end, this floor (pooled, from `shape.json`) with its α
check, each turn's latency, the counts `requests`, `recompute_tokens`, `g2_no_room`, `g3_loads`, and
`g3_stores` (G3's chunks loaded and stored, each a file a KV rank, as planned; since 2026-12-07), and an
`identity` object a driver compares to know its k runs are one point.

**Comparability.** Demand-level, as the mechanism's.

**Limits.** A chunk's rank files are counted, stored, and evicted together (a stated assumption);
MoE lockstep across data-parallel ranks is not modelled; prefill one request at a time on an
engine, vLLM's chunked prefill when prefill-bound, decode interleaving not modelled; a request's
G1 window is a whole 8,192 tokens of the local layers whatever its length, and stays in G1 after
it as unheld entries until evicted; and the mechanism's limits.

Two fragments: `llama4-scout.params.json`, the model's (196,608 bytes of KV a token over its 48
layers at bf16, a chunk of 256 tokens 48 MiB, one file a KV rank of 6 MiB at TP 8, LMCache 0.5.5
storing the 36 chunked-local layers as full attention; G1 keeping every token of the 12 global
layers, 49,152 bytes a token, and a window of 8,192 tokens of the local ones a running request),
and `b200x8.params.json`, the node's and the engine's (TP 8, 8 GPUs a node, G1 the node's
1.44 TB of HBM less Scout's 114,642,119,680 bytes of FP8 weights, G2 and G3 the WG's example
sizes a server, the compute constants, `slots` 1,024 as vLLM's `max_num_seqs` on a B200,
`life_s` 1,705, and `sessions_copy` ~~140~~ ~~120~~ ~~160~~ ~~190~~ ~~145~~ 175).

`case.toml` states two constraints judged at resolve: vLLM's startup check (one request of
`max_model_len` fits G1, `_check_enough_kv_cache_memory` in 0.30.0) and the corpus's longest
prompt within that length. A G1 that fails the first is refused before anything is planned.

Unsettled: no capture of LMCache with Scout (109B does not fit the laptop; the lab rig's), and
nothing measured on a B200; the compute constants a roofline at a chosen 40 % (prefill) and 75 %
(decode bandwidth), interim (`compute_interim 1`); vLLM's `gpu_memory_utilization` and
activations not taken off G1, as in `agentx-tiered`; MoE lockstep across data-parallel ranks not
modelled, a stated limit (`model-architecture = "moe"`); its load point from those constants and a
placeholder threshold, not the WG's.
