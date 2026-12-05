# `agentx-scout-b200`: an unsettled case of `lmcache_local_disk_tiered`

The AgentX sessions (`kit/agentx.py sessions`, `kit/sessions.fit.json`) served by
Llama-4-Scout-17B-16E in FP8 on vLLM with LMCache, one engine of TP 8 a node of eight B200s (brief
item 85, E6; `DESIGN_REVIEW.md` §3.100, the notes "The case's model: a 1M-context engine,
Llama-4-Scout proposed", "Item 85's stage B: the nodes and the rank files built", and "Scout's
variance, and the case moved to B200"). The sessions are a 1M-context Claude's; Scout serves them
at vLLM's documented 1,000,000-token `max_model_len` (the corpus's longest prompt is 989,824
tokens). This was `agentx-scout-h100` until 2026-12-04, when the user moved the reference to B200 in
FP8 (an H100 too old to load a strong system under test) and retired the H100 case.

## Characteristics

At seed 1 and one replica (one engine of TP 8 on one node, 160 sessions a copy alive at W on
1,024 slots, W and M 1,800 s, H 0; [`shape.json`](shape.json), measured 2026-12-04 at contract
0.40): 63,105,865 ops, every chunk call issued for each of its 8 KV-rank files of 6 MiB:
17,632,760 `stat`, 14,080,096 `open` and as many `close`, 12,020,720 whole-file reads (68.8 TiB,
about 21 GB/s over the hour), 2,059,376 files written and renamed into place (257,422 chunks,
11.8 TiB), 1,173,440 `unlink` (G3, a 7.68 TB drive, fills and evicts within the hour), one
`mkdir`. 0.86 of the bytes read, 3.5 metadata calls a data call, nearly every read a re-read of a
file this run wrote, the reads close to uniform. [`DESCRIPTION.md`](DESCRIPTION.md) is the whole
abstract at these parameters, and the case's row of [`CATALOG.md`](../../../../CATALOG.md) its
attributes beside the others'.

## Fidelity

As the mechanism's (`../../README.md`, "Fidelity"), plus:

**Kind.** `unsettled`, at 1 replica (the reasons at the end).

**Evidence.** No capture of LMCache with Scout, of any engine of TP > 1, or of anything on a B200.
The model's numbers are read from its `config.json` and `model.safetensors.index.json` (unsloth's
mirror; the FP8 weights' size from RedHatAI's FP8-dynamic checkpoint) and vLLM's Llama 4 post; G1
under vLLM's hybrid allocator, and `max_num_seqs`, are read from vLLM's source, not traced. The
compute constants are a roofline with a chosen utilization, no measurement of Scout on B200 having
been found (`b200x8.params.json`'s doc names each source and what it is worth).

**Matches.** The mechanism's; a chunk's 8 rank files, named by rank, is LMCache 0.5.5's keying
read from its source; vLLM's startup check is a constraint judged at resolve.

**Reproducibility.** Demand `3e4e6fda16a3fb5f` at seed 1 and one replica (2026-12-04, contract
0.40's sites, 160 sessions a copy); plan fingerprint `9354ac8eac5e5bbf`; across seeds `stable =
false`, `read_share`, `reread`, and `skew` moving.

**The load point** (brief items 83 (i) and 90; `DESIGN_REVIEW.md` §3.100, "Stage 4, built" and
"Scout's variance, and the case moved to B200"). Its SLA, `result.group.ttft.p99_c95_s <= 4.0`, and
the host's lateness budget, `late_p99_s <= 0.2` (invalid past it), both placeholders until the
WG's; `alpha = 0.5`. `sessions_copy` 160 is the largest whose floor on ideal storage, over twelve
seeds pooled (82,298 judged requests), has its p99's 95 % bound under α × T = 2.0 s: 1.986 s (p99
1.889 s; 140 sessions 1.871 s, 320 saturated at 27.4 s), the demand's own prefill about 0.29 s of
it at p99, the rest one prefill at a time on the engine. So the knob stands at α × T's edge, as
the rule puts it: a run of four or more engines meets T on ideal storage at every seed tried, one
engine in about 92 % (WGRulesToDo 52, a minimum run size). At seed 1 alone the floor's p99 is
2.14 s. Each turn's latency on ideal storage at seed 1: 731 judged, p50 0.59 s, p99 897 s, 125 left
open by the cut. A run of the case reports the time to first token's p50, p90, p99, and the p99's
95 % bound, what the storage added past the demand, the host's lateness share, the recompute
time, each cache's fill at W and at the end, this floor (pooled, from `shape.json`) with its α
check, each turn's latency, the counts `requests`, `recompute_tokens`, and `g2_no_room`, and an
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
`life_s` 1,705, and `sessions_copy` 160).

`case.toml` states two constraints judged at resolve: vLLM's startup check (one request of
`max_model_len` fits G1, `_check_enough_kv_cache_memory` in 0.30.0) and the corpus's longest
prompt within that length. A G1 that fails the first is refused before anything is planned.

Unsettled: no capture of LMCache with Scout (109B does not fit the laptop; the lab rig's), and
nothing measured on a B200; the compute constants a roofline at a chosen 40 % (prefill) and 75 %
(decode bandwidth), interim (`compute_interim 1`); vLLM's `gpu_memory_utilization` and
activations not taken off G1, as in `agentx-tiered`; MoE lockstep across data-parallel ranks not
modelled, a stated limit (`model-architecture = "moe"`); its load point from those constants and a
placeholder threshold, not the WG's.
