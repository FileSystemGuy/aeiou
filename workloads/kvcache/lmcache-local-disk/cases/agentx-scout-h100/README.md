# `agentx-scout-h100`: an unsettled case of `lmcache_local_disk_tiered`

The AgentX sessions (`kit/agentx.py sessions`, `kit/sessions.fit.json`) served by
Llama-4-Scout-17B-16E on vLLM with LMCache, one engine of TP 8 a node of eight H100s (brief
item 85, E6; `DESIGN_REVIEW.md` §3.100, the notes "The case's model: a 1M-context engine,
Llama-4-Scout proposed" and "Item 85's stage B: the nodes and the rank files built"). The
sessions are a 1M-context Claude's; Scout serves them at vLLM's documented 1,000,000-token
`max_model_len` on 8×H100 (the corpus's longest prompt is 989,824 tokens).

## Characteristics

At seed 1 and one replica (one engine of TP 8 on one node, 13 sessions a copy alive at W on 16
slots, W and M 1,800 s, H 0; [`shape.json`](shape.json), measured 2026-12-04 at contract 0.37):
2,969,129 ops, every chunk call issued for each of its 8 KV-rank files of 6 MiB: 961,616 `stat`,
602,928 `open` and as many `close`, 404,200 whole-file reads (2.3 TiB), 198,728 files written and
renamed into place (24,841 chunks, 1.1 TiB), no `unlink` (G3, a 7.68 TB drive, does not fill in
an hour from empty), one `mkdir`. 0.67 of the bytes read, 4.0 metadata calls a data call, nearly every read a re-read
of a file this run wrote, the reads skewed. [`DESCRIPTION.md`](DESCRIPTION.md) is the whole
abstract at these parameters, and the case's row of [`CATALOG.md`](../../../../CATALOG.md) its
attributes beside the others'.

## Fidelity

As the mechanism's (`../../README.md`, "Fidelity"), plus:

**Kind.** `unsettled`, at 1 replica (the reasons at the end).

**Evidence.** No capture of LMCache with Scout or of any engine of TP > 1. The model's numbers are
read from its `config.json` and `model.safetensors.index.json` (unsloth's mirror) and vLLM's
Llama 4 post (2026-12-01, `DESIGN_REVIEW.md` §3.100, "Item 85's stage B"); G1 under vLLM's
hybrid allocator is read from vLLM's source, not traced.

**Matches.** The mechanism's; a chunk's 8 rank files, named by rank, is LMCache 0.5.5's keying
read from its source; vLLM's startup check is a constraint judged at resolve.

**Reproducibility.** Demand ~~`625f8b5e2e2c5331` at seed 1 and one replica, the same sessions as
`agentx-tiered`~~ `60e7a718e0ca2d3b` at seed 1 and one replica (2026-12-04, 13 sessions a copy,
fewer than `agentx-tiered`'s 40); plan fingerprint `df7a5c0716be3169`; across seeds `stable =
false`, `read_share`, `reread`, and `skew` moving.

**The load point** (brief item 83 (i), stage 4; `DESIGN_REVIEW.md` §3.100, "Stage 4, built"). Its
SLA, `result.group.ttft.p99_c95_s <= 4.0`, and the host's lateness budget, `late_p99_s <= 0.2`
(invalid past it), both placeholders until the WG's; `alpha = 0.5`. On ideal storage (the dry run
at seed 1) the 737 judged requests' time to first token has p50 0.080 s and p99 1.944 s, the
demand's own prefill 1.927 s of it at p99 (a request's new tokens, a + b·n + c·n·(p + n/2) at
P3's interim constants): no threshold under about 1.9 s can be met at α 0.5 by any load.
`sessions_copy` 13 is the largest whose floor stays under α × T = 2.0 s (14: 2.433 s, the slots'
waits starting; 20: 30.6 s, saturated), interim with the constants. A run of the case reports
(stage 6, 2026-12-04) the time to first token's p50, p90, p99, and the p99's 95 % bound, what
the storage added to each request past its demand, the host's lateness share, the recompute
time, each cache's fill at W and at the end, this floor with its α check, and an `identity`
object a driver compares to know its k runs are one point; ~~not the turns' latencies~~ and,
since contract 0.39 (the same day), each turn's latency (`result.group.turn.*`, from the human's
input to the first token of the turn's last request; at seed 1 on ideal storage 71 turns judged,
p50 11.1 s, p99 1,397 s, the turns' tools and sub-agents most of it, and 9 left open by the cut,
`result.group.turn.open`) and the counts `requests` (737 judged), `recompute_tokens`, and
`g2_no_room` (`result.count.NAME[.judged]`). Neither moved the demand or the floor.

**Comparability.** Demand-level, as the mechanism's.

**Limits.** A chunk's rank files are counted, stored, and evicted together (a stated assumption);
MoE lockstep across data-parallel ranks is not modelled; and the mechanism's limits.

Two fragments: `llama4-scout.params.json`, the model's (196,608 bytes of KV a token over its 48
layers, a chunk of 256 tokens 48 MiB, one file a KV rank of 6 MiB at TP 8, LMCache 0.5.5
storing the 36 chunked-local layers as full attention; G1 keeping every token of the 12 global
layers, 49,152 bytes a token, and a window of 8,192 tokens of the local ones a running request),
and `h100x8.params.json`, the node's (TP 8, 8 GPUs a node, G1 the node's 640 GiB of HBM less
Scout's 217,283,587,072 bytes of bf16 weights, G2 and G3 the WG's example sizes a server).

`case.toml` states two constraints judged at resolve: vLLM's startup check (one request of
`max_model_len` fits G1, `_check_enough_kv_cache_memory` in 0.30.0) and the corpus's longest
prompt within that length. A G1 that fails the first is refused before anything is planned.

Unsettled: no capture of LMCache with Scout (109B does not fit the laptop; the lab rig's); the
H100's 80 GB read as 80 GiB, not checked against `nvidia-smi`; vLLM's `gpu_memory_utilization`
and activations not taken off G1, as in `agentx-tiered`; MoE lockstep across data-parallel
ranks not modelled, a stated limit (`model-architecture = "moe"`); ~~40 sessions a copy over an
hour on 16 slots, not the WG's operating point~~ its load point, 13 sessions a copy from P3's
interim constants and a placeholder threshold, not the WG's.
