# `agentx-scout-h100`: an unsettled case of `lmcache_local_disk_tiered`

The AgentX sessions (`kit/agentx.py sessions`, `kit/sessions.fit.json`) served by
Llama-4-Scout-17B-16E on vLLM with LMCache, one engine of TP 8 a node of eight H100s (brief
item 85, E6; `DESIGN_REVIEW.md` §3.100, the notes "The case's model: a 1M-context engine,
Llama-4-Scout proposed" and "Item 85's stage B: the nodes and the rank files built"). The
sessions are a 1M-context Claude's; Scout serves them at vLLM's documented 1,000,000-token
`max_model_len` on 8×H100 (the corpus's longest prompt is 989,824 tokens).

## Characteristics

At seed 1 and one replica (one engine of TP 8 on one node, 40 sessions over an hour on 16 slots;
[`shape.json`](shape.json), measured 2026-12-02 at contract 0.35): 135,247,073 ops, every chunk
call issued for each of its 8 KV-rank files of 6 MiB: 55,476,368 `stat`, 26,183,872 `open` and as
many `close`, 25,160,128 whole-file reads (144.0 TiB), 1,023,744 files written and renamed into
place (127,968 chunks, 5.9 TiB), 195,344 `unlink`s (G3, a 7.68 TB drive, evicts within the run),
one `mkdir`. 0.94 of the bytes read, 4.2 metadata calls a data call, nearly every read a re-read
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

**Reproducibility.** Demand `625f8b5e2e2c5331` at seed 1 and one replica, the same sessions as
`agentx-tiered`; across seeds `stable = false`, `read_share`, `metadata`, and `skew` moving.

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
ranks not modelled, a stated limit (`model-architecture = "moe"`); 40 sessions a copy over an
hour on 16 slots, not the WG's operating point.
