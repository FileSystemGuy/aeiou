# `agentx-tiered`: an unsettled case of `lmcache_local_disk_tiered`

The AgentX session generator (`kit/agentx.py sessions`, fitted to the whole corpus:
`kit/sessions.fit.json`) on one engine with the whole cache hierarchy modelled, G1 to G3 at the
WG's example sizes (`DESIGN_REVIEW.md` §3.99, note "Tier names"): G1 is 180 GiB of HBM less
Llama 3.1 8B's bf16 weights (21,125 blocks of 64 tokens), G2 490 GiB of host DRAM (15,680
chunks), G3 a 7.68 TB drive (228,881 chunks), at the model's 128 KiB of KV a token.

The model is dense and the engine one GPU (TP 1), so neither tensor nor expert parallelism
applies: a chunk is one file, loaded whole before the request's prefill by LMCache's multi-process
server, asynchronously, so a late load delays that request's first token and stalls no other
request. LMCache's layer-by-layer loading is not modelled (`DESIGN_REVIEW.md` §3.100, "Tensor
parallel, not expert parallel", 2026-12-05).

## Characteristics

At seed 1 and one replica (one engine of Llama 3.1 8B at TP 1, 40 sessions a copy alive at W on
16 slots, W and M 1,800 s, Scout's interim compute; [`shape.json`](shape.json), measured
~~2026-12-21, sessions drawn as whole corpus trees~~ 2026-12-28, a main agent's waits in two modes,
its growth by its request's index, and a sub-agent's opening from its sibling's, brief item 74):
~~997,407~~ 1,125,772 ops, ~~356,706~~ 372,434 `stat`, ~~195,058~~ 230,724 `open` and as many
`close`, ~~139,532~~ 169,559 whole-file reads of 32 MiB (~~4.3~~ 5.2 TiB), ~~55,526~~ 61,165 files
written and renamed into place (~~1.7~~ 1.9 TiB), one `mkdir`, and no `unlink`: G3 never reaches its
watermark, so its eviction path is not exercised. Some ~~2.5~~ 2.8 chunks read for every file written;
0.77 of the bytes read, 3.9 metadata calls a data call, nearly every read a re-read of a file this
run wrote, the reads skewed. The engine is saturated: its 16 slots, each held through a reply's
decode, keep a request waiting a p50 of ~~52 s~~ 59.4 s for one on ideal storage (the dry run's `group admit`), so its time
to first token is the slots'.
The plan is cut at W + M on the demand clock, so it is a tenth of the 2026-12-02 plan, whose
sessions ran to their ends over 51.9 hours. [`DESCRIPTION.md`](DESCRIPTION.md) is the
whole abstract at these parameters, and the case's row of [`CATALOG.md`](../../../../CATALOG.md)
its attributes beside the others'.

## Fidelity

As the mechanism's (`../../README.md`, "Fidelity"), plus:

**Kind.** `unsettled`, at 1 replica: the load is the scratch port's, not the WG's operating
point (brief item 74), and no job stands behind it.

**Evidence.** No capture of its own: the calls are those captured on Qwen2.5-0.5B with two
adapters; Llama 3.1 8B and one adapter alone were not traced.

**Matches.** The mechanism's; its own counts are held to nothing.

**Reproducibility.** Demand ~~`625f8b5e2e2c5331` (8,103 statements)~~ ~~`82bf35b206736a5d` (13,805
statements)~~ ~~`25982de704b94efa` (15,598 statements)~~ `decd46145c71ad8d` (15,876 statements) and plan fingerprint ~~`9ca1eb8c072d9882`~~
~~`9b75559d195c86b3`~~ ~~`a66758418dab2e53`~~ ~~`57bccb902ffaf384`~~ `9d9cb7a7dd4a7b82` (2026-12-29, brief item 101: a load takes one loop index, not two; the ops the same) at seed 1 and one replica (`aeiou dry-run`, 2026-12-28, brief item 74's two-mode waits, growth by index, and openings; 2026-12-21,
brief item 74's session trees; before it 2026-12-04, stage 4 of brief item 83 (i)); across seeds
`stable = false`, `read_share`, `metadata`, `reread`, and `skew` moving.

**Comparability.** Demand-level, as the mechanism's: `--results`, `--expect-demand
decd46145c71ad8d` at seed 1 and one replica, the dry run fed the log, the gate after the run.

**Limits.** G1 is 180 GiB less the weights, vLLM's `gpu_memory_utilization` and activations not
taken off; no unlink at these sizes; and the mechanism's limits.

Its kind is not settled: ~~`aeiou run` refuses a timeline until brief item 72 (7) is built, so the
case is checked and dry-run only;~~ (`aeiou run` runs it since item 72 (7), 2026-11-13/14) 40
sessions over an hour on 16 slots is the scratch port's load, not the WG's operating point (item
72 (1), the ramp, and item 74's retargeting decide it); and the ~~calls on a chunk file are the
in-process connector's, until item 74 captures the multi-process `fs_native` adapter~~ calls on a
chunk file and the rules of a lookup are, since 2026-11-23 (brief item 70), those of LMCache's
multi-process server with one `fs_native` adapter, the `_g4` abstract's with G4 left out (captured
with two adapters; one alone read from the source, not traced). At these sizes G3 never reaches
its watermark within the run, so no file is unlinked; G1 and G2 hold far less than the sessions'
contexts, so most reuse is read from G3.

Since 2026-12-01 the sample is a node's: item 84's stage 1 (contract 0.31, commit 9a21a39) made
a case a node's copies sharing its G3 rather than one engine, and the chunk reads rose from
969,633 to 3,414,253 at seed 1 and one replica; item 87 (2026-12-02) retired the padding that
shifted the draws, giving 3,278,808 and one demand for every KV case. The counts and
fingerprints are those of "Characteristics" above; those below are earlier samples.

Since 2026-11-29 the abstract's timeline follows the run (`order: run`, contract 0.30; the
mechanism's README, "The order follows the run, and the demand is stated"): `aeiou run` needs
`--results PREFIX`, its operations follow the storage under test, and what a result is compared
by is the demand (~~`d801c1f5e4d28cd1` over 5,666 statements at seed 1~~ since 2026-12-28 the one under
"Reproducibility" above; `aeiou dry-run`'s
`demand` line; `aeiou run --expect-demand`). The plan below, what storage that answers at once
would be asked, is unchanged, its fingerprint `386f680859e89969`.

Since 2026-11-29 a prompt is built from its own agent's earlier prompts alone (the mechanism's
README, "An agent's own pool"), and the sample changed again: at seed 1, 89,168 files written,
969,633 chunks read (29.6 TiB), 2,089,220 stats, fingerprint `386f680859e89969`. The counts in
the next paragraph are the sample before it.

Its sample and its counts changed with that. At seed 1 and one GPU, over the plan's 51.9 hours
(the sessions arrive in the first): 89,806 files written, 1,048,256 chunks read (32.0 TiB), and
2,133,110 stats, where the in-process form had 87,868 written and 186,137 read. The reads are
5.6 times as many because the server loads every chunk of a hit that G2 lacks, the ones the GPU
already holds too, where the in-process connector read from the chunk the GPU held on; that rule
is read from the server's source and not traced. The first planned hour holds 34,352 of the
writes and 48,943 of the reads.

No capture: the tiers' behaviour ~~is~~ was held to LMCache 0.5.5's own `LRUEvictionPolicy`
request by request (`DESIGN_REVIEW.md` §3.99, addendum "Built"), not to a trace, in the in-process
form; that is the in-process policy and was not held again for the multi-process server's form
(2026-11-23).
