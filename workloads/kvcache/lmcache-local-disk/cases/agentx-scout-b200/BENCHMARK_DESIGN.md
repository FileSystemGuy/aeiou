# agentx-scout-b200: the use case's benchmark design

As the mechanism's [`BENCHMARK_DESIGN.md`](../../BENCHMARK_DESIGN.md), plus this case's
configuration, calibration, fidelity verdict, and threats. Written by hand on 2026-12-26 and kept
true as the case changes; the values are read from `b200x8.params.json` and
`llama4-scout.params.json`, whose `doc` strings give each one's source, and the tags are the
mechanism file's.

## 1. Configuration

| Value | This case | Source and grade |
|---|---|---|
| Model | Llama-4-Scout-17B-16E in FP8, KV cache at bf16, 48 layers (12 global, 36 chunked-local with a window of 8,192 tokens), 196,608 bytes of KV a token, `max_model_len` 1,000,000 | the model's `config.json` and the FP8 checkpoint vLLM serves [mechanism 7]; read |
| Accelerator, parallelism | an HGX B200 node, 8 GPUs; TP 8, so one engine a node | the user's choice, 2026-12-04 **[WG]** |
| Chunk | 256 tokens, 50,331,648 bytes, one 6 MiB file a KV rank | LMCache 0.5.5's layout; read |
| G1 | 1,325,357,880,320 bytes: the node's HBM less Scout's FP8 weights | derived |
| G2, G3 | 490 GiB of host DRAM; a 7.68 TB drive a server | the WG's example sizes **[WG]** |
| `slots` | 1,024, vLLM's `max_num_seqs` on a GPU of at least 160 GiB | vLLM's source; read |
| Compute | prefill a 30 ms, b 2,431 ns, c 1.7067×10⁻¹¹ s; decode 30 ms a token | **interim**: a roofline at 40 % of the node's dense FP8, no published measurement of Scout on B200 found (searched 2026-12-04) |
| W, M | 1,800 s each | interim, stage 4 of brief item 83 (i) |
| α, T | 0.5, 4 s | placeholders **[WG]** |

## 2. Calibration

- `sessions_copy` is ~~145 (2026-12-21, seeds 1 to 12 pooled, sessions as whole corpus trees,
  H = 0), giving about 5.0 judged requests a second an engine~~ 175 (2026-12-29, seeds 1 to 48
  pooled, H = 0, the floor's p99 bound 1.771 s against 2.0 s, 180 over at 2.074 s), giving about
  5.6 judged requests a second an engine (6.3 at seed 1). On ideal storage a run of four engines
  meets T about nine times in ten (90.6 %), the same at 145 (91.1 %): the twelve seeds that gave
  145 were lucky (the case's `README.md`). That point was calibrated on a young
  population; the mechanism's §9 explains why it must be redone on the steady-state start.
  **[Under study]** In a 6-hour steady population the floor's p99 is 4 to 6.5 s by seed at an
  equivalent `sessions_copy` of 232 (2.2 to 3.2 judged requests a second, a working set of 1.0 to
  1.1 times G3), and the knee lies between 326 and 358. These are search points, not the
  calibration, which is item 74's step C over at least 8 seeds.
  **[Decided 2026-12-28]** At the steady state the case is calibrated at 0.85 of the knee (the
  mechanism's §9), as its own step after this branch is merged; the case switches to it with the
  paired gates. Until then it stays at H = 0, `sessions_copy` checked by today's rule over 48 seeds
  pooled (done 2026-12-29: 175, above).
- G3's turnover at that load: 790 to 1,500 s (median about 1,060 s), so h = max(W, 2 × T_G3) is
  about 2,100 to 3,000 s. It is to be measured at the calibrated point and recorded here.
- The break-even bandwidth with recompute, under the interim constants: 33.5 GB/s a node at the
  median of loaded bytes without queueing, 84 to 112 GB/s with queueing.

## 3. Fidelity

The verdict at 175, seeds 1 to 12, H = 0 (2026-12-29, the two-mode waits, growth by index, and
openings): both links hold on every measure. Link 1: requests −0.6 %, stores +1.5 %, loads W1
1.2 % and D ~~0.011~~ 0.010. Link 2: requests +2.6 %, loads +2.0 %, stores +4.4 %, loads W1 5.8 % and D
0.024, stores W1 5.4 % and D 0.021.

~~The verdict at 145, seeds 1 to 12 (2026-12-21, before the two-mode waits; to be rerun on the
steady-state start): both links hold on every measure.~~
- ~~Link 1, the abstract against the generator: loads W1 2.6 % and D 0.012.~~
- ~~Link 2, the generator against the corpus: loads W1 8.6 % and D 0.038; requests +3.6 %; loaded
  +0.4 %; stored +6.0 % against a band of 7 %.~~

On the steady-state start (2026-12-27, B against a full walk, a 6-hour population at 440 arrivals
a copy, the two-mode waits; scratch): ~~link 1 holds, though its stores are~~ link 1 fails on stores alone,
+7.2 % ± 18.3 % against a band of 7 % (first misread as holding; corrected 2026-12-28). Link 2 fails on stores: +22.4 % over 24 seeds, bootstrap [+13.7, +26.0], and each
request's stores W1 19.6 %; requests and loads hold. The cause is where a main agent's growth falls
and content another agent sent (the mechanism's 4.5 and 4.6, **[Decided]**); with both, in scratch,
link 2 holds: stores +0.9 %, bootstrap [−6.3, +4.1], W1 4.8 %. ~~To be judged again once built~~
(`DESIGN_REVIEW.md` §3.100, "Item 74: the generator's stores bias, found"). Built and judged
2026-12-28, 24 seeds: link 2 holds on every measure (stores +5.5 %, bootstrap [−2.0, +9.1], each
request's stores W1 4.2 %); link 1 still fails on stores alone (+8.3 % ± 10.6 % against 7 %), as
before the build, and a check by lane finds no difference of content at its power. A full
positional match, which would make link 1 exact, is proposed, not decided ("Item 74: the build
judged").

## 4. Threats to validity, this case's

- **The compute constants are a roofline.** Every zero point of the gates, the break-even, the
  knee, and the calibration depend on them. They must be measured: Scout in FP8 at TP 8 on B200
  under vLLM, over a grid of new tokens and context length, fitted to a, b, and c; the same runs
  would settle whether prefills run one at a time.
- **Untraced on this hardware.** No capture exists of LMCache under Scout, at TP 8, or on a B200.
- **Scout serves Claude Code's sessions.** The corpus's prompts were sized by Claude's tokenizer
  and context, not Scout's; Scout's own agents' sessions would differ.
