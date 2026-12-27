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

- `sessions_copy` is 145 (2026-12-21, seeds 1 to 12 pooled, sessions as whole corpus trees,
  H = 0), giving about 5.0 judged requests a second an engine. That point was calibrated on a young
  population; the mechanism's §9 explains why it must be redone on the steady-state start.
  **[Under study]** In a 6-hour steady population the floor's p99 is 4 to 6.5 s by seed at an
  equivalent `sessions_copy` of 232 (2.2 to 3.2 judged requests a second, a working set of 1.0 to
  1.1 times G3), and the knee lies between 326 and 358. These are search points, not the
  calibration, which is item 74's step C over at least 8 seeds.
- G3's turnover at that load: 790 to 1,500 s (median about 1,060 s), so h = max(W, 2 × T_G3) is
  about 2,100 to 3,000 s. It is to be measured at the calibrated point and recorded here.
- The break-even bandwidth with recompute, under the interim constants: 33.5 GB/s a node at the
  median of loaded bytes without queueing, 84 to 112 GB/s with queueing.

## 3. Fidelity

The verdict at 145, seeds 1 to 12 (2026-12-21, before the two-mode waits; to be rerun on the
steady-state start): both links hold on every measure.
- Link 1, the abstract against the generator: loads W1 2.6 % and D 0.012.
- Link 2, the generator against the corpus: loads W1 8.6 % and D 0.038; requests +3.6 %; loaded
  +0.4 %; stored +6.0 % against a band of 7 %.

## 4. Threats to validity, this case's

- **The compute constants are a roofline.** Every zero point of the gates, the break-even, the
  knee, and the calibration depend on them. They must be measured: Scout in FP8 at TP 8 on B200
  under vLLM, over a grid of new tokens and context length, fitted to a, b, and c; the same runs
  would settle whether prefills run one at a time.
- **Untraced on this hardware.** No capture exists of LMCache under Scout, at TP 8, or on a B200.
- **Scout serves Claude Code's sessions.** The corpus's prompts were sized by Claude's tokenizer
  and context, not Scout's; Scout's own agents' sessions would differ.
