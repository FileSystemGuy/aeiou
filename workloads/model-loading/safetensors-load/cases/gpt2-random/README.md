# `gpt2-random`: an example case of `safetensors_load`

An **example case**: a configuration small enough to trace, chosen to show that the abstract
issues the application's calls; not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

`params.json` (safetensors_load): Fitted to the 2026-10-01 trace of from_pretrained: the tensor table of the kit's five shards (GPT-2 shape, 6 layers, random weights); tp 1, every tensor whole.

## Characteristics

At 1 replica, `tp` 1 (`shape.json`, seeds 1 to 3): one process reads three 4 KiB JSON files and
five shards modeled at 125.0 MiB (625.0 MiB for `aeiou datagen` to write), every tensor whole:
156 ops, 92 reads (8 bytes to the 125 MiB embedding; read runs 80 MiB, requests 16 MiB),
16 `fstat`, 13 `open` and `close`, 8 `stat`, 6 `lseek`, 5 `fadvise`, 3 `ioctl`; 417.3 MiB read,
nothing written, nothing re-read; metadata 0.54 ops per data op.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at
these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side,
[`CATALOG.md`](../../../../CATALOG.md).

## Fidelity

As the mechanism's, plus:

**Kind.** Example, at 1 replica of `tp` 1, the count it was traced at.

**Evidence.** The capture of 2026-10-01 (transformers 5.18.0, safetensors 0.8.0), its verdict
`nothing-judged`: the data path is a mapping `strace` cannot see. The tensor table is
`aeiou-params safetensors` on the kit's five shards (sha256 of each in `params.json`).

**Matches.** Every non-read call count but `stat` equals the trace's; 86 reads more, the unseen
touches; 25 `stat`s fewer (`builder/tests/test_trace.py`).

**Reproducibility.** No draws: the same 156 ops at every seed (`stable`, nothing `moving`).

**Comparability.** Operation-level, under `mmap`.

**Limits.** At `tp` 1 the tensor-parallel slicing is not exercised; the shards are modeled at
the largest one's size (131,072,136 bytes).

Its parameters hold at 1 replica, the count it was traced at. Captures:

- `captures/2026-10-01/`: `trace.metrics.json`, `trace.tolerances.json`

The mechanism's README (`../../README.md`) has the commands that made them and what was read
off them.

```
aeiou dry-run ../../safetensors_load.ast.json --replicas 1 --params-file params.json
```
