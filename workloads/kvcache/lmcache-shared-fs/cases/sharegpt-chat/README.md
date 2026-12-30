# `sharegpt-chat`: an example case of `lmcache_shared_fs`, `lmcache_shared_fs_reader`

An **example case**: a configuration small enough to trace, chosen to show that the abstract
issues the application's calls; not a job anyone runs as a benchmark (`DESIGN_REVIEW.md` §3.66).

## Characteristics

At seed 1 and one replica ([`shape.json`](shape.json), measured 2026-12-04, the draws moved once by contract 0.40): the writer 9,453 ops,
1,464 `stat`, 1,086 opens (each with Python's `fstat`, `ioctl`, `lseek`, and a `close`), 1,398 reads
(2.05 GiB), 774 writes (header and chunk) and 387 `rename`s (1.13 GiB), 3 MiB chunks, 0.66 of the
bytes read; the reader 8,748 ops, 1,622 `stat`, 1,018 opens, 2,036 reads (2.98 GiB), nothing
written. Its prefix datasets (generated, read-only): 4 files (2 system prompts) and 338 (50
sub-agent prefixes). [`DESCRIPTION.md`](DESCRIPTION.md) is the whole abstract at these parameters,
and the case's row of [`CATALOG.md`](../../../../CATALOG.md) its attributes beside the others'.

## Fidelity

As the mechanism's (`../../README.md`, "Fidelity"), plus:

**Kind.** `example`, at 1 replica, the count it was traced at.

**Evidence.** Its own captures, `captures/2026-11-05/` (eBPF) and `captures/2026-11-05-strace/`
(the same load), each a writer and a reader; `capture.toml`: reader `accepted`, writer
`not-accepted` in both, the one row outside with its reason in `writer.trace.tolerances.json`.

**Matches.** The mechanism's; `builder/tests/test_trace.py` repeats both dry runs and judgements.

**Reproducibility.** The fingerprint repeats at one seed; across seeds `stable = false`, the
writer's `read_share` and `reread` moving, the reader's `reread`.

**Comparability.** Operation-level, by the fingerprint and the lock's workload id.

**Limits.** 300 requests on one small engine: a trace-sized example, not a benchmark load; and
the mechanism's limits.

`reader.params.json` (lmcache_shared_fs_reader): Fitted by ../lmcache-local-disk/kit/fit.py to the 2026-10-02 replay of ShareGPT through vLLM 0.30 + LMCache 0.5.5 (fs:// remote backend): Qwen2.5-0.5B (12,288 bytes per token, context 4,096), 300 requests, 8 conversations open and served in turn by one client, 2 system prompts of 466 tokens, 96 MiB of GPU KV memory. The same values in both files: the reader is run with the writer's parameters.

`writer.params.json` (lmcache_shared_fs): Fitted by ../lmcache-local-disk/kit/fit.py to the 2026-10-02 replay of ShareGPT through vLLM 0.30 + LMCache 0.5.5 (fs:// remote backend): Qwen2.5-0.5B (12,288 bytes per token, context 4,096), 300 requests, 8 conversations open and served in turn by one client, 2 system prompts of 466 tokens, 96 MiB of GPU KV memory. The same values in both files: the reader is run with the writer's parameters.

Its parameters hold at 1 GPU, the count it was traced at. Captures:

- `captures/2026-11-05/` (the eBPF source) and `captures/2026-11-05-strace/` (strace, the same load): `reader.capture.json`, `reader.trace.metrics.json`, `reader.trace.tolerances.json`, `writer.capture.json`, `writer.trace.metrics.json`, `writer.trace.tolerances.json`

The mechanism's README (`../../README.md`) has the commands that made them and what was read
off them.

```
aeiou dry-run ../../lmcache_shared_fs_reader.ast.json --replicas 1 --params-file reader.params.json
aeiou dry-run ../../lmcache_shared_fs.ast.json --replicas 1 --params-file writer.params.json
```
