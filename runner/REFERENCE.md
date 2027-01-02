# `aeiou`: the runner

Layer 3 of `GRAMMAR_OPTIONS.md` Option D: the Rust program that loads the AST contract
(`schema/`), validates it, and executes it. This directory is a Cargo workspace; the crate
`aeiou` builds the `aeiou` binary (`PROJECT_BRIEF.md` §8 naming). Nothing here depends on
Python.

```
cd runner
cargo build --release
cargo test --release
./target/release/aeiou check $(find ../workloads -name '*.ast.json')
./target/release/aeiou dry-run --case jpeg-50m --workloads ../workloads --replicas 8 --seed 1
./target/release/aeiou dry-run --case chat-64-slots --workloads ../workloads --case-run lmcache_shared_fs --replicas 1 \
    --param concurrency=2 --param requests=20 --gpu 0 --steps 1..2 --limit 50
./target/release/aeiou datagen --case jpeg-50m --workloads ../workloads --root /mnt/sut --param samples=4000
./target/release/aeiou run --case jpeg-50m --workloads ../workloads --root /mnt/sut --replicas 8 --seed 1 \
    --param samples=4000 --param steps=50 --posix sync
./target/release/aeiou dry-run ../workloads/model-loading/safetensors-load/safetensors_load.ast.json --replicas 8 \
    --params-file ../workloads/model-loading/safetensors-load/params/synthetic.params.json      # a parameter file (§4)
```

## 1. What exists (2026-09-30)

| Command | What it does |
|---|---|
| `aeiou check FILES…` | Loads each AST, validates it (structure plus rules ~~V1–V27~~ V1–V29, V28 2026-10-22, V29 2026-11-02), prints its canonical SHA-256 and op-kind counts in the same format as `schema/check.py`. CI diffs the two outputs. |
| `aeiou dry-run AST --replicas R [--seed S] [--params-file FILE]… [--param k=v]…` | Prints its options, then walks every actor instance without I/O (a walk past 10 s says every 10 s on standard error how far it is, `dryrun::Progress`): op counts by kind and phase, bytes read and written, emulated compute, barriers, and the **workload fingerprint**. `--ranks R` adds the most actors and bytes read of a host, its share of every template as `aeiou run` splits it, against this host's DRAM. Then each dataset's projection: samples, files, directories, mean file, and total bytes, what `datagen` writes (`project.rs`, 2026-10-13). `--gpu g [--steps a..b] [--limit n]` prints one instance's op stream as it is walked; since 2026-12-30 it walks that instance alone, on one thread, and the counts are its own, its hashes `instance g's part of the fingerprint` (it walked them all on one thread and kept the lines until the end), unless `--ranks`, `--metrics`, `--metrics-json`, `--emit-trace`, or `--instances` asks for what only the whole run has. `--[no-]metrics [--metrics-block BYTES] [--metrics-sample N] [--metrics-json FILE]` adds the locality metrics of the stream (§10). `--instances FILE [--instance-let NAME]...` (2026-12-04, brief item 90) writes each judged measured-group instance a JSON line: its measure, actor, its lane's indices where it ended, its starts and D on the planned and the demand clock, and the bindings named (null out of scope), what a percentile's tail is made of; `aeiou-catalog` pools a windowed case's twelve seeds' from it. An option given without the one it narrows (`--steps`, `--limit` without `--gpu`; `--metrics-block`, `--metrics-sample` without `--metrics` or `--metrics-json`) is a usage error that lists what it needs (§15), never ignored. |
| `aeiou datagen AST --root DIR [--endpoint NAME=DIR]… [--params-file FILE]… [--param k=v]… [--dedupe D] [--compress C] [--writers N] [--dataset NAME]… [--progress-secs S] [--[no-]ignore-space] [--ranks R --rank r --coordinator HOST:PORT]` | Writes every dataset the abstract declares under `DIR`, names, sizes, and chunks from the definition and the dataset seed, content per §5, in parallel by id with `O_DIRECT`, the manifest `.aeiou-dataset.json` at each dataset root first `writing`, rewritten every `--progress-secs` with what is not yet written, and `complete` at the end. On several hosts each rank claims runs of the ids from rank 0's queue and reports its progress, and rank 0 writes the manifests, `complete` once every rank has reported (§5). `--resume ROOT`, `--grow N ROOT`, `--shrink N ROOT`, `--settle ROOT` in place of the abstract finish, change, or settle the dataset at ROOT from its manifest (§5); Ctrl-C or `SIGTERM` stops every host, exit 130 (143). Refuses a non-empty root (datasets are read-only, V12), and, on rank 0 before anything is written, bytes to write beyond the free space `statvfs` reports at a directory root (`--ignore-space` writes anyway; §5, *Space*). Prints each dataset's id. |
| `aeiou run AST --replicas R --root DIR [--endpoint NAME=DIR]… [--seed S] [--params-file FILE]… [--param k=v]… [--[no-]subset] [--posix sync\|io_uring\|posix-aio\|libaio\|mmap] [--cache per-open\|direct] [--s3 blocking\|async] (default: the abstract's, `sync` and `per-open` when it declares none) [--threads N] [--aio-depth N] [--mmap-mode fault\|populate\|willneed] [--mmap-consume touch\|copy] [--iowq-max-workers N] [--sqpoll IDLE_MS [--[no-]sqpoll-shared]] [--[no-]defer-taskrun] [--[no-]coop-taskrun] [--time-scale X] [--buffer-mib N] [--write-compress C] [--[no-]clean-namespaces] [--expect-fingerprint HEX] [--expect-dataset-id SHA]… [--ranks R --rank r --coordinator HOST:PORT] [--rank-rotate k] [--max-gap SECS] [--[no-]require-cold] [--[no-]drop-caches] [--[no-]ignore-limits] [--[no-]ignore-space] [--on-certain-failure stop\|continue] [--lag-ceiling SECS] [--expect-demand HEX] [--results PREFIX [--[no-]series] [--[no-]report-takes]] [--config FILE]` | Executes the abstract against `DIR` on one host, or on several with the coordinator (§4, §6): checks every dataset against its manifest and every input namespace against the manifest of the run that wrote it, requires empty output namespace roots, runs one OS thread per actor and sub-actor with blocking POSIX calls (`sync`) or multiplexes them over one `io_uring` per event-loop thread (`io_uring`, §8), checks every result structurally, prints latency histograms, per-phase totals, per-step stall and busy fraction, and the fingerprint, and leaves `.aeiou-namespace.json` at every namespace root it wrote. `--results PREFIX` makes the run's directory, `PREFIX-<UTC time>/`, and writes the same there as JSON with the run's other files (§12). Every option but the workload's identity may also come from the environment (`AEIOU_<FLAG>`) or a TOML config file, command line first (§14); every subcommand prints what it resolved and from where. |
| `aeiou-launch [-p PORT] HOST… -- aeiou run ARGS…` | Starts rank *i* on the *i*-th host over ssh with `--ranks`, `--rank`, and `--coordinator HOST0:PORT` appended (§6). |

Not yet: the other asynchronous backends (~~`libaio`, `posix-aio`, `mmap`,~~ **built
2026-10-01**, §9; `gds`, `nixl-posix`, `libnfs` not; ~~`io_uring`~~
**built 2026-10-01**, §8), ~~the per-backend counters, `mountstats`~~ (the host counters,
**built 2026-10-01**, §4: task and io-wq worker peaks, CPU, RSS, the mount's NFS RPCs;
backend-specific counters beyond those come with each backend), `--drop-caches` at the
start gate with the residency check and the mount options line (decided 2026-10-01,
`PROJECT_BRIEF.md` §6 item 16), ~~`RLIMIT` startup checks,~~ (**built 2026-10-01**, §11) ~~a JSON report,~~ (**built 2026-10-01**, §12) ~~`--metrics` (`PROJECT_BRIEF.md` §6 item 14),~~ (`--metrics` **built 2026-10-01**, §10; ~~the trace-side tool that computes the same numbers from a real trace is not~~ the trace side is `aeiou-trace`, built 2026-10-01, `builder/REFERENCE.md` §7) ~~and the `trace` node (`replay` until 2026-10-02; designed as `DESIGN_REVIEW.md` §3.58)~~ (the `trace` node **built 2026-10-02**, §13; not yet under the event-loop backends). ~~`stream`
access, container layouts beyond `samples_per_file`~~ (contract 0.2, 2026-09-30: `eval.rs`
computes every offset of a framed container from `format.framing`, `consume` under `stream`
shuffles shards, `fadvise` is the eighteenth op; `tests/layout.rs`). Datagen for format
classes is the Python side (`aeiou-datagen`, `builder/REFERENCE.md`); ~~`aeiou datagen` refuses a
dataset that has a format class~~ since 2026-10-12 `aeiou datagen` built with the cargo feature
`formats` writes TFRecord and WebDataset itself (§5, *Containers*), and HDF5 and Parquet since the same day.

```
aeiou/src/
  ast.rs       the contract as serde types (externally tagged, deny_unknown_fields)
  canon.rs     canonical form and SHA-256, byte-identical to check.py::canonical
  validate.rs  rules V1–V29 and the schema's structural constraints, ported from check.py
  sites.rs     draw sites: the JSON pointer of every draw / pick, hashed (a group's from its name; under `sites: "binding"`, contract 0.40, from its binding's name)
  pattern.rs   path patterns: {id div 1300:05}, {id div files_per_directory:05}, {conv:016x}, {name}
  rng.rs       positional keys, SplitMix64 words, the 4-round Feistel permutation
  eval.rs      the resolved model: parameters, datasets (sizes, layouts, names), namespaces, distributions
  vm.rs        expression evaluation and the walk as a resumable state machine: `next` yields the
               next op, control, or fork event and the VM can be parked between any two; `drive`
               feeds a Sink, with the fork protocol a Sink uses to run `parallel` / `loader` sub-actors
  dryrun.rs    the dry-run Sink, parallel over actor instances, and the report
  metrics.rs   `dry-run --metrics`: the round-robin walk of an instance's sub-actors, reuse distance,
               sequential runs, popularity, request sizes, fan-out and depth, the JSON form (§10)
  backend.rs   the backend kinds, the Backend trait (blocking form), `sync` under either cache mode
  run.rs       `aeiou run`: per-actor state shared by both drivers (files, structural checks,
               recording, namespace bookkeeping), the thread-per-actor Sink, startup checks, report
  uring.rs     the `io_uring` backends: one event loop per thread, a parked VM per task, the buffer
               pool, loop-local channels, barriers through the coordinator's eventfd (§8)
  aio.rs       the `libaio` backends: the kernel AIO context as a second engine of that loop (§9)
  coord.rs     the Coordinator trait, the in-process implementation, the TCP client and the server for several hosts
  gate.rs      the gate after a run whose timeline follows the run: the answers and changes recorded, the judge (§2)
  cold.rs      the cold start before the gate: `--drop-caches`, the kernel's cache sizes around it, the
               `mincore` residency sample of what the run reads, the `--require-cold` refusal
  counters.rs  the host counters around a run: task and io-wq worker peaks sampled from `/proc`,
               `getrusage`, and the `mountstats` delta of the mount `--root` is on (§4)
  limits.rs    the limits before the gate: the estimate of open files and threads from a bounded walk,
               a `parallel` or `loader` of more than 2^20 sub-actors at once refused by name (2026-12-30),
               the soft limits raised, the refusal that names the limit (§11)
  report.rs    `run --results`'s report: the run's identity, results, and verdict as JSON (§12)
  results.rs   the run's directory (`--results`) and the gate's check that it is shared and apart from the storage under test (§12)
  payload.rs   positional content (SFC64 in 4 KiB pieces, `aeiou-positional/4`), the manifest
  datagen.rs   `aeiou datagen`: runs of ids from one queue, the manifest's progress, resume, grow,
               shrink, settle (§5)
  formats.rs   the container writers of `datagen` (cargo feature `formats`; §5, *Containers*)
  project.rs   a dataset's projection: what `datagen` writes, printed by `dry-run`, checked by `datagen`
  endpoint.rs  `--endpoint`: where each dataset and namespace lives (§4, §16)
  object.rs    the object engine, `object_store` behind the cargo feature `object` (§16)
  trace.rs     the `trace` node (§13)
  strace.rs    `aeiou-trace`: an strace read as its calls, descriptor tables through `clone` and `dup`,
               positions, instances, the metrics document of a trace (`builder/REFERENCE.md` §7)
  export.rs    `aeiou-trace export`: the trace file in two passes, and the metrics of an exported file
  objectlog.rs a MinIO audit or S3 server access log read as the object engine's calls
  digest.rs    `aeiou-trace digest`: templates, lanes and phases, sites and their verdicts, the
               answers applied, the metrics of the same calls, the text report (`aeiou_digest: 2`)
  interview.rs the digest's questions on a terminal and the answers file (`aeiou_answers: 1`)
  applications.rs  the application records (`applications/`), built into the crate by `build.rs`
  compare.rs   `aeiou-trace compare`: two digests' structure (templates paired, verdicts, op
               kinds, motifs; peak lanes and counts shown, the run's) and any two documents' numbers, the tolerances
  emit.rs      `aeiou dry-run --emit-trace`: the op stream as a trace file (§13)
  capture.rs   `aeiou-trace capture`: the command under strace, the record, the checks, several
               nodes over the coordinator (`DESIGN_REVIEW.md` §3.96)
  signals.rs   the signals ignored and blocked when the process started, read before Rust's runtime
               ignores `SIGPIPE`, and put back in the captured command (2026-12-29)
  capset.rs    a capture set read as one capture: the nodes' traces merged on rank 0's clock,
               their pids numbered by rank (`IO500_REGISTER.md` G23, 2026-12-17)
  requests.rs  the capture's library: its log made and read into `requests.jsonl`, the processes
               it missed, the anchor `HEAD`s (§3.96 phase 2)
  ebpf.rs      the capture's eBPF source (§3.96 phase 3): the embedded BPF object loaded and
               attached, the calls traced (`syscalls/*.tsv`, strace 6.8's set and what each
               argument is), the kernel's BTF read for its offsets, the capabilities given up,
               the reader copying the ring buffer to `syscalls.bin`, the loss record
               (`close_range` and `unshare` are followed too, for the descriptor tables, and not printed, 2026-12-29)
  ebpf_text.rs the eBPF source's records as strace's text: time order, unfinished and resumed
               calls, the descriptor tables, the loss marks
  bin/aeiou_trace.rs  the `aeiou-trace` binary (`DESIGN_REVIEW.md` §3.89)
  options.rs   the option layers (§14)
  usage.rs     the usage-error frame (§15)
  main.rs      the CLI
aeiou/tests/golden.rs   hash parity with check.py, golden fingerprints, semantics tests, parameter files
aeiou/tests/layout.rs   contract 0.2: framed layouts by hand, unit/column handles, stream consume, fadvise
aeiou/tests/run.rs      datagen + run round trips on a temporary directory, refusals, loader order;
                        the `io_uring` backends over the same abstracts, on one loop and on several;
                        `posix-aio`, `libaio`, and `mmap` over the same (§9)
aeiou/tests/cov_c2.rs   every POSIX op through every backend alike; an fadvise of 4 GiB or more advised whole
aeiou/tests/uring_knobs.rs  the ring and io-wq knobs (§8): same fingerprint, the io-wq cap holds, the SQPOLL threads are counted
aeiou/tests/metrics.rs  `--metrics` (§10): same op multiset as the inline walk, thread-count independence,
                        the DiskANN structure recovered, sampling against exact
aeiou/tests/limits.rs   the limit checks (§11): the estimate against the counted peak, a truncated walk, the refusals
aeiou/tests/report.rs   the JSON report (§12) through the binary: against the text, failed runs, two ranks
aeiou/tests/coord.rs    barriers across hosts, the configuration check, two-rank runs as threads and as processes
aeiou/tests/trace.rs    the `trace` node (§13); options.rs, usage.rs: the layers (§14) and the frame (§15) through the binary
aeiou/tests/object.rs   the object engine against a local MinIO (the default feature `object`, `TEST_MINIO_BIN`; §16)
aeiou/tests/man.rs      man/aeiou.1.md against every subcommand's `--help`
aeiou/tests/capture.rs  `aeiou-trace capture`: the record, the checks and waivers, a signal, two ranks, no secret in any file (item 62)
aeiou/tests/capture_requests.rs  `--requests shim`: curl against MinIO and over TLS, no secret kept, a full log
aeiou/tests/capture_ebpf.rs  `--source ebpf`: the same exported ops and metrics as strace, a full buffer,
                        the environment kept under secure-exec, no secret, `--convert`, a command that makes a PID
                        namespace (its processes keep the ids the command's namespace gives them, 2026-12-29) (a copy given its
                        capabilities by `sudo -n setcap`; AEIOU_WITHOUT=ebpf leaves them out)
interpose/              `aeiou-interpose`: the preloaded libraries' machinery (the real symbol, the guard,
                        the mapped log, the capture's records)
capture-shim/           `libaeiou_capture.so`, the capture's library (hooks over libc's socket calls and libssl);
                        tests/preload.rs: the system's Python through each hook
capture-ebpf/           the capture's BPF programs (no_std, aya-ebpf), outside the workspace with its own lock
                        and nightly (rust-toolchain.toml), built by aeiou's build.rs; src/record.rs, the
                        records' layout both sides include
aeiou-launch            the ssh loop: one rank per host (the rank flags after `capture` for a capture)
```

## 2. Definitions the runner fixes

`schema/README.md` §5 states the positional semantics and leaves the exact hash functions to
the runner. These are the runner's choices; changing any of them changes every fingerprint, so
each is a recorded decision and the golden tests pin them.

- **Key of a positional draw.** `xxh3_64(actor ‖ site ‖ i₁ ‖ … ‖ iₙ, seed = --seed)` over
  little-endian 64-bit words, where `site = xxh3_64(JSON pointer of the node)` (in a `group`, contract 0.35, the pointer `/group/NAME/body/...` within it, and in a measured group's `key` and `close` `/group/NAME/key/...` and `/group/NAME/close/...`, wherever the group stands; `ast::parse` annotates the sites and then splices each group into its parent, so nothing past the parse sees one, and the checker names the document's paths; under a document's `sites: "binding"`, contract 0.40, brief item 91, rule V45, a draw in a `let`'s or an `array`'s value has the pointer `/binding/NAME/value/...` within it, wherever the binding stands, a group keying nothing, and one in a body outside a binding's value is refused) and `i₁…iₙ`
  are the enclosing loop, `parallel`, and `loader` indices, outermost first, and the index of a key range (contract 0.23) or an `array` a draw stands in. ~~A `choose` uses
  the statement's pointer;~~ (the `choose` node left the contract in 0.23) A `pick` uses the handle's.
  A `parallel`'s index is its value, `from + step × k` (contract 0.31; `k` until then, when
  `from` was 0 and `step` 1, so no key moved). On a lane of a timeline `keyed: "lanes"`
  (contract 0.31, 2026-12-01, `DESIGN_REVIEW.md` §3.100, the note "Item 84's contract: designed
  and approved", D2) `actor` is `LANE_KEYED`, 0, on every instance, and so is the actor a
  `demand`'s hash takes (a binding around the timeline was drawn with the actor's id, and
  `x @ i` of it on a lane is too, since 2026-12-29; before, it was not `x`'s value on any
  instance but the first): a session's draws are those of its global id whatever node walks it,
  and a single node's plan and demand are those of instance 0 of an actor-keyed timeline.
- **The run's scale** (contract 0.32, 2026-12-01, brief item 85, `DESIGN_REVIEW.md` §3.100, the
  note "Item 85: replicas, designed and approved", E1, E2). `--replicas R` sets the reserved
  `replicas`; `tp` and `pp` are a case's (declared `cli: false`, default 1; absent, 1); `gpus`
  is R × `tp` × `pp` (`eval.rs` `Scale`). An actor's default count is R, so `g` and `G` of the
  position formula below are a replica's id and count; an actor of a rank per GPU declares
  `count: gpus`. None of them is in the resolved parameters: they key no draw and enter no
  workload id but through a lock's `tp` and `pp`; every result prints them
  (`replicas R  tp T  pp P  gpus G`, the JSON report's `replicas`, `tp`, `pp`, `gpus`), and
  after them a case's `accelerator A  model-architecture M`, those its lock's `attributes`
  carries (brief item 85, E3, 2026-12-02; `case::shape_line`), the JSON report's `attributes`.
  Exactly (2026-12-30, as are the paragraphs below that open with *Exactly*: enough to write
  the draws and the fingerprint again without the source, which `builder/tests/test_interpreter.py`
  does). Every hash is xxh3_64 with a 64-bit seed, every word of what it hashes 64-bit
  little-endian, two's complement. The pointer is an RFC 6901 JSON pointer (`~0`, `~1`) of the
  object that holds the `draw`, `pick`, or `fresh` key, not of the value under it:
  `/actors/gpu/body/2/loop/body/0/let/value`; its hash has the seed `0x5174e5e17e5e0000`. A
  distribution that is a parameter's is drawn at the site of the `draw` that names it. A
  **labelled key** `key(seed, label, p₁ …)` is the hash, under `seed`, of the label's bytes, one
  zero byte, and the parts: `consume`'s base is `key(--seed, "consume", key(0, NAME))`, NAME the
  dataset's, and an epoch's permutation key `key(base, "epoch", epoch)`.
- **Words of a key.** The SplitMix64 sequence started at the key. A draw takes as many words
  as it needs, in order (a mixture arm then its value; two for Box–Muller). *Exactly:* word n,
  from 1, is `mix(key + n·0x9e3779b97f4a7c15)`, all modulo 2^64, `mix(z)`: `z ^= z >> 30; z *=
  0xbf58476d1ce4e5b9; z ^= z >> 27; z *= 0x94d049bb133111eb; z ^= z >> 31`. A word w is a double
  in [0, 1) as `(w >> 11)·2^-53`, and in (0, 1] as `((w >> 11) + 1)·2^-53`.
- **Distributions.** `uniform`: `lo + word mod (hi − lo)`. `uniform64`: the word. `normal`
  and `lognormal`: Box–Muller, clamped to `[min, max]`, rounded to the nearest integer (V10).
  `empirical`: cumulative weights. `zipf {s}` over N ids: the inverse CDF of the continuous
  envelope `r^-s` on `[1, N+1)` gives a rank in O(1) with no table; `hotset`: a rank in the
  first `ceil(fraction·N)` with probability `weight`, else in the rest. Ranks map to ids
  through `Perm(N, key(dataset seed, "rank"))`, so the popular ids are fixed by the dataset
  seed, not by the run seed. A `uniform` under `pick` is an id directly. *Exactly*, u the draw's
  next word as a double in [0, 1): the normal deviate is `sqrt(−2 ln a)·cos(2πu)`, a the first
  word in (0, 1] and u the second, `normal` `mean + sd·z` and `lognormal` `median·exp(sigma·z)`,
  `min` applied before `max`, rounded half away from zero. `empirical` is the first value whose
  cumulative weight exceeds u times the total, the last if none; a `mixture`'s arm the same, its
  value from the words after. `zipf`: x is `exp(u·ln(N+1))` at s = 1, else
  `(u·((N+1)^(1−s) − 1) + 1)^(1/(1−s))`, the rank `floor(x)` held to 1..N, less 1. `hotset`:
  `h = ceil(fraction·N)` held to 1..N, the first word below `weight` (or h = N) giving `word mod
  h` of the second, else `h + word mod (N − h)`. A `pick` with no `dist` is `word mod N`. The
  envelope makes `zipf`'s first ids less popular than a Zipf's, whose rank r has probability
  proportional to r^-s: the first by 23 to 29 % for s near 1 (s 1.1 over 10^6 ids: 0.088 where a
  Zipf gives 0.124).
- **Dataset draws** (sizes, region sizes) use `xxh3_64(id, seed = dataset seed)`; no site.
- **Permutation.** `Perm(N, key)`: a 4-round Feistel network on the smallest power of two
  ≥ N (unbalanced halves when the bit count is odd), round function SplitMix64's mixer over
  `(key, round, half)`, cycle-walked until the image is below N. Tested as a bijection at
  N = 50M. *Exactly:* of k bits, at least 2, the right half has `k div 2` and the left the rest;
  round i of 0 to 3 is `(l, r) = (r, l ^ (mix(key ^ rotl(i, 48) ^ r·0x9e3779b97f4a7c15) mod
  2^|l|))`, `mix` as above and the halves' widths changing places with them; the image is `l` then
  `r`.
- **A name test and a table** (contract 0.43, 2026-12-17, V51 and V52, `glob.rs`;
  `IO500_REGISTER.md` G33). `name_matches` formats the path of its object or file as an op on it
  would and tests the text after its last `/` against the glob, parsed once and kept with the
  node; `*` backtracks to the last star only, so a test is linear in the name times the stars.
  `table` evaluates its bounds (a parameter array's elements, or the list), checks their order
  at each evaluation (a parameter's order known only at the run: an error naming the two out of
  order), and finds the entry by `partition_point` (`from`, the count of bounds at or below
  `at`) or `binary_search` (`keys`); only the chosen value, or `else`, is evaluated. Its sites:
  `table/at`, `table/from/i` or `table/keys/i`, `table/values/i`, `table/else`, so a draw in a
  value is keyed by its entry.
- **`permute`'s generators** (contract 0.42, 2026-12-15, V49, `permute.rs`; `IO500_REGISTER.md`
  G11). `ior_lfsr` is IOR's `u_lfsr_range` (`src/utilities-rand.c` at e4e4578) ported line for
  line: for each set bit b of n, low bits first, a Fibonacci LFSR of b bits with
  IOR's taps (`lfsr_configs`), its state `splitmix64(rng) | 1` masked to b bits, covering the
  `2^b` blocks after the smaller ones'; a step draws `splitmix64(rng) mod remaining`, picks the
  LFSR whose share holds it, and returns its base plus its state, or its base alone as its last
  (the zero state, in no LFSR's cycle), then steps it (b ≥ 2); after n steps the range is made
  again seeded by `splitmix64(rng)`. Value `at` is the `at`-th step from `u_lfsr_range_init(n,
  seed)`. Not a draw: neither `--seed` nor a site is in it. The generator is sequential, so
  each thread keeps, per `(n, seed)`, the state after the last `at` it gave (up to 4096 pairs):
  the next `at` costs one step, an earlier one a replay from the start. IOR's own code is the
  definition: `tests/permute/` holds goldens it printed (eighteen `(n, seed)` pairs from 1 to
  3,000,000 blocks, past n where small), and a change to it changes fingerprints.
- **`consume` position.** With the nearest enclosing `loader` (else the innermost index around
  it, a `loop`'s or a `parallel`'s) as the batch frame: `b` is the row-major ordinal of the frames down to and including it, `j`
  and `B` the ordinal and the product of the iteration counts of the frames inside it. An
  epoch is `N div (G·B)` batches (`drop_last`); the sample is
  `Perm(N, key(seed, "consume", dataset, epoch))(g + G·((b mod epoch_len)·B + j))`. For the
  `loader` sugar this is exactly `g + G·(b·B + j)` of `NAPKIN_MATH.md` §8.A.
- **`x @ i`.** The binding's definition is re-evaluated with its loop's frame set to `i`;
  sibling `let`s of the same body are re-evaluated at that index and memoized for the
  duration; draws inside use the shifted index in their key, so `conv @ (r − d)` is the value
  request `r − d` computed. Below the loop's `from`, the enclosing `cond` expression takes
  its other arm (the "fresh draw" of `ABSTRACTS.md` §9.5). The VM keeps the values it has
  evaluated, keyed by definition, index, and the indices of the enclosing loops (since
  2026-10-01): the value is a pure function of those, so nothing is stored that the
  definition does not say, and a chain that steps back one index per iteration
  (`dcp_load`'s `bst @ k-1`) costs one link per iteration instead of a walk to the
  start, with recursion one link deep. Before, a 900-item chain overflowed the stack. Since
  2026-12-29 a sub-actor and a timeline's lane start with the values their parent holds, shared
  and not copied (before, each evaluated the chain from the loop's start again, at a stack
  frame a link); and a chain first read far from its start takes a bounded stack: past
  256 KiB of nested evaluation the innermost is put off, evaluated from the outermost's frame,
  and kept. The
  index may be any expression the validator proves to step back (rule V3, contract 0.5:
  `kp @ (r − (r mod d + 1))` is the draw at the last request of the previous round of `d`);
  since the proof is on the document's parameter defaults, `Params::new` runs the rules
  again on the values in effect and refuses, before the gate, a `--param` or parameter file
  that lowers a distribution's minimum under an `at` (§3.57; it was a stack overflow). A
  required parameter there passes on the document and is judged only on its value (contract
  0.13: the LMCache abstracts' `reuse`).
- **A timeline's order** (contract 0.15, 2026-11-12, `DESIGN_REVIEW.md` §3.99). `vm.rs` walks a
  `timeline`'s lanes as one stream, so every driver (`dry-run`, its metrics and `--emit-trace`,
  the limits) sees one sequence: each lane is a VM resumed from its parent's position, as a
  forked sub-actor is; a heap holds the lanes ready, by (planned clock, lane key, order put
  back), and the first takes steps until its next `compute`, which adds `ns` to its clock (a
  negative one is refused) and puts it back, or until it forks, ends, or issues ops (handed out
  one by one, its clock unchanged). The lane key is the main line's empty list, a sub-actor's
  its parent's key, then the parent's fork ordinal (the forks it took before, counted in its
  own walk), then its index; so a parent goes on before its sub-actors at the same time, and the
  order put back decides only between steps of one lane. A joined fork takes its parent off
  the heap until the last sub-actor ends, and the parent's clock becomes the latest end. A
  `publish` appends `(clock, values)` to the timeline's entries of its group (contract 0.17; 0
  when it gives none), which `published` counts and `entry` reads, each within one group; both are refused under an `x @ i` evaluation (V30). The ops' keys and the
  fingerprint are as anywhere: a lane's indices are its frames', a sub-actor's with its
  `parallel` index. ~~The planned clock is not yet in `--emit-trace`'s `t`, which stays the walk's
  order~~ `--emit-trace` writes a timeline's ops at their planned times, each executor lane a lane
  (2026-11-14, §13); `aeiou run` issues a timeline's ops through the executor under every POSIX backend
  (*The executor*, below).
- **`prev {ref, init}`** (contract 0.15). A `let` that some `prev` names (the names are
  collected by `sites::annotate`) keeps its value in the iteration last evaluated and in the
  one before, by its loop's index, under the outer indices; `prev` returns the value at the
  index one step before the current one, `init` at the loop's `from`, and is refused when the
  value is not there, in a sub-actor reading its parent's loop, which it has not walked
  (`parallel` or `loader`, in a timeline or, since 2026-12-29, in a dry run that walks the
  sub-actors in the parent's place; both checkers refuse it too), or under an `x @ i` evaluation (V31). Two values a `let` a lane, whatever the loop's length.
- **`array {name, count, index, value}`** (contract 0.15). Evaluated when walked: `value` once
  for each `index` in `0..count`, with a frame for `index` pushed, so its draws are keyed as a
  loop's; the values are held by the body's scope, and `elem` and `len` read them before a
  parameter of that name (V32 refuses the clash).
- **A `seq` and its chunk keys** (contract 0.16, 2026-11-12, `DESIGN_REVIEW.md` §3.99, `seq.rs`).
  A block is `(origin, offset)`, two 64-bit integers. `fresh n` gives offsets `0..n` of the
  origin `position_key(seed, actor, site, indices)`, a draw's key at that node; `shared {id,
  n}` offsets `0..n` of `labeled_key(0, "shared", [id])`, no seed. A sequence is a tree, a run
  of one origin's blocks or one sequence after another, shared, never copied; `prefix` builds
  the nodes right of its cut anew and shares those left of it. The hash of whole chunk `c` of
  `per` blocks is `h(c) = xxh3_64_with_seed(bytes, h(c − 1))`, `h(−1) = 0`, the bytes each block's
  origin then offset, little-endian; its key, as `chunk_key` gives it and a cache holds it,
  `h(c) >> 1` (63 bits, never negative). A node at a sequence's start keeps the hashes of the
  chunks that end in it and not in its left child, for the first `per` asked; a walk keeps the
  keys of its last four sequences. Every walk over a tree is a loop, and so is its drop, so a
  lineage of any length costs no stack.
- **A timeline's caches and `lookup`** (contract 0.16; order, holds, and `full` contract 0.18,
  `vm.rs`'s `Tier`). A cache's tiers are made when its timeline starts, `capacity` evaluated
  there, and live in the timeline's shared state, so every lane's `lookup` meets them in planned
  order. A tier counts an event (`stamp`) at every key a lookup touches or stores and at every
  release. An entry keeps `stored`, `touched`, `freed` (those counts), `hits`, `pos` (its index,
  first occurrence, in the sequence of the lookup that last found or stored it), `size` (one, or
  the lookup's `size` in a tier of bytes), and the holds on it. An entry no lane holds is in the
  victim order under the key (its `order` values, its `stored`, then, since 2026-11-22, its `pos` and its key, so that entries equal in the order, the chunks of one `store` or `touch` under an order without `pos`, are each a victim, least `pos` first; before, one of them took the others' place and they were never evicted), the values computed with
  `cached` reading the entry when it is stored, looked up, or released, never in between. A
  `lookup` computes its sequence's keys, counts the leading ones held (the hit, bound to
  `bind`), and takes each key once, at its first index: ~~every key in order: held, it is
  touched (moved to the most recently used end); not held, it is stored, evicting from the
  least recently used end while the tier's used capacity plus its size (one entry, or `size`
  bytes) would pass `capacity`. A store may evict a key the same lookup touched~~ first every key
  the tier holds, in order, touched (with `hold`, held too, and out of the victim order); then
  every other key, in order, stored, evicting the least victim while the used capacity plus its
  size would pass `capacity`; when none is left, `full` decides: `skip` leaves the key out,
  `fail` refuses the walk, and `wait` never gets there: before it changes anything, a lookup
  of a `wait` tier counts the new entries' size against the free capacity plus the victims'
  (less those it found), and parks the lane when they do not fit or an earlier lane waits on
  the tier. A key stored with `hold` is held. An entry larger than the whole tier is not
  stored. A `release` of a lookup's hold takes one hold off each of its keys, and one whose
  holds reach 0 gets `freed` that release's count and its place in the victim order. The order
  is a definition: a change to it changes every op set a cache decides. A lookup's binding is
  refused under an `x @ i` evaluation (V33).
- **Resources, holds, and waiting lanes** (contract 0.18, V34). A resource's `capacity` is
  evaluated when its timeline starts. An `acquire` takes `n` units when they are free and no
  earlier lane waits on the resource; otherwise its lane is parked, first come first, the
  statement to run again. A `release` gives back what its hold names and puts the tier or
  resource's first waiting lane back on the heap at the later of its own clock and the
  release's; a lane that goes on puts the next waiter back at its own clock. So a resource of C
  units is a queue with C servers in planned time, and a full `wait` tier vLLM's admission. A
  walk is refused when a lane ends holding something, takes a hold it holds already, releases
  one it does not, asks a resource for more than its capacity, or waits for more new entries
  than its tier's capacity, and when every lane left waits. `now` is the lane's planned clock
  in nanoseconds, refused outside a timeline and under an `x @ i` evaluation (V30).
- **Timed eviction, eviction lanes, and ranges** (contract 0.19, V33 and V35; `vm.rs`'s
  `TlRun::ticks` and `spawn_evictions`). A tier's `evict` `every` is evaluated when its timeline
  starts (positive), and its ticks are the planned instants k × `every`, k ≥ 1. Before the
  driver takes the next lane, every tick at or before that lane's planned time fires, in time
  order, a tie to the tier declared first, so a tick runs before any lane's step at its instant;
  no tick fires once no lane is left. A tick evaluates `when` and `count` with `tier used` (the
  entries' size in the tier's unit) and `tier entries` (their number) and, when `when` holds,
  evicts the `count` least victims (never a held entry; fewer when fewer are left). A tier with
  `evict` never evicts at store: a store past its `capacity` is what `full` says, `skip` a
  planned drop. A tier's `on_evict` `lanes` is evaluated when its timeline starts (positive);
  each eviction, at a tick or at a store, is a batch: victim i, in eviction order, runs the body
  on a new lane of the timeline whose key is (the tier's index among the timeline's tiers in
  declaration order, the tier's batch count, i mod `lanes`, i div `lanes`), at the batch's
  planned time, with `victim` its key; at one planned time an eviction lane goes before any
  other lane. The body starts from the bindings visible at the timeline and the timeline's
  open files. A `probe`, `touch`, or `store` takes the keys of a sequence's whole chunks and the
  range `from` to `from + count` (to the end for a probe), cut at the sequence's end (`from`
  and `count` refused when negative): a probe binds the leading run of the range the tier
  holds; a touch is one event (one `stamp`) for the statement, so every chunk it finds gets the
  same `touched` and its own `pos`, and goes back into the victim order; a store is one event
  too, storing each chunk of the range the tier lacks with `stored` and `touched` that count
  and `pos` its index, leaving the chunks it holds alone, and binds (with `bind`) the leading
  run of the range held after it. A touch or store with `chunks` acts on the chunks whose
  indices that array holds (an `array`, a store's `taken`, or a parameter array), in its order,
  each index checked against the sequence's chunks, a chunk named twice acted on once. A store
  with `present: renew` removes a chunk it holds that no lane holds (not a victim: no eviction
  body runs for it) and stores it as if absent, in the same event; with `taken`, it binds in its
  scope level an array of the indices of the chunks it stored, renewed ones included, in the
  order acted on. Bindings of a probe and a store are refused under `x @ i` (V33).
- **A submit its span waits for** (contract 0.26, V36; `exec.rs`). ~~The plan is as without
  `join`: the body's ops at the submission's planned instant on its worker lane, the
  submitting lane's planned clock not moved.~~ The body's ops are planned at the
  submission's instant on its worker lane, and the submitting lane is stepped past the
  span's end only when the bodies the span joined have been walked, at the later of its own
  clock and their planned ends (since 2026-11-29, under planned order as under run order;
  until then the walk went past the span, so a read the lane planned next of a file a body
  writes was planned before the write, and the executor stopped on its path-order edge;
  a body of ops alone takes no planned time, so the clocks of every committed abstract are
  as they were). In a run the span's end is a join of the bodies
  submitted in it with `join`: its lane goes on at the latest of its plan plus L, its own
  previous completion, and those bodies' last completions, and D runs to there; the lane's L
  grows by the wait. A body's reads hold their bytes in the staging the span names while in
  flight. The planner marks the end of every submitted body on its worker lane; the executor
  queues a body behind the gate of its own submission alone, and stages a submission's writes
  when its gate opens, wherever its worker lane then is.
- **A timeline whose order follows the run** (contract 0.30, `order: "run"`; brief item 83
  (i); `DESIGN_REVIEW.md` §3.100, the note "The planner fed by the run: designed and
  approved"; `vm.rs`'s `TlRun::feed` and `tl_step`, `plan.rs`'s `Plan::feed`, `exec.rs`'s
  `simulate_fed`; in `aeiou run` since stage 2, the same day, under every POSIX backend:
  `run.rs`'s `timeline_loop` and `uring.rs`'s `step_tl` pull the plan no further than the
  run's clock (`Plan::pull`), give it every completion (`order.rs`'s `Feed`), and write the
  clocks fed to ~~`--order-log DIR`~~ `order/` in the run's directory (`--results`, since
  2026-12-03), a file an actor instance, which such a run must be given
  and must be able to write; in `aeiou dry-run` by `--order` ~~DIR~~ RUN (stage 3, the same day:
  `vm.rs`'s `run_actor_ordered`), which walks each instance from its file there and refuses a
  log that ends before the walk or goes on past it (an instance that issued no such op leaves no
  file, and one that is not there is refused at the first op the walk would feed from it, 2026-12-29),
  and without the option steps every
  timeline as the plan; not with `--metrics` or `--emit-trace`, whose walks are their own). The walk steps the lane of least (clock, kind, key) as before; what changes is
  the clock. An op of such a timeline is given to the driver, and its lane steps again only
  once the driver has fed the op's completion (`Vm::feed`, by the lane's index in
  `TlAt::lane`): the lane's clock is then the completion's time, or one nanosecond past the
  latest clock the walk has stepped at when that is later, so a clock fed is never at or below
  one already stepped at and the order of the steps is the order of the lanes' (clock, kind,
  key) whenever each was fed. A lane fed its own clock before another step goes on where it
  stands, which is the planned walk: storage that answers at once is asked the plan's ops. No
  lane is stepped past the bound the driver sets (`Vm::set_bound`, the run's clock), and when
  `next` gives nothing `Vm::waiting` says what the walk waits for: a clock, or a feed. Three
  things the plan's walk leaves to the executor are in this walk, since they move clocks: the
  bodies submitted to one worker lane, and the victims of one eviction lane, are stepped one
  after another, each from the later of its own instant and the end of the one before; a lane
  leaving a span waits for the bodies the span joined (`submit` with `join`) and goes on at
  the latest of their ends; a timed cache's tick is taken when the bound reaches it, not at
  the next lane's step. And since a store is in a cache's books when it is submitted while its
  file is there only when its body has run, this walk alone keeps the two in step by name
  (2026-12-29, RC3; `vm.rs`'s `Names`: until then a run on storage slower than a cache's
  turnover ended on the `unlink` of a file not yet made). A timed eviction passes over a victim
  while a submitted body not yet ended is to make a file its `on_evict` body unlinks, and takes
  the next in order, as LMCache's LRU, which a key enters when its store completes (0.5.5,
  `native_connector_l2_adapter.py`; `used` and `entries` count the entry from its submission
  all the same). An op that needs its file there and does not expect `ENOENT` (an `open` that does
  not create, an `unlink`, a `stat`, and the like) waits for the submitted body that is to make it;
  one that expects `ENOENT` goes and has its answer. A body does not begin while an eviction lane
  begun before it is still to unlink, not expecting `ENOENT`, a file it makes. No such wait
  closes on itself, whatever the waiting lane holds: a maker is a submitted body, which only
  issues ops (an `acquire` in one is refused, V36, and a `take` in any timeline, V30), and a body
  and an eviction lane wait only for those begun before them. These waits are the
  walk's, functions of the clocks fed, so a log replays them; a walk nobody feeds has none, and
  no plan moved. The executor adds no lag to a fed op (`Record::fed`): its plan already
  holds what the run did; nor to its lane's forks, submissions, joins, and measured groups
  (2026-12-29, RC2: a group's wait for its bodies was added to what its lane did next). Such a
  timeline has therefore no lag: the report says so (`timeline lag: not measured …`, JSON
  `lag.run_order_lanes`, the numbers `null`), `--lag-ceiling` is refused where every timeline is
  one, and so is a constraint on `result.lag.*` (2026-12-29, RC3: 0 was printed as if measured,
  and the ceiling taken and never crossed); the storage's waits are in each measured group's D
  and added latency. **The log** is one number an op of such a timeline, in planned
  order: the clock fed less the clock the op was planned at. A walk given it
  (`Vm::order_from_log`) feeds each op as it is planned and makes the walk of the run: the
  same ops at the same planned times, in the same order. The log's file (`order.rs`) is text,
  `TEMPLATE.ACTOR.order` in the directory given: a first line ~~`aeiou-order 1 TEMPLATE ACTOR`,
  then a decimal a line~~ `aeiou-order 2 TEMPLATE ACTOR` (contract 0.34), then an op a line, the
  decimal and, for an op that answered an error, a space and the error's name (a reader of 2
  refuses a log of 1, which has no answers); completions arrive out of planned order and the writer holds those
  that came early, as many as the ops in the run at once; a timeline that ends with an op
  never fed fails the run, and a run stopped ~~at a certain failure~~ before its plan's end, by
  a certain failure, an error, or a signal, leaves the log it had, up to the first op still in
  flight, and then (2026-12-30, RC4) a line `stopped N` and N paths, a JSON string a line: those
  the ops past it, on the other lanes, may have changed. A walk given the log ends at that line
  as at a log's end; the reset of a state reads the paths ("The state", below); a killed run's
  log has no such line. A
  lane of such a timeline takes its thread, under a blocking backend, when its first op is
  planned, which is when it is due. A walk told neither
  (`Vm::order_from_run`, `order_from_log`) steps the timeline as `plan`.
- **The storage's answers** (contract 0.34, V39; brief item 84's stage 2; `DESIGN_REVIEW.md`
  §3.100, the notes "Item 84's contract: designed and approved", D3 to D5, and "Item 84's stage
  2: ..."; `vm.rs`'s `Vm::apply_answer`, `planned_answer`, `Cont::Answered`, and `Node::Answer`).
  In a timeline whose order follows the run, an op's completion is fed with its answer: the
  error's name, from the executor's result (`run.rs`'s `answer_of`), or nothing when it
  succeeded; a log holds it, and a walk given the log is fed it. An answer the op does not
  expect fails the run where the op settles, and the walk refuses one fed it ("answered E,
  which it does not expect"). What an answer does, before the op's lane steps again: a failed
  `open` puts its path among the lane's failed handles, so every later op on the handle,
  `close` included, issues nothing, until the path is opened again; in a body of an
  `answered`, any error makes the key absent; an `answer` walks `then` when the error is one `match`
  names, `else` otherwise. **`answered`** submits its keys' bodies one at a time, each with its
  index a frame of its own (so its ops carry the index as a loop's would) and `join`, worker
  lane by the submission's ordinal; then the lane waits for the bodies its span has joined so
  far, as at the span's end, and binds the keys present, ascending, in the scope where the span
  stands. **`keep`**: a victim of a cache whose `on_evict` body holds a `keep` is set aside
  rather than dropped, and when its eviction lane ends it is put back in its place in the
  victim order if a `keep` ran (under an `answer` on the storage's answer, under a `cond` on a
  parameter) and the key was not stored again meanwhile; otherwise it is dropped. While its body runs it is out of the cache:
  a store may take its room, and the cache may then hold more than its capacity until the next
  pass (LMCache's books never drop it; a stated limit). **A walk nobody feeds** answers by the
  plan: an `answered` body's answering ops answer their op's first expected error when the key
  is not in `plan` (every key is when there is none), an `answer` matches (its first error)
  when `plan` holds, and every other op succeeds; so such a walk of an abstract written over
  its books is the plan it made before.
- **The gate after the run** (brief item 84's stage 3; `DESIGN_REVIEW.md` §3.100, the notes
  "The books and the gate of a shared cache: the rules" and "Item 84's stage 3: the gate,
  decided and built"; `gate.rs`, `order.rs`'s `Feed`, `main.rs`'s `judge_here` and `answers`).
  In a run whose timeline follows the run, every host records, for each op of such a timeline,
  from its dispatch to the driver's receipt of its completion (wall-clock ns, `gate::wall_ns`):
  the answer, present or absent (`ENOENT`; another error is not judged), of a `stat`, an
  `open` without `O_CREAT`, an `unlink`, and a `rename`'s source, a record of 32 bytes (the
  path's XXH3-64, the interval, the op, the answer) in `TEMPLATE.ACTOR.answers` (a first line
  `aeiou-answers 1 TEMPLATE ACTOR`) in the run's `order/` directory; and the changes of names, an
  `open` with `O_CREAT` done, a `rename` done (its source removed, its target made), an `unlink`,
  a `mkdir`, and a `rmdir` done, kept with the path ~~and sent with the host's report~~
  (`Stats::mutations`) and sent before the host's report, each a `gate::Change` (the path's
  hash, the interval, the rank, made or removed), at most 16384 to a `Changes` message (about 1 MiB;
  2026-12-29, RC2: they were in the report and then all in one `Judge`, and a run whose changes
  passed 256 MiB hung). Rank 0 measures each host's clock against its own before the gate and
  after the run (`Server::clocks`, `capture::CLOCK_ROUNDS` rounds): the offset the first, the
  bound the larger half round trip plus the drift between (`gate::Clocks::from_rounds`). It
  sends every host every host's changes, in the pieces they came in, then `Judge` (the clocks,
  `--stale-window`, the start). Rank 0 holds 32 bytes a change of every host from the reports
  to the judging (a host of 8 replicas of `agentx-tiered-g4`, some 2.3 million, 73 MB), and at
  most 4 MiB waiting on each connection; each host keeps only the changes of the names its own
  answers are of. An illegal answer is printed with its path: this host's, or, for a name another
  host changed, asked of the hosts with `Names` and answered with `Named`.
  Each host judges its own files (`gate::Book::judge_files`) and answers `Done` with its
  `gate::Verdict`; rank 0 sums them. A run on one host judges by its own changes with no clocks.
  The rule, on rank 0's clock, every comparison widened by the two hosts' bounds (none between
  two ops of one host): "present" is legal when a create can have come before the answer's end
  and no removal surely came after that create and surely before the answer's start; "absent"
  when no create surely came before the answer's start without a removal that can have come
  between. An answer otherwise is stale by the time from when the name was last possibly in the
  state it answered to its start: within `--stale-window` it is legal and counted, past it, or
  "present" of a name no create can precede, it is illegal. The run prints `answers judged N:
  L legal, S stale (most X s, window W s), I illegal; clocks within B ms of rank 0's`, and up to
  five illegal answers; the JSON report holds `answers` (`judged`, `stale`, `stale_max_s`,
  `illegal`, `examples`, `window_s`, `clock_bound_s`); an illegal answer makes the run invalid
  (exit 1) on every host. Only the ops of an actor with such a timeline are recorded (a stated
  limit), so a name another actor makes is judged as never made. ~~A dataset's file too~~: no op
  of a run makes or removes a name in the root of a dataset (V12) or of an `input` namespace
  (V14), so its answer is judged by that alone (2026-12-29, RC3: a run that opened or `stat`ed one
  was always declared invalid). A dataset's was there before the run: "present" is legal, "absent"
  illegal. An input's writer may never have made it: there throughout and absent throughout are
  both legal, and once any host found it absent every "present" of it is illegal, before or after,
  whatever the stale window. The record's byte 26 says which it is (`gate::Kept`, by the roots, no
  table of the names); an input's name found absent goes to the gate as a change does, once an
  instance.
- **The demand fingerprint** (contract 0.30, V37; `vm.rs`'s `demand_hash` and `Vm::demand`).
  A `demand`'s hash is XXH3-64, seed `0x0f1e6e12de3a0000`, of: the actor instance (u64), the
  number of enclosing loops (u32) and each one's index (i64), outermost first, a `parallel`'s
  and a fork's among them, then for each value in the order of the names its name's bytes, a
  zero byte, and the value (i64); all little-endian. A walk's demand fingerprint is the
  wrapping sum of its statements' hashes, and a run's the sum over its instances. It holds no
  time and no op, so no order of the run changes it. `aeiou dry-run` and `aeiou run` print
  `demand HEX (N statements)` after the fingerprint when the abstract has a statement, the
  run's JSON report carries `demand` and `demand_statements`, and `aeiou run --expect-demand
  HEX` fails a run whose demand is another. Changing this definition changes every demand
  fingerprint and is a recorded decision.
- **A cache is one layer** (contract 0.29, V33; brief item 82 stage 2; `vm.rs`'s `Tier`, which
  keeps its name, and the `Node::Timeline` arm). What the entries of this list say of a tier,
  from contract 0.16 on, is said of a cache: a timeline's `caches` are made when it starts,
  in the order declared, each with its own entries, victim order, event count, timed rule,
  and eviction body, and a `holds`, `touch`, or `store` names one by its name alone. An
  eviction lane's key starts with the cache's index in that order, which is what a tier's
  index among all its timeline's tiers was, so an abstract rewritten with its caches in the
  order its tiers stood plans the same ops (the two KV abstracts: the same fingerprints at
  seeds 1 and 2). A cache's fill is read by two expressions, `used: NAME` and `entries: NAME`
  (`ExprNode::Used` and `Entries`): on a lane, the cache's `used` and its number of entries as
  they stand when the walk evaluates the expression, nothing touched; in a cache's timed
  rule, what the tick's evaluator is given of that cache, as `tier used|entries` was. They
  are never evaluated while the timeline's state is locked (an `order` and a rule are, and
  the validator keeps them out of an `order` and another cache's out of a rule; the walk
  refuses rather than waits if it meets one there). A `let` whose value reads `run`, `below`,
  `used`, or `entries` is refused under `x @ i`: its value is the step's own. Removed with it:
  the `probe` statement, of one tier and of several (a `holds` and `run`; `union` and `minus`),
  the `used` statement (the expression), a store's `bind` (a `holds` after it), and `present:
  renew`; the entries below that describe them are struck. Of the plan alone.
- **What a ~~tier~~ cache holds of a key range, as a set** (contract 0.28, V33; `vm.rs`'s `Node::Holds`,
  `Node::Set`, and `ExprNode::Run` and `Below`). `holds` tests every key of its range against
  the tier's entries as they stand when the lane's walk reaches it and binds the indices
  held, in the range's order, so ascending; nothing is touched or stored. `set` merges such
  arrays: a union sorted and without repeats, an intersection and a difference by binary
  search of the first array's elements in the others. `run` finds `from` by binary search
  and counts the consecutive integers after it; `below` is the number of elements less than
  its bound. Each costs the keys asked, never the tier's size: no tier's contents are a
  value. The arrays are a store's `taken` to the validator (they vary with what the tier
  holds) and more: only they are taken by `set`, `run`, and `below`. A probe over two tiers
  and its composition from these ~~give~~ gave the same run and the same indices to each tier
  (`evict.rs`, `a_probe_over_tiers_is_its_composition_from_sets`, run under 0.28 and retired
  with the probe in 0.29). Of the plan alone.
- ~~**A tier's fill read by a lane** (contract 0.27, V33; `vm.rs`'s `Node::Used`). `used` binds
  the tier's `used` as it stands when the lane's walk reaches the statement, in the tier's
  unit, the number its timed eviction's `tier used` reads; nothing is touched or stored. The
  binding is a probe's: refused under `x @ i` and to `prev`.~~ (An expression since contract
  0.29, above.) It is of the plan alone: a run issues nothing for it, and what a run's loads
  hold in flight is not in it.
- ~~**A probe over several tiers**~~ (removed in contract 0.29; what it did, for the record) (contract 0.25, V33; `vm.rs`'s `Node::Probe`). With `tiers`
  the walk takes the range's keys in order and, for each, the first tier of the list that
  holds it; the first key no tier holds ends the run, whose length is `bind`. With `held`,
  each tier's array gets the indices (the range's, `from` and up, never counts from its start)
  of the keys it was the first to hold, in the range's order; a key that comes twice in the
  range is counted and listed at each index it comes at, as a one-tier probe counts it.
  Nothing in any tier changes, no entry is touched. The arrays are read with `len` and `elem`
  by the statements after the probe in its body, as a store's `taken`.
- **Key ranges, and the store that touches** (contract 0.23, V33 and V34; `vm.rs`'s `keys`).
  What the two entries above say of a `lookup` and of ranges is superseded here. A `probe`,
  `touch`, or `store` evaluates its range's `from` (0 when absent) and `count` (refused when
  negative), then `key` once for each index `from`, `from + 1`, ..., with the range's `index`
  bound as a loop's is, so a draw or a `fresh` in `key` is positioned by it; each result, an
  integer, is a key, and the index is the `pos` the entry gets. Nothing is cut at a
  sequence's end: `chunk_key` refuses a chunk its sequence lacks. (The common key, `chunk_key`
  of a bound sequence at the range's index with a literal, parameter, or bound `per`, is read
  from the sequence's keys computed once; the values and the refusal are the same.) A key
  that comes twice is acted on once, at its first index. A `store` of `present: touch` is the
  lookup of contracts 0.16 to 0.22 as one statement and one event: on a tier whose `full` is
  `wait` or `fail` it first counts the new entries' size against the free capacity plus the
  victims' (less those it found) and parks the lane, or fails, before anything changes, the
  statement to run again; then every key the tier holds is touched (with `hold`, held, and out
  of the victim order), and then every other key stored, evicting the least victim while
  there is no room. `found` is the leading run held, counted on the pass that goes on, so a
  lane that waited binds what it finds when it is let in; `bind` the leading run held after;
  both counted only when named. The tier counts one event for the statement, where a `lookup`
  counted one a key: `touched` and `stored` are equal for a statement's keys and `pos` tells
  them apart, which the victim order's key (its `order` values, `stored`, `pos`, the key)
  takes after `stored`, so an order of `touched` alone evicts a statement's keys in index
  order after any entry stored earlier. A `taken` holds the indices stored, which for a range
  over an array's elements are indices into that array.
- **Workers, submit, and span** (contract 0.20, V36; `vm.rs`'s `tl_step`). A timeline's
  `workers` `lanes` and `staging` are evaluated when it starts (positive). A `submit` makes a
  lane of the timeline at the submitting lane's planned time, whose key is (the workers' index
  among the timeline's workers in declaration order, the submission's ordinal among those
  workers' submissions in the walk's order); at one planned time such a lane goes after every
  other lane, eviction lanes first and the timeline's own lanes next, so worker lanes at one
  instant go in the order submitted. Its body starts from the submitting lane's frames,
  bindings, phases, ~~open files,~~ and the values its `prev`s read as they stand (of open files it
  has the actor's from before the timeline alone, 2026-12-30), with no frame of its own, so its ops carry the
  indices they would carry inline and hash as the body written there would; the submitting lane
  goes on at once. Its worker lane, which the run issues it on (brief item 72 (7)), is the
  ordinal mod `lanes`. Neither it nor an eviction body reads `published` or `entry` (contract
  0.22, V35, V36: such a lane steps after the lane that made it has run on to its next
  `compute`, so the log it would read is this planner's order); `now` in either is the planned
  instant the lane was made at, which nothing in the body moves. A `span` walks its body where it stands (a body with its own scope level,
  as a `phase`'s) and changes nothing in the plan; the run measures it.
- **The planner** (2026-11-13, `plan.rs`; `DESIGN_REVIEW.md` §3.99, the note "The run side of
  timelines", step 2). A timeline's walk, each op an owned record: its number in planned order,
  its executor lane, its planned time, and its edges. An executor lane issues its ops one after
  another: a lane of the timeline's body (the main line, each `parallel` sub-actor), a worker
  lane (submission i of a `workers` on lane i mod `lanes`), or an eviction lane (victim i of a
  batch on lane i mod `lanes`, the same lanes batch after batch); ops outside a timeline have a
  lane of their own; lanes are numbered as first planned. The edges are the `trace` node's path
  order (§13) across executor lanes in planned order: a changing op (a creating or truncating
  open, a write, `ftruncate`, `fallocate`, an `fsync`, `fdatasync`, or `close` whose lane's latest
  open of the path, else any lane's, was `WRONLY` or `RDWR`, a rename on both its paths, an
  unlink, `truncate`, `mkdir`, `rmdir`) waits for the path's last change and each other lane's
  latest read since; any other op waits for the last change; an op never waits for its own
  lane. A path's entry is kept until the run says what it names has completed (`retire`).
  `vm::drive`, and so `dry-run`, hands a timeline's ops to its sink as these records (the same
  ops in the same order: the counts and the fingerprint do not move); a dry run completes each
  op as it walks it, so its planner forgets its paths every 65,536. The metrics walk
  (`--metrics`, `--emit-trace`) still walks the VM itself, a timeline one context. The planner
  also gives what the walk does to its lanes (`vm::TlNote`, asked for by `Vm::note_lanes`): a
  fork with its sub-lanes and whether it is joined, a submission with its worker lane, an
  eviction batch with its lanes and the lane whose store started it (none at a tick), and each
  body lane's end, each before the ops it orders.
- **The executor** (2026-11-13, `exec.rs`; step 3). `Exec` takes the planner's events in planned
  order and issues each executor lane's records one at a time, a record at `ready = max(plan +
  L, the lane's previous completion, the completions of its edges)`, then `L := ready − plan`, so
  a lane's lag L never shrinks and ops at one planned instant go back to back. A fork's
  sub-lanes start once the parent reaches the fork (`max(plan + L, previous completion)`) with
  its L; a joined parent goes on at `max(the latest planned end of the fork's sub-lanes + L, their
  last completions)`, one fork at a time. A submission's body and an eviction batch a store
  started begin no earlier than their lane reaches them. Worker and eviction lanes are queues:
  their records issue at `max(plan, previous completion, gate, edges)`, L reported and never
  carried, so a batch past its tick delays the next by its overage. A submission's write bytes
  are staged from its gate until each write completes, and (contract 0.21, step 5) a read in a
  span naming the workers as its `staging` holds its bytes there from its issue until it
  completes, a load into the pool the pending stores hold; staging past the workers' `staging` is
  a would-be drop, recorded with its time. A run with one is invalid (exit 1): the plan assumes
  every store lands, so a drop ends its validity (`run::staging_failure`, judged on the whole
  run's report after the fingerprint; the text report's `timeline staging NAME: peak … of …, N
  would-be drop(s)`, the JSON report's `timeline.staging`).
  `exec::simulate` runs it on a simulated clock and storage (`tests/exec.rs`). Under `aeiou run`
  on the event loops (`uring.rs`, `aio.rs`) an instance whose body has a timeline is one task
  holding the planner, pulled 10 s of planned time ahead of the wall clock, and the executor,
  planned time 0 ~~the loop's start~~ once every timeline of the loop has planned its first 10 s
  (2026-12-29, RC2: planning them was the first ops' lateness, 200 to 500 ms for one op each
  250 µs, and the run invalid); each executor lane is a task, made when it first has a record
  and freed when the lane ends, with its own open files (an op on a file another lane opened
  ~~fails as not open~~ is refused by the walk, the dry run's and the run's alike, and those the
  actor had open where the timeline begins, read or written at an `offset` and closed by the actor
  after it, are every lane's under every backend: 2026-12-30, RC5, where the dry run took both
  and the run ended in `EBADF`), issuing through the loop's engine as an actor's op; a timer wakes the task
  for the next planned op. Under a blocking backend (`sync`, `posix-aio`, `mmap`; step 4,
  `run.rs`, `Runner::timeline`) the actor's thread holds the planner and the executor, and each
  live executor lane holds a thread: a lane takes a free thread, or a new one, 250 ms before its
  first record is planned (its buffers and their bound in §11) and gives it back when it ends,
  or, under run order, whose lanes are known only as their first ops are due, one of four kept
  ready beyond those in use (2026-12-29, RC2: it was started then, and its buffers' faults were
  in the first op's D), its open files checked and dropped, so
  a blocking call holds its own lane alone and the threads are the most lanes live, or about to
  be, at once. A new thread allocates and faults in its buffers before it takes work, and planned
  time 0 starts once the threads of the first lanes have (step 5: a lane's first write and first
  read had paid 2 ms each, the buffers' faults, inside its L and its span's D); one of a run
  stopped meanwhile takes none (2026-12-29, RC3: a signal before planned time 0 waited for every
  lane's). A lane thread
  reports each completion's time, taken when the call returns, to the actor's thread, which
  waits for one or the next planned record. The report's `threads` counts them. Refused: an
  object namespace, and `--time-scale` other than 1 ~~, and an op outside the timeline~~.
- **Ops around a timeline** (2026-12-29, GitHub issue 1; refused until then). An op of the
  actor's body before its timeline, or after it, has no planned time (`exec::due_at` gives none)
  and issues alone: the ones before it in order, each completed before the next and all before
  planned time 0, and the ones after it once every lane has ended. Their changes of names and
  their answers go to the gate after the run with the lanes' (`gate.rs`), and they are not in the
  order log, which holds the timeline's. What else an actor may hold is refused beside a timeline
  by both checkers (V30, 2026-12-29, RC3; the run refused it, after `check` and the dry run had not).
- **D and lag, reported** (2026-11-14, step 5). A `span` in a timeline's lane marks its begin
  and end for the planner (`Planned::SpanBegin`, `SpanEnd`); the executor launches it when the
  lane reaches it (`max(plan + L, previous completion)`, so the lag before it is not in it) and
  ends it when the lane has finished what precedes its end (its last op's completion, its edge
  waits included, and the ends of the bodies it submitted with `join`): **D**, recorded with the
  span's planned start. Nested groups wait each for its own bodies, in the plan as in the run
  (2026-12-29, RC2: the run took any joined body of the lane that had ended, so one the outer
  group had submitted ended the inner group's wait, and the plan held the inner group for the
  outer's bodies; no committed abstract nests them so). The report gives, a span name,
  D's count, sum, nearest-rank p50 and p99, and maximum, and its p99 in each 5-minute window of
  planned start, the worst of them the window p99; and the final L of the timeline's body lanes
  that issued ops (a worker's or eviction lane's L is never carried, so not among them). Spans
  and lags are kept whole (each span's two numbers) and concatenated over actors and hosts, so a
  merged report's quantiles are exact. In the text report `spans (D: …)` (~~`timeline spans`~~ until 2026-11-22) and `timeline
  lag (final L of N lanes)`; in the JSON report `timeline` (§12); for a case's constraints
  `result.group.MEASURE.*` (`result.span.SPAN.*` until contract 0.36) and `result.lag.*` (§17).
- **A span outside a timeline** (contract 0.24, V36; `vm.rs`'s `Event::Span`, `run.rs`'s
  `ActorState::span`). The walk marks its begin and its end to the driver; the dry run times
  nothing. A run notes the instant the actor (or the sub-actor of a `parallel` or a `loader`
  it stands in) reaches the begin, and at the end, which the actor reaches when the body's
  last op has completed and every `parallel` in it has been joined, records D, the elapsed
  time, with the span's start on the run's clock (nanoseconds since the host's run state was
  made) where a timeline's span has its planned start. So the statistics, the report's place
  (`timeline.spans` in the JSON report, kept under that name), and the constraint names are
  those of a timeline's spans; the five-minute windows are of the run's clock, each host's
  its own. D holds whatever the body waits for: the time of its ops, the hand-off to and the
  join of a `parallel`'s threads or tasks, and under an event loop the time its completions
  wait for the loop. It holds no emulated compute and no wait on another actor, which V36
  refuses in it. Nothing stops a run early on it: a watched constraint is a timeline's. An
  actor whose body holds a timeline issues nothing outside it yet, and a span there is
  refused when the run plans (`plan.rs`).
- **The demand clock and the window** (contract 0.37, V41, 2026-12-03; brief item 83 (i)'s
  stage 3; `DESIGN_REVIEW.md` §3.100, "Stage 3, built"; `vm.rs`'s `Vm::dclock`, `TlShared::judged`
  and `groups`, `exec.rs`'s `OpenSpan`, `dryrun.rs`'s `history` and `groups`). Each lane keeps a
  **demand clock** beside its planned one: a `compute` moves it by `ns` alone (the planned clock
  by `ns` plus `recompute`); an op, a fed op's completion, a wait for a resource or for room in
  a full cache move it not at all; a forked, submitted, or evicted lane starts from its
  parent's, and a joined `parallel`'s parent goes on at the latest of its members'. So it is a
  function of the demand, the same on every system under test and in every run; `demand_now`
  reads it. A timeline's `window {history, warmup, measured}` is evaluated when the walk enters
  it: its lanes start at −H on both clocks (a timed cache's first tick the first k × `every`
  past −H); a measured group's begin is **judged** when its demand-clock start lies in [W, W +
  M], every one when the timeline declares no window, and only a judged instance enters the
  run's `result.group.*` (the executor drops the rest at their end, so a window's p99 and the
  bound count them alone) and the dry run's groups. The executor sums each open measured group's
  host lateness over the ops its lane issues while it is open (nested groups each), the third
  number of `Stats::spans`, read by `late_pPP_s`. The dry run sends an op planned before time
  zero to `Sink::history`, counted apart (`history: ops N  read …  written …, planned before
  time zero and never issued`) and out of the fingerprint and the metrics; a `demand` there
  counts. It says when the last lane ends, how long a run lasts at least (2026-12-29: `timeline: the last
  lane ends N s after time zero, on ideal storage`). It also reports each measured group's judged instances as planned: `group M: n=…
  floor (planned D) p50 … p99 … max …  demand-clock D mean … p50 … p99 …`, the first the floor
  ideal storage gives (the slots' waits in it), the second what the demand alone takes (a
  `session` group's mean is L̄, P1). Under `--order` the first is `D by the run's log`, no floor
  (since 2026-12-29, with the end of a group's joined bodies in it, which no walk but one by a
  log finds after the group's own last statement), and the counts and the last lane's end say the
  same. ~~`aeiou run` refuses a history (H > 0) when its walk enters
  the timeline, until the state at time zero is made (stage 5).~~ Since stage 5 (2026-12-04)
  `aeiou run` walks the history in memory when its walk enters the timeline, before its planned
  time 0: each op planned before zero is done at its planned time, as a walk nobody feeds does
  it, never issued, fed, or written to the order log (`Vm::tl_step`, `TlAt::fed` false for it;
  `Plan::step` gives the executor neither it nor a `compute` that ends at or before zero, and
  every lane, body, batch, or span the history began is at zero for the executor, so no lane
  starts late). The names the history leaves alive at zero (8 bytes a name, `Plan::alive`) go to
  the gate after the run as made before it (`gate::BEFORE`), so a state's file the run removes or
  finds is an answer some order explains. The state itself is §5's.
- **Validity and stopping** (2026-11-14, step 5). Every timeline op's **lateness**, when the
  executor hands it to the driver less its `ready` (the host's, never the system under test's),
  is a histogram, and it is what the 10 ms below judges. What the driver then does before the
  op's latency starts, a write's bytes made above all, and a lane's thread waking or the loop's
  other ops being issued, is the host's too and is not in that number: it is in the lateness of
  the measured groups the op's lane has open (`late_*`), so a group's D is, to the nanosecond, its
  ops' latencies, the host's time before each, and the waits between them (2026-12-29, RC2: that
  part was in D and in no number, a quarter of the D of a 128 MiB write; the limit judges what it
  did). The making of the bytes is given beside it, a write: `result.fill.each`, and the text's
  `making the writes' bytes (…): p50 p99 max`; a buffer grown for a write larger than
  `--buffer-mib`, once a lane, is in the groups' lateness and not in that number. A run whose
  lateness p99 passes 10 ms (`exec::LATENESS_P99_MAX_NS`, the user's choice) is invalid, exit 1:
  the host could not issue the plan on time. Not for a run of an abstract whose timeline
  declares a `window` (contract 0.37, question 8 of the note): its case's lateness budget, a
  constraint with `invalid = true` over `late_pPP_s`, judges it in place of the fixed 10 ms. A **certain failure** is a would-be drop, a body
  lane's L past `--lag-ceiling SECS` (never in a timeline of `order: "run"`, which has no L), or a case's constraint `result.group.MEASURE.window_p99_s` or
  `.max_s` `<=` (or `<`) a number already lost (`case::watches`): the executor keeps D by window
  of planned start while one is watched, and a window **closes** once the planner is past its end
  (or has ended) and every span planned in it has ended; one closing above the number decides
  the constraint, the result being a maximum over windows. An instance sees its own spans and a
  window's p99 is of every instance's, so `window_p99_s` is watched only of a group that one
  instance of the whole run has, in its timeline (one host; `Ast::measurers`), and is judged after
  the run elsewhere; `max_s` is watched always (2026-12-30, RC4: one replica's window above the
  limit stopped a run that then passed, short of its plan). Under `--on-certain-failure stop`
  (the default) the driver, at the first, leaves the planner, issues nothing more, and lets what
  is in flight complete; under `continue` it goes on. Judged on the whole run's report before the
  fingerprint: a would-be drop or the lateness, invalid (exit 1); the ceiling crossed, not passed
  (exit 3, `run::DidNotPass`); a lost constraint fails with the constraints after the run (exit
  3), and a stopped run never passes. The constraints are judged and reported past the ceiling too,
  and one with `invalid = true` that fails is exit 1 there as elsewhere (2026-12-30, RC4). Its fingerprint is not judged, its op set being part of the plan's.
  Its answers and changes of names go to the gate after the run as any instance's do (2026-12-29,
  RC2: they were lost, and another instance's true answer was then one no order explains, an
  invalid run), and its order log ends at the last op fed without a gap. The text
  report adds `timeline lateness (…)` and `certain failure: … ; the run stopped there`; the JSON
  report's `timeline` adds `lateness` (a histogram), `lateness_p99_max_ns`,
  `lag_ceiling_crossed`, `certain_failure`, and `stopped`. A stopped run's `compute` is of the
  computes its lanes reached, and what the walk sums to its end is not known of it (2026-12-29,
  RC3: the computes were the plan's, up to 10 s ahead, and the sums left out with no word): the
  text says so, the JSON's `demand` is absent and its `timeline`'s `counts`, `open`,
  `recompute`, and `caches` null, on the merged report too when any host stopped, and a
  constraint over a count does not pass, `no value: the run stopped before its plan's end`,
  without making the run invalid. Stopping is per host: another host's
  timeline goes on (a coordinated stop is not built).
- **The series and the edge waits** (2026-11-14, step 5). ~~`--series FILE`~~ `--series`, `rank-R.series.jsonl` in the run's directory since 2026-12-03 (the user's choice:
  a file of its own, so the reports stay small and memory flat) writes, for each instance, a
  JSON line a second of **run time**, by when its ops completed, and a line a second of
  **planned time**, by when they were planned (`exec::SeriesRow`): `clock`, `actor`, `s`, `ops`
  by kind, `creates` (opens with `O_CREAT`), `read_bytes`, `write_bytes`, `writes`, `write_ns`,
  `write_max_ns` (each write's latency, since 2026-12-29; its hand-over to completion before), `edge_waits`, `edge_wait_ns`,
  `lateness_max_ns` (hand-over less `ready`); a run second also `live_lanes` (body lanes that have issued and not ended,
  and worker and eviction lanes with an op in flight or due, the most sampled in it), `staging`
  (each workers' held bytes, the most sampled), `backlog` (each workers' writes submitted and
  not yet written, `{writes, bytes}`, the most of each sampled), `evict_queued` (eviction ops of
  started batches not yet completed, the most sampled), and `planner_lead_ns` (the planner's
  next event's planned time less the clock, the least); a planned second also `evictions`
  (eviction batches started) and `eviction_max_ns` (the longest of its batches, once ended). A run second is written once a
  second has passed its end (a lane's thread times its completions), a planned one once every op
  planned in it has completed, so the executor holds only the seconds still open; at the end,
  every one. Each host writes its own file. The reports carry a summary: the seconds of run time
  and the peak second of read bytes, written bytes, ops, live lanes, workers' backlog, and
  eviction backlog (`timeline series: …`, the JSON report's `timeline.series`), and, with or
  without a series, the edge waits (ops that waited on another lane's op on their path past
  their own readiness, and the waits summed: `timeline edge waits`, `timeline.edge_waits`).
  Not yet in the series: the tiers' capacity held (the VM's tier state is not given to the
  executor).
- **The worker and eviction lanes, reported** (2026-11-14, after the smoke run, `DESIGN_REVIEW.md`
  §3.99 "The smoke run, and a would-be drop revisited"). A run whose session lanes issue nothing
  (every write submitted, every unlink an eviction's) showed no live lanes and no lag. With or
  without a series: each workers' backlog peak, writes submitted and not yet written and their
  bytes (`timeline staging `…`: … backlog peak N writes (B)`, `timeline.staging.W.backlog_peak_writes`
  and `backlog_peak_bytes`); each eviction batch's duration, from its start (its tick, or the
  storing lane reaching it) to its last victim's completion, and its overage, how far that is
  past the next batch's planned start on the same lanes (`exec::summarize_evictions`; `timeline
  evictions: N batch(es), duration p50 … p99 … max …; K past the next batch's planned start,
  overage max …, sum …`, `timeline.evictions {batches, duration {p50_ns, p99_ns, max_ns}, overage
  {batches, max_ns, sum_ns}}`); an op pushed to an eviction lane belongs to the latest batch on
  it planned at or before the op (the planner may push a timed batch before the previous one's
  ops). The lag line is printed with no lane (`final L of 0 lanes: no session lane issued an
  op`).
- **Container layouts** (0.2). `size` and `offset` of a unit or column handle, `units`, and
  `unit_index` follow the formulas of `schema/README.md` §2 (*Container layout*) exactly, in
  integer arithmetic except a column's share `floor(size × weight)` in IEEE doubles, which
  Python's writer computes identically. The unit lengths of a file are computed once per
  file and held in a bounded per-actor cache (`GRAMMAR_OPTIONS.md` §6.3). Under `stream`,
  `consume` and `pick` draw file ids from `Perm(files, …)` with the same position formula;
  `offset(s)` of a sample in a one-column container is the start of its payload.
- **File positions.** `open` sets the position to 0 ~~(`APPEND`: the known size)~~; a `read` or
  `write` without `offset` uses and advances it; `lseek` moves it. Under `APPEND` a `write`
  without `offset` goes to the end as known, wherever the position is, and leaves the position
  after it, as the kernel does (2026-12-29, RC3: the position was the end from the open, so a read
  before any write was planned at the end). One with an `offset` goes to the end too and leaves the
  position, as Linux's `pwrite` on such an open does under every backend (2026-12-30, RC5: it was
  planned at its offset, and the file was not the one the plan read back); the op's offset is
  where it goes. A directory's position is its listing: `readdir`
  leaves it at the end, where another gives no entry, until an `lseek` to 0 (`SET`) or another
  `open`; any other `lseek` of a listed directory is refused, its positions being the file
  system's own (2026-12-29, RC3: each `readdir` was planned as the whole listing). A read's expected count is
  `clamp(size − offset, 0, len)` when the size is known. `until_eof` issues reads of `len`
  until the known size is exhausted, then one more (returning 0). An `as_written` object's
  size is the end of the furthest write of a byte or more (2026-12-30, RC5: one of none past the
  end was planned to make it longer, and under `APPEND` to move the position to the end) this
  actor issued to it through the same path at this position, as truncates and fallocates since change it (rule V4; the sum of the write lengths
  until 2026-11-03, `FS_API_SWEEP.md` S-19) (rule V4 guarantees a reader that uses `until_eof` on one is the writer).
  Where the document shows another instance or another lane writing the same object further
  (`writers.rs`), the end of that write is its size: for a read that reaches past the walk's own
  end, and for `size`, `until_eof`, and `lseek` from `END` (2026-12-30, RC4: ior-hard's read-back
  on two hosts or more, of another rank's blocks in the one file, was planned to return nothing
  past the reader's own last block). Shown is: the write's fields can have this object's values
  (literals, parameters, the instance, the loop and lane indices, and sums, products, quotients,
  and remainders of one of these with a constant), the conditions and the loops around it can be
  met with them, and its offset, length, and count say where the furthest ends (stated, or after
  an `lseek` from `SET` or the `open` just before it). ~~A write in a later statement of the same
  actor, outside a loop that holds both, or past a later global barrier in another actor, is not
  yet made. What is not shown (a name made by a draw, two indices in one field) counts for
  nothing: the walk's own end stands.~~ Which writes are made by then follows the loops the write
  and the read stand in together (2026-12-30, RC5): those of an earlier turn of one, or of this
  turn in an earlier statement, and none from before the walk's own last truncation or removal of
  the object; in another actor, those before no later global barrier. A lane's writes are another
  walk's to the one that forked it, whatever the number of lanes (until then a `parallel` of width 1,
  or a lane chosen by a condition, was taken for the reader's own, and its file read back was
  planned empty). What is not shown (a name made by a draw, two indices in one field, a lane
  running beside the read, one that truncated what another walk wrote) is not counted, and where a size or a read's count hangs on it
  `aeiou dry-run`, and `aeiou run` at its space check before the gate, print `WARNING: the size of
  … is not sure`, once a namespace. Where every instance writes the object, to ends that differ
  and are not known (an append, a truncation, a position that differs), a read that states its
  length returns what it asks for, and the other three are refused, with the path. It is the
  document's answer, the same on any number of hosts.
  All this is for a walk that has written or truncated the object itself, by this position and since
  it last removed it (a lane has what its parent did before the fork). To any other the size is not
  known, whoever wrote the file: a read that states its length is planned to return all it asks for
  (V4: a reader states the length), and `size`, `until_eof`, and `lseek` from `END` are refused.
  Where the document shows the end of what others wrote, and such a read asks for more, the same
  two commands (not `aeiou run --ignore-space`) print `WARNING: a read of … is planned to return all
  it asks for`, once a `read` of the document, and the run stops there (2026-12-31, RC7: nothing was
  said). Where it does not show that end, nothing is printed.
- **A divisor named by a parameter** (contract 0.10, `DESIGN_REVIEW.md` §3.75). In `{id div
  files_per_directory:05}` the name is bound to the parameter's value when the model is built
  (`eval::bind_pattern`), so names, `dirs`, datagen's runs, and `--subset`'s rounding see the
  number; the resolved definition (§5) carries the pattern with the number in place of the name
  (`payload::bind_pattern`), so another width is another dataset id and the default width's id
  is the literal pattern's. A value of zero or less, or not an integer, is refused, naming it.
- **`readdir`** is one op in the stream; how many `getdents64` calls it takes is a backend
  matter, like the RPC count of a read.
- **Fingerprint.** Sum modulo 2⁶⁴ over ops of `xxh3_64(kind ‖ actor ‖ n ‖ i₁…iₙ ‖ offset ‖
  len ‖ aux ‖ path [‖ 0 ‖ path₂])`, where `offset` is the effective offset of a read or write,
  `len` the requested length, `aux` the open flags and mode, `lseek` whence, `ioctl` request,
  `mkdir` mode, or `fallocate` mode (contract 0.14; mode 0 the only one before, so every
  earlier fingerprint stands), and `path₂` is `rename`'s destination. `kind` is the op kind's
  number, `truncate` (2026-11-02) numbered after every earlier kind for the same reason. `phase`, `expect`, results, and
  issue order are not hashed. Two runs with the same fingerprint executed the same multiset
  of positioned ops. *Exactly* (2026-12-30): the hash's seed is `0x0f1e6e12a1e70000`; `kind` is
  one byte, n (the enclosing indices, as a draw's key has them) four, `actor`, each index,
  `offset`, `len`, and `aux` eight, all little-endian; the paths are the pattern's, relative to
  the root, whatever endpoint they are on. The kinds, from 1: `open`, `close`, `read`, `write`,
  `lseek`, `ioctl`, `fstat`, `stat`, `fsync`, `fdatasync`, `unlink`, `ftruncate`, `fallocate`,
  `mkdir`, `rmdir`, `rename`, `readdir`, `fadvise`, `truncate`, `access`. `offset` and `len` are
  0 where the op has none; an `lseek`'s `offset` is its argument, and a `truncate`'s or
  `ftruncate`'s `len` the new size. `aux` is 0 but for: an `open`, bit b set for the flag b, from
  0, of `RDONLY`, `WRONLY`, `RDWR`, `CREAT`, `TRUNC`, `EXCL`, `APPEND`, `CLOEXEC`, `DIRECTORY`,
  `DIRECT`, `SYNC`, `DSYNC`, `NOATIME`, `NOFOLLOW`, and its `mode` times 2^32 (none given 0, an
  explicit 0 as 2^31); `lseek`, 0 `SET`, 1 `CUR`, 2 `END`; `ioctl`, 0 `TCGETS`, 1 `FIONREAD`, 2
  `BLKGETSIZE64`; `mkdir`, its mode, 0777 when none is given; `fallocate`, Linux's bits
  (`KEEP_SIZE` 1, `PUNCH_HOLE` 2, `COLLAPSE_RANGE` 8, `ZERO_RANGE` 16, `INSERT_RANGE` 32,
  `UNSHARE_RANGE` 64, `WRITE_ZEROES` 128); `fadvise`, 0 `NORMAL`, 1 `RANDOM`, 2 `SEQUENTIAL`, 3
  `WILLNEED`, 4 `DONTNEED`, 5 `NOREUSE`; `access`, `X_OK` 1, `W_OK` 2, `R_OK` 4 together. A
  repeated read or write is an op each time, and an `until_eof` ends with the
  read that finds nothing, after the short one where the file has a tail.

## 3. Costs

Dry-run walks an actor instance at 150–350 ns per op on one core (one thread per instance,
so `--replicas 8` uses eight; re-measured 2026-10-01 after the walk became a resumable state
machine, §8: `diskann_build` 203M ops in 36 s against 32 s before, +12 %, the explicit
stack and the pending op slot standing in for the recursion's stack frames). The committed abstracts at their defaults: training shapes in
under a second; `lmcache_local_disk` 72M ops per instance in 24 s; `diskann_search` 68M
ops in 28 s; `diskann_build` 203M ops in 33 s. Memory is a few MB: no per-file
structure exists, and an actor's state is its frames, bindings, open files, and the as-written
sums of the objects it created. The obvious speed-up, caching a bound handle's resolved path
instead of re-formatting the pattern on every op, is not done yet.

**The lowering (brief item 94, 2026-12-18; `lower.rs`).** `aeiou run` and `aeiou dry-run` walk a
copy of the abstract made once its parameters are resolved: every subexpression of parameters
and literals alone (arithmetic, comparisons, logic, `cond`, `param`, and `elem`, `len`, `sum`,
and `table` of a parameter array) folded to its value, on the document's JSON, then parsed again.
A subtree that fails to evaluate is left as written, to fail where it did; nothing of the lane,
the run, or a draw is folded, so no draw's site moves; a table's bounds named by a parameter
array become its values when in order (V52), and a table whose bounds are all literals makes and
judges its list once. The abstract, its hash, its lock, and the workload id are the written
document's; the walk is the same (every committed case's plan fingerprint and demand held by
`aeiou-catalog write --all-shapes --same-plan`). Measured: the KV generator's case
`agentx-tiered` dry-runs in 11.4 s against 14.0 s. With it, a content's test for `word` made by
the expression's structure, an object's field values in a short vector, and the counts and
latency histograms by kind in arrays: md-workbench's bench at 8 ranks spends 13 % less user CPU.

## 4. `aeiou run` (2026-09-30)

What runs where, and what is checked. The design reasoning is `DESIGN_REVIEW.md` §3.23.

- **The backend is the abstract's unless the command line names one** (2026-10-01, contract
  0.3, `DESIGN_REVIEW.md` §3.48; two axes since contract 0.6, an API per protocol since 0.7,
  2026-10-09, §3.65). The POSIX names' backend is an API and a cache mode, the S3 names' an
  API. An abstract may declare the API its traced application issues POSIX I/O through
  (`safetensors_load`: `mmap`), its cache mode, and how its S3 client waits; one that declares
  none is `sync`, `per-open` (each open's own flags decide), and `blocking`. `--posix`,
  `--cache`, and `--s3` each override one. Under any other choice the op stream and the
  fingerprint are the same and the storage sees another workload, so the run prints `posix X
  cache Y  s3 Z is not the abstract's (…)` (naming only the protocols with names) and the
  report carries both (§12); `--cache direct` against the abstract's `per-open` is such a
  difference. Under `mmap` a `truncate` or `ftruncate` shortens the mapping of every open of
  the path in the process, whichever actor, sub-actor, or trace lane holds it (`run::Mapped`,
  weak references by path, swept when they double; `Backend::resized`; 2026-11-02,
  `FS_API_SWEEP.md` S-42: another actor's mapping stayed at the old size and a read past the
  new end was a SIGBUS); a host cannot know of a truncate on another, so a file truncated on
  one host and read through a mapping on another can still fault. `--cache direct` under `mmap` is refused, and so is `mmap` for an abstract with
  an open whose own flags have `DIRECT`, or a trace with one, naming the first (2026-11-02,
  `FS_API_SWEEP.md` S-24: its reads were page faults through the page cache with nothing
  said); an abstract that declares `posix: mmap` with such an open is refused by the validator. An option for a protocol the
  abstract has no names on (`--posix`, `--cache`, the ring, AIO, and `mmap` knobs without a
  `posix` name; `--s3` without an `s3` name) is refused, since it would change nothing, and a
  run with both protocols whose APIs are of different kinds (`--posix sync --s3 async`) is
  refused (V19 holds the abstract to the same). The actors run on event loops when either
  API is event-driven: `io_uring` and `libaio` loops carry the S3 names' ops through the
  object engine beside their own, and `s3` names alone under `async` run on loops with no
  ring (`uring::WaitIo`, which only polls the loop's eventfd). `dry-run` prints `declared
  posix X  cache Y` and `declared s3 Z` when the abstract declares them. Measurements recorded
  before 2026-10-09 name a pair in one word: `io_uring-direct` is `--posix io_uring --cache
  direct`, `sync` alone is `--posix sync --cache per-open`; those recorded under `--io-api`
  (2026-10-09, before contract 0.7) name the same values `--posix` takes.
- **Where each dataset and namespace lives** (2026-10-09, `DESIGN_REVIEW.md` §3.65,
  `endpoint.rs`). Under `--root`, unless `--endpoint NAME=DIR` places it: the endpoint is
  where the name's root directory (its pattern's constant prefix, `schema/README.md` §6)
  lives, so under `--endpoint sysp=/fast` the path `kv/sys/0001/blk_0002` of a dataset
  rooted at `kv/sys` is `/fast/0001/blk_0002`. A path falls under the longest placed root
  that is a prefix of it, else under `--root`; a dataset rooted inside a placed namespace
  moves with it unless it has its own endpoint, and namespaces sharing a root share its
  place (two endpoints for one root must agree). Every path the run touches goes through
  this one function: the ops of both drivers, the dataset and namespace manifests, the
  emptiness check and `--clean-namespaces`, the residency check, and `aeiou datagen` and
  `aeiou-datagen`, which take the same flag. A `trace` node's paths stay under `--root`.
  The run prints each endpoint and warns when one is on another file system than `--root`,
  whose mount alone the counters sample (below); the report records them under `options`.
  ~~Endpoints are directories, for `posix` names; an abstract that declares
  `protocol: object` is refused by `run` and `datagen` until the object engine is built.~~
  An endpoint is a directory for a `posix` name and `s3://BUCKET[/PREFIX]` for an `s3`
  one (`object` until contract 0.7), which has no default place (2026-10-09, §16).
  No two datasets land in one place (2026-10-15, RC1 review, bug R34): their roots, resolved
  (`--endpoint` or `--root`; a directory made absolute, `.` and `..` gone, symbolic links of
  its existing part followed; a prefix with its bucket and server), may be neither equal nor
  one inside the other, as V13 asks of the abstract's roots, since `datagen` wants each
  empty and writes one manifest at each. `Endpoints::parse` compares the placed ones, and
  `datagen` (not on a resume) and `run` compare them all against `--root`
  (`Endpoints::datasets_apart`); a usage error names both places. A namespace's place may
  hold a dataset's (the lmcache layout), so namespaces are not compared.
- **Threads.** One OS thread per actor instance. A `loader` spawns `workers` threads that
  live until the actor ends; a `parallel` ~~spawns `width` threads and joins them before the
  node returns~~ runs its `width` sub-actors on threads the forking actor keeps (the
  sub-actor pool, 2026-10-01, `DESIGN_REVIEW.md` §3.36) and returns when all have ended;
  either may nest. ~~Sub-actor `k` of a fork always runs on pool thread `k`, the pool grows to
  the widest fork its actor has issued,~~ The forking thread runs sub-actor 0 itself
  (it would otherwise sleep until the others end) and sub-actor `k ≥ 1` always runs on pool
  thread `k − 1`, so the pool grows to the widest fork its actor has issued, less one, and
  a `parallel` of width 1 makes no thread (2026-10-01, later; `DESIGN_REVIEW.md` §3.38); and its threads idle between forks and end with the
  actor. A pool thread keeps its two buffer rings and, when its sub-actors fork in turn, a
  pool of its own; ~~the backend and the file table are new for every sub-actor~~ the file
  table is new for every sub-actor (what the parent had open at that fork), and the
  backend is kept too since the `mmap` backend holds no mappings of its own (the same
  day, §9). The report's
  `threads` is therefore the number of threads the run created, not the number of
  sub-actors it ran, and `threads_peak` the most of them live at once on each host, summed over
  the hosts (2026-12-29, RC3: it was `threads` again); the text says `threads 42 (at most 7 at
  once)` where they differ, as under a loader inside a loop, whose workers are new each time. Every sub-actor starts from a snapshot of its parent's
  position and bindings (`vm::Snapshot`) and sees the files the parent had open at the fork;
  what it opens itself is its own. The VM's file positions and as-written sums are the
  snapshot's too: a sub-actor's reads, writes, opens, and closes move neither a sibling's nor
  the parent's, and the dry run, which walks the sub-actors inline in index order, gives
  each the parent's state at the fork and the parent its own back after the last (2026-10-14;
  the walk had carried them from sub-actor to sub-actor and back to the parent, so its
  fingerprint was not the stream `run` issued). The kernel's position of an inherited
  descriptor is shared, so an op at it is refused (V24, `schema/README.md` §4). A file the
  abstract opened and never closed, still held by its actor alone when the actor ends, is
  left to the process's exit, as an application's is (pfind's start directory in IO500's find),
  and not closed then: every backend once closed it, a `close` the application never makes,
  which the capture of `aeiou run` against real IO500 showed (2026-12-17, `IO500_REGISTER.md`
  G29; `ActorState`'s drop, `OpenFile::leave_open`); that is the actor instance's own line: what
  a sub-actor (a loader's worker, a timeline's lane) opened and never closed is closed when it
  ends, on every backend (2026-12-29, RC2: the event loops left it open, a descriptor a fork,
  until `EMFILE`); an object's handle is never left so, V18
  requiring its close. The VM's walk runs on the thread, so blocking calls
  are simply blocking: this is the `sync` fidelity reference of `PROJECT_BRIEF.md` §5~~, and
  the asynchronous backends will need a resumable VM instead~~. The VM is resumable since
  2026-10-01 (`vm.rs`: `next` yields one event at a time), and the `io_uring` backends park
  it on an event loop instead of a thread (§8).
- **Loader.** An ordered channel named after the loader with `workers × prefetch` slots
  bounds batches *started*: worker `w` builds batches `w, w + W, …` and may start batch `b`
  only once fewer than `workers × prefetch` batches are started-but-untaken, which is
  PyTorch's index dispatch. `take` blocks until the next batch in order is complete. A `take`
  after the last batch, or an actor that ends with batches untaken, is an error: producers
  are finite and the multiset is fixed (`NAPKIN_MATH.md` §4.1). A loader inside a loop (one
  per epoch) declares its channel again in each iteration; the last iteration's is retired,
  its workers joined, when every one of its batches is taken, and declaring it again before
  then is an error (2026-10-14; `run` had refused the second declaration that `check` and the
  dry run accept).
- **`channel` / `put` / `take`** are the general form: ~~`put` blocks while `capacity` items are
  delivered and untaken~~ an item's `seq` is its position on the channel, 0, 1, 2, … each put
  once while the channel is declared, and `put` blocks until `seq` is below the number of items
  taken plus `capacity`, as a loader's batch waits for its slot, so at most `capacity` are
  held; `take` returns the next in `seq` order, or any item if unordered (2026-10-15, RC1
  review: bounding the count held let a later item take the room an earlier one needed when
  several sub-actors put, so the loader written out in the primitives (`GRAMMAR_OPTIONS.md`
  §3, Option A), or loader workers putting on a channel smaller than their batches in flight, hung or
  finished as the threads happened to run). A `seq` below 0 or put before on the channel is
  an error naming both (a channel declared once outside a loop numbers its items across the
  iterations, `e·n + b`, or is declared in the loop; an ordered one had waited forever for an
  item numbered past the repeats, an unordered one kept the item once). Under the thread
  runner a wait that every thread of the actor is in, each parked on one of its channels with
  nothing left to change one, is an error naming the actor, as it was in the event loop (§8)
  (the same day; it had hung), unless a thread that failed left it so: then it is that
  failure's echo, and the failure the cause (the same day; a sub-actor parked as its sibling
  failed was reported stuck in a run in hundreds). A
  `channel` declared again (in a loop) replaces the last one when nothing put on it is left
  untaken, and is an error otherwise. A channel or loader is the actor's, declared outside any
  `parallel` or `loader` body (V26, 2026-10-15): declared by sub-actors, each replaced the
  others' when it happened to be empty, so the run's outcome depended on timing. A channel a
  loader's workers put or take on is declared at one site, outside every loop or in the body
  the loader is in, the loader declared at one site (V26, 2026-10-15): workers run beside
  the actor and look a name up when they put or take, so a channel declared again under them
  was the old one or the new one as timing had it. A `take` in a loader's body is refused
  (V26, 2026-10-15): the workers took beside each other and the actor, so which of them got
  the item the actor put, and whether the run finished, was timing (`channel c; loader q
  {take c}; loop {put c; take q}` passed both checkers, then failed or passed by time scale
  and backend). A channel has one taker at a time (2026-10-15, RC1 review): each sub-actor
  carries its fork path, (fork instance, index) per fork from the main line, and a `take` by
  a sub-actor of the same fork instance as the channel's last taker but another index is a
  run-time error naming the channel and both indices, under every engine; two takers of one
  `parallel` had got whichever items they reached first, so the run finished or waited
  forever by timing and work went out by timing. Each sub-actor's op stream is fixed, so two
  takers of one fork always both take and the error is every run's outcome. The main line
  before and after a fork, the sub-actors of successive forks (a `parallel` in a loop), and a
  sub-actor and the sub-actors of a fork inside it take in turn and are not refused. A put's
  window starts at the lowest seq not yet put when that is below the items taken (the same
  day): an ordered channel never takes past it, an unordered one had, keeping every seq
  above the gap (memory without bound) and taking the gap for a full run; now the record
  stays within `capacity` and a seq never put is a wait nothing ends, its error saying which
  seq ("to put 2 (seq 0 is not put yet)"). So on an unordered channel too a put runs at most
  `capacity` seqs past the lowest one not yet put: a producer putting `7` before `1` on a
  channel of 2 waits for `1` (an error if it is the one to put it), where it had gone on.
- **Barrier.** The participants of `barrier {scope}` are the instances of every template
  whose body contains it outside any `parallel` or `loader` (a barrier inside a sub-actor is
  refused). An instance that finishes leaves its barriers; a generation completed without
  one that has left is counted and reported as a warning, since it means the instances did not all
  hit the barrier the same number of times (2026-12-30, RC5: only where it left while the others
  waited, which is the timing's, so most such runs said nothing). Across hosts the barrier is two-level (§6),
  behind the same `Coordinator` trait. Its own cost is small against a step: measured
  2026-10-14 with no I/O and no compute (2,000 barriers, four GPUs a rank, every rank on one
  20-core host over loopback), about 0.1 ms a barrier on two ranks, 0.25 ms on eight, and
  0.8 ms on 32, the same under `sync` and `io_uring`; a network adds its round trip
  (`DESIGN_REVIEW.md` §3.71 point 4).
- **`compute`** sleeps for `ns × --time-scale` and is recorded unscaled. `--time-scale 0`
  runs the I/O back to back. The sleep is the same under every backend (2026-10-14, RC1
  review): the run sets a timer slack of 1 ns before it spawns a thread (the default 50 µs
  made a `compute` overshoot by however much the backend's wait was slackened, so emulated
  time depended on the backend; a trace's gaps sleep alike), and a compute right after
  another is timed from where the previous one ends, not from when its sleep returned, so a
  run of consecutive computes takes their sum plus one wake-up's lateness. Any other step
  (an op's completion, a take, a barrier) restarts the clock: the application computes once
  it has what it waited for. So does a `parallel`'s join, the start of a sub-actor, and a
  loader worker's next batch (2026-12-29, RC3: the thread backends timed those from a compute
  another sub-actor or batch had ended with, and cut them short).
- **Buffers.** Each thread has a 4 KiB-aligned read ring and a write ring of `--buffer-mib`
  (default 8), allocated on first use and grown to the largest op, so successive copies land
  in successive slices and the aggregate across threads exceeds L3 (`NAPKIN_MATH.md` §2.2).
  A ring is allocated, grown, and faulted in before the op's clock starts: its cost is the
  runner's, never the first large op's latency (2026-10-15). A read's buffer is as long as its call
  asks, but past `--buffer-mib` only what the plan has it return is faulted in, and counted by §11
  (2026-12-30, RC6: a program that asks 2 GiB of a 625 KiB file took 2 GiB, 0.8 s of its phase);
  under `O_DIRECT` all of it, for the kernel takes every page of the buffer inside the call. Under the thread backends an
  instance's own thread takes, before the run's time begins (`elapsed`, from the first instance
  that has its buffers, on the first host that has, to the last one's end; so in no phase),
  the read ring if it will read and the write ring if it will write, each as large as the largest
  such op two looks at its body find (RC6; the first such op's until then): 4,096 ops, computes,
  and the like with each loop at its first iteration alone, and the first 4,096 as they come,
  sub-actor 0 of a `parallel` among them, for it runs on that thread (2026-12-30, RC4: the first read and the
  first write of a run each faulted a ring in inside their phase's wall time, 50 to 80 ms for 16
  instances at the default). An op the looks do not meet, larger than those they do or the first
  of its kind, a `parallel`'s other sub-actors, and a `loader`'s workers, whose threads begin where
  they stand, take or grow theirs at the op that needs it: in no op's latency, but in the wall time
  of the phase it is in. A smaller `--buffer-mib` lessens what a first ring takes there; what a
  ring's growth takes, only one of the largest op's size or more removes.
- **Writes** carry the positional content of §5 for the object at that offset
  (`--write-compress` sets the ratio; no dedupe control on writes yet).
- **`--cache direct`** (under any API but `mmap`) adds `O_DIRECT` to every regular-file open. An unaligned read (the
  `until_eof` idiom's last read starts at EOF, which is rarely aligned) is rounded out to
  4 KiB and the requested part is counted, as an `O_DIRECT` shim under a buffered application
  has to do; an unaligned write is refused.
- **Structural checks, every op.** A read must return the computed count; a write its
  length; `readdir` the computed entry count for a one-sample-per-file, unchunked dataset
  directory (`.aeiou*` entries not counted); a failing op's errno must be in the statement's
  `expect` list (matched by number: any errno's name as `strace` prints it, an alias such as
  `ENOTSUP` or `EWOULDBLOCK`, or `E<number>`; 2026-10-15, RC1 review). Anything else aborts
  the run with the actor, position, and op. The runner never looks at the bytes
  (`PROJECT_BRIEF.md` §5, *Data verification*).
- **Parameter files** (2026-09-30, `schema/README.md` §8). `--params-file FILE` applies a
  `.params.json` set over the defaults; several apply in order and `--param` applies last.
  The file must name this abstract (and this AST's hash, if it names one); every value must
  be a declared parameter of the same kind as its default (`--param` is held to the kind too).
  Its entries carry a state (`params_version` 2, contract 0.11): a later file or `--param`
  never replaces a value an earlier file locked (`--param steps: locked by A.params.json`),
  a `{"required": true}` entry leaves the parameter without a value until a later one gives
  it, and a file with a `run` table is refused (the identity options come from a lock).
  The header line prints each file with its SHA-256, and the datagen manifest records them as
  provenance; the identity of a run is still the resolved values. A **required** parameter
  (contract 0.11) has no default: a run, a dry run, or a datagen without a value for it is
  refused before anything else, every such name listed (`required parameters with no value:
  batch, step_time`), and a value given is held to its declared `kind`.
- **Storage-reported values** (contract 0.11, `DESIGN_REVIEW.md` §3.78 point 11; a
  namespace's, 0.12). A parameter whose default is `{"from": "st_blksize", "of": D,
  "fallback": N}` takes, under `aeiou run`, the `st_blksize` of `stat` on dataset `D`'s first
  file (what the application's `fstat` of a file it opens sees; a directory's is no guide,
  since Linux's NFS client reports its READDIR size there). Where `D` is a namespace: an
  input one's (read-only, V14) is that of ~~the first object its manifest lists, or of the
  manifest where it lists none~~ its manifest, which lists no objects since 2026-12-14; an output one's, empty at the start, is that of a probe file,
  `.aeiou-blksize-HOST-PID`, created under its root (the root made if missing) and removed at
  once, so a file the run creates there gets what the probe got. Each host probes apart in
  the shared root, and rank 0's check that an output root is empty passes over another
  host's probe and leaves it (V13 keeps generated names off `.aeiou`). The number is read on
  every host before the model is built, so a host whose storage reports another number has
  another identity and the coordinator refuses it.
  `N` where `D` is in an object store; `aeiou dry-run --st-blksize [D=]BYTES` stands in for
  the storage, and without it the dry run takes `N`. A run whose fingerprint is not the one
  expected names each number that is not its `N`, and the option (2026-12-29). The header prints a `storage-reported:`
  line with each number and where it came from, and the report holds them under
  `storage_reported` (§12) beside the parameters in effect. A value given in a parameter file
  or with `--param` replaces it, as any default.
- **Startup.** Every dataset's manifest must match the resolved definition (§5); the ids are
  printed and may be pinned with `--expect-dataset-id`. Numbers are compared by value (`payload::same`):
  a corpus made before 2026-12-30 with an integer given for a float parameter (`100`, now `100.0`)
  carries another id than one made since and is accepted, its own id the one printed and pinned; so
  are such a namespace's manifest and a state's (RC4). Namespace roots are created and must
  be empty; `--clean-namespaces` empties them, leaving a dataset root or an input namespace
  root that lies inside one alone, wherever its endpoint places it (a directory, or a prefix
  of the same bucket; 2026-10-15, RC1 review) and however the two are spelled: directories are
  compared as the file system resolves them, links and `..` and a relative path included
  (2026-12-30, RC4: compared as written, a dataset was removed). An output namespace's root inside another's is
  its own namespace's to check and to empty, not the outer's leftover, and a directory on the
  way to it is looked into, so a file beside that root is still found (a link on the way is not
  followed). A directory on the way to a dataset's or an input's root is left alone whole, for
  what lies beside that root may be another job's (2026-12-29, RC3 review: the outer was refused
  for, or emptied, a directory the run had just made for the inner).
  What `--clean-namespaces` may delete is what runs wrote (2026-12-30, RC4 review: a namespace
  whose root is `--root` itself, IO500's, took the datasets and the files beside it for its
  leftovers). A root that holds, at any depth, a `.aeiou-dataset.json`, `.aeiou-state.json`, or
  `.aeiou-state.dirty` that is not this workload's is refused with the flag or without, and so
  is one with no sign of a run, at it or at a directory above it under `--root`: the manifest
  `.aeiou-namespace.json`, or `.aeiou-namespace.started`, the run's mark. Rank 0 makes the mark at
  every output root before it looks at what is there, takes it back when the gate does not open
  (a dead run's that was there is put back), and removes it once the manifest is written, so a run
  that died leaves it; and so does a clean that was stopped or failed, which the next one
  finishes (2026-12-30, RC4: the manifest went among the first, and what was left was refused as
  nobody's). Every root is judged
  before anything is deleted. The mark is no op, and is never counted as an entry of the root.
  The mark is also the run's claim of the root (2026-12-30, RC5; `claim.rs`, §5 "Claims"): it says
  whose it is, and another run on that root is refused while it is at work, with
  `--clean-namespaces` or without, told which command on which host and since when, and not told
  to give the flag (two runs begun together on one empty root both found it empty, shared it, and
  passed, and the flag emptied a root under a live run). A mark whose process is dead is only a
  sign, and is taken over without a word; one of a host this one cannot see is given up by the
  command in the refusal. A run whose mark was taken over by hand while it lived is invalid and
  writes no manifest. A live run's root, or a live datagen's, below the one to be emptied is no leftover, and neither is
  a root inside one that a live run holds: both are refused. The marks are one file and one link a root, before the gate, where
  the mark was written before; after the last op, one read more before each removal.
- **Ranks.** `--rank r --ranks R` give this host its GPU id range, contiguous blocks of
  `ceil(G / R)`; `--rank-rotate k` makes it run rank `(r + k) mod R`'s range instead. Nothing
  in the op stream depends on the host, so rotating a read run against the write run's host
  list makes every host read what another host wrote (`DESIGN_REVIEW.md` §3.24). `--ranks`
  above 1 needs `--coordinator` (§6).
- **Input namespaces** (`input: true`, V14). The run requires `.aeiou-namespace.json` at the
  root (`schema/README.md` §6), refuses a root that holds the mark `.aeiou-namespace.started` (2026-12-30,
  RC5: a run is at work there, or the last one, or a `--clean-namespaces`, did not come to its
  end, so what is there is not whole whatever a manifest says; one read more a root on every host, before the
  gate; a clean deletes the manifests before anything else), refuses a differing definition (for a namespace declared
  `same_run`, V15, also a `--seed`, a `--replicas`, or a parameter common to both abstracts that
  differs from the writer's, each difference named), never empties the root,
  prints who wrote it and how long ago (`--max-gap` makes a longer gap an error), and ~~counts
  the opens of recorded input objects that hit the host that wrote them; one or more is a
  warning, or an error under `--require-cold`~~ warns when this host wrote part of the GPU
  range it is about to run, by the manifest's rank records, an error under `--require-cold`
  (2026-12-14, brief item 88's A4, `DESIGN_REVIEW.md` §3.100 "Stage A4, the created paths"). At the end of a successful run the manifest
  is written for every ~~root this run created objects in (open with `CREAT`, `mkdir`, the
  destination of a `rename`; unlinked paths and rename sources dropped)~~ output namespace
  root, with no list of the objects (manifest version 2). A run that stopped short of its plan
  (`--on-certain-failure stop`) did not write all of it, so it writes none, says so (`namespace root
  DIR: no manifest, the run stopped before its plan's end`), and leaves its mark: a run that reads the
  root is refused, and the next that writes there is given `--clean-namespaces` as after one that died
  (2026-12-30, RC5: the manifest said the namespace was whole, and its reader died of a missing file).
- **Measurement.** Per-op latency histograms by kind (four buckets per octave; mean, p50,
  p99, max), per-phase ops, bytes, and I/O time, barrier count and wait, and per `take` the
  stall (time blocked) and the compute issued before the next take, kept per instance in
  take order and reported in ten step buckets with the busy fraction
  `compute × time-scale / (compute × time-scale + stall)`, the compute actually slept
  against the wall-clock stall (2026-10-14, RC1 review: the unscaled compute against the stall
  overstated it below a scale of 1 and gave `--time-scale 0`, where nothing was slept, nearly
  1), so steady state is selected after the run. `compute_ns` stays unscaled in the report. The fingerprint is
  summed over the ops actually issued; `--expect-fingerprint` (from `dry-run`) makes a
  mismatch an error.
- **Cold start** (`cold.rs`, added 2026-10-01, `DESIGN_REVIEW.md` §3.31). Between the
  startup checks (and rank 0's namespace preparation) and the start gate, every host does
  two things, both outside `elapsed` by construction and both in the report
  (`Report::cold`, one entry per host):
  - with `--drop-caches` (**on by default since 2026-12-04**, `DESIGN_REVIEW.md` §3.100, "Stage
    5's points": a run starts with every client cold, a dataset's and a state's dentries and
    inodes from a datagen on the run's hosts included; `--no-drop-caches` on a host without root,
    a run that started warm, and the refusal says so; the test suites set
    `AEIOU_DROP_CACHES=false`, `runner/.cargo/config.toml` and `builder/tests/conftest.py`):
    `sync`, then `3` into `/proc/sys/vm/drop_caches`. The file is
    opened before the `sync`, so a host without root (or `CAP_SYS_ADMIN`) refuses at once,
    and through the coordinator that stops every host before the gate. The report gives
    the two durations and ~~`Cached`~~ the file cache (`Cached − Shmem` of `/proc/meminfo`
    since 2026-10-01: `Cached` counts tmpfs, which a drop cannot free), the dentry count,
    and the inode count before and after. The flag is part of the configuration the coordinator compares: a run is cold on
    every host or on none. Never inside a run.
  - with `--drop-caches` or `--require-cold` (~~always~~; opt-in since later the same day,
    `DESIGN_REVIEW.md` §3.31: a plain run does not pay the sample's opens), the residency
    sample: for every dataset, at most 256 files at evenly spaced
    file ids (`⌊k·files/256⌋`, the same on every host; chunk `id mod chunks` of a chunked
    file), each mapped and passed to `mincore`: whole up to 256 MiB, 64 evenly spaced
    4 MiB windows beyond. No data is read and no root is needed. The line is
    `256 of 16000 files sampled, 280 of 7959 pages resident (3.5 %)`; `--require-cold`
    refuses when any page is resident, as it already did for input namespaces written on
    the reading host, and `--drop-caches` alone warns (pages that survived the drop). The sample is a floor, not a
    proof: it sees data pages of the sampled files only, and its own opens leave those few
    hundred files' dentries and attributes (on NFSv4 possibly delegations) on the client.
    Since Linux 5.2 `mincore` answers "every page resident" of a file the caller does not own,
    may not write, and has no `CAP_FOWNER` over: such a file is not counted, a line says of how
    many the residency is not known (`untold` in the report), and `--require-cold` refuses with
    that reason (2026-12-29, RC3: it said every page of another user's corpus was cached). No
    other call asks without a side effect: `preadv2` with `RWF_NOWAIT` starts readahead.
    Since 2026-12-30 (RC4) an input namespace and a state are sampled too, by the first 256 files
    their directories list (their names are the plan's, not a formula of an id): files written on
    this machine under another host's name, or read by an earlier run, passed `--require-cold`.
    A row of one has `namespace` true and no count of its files (`of` null).
    And the files a `trace` node reads and did not make, a row a trace (`trace` true), evenly
    spaced in the order of their names (2026-12-30, RC5: a run of a trace alone sampled nothing, so
    `--require-cold` passed on a warm host). `sampled` says whether the look was asked for, so a
    run that reads nothing it did not make is told that, not to give the flag it gave.
  A tmpfs is its own page cache: nothing drops and every page is resident, which the check
  reports truthfully. What a drop cannot reach (`fscache`, the NFSv4 client state) needs a
  remount, which is the launcher's job, not the runner's.
- **Host counters** (`counters.rs`, added 2026-10-01; `open files peak` on the `host:` line since later the same day, §11): what the client did meanwhile, as
  distinct from what the abstract did, printed after the totals and carried in the report
  (`Report::counters`, summed over hosts by the coordinator). A sampler thread reads
  `/proc/self/status` every 10 ms for the peak task count of the process and, at every
  change, counts the `iou-wrk-*` threads in `/proc/self/task` for the io-wq worker peak
  ~~(and the `iou-sqp-*` threads, printed as `sqpoll threads peak` when there are any)~~
  (workers linger idle for seconds, so the peak is not missed). The kernel starts and
  ends those workers on its own schedule and no code of ours runs when it does, so their
  peak can only be sampled. What need not be sampled is not (2026-10-01, user;
  `DESIGN_REVIEW.md` §3.37): the `SQPOLL` threads live exactly as long as their rings,
  so each loop reads its ring's `/proc/self/fdinfo` entry when its work is done and the
  ring still open, where the kernel states the ring's poll thread (`SqThread:`), and the report has the number of
  distinct ones (printed as `sqpoll threads N`; rings that share a thread state the same
  one); and the ops in flight are the loop's own doing, so
  each loop counts them and the `io_uring:` and `libaio:` lines print the largest
  `in-flight peak` any loop reached. (The sampled `SQPOLL` count read zero on a row that
  ended inside one period, which failed `tests/uring_knobs.rs` in CI that day.) `getrusage` before and after
  gives user and system CPU, the peak RSS, and (since later on 2026-10-01, §9) the minor and major page faults; `/proc/self/mountstats` before and after gives
  the mount `--root` is on (longest mount point that is a prefix of the canonical root: its
  device and type on any filesystem, and its options as a `mount opts` line: the `opts:`
  line of `mountstats` on NFS, with `vers`, `rsize`, `acregmin`…, and `lookupcache` and
  `nconnect` when set, the options field of `/proc/self/mounts` elsewhere; and, since
  2026-10-01 (§9), a `mount read_ahead_kb` line: the readahead window of the mount's
  backing device info, `/sys/class/bdi/MAJOR:MINOR/read_ahead_kb` for the device `--root`
  is on, a partition's being its disk's; absent on tmpfs, which has none) and, on NFS, the deltas of the client's byte counters
  and of the per-procedure RPC statistics, printed as counts with the mean round trip, and
  transmissions, timeouts, and errors when they differ from the count. Two caveats on the
  line itself: `mountstats` is per mount, not per process, so every process on the host
  using that mount is in the delta; and the NFS client counts buffered bytes as returned but
  `O_DIRECT` bytes as requested (an aligned 1 MiB read of a 120 KiB file counts 1 MiB).
  Output:

  ```
  host: tasks peak 26  io-wq workers peak 20  cpu user 0.039 s sys 0.509 s  maxrss 15.67 MiB  faults minor 2589 major 0
  mount /mnt/aeiou-nfs (nfs4, localhost:/srv/aeiou-export): server read 191.40 MiB wrote 0 B; buffered read 191.40 MiB wrote 0 B; O_DIRECT requested read 0 B wrote 0 B
  rpcs 3242: READ=1600 (399µs rtt)  OPEN=1222 (385µs rtt)  OPEN_NOATTR=378 (349µs rtt)  GETATTR=15 (67µs rtt)  READDIR=14 (500µs rtt)  ACCESS=8 (0ns rtt)  LOOKUP=5 (200µs rtt)
    (the mount's counters over the run, every process on this host included)
  ```

Observed on the WSL2 ext4 disk (2026-09-30, `runner/aeiou/tests/run.rs` and the smoke runs):
every committed abstract runs to the dry-run fingerprint under `sync` (`dcp_load`
against the namespace a `dcp_save` run left, through its manifest), and
`file_per_sample` also under `sync-direct`; a page-cache read of 1 MiB costs
10 µs, an `O_DIRECT` one 258 µs; `diskann_search` ~~spawns a thread per beam per hop
(923 threads for 924 reads), the cost of forking `parallel` afresh each time, and a per-actor
sub-actor pool is the planned fix~~ spawned a thread per beam per hop (923 threads for 924
reads) until the sub-actor pool (2026-10-01). With it, on the same disk (`nodes=200000
threads=8 queries=3000`, one instance, 507,608 `O_DIRECT` reads of 4 KiB, the same
fingerprint before and after):

| | threads created | elapsed | read mean | cpu user | cpu sys | minor faults | maxrss |
|---|---|---|---|---|---|---|---|
| `sync`, a thread per sub-actor | 507,617 | 41.5 s | 611 µs | 19.5 s | 135 s | 1,017,433 | 7.8 MiB |
| `sync`, pool | 41 | 6.3 s | 197 µs | 13.3 s | 36.2 s | 66,559 | 264 MiB |
| `mmap`, a thread per sub-actor | 507,617 | 38.0 s | 420 µs | 16.4 s | 130 s | 1,019,792 | 21 MiB |
| `mmap`, pool | 41 | 12.0 s | 198 µs | 10.0 s | 48.1 s | 508,669 | 31 MiB |
| `mmap`, pool, one mapping per open | 41 | 2.1 s | 1 µs | 7.4 s | 13.2 s | 7,267 | 6.11 GiB |
| `sync`, the fork and join reduced (§3.38) | 32 | 6.0 s | 197 µs | 7.6 s | 23.8 s | | |
| `mmap`, the same | 32 | 1.55 s | 1 µs | 4.0 s | 9.3 s | | |
| `io_uring`, one loop, for comparison | 1 | 5.6 s | | 1.5 s | 2.4 s | | |

The resident set under `sync` is the buffer rings: a thread that lived for one read only
ever touched the first slice of its ring, and a pool thread walks the whole of it, as
`NAPKIN_MATH.md` §2.2 intends. ~~Under `mmap` every beam sub-actor still maps the index
file for its one read (a sub-actor inherits descriptors, not mappings), which is the
remaining half-million faults and the reason `mmap` is the slower row here; open in
`DESIGN_REVIEW.md` §3.36.~~ Under `mmap` every beam sub-actor mapped the index file for
its one read (507,608 mappings) until the mapping was made to belong to the open file
(user, the same day; §9, `DESIGN_REVIEW.md` §3.36 Revised): the last row has 8 mappings,
one per search thread's open, and a warm read is a touch of a mapped page. Three things
to know when reading that row. It is a hypothetical: DiskANN reads with `O_DIRECT` and
asynchronous I/O, not through a mapping, and the abstract's `DIRECT` flag means nothing to
a mapping. Its resident set is the 781 MiB index counted once per mapping, not memory
the runner holds. And with the read at 1 µs what remains is the runner's own fork and
join: about 130 µs of elapsed time per hop of four sub-actors, and about 15 µs of user and
26 µs of system time per sub-actor (waking the pool thread, the VM snapshot, the file
table), which the `sync` rows carry as well. Cold was not run (it needs the cache drop,
as root). The same runs on the loopback NFS mount are §7.

### Hooks, the run's clock, emits, and content (contract 0.41, 2026-12-14)

Brief item 88, stage A1 (`DESIGN_REVIEW.md` §3.100, "Contract 0.41 proposed" and "Contract
0.41, built"); what IO500's phases need of an abstract, under every POSIX backend.

- **A `hook`** (`hook.rs`) is a `Control::Hook` event. One of `instance` scope is called by
  the instance where it stands. One of `host` or `run` scope the VM yields as a barrier of its
  scope (`host`, `global`; `vm::hook_barrier`), the callout, and the barrier again, so every
  sink runs it between barriers it already has, the `io_uring` loop's included; between them
  each instance counts the host and run hooks it has passed, and the first instance of the
  host to come to its k-th claims it (`hook::claims`), for `run` on the host of instance 0
  alone, which is rank 0 but under `--rank-rotate` (2026-12-30, RC5: on rank 0, which so rotated may
  hold no instance, and the hook was then called by nobody, unsaid). `aeiou run`
  refuses such a hook in a `parallel` or `loader` as it refuses a barrier there
  (`barrier_scopes`). The callout runs on the instance's thread, and under the event
  loops on a thread of its own, whose end wakes the loop: the instance alone waits for it
  (2026-12-30, RC4: it blocked the loop, and its time was in the latency of the ops the loop's
  other instances had in flight and in their computes). A hook's generic meaning is `libc::sync()` for `sync` and
  `cold::drop_caches` for `drop_caches`; `--hook NAME=COMMAND` runs `sh -c COMMAND` in its
  place, with `AEIOU_HOOK`, `AEIOU_HOOK_INSTANCE`, `AEIOU_HOOK_RANK`, and `AEIOU_HOOK_RUN_DIR`
  (with `--results`); a failing command fails the run. Each hook's calls and their time are
  the report's `hooks` and the text's `hook NAME calls=N time=T`. A binding is in the identity
  the hosts compare (`hooks`, each command and its SHA-256; the report and the
  messages have a command's secrets redacted as a capture has a script's, and of one so redacted
  not the SHA-256, against which a short secret could be guessed) only where one is given, so no
  other run's identity moves.
- **A run's wall clock** (`clock::wall_ns`, since 2026-12-16): the wall clock read once in a
  process and advanced from then by the monotonic clock. The run's clock, the gate's times of
  every answer and change, the coordinator's clock offsets between hosts and its barrier
  release times, the start gate, and a namespace manifest's `finished` read it, so a step of a
  host's wall clock during a run (a WSL2 host steps its own back 1 to 2 s every 30 to 45 s)
  reaches none of them. A capture's times (`run::unix_now`) are the wall clock itself, matched
  with strace's stamps and an object store's log; its offsets between hosts, measured at its
  start, agree with that clock unless it was stepped since, which the capture's
  `realtime_minus_monotonic` at its start and end shows.
- **The run's clock** (`clock.rs`): `clock` reads this host's wall clock (above) less the run's start,
  the start gate's time, which `Tcp::ready` gives every host from rank 0 (a single host's own
  start). 0 under `aeiou dry-run` and before the gate. A run of several hosts whose abstract
  has an instant emit or a phase measures every rank's clock against rank 0's before the gate
  (`Server::clocks`, as a run-ordered timeline's gate does), and the merged report carries the
  offsets, `clock_offsets_ns`, and the bound on each, `clock_bounds_ns` (§6). Each host's own report carries its own, which the start gate
  brings it, and its instants and phase marks are on rank 0's clock too (2026-12-29, RC3: they
  were on the host's, and nothing said so).
- **An `emit`** is a `Control::Emit` with its value; the actor's `Stats.emits` keep, by name,
  the count, least, greatest, sum, and for `hist` a histogram (`run::LatHist`). When a host's
  run ends each instant's least and greatest are kept under its rank (`Emitted::seal`); rank
  0, merging, takes each rank's less its offset: `result.emit.NAME` on rank 0's clock and
  `.raw`, the hosts' clocks taken as one. A duration and a sum are not corrected.
- **A phase's marks**: every op recorded in a phase outside a timeline moves the phase's first
  issue (completion less latency) and last completion on the run's clock, sealed by rank as an
  instant is; `result.phase.NAME.start_s`, `.end_s`, and `.wall_s` (IOR's and mdtest's timer:
  the first op of any instance to the last), and `wall=` on the text's phase line.
- **A `content`**: the VM makes an instance's words once (`Vm::content`), for the longest write
  so far, twice as long when a longer comes, and lends them to each write as `Op.content`;
  `run::fill` copies them into the write buffer, and past the last whole word writes each
  byte's index, in place of the positional payload. A copy per write, as the payload's fill is a
  pass per write: a write straight from the words, with no copy, is item 88's A4. A run of an
  abstract whose every namespace that a `write` names declares its content refuses
  `--write-compress` (one that holds directories alone does not count, since 2026-12-29), and so
  does one that writes nothing; from the environment or the config file it is passed over.
- **A content that reads the object's fields** (contract 0.42, 2026-12-15, `IO500_REGISTER.md`
  G13): a namespace whose content's word reads `field` has each of its object handles carry its
  integer fields' values (`HVal::Object`'s `ints`, none for any other namespace); the VM makes the
  words with them bound, and keeps them only for the next write of the same values, so a content
  is made a write where the values change (md-workbench's objects, each of the rank its name
  holds), its time in `result.fill` and outside the op's clock as every buffer's.

## 5. `aeiou datagen`, the payload, and the manifest

- **Payload** (`payload.rs`). Content is cut into 1 MiB blocks; block `b` of unit `u` under
  seed `s` is the prefix of the 1 MiB block seeded `labeled_key(s, "payload", [u, b])`
  (`aeiou-positional/3`, 2026-10-11, `DESIGN_REVIEW.md` §3.70; the wrapper `/4` since 2026-10-15,
  below): an SFC64 stream (`Sfc64`, the
  algorithm of numpy's `SFC64` bit generator, its state `a`, `b`, `c` the first three SplitMix64
  outputs from the block seed, the counter 1, twelve outputs discarded; each output
  little-endian) laid out in 4 KiB pieces, each the next `⌈4096 / C⌉` bytes of the stream and
  then `0x5A` to the end of the piece for ratio `C`, and at `C = 1` the stream as is. Every
  prefix of a few KiB and every compression unit of 4 KiB or more has ratio `C`, and no piece
  is zeros, so zero detection gains nothing and a hole is never payload. ~~A 1 MiB `dgen-data`
  0.3.0 stream with dgen's compression layout, the last `(C−1)/C` of each block zero-filled
  (`/2`)~~: a file below `1/C` MiB then did not compress at all (a 110 KB image at `C = 2`
  measured 1.00), and the generator was an external crate and wheel kept bit-identical. The
  prefix of a block is independent of how it is read out, so a verifier can regenerate any
  piece with numpy alone. Dedupe is the wrapper's, by seed reuse, and **since 2026-10-15
  (`aeiou-positional/4`, `DESIGN_REVIEW.md` §3.77; the payload bytes, and so every dataset
  id, changed)** a unit's bytes lie at their own file offsets: a dataset named by ids uses
  `b` = the file offset ÷ 1 MiB (a chunked file's offset in the logical file cut at
  `chunk`), and a container's framing is written over the unit's bytes rather than pushing
  them along, so the files of a unit share whole 4 KiB blocks but for the blocks holding
  framing at differing offsets. A file of several samples has `u = id div D`; a file of one
  sample has its set among the group of `G = 8·D` ids `id div G`, the group ordered by (size
  draw, id) and cut into sets of `D` (`payload::Units`; the draws are the ids' own, past the
  count too, so a set is a function of the id alone), so a set's files are of near sizes and
  its unique bytes near `1/D` of them. Measured at 4 KiB blocks, `--dedupe 2`: TFRecord and
  Parquet shards (`samples_per_file` 256) 1.86, `hdf5_map` 2.0, `file_per_sample` 1.85;
  `--dedupe 3` over 60 `lmcache_shared_fs` prompts 2.68 (`/3`: 1.07, 1.07, 2.0, 1.58, 2.33).
  What stays unique is inherent: a block holding framing, and a set's largest file's tail
  (the more sizes vary, the more; a dataset's last, partial group, whose sets miss ids past
  the count, is the worst case, and why `G` is `8·D` and not more). ~~`aeiou-positional/2`,
  2026-10-04, unchanged in `/3`: `u = id div D` and `b` the block of the logical offset, a
  container's samples back to back from offset 0~~: the framing moved the shared bytes off
  the 4 KiB grid after the first sample (TFRecord at `--dedupe 2`: 1.07), and two files of
  a unit kept the larger's tail. An `array`
  dataset (one file) uses `u = 0` and `b div D`, so D 1 MiB blocks in a row are alike, and it has a
  ratio near D only where its records fill their slots: a gap, never written, falls at other
  places in each of them. Measured at 4 KiB blocks written, `--dedupe 2` and 4 (2026-12-30, RC4):
  full slots 2.0 and 4.0, slots of 256 KiB with lognormal records (`faiss_ivf_ondisk`'s shape) 1.5
  and 2.4, of 5000 bytes holding 4500 1.0 and 1.0, of 2 MiB holding 1 MiB 1.0 and 2.0 (every other
  block is a gap); datagen says so (`the ratio is below`); a namespace object written by `run` uses
  `s = labeled_key(namespace seed, "object", [xxh3(path)])`, `u = 0`; a dataset's inventory
  (contract 0.9) is seeded `labeled_key(s, "inventory", [b div D])`, a label of its own, so its
  bytes at an offset depend on neither the count nor any id. ~~`aeiou-positional/1`
  used `u = id mod ceil(files / D)` and `b mod ceil(blocks / D)`~~: the groups then depended
  on the count, so a prefix of the ids had a lower ratio than `D` and a dataset could not be
  grown in place; the `div` form makes resume, growth, and a run over a prefix the same
  arithmetic (`DESIGN_REVIEW.md` §3.62). With `D = 1` the two are identical.
- **Manifest** (`schema/README.md` §6). `dataset` is the abstract's `datasets` entry with
  every `{"param": x}` replaced by the value in effect (`gpus` included) and `doc` removed,
  in canonical key order; `payload` is the block above (generator, version, wrapper, block
  size, dedupe, compress); `manifest_version` is ~~1~~ 2 (2026-10-12); `provenance` records the abstract's name
  and hash, all parameter values, the datagen version, host, start and end times, and the
  files and bytes written. The id is the SHA-256 of the canonical normative part. `state`
  and `progress` are not part of it (below). `run`
  compares `dataset` field by field against what it resolves and prints the id; the payload
  block is recorded and printed, not derivable from the abstract, so a published id is what
  pins it (`--expect-dataset-id`).
- **`O_DIRECT`, always (2026-10-04).** Datagen never reads what it writes, the client's page
  cache is what a benchmark must not have warm (the SUT is an appliance in the common case,
  so the corpus goes through the mount, and the clients then drop caches), and a page cache
  near full makes every eviction dearer, clean pages included. So every file is opened
  `O_DIRECT` and written in 1 MiB blocks from 4 KiB-aligned buffers; a tail that is not a
  multiple of 4 KiB is written as is where the filesystem allows (NFS does) and otherwise,
  learned once per dataset root from `EINVAL` (2026-10-15: an `--endpoint` may be another
  file system than `--root`; once per datagen until then), padded and the file truncated to length (the truncate zeroes
  the end of the last block through the page cache, and some kernels keep that folio: on
  Linux 6.17 with ext4 the last page or two of a few files in a hundred stay resident, so a
  padded root is made fully cold by `--drop-caches`, and `--require-cold` says when it is
  not). A root that refuses `O_DIRECT` at open (tmpfs before Linux 6.6) falls back to the page cache, said once for that root, and
  the manifest records `direct` (and each host's part `direct` and `pad_tails`) for its own root. Each direct write completes before the next, so a crash
  leaves a strict prefix of every file: a file of the right size is a whole file, which is
  ~~what a `--resume` (planned, `DESIGN_REVIEW.md` §3.62) will test, size alone; allocated
  block counts are not evidence on storage that dedupes or compresses.~~ (decided otherwise
  2026-10-11, §3.70: a resume rewrites whole everything after the last recorded point and
  tests no sizes; below). Every rank `syncfs`es its root before reporting. An `array` file
  (2026-10-14, RC1) is sized to its length at creation and only each slot's content
  `[c·slot, c·slot + size(c))` is written, the 4 KiB blocks it touches (zeros where not
  content), so each slot's tail is a hole (`DESIGN_REVIEW.md` §3.72) and the bytes written
  and recorded are the contents the projection counts (§3.74); each content is the bytes of
  its file offset, as before, so the dataset id is unchanged.
- **The manifest from the start, and progress (2026-10-12, `DESIGN_REVIEW.md` §3.70).**
  On several hosts a dataset's root must be one place to them all (since 2026-12-30, RC5): before the
  gate rank 0 leaves a probe, `.aeiou-state-probe-ID`, in the root or the nearest directory above
  that exists, and a host that does not see it has every host refuse, nothing written; in an object
  store a host that finds no manifest of rank 0's after the gate fails the datagen.
  Rank 0 writes each manifest before the start gate (after its root's emptiness check and
  the containers' headers): `state: writing`, the normative part, the provenance known so
  far, and `progress.unfinished` every id; the other ranks' emptiness check ignores the
  manifest's name, and if the gate does not open rank 0 removes the manifests again. While
  the writers run, a thread on every rank wakes every `--progress-secs` (layered, default
  30): it notes what is finished (`Plan::unfinished`: writers claim runs in id order under
  one lock and advance a cursor after each file, so what is left is the rest of each
  writer's run plus every run not yet claimed, a few ranges per writer), `syncfs`es, and
  sends rank 0 the note (`Progress`, the coordinator keeping each rank's latest); rank 0
  merges every rank's latest note (a rank not heard from yet counts as having written
  nothing), rewrites each manifest once with `progress` (`unfinished` id ranges,
  `files_written`, `bytes_written`, `updated`), and prints one line (files, bytes, rate,
  time left). Each rank sends a last note before `Done`, rank 0's window runs until every
  part is in, and the last write is `state: complete` with no `progress`. Once every part is
  in, rank 0 prints a last line whatever the window, every file counted and the line ending
  `, done`, so a datagen shorter than one window still shows its rate (2026-11-13). Since a note is
  taken before the flush it reports, an id outside `unfinished` is a whole file on stable
  storage; a datagen killed at any point leaves a manifest that is true
  (`tests/coord.rs`, on one host and two). A write the storage loses after the system took it
  is told at a flush, once, and not which: any window's flush that fails ends the datagen as
  failed, as the last flush does, and that rank's last note counts nothing it wrote, so a
  resume writes every file of it again (2026-12-30, RC4 review: a window's failed flush was a
  line of the progress and the corpus `complete`; the last one's left nothing unfinished).
  Each root is flushed through a descriptor opened before the first write, which is told of
  every loss since; a kernel before 5.8 has `syncfs` report none. A file counts once its `close`
  has answered: NFS and FUSE tell a full or failed storage there, and it was not read. `run` refuses any state but `complete`, naming
  how many files are not written. ~~Resume itself is not built yet.~~ Resume below.
- **Resume (2026-10-12, `DESIGN_REVIEW.md` §3.70).** `aeiou datagen --resume ROOT` (a dataset
  root, or `s3://BUCKET[/PREFIX]`) finishes a corpus left `writing`, from its manifest alone:
  `datagen::resume_abstract` wraps the manifest's resolved dataset, under the name and
  abstract the provenance records (`provenance.dataset`, added the same day), in an abstract
  with one actor that does nothing, places it at ROOT with an endpoint, and loads it like any
  other, so its resolved definition, and the dataset id, are the manifest's. The payload
  (`--dedupe`, `--compress`) is the manifest's; an abstract, `--root`, `--endpoint`, a
  parameter, `--replicas`, `--dedupe`, `--compress`, or `--dataset` beside it is a usage error. It
  refuses, before the gate, a manifest whose payload or format block differs from what this
  binary writes, and (rank 0) HDF5 headers from `aeiou-header` whose SHA-256s differ from the
  provenance's. The work is `progress.unfinished`, ~~split over this datagen's ranks as the
  contiguous split of the ranges' concatenation (`work_slice`; a first datagen's work is
  `[0, files)`, so its split is `file_slice`'s), cut into runs at multiples of the run size
  (`cut_runs`)~~ cut into runs and claimed from rank 0's queue (since 2026-10-12, below), so
  any host count resumes any corpus. Every unfinished id is written again,
  whole, opened `O_TRUNC`; an object dataset lists its prefix once and skips the keys there
  (an upload that did not complete leaves no object), counting each ~~as written~~ toward
  the dataset's totals, as a directory's resume counts the file it writes again, and not
  toward the resume's own record, which is what it sent (the keys found are its
  `files_found`/`bytes_found`, and its summary's `N already there`) (2026-10-14, RC1
  review: they went uncounted, so the totals missed every object the last window had not
  recorded; then counted as written, so a resume's record and summary claimed them;
  `tests/object.rs`). The emptiness check is skipped, the
  manifest there is kept (and never removed when the gate does not open), the windows run as
  for a first datagen with the earlier counts added, and the last write is `complete`, with
  `provenance.resumes` gaining this datagen's ranks, hosts, counts, and times, and
  `files_written`/`bytes_written` the totals (what the last recorded window counted, then
  this datagen's, then the keys it found). On several hosts ~~the coordinator's identity is the dataset id and the
  unfinished ranges with their time, so every rank finishes the same record~~ rank 0 alone
  reads the manifest (2026-10-13, below: the identity is the operation, its count, and ROOT,
  and every rank runs the manifest rank 0 sends). A `complete`
  manifest has nothing to write (exit 0). Not built: aborting multipart uploads a crash left
  in a bucket (object_store has no call that lists them). Tests: `tests/coord.rs` kills a
  datagen on one host and on two, stretches an unfinished file past its size, resumes on
  the other host count, and checks the id, the totals, `run`'s acceptance, and the
  rewritten files' bytes; the builder's tests resume every container format (HDF5's headers
  made again and compared) and a bucket (only the missing objects sent), and refuse another
  writer's corpus.
- **Grow and shrink (2026-10-12, `DESIGN_REVIEW.md` §3.70).** `aeiou datagen --grow N ROOT`
  and `--shrink N ROOT` change the `count` of the complete dataset at ROOT, N larger
  for a grow, smaller and above 0 for a shrink (each refuses the other's direction; a
  manifest not `complete` is told to `--resume` first). `datagen::resize_manifest` takes the
  manifest, puts N in its resolved dataset's `count`, sets `growing` or `shrinking`, records
  `progress.from` (the old count) and a `provenance.resizes` entry (`op`, `from`, `from_id`,
  `to`, `started`); the abstract is made from it as a resume's is, so the dataset id is the new
  count's. The old corpus's names and sizes come from the same `DsMeta` with the old count
  (`DsMeta::with_count`): everything of an id but which samples a short last file holds is a
  function of the id. The work is `[w0, files(N))` with `w0 = min(old, N) / samples_per_file`,
  the first file whose bytes change (the old last file when it was short, which a grow fills
  and a shrink cuts), split and cut as a resume's; ~~before it, every rank removes its
  `work_slice` of `[w0, files(old))`'s old names that the new count does not have
  (`remove_old`: the files past N, a chunked file's extra chunks; `rmdir` of every directory
  left empty, up to the dataset root; `delete_all` in batches of 1,000 keys for objects),
  `ENOENT` no error.~~ (since 2026-10-12, below: the work is `[w0, max(files(N), files(old)))`,
  a shrink's from the top down, and each id's old names the new count lacks are removed as
  the id is reached.) Rank 0 writes the new manifest before the gate, with `progress` holding
  the work, `from`, and the counts the corpus keeps (its totals less the old ids from `w0`),
  and puts the original back if the gate does not open. HDF5 headers are made for N; those
  both counts have must agree with the provenance's, and the new count's replace them. At the
  end `complete`, the `resizes` entry completed with ranks, hosts, counts, times, and
  `direct`. A resume of a `growing` or `shrinking` manifest removes again (what is gone is no
  error), writes the unfinished ids, and does not trust an object for the old short last file.
  On several hosts ~~the coordinator's identity is the old id and the new~~ rank 0 alone
  reads the manifest (2026-10-13, below). Tests:
  `tests/coord.rs` grows 3,000 files to 5,000 and shrinks them to 2,100 on one host and two
  against fresh datagens of those counts (files, emptied directories, id, totals, `run`),
  kills a grow and finishes it with `--resume` on two hosts, and the refusals; the builder's
  tests grow and shrink every container format across short last files (HDF5 headers
  included) and a bucket, each to the bytes of a fresh datagen.
- **Claims, settle, and Ctrl-C (2026-10-12, `DESIGN_REVIEW.md` §3.70).** *Claims.* Every
  datagen (first, resume, grow, shrink, settle) hands the ids of a dataset (every layout but `array`) out in
  runs from one queue on rank 0 (`Queue`), in the work's order: `runs_of` cuts the work at
  the pattern's directories (`{id div N}`; every `FLAT_RUN` = 1,000 ids of a flat pattern),
  and each piece into equal parts when there are fewer pieces than writers on every host
  (rank 0's `--writers` times `--ranks`); a shrink's runs are listed from the top down. Rank
  0's writers take runs from the queue directly; another rank's writers send `Claim` and
  rank 0's granter thread answers each with `Grant` (§6), each writer keeping one claim
  ahead. A writer does its run in order (from the top down in a shrink), per id removing the
  names under `reach` (the largest of the count, `progress.from`, and a settle's asked
  count) that the count lacks, with `rmdir` of directories left empty and objects batched
  per run (`DELETE_BATCH` keys a request; the run counts as done when its batch is sent),
  then writing the file when the count has it. A rank's note is its writers' unfinished
  remainders, the runs granted it that no writer has taken, and `seen`, the runs it has
  received (counted by the coordinator's one reader thread, or under the claims lock on rank
  0); rank 0 merges the notes with the runs not handed out and those granted a rank after
  its `seen`. `progress.claimed` is the boundary of the runs handed out (kept monotone across
  resumes; absent when a resumed manifest never recorded one), and `progress.claimed_to` the
  mark: rank 0 writes the manifest with a new mark, `MARK_BANDS` (4) bands of runs ahead,
  before handing out a run past the old one, so a datagen that dies leaves nothing past the
  mark. A stopped corpus is whole directories below the boundary, a band of partial runs no
  wider than a run per writer on every host plus one claimed ahead per writer on the other
  hosts, and nothing past the mark. ~~Rank 0 waits for every host's `Hello` before writing a
  grow's, shrink's, or settle's manifest, so no rank reads the new one in place of the one it
  replaces (a race the grow had).~~ (Superseded 2026-10-13: no rank but 0 reads a manifest,
  next item.) *Settle.* `aeiou datagen --settle ROOT`
  (`datagen::settle_manifest`): the count `S` is the boundary times `samples_per_file`,
  capped at the count asked and at least the count a grow or shrink began from (a shrink:
  `max(N, min(from, claimed·spf))`); refused at 0, for an array dataset, and when no boundary
  is recorded. What is left (`T`) is the unfinished ids on the claimed side of the boundary
  and the band between it and the mark; the manifest is rewritten first with `S`,
  `unfinished = T`, `progress.settle` `{asked, count}`, and the counts the corpus keeps (a
  shrink settled above its count adds the old files it keeps; a grow settled at its old count,
  the old short last file), and finished by the resume path: ids of `T` below `files(S)` are
  written again, the names past `S` removed. A manifest that holds `progress.settle` is
  finished as it is by `--settle` or `--resume`. The end: `provenance.settles` gains the state
  settled, the counts asked and kept, ranks, hosts, counts, times, and a `resizes` entry not
  finished is marked `settled`. *Live check.* `--resume` and `--settle` refuse a manifest
  updated (`progress.updated`, seconds to the millisecond) less than two windows
  (`progress.progress_secs`, 30 when absent) ago, unless it holds `progress.stopped`. Since
  2026-12-30 (RC4) a resume rewrites the manifest before the gate, as a grow, shrink, or settle
  does (put back when the gate does not open), so `stopped` is gone and `updated` is now from its
  start and not from its first window's end; and each of them reads the manifest again just before
  it does, and is refused when it is not the one it planned from. *Two datagens at one
  root:* rank 0 holds each dataset's root from before its manifest is touched to its end, by the claim
  `.aeiou-claim` ("Claims" below; an object store too, by a conditional `PUT`), so of two one is
  refused, whatever each is doing there (2026-12-30, RC5: the claim was an empty first manifest made
  with `O_EXCL`, which a datagen killed at that point left behind and no command went on from, and
  an object store was not guarded). A claim of a host this one cannot see is taken over where the
  live check says that its datagen is dead; one that died before its first manifest needs the command
  the refusal gives. A datagen whose claim was taken over by hand while it lived fails at its next window.
  *Failures.* A writer that panics, or a thread the host's limit of tasks does not let start
  (`ulimit -u`, a cgroup's `pids.max`), fails the datagen on every host as any error does
  (2026-12-30, RC4: it waited for ever for its own watch). The error names the command that goes on,
  `--resume`, and `--settle` only where that has something to keep: not for an `array`, one file, nor where
  no run of ids was handed out. Each writes the manifest first, so on a full file system both need
  room, and the error says so (2026-12-30, RC5: it named commands that were then refused).
  *Ctrl-C.* With `DatagenOpts::sigint` (the command line's) a `sigaction` handler
  (`run::catch_stop_signals`) notes the first `SIGINT` or, since 2026-10-15 (RC1 review,
  R47: Slurm, systemd, docker, and `timeout` send it), `SIGTERM`; a watch thread sends `Halt` to the coordinator, which sends it to every rank (on
  one host it stops the writers itself), and stops this host's writers when a `Halt` or a
  failure comes in. Writers claim nothing more and leave the file in hand (checked between
  blocks; an object upload in progress is finished); each rank flushes, sends its last note
  and `Done`, which says it stopped, so rank 0 never takes that part for a whole one (RC3);
  rank 0 gathers every rank (one whose connection drops counts as stopped),
  writes the manifests once more with `progress.stopped`, prints that every rank stopped, and
  every rank exits 130 (`datagen::Stopped`; 143 the rank a `SIGTERM` reached), one that had
  done its share and waited for the others too, on which a signal stops every host as on any
  (2026-12-29, RC3: it did nothing there, and one elsewhere ended that rank with 1). The second
  signal calls `_exit` with the first's status. The
  manifest written on a failure's way out holds `stopped` too. Writers stopped by another
  host's failure (the coordinator's `Stop`) are a failure, not a Ctrl-C: the rank reports
  the failing rank and its error and exits 1 (2026-10-14). Tests: `tests/coord.rs` kills
  a datagen on two hosts and a grow on one and settles each at a directory boundary, to the
  names, sizes, bytes, and totals of that count (`run` accepts it), the live check refusing
  first; kills a shrink and settles it without removing past the run in hand; Ctrl-C on rank
  1 of two and on a lone rank 0, each host exiting 130, and `SIGTERM` on rank 1 of two (143
  there), the manifest true, settled with no wait; rank 2 of three failing mid-write, every rank exiting 1 with its reason; the killed
  datagen's manifest keeps the band below the boundary and nothing past the mark. The
  builder's tests settle an interrupted grow of every container format to a fresh datagen's
  bytes (HDF5 headers included) and an interrupted shrink of a bucket.
- **Rank 0 alone reads the manifest at ROOT (2026-10-13, `DESIGN_REVIEW.md` §3.70).** For
  `--resume`, `--grow`, `--shrink`, and `--settle` on several hosts, rank 0 starts the
  coordinator with every `Welcome` held (`Server::start_held`), reads the manifest, and
  decides everything that depends on it: the state, the live check, the old count and the
  direction, the settled count, the new manifest. `Welcome` then carries the manifest to run
  and the one it replaces to every rank (`Server::welcome`), which runs it as given and never
  reads one at ROOT. When rank 0 goes no further (a refusal, a `complete` corpus) it does not
  connect: `Server::last_word` gives every host the refusal or the line with `Welcome`, waits
  until each has it, and a host leaving after it is no failure; every rank then prints the
  same line or fails with rank 0's reason. The identity a rank sends is the operation, its
  count, and ROOT as given, so every host must name the corpus the same way (one mount path,
  or one bucket URI). Rank 0 is the only host that reads or writes a dataset manifest in a
  datagen; the other ranks' emptiness checks skip it. A client whose send fails because rank
  0 went away reports the reason rank 0 sent, not the broken pipe (`ClientState::tell`).
  Tests: `tests/coord.rs` `only_rank_0_reads_the_manifest_at_the_root` (rank 0's refusal and a
  complete corpus reach both hosts; a host naming another ROOT is refused).
- **Subset runs (2026-10-13, `DESIGN_REVIEW.md` §3.70 item 6, §3.72).** `aeiou run
  --subset` runs a dataset whose count in effect (from `--param`, as always) is below its
  corpus's as the corpus's first ids. Before the model is built, `run::subsets` reads each
  dataset's manifest and, for every dataset asked smaller, rounds the count up to a whole
  unit: `D·k` ids under `{id div D}` (`k` the samples per file, 1 but for `compound`), `k`
  under `{id}` as the directory, and `k` for a flat pattern (no directory field). The
  rounded count replaces the parameter (`params:` prints it), so the model, the op stream,
  and the fingerprint are those of a fresh corpus of that count, whose bytes the corpus's
  first ids are (the payload's groups are `div`, §5 *Payload*; an HDF5 file's header
  depends on its own row count alone). `check_datasets` then compares the definition at
  the corpus's count, and the dataset id printed and reported is the corpus's. The options
  block's `subset` line shows each count asked, run, and the corpus's; the dataset line
  is followed by the age bias (`run::SUBSET_AGE`: the lowest ids are the oldest data, which
  a tiering system may hold in its coldest tier). Refused, each naming the dataset: a count
  above the corpus's (pointing at `datagen --grow`); one that rounds past it (naming the
  largest whole subset, `⌊C / unit⌋·unit`); an `indexed` dataset (every `array`); a count
  that is not a bare `{"param": x}`; a definition that differs in more than the count; two
  datasets sharing the count parameter; a flat dataset (no directory field, or a constant
  directory) whose directory the abstract lists through a `dir` handle, since the listing
  would return the whole corpus (read from the abstract, whatever its parameters, so a walk
  switched off by a parameter is refused too). A `dir` handle names one of a dataset's
  directories and none names its root, so under `div` every listing a subset makes is of a
  whole directory and nothing differs from the fresh corpus. `--subset` when no dataset is
  run smaller than its corpus (a count that rounds up to the whole corpus included) is a
  usage error (exit 2); a smaller count without `--subset` is refused as a manifest
  mismatch that says `--subset` would run it. The flag is the command line's alone (§14).
  *An inventory under a subset (2026-10-13, `DESIGN_REVIEW.md` §3.73 item 5):* the model's
  inventory size is `run × entry`, a fresh corpus's, while the file at the root is the
  corpus's, whose first `run × entry` bytes are that list (fixed-width entries in id order).
  Every read of it is the fresh corpus's op (offset, length asked, and expected count, so the
  fingerprint), and `Op::issue_len` is what a backend issues: the expected count, not the
  length asked (`Op::capped`, set by `Model::cap_inventory` for each dataset run smaller). The
  tail is a short read, and the read that finds the end on a file that size is issued with
  length 0, so no byte past the subset's list is asked for and the op count is unchanged
  (a 0-length object read sends no request where a fresh corpus's `GET` would get 416). The
  cap is in every backend's read (`run.rs`, `uring.rs`, `aio.rs`, `object.rs`); an `O_DIRECT`
  read's unaligned tail is rounded out as any is, so it may cover up to one alignment unit past
  the end, and a buffered client's readahead may fetch past it, which is the client's.
- **Inventory (contract 0.9, 2026-10-13, `DESIGN_REVIEW.md` §3.73).** A dataset that declares
  `inventory {name, entry}` gets the file `name` in its root, `count × entry` bytes of payload
  (above), written by rank 0 once every rank has reported and before the manifest says
  `complete`, by every datagen that ends complete (first, resume, grow, shrink, settle), at the
  count the corpus ends at. A file written directly keeps its whole 1 MiB blocks (a strict
  prefix, as every datagen file) and the rest is written, so a grow extends it and a shrink
  truncates it; through the page cache it is written whole; an object is one upload. Its bytes
  are not in `files_written` or `bytes_written`. The definition holds it, so the dataset id
  does. The Python `aeiou-datagen` refuses a dataset with one.
- **Counting a file once (fixed 2026-10-12).** A writer counted a file before advancing its
  cursor, and a window read the cursor before the counts, so a file finished in between
  was recorded both as unfinished and as counted, and a resume counted it twice
  (`files_written` one high; seen once under a loaded test run). Now each writer adds a
  file's counts and advances its cursor under its own lock, and the window holds every
  writer's lock while it reads them; an array file counts once whole.
- **Several hosts (2026-10-04).** `aeiou datagen … --ranks R --rank r --coordinator
  HOST:PORT` on each of R hosts (`aeiou-launch` starts them, §6). ~~Rank `r` writes the files
  of every dataset whose ids fall in its slice of `[0, files)`, the same contiguous
  split as `run`'s GPU ranges (`run::gpu_range`), so a host's files sit in its own
  directories under a `{id div N}` pattern;~~ Every rank claims runs of every `files`
  dataset's ids from rank 0 (since 2026-10-12, above); each `array` dataset is written whole by one
  rank, the `i`-th array dataset by rank `i mod R`, because several NFS clients writing one
  file serialize on the server's inode, so the split buys nothing, and an array is
  bounded by one host's stream. *Space (2026-10-13, `DESIGN_REVIEW.md` §3.74 item 4):*
  ~~first~~ (since 2026-10-14) after the refusals the abstract, parameters, and endpoints
  decide alone (a format writer other than a resumed corpus's, an `array` in an object
  store), so a datagen refused anyway is never told to free space first, rank 0 sums the
  bytes still to write (`datagen::check_space`: each dataset's
  projection, `project.rs`, exact and unrounded, less the `bytes_written` a resumed manifest's
  progress or a resized one's provenance records, and, of a resumed one that would not fit else, less what
  the files of its unfinished ids up to the mark already take on disk, which are written over in place (2026-12-30,
  RC5: a corpus that fitted was refused)) per file system of the directory roots
  (by `st_dev` of the root or its nearest existing ancestor) and refuses when a sum exceeds
  `f_bavail × f_frsize`; it prints a `space:` line per file system, warns above 90%
  (`SPACE_WARN`), and for an object root, which has no free space to ask, says it is not
  checked. A state root's need (RC2 review, 2026-12-29) is its files' bytes at time zero less
  what its manifest says it holds (of an unfinished one, its files' sizes), a shared root's summed
  by rank 0 over the hosts, a private one's checked by its host, in the same sums; the state is
  planned, its tables walked, before any dataset is written, so every refusal a host can make
  comes first. Beside a state (the same day) a dataset whose root holds a `complete` manifest of
  the id this datagen would write is kept, so a state is reset without its datasets being
  written again; any other content is refused as ever. Metadata and what a system saves by deduplicating or compressing are not counted,
  hence `--ignore-space`. Every rank checks the roots are empty before the start gate
  (so no rank sees another's files), writes after it, `syncfs`es, and sends its counts
  (`Done`); rank 0 writes the manifests ~~once every rank has reported~~ (since 2026-10-12
  from the start, and `complete` once every rank has reported, above) (`Server::gathered`),
  so a `complete` manifest means the whole corpus is there, and the provenance records `ranks`, every
  rank's host and counts (`hosts`), and the totals. The coordinator's identity check covers
  the abstract's hash, `--replicas`, the parameters, `--dedupe`, `--compress`, and the
  `--dataset` list, so one host with a different ratio cannot poison the corpus. Within a
  rank, ids go to its writers (`--writers`, a thread each) in runs aligned to the pattern's
  directories (a run is a directory under `{id div N}`, ~~shrunk so every writer has several~~
  cut only when there are fewer than writers on every host): Linux takes the parent directory's
  lock exclusively for every create, and on NFS the `OPEN` round trip runs under it, so
  threads creating in one directory serialize at one create per round trip, and a flat
  pattern is bounded that way on the server whatever the host count. An array file is cut
  into 64 MiB pieces for the owner's writers. Datagen is a tool, not a benchmark: there is no
  aggregate rate, only each rank's counts and the totals.
- **The state at time zero (2026-12-04, contract 0.38, brief item 59; `DESIGN_REVIEW.md` §3.100,
  "Stage 5's points" and "Stage 5, built"; `state.rs`).** A namespace declared `state` is made by
  `aeiou datagen` and changed in place by the run. Its content at time zero is what the abstract's
  ops planned before zero (a window's history, §2) leave in it, as a run of the whole history on
  ideal storage would have left it. *The table.* Datagen walks the plan of the actor instances
  this host runs (`run::gpu_range`, the run's own split) with a sink whose `history` applies each
  op to a table of the files alive at zero (**since 2026-12-29** the histories of all instances
  merged by planned time: of a name several instances use, the last op of any of them that made or
  removed it, of two at one instant the one that made it; the hosts of a shared root settle such
  names between them, by hash, before the gate, and a name an instance's own history leaves and
  another's removes is in the manifest's `gone`, which `aeiou run` takes from the changes its gate
  counts as made before the run): an `open` with `O_CREAT` adds one (size 0, its seed the
  op's), `O_TRUNC`, a `truncate`, or an `ftruncate` sets its size, a `write` or a `fallocate` of
  mode 0 extends it, each the file's mtime, a `read` its atime, an `unlink` removes it, a `rename`
  moves it, a `mkdir`/`rmdir` a directory, and each change of a name its directory's mtime. A
  per-file table, the decided exception to "never materialize per-file data structures": bounded
  by the files alive at zero, about 100 bytes a file, divided among the hosts. *The writes.* Each
  file whole, `O_DIRECT` as a dataset's (`datagen::WholeWriter`), its content what a run writes
  there (`payload::object_seed(seed, path)`, `--compress` the content's, compared with the run's
  `--write-compress`), oldest first on `--writers` threads, and right after it one `utimensat`, its
  atime and mtime the fill's start plus its planned times (up to H in the past), so a system that
  tiers by age sees the right age from the file's first moment; then each directory's times,
  deepest first. A file the history wrote sparsely is written whole (a stated limit; KV chunks are
  written whole). *One rule for a fill, a reset, and a difference:* the target is this plan's
  table T; what a root holds is believed to be C, the table of the plan its manifest names (empty
  for an empty root, rebuilt from the manifest's parameters, seed, and replicas, the abstract the
  same by hash), except the paths R the run that left it dirty named. A path in R is made T's,
  written or unlinked; any other is written when T has it and C does not or has it at another size
  or seed, or was made at another `--compress` (since 2026-12-29: until then a state moved to another
  ratio kept its bytes under a manifest of the new one, which no later command can tell; empty a root
  so moved, or move it to a third ratio and back), unlinked when C has it and T does not, and given T's times only when both hold it alike.
  R is the run's own walk from its order log (`run's directory/order`, the walk `dry-run --order`
  makes, a log that ends early ending it; since 2026-12-29 a
  log that is missing for an instance whose walk has an op to feed (one that issued none leaves
  none), empty, or cut, or that ends early ~~in a run one of whose hosts left no
  report~~ without its `stopped` line (2026-12-30, RC4: a stopped run's log was taken for all it did,
  and the files other lanes changed past the op in flight stayed so under a `complete` manifest), a
  killed one's, gives the names it can, with a warning, and the plan's as without a log), the paths a
  stopped run's log ends with, every path the plan of that run names (the manifest's, which need not be the target's;
  2026-12-29) for an abstract with no timeline of run order, and without the log every path the plan names and every canonical path,
  a directory that run made removed once its files are (2026-12-29; never one where a file is
  believed to be, which is refused), with a warning that a path only that run named stays, read by nothing, and makes a later run's
  gate after it find an answer no order explains (an invalid run, never a wrong one). No tree
  walk, ever (§3.94 item 2). *The manifest* `.aeiou-state.json` at each root (`aeiou_state: 2`; ~~1~~ until 2026-12-29):
  `status`, `plan` (the abstract's hash and name, the resolved parameters, the seed, the
  replicas, the content's compression), `fill` (`id`, drawn once a datagen; `start` and `end`,
  Unix seconds), `ranks`, `rank_rotate`, `hosts` (each rank's hostname and `/etc/machine-id`),
  `files`, `bytes`, `fingerprint` (an order-independent sum over path, size, and seed), and
  `done` (written, unlinked, given times). **Since 2026-12-29** (RC2 review) `status` is
  `writing` from before the first change at the root, flushed to stable storage, until the end:
  `held` then lists the states whose files may be there beside this plan's (each its `plan` and
  the `ranks`, `rank_rotate`, `rank`, and `shared` it was made with; the first the one the last
  run started from), `aeiou run` refuses the root, and the next datagen, of any plan, believes no
  file of `plan` or `held`: a datagen killed, a first fill included, is finished by running it
  again. A complete manifest's `reset` is the marker its datagen dealt with, void to both tools
  from then on. The order every step is taken in, and what a kill at each leaves, is at the head
  of `state.rs`. On a root several hosts share (the same day) a path is unlinked only when it
  is in no host's table, and one any host's run named is dirty for the host whose it is: before
  anything changes the hosts tell each other, by hash, the names each would unlink (its old
  table's and its run's, less its own table's), at most 2^20 names, about 16 MiB, a round, and
  every unlink is done on every host before the first write. Ctrl-C or `SIGTERM`
  stops a state's making at the files in hand, its manifest left `writing`, and the same command
  finishes it. *The marker* `.aeiou-state.dirty`, written by `aeiou
  run` at its gate before the first op (rank 0), names the run's directory, which holds its order
  log: a user keeps that directory until the state is reset (`QUICKSTART.md`). *The run's check*
  (`state::check`): a root with a complete manifest of this plan and no marker; one empty when the
  plan has no history (`vm::window_history` is 0), so a run at H = 0 needs no datagen
  (it writes there, before the marker, the manifest datagen would have, `state::mark`: a later
  datagen resets it as any other; of several hosts one that finds rank 0's manifest there shares the
  root, and one that does not has its own; 2026-12-30, RC4 review); refused, each
  with what to do: an empty root of a plan with a history, entries and no manifest, a marker, an
  unfinished datagen, another plan (what differs listed), two fill ids. The run prints each root's
  fill, how long it took, and how long before the run it ended, and its report's `state` rows give
  the root, the fill, and `gap_s`: the time between the fill and the run is the submitter's, and a
  system's background work on the state in it (dedupe, tiering by age) its own (`WGRulesToDo.md`
  42); a snapshot restored in place of a reset cannot be seen. `aeiou dry-run` of a plan with a
  history prints each root's files and bytes at time zero, a walk of its own (`state walk took`).
  **Several hosts (2026-12-04, built the same day).** `aeiou datagen --ranks R` makes a state
  inside its own run of the datasets (`DatagenOpts::state`, `datagen::StateWork`): rank 0 draws
  the fill (`state::new_fill`: its id, its start, and a probe's name), leaves the probe
  `.aeiou-state-probe-ID` at each state root it sees before the gate (`place_probes`), and gives
  the fill to every host with the gate (the headers' share, under `.state`). Each host makes its
  share after its datasets (`host_part`: the instances it runs, `run::gpu_range` as the run splits
  them), and a root where it does not find rank 0's probe is its own: it writes that root's
  manifest (`shared: false`, its `rank`, its host) and clears its marker. Its part (each root, the
  probe seen or not, files, bytes, fingerprint, what it did) goes to rank 0 in its one `Done`, so
  nothing races the datasets' parts. Rank 0 (`finish`) writes each root every other host saw one
  manifest of every host's files and every host (`shared: true`), its own roots one manifest of
  its own, and refuses a root some hosts see and others do not; the probes go. *The run* checks
  the state on every host before it connects (`state::check`, a static for the marking), so each
  host's fills (`state::fills`) go in the run's identity, which the coordinator holds equal on
  every host: roots of two datagens are refused there. A root not shared, or made by one host and
  not probed (`shared: null`), must have been made by this host (hostname and `/etc/machine-id`),
  at this rank, among as many hosts, at this rotation; the message says to run datagen on the
  run's own hosts in the same ranks. A shared root's marker is rank 0's alone to judge and write
  (another host may check it after rank 0 marked it for this very run); every host marks its own
  roots. `datagen` has no `--rank-rotate`: its state is made at rotation 0, so a run of a root not
  shared at another rotation is refused (a stated limit).
- **Claims (2026-12-30, RC5; `claim.rs`).** A datagen holds each dataset and state root it works on, from before
  it looks at it to its end, by a file `.aeiou-claim` there, which says whose it is: the command, the
  host, the boot, the pid and that process's start, and when. (Before, of two datagens begun together
  at one root both succeeded, and the manifest said `complete` over files the other had removed.) It
  is written under a name of its own and given its real one by `link`, which fails where the name is
  taken and which an NFS server decides whatever its clients have cached (`O_EXCL` on a file system
  without links, where a claim is empty until it is filled: an empty one is taken over once it has stayed so for 1 s, and
  one's own is read back); in an object store by a `GET` and then a `PUT` with `If-None-Match: *`, and taken over by one with
  `If-Match`. *Not held:* a store that has no conditional `PUT` (it answers 501, or passes the condition over,
  or `AWS_CONDITIONAL_PUT=disabled`) refuses a second command by the `GET`, but not one begun in the same instant. The hosts of one datagen are one owner under one token, the fill's id: rank 0
  claims what they share, each host a root of its own. A second command is refused and changes
  nothing: `in use by `aeiou datagen` on HOST, pid N, begun 12 s ago: let it end, or stop it, and run
  this again`. A `datagen`, a `--resume`, `--settle`, `--grow`, or `--shrink`, and a `run` that meet a corpus
  half written say the same while its datagen lives, or may, not that it did not finish. *A dead one* never locks a root: a claim whose process is gone from the same host (its
  number another's by the start time, or the host started again) is taken over without a word; where
  that cannot be seen, from another host or another container, the refusal gives the one command
  that gives the claim up, `truncate -s 0 'ROOT/.aeiou-claim'` (an empty claim is nobody's), and the
  same command then goes on. A claim taken over so while its datagen lives after all makes that
  datagen fail, its manifest left `writing`. *A run* takes the claim of each state root it marks
  before it writes there, and reads the manifest and the marker once more under it (of two runs begun
  together on one state, the one that failed took back the other's marker, and the state that run
  changed passed as clean): a refusal names the other. It holds the claim until every host has ended,
  so no datagen resets a state under a live run (one did, and what the run changed after it stayed
  under a `complete` manifest); a run whose claim was taken over by hand while it lived is invalid
  and marks the root dirty again. This adds to a run, at each state root and before the gate, the
  claim's file and link and that second read of two files, and after its last op the claim's removal:
  between the two the run asks the storage under test for nothing it did not before. Whatever begins `.aeiou-claim` is no entry of a root.
- **Containers** are written by the Python side: `aeiou-datagen` (`builder/REFERENCE.md` §6)
  writes every dataset that has a format class, with the same names, sizes, payload, and
  manifest form (its `format` block records the class and writer library); ~~`aeiou datagen`
  refuses such a dataset~~. **Since 2026-10-12** (`DESIGN_REVIEW.md` §3.70) `aeiou datagen`
  built with the cargo feature `formats` (~~off by default, as `object` is~~ a default feature,
  as `object` is, since 2026-10-16; it brings the crate `crc32c`) writes TFRecord and WebDataset (tar) itself (`formats.rs`), byte for byte
  the Python writer's files: a file is a byte stream pulled in pieces (`Stream`), framing
  made as it is reached (TFRecord's CRC taken as the data streams past; CPython `tarfile`'s
  ustar headers, mode 0644, owner 0, mtime 0, no device numbers), the samples' payload
  filled in place, so it goes to a file in `O_DIRECT` blocks or into an upload in 8 MiB
  parts holding one piece, and each file is checked against the size its layout predicts.
  The payload of a container starts anywhere in a block, so `Filler` makes a block read in
  order from its start in place, continuing its generator (and stepping it over the framing
  between two samples, up to 64 KiB, since `/4`), rather than through the
  one-block cache (8 GiB to tmpfs at 16 writers: 12.1 GB/s through the cache, 20.7 in
  place). The manifest's `format.writer` names `aeiou datagen tfrecord writer` or
  `aeiou datagen ustar writer`, so the dataset id differs from the Python writer's for the
  same bytes. **HDF5** (the same day, §3.70 revised): the header bytes come from
  `aeiou-header` (`man/aeiou-header.1.md`), the format's own libhdf5 in a tool found beside
  this binary (`std::env::current_exe`, canonicalized; never the `PATH`), run once per
  dataset by rank 0 alone before the start gate for the row counts its files have (the full
  files and a short last one), the headers back to back on its stdout, each checked against
  the layout's `file_header`; the coordinator's `Start` carries them to every other rank
  (`share`, hex; `Server::share`, `Tcp::ready_shared`), so a client host needs `aeiou` alone.
  The rows follow, contiguous, from the payload. `format.writer` names `aeiou datagen hdf5
  writer` and the header's library versions; the provenance records each header's SHA-256
  (`headers`). The release ships `aeiou-header` as one file in `bin/`; a source tree links the
  venv's entry point beside `target/release/aeiou`. ~~Parquet is refused (it comes next, §3.70);~~
  **Parquet** (the same day, §3.70 revised: our own writer, not parquet-rs): `PAR1`, per row
  group per column one PLAIN, uncompressed page (the header in thrift's compact protocol,
  an empty statistics struct), a binary row its 4-byte length and then the payload in place,
  a fixed column's values the Python writer's; the footer (`FileMetaData`) made at the end
  from the chunks as written and padded with the key `aeiou.pad` (`aeiou.pad.` where the pad's
  length prefix steps over the size: 128 or 16,385 bytes, refused until 2026-12-29) to the layout's
  size, then its length and `PAR1`. Each chunk's header and each row group's offset is checked against
  the layout. Byte for byte pyarrow's file with the class's options but for `created_by`,
  `aeiou datagen parquet writer`, which `format.writer` names too. Without the feature,
  every format class is refused. A corpus with both kinds is written by both tools, each dataset by
  one of them. `aeiou-datagen` takes the same `--ranks`, `--rank`, and `--coordinator`, splits
  the ids the same way, and speaks this coordinator's protocol from Python
  (`builder/aeiou/coord.py`, 2026-10-11: the frames of §6, the datagen's subset of `Msg`, the
  identity compared by the same canonical hash and named field by field); rank 0 writes the
  manifests once every rank has reported, with `ranks` and `hosts` in the provenance.
- Because the corpus is sized per submission (`PROJECT_BRIEF.md` §5, dataset sizing rule),
  the count of every committed corpus is a parameter (`files`, `nodes`, `lists`,
  `sys_prompts`, `shards`, `n`), and so are the size parameters a small test corpus needs
  (`sample_mean`, `sample_sd`, `sys_tokens`); the resolved definition carries the values.

## 6. Several hosts: the coordinator (2026-09-30)

`aeiou run … --ranks R --rank r --coordinator HOST:PORT` on each of R hosts, rank 0 first
(`aeiou-launch` does it over ssh). The design is `NAPKIN_MATH.md` §8.A; what changed in
building it is `DESIGN_REVIEW.md` §3.25.

- **Topology and wire.** Rank 0 runs the coordinator in-process (`coord::Server`) and
  connects to it like every other host (`coord::Tcp`). Blocking `std::net`, one reader
  thread per socket, frames of a big-endian `u32` length and a JSON body. Rank 0 listens on the
  address given, but on every address of its host, IPv4's and IPv6's, where the name given is a
  loopback address there (2026-12-30, RC5: Debian's installer and cloud-init write
  `127.0.1.1 NAME` for the host's own name, and no other host could connect); its line says which.
  The protocol has no authentication, so that port is then open to whoever reaches the host while
  the run lasts, who could fail the run or report falsely to it, not name a file to read or write; an address in place of the name
  (`--coordinator 10.0.0.1:7311`) or `localhost` is listened on alone. Hosts may take up
  to 120 s to connect, each trying every address the coordinator's name gives in turn
  (2026-12-29, RC3: only the first, which may be the AAAA record of a rank 0 bound to its A); a peer silent for 30 s is dead and the run aborts on every host. Each
  side sends a heartbeat on a connection once it has sent nothing on it for 5 s, whatever it
  receives (2026-10-14: timed from the last receive before, so a host that only heard
  `Release`s, one owning no GPU, or a server that only heard a datagen's `Progress`, never
  beat and was declared dead); `AEIOU_COORD_HEARTBEAT_MS` scales these times for the tests
  and is no option. A connection is a host once its `Hello` is accepted: one that closes,
  sends anything else, or sends nothing for 30 s first (a port probe, a launcher's readiness
  check) is dropped with a line on rank 0's stderr, and the server accepts until every rank
  has said `Hello` or the connect window ends (2026-10-14: every connection counted, so a
  probe failed the run and closed the port on the real hosts). Once every rank has, it listens
  on to its end, looking once a second whether that has come, only to tell a process too many (a
  rank started twice, another run on the port) that the hosts are all connected, and which; the
  run goes on (2026-12-29, RC3: the port was closed, and that process tried for 120 s). A host
  that is alive and gets nowhere (its storage hung before the gate, or after its last op) is no
  failure, and every other waits for it: rank 0 says on its stderr which ranks have not
  connected, are not ready while another is, or have not ended their share while another has,
  once that has lasted 10 s and each time it has doubled (`coordinator: waiting 10 s so far for
  rank 3 (node4) to be ready to start`; 2026-12-30, RC5: not a word before). It ends nothing;
  stop the run by hand if that host will not come. *Sending never blocks
  (2026-12-29, RC2):* what a socket does not take at once waits, in order, for a thread that
  lives until it is gone, so a host that reads slowly or not at all holds up neither the thread
  that sends to it nor the server's lock. A message still arriving counts as hearing from the
  peer, so a slow one is not dead; one that takes no byte of what waits for it for 30 s has
  stalled, and the run fails naming it (`rank 1 (HOST): took none of the N bytes sent to it for
  30s`). A message is at most 256 MiB (`AEIOU_COORD_MAX_FRAME`, bytes, lowers it for the tests):
  the sender refuses a larger one with its size, and that is the run's failure on every host.
- **Configuration check.** `Hello` carries ~~a SHA-256 over~~ the run's identity document
  (the abstract's hash, seed, G, the resolved parameters, the dataset ids, the backend, the
  mmap mode, the rotation, the time scale, the write compression, `--drop-caches`, and, since 2026-12-29 (RC2),
  the version of aeiou, as a datagen's and a capture's identity does: hosts of two versions are
  refused, both versions and hosts named), compared
  by its canonical SHA-256 and, when that differs, field by field, so the refusal names what
  differs (`seed 2 differs from rank 0's 1`, a parameter as `params.name`; 2026-10-04,
  `DESIGN_REVIEW.md` §3.60); the host's options block (§14) with every option's value and
  source, recorded per rank; and this host's barrier scopes with their instance counts. A
  host whose identity differs from the first host's is refused with the reason, and the run
  stops on every host before any I/O. After the gate rank 0 prints the options whose values
  differ between hosts (rank always does; the layered options are each host's own, so
  `threads` or `root` may legitimately differ) and records every host's block in its report
  as `hosts`.
- **Startup order.** Each host checks its datasets, connects, and checks its input
  namespaces; rank 0 alone prepares the output namespace roots (`--root` is the storage under
  test, shared by every host, so only one host may empty anything); the space it needs is added up; every host looks in
  those roots for the probe rank 0 leaves for that moment (`state::one_place`, datagen's check, `run::shared_outputs`: a host whose
  instances name none of a root's namespaces is not asked, a state's root and an object store's are not looked at; 2026-12-30, RC6:
  a host whose mount was missing wrote its share to its own disk, and the run was valid); every host then sends
  `Ready`, and the server answers `Start` with a common `t0` once all have. A host that fails
  a startup check after connecting tells the others; one that fails before connecting leaves
  them to the connect window. Rank 0, once it listens, does not (2026-12-29, RC2): refused before
  every host has connected, it says why, keeps listening to the end of the window (Ctrl-C ends
  it), and each host that comes hears the reason in answer to its `Hello` (`Server::refuse`;
  before, it exited and they found nobody for 120 s). `datagen` and `aeiou-trace capture` do the
  same.
- **Barriers** are two-level: a host's instances arrive in-process as on one host; the last
  arrival sends `Arrive`; the server sends `Release` with the generation once every host
  with participants in the scope has arrived. A host whose participants have all left sends
  `Leave`; a generation completed without a host that has left is a host-level departure release,
  reported with the in-host ones. *What a barrier costs across hosts (2026-12-14, brief item
  88's A4):* every run of several hosts has rank 0 measure each host's clock offset before the
  gate (`Server::clocks`, as the gate after the run and contract 0.41's instants do), and
  `Start` gives each host its own; `Release` carries rank 0's wall clock when it sent it, and a
  host records its receipt less its offset less that, into `barrier_release`, a latency
  histogram of every release every host received, merged over the hosts. *How true that is
  (2026-12-30, RC5):* an offset is true to within half the round trip it was measured by, and a
  clock drifts while the run lasts, so rank 0 measures again once every host has ended its run
  (nothing is sent for it in the timed part), and the bound on a rank's offset is the larger
  half trip plus what the offset moved between the two, as the gate after the run takes it. The
  merged report gives it as `clock_bounds_ns`, and the text as `clocks: the hosts' clocks are
  within X ms of rank 0's`: every instant, phase's wall, and release across hosts is true to
  that, and none is corrected for the drift. A host's own report has the first measure's. A release that comes out
  under 0, which only that error makes, is taken as 0 and counted (`barrier_release_early`).
  Before, no bound was given, and in a long run the releases could be mostly drift. The coordinator's own
  threads' on-CPU time over the run is each host's `counters.coord_cpu_ns`
  (`/proc/self/task/*/schedstat` of the threads named `coord-*`, and, since 2026-12-29, RC2, the
  time of those that have ended, each adding its own as it ends, `counters::CountedThread`: one
  that ended during the run had taken its time away, to a total of 0 at the worst; on rank 0 the server's accept
  and connection threads and its client's reader).
- **Reduction.** Each host sends its report (stats, histograms, per-take records, ~~created
  and removed objects,~~ its rank record) and prints its own; the server merges them
  (`Report::merge_all`: fingerprint modulo 2^64, histograms bucket-wise, ~~created objects net
  of every host's removals in the order they happened,~~ elapsed the longest host's; no
  created or removed paths since 2026-12-14). Rank 0 prints the merged report,
  writes the namespace manifests with every rank's host and GPU range, applies
  `--expect-fingerprint` to the merged fingerprint (and `--expect-demand` to the demand, summed
  as the fingerprint is), those given to any host, as its `Hello`'s options have them (2026-12-30,
  RC5: another rank's was judged there alone, after rank 0 had exited 0), and sends the verdict
  (`Result`) to every host, which exits with it. For an abstract whose timeline follows the run, before the verdict,
  the gate after the run (§2, "The gate after the run"): rank 0 measures the hosts' clocks
  before the gate opens and again now, sends every host `Changes` (every host's changes of names,
  in pieces) and `Judge` (the clocks, the stale window), each host judges its own answers and sends `Done` with its
  verdict, and rank 0 sums them; a host waiting for `Judge` that hears `Result` first goes on to
  rank 0's verdict. A host's own fingerprint line is its partial sum; the "all
  hosts" line is the fingerprint.
- **Faults.** An actor failing on any host, a refused configuration, a dropped socket, or a
  missed heartbeat sends `Stop` to every host; actors see it at their next op or wait, and
  the run fails on every host naming the originating rank and reason. A thread the kernel
  refuses is such a fault, wherever the run starts one, and its error names the limits it is of
  (`ulimit -u`, the cgroup's `pids.max`, `kernel.threads-max`; 2026-12-30, RC4: a panic, and
  where others waited for that thread, at the start or at a barrier, a run that never ended).
  Under `io_uring` the thread may be one of the kernel's own: refused an io-wq worker, it cancels
  the request, and the op's `ECANCELED` names the same limits (2026-12-30, RC5: only the
  `ECANCELED`, which aeiou itself never causes an op it settles).
  A dry run goes on with the threads it gets, its own at the least, and without its progress
  lines; `aeiou-trace digest` of an strace ends with that error (the same day: both panicked).
  Every `Stop` is sent
  under the server's lock, which the server takes once more as it goes out of scope, so
  rank 0, exiting on its own client's `Stop`, cannot close the other hosts' sockets before
  theirs is sent (2026-10-14: a host could read `connection closed` for the reason). A host whose
  connection to rank 0 itself fails (its process died) says whose it was, `coordinator ADDR:
  connection closed` (2026-12-29, RC3).
- **`aeiou-launch`** (`runner/aeiou-launch`, POSIX sh): `aeiou-launch [-p PORT] [-f FILE]
  [HOST…] -- aeiou run|datagen|aeiou-datagen ARGS…` starts rank *i* on the *i*-th host over ssh with
  `--ranks`, `--rank`, and `--coordinator HOST0:PORT` (port 7311 by default) appended,
  prefixes each host's output with its rank and host, and exits non-zero if any rank did.
  `AEIOU_RSH` replaces `ssh`. The hosts are the command line's then the file's (one or more
  per line, `#` comments), and a name may carry ~~one bracket range~~ bracket ranges as `pdsh` writes them
  (`n[1-4]`, `n[01-10]` zero-padded, `n[1,3,5-7]`, `n[1-4]-ib`; since 2026-12-29, RC2, several,
  `r[1-2]n[1-4]`, the first varying slowest), expanded in the script; the
  shell's own `n{1..4}` works too (2026-10-04, for the 50- and 200-host fleets of
  `DESIGN_REVIEW.md` §3.62). Since 2026-10-15 Ctrl-C (or `SIGTERM`) on the launcher reaches
  every rank's command: a command run over ssh without a tty gets no signal, and ssh started
  by a script ignores `SIGINT`, so each remote command line is preceded by a watcher that
  turns a line `INT` or `TERM` on the session's stdin into that signal for the `exec`ed
  command, and the launcher writes that line to every rank, waits for them, and exits 130 or
  143 (`aeiou-launch(1)`, SIGNALS; since 2026-12-30, RC5, a closed terminal's `SIGHUP` and
  `SIGQUIT` too, sent as `TERM`, 129 and 131; since the same day, RC6, the watcher is in a process group
  of its own and falls back on `sudo -n kill`, without which a command under `sudo -n` got no signal, and a third
  signal ends the launcher without the ranks still out, which it names, as it does 10 s after rank 0's end); each rank's lines are prefixed by a shell `read` loop, one
  write per line, so they stay whole in a file or a pipe (a block-buffered `sed` spliced
  them). `aeiou datagen` across hosts is the same loop (§5); the
  `Done` message and `Server::gathered` are its reduction, a JSON document per rank. Since
  2026-10-12 a datagen also sends `Claim { dataset, ticket }` (a writer asks for the next run),
  answered by rank 0 with `Grant { dataset, ticket, run }` (a run, or none: the queue is empty
  or the datagen is stopping; grants to one rank go out in the order made, so the client's
  count of runs received matches rank 0's list), and `Halt` (Ctrl-C: a client sends it, the
  server sends it to every client; once halted a host that goes away is no failure and
  `gathered` counts it as stopped). A `run` that Ctrl-C or `SIGTERM` stops sends `Stop`
  with `interrupted (SIGINT)` (or `SIGTERM`) before its actors stop (2026-10-15, RC1 review,
  R47), so the other hosts fail with `rank R (HOST): interrupted (SIGINT)`, not a connection
  closed (§12). `Server::wait_connected` waits for every `Hello`. Since
  2026-10-13 `Welcome` may carry a document from rank 0 (`Server::start_held`, then
  `welcome` or `last_word`): at a dataset root, the manifest that only rank 0 reads (§5).
  Since 2026-11-03 `aeiou-trace capture` on several nodes uses the coordinator too
  (`DESIGN_REVIEW.md` §3.96, `capture.rs`): `Hello`'s options block is the node's document
  (its facts, its roots' mounts, its checks), rank 0 waits for every `Hello`
  (`Server::all_facts`), measures each rank's clock with `Clock { seq }`, which the client's
  reader thread answers at once with `ClockReply { seq, t }`, its wall clock as a run reads it
  (`clock::wall_s`)
  (`Server::clocks`: eight rounds a rank, one rank at a time, the round with the shortest
  trip kept, the offset `t - (t1 + t4) / 2` within half the trip), judges, and either sends
  `Stop` with the table or `Start` sharing it; the commands then wait at the barrier
  `capture-start`, and each rank's summary comes back with `Done`. Only a capture's rank 0
  sends `Clock`, so the Python datagen's coordinator, which never does, needs no change.

Observed on WSL2 (2026-09-30, `runner/aeiou/tests/coord.rs` and `aeiou-launch` with a local
shim for ssh): two processes on `localhost` run `file_per_sample` to the dry-run
fingerprint; `dcp_save` on two ranks leaves a manifest with both rank records, and
`dcp_load` on two ranks with `--rank-rotate 1` reads it, each rank running the other's
GPU range; a differing seed on one rank is refused on both before any I/O; a failing
`--expect-fingerprint` fails both ranks and the launcher. Real hosts have not been tried.

## 7. Loopback NFS on WSL2 (2026-09-30)

The development box has no NFS target (`PROJECT_BRIEF.md` §7). A loopback mount exercises
the real Linux NFS client code paths for correctness, not for performance: the server is
`nfs-kernel-server` exporting a tmpfs on the same kernel (6.18, WSL2), so every number below
is RPC overhead over loopback with memory behind it. The sequence that set it up (root
needed; the tmpfs and the mount do not survive a WSL restart, `/etc/exports` does):

```
sudo apt install nfs-kernel-server
sudo mkdir -p /srv/aeiou-export /mnt/aeiou-nfs
sudo mount -t tmpfs -o size=8g tmpfs /srv/aeiou-export
sudo chown $USER /srv/aeiou-export && sudo chmod 1777 /srv/aeiou-export
echo '/srv/aeiou-export localhost(rw,sync,no_subtree_check,no_root_squash)' | sudo tee -a /etc/exports
sudo exportfs -ra
sudo systemctl start nfs-server          # or: sudo service nfs-kernel-server start
sudo mount -t nfs4 localhost:/srv/aeiou-export /mnt/aeiou-nfs
```

The mount comes up as NFS v4.2 over TCP, `rsize`/`wsize` 1 MiB, `hard`, with the default
attribute cache (`acregmin=3,acregmax=60,acdirmin=30,acdirmax=60`). Two practices follow
from what the first attempts showed:

- **Generate behind the server, run through the mount.** `aeiou datagen --root
  /srv/aeiou-export/…` then `aeiou run --root /mnt/aeiou-nfs/…`: the client's page cache
  starts cold, so the first buffered run shows what reaches the server. Datagen through the
  mount works (600 files, 69 MiB, in 145 ms against 39 ms on the tmpfs) but leaves every
  byte in the client's cache, and the first `sync` run then issues no READ RPC at all.
- **Use a directory name the client has never looked up.** Removing a tree through the
  mount and recreating it behind the server makes it invisible for up to `acdirmax` (60 s):
  the client caches the negative lookup, `aeiou run` reports no manifest, and `mkdir` of the
  namespace root fails with `EEXIST` because the server has it and the client does not. A
  fresh name per generation (`smoke-<unix time>` in the runs below) avoids it; so does
  waiting, or `echo 3 > /proc/sys/vm/drop_caches` as root.

**Observed (2026-09-30).** With `TMPDIR` on the mount, `tests/run.rs` and `tests/coord.rs`
pass (13 tests: every round trip, the write-then-restore handoff, and the two-rank runs as
threads and as processes). Every committed abstract then ran on the mount with small
parameters, each three times: `sync` with a cold client cache, `sync` again, and
`sync-direct`; all 27 runs reproduced their dry-run fingerprint. The NFS client's counters
(`/proc/self/mountstats`, per run) show what each backend put on the wire:

| abstract (G) | application ops | `sync`, cold: RPCs | `sync`, warm: RPCs | `sync-direct`: RPCs |
|---|---|---|---|---|
| file_per_sample (2) | 678; 98 opens, 192 reads, 10.6 MiB | 97 READ (10.5 MiB), 53 OPEN, 2 READDIR | 0 READ, 99 GETATTR | 288 READ (10.7 MiB) |
| npy_per_sample (2) | 412; 244 reads, 159 MiB | 129 READ (80.8 MiB from the server, the rest page-cache hits within the run) | 0 READ, 19 GETATTR | 464 READ (159 MiB) |
| lmcache_local_disk (1) (the abstract before its 2026-10-02 correction, which removed the `stat` lookups, the directories and the decode writes; `ABSTRACTS.md` §8) | 1,144; 162 reads, 115 writes, 34 mkdirs | 14 READ, 116 WRITE (28.8 MiB), 117 OPEN, 34 CREATE | 0 READ, 116 WRITE | 162 READ, 116 WRITE, 120 CLOSE |
| safetensors_load (2) (the abstract before its 2026-10-01 correction, which added the small files, the second open and the `fadvise`; `ABSTRACTS.md` §4 has the wire numbers of the traced one) | 88; 76 reads, 4.1 MiB | 53 READ | 0 READ, 5 GETATTR | 76 READ (one per read) |
| diskann_search (1) (the abstract before its 2026-10-02 correction: the load, 28 rounds per query, `libaio` declared; `ABSTRACTS.md` §5) | 244; 240 reads of 4 KiB | 241 READ | 240 READ | 240 READ |
| faiss_ivf_ondisk (1) (the abstract before its 2026-10-01 correction, which added the index file, the prefetch fan-out and the `mmap` declaration; `ABSTRACTS.md` §6 has the wire numbers of the traced one) | 36; 32 reads, 1.8 MiB | 28 READ | 0 READ | 32 READ (one per read) |
| diskann_build (1) (the abstract before its 2026-10-02 rewrite; `ABSTRACTS.md` §7 has the wire numbers of the traced one) | 386; 106 reads, 262 writes, 7 MiB | 139 READ, 8 WRITE, 1 COMMIT | 0 READ, 8 WRITE, 1 COMMIT | 106 READ, 263 WRITE, 0 COMMIT |
| dcp_save (2) (the abstract before its 2026-10-01 rewrite; the traced one has unaligned writes and no direct column) | 70; 34 writes, 21.1 MiB | 27 WRITE, 4 COMMIT, 3 RENAME | same | 39 WRITE (21.1 MiB direct), 4 COMMIT |
| dcp_load (2), after the write on this client (the abstract before its 2026-10-01 rewrite: two reads per item, where the traced reader issues six and 34 seeks) | 36; 20 reads, 18.1 MiB | **0 READ**: all 18.1 MiB from the client's page cache | 0 READ | 30 READ (18.2 MiB from the server) |

What the table says, with the reasoning in `DESIGN_REVIEW.md` §3.26:

- **A warm restore reaches the server not at all.** Reading a checkpoint on the client that
  wrote it is served entirely from the page cache; `sync-direct` is the only single-host way
  to make the restore touch storage, and other hosts (`--rank-rotate`, `--require-cold`) are
  the real answer (`DESIGN_REVIEW.md` §3.24).
- **Buffered reads are merged by readahead; O_DIRECT reads go out one RPC per application
  read** (safetensors_load 76 of 76, IVF 32 of 32; the training abstracts issue more because an
  unaligned tail read is rounded out and every `until_eof` probe is an RPC returning EOF).
  This is `NAPKIN_MATH.md` §8.B's expectation that the abstract's `xfer` becomes the wire
  size, seen on a real NFS client.
- **The abstract's own `O_DIRECT` is honoured whatever the backend.** DiskANN opens its index
  direct, and all three runs show 240 READ RPCs of 4 KiB; the backend adds nothing.
- **Buffered writes coalesce to `wsize`; O_DIRECT writes go out as issued** (vdb_build: 8
  WRITE RPCs for 262 application writes buffered, 263 direct). The checkpoint's `fsync`
  becomes COMMIT either way.
- **Close-to-open costs a GETATTR per open even when everything is cached** (99 for 98 opens
  in the warm small-file run): the per-file metadata floor of `NAPKIN_MATH.md` §3.2.

Latencies on the loopback: open 40–250 µs (the first open of a name 130–340 µs, later ones
40–50 µs); buffered read 100–370 µs from the server, 13–18 µs from the cache for a small
file and ~140 µs for 1 MiB; `O_DIRECT` read 150–550 µs; write 400–650 µs buffered,
600–800 µs direct; `mkdir` and `rename` 300 µs–2 ms. Against ext4 (§4: 10 µs cached, 258 µs
direct) the pattern is the same with an RPC round trip added. None of this is throughput:
the server is memory on the same kernel.

## 8. The `io_uring` backends (2026-10-01)

`--posix io_uring`, under either `--cache`, runs the same abstract, the same op stream,
and the same fingerprint on an event loop instead of a thread per actor. The reasoning,
and the kernel behaviour found on the way, is `DESIGN_REVIEW.md` §3.29.

- **The VM is resumable.** The walk is an explicit state machine (`vm.rs`): `next()` yields
  the next op, control, or fork event, and between two calls the VM holds no borrowed
  state, so a driver may park it at an event for as long as the event takes. `dry-run` and
  the `sync` sink call `drive`, which feeds the events to a `Sink` as before; the fork
  protocol (snapshot, `start_sub`) is unchanged, and no golden fingerprint moved.
- **Tasks and loops.** `--threads N` event-loop threads (default: one per core, at most one
  per actor instance; the thread-per-actor backends refuse the flag, 2026-10-04, as they
  refuse the ring knobs); instances go round-robin over the loops, and an instance's
  sub-actors (`parallel` sub-actors, loader workers) run on its loop, so channels are
  loop-local and lock-free. A task is a VM plus its `ActorState` (files, payload filler,
  statistics, created and removed paths), the type the thread-per-actor sink uses too, so
  the structural checks, `expect`, recording, and the namespace bookkeeping are one
  implementation under every backend. A sub-actor's task is dropped when it ends (its VM
  and its view of the parent's files, as a thread's sink is when the thread returns), and
  its slot goes to the next fork: a file a `parallel` used closes at the parent's `close`,
  not at the end of the run, and the loop's tasks are the live ones (2026-10-14; until
  then every ended task was kept, with a reference to each file it saw, RC1 review).
- **One ring per loop; one op in flight per task.** An actor is a sequential program (a
  PyTorch worker blocks in `read`), so a task issues one SQE and parks; concurrency is the
  number of tasks on the loop. The loop steps every runnable task, submits, waits in
  `io_uring_enter` for a completion or the nearest `compute` timer (`IORING_ENTER_EXT_ARG`,
  kernel 5.11+), drains the CQ, and dispatches by `user_data`. A task has
  a bound a turn, 1,024 steps or 1 ms in ops done inline, whichever is first; with more to do it
  goes on in the next, which does not wait (2026-12-29, RC2: an actor whose ops are all inline
  held the loop to its end, its other actors unserved and Ctrl-C and SIGTERM unseen). Every other
  task has its step first, so the bound does not divide what the loop hands over at once. Opcodes used: `openat`,
  `read`, `write`, `fsync`/`fdatasync`, `statx` (stat, fstat; asked
  `STATX_BASIC_STATS`, as those calls ask, since 2026-12-29: asked the size alone, an NFS client
  may skip a flush and a `GETATTR` they cause), `unlinkat` (unlink, rmdir),
  `mkdirat`, `renameat`, `fallocate` (with its mode), `fadvise`, `ftruncate` (6.9+), and
  `close` (5.6+; since 2026-12-30, RC4 review: called on the loop's thread until then, so a client
  that sends what it holds at the close, NFS or FUSE, held up every actor of the loop, and a
  timeline's ops issued late). What has no opcode
  (`lseek`, `ioctl`, `readdir`/`getdents64`, `truncate` by path, `access`), or what the ring's probe says the kernel lacks,
  runs inline on the loop thread through the blocking backend, as an `io_uring` application
  has to do. A `close` gives up the actor's reference as under `sync`: the last one's descriptor
  goes to the ring, with no op in flight on it, and one held elsewhere is no call. Inline too is an `fadvise` of
  4 GiB or more: the SQE carries its length in 32 bits (the 64-bit form is Linux 6.7 and the
  `io-uring` crate does not write it), and the range was advised at its length modulo 4 GiB
  (2026-10-15).
- **Every read and write is issued at its effective offset**, the one the VM computed and
  the fingerprint hashes, never at the kernel's file position (`offset = -1`). Observed on
  Linux 6.18: a `-1` read of an `O_DIRECT` file through the ring returns data but does not
  advance the position (a buffered one does, and `pread` is right in both modes), so the
  `until_eof` idiom read the first megabyte again and again. The op stream is unchanged;
  turning `read` at a known position into `pread` is what a shim may do under the
  interposition test (`PROJECT_BRIEF.md` §5). `lseek` is still issued (inline) and recorded.
  Since these APIs leave the descriptor's own position at 0, an `lseek` with `CUR` is issued as
  `SET` to the position the VM has, under `posix-aio` and `mmap` too (2026-12-29, RC3); the op, its
  offset, and its `whence` are the abstract's.
- **Buffers** are a pool of 4 KiB-aligned chunks per loop, one per op in flight, returned to
  the back of a FIFO and reused only once the pool holds `--buffer-mib`, so successive
  copies land in different memory (`NAPKIN_MATH.md` §2.2); a new chunk is faulted in when it
  is allocated (of a read that asks more than it returns, past `--buffer-mib`, what it returns, §4;
  under `--s3 async` an object's whole length), and the op's clock starts once it has its chunk. A loop takes chunks up to
  `--buffer-mib` before the run's time begins (`elapsed`, from the first loop ready), of the sizes
  the first 4,096 ops of its instances have in turn, each loop of the body at its first
  iteration, a fork's first sub-actor, a loader's first batch (2026-12-30, RC5: each of the first
  ops of a run faulted its chunk in inside its phase's wall time, 25 ms for 256 MiB, where a
  thread backend's was taken before, §4). What the ops in flight take past `--buffer-mib`, sizes
  the look did not meet, and a timeline's are still taken as they come. Memory is `--buffer-mib` a
  loop and (ops in flight) × (op size), what any `io_uring` loader needs: a chunk serves any op
  it holds, and where no free one does, free ones are given back until the pool is under
  `--buffer-mib` again (2026-12-29, RC2: a chunk served its own size alone and was never given
  back, so 400 reads of 400 sizes held 1.9 GiB, where `sync` held 27 MiB). An SQE's length is 32 bits, so a read or write
  is issued at no more than `MAX_RW_COUNT` (`INT_MAX` rounded down to a page), the most the
  kernel moves in one `pread`, `pwrite`, or AIO request: an op over it moves what it moves
  under `sync`, never its length modulo 4 GiB (2026-10-14). One whose bytes are over it can
  never be whole, so a run is refused before the gate where the walk of §11 meets one, and
  else fails at it, naming the limit (2026-12-29, RC3: the write was called a quota or a
  file-size limit); a read under `mmap` and an object's ops are no such call. A loop that ends with requests
  still in the kernel (an actor failed, the run was aborted) cancels them
  (`IORING_OP_ASYNC_CANCEL`) and reaps their completions before it frees their buffers:
  closing a ring only begins the kernel's teardown, and a request still running would write
  into freed memory (2026-10-15).
- **Control.** `compute` is a timer (a heap of deadlines; the enter timeout is the nearest,
  and a deadline already past is met by an enter that reaps without waiting, since a 0 ns
  wait still sleeps on a timer interrupt, about 100 µs on a VM, which a run of computes
  behind its deadlines would pay once each, 2026-10-15, RC1 review);
  `take`, `put`, and a loader's slot park the task on the loop-local channel, and every
  change to the channel wakes its waiters to retry; a `parallel` parent parks until its
  sub-actors end; a main line that has ended parks until its loader workers end, then
  checks that every batch was taken. Barriers use the coordinator's non-blocking half
  (`arrive`, `released`): the loop keeps a read posted on an eventfd that every release
  writes, local or from the TCP coordinator, so a release arrives as a completion
  (`NAPKIN_MATH.md` §8.A as designed). A loop with nothing in flight, no timer, and no
  barrier is a deadlock and is reported with the parked actors; so is an instance every task
  of which is parked on its channels, sub-actors, or trace order, whatever the loop's other
  instances do (2026-10-15, RC1 review: an instance stuck so while another of its loop
  waited at a barrier it had to reach hung both, since the waiter kept the loop from looking).
- **Stall and latency** are measured as under `sync`: an op from ~~SQE push to CQE (queueing
  in the SQ included, as the application sees it)~~ the `io_uring_enter` that hands its SQE to
  the kernel (`io_submit`'s first try under `libaio`; under `SQPOLL` the push, the poll thread
  awake) to the instant the loop finds its completion, one instant for all it finds in a turn;
  a `take` from park to wake. What the loop does between making a request and that call, the
  other tasks' steps and their writes' bytes, is aeiou's time and no op's (2026-12-29, RC2:
  it was in the latency of every op the loop had made before, so 32 writers on one loop
  measured the making of each other's bytes). A completion that lands while the loop is
  busy is still found late, and that wait is in the op's latency: `--threads` spreads it.
- ~~**Not done**, deliberately, as the A/B knobs of `NAPKIN_MATH.md` §8.5: fixed files and
  buffers, `SQPOLL`, `SINGLE_ISSUER`/`DEFER_TASKRUN`, `IORING_SETUP_ATTACH_WQ`,
  `IORING_REGISTER_IOWQ_MAX_WORKERS`, op linking. And the per-backend counters (io-wq
  workers, `mountstats` deltas), which are still shell scripts around the runner.~~ The
  counters are report fields since 2026-10-01 (§4, host counters); the ring knobs follow.
- **Knobs** (`RunOpts::uring`, added 2026-10-01, `DESIGN_REVIEW.md` §3.34). Options of the
  two `io_uring` backends, never backends of their own; none changes the op stream or the
  fingerprint, and the `sync` backends refuse them rather than ignore them, so a row of the
  A/B matrix cannot be mislabeled. Like `--threads` they are a host's tuning, not part of
  the configuration the coordinator compares; the report prints them (`io_uring:` line,
  rank 0's once merged, beside the loops summed over the hosts and the largest in-flight
  peak).

  | flag | kernel | what it does |
  |---|---|---|
  | `--iowq-max-workers N` | `IORING_REGISTER_IOWQ_MAX_WORKERS` (5.15) | caps the bounded io-wq workers. io-wq belongs to the task that owns the ring, so the cap is **per loop**: `N × --threads` workers on the host. The same call returns the kernel's caps before ours, which the report prints with or without the flag (`min(SQ entries, 4 × cores)` bounded, `RLIMIT_NPROC` unbounded: 80 and 127,569 here). |
  | `--sqpoll IDLE_MS` | `IORING_SETUP_SQPOLL` (unprivileged since 5.13) | a kernel thread per loop takes SQEs off the ring and sleeps after `IDLE_MS` idle. Punted ops then run on the poll thread's io-wq, and the cap above applies to that one. |
  | `--sqpoll-shared` | `IORING_SETUP_ATTACH_WQ` | every loop attaches to the first loop's poll thread: one `iou-sqp` thread and one io-wq for the host, so the cap is a host total. Since 5.12 this flag shares the poll thread only; without `SQPOLL` there is nothing for it to share, hence `requires --sqpoll`. |
  | `--defer-taskrun` | `IORING_SETUP_SINGLE_ISSUER` + `IORING_SETUP_DEFER_TASKRUN` (6.1) | completions are processed only inside the loop's own `io_uring_enter`. The loop already is the single issuer and always enters with `GETEVENTS`. Not with `--sqpoll` (the kernel refuses the pair). |
  | `--coop-taskrun` | `IORING_SETUP_COOP_TASKRUN` (5.19) | no interrupt of the loop thread to run completions. Not with `--sqpoll`: the kernel refuses the pair, and the runner before it (2026-12-30). |

  Each ring is built on its own loop thread (`SINGLE_ISSUER` binds a ring to the task that
  built it); under `--sqpoll-shared` loops 1.. wait for loop 0's ring. **Still not done:**
  fixed files (direct descriptors: `openat` into a slot table, a second descriptor table
  beside the one sub-actors inherit), fixed buffers (the pool would have to be one
  registered slab carved by size), and op linking (left off by decision, `DESIGN_REVIEW.md`
  §5).

**Observed (2026-10-01, WSL2).** Every committed abstract reproduces its dry-run fingerprint
under `io_uring` (`tests/run.rs`: five abstracts with nested `parallel`, loaders, barriers
across loops, namespace write-then-read, on one loop and on three;
`builder/tests/test_formats.py`: the three container abstracts; the other five by hand), and
under `io_uring-direct` wherever `sync-direct` runs. On ext4 from the page cache,
`file_per_sample` with 64 GPUs × (1 + 4 workers) = 320 actors, 92,672 ops, second run:

| backend | threads | elapsed | client CPU (user + sys) | read mean / p99 | RSS |
|---|---|---|---|---|---|
| `sync` | 320 | 0.23 s | 1.5 s | 632 µs / 16.8 ms | 210 MB |
| `io_uring` | 20 loops | 0.18 s | 1.7 s | 450 µs / 6.3 ms | 87 MB |
| `io_uring --threads 4` | 4 loops | 0.22 s | 0.58 s | 606 µs / 2.1 ms | 91 MB |
| `sync-direct` | 320 | 0.94 s | 12.9 s | 6.0 ms / 50 ms | 1.85 GB |
| `io_uring-direct` | 20 loops | 0.93 s | 11.5 s | 5.3 ms / 50 ms | 538 MB |

The direct rows read the virtual disk and say nothing about storage; the buffered rows are
page-cache copies, where client CPU per op is the whole cost: four loops move the same
bytes in the same time as 320 threads for a third of the CPU. On the loopback NFS mount
(§7), `file_per_sample` with 4 GPUs (11,260 ops: 3,200 reads, 1,620 opens): `sync` and
`io_uring` put identical RPCs on the wire (1,601 READ, 1,225 OPEN), `io_uring-direct`
4,801 READ and 1,600 CLOSE like `sync-direct`; the peak count of `iou-wrk` threads was 20,
~~the core count (io-wq's bounded-worker cap),~~ for buffered and direct reads alike, because
every `openat` punts whatever the reads do. (Corrected 2026-10-01 with the knobs: 20 was the
actor count, 4 GPUs × 5 actors with one op in flight each, which happens to equal the cores
of this box. The kernel's cap is 80 per loop; see the knob table below.) Spike 1's question (does `O_DIRECT` keep the
worker count bounded on a real NFS client) needs open-heavy and read-heavy phases measured
separately on the real target with `IORING_REGISTER_IOWQ_MAX_WORKERS` in hand; the backend
exists to ask it.

**Observed again with the host counters in the report (2026-10-01, later).** The same
`file_per_sample` with 4 GPUs on the loopback mount, `--time-scale 0`, each backend on its
own freshly generated directory, cold then warm, as the report now prints them:

| backend, pass | tasks peak | io-wq peak | cpu user + sys | server read | RPCs |
|---|---|---|---|---|---|
| `sync`, cold | 22 (20 actors, main, sampler) | 0 | 0.34 s | 191.4 MiB | 3,241: READ 1,600, OPEN 1,225, OPEN_NOATTR 375, GETATTR 15, READDIR 14 |
| `sync`, warm | 22 | 0 | 0.28 s | 0 | 1,620: GETATTR 1,620 |
| `io_uring`, cold | 26 (4 loops + 20 workers) | 20 | 0.53 s | 191.4 MiB | 3,242: READ 1,600, OPEN 1,223, OPEN_NOATTR 377, … |
| `io_uring`, warm | 18 | 12 | 0.20 s | 0 | 20: GETATTR 20 |
| `io_uring-direct`, cold | 25 | 19 | 0.51 s | 194.5 MiB | 8,042: READ 4,800, CLOSE 1,600, OPEN 1,223, OPEN_NOATTR 377, … |
| `io_uring-direct`, warm | 20 | 14 | 0.38 s | 194.5 MiB | 8,020: READ 4,800, CLOSE 1,600, OPEN_NOATTR 1,600, GETATTR 20 |

The warm `GETATTR` difference (1,620 under `sync`, 20 under `io_uring`) is not the backend:
run each backend warm on the other's directory and both send 20, and `sync` sends 1,620
only on a directory it has not touched for a few seconds. It is the attribute cache
(`acregmin=3`): the first open of each file after the timeout revalidates with a `GETATTR`,
and the next run within the (now longer) timeout does not. So warm comparisons across
backends need the same gap since the last touch, which the counters now make visible. The
`O_DIRECT requested read` figure is 3.13 GiB for 194.5 MiB from the server: 3,200 reads of
a 1 MiB aligned buffer each, counted as requested.

**Observed with the knobs (2026-10-01, later still).** `file_per_sample` with 8 GPUs
(72 actors), 16,000 files, 896,000 ops of which 256,000 reads and 88,000 opens, on the
loopback mount, `--time-scale 0`, `--threads 4`, data from the client's page cache in every
row (one cold `sync` pass first), so each open still costs its `OPEN` and `DELEGRETURN`:

| row | elapsed | io-wq peak | cpu user + sys | RPCs |
|---|---|---|---|---|
| `sync` (72 threads) | 5.2 s | 0 | 10.2 s | 181k |
| `io_uring` | 6.9 s | 30 (46 on another pass) | 9.6 s | 177k |
| `io_uring --iowq-max-workers 2` | 7.2 s | 8 | 10.0 s | 177k |
| `io_uring --iowq-max-workers 1` | 6.4 s | 4 | 8.6 s | 176k |
| `io_uring --defer-taskrun --coop-taskrun` | 7.0 s | 28 | 8.8 s | 177k |
| `io_uring --sqpoll 200` | 7.3 s | 54, and 4 `iou-sqp` | 13.0 s | 176k |
| `io_uring --sqpoll 200 --sqpoll-shared` | 13.6 s | 6, and 1 `iou-sqp` | 9.0 s | 177k |
| `io_uring-direct` | 21.8 s | 23 | 24.7 s | 560k (READ 384k) |
| `io_uring-direct --iowq-max-workers 2` | 22.6 s | 8 | 24.6 s | 560k |

What the rows say, with the loopback's usual caveat that the server shares the client's
cores: (1) the worker peak follows the actors with an op punted at that moment, far below
the kernel's 4 × 80, and is not the core count; (2) capping it changes almost nothing: four
workers in all carry the run that 30 to 46 carried, with the same RPCs and slightly less
CPU, so on this mix the punted opens are short and the workers were mostly waking and
sleeping; (3) `SQPOLL` buys nothing here and costs CPU (four spinning threads), and one
shared poll thread halves the rate, since it serializes four rings' submissions and their
punts; (4) `DEFER_TASKRUN` with `COOP_TASKRUN` is neutral. None of this is a number for a
real target. It says which rows Spike 1 should run there: the cap at 1, 2, and default,
separately for open-heavy and read-heavy phases, buffered and direct.

## 9. The `posix-aio`, `libaio`, and `mmap` backends (2026-10-01)

Three more values of `--posix`, each under either `--cache` but `mmap`, same abstract, same op stream, same fingerprint. Two
are blocking backends on the thread per actor of `sync`, and one is a second engine for
the event loop of §8. The choices and what they leave open are `DESIGN_REVIEW.md` §3.35.

- **`posix-aio`** (`backend.rs`). Every read, write, `fsync`, and
  `fdatasync` is glibc's `aio_read`/`aio_write`/`aio_fsync` followed by `aio_suspend` until
  it is done; the other ops are the `sync` calls. glibc serves requests from a user-space
  pool (20 threads by default, and requests on one descriptor one at a time), so an op is
  a hand-off to another thread around the same `pread`. An actor has one op in flight, so
  there is no list for `lio_listio`. Its counter block is the host line's task peak (the
  pool's threads appear there).
- **`libaio`** (`aio.rs`). The kernel AIO system calls (`io_setup`,
  `io_submit`, `io_getevents`, issued directly: the libaio library is a thin wrapper and is
  not linked) as the engine of the §8 loop: `--threads N` loops, one AIO context per loop,
  one op in flight per task. The loop of `uring.rs` is generic over an `Engine` (issue,
  complete, wait, and a wake-up on the coordinator's eventfd); the ring is one engine and
  the AIO context the other, so tasks, channels, timers, and barriers are one
  implementation. The interface carries `pread`, `pwrite`, `fsync`, `fdatasync`, and a
  poll (`IOCB_CMD_POLL` on the eventfd, Linux 4.18: how a barrier release wakes the
  loop). **Every other op is issued inline and blocks the loop**: `open`, `close`, `stat`,
  `access` have no AIO form, which is what an AIO application lives with. Requests queue while the
  loop advances its tasks and go to the kernel in one `io_submit` per turn. Reads and writes
  go at their effective offset, as under `io_uring`. `--aio-depth N` is `io_setup`'s
  `nr_events` per loop (default 256; the host's total is bounded by `fs.aio-max-nr`); a
  full context returns `EAGAIN`, and the loop then reaps a completion and submits again.
  The interface is asynchronous only with `O_DIRECT`: a buffered read is carried out
  inside `io_submit`. The report's `libaio:` line says how long the loops spent there.
  A loop takes its end instant before it destroys its context (under every event loop since
  2026-12-30), and the run's `elapsed`
  ends at the latest of them: `io_destroy` waits out an RCU grace period (about 50 ms
  per context, whatever the run did) after the last op, which is housekeeping and not the
  workload's time; the `libaio:` line shows it as `teardown` (RC1 review, 2026-10-15).
- **`mmap`** (`backend.rs`). The first read of ~~a descriptor~~ an open file maps the whole file
  (`PROT_READ`, `MAP_SHARED`, ~~the size from an `fstat` the backend issues itself~~ at the
  size the open knows), a read
  makes its range of the mapping resident, and `close` unmaps: the shape of a safetensors
  or Arrow load. ~~A read at or past the end returns what `pread` would; a read past the
  mapped length asks `fstat` again and maps the file again if it has grown.~~
  **The length is the application's** (2026-10-14, RC1 review): the size the abstract's
  own `fstat` of the open returned, as safetensors maps at the size its `fstat` gave, so
  the backend issues no `fstat` of its own there. Before, it asked again inside the first
  read of every open and at every read past the mapping (an `until_eof` read's last two),
  syscalls the application never makes, timed as reads. Only an open read before the
  abstract asks its size costs one `fstat`, the backend's, inside its first read (the
  technique needs the length; `MmapStats::sized`). A write through the open extends the
  size it knows, a truncation sets it, and after a write at the file's position or a collapsed or
  inserted range, whose end the open does not know, the next read asks the size again whatever
  its earlier mapping covers (2026-12-30, RC5: a read of a file collapsed under its mapping was a
  SIGBUS); a read past that size returns what `pread` would at
  that size and asks nothing, and a file grown under the open is mapped again only after
  the abstract's next `fstat` learns it, as an application must.
  **The mapping belongs to the open file, not to the actor that reads** (2026-10-01,
  user; `backend::OpenFile`, `DESIGN_REVIEW.md` §3.36 Revised): the actor that opened the
  file and every sub-actor that inherited the descriptor at a fork read through the one
  mapping, made by whichever of them reads first and unmapped when the last of them lets
  the descriptor go. So the report's `mappings` is one per open that was read, whichever
  thread made it. Sub-actors are threads of one address space, where a mapping is visible
  to all; a loader worker's own opens are its own mappings, as a worker process's are, and
  instances never share. Readers find the mapping without a lock; a file that has grown
  is mapped again under a lock, and the earlier mapping stays until the close because
  another sub-actor may be inside it. Before this, every sub-actor mapped an inherited
  descriptor for itself and unmapped it when it ended. Writes and every
  other op are the `sync` calls. Two options, both part of the configuration the
  coordinator compares (`--aio-depth`, like `--threads`, is a host's tuning and is not):
  - `--mmap-consume touch` (default) reads one byte of every page of the range and copies
    nothing, so a thread takes no read ring (§4; 2026-12-30, RC6: one as large as the read was
    faulted in, inside the phase's time, and counted by §11's check); `copy` copies the range into
    the actor's buffer (a loader that copies out of the mapping). Either way the read returns only when every page has arrived, because a
    fault does not return before its page is read. The default charges `mmap` what the API
    costs and no more: under `read(2)` the kernel's copy out of the page cache is part of
    the call, under `O_DIRECT` and `mmap` there is none, and what the application then
    does with the bytes (the copy to the GPU) is charged to no backend
    (`DESIGN_REVIEW.md` §3.35, revised).
  - `--mmap-mode` is the prefetch before that: `fault` (default: none, the touch faults the
    pages in), `populate` (`MADV_POPULATE_READ` over the range, Linux 5.14; nothing is
    touched afterwards, the call returns when the range is resident and mapped),
    `willneed` (`MADV_WILLNEED` starts readahead and the touch waits for it).

  A fault blocks the faulting thread only, and the backend runs one thread per actor, so
  a page being read stalls the one actor that asked for it, as a blocking `pread` does.
  Four things to know when reading its numbers: an I/O error or a truncation under
  `fault` and `willneed` is a `SIGBUS`, as for the applications it models; the map, the
  unmap, the translation flush each unmap causes, and the faults are what the technique
  costs and are counted against it (decided 2026-10-01); because every actor thread maps
  into the runner's one address space, those costs also couple the actors (one
  `mmap_lock`, flushes to every core running an actor) more than they couple PyTorch
  workers, which are processes; and the NFS client's `buffered read` byte counter counts
  `read(2)` only, so it stays at zero and `server read` is the figure.
- **Report.** `libaio: loops … context depth … in-flight peak … io_submit N calls, M
  requests, T inside  io_getevents … context full …  teardown T (after the run's end)` and `mmap: mode … consume … mappings N
  (bytes)  madvise calls …  pages touched …  copied out …  backend fstat …` (`Report::aio`, `Report::mmap`, summed over hosts;
  `backend fstat`, JSON `fstat_calls`, counts the `fstat` calls the backend issued itself, one
  per open read before the abstract asked its size, so the calls the application did not make
  are visible). The host line gained `faults minor … major …` (`getrusage`) under every backend; under
  `mmap` the major faults are the reads that reached storage.
- **Refusals.** `--aio-depth` without a `libaio` backend and `--mmap-mode` or
  `--mmap-consume` without `mmap` are refused, like the ring knobs under `sync`. There is no `mmap-direct`.
- **Tests** (`tests/run.rs`). `file_per_sample` under all nine backends; the
  ~~`lmcache_local_disk`~~ `lmcache_shared_fs` (since 2026-11-14, its header `meta_bytes` 4096 under
  the direct backends), `diskann_search`, and `dcp_save` (since 2026-10-01 with `hdr` and
  `trailer` set to 4096, the traced values being unaligned) runs of the `io_uring` test
  under the five new ones (`libaio` on one loop and on three, barriers through the poll,
  write-then-read-back through a mapping made after the write), and the three `mmap`
  modes under `touch` and under `copy` with their counters (pages touched equals bytes
  over 4 KiB, none under `populate`, bytes copied only under `copy`); `builder/tests/test_formats.py` runs the three container
  abstracts under `posix-aio`, `libaio`, and `mmap` as well. Not tested: a context that fills (the kernel rounds
  `nr_events` up to a few per CPU, so a small test never gets `EAGAIN`).

**Observed (2026-10-01, loopback NFS of §7, `--time-scale 0`).** `file_per_sample` with
4 GPUs (36 actors), 1,600 files, `steps=12`: 10,752 ops, of which 3,072 reads and 1,536
opens, 179 MiB. Each row on its own freshly generated directory, cold; all rows reproduce
the fingerprint.

| backend | elapsed | tasks peak | cpu user + sys | read mean | RPCs, cold | backend's own line |
|---|---|---|---|---|---|---|
| `sync` | 0.16 s | 38 | 0.27 s | 0.52 ms | 4,618: READ 1,536, OPEN 1,536, CLOSE 1,536 | |
| `posix-aio` | 0.23 s | 58 | 0.68 s | 1.2 ms | 4,616: the same | 20 pool threads in the task peak |
| `posix-aio-direct` | 0.31 s | 58 | 0.77 s | 1.6 ms | 7,688: READ 4,608 | |
| `io_uring --threads 4` | 0.24 s | 41 | 0.48 s | 0.77 ms | 4,632 | io-wq peak 35 |
| `io_uring-direct --threads 4` | 0.34 s | 38 | 0.54 s | 1.4 ms | 7,693: READ 4,608 | io-wq peak 32 |
| `libaio --threads 4` | 0.28 s | 6 | 0.17 s | 1.3 ms | 4,614: as `sync` | 512 `io_submit` calls, 0.36 s inside |
| `libaio-direct --threads 4` | 0.37 s | 6 | 0.28 s | 1.7 ms | 7,686: READ 4,608 | 1,192 calls, 0.17 s inside |
| `mmap` (touch) | 0.29 s | 38 | 0.48 s | 1.3 ms | 6,756: READ 2,137, GETATTR 1,536, OPEN, CLOSE | major faults 1,536; 46,651 pages touched |
| `mmap --mmap-mode populate` | 0.24 s | 38 | 0.46 s | 1.1 ms | 6,755: READ 2,137, GETATTR 1,536 | major faults 3,087; nothing touched |
| `mmap --mmap-mode willneed` | 0.24 s | 38 | 0.45 s | 1.0 ms | 6,148: READ 1,536, GETATTR 1,536 | major faults 0 |
| `mmap --mmap-consume copy`, the three modes | 0.25, 0.25, 0.22 s | 38 | 0.50, 0.50, 0.46 s | 1.2, 1.2, 1.0 ms | as the rows above | RSS 33 MiB against 8 MiB |

A second pass on the same directory sends 3,072 RPCs under every buffered backend
(`OPEN_NOATTR` and `CLOSE`, no READ) and the cold count again under the direct ones.

Then the 8-GPU run of §8's knob table (72 actors, 16,000 files, 896,000 ops of which
256,000 reads and 128,000 opens), data from the client's page cache, the server handing
out read delegations (176k RPCs: `OPEN_NOATTR` and `DELEGRETURN`) in every buffered row:

| row | elapsed | tasks peak | cpu user + sys | read mean | backend's own line |
|---|---|---|---|---|---|
| `sync` (72 threads) | 5.5 s, 6.1 s | 74 | 10.3 s, 11.1 s | 13 µs, 18 µs | |
| `io_uring --threads 4` | 7.7 s | 43 | 10.8 s | 0.72 ms | io-wq peak 37 |
| `posix-aio` | 10.0 s | 94 | 31.1 s | 2.3 ms | |
| `libaio --threads 4` | 7.9 s | 6 | 8.8 s | 0.99 ms | in-flight peak 16; 16,128 `io_submit` calls, 2.4 s inside |
| `libaio` (8 loops) | 6.8 s | 10 | 10.8 s | 0.78 ms | in-flight peak 8; 3.0 s inside |
| `libaio-direct --threads 4` | 23.8 s | 6 | 22.1 s | 4.2 ms | 595k RPCs (READ 384k); 12.9 s inside |
| `libaio-direct` (8 loops) | 22.2 s | 10 | 26.4 s | 3.8 ms | 600k RPCs; 14.7 s inside |
| `mmap` (touch) | 6.3 s | 74 | 15.1 s | 29 µs | 128,000 mappings; 3.9M pages touched; 330k minor faults; RSS 11 MiB |
| `mmap --mmap-consume copy` | 7.2 s | 74 | 18.7 s | 39 µs | 393k minor faults; RSS 122 MiB |
| `mmap --mmap-mode populate --mmap-consume copy` | 7.2 s | 74 | 21.9 s | 0.26 ms | 128,000 `madvise` calls |
| `mmap --mmap-mode willneed --mmap-consume copy` | 7.2 s, 7.5 s | 74 | 23.1 s, 23.4 s | 0.48 ms | 128,000 `madvise` calls |
| `sync-direct` (72 threads) | 20.8 s | 74 | 32.3 s | 2.9 ms | 595k RPCs (READ 384k), 15 GiB from the server |

The same run in the other regime the server was in for part of the series (no
delegations: 256k RPCs, an `OPEN_NOATTR` and a `CLOSE` per open), where the three prefetch
modes under `touch` were measured:

| row | elapsed | cpu user + sys | read mean |
|---|---|---|---|
| `sync` | 8.4 s | 13.4 s | 13 µs |
| `mmap` (touch) | 8.6 s | 16.2 s | 13 µs |
| `mmap --mmap-mode populate` (nothing touched) | 8.9 s | 17.9 s | 43 µs |
| `mmap --mmap-mode willneed` | 9.1 s | 18.8 s | 61 µs |
| `mmap --mmap-consume copy` | 9.2 s | 19.9 s | 23 µs |

What the rows say, with the loopback's caveat that the server shares the client's cores
and that none of this is a number for a real target:

1. **`posix-aio` tracks `sync` on the wire and not in CPU.** The RPCs are identical; the
   hand-off to glibc's pool and back costs 2.5 to 3 times the CPU and turns a 13 µs
   page-cache read into 2.3 ms, because 72 actors queue for 20 pool threads. The brief's
   "expect it to track `sync`" holds for what reaches the server only.
2. **`libaio` buffered is a small synchronous thread pool, and here a cheap one.** Four
   loops carry what 72 threads carry with the least CPU of any row and 6 tasks, because
   nothing is handed to another thread: opens, closes, and (inside `io_submit`) the reads
   all run on the loop. The price is that each loop does one thing at a time, which a
   server with real latency would expose and this one does not.
3. **`libaio-direct` is asynchronous for the reads only.** Its RPCs are those of the other
   direct backends (one READ per megabyte asked, 3 per file here). A seventh of the loops'
   time in the 16,000-file run was still spent inside `io_submit` (12.9 s of 4 × 23.8 s: what
   the NFS client does to set a direct read going), and every open and close blocks the
   loop besides. Buffered and cold, in the first table, it was a third (0.36 s of 4 × 0.28 s).
4. **`mmap` puts different RPCs on the wire for the same reads.** Cold, the fault path
   sent 2,137 READs where `read(2)` sent 1,536 (readahead for faults uses its own window),
   plus one GETATTR per mapping that `read(2)` does not send; `MADV_WILLNEED` brought it
   back to one READ per file with no major fault, and `MADV_POPULATE_READ` changed nothing
   on the wire. `touch` and `copy` send the same RPCs.
5. **Warm, `mmap` with `touch` costs 20 to 35 % more CPU than `sync`, and the copy another
   quarter on top.** 16.2 s against 13.4 s without delegations, 15.1 s against 11.2 s with
   them: that difference is the map, the unmap with its flush, and about three minor
   faults per file, on one address space, with no copy at all against `sync`'s copy of
   every byte. It is the price of the technique and stays in the row. The copy adds
   3.6 s for 14.8 GiB (user time 3.8 s to 6.1 s) and 110 MiB of resident buffers; it was
   the default for a few hours and overstated `mmap` by that much. A touched read takes
   as long as a `read(2)` from the page cache (13 µs mean). The two advising modes cost
   more than plain faulting when the pages are already cached: an `madvise` per read for
   nothing. Against `sync-direct`, which fetched all 15 GiB again, any page-cache row
   wins on this warm run; the comparison that matters is a cold one on a real target.
6. **The first `sync` passes of the series ran without delegations** (256k RPCs, a `CLOSE`
   per open, 8.6 s and 9.6 s) and the later ones with them (176k, 5.5 s). The server
   decides that, not the backend; rows are comparable only within one regime, which the RPC
   line shows. It changed back and forth during the `touch` series as well, which is why
   that series is given in both regimes.

**Observed on large files (2026-10-01, same mount).** `npy_per_sample` with 4 GPUs
(20 actors), `samples=28`, `steps=2`: 28 files of about 140 MiB, 8,220 reads of 1 MiB,
7.83 GiB read, every file read twice (3.85 GiB from the server on a cold pass). This is
the shape `mmap` loaders are used for. Cold rows each on a freshly generated directory:

| row | elapsed | cpu user + sys | READ RPCs (mean size) | faults |
|---|---|---|---|---|
| `sync`, cold | 1.17 s | 4.8 s | 6,087 (about 660 KiB) | |
| `mmap` (touch), cold | 1.93 s | 3.6 s | 36,981 (about 109 KiB) | 3,573 major |
| `mmap --mmap-mode populate`, cold | 2.25 s | 5.0 s | 38,255 | 47,244 major |
| `mmap --mmap-mode willneed`, cold | 1.74 s | 4.7 s | 18,503 (about 218 KiB) | 4,031 major |
| `sync-direct`, cold | 1.58 s | 0.55 s | 16,384, 7.86 GiB from the server | |
| `sync`, warm | 0.46 to 0.50 s | 3.1 to 3.4 s | 0 | |
| `mmap` (touch), warm | 0.12 to 0.14 s | 0.32 to 0.40 s | 0 | 75k minor |
| `mmap --mmap-mode populate`, warm | 0.14 s | 0.24 s | 0 | |
| `mmap --mmap-mode willneed`, warm | 0.13 s | 0.32 s | 0 | |
| `mmap --mmap-consume copy`, warm | 0.47 s | 3.1 s (2.5 s of it user) | 0 | |

1. **Warm, on large files, `mmap` with `touch` uses a tenth of the CPU of `sync`** and
   finishes in under a third of the time: 56 mappings carry 7.8 GiB, so the fixed cost
   per mapping that dominated the small-file run is spread over 140 MiB each, and there
   is no copy. With `copy` the row is `sync`'s again, the copy moved from system to user
   time. This is the advantage the default now lets `mmap` show.
2. **Cold, the fault path sends six times as many READs, a sixth the size.** About
   109 KiB per READ against about 660 KiB under `read(2)`, on a mount with `rsize` 1 MiB.
   That is consistent with the mount's `read_ahead_kb` of 128 bounding the readahead
   window of a fault where a 1 MiB `read(2)` asks for its whole length; it has not been
   confirmed by changing the setting (root). `MADV_WILLNEED` halves the count, and
   `MADV_POPULATE_READ` does not help. On this loopback `mmap` was the slowest way to
   read cold and nearly the cheapest in CPU after `sync-direct`; what small READs cost
   on a real server is the question for the real target, and `read_ahead_kb` is a
   solution-side setting ~~the report does not yet record~~ the host counters record
   since later the same day (`mount read_ahead_kb 128` here, 8192 on this box's ext4),
   recorded and never set by the runner.
   **Confirmed later the same day (user, as root):** with
   `echo 1024 > /sys/class/bdi/0:78/read_ahead_kb` and nothing else changed, the same
   cold rows on fresh directories:

   | row, cold | `read_ahead_kb` 128 | `read_ahead_kb` 1024 |
   |---|---|---|
   | `mmap` (touch) | 1.93 s, 3.6 s CPU, 36,981 READ, 3,573 major faults | 0.85 s and 1.04 s, 1.6 s and 2.9 s CPU, 5,376 and 6,587 READ, 249 and 476 major faults |
   | `mmap --mmap-mode populate` | 2.25 s, 5.0 s CPU, 38,255 READ | 0.91 s, 2.2 s CPU, 6,073 READ |
   | `mmap --mmap-mode willneed` | 1.74 s, 4.7 s CPU, 18,503 READ | 1.23 s, 3.0 s CPU, 11,318 READ |
   | `sync` | 1.17 s, 4.8 s CPU, 6,087 READ | 1.38 s, 5.0 s CPU, 6,120 READ |

   The window is what sets the size of a fault's READ: about 109 KiB became 600 to
   750 KiB, the READ count fell to that of `read(2)`, and `read(2)` itself did not change
   (a 1 MiB read already asked for its whole length). With the larger window `mmap` is the
   fastest cold row here and uses a third to a half of `sync`'s CPU, where with the default
   it was the slowest; `willneed` went from the best `mmap` mode to the worst. So on NFS
   the cold result of an `mmap` loader is decided by a client setting that defaults to
   128 KiB whatever `rsize` is, which is why the report records it.
3. **RSS under `mmap` counts the mapped file pages** (about 1 GiB here against 70 MiB):
   they are page cache, shared and reclaimable, not buffers the runner allocated.

## 10. `aeiou dry-run --metrics` (2026-10-01)

The locality-metrics check of `GRAMMAR_OPTIONS.md` §5.4 and `PROJECT_BRIEF.md` §6 item 14:
the fingerprint proves which stream ran, these numbers are for proving it is the right one,
by comparison with the same numbers taken from a trace of the real application. This
section defines the numbers; the reasoning is in `DESIGN_REVIEW.md` §3.39. ~~The trace-side
tool is not written, so nothing has been compared yet.~~ The trace side is `aeiou-trace`
(`builder/REFERENCE.md` §7, built 2026-10-01): the same definitions over an `strace`, and
`aeiou-trace compare`; checked so far only against traces of the runner itself, no real
application yet. The JSON form carries `"source": "dry-run"` here and `"strace"` there. **The definitions below were chosen
while building and confirmed by the user the same day (decided 2026-10-01).**

```
aeiou dry-run AST --replicas R --metrics [--metrics-block BYTES] [--metrics-json FILE]
```

*Revised 2026-10-22 (`DESIGN_REVIEW.md` §3.79): reuse and popularity are taken over extents,
byte ranges, not blocks; the block rows below are computed only when `--metrics-block` asks,
for the captures taken before; `--metrics-sample` is gone.*

Nothing here touches the op stream or the fingerprint: counts, bytes, controls, and the
fingerprint are the same with and without the flag (`tests/metrics.rs`).

**Two kinds of metric.** A run has no global op order (issue order is timing), so only some
metrics have something to stand on:

- *Order-free*, sums over the op multiset, the same under every interleaving and summed
  over all instances: the read/write mix, request sizes, popularity of bytes (of blocks
  under `--metrics-block`) and of objects, `parallel` fan-out.
- *Order-dependent*: reuse distance, sequential runs, dependency depth. These are taken
  over **one actor instance at a time**, in the **round-robin order** of its concurrent
  sub-actors, and their histograms are then summed over instances. Reuse *between*
  instances has no order and appears only as popularity.

**The round-robin order.** At a `parallel`, the forking line waits and its sub-actors take
turns in index order, one op per turn, until all have ended. A `loader`'s workers take
turns beside the line that forked them (which goes on), worker `w` walking batches
`w, w + workers, …`. A fork nested in a sub-actor issues its ops during that sub-actor's
turns. Channels and barriers do not hold anyone back. This is one linearization of the
partial order the abstract defines: concurrent contexts advancing at equal op rates. It was
chosen over the inline order of the plain dry run (sub-actor 0 to its end, then 1), under
which the 32 search threads of `diskann_search` would run one after another and every
block a later thread shares with an earlier one would show a reuse distance of a whole
thread's work. With `--gpu` and `--metrics`, the printed stream is in this order; with `--gpu`
alone it is in the inline order (found 2026-10-08).

**Definitions.**

| Metric | Definition |
|---|---|
| mix | data ops (`read` + `write`) as a share of all ops; reads as a share of data ops and of data bytes |
| request size | the requested `len` of every `read` and `write`, per kind (an EOF read counts with its `len`) |
| file and data (2026-11-03, `FS_API_SWEEP.md` S-18) | a path names a file, as a directory entry does; an open holds the file its path names, and its data ops, `ftruncate`, and `fallocate` reach that file whatever happens to the name after; an `unlink` takes the name away, a `rename` moves it (a directory's, every path under it; `RENAME_EXCHANGE`, a trace's only, trades two); a name outside the root names no file. A file holds data: an `O_TRUNC` open and a truncate to 0 give it new data, a new object; a truncate to `L` ends its bytes from `L`, a punched or zeroed range the bytes in it, a collapsed or inserted range the bytes from its offset (their history is not moved with them). Ended bytes stay touched when they were, in every instance, and are never touched again. Only calls that succeeded count: a trace's failed call, and an abstract's op with an `expect` list, change nothing. *Added 2026-12-14 (brief item 88's A5):* the dry run walks each instance alone and merges them, so a file is known by its path and how many times its name was unlinked, the same in every instance: a file instances share is one, two files never are (before, a counter of each walk's own, so different instances' files were taken for one and objects' popularity was wrong whenever instances wrote apart); a name one instance makes again after another unlinked it is one file in the merge, and so is, since 2026-12-30 (RC5), a file one instance truncates to 0 after another wrote or read it: a truncate to 0 gives a file new data only when its own walk has touched the old (before, a file made with `O_TRUNC` by one instance and read by others was two objects) |
| transferred bytes | an op touches the bytes it transfers, `[offset, offset + n)` of the data its path's file holds, `n` a read's expected count or a write's `len` |
| piece | per instance, a byte range of one path last touched by one op, with that op's time and kind; an op splits the pieces it overlaps at its bounds, and its bytes take its time |
| reuse distance (extents) | the bytes an op touches again are taken in ascending offset order, in groups of contiguous bytes last touched by one earlier op; a group's distance is the distinct bytes the instance touched after that op, this op's earlier groups included, plus the group's own bytes: the smallest LRU cache, in bytes, in which the group hits (Mattson stack distance at byte granularity). Four histograms by (previous access, this access), read after read, read after write (the write-then-read lag), write after read, write after write, **weighted by bytes**; bytes with no earlier access are *first touches*, per kind, in bytes |
| whole and partial re-reads | an *extent* is the bytes one run (below) last touched; when a run ends, each earlier extent its reads touched again is *whole* if none of its bytes is left untouched since and *partial* otherwise, and the bytes the run read from it are added to `whole` or `partial` |
| popularity of bytes | accesses per byte over all instances, as counts of counts in bytes; the text report gives the share of accessed bytes going to the most accessed 0.1 %, 1 %, and 10 % of the bytes |
| block (`--metrics-block`) | `--metrics-block` bytes of one path; an op touches every block its transferred bytes overlap |
| reuse distance (blocks, `--metrics-block`) | per block access: the distinct blocks the instance has touched since its last access to this block, this block included, times the block size. It is the smallest LRU cache, in bytes, in which the access is a hit (Mattson stack distance). Four histograms by (previous access, this access): read after read, read after write (the write-then-read lag), write after read, write after write. An access with no earlier one is a *first touch*, counted per kind |
| run length | a run is the consecutive ops of one kind by one sequential context (a main line, one sub-actor, or, since 2026-12-30, RC5, one of a timeline's executor lanes, which all shared their actor's runs until then, so lanes in turn cut each other's) on one path, each starting at the offset where the previous ended; it ends at a gap, at `close` of the path, or with the context. Histograms of bytes per run and ops per run, and the bytes in runs of two or more ops |
| popularity (blocks, `--metrics-block`; objects) | accesses per block (block accesses) and per object (data ops; an object is a file's data, above), over all instances, as counts of counts; the text report gives the share of accesses going to the most popular 0.1 %, 1 %, and 10 % |
| fan-out | the width of every `parallel`; a timeline's forks, whose lanes start at planned times, are not counted, here or in the depth |
| depth | consecutive `parallel`s issued by one context with no op and no control (`compute`, `barrier`, `put`, `take`, and since 2026-12-30, RC5, the end of a loader worker's batch, which gives it to the channel) of its own between them: the dependent rounds of a beam search |

Histograms of bytes use quarter-octave buckets (a bucket's lower bound keeps the value's
top three bits, so powers of two are exact and a bound is at most 25 % low); the quantiles
printed are bucket lower bounds. Fan-out and depth are exact.

**Memory.** ~~The pass keeps one entry per distinct block an instance touches
(its last access time, in a Fenwick tree for the distance) and one count per distinct block
and object overall. That is per-block state, which the runner never keeps; this is an
analysis pass and does not run with I/O. `--metrics-sample N` keeps the blocks and objects
whose hash is 0 mod `N` and scales distances and counts by `N` (SHARDS); the pass stops
with a message naming the flag at 2^26 entries. On `lmcache_local_disk` (18.0M block
accesses) one in 16 gave the same percentiles as exact in 0.25 s against 5.8 s. Sampling
cannot resolve distances under `N` blocks.~~ *(2026-10-22)* The pass keeps the instance's
pieces (an ordered map per path) and a Fenwick tree over op times weighted by the bytes last
touched at each, so the bytes touched after a time are a suffix sum; and the accessed bytes
of all instances with their access counts, as pieces too. That is per-range state, which the
runner never keeps; this is an analysis pass and does not run with I/O. The pieces grow with
how fragmented the accesses are, not with the bytes: `unet3d-h100` (about 490 GB read by one
instance in 1 MiB fills) is about half a million. The pass stops at 2^26 pieces, or 2^26
blocks under `--metrics-block`.

**What it shows on the committed abstracts** (small configurations, seed 1):

- `diskann_search` (2,000 queries, 2 threads): ~~depth 3–8 in the proportions of the
  `hops` parameter (5/20/35/25/10/5 %), fan-out 4, every run one op, and the hub draw as
  block skew and as reuse.~~ depth 26–32 (the `hops` parameter plus the two rounds near the
  entry points; 28 in 53 %), fan-out 4 and 1 (the entry point's sector), every sector read a
  run of one op, and the entry points as block skew and as reuse (the abstract as corrected
  from the trace, 2026-10-02).
- `file_per_sample`: one run per file, no block touched twice within an epoch, flat
  popularity.
- `dcp_save`: 98.6 % of the bytes in multi-op write runs, ~~no reuse~~ 0.1 % of block
  accesses rewrite a block (since the 2026-10-01 trace the writes are unaligned, and a block
  two consecutive writes share is written twice).
- `lmcache_local_disk` (the abstract before its 2026-10-02 correction): 7.4 % of block accesses are reads of a block the instance wrote,
  at a median distance of 8 GiB; 51 % are re-reads at a median of 2.5 GiB.

**Limits.** (1) The order is a model: equal op rates, no compute time, no backpressure. A
trace has a real order; the comparison is between distributions, and the per-thread parts
(runs, depth) do not depend on the interleaving at all. (2) Reuse across instances is
unordered here; a server-side cache sees all instances, so its distances are larger than
these by about the instance count for disjoint work, and smaller for shared hot blocks.
(3) A run is tracked per path, not per open handle. (4) `--metrics-json` writes format
~~`aeiou_metrics: 1`~~ `aeiou_metrics: 2` since 2026-10-22 (`reuse_extents`, `popularity_bytes`;
`block` null and no block sections without `--metrics-block`) (the histograms in full, per template and in total, and, since
2026-10-14, `datasets`: each dataset's projection as `dry-run` prints it, which
`aeiou-catalog` records in a case's shape and its description quotes; and beside the plan's
`fingerprint`, since 2026-12-04, `demand`, the demand's fingerprint in hex when a timeline
states one, null otherwise, which a case's shape records too, brief item 91 (d)); ~~the JSON report of
a run is a separate, later item and may absorb it.~~ the JSON report of a run (§12, built
2026-10-01) does not absorb it: the metrics describe the op stream and come from a dry
run, the report describes an execution, and the two share `(abstract sha256, seed, gpus,
params)`, which is how a tool joins them. Since 2026-12-04 (brief item 83 (i)'s stage 4) the
document also carries `groups`, each measured group's judged instances (`n`) and its D as
planned (`planned_ns`, the floor on ideal storage with the slots' waits) and on the demand clock
(`demand_ns`), each the mean, p50, p90, p95, p99, p999, and max over the judged instances
(`dryrun::groups_json`), the numbers the text's `group` lines print; and `history`, the ops,
bytes read, and bytes written planned before time zero (`dryrun::history_json`). `aeiou-catalog`
records `groups` in a case's `shape.json` and holds a case's floor to its `alpha` (builder
`REFERENCE.md` §8).

## 11. Limits before the gate (2026-10-01)

`NAPKIN_MATH.md` R8 and `PROJECT_BRIEF.md` §6 item 9: a host whose limits cannot hold the
run should refuse at startup with the limit named, not fail hours in with `EMFILE`.
`aeiou run` does this after the dataset checks and before it connects to the coordinator,
so no other host is kept waiting at the gate by one that cannot start. The reasoning is in
`DESIGN_REVIEW.md` §3.40. **The choices below were made while building and confirmed by
the user the same day (decided 2026-10-01).**

```
limits: open files ~32 (+21 of the process); RLIMIT_NOFILE soft 1048576 (raised from 1024) hard 1048576
limits: threads ~39; RLIMIT_NPROC soft 127569 hard 127569, kernel.threads-max 255139; mappings ~112, vm.max_map_count 1048576
limits: threads' buffers ~256.00 MiB; memory available 26.11 GiB
…
host: tasks peak 36  open files peak 31  io-wq workers peak 0  …
```

- **The need is an estimate, and says so.** The first instance of each template on this
  host is walked without I/O for at most 2^20 ops (`limits::BUDGET`; under a second), and
  the result is multiplied by the instances the host runs. A context counts its own opens
  less its closes. The sub-actors of a `parallel` are all live at once, so their peaks add,
  on top of what the forking line holds. A `loader`'s workers live beside the line that
  forked them until it ends, or until a loop's next iteration declares the loader again
  (2026-12-30, RC5: every epoch's workers were added to the last's); the first batch of each worker stands for its later ones.
  When the budget ends inside a fork, the sub-actors walked are scaled to the fork's width,
  and the line says `estimate from the first 1048576 ops`. What the walk cannot see: opens
  that come after the budget, instances that differ from the first, and opens the abstract
  expects to fail (counted as open).
- **Threads.** Under the thread-per-actor backends a context is a thread (sub-actor 0 of
  a `parallel` runs on the forking thread, §4), so the same walk gives the thread count.
  A `trace`'s are its lanes and, since each member of a `submit` has a thread, every lane's
  widest `submit` (2026-12-30, RC4: the lanes alone, so a run of 600 threads passed as 6),
  beside the actor's own.
  Under the event-loop backends it is the loop count. A `timeline`'s contexts are its executor
  lanes, a thread each from 250 ms before its first op to its end (2026-12-29, RC2: the whole
  timeline was one context, and the line said 5 threads where the run used 1,041), as planned:
  storage or a host behind the plan keeps lanes, and so threads, longer. io-wq workers and the `posix-aio`
  helper threads are not estimated; `tasks peak` reports them.
- **Soft limits are raised to the hard ones**, for `RLIMIT_NOFILE` and `RLIMIT_NPROC`,
  always, and the line shows `raised from` when it changed anything. Raising a soft limit
  needs no privilege and is what the administrator's hard limit permits.
- **What is compared.** Descriptors: the estimate, plus those open at the check, four per
  event loop, those of the connections between hosts (two on a host; on rank 0 two more for
  each host and one it listens on; 2026-12-30, RC5: one a host), and 16 of slack, against
  `RLIMIT_NOFILE`. A rank 0, of a run, a datagen, or a capture, whose limit has no room for the
  connections alone stops before it listens, `--ignore-limits` or not, naming `ulimit -n`. Threads
  against `RLIMIT_NPROC` (not for root, whom it does not bind; it counts every task of
  the user, so a pass here is necessary, not sufficient) and `kernel.threads-max`.
  Mappings (two per thread for its stack and guard, one per open file under `mmap`)
  against `vm.max_map_count`, which at its usual 65,530 is the first limit 16,000 threads
  would meet.
- **Timeline lanes' memory** (2026-12-29, RC2). A lane's thread allocates and faults in its
  buffers before its first op, `--buffer-mib` for reads and as much for writes, each only where
  the timeline has such an op (until then both, always). Their estimate is a line of its own,
  held against `MemAvailable` and the cgroup's `memory.max`; and while the run goes, a thread
  whose buffers would take the lanes' past what was available when it began is that run's error,
  whether or not `--ignore-limits` was given: 40,000 short lanes had ended in the kernel's OOM
  killer.
- **The other threads' memory** (2026-12-30, RC5: 400 sub-actors of a `parallel` took 6.3 GiB, and
  no line said so, whatever the host had). Under a thread-per-actor backend every thread that
  reads holds a read ring, and every one that writes a write ring, of `--buffer-mib` or its largest
  op (a read by what it returns, §4), to its end; a read that only touches a mapping (§9) takes none. The walk above adds them up as they are held: a `parallel`'s
  threads are kept between forks, so two forks one after the other hold the wider's; a loader's
  workers to its end; a trace's lanes together, and the widest `submit`'s members beside them, of
  their op's size; an object's write none (its part buffers, below). A thread that only stats holds
  none. The sum is the line `limits: threads' buffers`, held with the lanes' against the same
  memory, refused past it and started over by `--ignore-limits` as the rest. Where the first
  instance's times the instances would not fit, up to 16 more are walked and the first is counted
  once, so a run whose first instance alone writes a large checkpoint is not refused for it. The
  event loops' pools (§8) are not in it: how many ops are in flight at once is the run's.
- **Object part buffers** (2026-12-29, RC3). Each object being written holds the part buffers
  its writes fill (`--object-part-mib`, one for a small object), under either S3 API; the walk
  adds up those of the objects open for writing at once, a line of its own, held with the lanes'
  buffers against the same memory.
- **Refusal, and the override.** Anything that does not fit refuses the run with the
  limit and the way to raise it. `--ignore-limits` starts anyway and prints the problem as
  `limits: IGNORED:`; the estimate can be high (the slack; opens expected to fail). An
  `EMFILE` during the run then points back at these lines.
- **The measured number.** `open files peak` on the `host:` line is the most files the
  actors held at once, counted at every open and close the runner makes (not sampled, per
  `DESIGN_REVIEW.md` §3.37), summed over hosts in the merged report.
- **Not computed:** `RLIMIT_MEMLOCK` (it bounds `io_uring` ring memory only on kernels
  before 5.12; no such kernel has been tried, and there the ring setup would fail with
  `ENOMEM`, unnamed), and `fs.aio-max-nr`
  (the `libaio` setup error already names it, §9). A disabled `io_uring` is named by the
  ring setup error (§8).

Observed (ext4, 2026-10-01): `file_per_sample`, 4 GPUs: estimate 32 open files, counted
31 (`sync`) and 32 (`io_uring`); threads estimated 39, `tasks peak` 36.
`diskann_search`, 2 GPUs × 4 threads: 8 and 8; threads 35 and 34. With `ulimit -n 40`
the first refuses (53 needed); with `ulimit -Sn 40` the soft limit is raised and it runs.

### The space a run needs (RC2 review, 2026-12-29)

A run said nothing of what it would write and checked nothing: one of `agentx-tiered-g4` took a
disk from 67 GB free to none, and reported the write that found it full as a corpus that did not
match its definition. `space.rs` now checks it as datagen's `check_space` does (§5), after the
roots are prepared (what `--clean-namespaces` freed is free) and before the state is marked and
the gate opens:

```
space: namespace `out`: 730.06 MiB to write, 15.51 GiB free (every write counted, one over another or to a file unlinked later too)
```

- **The need** of a namespace root is added up by walking each instance's plan (the dry run's
  walk, on every core; an abstract that writes nothing is not walked). It errs high. Every write
  counts whole, one over another and one to a file unlinked later too; a `fallocate` counts its
  range and a write into that range nothing more; a hole counts nothing. Only in a template with a
  timeline, whose walk is in the plan's order, does an `unlink` give back its namespace's `size`,
  and only where that is one number for every object (no size is kept a file; `as_written` gives
  nothing back) and the unlink has no `expect`; the need is then the most held above what was there
  at time zero. Every instance is taken at its largest at once.
- **The budget.** The walk before the gate takes 10 s at most (`space::WALK`, wall time from the
  host's own start of it; every op, planned op before time zero, and control asks). A plan walked
  to its end within it has its need stated. Of one that is not, what was counted, each instance's
  largest so far, is a lower bound and is only ever called one: `space: WARNING: ...: at least 412.00
  GiB to write in the first 1260 s of the plan, the rest not counted, 1.62 TiB free: the space was
  checked only so far (...)` (`in the part of the plan walked, 3 of 8 instance(s) to the end` where
  an instance was not begun or has no timeline). It refuses the run when it alone does not fit;
  else the run goes on. How far a walk comes is the machine's speed, so two starts may give two
  bounds; nothing of the run depends on it. A walk ended by another host's failure says that
  failure, as the gate does (2026-12-29, RC3).
- **No upper bound stands in for the rest.** A KV tier's cache has a `capacity` and it does not
  bound the tier's files: a victim leaves the cache's count at its eviction's tick and its file
  when the storage has done the `unlink`, on eviction lanes that may fall behind without limit
  (reported after the run, `timeline evictions`, its overage) while new entries take the room; what
  the state held at time zero, a file being written, and other namespaces are beside it; and
  nothing in the contract says which namespace's files are a cache's. So the capacity is not used.
- **A timeline of `order: run`** loads, stores, and unlinks as the storage under test answers, so
  the plan's number is not the run's; the line and the refusal say it is the plan's.
- **Several hosts.** Each host walks its own instances and sends its sums and how much of its plans
  they are of (`Done`, gathered by rank 0 before it is ready, one round whatever a host was given):
  one host cut short makes the sum a lower bound, and a host waits at most the budget for another.
  Rank 0 checks each root the hosts share over them all, and a host checks
  a state root that is its own (§2, `shared: false`). A refusal anywhere closes the gate everywhere.
- **Refused** above what `statvfs` gives an unprivileged writer, per file system; a warning above
  90 %; an object root is stated and not checked. `--ignore-space` walks and checks nothing and says so
  (`space: IGNORED:`); given on some hosts only, their instances are not counted in the others' sum.
- **Met during the run.** A write the storage takes part of fails as `a short write, N of M bytes
  taken` (a short read as `a short read, N of M bytes`, 2026-12-30: the storage, or a file that was never as long as the plan takes it to be, which the run cannot tell apart, §2; one of more than the
  plan has as `a read of N bytes where M were planned`, the same day, RC5), and a failure that is a short
  write, `ENOSPC`, or `EDQUOT` begins with what is free under each root the run writes to: `the
  file system is full` below 64 MiB, else a quota or a file-size limit.

## 12. The JSON report (2026-10-01)

~~`aeiou run … --report-json FILE [--[no-]report-takes]`~~ `aeiou run … --results PREFIX [--[no-]report-takes]` (since 2026-12-03) writes what the text report prints as one
JSON document, `report.json` in the run's directory, format `aeiou_report: 1`, for the tools that compare runs (`report.rs`; the
reasoning is in `DESIGN_REVIEW.md` §3.41). The text report is unchanged and stays the
thing a person reads. **The choices below were made while building and confirmed by the user
the same day (decided 2026-10-01).**

**The run's directory** (`--results PREFIX`, `results.rs`; built 2026-12-03, `DESIGN_REVIEW.md`
§3.100, the note "Load points and the SLA, under debate", P7 (f); brief item 83 (i)'s stage 1).
Rank 0, the only host on one, makes `PREFIX-YYYYMMDDTHHMMSS.mmmZ` (UTC) first, before any check,
under a parent that must exist, never one of a name that exists, so a refused run leaves its
report there. In it: `report.json`, rank 0's report (the merged report of several hosts);
`rank-R.report.json`, every other rank's own; `rank-R.txt`, all that host printed (held from
its first line until the directory is known: another host learns it with the coordinator's
`Welcome`); `order/`, a timeline of `order: run`'s log (§2), required for such an abstract;
with `--series`, `rank-R.series.jsonl`; and, with several hosts, `gate.token` and
`rank-R.ready`. These are the run's evidence, so each is written once its `close` has said so
(NFS and FUSE tell a full or failed storage there), and before the report the directory's file
system is flushed (`syncfs`, on a descriptor opened as the directory was made; the report itself
by `fsync`): an error of either is the run's, exit 1 and in the report (2026-12-30, RC4 review: a
run whose report or order log was lost ended 0). A line of `rank-R.txt` the storage refuses is a
warning at the end, and `results.text_lost` in the report, not the run's failure. The gate's check, on every host before any op: with several hosts, rank 0 writes
a random token in `gate.token` and gives its value and the directory with `Welcome`; each host
reads the token back (another or none: the directory is not shared, the run refused), checks
the directory apart from the storage under test, and writes its verdict in `rank-R.ready`;
rank 0, once every host is ready, reads every host's file where it wrote it, and a missing one
fails the run before `Start`. Apart, each host for itself, against `--root` (not when the
endpoints place every dataset and namespace, so that it holds nothing of the run: 2026-12-29,
RC3; a `trace` node's abstract always), each `--endpoint` directory, and each other file system
below one of these that a dataset or namespace is on (its directory a link or a mount point, or a
mount below it; a link further down is not looked for; 2026-12-30, RC4: results on such a one were said to be
apart, and nothing named it). The run names each, whatever its results: `below --root, on another file
system: dataset \`d\` at PATH (TYPE, SOURCE)`, and `other_file_systems` in the report, this host's; the `mount`
lines and counters stay `--root`'s (a root not made yet by its nearest existing ancestor, on whose file
system it would be made): a file made with `O_EXCL` in the run's directory is `link()`ed into
the root and both removed; `EXDEV`, apart; a link made, the same file system; one `st_dev`,
the same (a bind mount, across which `link()` gives `EXDEV`); `EROFS` with two of them, apart
(a dataset mounted read-only, which answers so before the mounts are compared; 2026-12-30, RC4: such
a run was refused); any other error refuses, since
it cannot verify (the WG's `mlpstorage` probe, `benchmarks/fs_separation_probe.py`; never the
FSID, which FUSE does not make unique). The same mount source and type at two mount points in
`/proc/self/mountinfo` is a warning, printed and recorded, not a refusal. An object store's
endpoint is recorded as not probed. The verdicts are the report's `results`: `dir` and, for
each host, its method, paths, devices, mounts, each root's verdict, and the warnings. Every
host gives `--results` or none does; a host that differs is refused, and the other hosts hear
why. The check is the gate's, for every workload.

```
{ "aeiou_report": 1, "runner": "0.10.9",
  "abstract": {"name", "sha256"}, "seed", "replicas", "tp", "pp", "gpus", "attributes": {the lock's, a run of one}, "params": {…resolved…}, "posix", "cache", "s3", "posix_declared", "cache_declared", "s3_declared",
  "host", "rank", "ranks", "gpu_ids": [lo, hi], "traces": [{file, sha256, lanes, …}],
  "facts": {host, kernel, cpus, cpus_online, memory, cgroup_memory_max,    this host's (2026-10-13)
            object_server, object_region},   the store its environment names, with an object endpoint
  "options": {root, endpoints: [{names, root, dir}, or {names, root, uri, server, region} in an object store], threads, buffer_bytes, write_compress, time_scale, stale_window, hooks {name: {command, sha256}} | null, io_uring, aio_depth,
              mmap_mode, mmap_consume, clean_namespaces, rank_rotate, max_gap, require_cold,
              drop_caches, ignore_limits, ignore_space},
  "object_threads", "object_part_mib",        a run with a name in an object store (§16)
  "layers": {config: {path, sha256} | null, env: [names that contributed],
             options: {flag: {value, source: "cli" | "env AEIOU_X" | "config PATH" | "default"}}, warnings},   §14 (2026-10-04)
  "hosts": [{rank, host, layers, facts}],    rank 0 of several: every host's block, from its Hello
  "datasets": [{name, root, id, payload, files, subset}], "input_namespaces": [{names, root, writer_…, gap_s, same_host}],
  "limits": {"checked": {…§11…}, "ignored": [problems started over]},
  "other_file_systems": [{name, path, device, mount: {point, type, source} | null}],   below --root or an endpoint, this host's (2026-12-30)
  "space": [{names, at, free, planned, counted: "whole", need, written}],   a file system this host checked (§11);
           [{…, counted: "part", need_at_least, written_at_least, walked: {instances, of, plan_s}}] where the walk
           was cut short, no `need`; [{names, counted: "none"}] under --ignore-space
  (datasets[].subset: null, or under --subset {param, corpus, requested, run, unit, note}: the
   count asked, the count run, the corpus's, the ids in a whole unit, the age-bias sentence; §5)
  "memory": {hosts, memory, datasets_bytes, datasets_per_memory,
             datasets: [{name, samples, files, directories, bytes, inventory_bytes, mean_file}]},
                                              one host, and rank 0 of several (2026-10-13)
  "storage_reported": {param: {from, of, value, reported}},   contract 0.11 (§4)
  "case": {name, file, file_sha256, run, workload_id, params: {name: {value, state, source}},
           options: {seed, posix, cache, s3, time_scale, rank_rotate, write_compress}, lock: {…the file…}},
  "constraints": [{expr, doc, when, passed, invalid, numbers: {name: value}}],   a run of a lock (§17)
  "floor": {source, seeds, groups {measure: {n, planned_ns {mean, p50, p90, p95, p99, p999, max}}}, alpha,
            alpha_check {measure, percentile, threshold_s, alpha, floor_s, fits} | null},
                                              a run of a lock with a shape of this run (2026-12-04, below)
  "results": {dir, hosts: [{rank, host, method, results, results_device, results_mount, roots: [{root, path, probed_at_ancestor, device, mount, verdict, why}], warnings, refused}]},   under --results (above)
  "answers": {judged, stale, stale_max_s, illegal, examples, window_s, clock_bound_s},   a timeline of order: run (§2)
  "state": [{root, fill, shared, manifest_sha256, gap_s}],   a run over state roots (contract 0.38, §5)
  "identity": {workload_id, abstract_sha256, demand, demand_scope, seed, replicas, tp, pp, ranks,
               state [{root, manifest_sha256}]},   one object for the driver (2026-12-04, below)
  "started", "finished",                      Unix seconds, the gate and the end of the run; of one that failed
                                              or was stopped after the gate, "started" alone (2026-12-30)
  "scope": "run" | "host", "result": {…}, "this_host": {…},
  "verdict": {"ok", "error", "fingerprint", "fingerprint_scope", "expected_fingerprint"} }
```

`posix`, `cache`, and `s3` are the ones the run used and `posix_declared`, `cache_declared`,
and `s3_declared` the abstract's (`sync`, `per-open`, and `blocking` when it declares none),
each `null` for a protocol the abstract has no names on (`io_api` and `io_api_declared`
until contract 0.7); a tool that compares runs compares only those where every one is equal
(§4).

`result` is one report:

```
host, ranks [{rank, host, gpus}], templates {name: instances}, elapsed_ns, fingerprint,
demand, demand_statements (a run with `demand` statements that was not stopped), results {emit.NAME, phase.NAME.start_s …: number} (contract 0.41, §17), clock_offsets_ns and clock_bounds_ns {rank: ns} (several hosts, §6), hooks (those called),
ops, bytes_read, bytes_written, rates {ops_per_s, read_bytes_per_s, written_bytes_per_s},
by_kind {open: n, …}, phases {name: {ops, bytes_read, bytes_written, io_ns, cpu_user_ns, cpu_sys_ns}},
latency {kind: {count, sum_ns, mean_ns, p50_ns, p90_ns, p99_ns, p999_ns, max_ns, buckets [[lower_ns, count], …]}},
compute_ns, steps {compute, delay: hist, slowest_delays [{delay_ns, template, instance, step}]},
io_ns, fill {bytes, ns, each {…a histogram of a write's…}}, barriers, barrier_wait_ns, takes, puts, expected_errors, unreproduced_errors {"op ERRNO": n}, mapped_short {reads, bytes}, threads, threads_peak,
departure_releases {scope: n}, warnings [every WARNING of this report's text],
counters {…§4…, coord_cpu_ns}, barrier_release {…a latency histogram…} | null, io_uring, libaio, mmap (null unless that backend ran), cold [{host, dropped, sampled, residency [{dataset, namespace, trace, files, of | null, pages, resident, untold}]}],
object {retries, retries_by_cause {cause: n}} (null without an object endpoint; §16, 2026-10-15),
take_summary {per_instance, instances, takes, stall_ns, compute_ns, stall_mean_ns, stall_p99_ns, stall_max_ns, busy,
              steps [{from, to, takes, stall_mean_ns, stall_p99_ns, stall_max_ns, busy}]},
timeline {window_s, groups {measure (every one the abstract declares; with a count of 0 its percentiles, max, and late_share null): {count, sum_ns, p50_ns, p90_ns, p99_ns, p99_c95_ns | null, max_ns, window_p99_ns,
          windows [{window, start_s, count, p99_ns}], late_sum_ns, late_share,
          waited {count, sum_ns, share, p50_ns, p99_ns, max_ns} | null, added {p50_ns, p90_ns, p99_ns, max_ns} | null}}, lag {lanes, p50_ns | null, p99_ns | null, max_ns | null, run_order_lanes},
          staging {workers: {capacity_bytes, peak_bytes, drops, first_drop {at_ns, held_bytes} | null,
                             backlog_peak_writes, backlog_peak_bytes}},
          evictions {batches, duration {p50_ns, p99_ns, max_ns}, overage {batches, max_ns, sum_ns}},
          lateness {…a latency histogram…}, lateness_p99_max_ns, lateness_is (what it counts and judges, in words), lag_ceiling_crossed {at_ns, lag_ns} | null,
          certain_failure, stopped, edge_waits {ops, sum_ns},
          recompute {computes, sum_ns}, caches {at_w {name: fill}, at_end {name: fill}},
          counts {name: {total, judged}}, open {measure: n} (these four null of a stopped run),
          series {seconds, peak_read_bytes {s, bytes}, peak_write_bytes {s, bytes}, peak_ops {s, ops},
                  peak_live_lanes {s, lanes}, peak_backlog {s, writes}, peak_evict_queued {s, ops}} | null}
          (only for a run with a timeline; §2 "D and lag, reported", 2026-11-14),
instances [{template, actor, elapsed_ns, takes, stall_ns, compute_ns, take_records [[stall_ns, compute_ns], …]}]
```

- **Each phase's CPU (2026-12-14, brief item 88's A4).** `cpu_user_ns` and `cpu_sys_ns` of
  a phase are its instances' thread time while their ops were in it (`getrusage(RUSAGE_THREAD)`
  read as an instance's op of another phase is about to be issued, before its bytes are made
  (2026-12-30, RC4: once that op had completed, so a phase's first op was in the phase before),
  and at its end): the time from one phase's ops to the next's goes to the earlier phase, a barrier's wait and a compute's
  sleep cost none. Where an instance has a thread of its own (`sync`, `posix-aio`, `mmap`, and
  their sub-actors); an event loop's thread is every instance's, so under `io_uring` and
  `libaio`, and any run under `--s3 async` (2026-12-29), the fields are absent. The text's phase line ends `cpu=USER+SYS s`.
- **The bytes made for writes (2026-12-14, brief item 88's stage A4; `DESIGN_REVIEW.md` §3.100,
  "Stage A4, the generator").** `fill` is what aeiou spent making writes' buffers, the bytes
  (the positional payload generated, a declared content copied) and the CPU time, summed over
  the instances: work the application does not do, whose data is already in memory; those of a trace's `submit`
  group with them (2026-12-30, RC4: not under the thread backends). It is made
  before each write's clock starts on every backend, so no op's latency, `io_ns`, or phase time
  holds it; it stays in the instance's thread time, and so in the host's CPU and a phase's wall
  time. A content's whole words written as they are make nothing. ~~The object engine's part
  buffers are filled as they are sent, and not counted.~~ An object's write is no exception
  (2026-12-29, RC3): its bytes are made in the upload's part buffers before its clock
  (`object::make`), every part it fills before the first is sent, and counted here. The text report's line: `write buffers
  made: SIZE in TIME (GB/s a thread)`. Since 2026-12-29 `fill.each` is its histogram, a write.
- **What a load point's run reports (2026-12-04, stage 6 of brief item 83 (i); `DESIGN_REVIEW.md`
  §3.100, P7 (g) and (h), "Stage 6's points").** `identity` gathers in one object what a driver
  compares to know its k runs are one point: the case's workload id (null without a lock), the
  abstract's hash, the demand fingerprint of `result` (`demand_scope` the result's scope; null
  without `demand` statements), the seed, the scale, the hosts, and each state root's manifest
  hash (`state.rs`, the sha256 of the manifest's canonical JSON, read at the run's check).
  Each measured group of a timeline (`timeline.groups`, `spans` until contract 0.36) carries,
  beside its D: `p90_ns`; `p99_c95_ns`, the 95 % upper bound of its p99 (`case::bound_of`), null
  under 299 instances; `late_sum_ns` and `late_share`, the host's lateness (to each op's
  latency's start, the making of its bytes in it) summed and its share of
  D summed; `waited` (2026-12-30, brief item 102), the host's time in its waits for bodies it
  submitted with `join`, which `late_*` leaves out, those ops being on a worker's lane: of each
  wait the host's lateness, counted the same way, on every op of the worker lane whose body ended
  last, the ops it queued behind included, from its submission to its end, summed over the
  instance's waits (never above D), over the instances that waited, `share` their sum's of D
  summed; what the host cost a queue before the submission is not in it. It is reported, no
  constraint reads it, and it judges nothing; null where none waited; and `added`, what each instance took past its D on its lane's demand clock (the
  demand parts of its `compute`s), the latency the storage and the run's order added, null
  outside a timeline. `recompute` sums the recompute parts of the `compute`s planned at or after
  time zero, and counts those that had one. `caches` gives each cache's fill (`{used, entries,
  capacity, bytes}`, `NAME[i]` a member of a counted cache, summed over the copies and hosts the
  result merges) when the walk first issued an op planned at or past W (empty without a
  `window`) and at its end. `floor` copies, for a run of a lock, the ideal-storage D of each
  measured group from the `shape.json` beside the lock (its run of this abstract's hash at these
  replicas), and the α check: the floor at the SLA's percentile against `alpha` (the case's
  `case.toml`) × the threshold (its constraint `result.group.MEASURE.pPP_cCC_s <= T`); neither
  file is in the lock's hash, and the catalog's check holds it in CI, so the run copies it and
  never recomputes it. The shape's floor is at the lock's values: a run with any other value has
  none, null, and the text says which (`floor: none: …`; 2026-12-30, RC4: it was given the lock's). The text report prints the same: each measured group's p90, its p99's
  bound, what it added, and its lateness share; `recompute:`; `caches at W:` and `caches at the
  end:`; and `floor:` with the α check. Token counts of recompute and how often G2 had no room
  ~~need a counter statement in the contract and are deferred (the user, 2026-12-04)~~ are
  the abstract's own `count`s since contract 0.39 (the same day): `counts` gives each `count`'s
  sum from time zero and in the judged window (the text `count NAME:`), and `open` each keyed
  measured group's judged instances nothing closed (the text `measured group NAME: N judged
  instance(s) nothing closed`). A keyed measured group (contract 0.39, V43) is one instance a
  key on a lane: the executor holds its first instance's planned start, launch, and judgment,
  sums the lateness of its instances, and reports it at the end of the one that closes it, D
  from the first's launch, its demand-clock D the walk's over the same span; it is never
  watched by window, its windows having closed before it may.
- **The hosts' facts and the memory block (2026-10-13, `DESIGN_REVIEW.md` §3.74).** `facts` is
  what a host brings (`run::host_facts`): `memory` is `MemTotal`, `cpus` the CPUs this
  process may run on and `cpus_online` the host's, `cgroup_memory_max` the tightest
  `memory.max` of the cgroup v2 hierarchy the process is in (the kernel charges page cache to
  it; null when unlimited), `object_server` and `object_region` the store this host's environment
  names (2026-12-30, RC4: rank 0's report named its own for every host). Every rank sends its
  facts in its `Hello`, and rank 0 prints the servers after the options that differ between hosts
  when they do; it refuses nothing, since hosts may each be given a gateway of one store. `memory` sums the
  hosts' `memory` (null when one is unknown) beside the datasets' projected bytes at the
  run's counts (`project.rs`, the projection `dry-run` prints; under `--subset` the subset's),
  computed after the run so no host waits on it, unless a case's constraint read it before
  (then not again). Files of one size are a product, drawn sizes a walk of every sample, which
  says every 10 s on standard error how far it is (2026-12-30; about 10 s for 10^8 files). They are facts, never judged: whether a ratio
  is enough (MLPerf Storage's 5× rule) is the driving methodology's check, made from this
  document (`PROJECT_BRIEF.md` §8).
- **Which report, on which host.** One host: `result` is the run, `scope` is `run`. Several
  hosts: rank 0 writes the merged report as `result` (`scope: run`) and its own as
  `this_host`; every other rank writes its own (`scope: host`). Each rank writes its own
  `FILE` on its own host; nothing is sent to rank 0 that was not already (§6). The
  verdict's fingerprint is the run's on every rank (`fingerprint_scope: run`), since rank 0
  sends it with the result.
- **A failed run writes the file too.** Any file at `FILE` is removed when the command
  starts, and the document is written whether the run passed or not: `verdict.ok` false
  and `verdict.error` the message the command prints. What is known by then is there: the
  identity from the moment the abstract loads, the checks' results as they pass, `result`
  only when the run itself finished (a fingerprint mismatch has one; an I/O error or a
  refused check has `result: null`). A harness never reads an earlier run's file as this
  run's.
- **A stopped run writes it too (2026-10-15, RC1 review, R47).** Ctrl-C (`SIGINT`) or
  `SIGTERM` is caught (`run::catch_stop_signals`, from the start of `aeiou run`): a watch
  thread tells the coordinator (`Stop` with the reason, §6) and sets the run's abort flag,
  which every actor, loader, barrier wait, and event loop polls; the run ends, its error is
  `interrupted (SIGINT)` (or `SIGTERM`), which is `verdict.error` and the one line on
  stderr, and `aeiou` exits 130 (143). A signal before the coordinator exists (the checks,
  the connect), when nothing polls, writes the report with only `interrupted (SIGINT) before
  the run started` and exits the same way. One that comes after the run and before rank 0's
  verdict fails the run on every host (2026-12-30, RC4: rank 0 passed what it had told the
  others was interrupted); one after the verdict changes nothing. A second signal exits at once, the report
  unwritten. A signal ignored at start (`nohup`, a script's background job) stays ignored.
- **Units and number forms.** Times are integer nanoseconds (`_ns`), sizes bytes, rates
  per second of `elapsed`; `started`, `finished`, and `gap_s` are seconds (`finished` is
  `started` plus the time the host measured on its monotonic clock, 2026-10-15: never before
  `started`, whatever the wall clock or another host's does; of several hosts, rank 0's and
  the namespace manifests' `finished`, which `--max-gap` counts from, is the slowest host's end,
  2026-12-29, RC3: it was rank 0's own). The fingerprint
  and the hashes are hex strings: a 64-bit value is not exact as a JSON number in most
  readers. The nanosecond sums and an unlimited `RLIMIT` (2^64 − 1) are plain integers;
  Python reads them exactly, `jq` before 1.7 and JavaScript round above 2^53.
- **Histograms in full.** `buckets` lists the non-empty buckets as `[lower bound, count]`,
  four per octave; a bucket ends where the next bound of that scale begins (`LatHist` in
  `run.rs`). The quantiles are bucket lower bounds, never over `max_ns` (2026-12-30), as in the text report, which says so (an `emit`'s, which a
  constraint may judge, are the upper: §17), so a tool that wants
  other quantiles or merges runs uses the buckets.
- **Nothing per file.** ~~Created objects are a count; the namespace manifest has the list
  when the namespace records one.~~ *Since 2026-12-14 (2026-12-14, brief item 88's A4, `DESIGN_REVIEW.md` §3.100 "Stage A4, the created paths") a run
  records no created or removed path at all: `input_opens`, `warm_opens`, and
  `objects_created` left the report, the manifest's list and count left it (version 2), and
  what follows here is history.* Each create (an `O_CREAT` open, a `mkdir`, a rename's
  target) and each removal (an `unlink`, an `rmdir`, a rename's source) carries when it
  returned, wall-clock nanoseconds made strictly increasing on each host (`run::stamp`), and a
  path is listed when its latest create is later than its latest removal on any host
  (`run::net`), so a path removed and made again is there and one made and removed is not
  (2026-11-02, `FS_API_SWEEP.md` S-20; removals were subtracted whatever their order, and an
  `rmdir` was never recorded). Across hosts the clocks are compared as they are. `instances` has one entry per actor instance (the
  per-instance elapsed time and take sums); `--report-takes` adds every take as
  `[stall_ns, compute_ns]`, which is steps × instances pairs and is off by default.
- **Outside the run.** The document is built and written after the verdict, so it costs
  the run nothing; the option is not in the coordinator's configuration hash (like
  `--threads`), so one rank may ask for it and another not.
- **The embedded blocks** (`counters`, `io_uring`, `libaio`, `mmap`, `cold`,
  `limits.checked`) are the structs of §4, §8, §9, and §11 as serde writes them; their
  field names are now part of this format.
- **Not in it:** a JSON Schema for the document, and the metrics of §10 (a dry run's; see
  the end of §10). A change that removes or renames a field raises `aeiou_report`.

```
aeiou run --case jpeg-50m --replicas 2 --seed 7 --root DIR --param samples=4000 --param steps=50 --results RESULTS/jpeg
python3 -c 'import json; d = json.load(open("r.json")); print(d["verdict"]["ok"], d["result"]["latency"]["read"]["p99_ns"])'
```

## 13. The `trace` node (2026-10-02)

A captured trace of a real application, executed literally: the dynamic half of the
calibration whose static half is §10 (`DESIGN_REVIEW.md` §3.58; the node was `replay` until
2026-10-02). The application's call sequence, with its threads and its think time, run
through this runner, under a backend of §4, against the same storage as its abstract, so
the two runs' throughput, latencies, and counters compare with the same client program on
both sides. It is never CLOSED (`PROJECT_BRIEF.md` §8), it declares no dataset and no
namespace, and it is one process of the application on one host.

```
strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%process,sync,msync,madvise,munmap,mremap,mlock,mlock2,io_setup,io_submit,io_getevents,io_pgetevents,io_cancel,io_destroy -o trace.txt <command>        # the application
aeiou-trace export trace.txt --root /mnt/data -o app.jsonl                       # prints the sha256
# in the abstract: w.trace("app.jsonl", "<sha256>") in an actor with count=1
aeiou dry-run app.ast.json --replicas 1 --metrics-json node.json     # equals `aeiou-trace metrics trace.txt`
aeiou run app.ast.json --replicas 1 --root /mnt/data --time-scale 0 [--[no-]clean-namespaces]
```

**The file** (`trace.rs`; written by `aeiou-trace export`, `export.rs` since 2026-10-29, `builder/REFERENCE.md` §7). JSON
Lines: a header, then one op per line in the order the calls returned; but since 2026-12-30 (RC7) a
`mkdir`, or an open with `O_CREAT` and `O_EXCL`, that made a path is written before the calls refused
with `EEXIST` for it that returned first, which a replay would have let make it and then failed on
the one that did. Where its lane had a line since, or its directory was made since, those of them
that are still their lane's last are written after it instead, so every lane's lines keep their order.
Since 2027-01-01 (RC10) so is a `rename`, a `mkdir`, or an open with `O_CREAT` and `O_EXCL` or `O_TRUNC` that made a name which others
found (a `stat`, an `access`, an open) before it returned, as a process does that polls for a file handed over by a rename: its line
is before the first of theirs, and the name is the trace's (until then it was taken for the application's data, in no
list, and no tree served the replay). That is so only where nothing of a person's can have been at the name (`empty_at`): a call was told `ENOENT` at it,
or the trace had made it and removed it, or made a directory above it; no call has shown something there since that the trace had not made; and no
rename ever brought such a thing to the name, or to a directory above it. The call that
found it must overlap in time the one that made it, and nothing else lost or in flight may have made it: not in
a set of several nodes, nor by stamps of whole seconds. Otherwise all is as it was: so for an open with `O_CREAT` alone or with `O_APPEND`, which keeps what
it finds, another program's log too. A file that a program the trace does not show puts there after that `ENOENT` is not told from the trace's. And a `stat`, an `access`, or an open that found a
path of the trace's and returned after the call that removed or renamed it, but had begun before that returned (one of several workers that
take files from one queue), is written before that call.
The metrics of the strace keep the order of the returns, so those of such an export can differ from them in the reuse and popularity of a file opened before its rename returned.
Not mended: an `unlink`, an `rmdir`, or a `rename` that returned on the other side of the call it raced
with (a lock file taken and removed by several processes in a loop; two workers that rename one file, where the one refused returned first),
whose replay can fail with `EEXIST` or `ENOENT`; nor a name found and then removed or renamed before the call that made it returned.
Nor the second replay with `--clean-namespaces` of a trace that puts a directory aside, makes it again
with a new name in it, and removes the one put aside (`rmdir bak`: `ENOTEMPTY`), or moves it back after making a
file in it (`EEXIST`): what was below the name before is not known, so that file is not in `creates`. Put the tree
back before the second.

```
{"aeiou_trace":1,"source":"strace","root":"/mnt/data","lanes":4,"lines":390,"opens":49,"creates":[],"notes":{}}
{"lane":0,"t":0,"dur":41200,"op":"open","fd":0,"path":"train/n01/x.JPEG","flags":["RDONLY","CLOEXEC"]}
{"lane":3,"t":70250,"dur":912300,"op":"read","fd":0,"len":131072,"ret":109383}
{"lane":3,"t":990100,"dur":18000,"op":"read","fd":0,"len":131072}
{"lane":0,"t":1011000,"dur":3300,"op":"close","fd":0}
{"lane":2,"t":1200000,"dur":802000,"op":"submit","ops":[{"op":"read","fd":7,"offset":4096,"len":4096,"ret":4096}, …]}
{"lane":1,"t":1300000,"dur":2100,"op":"stat","path":"missing","ret":"ENOENT"}
```

- **A lane is a traced task** (a thread or a process under `strace -f`), numbered in order
  of first op; a task with no op under the root is not a lane. `t` is the call's start in
  nanoseconds from the earliest start of an exported call (the lines are in the order the
  calls returned, so the first line need not have started first), `dur` the call's duration.
- **`fd` is an open id**: the ordinal of the `open` line, through every `dup` and every
  inheritance the exporter resolved. A lane may use an open another lane made.
- **The ops are §2's**, with the schema's field names and enum words (`flags`, `whence`,
  `advice`, `request`), the path relative to the root, and `ret` the traced result: a count
  (absent when zero) or an errno name, which becomes the op's `expect`; a line whose traced
  error does not recur is counted by op and errno and warned of after the run
  (`unreproduced_errors`; "WARNING: N call(s) the trace shows failing succeeded in this run:
  …"), never refused, since the systems under test differ (2026-11-02, `DESIGN_REVIEW.md`
  §3.93 item 5; until then accepted silently, `FS_API_SWEEP.md` S-15). A `read` or `write`
  without `offset` is sequential from the open's position, as the application's call was;
  with one it is positioned. `submit` is an `io_submit`: positioned ops issued together and
  reaped before the lane's next line. `readdir` is one line per listing and its entries
  are not checked. A write moves its traced count (0 when it failed) in the metrics and
  the position it leaves, and is checked as its length when it runs. An `lseek` sets the
  position to what it returned, and a failed one leaves it where it was, as the kernel does
  (2026-10-15, RC1 review: a failed one reset it to 0); the root check places every read by
  the same rule as the walk (`trace::moved`).
- **The exporter resolves a shared position:** a sequential read or write on an open that
  more than one lane used is written positioned at the offset the trace shows it used,
  since the lanes' interleaving decided it; the header's notes count the rewrites
  (`shared_positions_resolved`). An `mmap` of a file range is one positioned `read` of the
  range, marked `"mapped":true` (`mmap_as_read`; the faults inside it are not in an `strace`).
  A mapping may pass its file's end (one rounded to pages, a reservation), so its `ret` stops
  at the size where the trace knows it, the root check holds no input to it, and the run takes
  the bytes there are (2026-12-30: it was held to the whole range); one that gets
  none, its file ending before it, is counted (`mapped_short`) and warned of after the run (2026-12-31, RC8: it was silent;
  one that gets fewer than the trace's is not told from a mapping longer than its file, as `ld.so` makes of a shared library). Calls the schema has
  no op for are dropped and counted by name. ~~A `truncate(2)` by path was one of them~~
  (until 2026-11-02, `DESIGN_REVIEW.md` §3.92): it is a `truncate` line with its `path` and
  `len`, and a `fallocate` carries its `mode` by flag name (`"mode":["KEEP_SIZE","PUNCH_HOLE"]`,
  none for mode 0), a mode with a bit no flag names left out and noted
  (`not_exported:fallocate:mode …`), never written as another. A `renameat2` with `RENAME_NOREPLACE`,
  today's `mv`, is a `rename` line (2026-12-31, RC7: it was left out, and the names it made were taken for
  inputs), but where it was refused for what is there (`EEXIST`, which a plain one would replace) or for the flag
  (`EINVAL`), noted `not_exported:renameat2:RENAME_NOREPLACE refused`; with another flag it is left out and noted (`not_exported:renameat2:…`), and since
  2027-01-01 (RC10) what the trace had made at either name of a `RENAME_EXCHANGE`, or below it, or makes there later, is in `in_doubt` unless both were the trace's, or a call had shown the name there before, an input, which is in no list: the
  other's content, a person's `cur` exchanged with the trace's `cur.new`, may be there on the tree the program left, and `--clean-namespaces` removed it. A
  `link` is left out too (`not_counted:link`): a trace that uses the name it makes, git's, cannot be replayed,
  and the refusal before the gate names the calls. A `symlink` is left out as well, and the replay makes no
  link; what the trace does to the link itself since (a rename of it, its removal, a stat or an access of its name) is
  left out and noted (`not_exported:rename:a symbolic link the trace made`), and a path through it is written as the one
  it led to (`Tracer::through`, 2026-12-31, RC8: `latest`, as trainers keep one, was taken for an input, and the replay
  refused). A copy the kernel makes (`copy_file_range`, `sendfile`, `splice`, `FICLONE`) is left out too, noted by name
  (what a copy is to be in the trace is not decided), so its file is empty in a replay. Where the trace then reads, or
  maps, bytes that only such a copy put in a file the trace made, the header names the file and the call
  (`"unfilled": [{"path", "call"}]`, 2026-12-31, RC8), `export` warns, and `aeiou run` refuses the file
  before any op, and before `--clean-namespaces` removes anything; `aeiou check` and `aeiou dry-run`, whose plan and numbers are the trace's all the same, warn of it; until then a read stopped the run, and a mapped one ended at byte 0 and the run passed. A file of
  v0.10.4 or before has no such list. A call refused (`ENOENT`) for the empty name, either name of a rename too, is on nothing: it is
  left out and noted (`not_exported:mkdir:the empty name`), and not counted by `aeiou-trace metrics` (`not_counted:…`), since
  2026-12-31 (RC9: it was written on the working directory, which the replay of a cmake build then made, and that of an
  `rmdir ""` removed). One with `AT_EMPTY_PATH` is on its descriptor. A `read` or a `write`, a `submit`'s too, that came after the program took `O_DIRECT` off an open
  made with it (`F_SETFL`; GNU `dd oflag=direct`, before a last block that is no multiple of the sector) carries
  `"direct":false` (2026-12-31, RC9: the run stopped at that write, `EINVAL`), and the run, under every API that takes such a trace, takes
  the flag off its descriptor before the first of them (`Built::undirect`), in no op's time and as no op: it is in no count,
  metric, or fingerprint, and `dry-run --emit-trace` writes it again. An op of another lane that the trace has before the
  change may so come after it in the run, and is then buffered. Nothing else of `F_SETFL` is followed (`FS_API_SWEEP.md` S-2):
  an open that `O_DIRECT` is put on is replayed as it was opened, and one it is taken off and put on again is marked nowhere, so a
  write between the two that is no multiple of the sector still stops the run. Under `--cache direct` the mark is not followed. A
  runner of v0.10.5 or before refuses a file that has the mark as it loads it (`unknown field`). Nothing that frees or moves a
  file's space is dropped: the filesystem's work of taking a file's extents apart and
  reclaiming them, deferred, is a load of its own. The runner issues both as the trace made
  them under every API (`truncate` inline under `io_uring`, which has no opcode for a path;
  under `mmap` the mapping of every open of the path the trace holds, in any lane, stops at the
  new size: `Backend::resized` over the files open under `mmap`, `run::Mapped`; until
  2026-11-02 the lane's own files were looked up, which a lane has none of, and a read through
  a mapping made at the old size faulted, `FS_API_SWEEP.md` S-23). A descriptor used
  without the open that made it (held from before `strace` began) gets an open written at its
  first use, `{"op":"open",…,"synthesized":true}`, its flags its use (`RDONLY`, `WRONLY`,
  `RDWR`), its position 0; the header lists each (`"missing_opens":[{"path","lane","first"}]`)
  and `aeiou dry-run` and `aeiou run` say on standard error that the trace is incomplete,
  naming them, and go on (2026-11-02, `DESIGN_REVIEW.md` §3.92; until then the calls on such a
  descriptor were left out of the export silently).
- **`creates`** lists the paths the trace brings into being under the root (an open with
  `CREAT` of a path no call before showed to exist, and the same of a `mkdir`'s path and a
  `rename`'s destination: since 2026-12-30 a file read and then renamed over, an atomic
  replace, is an input and not among them, and the run neither refuses nor removes one an older
  file lists). A call refused because the path was there (`EEXIST`, `EISDIR`, `ETXTBSY`, `ENOTEMPTY`; a
  `mkdir`'s too since 2026-12-31, RC7) shows it, whatever the trace makes there later, and where the
  trace leaves it in doubt the path is not listed: one removed by a call that began before the
  call that made it returned (since 2027-01-01, RC10, not where, as that call began, nothing of a person's can have been there, as said above of a name found early,
  the call that made it cut or refused what it found, and, where that call only was told `ENOENT` before, one that removes or renames the path did not begin before the one that made it: one of several processes that poll for a file, whose `stat` was in flight as it was made, took it off the list). Of several that raced to make a path, those refused, where the call that made it had begun
  before the first of them returned and nothing removed it or a directory above it since, were refused for what it made: it is listed. A `link`, a `chmod`, a
  `chown`, or a `utime` that succeeded shows its path too, though the export leaves the call out.
  ~~A `rename`'s destination is listed.~~ Since 2026-12-31 (`DESIGN_REVIEW.md` §3.58) it is listed only
  where the trace made what it renames, and with a directory each path the trace made below it, under
  the new name; `mv out out.old` of what was there before moves the application's own data, also (since 2027-01-01, RC10) where
  another process's `mkdir out` began after it and returned first, as far as the trace does not show `out` to have been its own before. What a rename
  brought that returned only after the trace had renamed that name on is taken to have gone along, in whatever order renames that overlapped may have been done, so the name it went to is the application's data too, or in doubt as the file brought is; one
  that was refused brought nothing (a worker's that lost a job to another). What the trace had made in a
  directory that it then replaced with its own file or directory stays listed (since 2027-01-01, RC13): a replay
  stopped before that leaves it. That
  destination is in the header's **`moved_to`** instead (absent when there is none): it must not exist
  before the run, and `--clean-namespaces` never removes it. The header's **`marked`** (2027-01-01, RC12; an object log's
  export, absent when there is none) is each prefix the trace put a directory's marker at, an empty object whose key ends
  in `/`, as pyarrow and consoles do: no line puts it, since an op's path has no last `/`, and the check before the gate
  takes a prefix that the trace only lists, with a marker there or below, for none of the application's data. A file exported
  by v0.10.8 or before has the markers as files, which hide what is below them on a store such as MinIO: export the log again.
  The header's **`copied`** (2027-01-01, RC13; an object log's export, absent when there is none) is `{path: request}` of each
  object a copy inside the store made (`CopyObject`, `UploadPartCopy`), which no line makes: the check before the gate refuses a trace
  that comes to one that is not there by then, or that reads past the end of what is, and names the copy. It looks up
  those among the trace's inputs, each once, and no other. A delete of one that is not there is no lack in an object store, which answers
  it as any other, unless the object is an input; under a directory it is. Such an object is put under a data set's root: an output
  namespace's starts empty. A runner of v0.10.9 or before ignores the key.
  The header's **`processes`** (the same day;
  absent where every lane is a process of its own that the trace does not show ending) is each lane's
  `[process, its end in the lines' time or null]`, read by `aeiou-trace digest` and not by a run. Nothing is listed at or below a path the
  trace renamed away and had not made: what was there before is not
  known, and the application may write the same names again. Until
  2026-12-29 an open that failed, with `ENOENT` too, kept the path out.

**Loading.** `aeiou load` reads the node's `file` relative to the document's directory and
refuses it before the gate when its sha256 is not the node's. Open ids must be ordinal; a
use before its open is refused. Every path, in an op or in `creates`, must stay under the
root: an absolute path, a `..` component, or an empty path is refused with its line number
(2026-10-14, RC1 review), so nothing the trace opens, changes, or `--clean-namespaces`
removes is outside `--root` by its name, nor, since 2027-01-01 (RC12), by a symbolic link ("Before the gate", below). The root itself (`.`) may be read (opened without `CREAT` or
`TRUNC`, listed, stat'ed), never changed. The file's shape is checked too, each refusal with
its line number (2026-10-14, RC1 review): a `submit` holds one or more positioned reads and
writes and nothing else (no nested `submit`); a length is not negative; `t` and `dur` are not
negative and their sum fits; a lane is below the header's `lanes`; a position or extent that
would pass the largest file offset, and a use of an open the trace saw fail, are refused.

**The run** (`run.rs`; `uring.rs` under the event-loop backends, since 2026-10-03): one
thread per lane under a blocking backend, one task per lane on the event loop that reached
the node under `io_uring` and `libaio`, joined at the node either way; the lanes'
statistics are the actor's, their created and removed paths the run's. Each lane walks its
lines in order, one op in flight; a `submit` puts its members in flight together (one thread
each under a blocking backend; member tasks on the loop, so they leave in one
`io_uring_enter` or `io_submit`: what the application's `io_submit` did) and settles them in
order. Before each
line the lane issues the **gap** `t − (t_prev + dur_prev)` of its own previous line (its `t`
for the first: a worker that started late starts late) as `compute`, scaled by
`--time-scale` and recorded unscaled; `--time-scale 0` is the storage-bound run, `1` the
application's think time as `strace` saw it (an upper bound, `strace` slows the
application). Two orders cross lanes, both the trace's:

- **The open table.** One slot per open id, filled by the lane that executes the `open`. An
  op waits for the open it names; the last `close` of an id (one close line per descriptor
  the application held) waits until every use of the id before it has completed, then closes
  the descriptor, `close(2)`'s error the line's (NFS reports a deferred ENOSPC, EDQUOT, or EIO
  there; until 2026-11-02 a drop threw it away, `FS_API_SWEEP.md` S-13, as it did for every
  backend's `close`, which now fails the op the same way). A use of the id after its last close
  line, through a descriptor the trace shows no close of (a shell's `echo x > f` duplicates the
  one it opened, closes that, and leaves the copy to the exit) or in flight in another lane as
  the close began, keeps the descriptor: that close returns at once, the last such use closes
  the file, its error the run's, and the peak of open files counts it until then (2026-12-30: the
  close waited for the use after it, on its own lane, for ever). An object is sent by its close,
  so a trace that writes one after its last close line, or never closes it, is refused before
  the gate.
- **Path order.** On a path the trace changes, a changing op (an open with `CREAT` or
  `TRUNC`, a `write`, `truncate`, `ftruncate`, `fallocate`, a `fsync`, `fdatasync`, or `close` of a
  writable open, a `rename` on both its paths, `unlink`, `mkdir`, `rmdir`) waits for every
  earlier op on that path, and a reading op (an open to read, `read`, `fstat`, `stat`,
  `readdir`, `lseek`, `fadvise`, `ioctl`) waits for every earlier changing op on it. Reads
  never wait for reads. An op through an open is on the path it was opened by and, once a
  rename moved its file, on the file's name now (2026-12-30: a log rotated under its writer was
  read by its new name before it was written). Ops on a path the trace never changes carry no wait at all, unless
  below a directory it changes: a `mkdir` that made one, and a `rename` or `rmdir` of one, wait
  for every earlier op below it, and an op that names a path below it waits for the earlier of
  those (since 2026-12-29: an op waited on its own path alone, so a lane created a file in a
  directory another lane had not made yet). Found
  necessary by the first write-then-read trace (a KV cache: a lane opened a chunk another
  lane had not created yet); the design had only the open table.

Every wait is for something earlier in the trace (a close's too, since 2026-12-30), so the lanes cannot deadlock; a wait
checks the run's abort flag every 50 ms (a thread per lane) or parks the lane on its
instance's tables (the event loop, where the tables are
loop-local and lock-free: every lane of an instance is on the loop that reached the node),
and a lane is woken by the op that brings what it waits for and by no other (`waits.rs`,
since 2026-12-30: every op woke every waiting lane, so lanes waiting for one late file cost
each op of the others a wake apiece and slowed the storage's own load).
Waiting time is not recorded (it is not I/O and not compute). Writes carry the payload of
§5 keyed by the path. Every backend of §4 runs a trace; under an event loop the lanes are
tasks, not threads, and the limits of §11 count them as such.

**The fingerprint and the dry run.** Every op of a trace hashes as every op does (§2), with
the enclosing indices plus `[lane, ordinal of the line in its lane]` as its indices (the
members of a `submit` share the line's ordinal), so the fingerprint of a trace node is a
function of the file and `--expect-fingerprint` holds a run to it. `aeiou dry-run` and
`--metrics` walk the file **in its line order**, not lane by lane, each op tagged with its
lane as the metrics' context. So `dry-run --metrics` of an abstract that is one `trace`
node computes the trace's own metrics, and **equals `aeiou-trace metrics` of the strace it
was exported from, row for row,** reuse distance included (both are the trace in
completion order as one instance); no depth is reported (a trace's chains need the
think-time threshold of `aeiou-trace --chain-gap-us`, which the file does not carry).
Checked on traces of this runner under `strace` on `file_per_sample`, `lmcache_local_disk`,
and `diskann_search` (`builder/tests/test_trace.py`): exact, except that under libaio
the strace's metrics count an `io_submit` member when it is reaped and the file counts it
at submission, so the reuse-distance histogram of that pair differs by the reordering
within a round. `dry-run --gpu 0` prints the lines as `app#0 [lane,ordinal] op path`.

**Before the gate.** The run prints each trace (lines, lanes, opens, creates, sha256), then
checks under `--root` (a path under the root of a dataset or namespace given an `--endpoint`
where that places it, as the run issues it; 2026-10-15, RC1 review): every path the trace
reads without creating must exist (but, since 2027-01-01, RC11, a prefix in an object store that it lists, writes a key
below, and below which it reads, stats, and removes nothing it did not write that the trace file shows (the source of a
server-side copy and the keys of a bulk delete are not in it), whether it listed it before its first key, as pyarrow's
writers do, or after: its own keys make it, or its marker of a directory, the header's `marked`; where such a prefix is not there the run prints a WARNING, for what else it held the trace does not
show, and a replay's listing may be shorter; one with a key that is read, or looked at by a `HEAD`, before or without the trace's writing it is
refused as missing, and so is one only listed), a regular file with at least the farthest read's end as
its size (of a read that returned bytes: one that returned 0, past the end, says the file
was no longer; 2026-10-15, RC1 review; nor one that ends within what the trace wrote there, since 2027-01-01, RC11, through an open with `CREAT` of the
file too, as `>>` and Python's `a` append to a log another process follows with `tail -f`; where the trace does not tell
at what offset an append went, the file is held to the read's end less the bytes so appended by then),
under the name it had before the run: a rename takes a path, and what is below a directory,
to its new name, a file the trace made there still its own and an input still looked for where
it was (2026-12-29); every path in `creates` must not exist, which rank
0 alone checks, after its clean, as it alone checks the output namespaces (another host's
check would race that clean; 2026-10-14, RC1 review). `--clean-namespaces`
(rank 0, with the namespaces) removes the `creates` set, ~~last first~~ what is in a directory before the
directory, and nothing else: a
trace's root is the application's own data, which the runner never empties. Before it
(2027-01-01, RC12), on every host, the symbolic links under the root are followed for every path the trace changes (an `unlink`,
`rmdir`, `mkdir`, `truncate`, both names of a `rename`, an open with `CREAT` or `TRUNC` or that is written to) and every path of `creates` that is
there: one that a link puts outside `--root`, or the endpoint of the name it falls under, is refused, by the link and where it leads. `cp -a` copies a
person's `ck -> /scratch/ck` as it is, and a replay on the copy removed the original's checkpoints through it. A link the trace renames is followed at its new name, by the executions after it too: the trace's own
next in a loop, one further on in its actor, and any of another actor. With several hosts every host's links are looked at before rank 0 removes anything. For a replay to write where such a link
leads on purpose, declare a namespace with that directory as its root and give it an `--endpoint`, an empty directory there. A link that
stays inside, a `--root` that is a link itself, a link that is itself renamed or removed, and reads through any link are not refused. Since 2026-12-31 a listed
directory is removed only once it is empty: one that still holds anything not listed stays, and the run is refused
by its name; until then all that was in it went too. Whatever refuses the run for what is under the root is looked for
before the option removes anything (2026-12-31, RC8: the files of `creates` went first, and the run was then refused). A path of `creates`
that is there and is, by where its directory's links lead, what the trace found there under another name, or what a link leads to that the trace goes through
before it makes that (a link of the person's between
the two: `results -> big/results`, a descriptor's name resolved and a rename's as the program gave it) is refused too, with the option and without (2027-01-01, RC12: the option removed it, a
person's results, and the run was then refused for its other name). A path of `moved_to` that exists, or one an older
file lists in `creates` though the trace renames there what was there before the run, is refused with
the option too: after a replay it is the application's data under its new name, and the tree is to be put back as it was
before a second one. One that was there before the trace, which the application's rename replaced and no call showed,
is to be moved aside by hand: the run cannot tell the two apart. Since 2026-12-31 (RC8) neither is a file
an `O_CREAT` open without `O_EXCL` or `O_TRUNC` may have made or found taken for the trace's own where the trace
shows better: one in which that open, or another of the trace, then finds bytes (a read, an `lseek` to the end, an `fstat`, a copy out of it) before
any call shown, or begun and not shown to return, may have put them there (none that is known only to look, at whatever path, a `stat`, an
`access`, an `execve`, nor, since 2027-01-01, RC11, one that maps or frees memory: another rank's import of a module left a log in doubt) was there before, and is in no list; nor
is one the trace wrote to and then showed (a read, an `lseek` to the end, an `fstat`) to end past what it can have written (since
2026-12-31, RC9: a `results.txt` appended to and then searched was in doubt, and no tree served the replay): the
end of its furthest write at an offset and the lengths of all its appends together, which it cannot be longer than in
whatever order those reached it, for two calls in flight at once may be shown in the other, so an append,
a rewrite, and a write past a hole are all within that, and nothing is told of a file the trace has shown
to be its own (what it did not write is then another program's), after any other call that may change the
file (a truncate, an allocate, a copy, an asynchronous write, a write of no bytes; since 2027-01-01, RC11, not by a truncate or an allocate refused
before it began, nor by an `ioctl` known to change nothing, `TCGETS`, `FIOCLEX`, `FIONREAD`, and the like, which bash and perl call before they
read: a person's counter under a lock was in `creates`, and the option removed it), by a write at a position another lane or a
descriptor held from before may have moved or through one whose `O_APPEND` was changed, or in a trace that may not show all (two nodes, lost events, a ring, a hard link, a
mount, a rename left out, a call in flight or killed that writes, an open whose path is not told or is by a link the trace made); and one
found so where the trace may not show what put them there (lost events, a hard link, an `io_uring` under `strace`, a rename left out), or
opened with `O_APPEND`, with nothing to tell by (a file is the trace's own in a directory its `mkdir` made, where a
call found nothing at the file's own path before, and where that open's first `lseek` to the end or `fstat` shows no byte in it: a person's
empty file is then removed by the option; none of the three counts in a capture set of several nodes, after lost events, a mount, an
`io_uring` under `strace`, or a rename left out, nor against bytes then found), is in the header's `in_doubt`, under each name a rename gave it
(a rename of a link the trace made, `ln -sfn`'s, is no such rename since 2027-01-01, RC12, for it brings no file: only what the trace then
makes at the name that link took, where a replay still has what was there, is in doubt, unless the trace had made or been shown that): absent
before a run as those of `creates`, never removed for it, and refused as perhaps the person's own (not with the option where that
empties an output namespace's root it is in, or another trace of the abstract made it). Since 2027-01-02 (RC13) all
that the trace made is there where a rename or a removal by the name of a symbolic link outside the root, which the export leaves out
(its note `renames_and_removals_through_a_link`), may have taken a person's file of one of these names; where that name is under the
root, and so in the export (`renames_and_removals_by_a_link_s_name`), only what is at or below the file's own name, unless a rename by its
own name may have moved it on. Such a link is known from an open, a working directory, the capture's record, or, for a directory outside
every root that a call took something in, the disk at the export, which only ever adds doubt, so an export made elsewhere may list as the
trace's what this one doubts. The refusal names every such path that is there, up to ten. Since 2027-01-01 (RC10) an `io_uring` under
`strace` is a reason for doubt only where it may have done I/O: a ring the kernel polls (`SQPOLL`) or whose flags the trace does not print,
or any ring from the first `io_uring_enter` that submits something, whatever it submits, for that is not shown (libuv, in Node and in
torch's TCPStore, submits `epoll_ctl`s alone unless told otherwise, which its source says and no `strace` does). And where a call showed the
size of a file in doubt (an `lseek` to its end, an `fstat`, a read shorter than it asked for), its writes all appends and none in flight (nor, since 2027-01-01, RC11, returned between that call's start and its end), the header's `in_doubt_sizes`
has the size it had before the first of them, and a run takes a file there of exactly that size for the one the trace found: it appends
to it as the program did, and never removes it. One a replay left is longer, and refused as before; the refusal gives both sizes, and says where a ring can be why. An export of v0.10.4 or
before has both in `creates` (a log appended to was deleted by the option). A trace that removes, renames, or renames
over what it did not make, or writes to it, cuts it, or punches a hole in it (since 2026-12-31, RC8; a
file the header does not list that a `CREAT` open found is one), is run, and `aeiou run` and `aeiou dry-run` say so on standard error, with
how many such paths and the first, and that what the program kept of them first is not kept by a replay, which writes bytes of its own and makes no hard link
(2027-01-01, RC12: after `ln f f.bak; mv n f` the person's bytes were in no file of the replay's tree, and the warning said all went as the program did): a second replay on the same tree does it to what the first left (`rm -rf out.old;
mv out out.old`: the person's own output), as running the program twice would. A file of v0.10.3 or before that left out
`mv`'s renames (`not_exported:renameat2:RENAME_NOREPLACE`) is to be exported again, and the refusal says so in place of
offering the option. **V16:** a
trace with a nonempty `creates` or `moved_to` in an actor template whose resolved instance count exceeds
one is refused (the copies would write the same files);
one with no creates may run in `G` instances, which is `G` clients replaying one
application's sequence against the same files, not a model of `G` ranks. The limits of §11
count a trace's lanes as threads and ~~its peak of open ids~~ the most open ids of each lane,
summed, as files (2026-12-30, RC5: the peak in line order is passed by lanes that run beside one
another; an id another lane closes last counts to the end). The JSON report (§12)
carries `traces: [{file, sha256, lanes, lines, ops, opens, creates, notes}]`.

**Emitted by the dry run (2026-11-01, `DESIGN_REVIEW.md` §3.89 stage 4).** `aeiou dry-run
--emit-trace FILE` (`emit.rs`) writes an abstract's op stream as this file, the run side of
`aeiou-trace compare`: no strace, none of the runner's own I/O, no dataset on disk. A lane is a
context of the metrics walk (§10): an instance's main line, each `parallel` sub-actor (the same
lane at every fork, as a pool thread), each `loader` worker, each lane of a `trace` node,
numbered as their first lines are written. The instances are walked in turn, one op of each per
round (`metrics::interleave`), where the metrics walk takes each instance alone, so the lanes of
instances interleave as instances that run at once would. The clock is the line's ordinal, one
microsecond a line, `dur` 0: compute is not in it. A timeline's op (2026-11-14, brief item 72 (7)
step 5) is written at its planned time in ns, on a lane of its executor lane's (`DryRun::tl_lane`,
from `Vm::next_at`), so a `compute` is a gap a digest reads as think time and the file runs as a
`trace` node as the executor would issue it; the header's `clock` then says so. A file can hold
both clocks when an abstract has a timeline in one actor and not in another. An open is numbered as it is written; an op
on a path names the latest open of it on its own lane, else on the nearest of the contexts that
forked it, ~~else in its instance~~ never a sibling lane's (2026-12-30, RC5: a lane beside one
that had opened the file again closed that one's). A read or write
that names its offset is written with it, one that does not without (but on an open with
`APPEND` every one with the offset the walk put it at, as `export` writes a real trace's: a line
without one is read at the open's position, and an append goes to the file's end; 2026-12-30,
RC5: the file's digest counted appends from byte 0), and an `lseek` with the
position it sets as its `ret` (the VM's `Op.bytes` of an `lseek`, not hashed, since this),
so the file's positions are the VM's. Every op is written as succeeding. The header is the
file's with `source: dry-run` and the dry run's `abstract`, `sha256`, `seed`, `gpus`,
`fingerprint`, and `order`, `aeiou_trace` its first key (the tools know a trace file by it);
the digest keeps `dry-run` as its source and copies the rest into its `metrics`, so `compare
--self` checks it as a dry run's metrics document. At one instance the digest's numbers are
`dry-run --metrics-json`'s except fan-out and depth (a file has no forks) and a run the end
of a `parallel` closes in the walk and the next fork continues on its lane (`faiss_ivf_ondisk`:
one of 2,561); checked 2026-11-01 on every example and unsettled case at its first GPU count
but three full-scale LMCache ones (gigabytes of lines), and loaded as a `trace` node whose dry
run measures the same (`tests/emit.rs`). At more instances the order differs from the walk's
and so does the reuse distance, as the trace of instances at once would. A lane's `close` of a file it inherited is a close line of its opener's id, which stays open to
the opener's own (2026-12-30, RC5: the second such close ended the emission).

**Not built.** ~~Traces under the event-loop backends;~~ (built 2026-10-03) a recorded wait
time per lane; a cap on the file (a million lines is about 64 MiB of parsed ops, held in
memory).

### The capture's text and its `aeiou_` records (2026-11-04)

The trace an `aeiou-trace capture` writes (`trace.txt`) is strace's text, `-f -ttt -T -y`,
extended by records strace never prints (`DESIGN_REVIEW.md` §3.98), so the strace source's
trace is a subset of the eBPF source's and every reader takes either. A trace that holds them
begins with a header line every strace reader skips:

```
0 1762250000.000000 --- aeiou: trace format 1, records aeiou_uring_sqe aeiou_uring_cqe ---
```

A record keeps strace's line form, `TID TIME NAME(ARGS) = RET`, with no `<duration>` but for
`aeiou_fault`'s; its name
begins `aeiou_`; every argument is `key=value`, in the order the record kind gives, never read by
position; a value is an integer, a hexadecimal `0x...`, a flag set as strace prints one
(`O_RDONLY|O_CLOEXEC`), a C-escaped quoted string, a descriptor as `-y` prints it (`7</d/a>`,
`AT_FDCWD</w>`), or `?` for what the trace cannot know. A reader skips a record of a kind it
does not know, noted by name (`not_counted:aeiou_KIND`), and notes a header of a format newer
than its own (`trace_format_newer`). Format 1's kinds, written by the eBPF source when the
kernel has `io_uring`'s tracepoints (`capture.json`'s `uring`):

```
TID TIME aeiou_uring_sqe(ring=R, id=N, op=IORING_OP_NAME, FIELDS..., user_data=0xU[, sqe_flags=IOSQE_CQE_SKIP_SUCCESS]) = 0
TID TIME aeiou_uring_cqe(ring=R, id=N, user_data=0xU, flags=IORING_CQE_F_...) = RES
```

- `ring` is the ring's descriptor (`io_uring_setup`'s result), `?` for a ring whose setup the
  trace did not see. `id` pairs a completion with its submission: a number the converter
  gives a request while it is in flight, the smallest free, and frees at its last completion
  (one without `IORING_CQE_F_MORE`); the kernel's address of the request is never printed, and
  `user_data` (the application's, often reused) does not pair them. `sqe_flags` is there for a
  read or a write of a file that asked for no completion where it succeeds: with none, the
  readers count nothing of it, and the capture is not complete (since 2026-12-31).
- A submission is the thread's that submitted it: the caller of `io_uring_enter`, or under
  SQPOLL the kernel's submission thread, which the trace shows no fork of
  (`threads_without_clone`). A completion is printed under its submission's thread, whatever
  thread or interrupt posted it. `RES` is the result, an error as strace prints one
  (`-1 EIO (Input/output error)`), an open's descriptor with its path (`7</d/a>`).
- `FIELDS` by operation: reads and writes (`READ`, `WRITE`, `READ_FIXED`, `WRITE_FIXED`,
  `READ_MULTISHOT`, `READV`, `WRITEV`, `READV_FIXED`, `WRITEV_FIXED`) the file, `off=` (-1: the
  file's position, which the kernel reads and moves), and `len=` bytes or, vectored, `iovcnt=`
  buffers (their lengths not copied), then `rw_flags=` when any; `OPENAT` and `OPENAT2`
  `dirfd=`, `path=` (copied from the kernel's), `flags=`, `mode=` when the open can create, and
  `file_slot=` for an open into the ring's table (`OPENAT2` also `resolve=`); `CLOSE` the file
  or `file_slot=`; `FSYNC` the file and `fsync_flags=`; `STATX` `dirfd=`, `path=`, `flags=`,
  `mask=`; any other operation that takes a file the file alone, and one that takes none
  nothing more.
- The file is `fd=` the descriptor, or for a registered file (`IOSQE_FIXED_FILE`) `fixed=` its
  index with the path it was registered with, after `fd=` the descriptor it was registered
  from when there was one (`io_uring_register`'s `IORING_REGISTER_FILES`, `_FILES2`,
  `_FILES_UPDATE`, `_FILES_UPDATE2`, at most 1,024 descriptors a call; an open into a slot
  fills it). A slot the trace cannot name (an `IORING_OP_FILES_UPDATE` or a file passed by
  `IORING_OP_MSG_RING`, whose descriptors are not recorded; a registration by a ring's registered
  index in a thread that may have several; an open, an accept, or a close of the slot in flight,
  to any request but those of its own chain, and to all of them, until the slot is filled afresh,
  where anything else changed it meanwhile) is
  the index alone, never the file before, and a read or a write of it makes the capture
  incomplete.

The readers (`metrics`, `export`, `digest`) count a read or write at its completion with the
bytes it moved, at its offset (or the file's position, moved by it), its size the length asked
(a vectored one's its result); the reads and writes a thread submits between its other lines
(one `io_uring_enter`'s) are one fan-out, exported as one `submit` line, as an `io_submit`'s
(a request at the position as the sequential `read` or `write` it is; a vectored one and a
multishot's are left out of the export and noted). An open, a close, an fsync, and a statx count
as the calls they do (a statx of a descriptor an `fstat`); an open into a slot is noted
(`uring_direct_opens_not_counted`), and any other operation by name
(`not_counted:aeiou_uring_sqe:IORING_OP_NAME`) when its file is under a root, and always for one
on paths the record does not hold (`RENAMEAT`, `UNLINKAT`, `MKDIRAT`, `SYMLINKAT`, `LINKAT`,
`SETXATTR`, `GETXATTR`). A completion of no submission the trace shows is noted
(`uring_completions_without_submission`), a request never completed is taken as complete
(`uring_results_assumed_complete`). With the records an `io_uring_setup` is no longer noted.

Faults on mappings of files (2026-11-04, `DESIGN_REVIEW.md` §3.98 "Phase 4 step 2"), written by
the eBPF source when the kernel can attach to `handle_mm_fault` (`capture.json`'s `faults`; the
header's records then end `aeiou_fault`):

```
TID TIME aeiou_fault(path="P", off=N, stride=S, count=C, major=M, write=0|1, in_call=0|1, page=B, span_ns=T, gap_max_ns=G, addr=0xA) = 0 <DUR>
```

- One record is a run: a thread's `count` faults on one file (`path`, absolute, the mapping's
  its address was in, from the process's `mmap`s, `munmap`s, and `mremap`s), all loads or all
  stores (`write`), all from the application's own instructions or all inside a call's copy of
  a mapped buffer (`in_call`), the first at the file offset `off` (the page's, from the
  kernel's mapping), each after the one before by `stride` bytes (0 for a run of one;
  negative going down), none starting more than the capture's `--fault-gap` after the one
  before ended. `TIME` is the first fault's start; the line is written when the run ends (at
  the thread's next record of another kind, a loss, or once the gap has passed), so it can
  follow other threads' lines stamped later, never its own thread's.
- `major` the faults that read the disk; `page` the page size; `span_ns` from the first
  fault's start to the last's end; `gap_max_ns` the longest quiet time between two of its
  faults (one's end to the next's start); `<DUR>` the time its faults took, a retried fault's
  attempts summed; `addr` the first fault's address, for a person.
- A fault maps the whole folio its page is in (up to 2 MiB, as the file happened to be cached),
  so a run is where touches began, at the granularity the kernel mapped; the pages each fault
  mapped are not recorded (brief item 67).
- A capture whose `fault-around` check was waived (a first touch may not fault: the kernel
  mapped the pages beside a faulting one) has the line
  `0 TIME --- aeiou: faults: a first touch of a page may not fault (the capture's fault-around check was waived) ---`
  after the header, noted as `faults_first_touch_unseen`; one whose check passed at its start
  and failed when taken again at the command's end (the host's setting changed during the
  capture: `DESIGN_REVIEW.md` §3.98 "Phase 4 step 2", found in CI 2026-11-05) has the same line
  with its reason, `(the capture's fault-around check passed at its start and failed at its end:
  the host's fault-around changed during the capture)`. A reader takes either from the prefix.

`metrics` counts the runs on files under a root apart from the calls, in the document's
`faults` (`faults`, `major`, `write`, `in_call`, `runs`, `bytes` the faults' pages, `run_bytes`
each run's span `|stride|·(count−1)+page`, `run_faults`, `stride` by the faults after a run's
first, `quiet_us` between a thread's runs on a file), with the note `faults_kernel_observed`;
`export` keeps a mapping as one read of its range (`mmap_as_read`) and notes the faults it does
not replay (`faults_not_replayed`; replaying them is brief item 65).

libaio's completions (2026-11-04, `DESIGN_REVIEW.md` §3.98 "Phase 4 step 3"), written by the
eBPF source when the kernel's BTF has `aio_prep_rw`, where each request is prepared, and
`aio_complete` or, failing it, `aio_complete_rw` (`capture.json`'s `aio`, `completions_at`
naming which; the header's records then end `aeiou_aio_issue aeiou_aio_complete`):

```
TID TIME aeiou_aio_issue(ctx=0xC, id=N, member=M) = 0
TID TIME aeiou_aio_complete(ctx=0xC, id=N, data=0xD, in_submit=0|1) = RES
```

- After an `io_submit`'s line, one `aeiou_aio_issue` for each request the call took (its first
  `ret`) that a completion will come for, stamped with the call's start: `ctx` the context,
  as the line prints it; `member` the request's place in the line's array (a vectored request,
  which the line leaves out, has none; nor does one past those the probe copied: 7,920 of one
  call since 2026-12-29, 32 before); `id` a
  number the converter gives the request while it is in flight, from the pool `io_uring`'s
  requests take theirs from, paired with its completion by the kernel's request (never
  printed). Under `aio_complete_rw` only reads and writes wait for one; a poll never does.
- `aeiou_aio_complete` is printed under the submitting thread, whoever posted it, at the time
  the kernel posted the result to the context's ring (`aio_complete`: the later of the
  request's completion and the end of its submission; `aio_complete_rw`: its completion);
  `data` the request's `aio_data`; `in_submit=1` for one posted before the `io_submit` that took
  it returned (a buffered request completes inside the call), written after that call's issue
  records, so its time can be earlier than the line before it; `RES` the result, an error as
  strace prints one.

With these records the readers count a read or a write at its completion with the bytes it
moved, paired through its issue's `id` (not by `aio_data`, which applications reuse);
`io_getevents` only collects. A completion inside its call is noted
(`aio_completed_in_submit`), completions beyond the results calls collected
(`aio_completed_never_reaped`: read from the ring in user space), and a request with no
completion is taken as complete (`aio_results_assumed_complete`). The export's `submit` members
carry their completions' results. A trace without them is read as strace's.

POSIX AIO (2026-11-05, `DESIGN_REVIEW.md` §3.98 "Phase 4 step 4"), written by the eBPF source
running as root (a uprobe needs `CAP_SYS_ADMIN`; brief item 68) when the C library it runs on
exports glibc's functions (`capture.json`'s `posix_aio`, its
`libraries` the files probed; the header's records then end `aeiou_aio_read aeiou_aio_write
aeiou_aio_fsync aeiou_lio_listio aeiou_aio_serve aeiou_aio_suspend aeiou_aio_return
aeiou_aio_cancel aeiou_aio_refused`):

```
TID TIME aeiou_aio_read(id=N, aiocb=0xA, fd=F, off=O, len=L, notify=K) = 0
TID TIME aeiou_aio_write(id=N, aiocb=0xA, fd=F, off=O, len=L, notify=K) = 0
TID TIME aeiou_aio_fsync(id=N, aiocb=0xA, fd=F, op=O_SYNC|O_DSYNC, notify=K) = 0
TID TIME aeiou_lio_listio(mode=LIO_WAIT|LIO_NOWAIT, list=[{id=N, aiocb=0xA, op=LIO_READ|LIO_WRITE, fd=F, off=O, len=L, notify=K}, ...], nent=E) = 0
TID TIME aeiou_aio_refused(id=N) = -1
HID TIME aeiou_aio_serve(id=N) = 0
TID TIME aeiou_aio_suspend(ids=[N, ...], timeout=NULL|{tv_sec=S, tv_nsec=NS}) = RET <DUR>
TID TIME aeiou_aio_return(id=N) = RES
TID TIME aeiou_aio_cancel(fd=F, aiocb=0xA|NULL, canceled=[N, ...]) = RET (AIO_CANCELED|AIO_NOTCANCELED|AIO_ALLDONE) <DUR>
```

- An issue is written at its function's entry (a helper may serve the request before the
  function returns), `id` a number from the pool `io_uring`'s and libaio's requests take theirs
  from, held while the request is in flight; `aiocb` the application's `struct aiocb`, unique
  while its request is in flight; `notify` its `sigev_notify` (`SIGEV_NONE`, `SIGEV_SIGNAL`,
  `SIGEV_THREAD`, `SIGEV_THREAD_ID`). A `lio_listio`'s null and `LIO_NOP` entries are left out
  of its list, `nent` the count it was given; its members past the 32nd are not copied (since
  2026-12-29 counted, `conversion.array_elements_not_copied`, and the capture not `complete`).
  `aeiou_aio_refused` follows an issue glibc returned -1 for (it could not queue it).
- `aeiou_aio_serve`, under the glibc helper thread `HID`, comes just before the line of its call
  that serves request `N`: a `pread64` or `pwrite64` of the request's descriptor, buffer,
  length, and offset (the earliest issued when several match, counted
  `conversion.posix_aio_ambiguous`), after an `EINTR` the same call again, after an `ESPIPE` a
  `read` or `write` at no offset, an `fsync` (`O_SYNC`) or `fdatasync` (`O_DSYNC`) of the
  descriptor. The call's line is as strace prints it.
- `aeiou_aio_suspend`, `aeiou_aio_return`, and `aeiou_aio_cancel` are written at their return,
  stamped with their call's start; `ids` the requests in flight of the list, `canceled` those of
  the descriptor (or the one `aiocb`) no helper had taken, done. A request is done at its
  `aeiou_aio_return`, when its `aiocb` is issued again (`posix_aio_never_collected` if it was
  served), or at the end.

With these records the readers count a read or a write once, in the issuing thread, when the
helper's call its `aeiou_aio_serve` names returns, with the bytes it moved (an `O_APPEND` write
at the file's known end), and an fsync as the issuer's call; the helper's call is not counted
again, and one interrupted waits for the next. Each issue's data requests are a fan-out, and,
exported, a `submit` in the issuer's lane, its members' results the helper's calls', a request
refused, canceled, or never served left out of it (`not_exported:posix_aio:WHY`, and the
`submit` with it when none is left), since it moved no bytes. Notes:
`posix_aio_refused`, `posix_aio_canceled`, `posix_aio_never_served` (not counted),
`posix_aio_never_collected`. A trace without the records is read as strace's: the helper's
calls are its own.

## 14. The option layers (2026-10-04)

Every option of every subcommand is resolved through four layers, a higher one replacing a
lower one's value (`options.rs`; the reasoning is `DESIGN_REVIEW.md` §3.60):

1. the command line;
2. the environment: `AEIOU_<FLAG>`, the long flag upper-cased with `_` for `-`
   (`AEIOU_RANK`, `AEIOU_BUFFER_MIB`); booleans take `true`/`false` (also `1`/`0`,
   `yes`/`no`, `on`/`off`);
3. the config file: TOML, named by `--config FILE` or `$AEIOU_CONFIG`, **never searched for**
   (no working directory, home, or XDG path: a file nobody remembers is how two hosts of one
   run come to differ); one table per subcommand, keys spelled as the long flags:

   ```toml
   [run]
   root = "/mnt/sut"
   threads = 8
   buffer-mib = 16
   require-cold = true

   [datagen]
   root = "/mnt/sut"
   ```

   A key at the top level, an unknown key, or a key that is another subcommand's option is
   refused.
4. the compiled default.

**Two kinds of option.** A *fixed* option is the command line's alone, and the environment
and the file are refused when they name it: nothing the fingerprint, a dataset id, or a safety
check depends on may come from a layer the command line does not show. For `run` these are
the abstract, the case and its options (`--case`, `--case-file`, `--case-run`, `--workloads`, `--expect-case-sha`,
`--expect-workload-id`), `--replicas`, `--seed`, `--param`, `--params-file`, `--subset`, `--posix`, `--cache`, `--s3`,
`--expect-fingerprint`, `--expect-demand`, `--expect-dataset-id`, `--clean-namespaces`, `--ignore-limits`, `--ignore-space`, `--hook`; for
`datagen` the abstract, the case and its options, `--replicas`, `--seed`, `--param`, `--params-file`, `--dedupe`, `--compress`,
`--dataset` (the payload is part of what the run compares), `--ignore-space` (a safety check),
and `--resume`, `--grow`, `--shrink`, `--settle`; for `dry-run` the identity and
the output and metrics flags. A *layered* option may come from any layer: for `run` `--root`, `--endpoint`,
`--threads`, `--buffer-mib`, `--write-compress`, `--time-scale`, the io_uring, libaio, and
mmap knobs, `--object-threads`, `--object-part-mib`, `--rank`, `--ranks`, `--coordinator`, `--rank-rotate`, `--max-gap`,
`--require-cold`, `--drop-caches`, `--on-certain-failure`, `--lag-ceiling`, `--stale-window`, `--results`, `--series`, `--report-takes`; for `datagen` `--root`, `--endpoint`,
`--writers`, `--object-threads`, `--progress-secs`, `--rank`, `--ranks`, `--coordinator`; for `dry-run` `--threads` and `--ranks`. `--rank` from the environment is
the case the layers exist for: a launcher sets `AEIOU_RANK` from its own rank variable and
the same command line runs on every host. ("Replace" is the only merge rule: `--endpoint`, the one
list, is replaced whole by a higher layer's, whitespace-separated in `AEIOU_ENDPOINT` and an
array of strings in the file.) `--root` is required from some layer; what no layer supplies is
listed with everything else the command lacks, in one message (§15). `datagen --resume`,
`--grow`, `--shrink`, and `--settle` take the place from the manifest (§5): `--root` or
`--endpoint` on their command line is a usage error, but the environment's or the file's is
passed over with a warning in the block (2026-10-14), so one `[datagen]` table serves a fresh
datagen and the changes of the dataset it wrote. Likewise a knob the run cannot use
(2026-10-15, RC1 review): `--threads` under a thread-per-actor API, the io_uring knobs
without a ring, `--aio-depth` without libaio, the mmap knobs without `mmap`, every POSIX knob
when every name is `s3`, and `--object-threads`, `--object-part-mib` with no name in an
object store, are refused from the command line (they would change nothing) but passed over
from the environment or the file with a warning, `--threads from config /etc/aeiou.toml is
not used: this run has one thread per actor`, and leave the block and the report's
`layers`: the one file for a cluster may carry every backend's knobs, and was refused for
every `sync` abstract before. What an option needs beside it (`--series` its `--results`,
`--sqpoll-shared` its `--sqpoll`) is asked of one from the environment or the file only once it
was not passed over. The same rule, since 2026-12-29 (RC3), holds an option that would change
nothing of this abstract: `--series`, `--lag-ceiling`, and `--on-certain-failure` with no
timeline, `--stale-window` with none of `order: run` (a lock's stays, out of the workload id),
`--max-gap` with no input namespace, and a `--write-compress` above 1 that no written byte
follows; and, the command line's alone, `--expect-dataset-id` with no dataset and `dry-run`'s
`--instances` with no measured group in a timeline, refused. `--defer-taskrun` against `--sqpoll` is checked after that.

Two identity options that change nothing are taken at the value that says so, with a warning, so
the workload keeps one id (2026-12-30, RC5): `--time-scale` of an abstract with no `compute` and no
`trace` is the default's (`--time-scale 0` is given to any abstract, to run its I/O back to back),
and `--rank-rotate` is taken modulo the ranks. A lock's own value is the lock's, and is left.

**Values.** An empty value from the environment or the file (`AEIOU_ROOT=`, `root = ""`,
`AEIOU_CONFIG=`) is a usage error naming the variable or key, as `--root ""` is clap's; an
empty root had been the working directory. Arguments and variables are read as the process
has them (`args_os`, `vars_os`): a variable that is not UTF-8, ours or anyone's, had panicked
every subcommand (exit 101); now a path takes the bytes as they are, and text that is not
UTF-8 is a usage error naming the argument or the variable. A config value of the wrong type
is named as TOML has it, `expected an integer, got the string "3"`. A default the program
resolves is shown in the block as what it comes to (`writers = 20 (all cores)`, `threads =
one per actor`, `aio-depth = 256` under libaio, `object-threads = 2`); `layers` keeps `null`.

**Negation: `--[no-]x`.** Every boolean of every subcommand has a negation: `--x` turns it
on, `--no-x` turns it off, the last one on the line wins, so the command line can turn off
what the file turned on, and a wrapper script can append to a line it did not write. The
help shows the pair as one row, `--[no-]x`, the notation git's documentation uses, and says
so once at its foot; the brackets typed literally are explained rather than parsed. (Built
first the same day as `--x`/`--x=false`, replaced with the twin form at the user's
preference: one spelling, one row, and the regularity visible.) In the environment and the
file a boolean is a value, `true` or `false` under its own name; a `no-x` key or an
`AEIOU_NO_X` variable is refused with the spelling to use, so the double negative
`no-require-cold = true` cannot be written. The layered booleans are `--sqpoll-shared`,
`--defer-taskrun`, `--coop-taskrun`, `--require-cold`, `--drop-caches`, `--report-takes`;
the fixed ones, `--clean-namespaces`, `--ignore-limits`, `--ignore-space`, and dry-run's `--metrics`, have the
negation too, for the regularity (nothing below the command line can turn them on), and
their `AEIOU_NO_X` or `no-x` is refused as the command line's alone (`--no-x` there), never
pointed at an `AEIOU_X=false` that would be refused in turn. Their
cross-checks (`--sqpoll-shared` needs `--sqpoll`, `--defer-taskrun` excludes it,
`--report-takes` and `--series` need `--results`) are made on the resolved values, since the two sides
may come from different layers. Clap renders the row from a long name spelled `[no-]x` with
`x` as its alias and a hidden `--no-x` twin that overrides it, so the column alignment is
clap's own; `tests/options.rs` checks that every group's descriptions start in one column,
which holds while no `--[no-]` name is the longest of its group.

**The block.** Every invocation prints, after the `abstract` line, one line per option with
its value in effect and its source, fixed options first, the config file last, then any
warning, then an empty line (there is no `--show-config`: the block is always there):

```
options (cli > env > config > default)
  abstract = ../workloads/input-pipeline/map/file-per-sample/file_per_sample.ast.json   [cli]
  param = samples=4000 steps=50                              [cli]
  params-file = none                                         [default]
  gpus = 8                                                   [cli]
  seed = 1                                                   [cli]
  posix = the abstract's                                     [default]
  cache = the abstract's                                     [default]
  s3 = the abstract's                                        [default]
  …
  root = /mnt/sut                                            [config /etc/aeiou.toml]
  threads = 8                                                [env AEIOU_THREADS]
  buffer-mib = 16                                            [config /etc/aeiou.toml]
  …
  rank = 2                                                   [env AEIOU_RANK]
  …
  config = /etc/aeiou.toml (sha256 68468a873b884760…)       [env AEIOU_CONFIG]
  WARNING: AEIOU_BOGUS is set and is no option of any subcommand; ignored
```

An identity option whose value is the use case's lock's, no layer giving one (§17), shows
`[case NAME]` (RC2 review, 2026-12-29: `[cli]`, or `[default]` for a layered one).

A refusal or cross-check of a layered option says which layer set it when that was not the
command line: `--aio-depth 0: a context needs room for a request (--aio-depth from config
/etc/aeiou.toml)`, `--rank 3 of --ranks 2: … (--rank from env AEIOU_RANK)`; a value the
user typed gets no suffix. `--root` missing from every layer names the three places it may be
given, and the usage lines of `run` and `datagen` show it as required. The checks made during
the run (`--max-gap` exceeded, `--require-cold` refusing a warm host, the limits that
`--ignore-limits` would start over) name the flag only; its source is in the block printed
above them. An `AEIOU_*` that is no option of any subcommand warns (`AEIOU_CONFIG`, `AEIOU_SCHEMA_DIR`,
`AEIOU_RUNNER`, `AEIOU_RSH`, the coordinator's test hooks `AEIOU_COORD_HEARTBEAT_MS` and `AEIOU_COORD_MAX_FRAME` (§6), and the Rust tests' `AEIOU_KEEP_TEST_DIRS` (keep each test's scratch directory, which is otherwise removed when the test ends or panics) are the family's own and do not); one that is another
subcommand's option is left alone. `aeiou check` prints the block too (its files and the
config file), so CI's diff of its output against `schema/check.py` skips past the first
empty line. `aeiou-datagen` resolves `--root`, `--endpoint`, `--writers`, `--rank`, `--ranks`, and `--coordinator` through the same layers
(`builder/aeiou/options.py`, the `[datagen]` table) and prints the same block.

**The record.** `aeiou run` writes the block to the report as `layers` (§12: the config
file's path and sha256, the environment variables that contributed, every option with its
value and source), sends it in `Hello`, and, on rank 0 of several hosts, records every host's
as `hosts` and prints the options whose values differ between them after the gate (§6). The
most likely way a layer goes wrong across hosts is ssh itself: a non-interactive shell does
not read the profile an interactive one does, so a variable set in the operator's terminal is
absent on the remote hosts. Under `aeiou-launch` every host's block arrives with its rank
prefix, and the differences table shows the rest.

**Tests.** `options.rs` (precedence, the negation, the refusals, typed values, empty and
non-UTF-8 values, the knobs passed over, the differences), `tests/options.rs` through the
binary (every subcommand's block, the layers, the refusals, the knobs passed over, odd values
and the defaults in effect, the report's `layers`, two ranks with a differing `--buffer-mib` and the named
identity refusal, the `--[no-]x` help rows and their alignment, `--x --no-x` both ways, the
notation typed literally), and `main.rs`'s check that `options::ALL_OPTIONS` is the set of clap
definitions; `builder/tests/test_options.py` for the Python mirror and `aeiou-datagen`.

## 15. Usage errors: one frame for the suite (2026-10-04)

A wrong command line is reported the same way by every tool of the suite, the four
subcommands of `aeiou`, `aeiou-build`, `aeiou-params`, `aeiou-datagen`, `aeiou-trace`, and
`aeiou-launch`, whether the mistake was found by the Rust parser, the Python parser, or the
tool itself (`usage.rs`; `builder/aeiou/usage.py` is its mirror; the reasoning is
`DESIGN_REVIEW.md` §3.61):

```
$ aeiou datagen
aeiou datagen: the following required arguments were not provided:
  <ABSTRACT_PATH>  the abstract (`.ast.json`, written by aeiou-build from a builder script)
  --root <DIR>     directory the abstract's paths are relative to
                   (also $AEIOU_ROOT, or `root` in the [datagen] table of the config file)

Usage: aeiou datagen [OPTIONS] --root <DIR> <ABSTRACT_PATH>
       (--root may also come from $AEIOU_ROOT or `root` in the [datagen] table of the config file)

For more information, try 'aeiou datagen --help'.
```

**The frame.** The command as typed (`aeiou datagen`, `aeiou-params npz`), a colon, the
message; an empty line; the usage line, the same one `--help` shows; an empty line; the
pointer to the help, naming the command. The exit status is 2, the parsers' own convention.
A failure during the work, after the command line was accepted (a dataset manifest that does
not match, a namespace that is not empty, an abstract that is JSON but invalid), is one line,
`aeiou run: message`, with status 1; the commands that work through a list (`aeiou check`,
`aeiou-build`, `aeiou-params check`) print `ok`/`FAIL` per item and exit 1 if any failed.
`aeiou-params npz` exits 1, not 2, when the archives differ from the abstract's defaults, so
that 2 means a usage error everywhere (changed from 2 the same day).

**Everything missing, at once.** A requirement is never reported alone. The command collects
every argument it still lacks and lists them together, so the next attempt is the last one;
give one of them and the list shrinks by exactly that line. The list is made after the
option layers resolve (§14), so `--root` supplied by `AEIOU_ROOT` or the config file is not
missing; an item that may come from a lower layer says so on its second line. What the
options in effect make required joins the list with the reason, and the layer that set the
condition when it was not the command line: `--coordinator <HOST:PORT>` with `--ranks` above
1, `--results <PREFIX>` with `--report-takes` or `--series`, `--sqpoll <IDLE_MS>` with
`--sqpoll-shared`; `aeiou-trace metrics` lists `--root <DIR>` once it has read the first
line and found an strace rather than an exported trace file. At the parsers' level nothing is
required any more: the positionals and `--replicas` are optional to clap and argparse, and the
usage lines say what is required (`override_usage`, an explicit `usage=`), so the parsers
never report one requirement ahead of the others.

**What is a usage error.** The parser's own: an unknown flag, a value that does not parse, a
missing value (clap's text, reframed: `error:` becomes the command's name, the pointer names
the command, and the usage line is put in where clap leaves it out; argparse's text, through
`usage.Parser.error`). A missing requirement. Options that exclude each other or that the
backend in effect cannot take (the `run` checks of §8, §9, with the layer that set them). A
value the environment or the config file supplies that is refused or does not parse (§14). A
path given for the abstract that is not one: a builder script (`x.py: a builder script, not
an abstract; aeiou-build x.py writes the abstracts it authors ... and those are what the
runner takes`), a file that does not exist (with `an abstract is the .ast.json file
aeiou-build writes from a builder script` when the path does not end in `.json`), a file that
is not JSON (`not an abstract (expected value at line 1 column 1)`). An abstract that is JSON
and fails validation is a failure of the work. `aeiou-build` given an `.ast.json` says the
converse per script, as a `FAIL` line.

**An output that is an input (2026-12-30, RC5 review).** A file a command is to write that is
one it reads (the abstract, the lock, a parameter file, the config file, the trace, an answers
file it replays, a shard, a case's fragment), or another it writes, is refused before any is
written, both named: `-o t.txt: the same file as the trace t.txt`. Files are compared by device
and inode, so a link is the file it leads to; a device (`/dev/null`) is never refused
(`saved::apart`; `usage.apart` for the Python tools). `aeiou-params lock` rewrites the case's
lock and an interview its answers file by design. `aeiou-build` knows the names it writes once a
script ran, so it says this per script, as a `FAIL` line.

**The help, too.** `usage.Parser` dresses argparse in the runner's look so `--help` reads the
same across the suite: the description first, then `Usage:`, `Arguments:` and `Options:`,
every value as `<METAVAR>`, an option's names before its value (`-o, --out <FILE>`),
`-h, --help  Print help` and `-V, --version  Print version` last, at most 120 columns. A
subcommand's one-line help is also its own `--help`'s description, as clap's `about` is both.
`aeiou-launch`, a shell script, prints the same frame and a help page by hand.

**A reader that goes away (2026-10-15, RC1 review).** `aeiou check ... | head -1`: once
standard output's pipe refuses a write (EPIPE), the runner drops that write and every later
one, says nothing, and goes on to the end of the work, so a run still measures, checks, and
writes its JSON report with no error from the pipe; it then exits 141 (128 + `SIGPIPE`,
what the shell shows for a tool that signal stopped) unless the work itself failed, whose
status and message stand. Every subcommand prints through one writer (`Out` in `main.rs`),
never `println!`, which panics on a closed pipe. The Python tools do the same (2026-10-15, RC1
review, R66): `usage.tool`, around every tool's `main`, puts standard output and error over a
descriptor that drops what a closed pipe refuses, then turns a success into 141; it was a
`BrokenPipeError` traceback and exit 1. Output the stream refuses for another reason, a full disk,
is a failure: one line and exit 1, as the runner's (2026-12-30, RC5: a traceback and exit 120).
*Standard error too (2026-12-17, `IO500_REGISTER.md`
stage B):* `... 2>&1 | head` closed standard error under a message, and `eprintln!` panicked
(status 101); every message of the runner and of `aeiou-trace` goes through
`eprintln_or_drop!` (`lib.rs`), which drops what a closed standard error refuses, so the tool
keeps its own status (and with standard output gone too, 141).

**Tests.** `tests/usage.rs`: the frame of every subcommand and of the parser's own errors,
the list shrinking as arguments are given, `--root` from a layer not missing, the conditional
items with their reasons and layers, the three wrong-file messages, and a failure of the work
with status 1. `builder/tests/test_usage.py`: the same for the four Python tools, the help's
look, and, when the runner binary is built, that `aeiou datagen` and `aeiou-datagen` print
the same bytes for the same mistake but for the command's name.

## 16. The object engine (2026-10-09)

`src/object.rs`, the cargo feature `object` (a default feature since 2026-10-16): the ops of a dataset declared `protocol: s3` (contract 0.7; `object` in 0.6) issued to an S3
store through Apache `object_store` 0.14.2 (`aws` feature, pinned), the library chosen over
`s3dlio` by measurement (`DESIGN_REVIEW.md` §3.65). ~~The default build has no tokio, no
`object_store`, and refuses an object endpoint (`Store` is an empty enum there).~~ `object` is
a default feature (2026-10-16), so every build, the release's included, serves directories and S3
stores; a build with `--no-default-features` has no tokio, no `object_store`, and refuses an
object endpoint (`Store` is an empty enum there). ~~Reads first:
object namespaces, and every op that would change a store, wait for the engine's writes.~~
Reads first; the writes (object namespaces, every op that changes a store, the namespace
manifest as an object) the same night.

**Where.** `--endpoint NAME=s3://BUCKET[/PREFIX]` places an object name's root at a prefix,
as a directory endpoint places a `posix` name's (§4, `endpoint.rs`): the path `ROOT/a/b` is
the key `PREFIX/a/b`, byte for byte (`Path::parse`: `~ [ ] # %` and the like are not
percent-encoded, so the bucket holds the names a POSIX run's directory holds, and a listed
key is the name a run or a resume makes; empty components go, as POSIX resolves `a//b`; a
`.` or `..` component or a control character, which no key holds as POSIX does, fails the
op with `EINVAL`; RC1 review, bug R28). An object name has no default place, so `Endpoints::parse` refuses an
abstract with one unplaced, an endpoint of the wrong kind for its name's protocol, and a
`posix` name that would fall under a root placed in an object store. The store comes from
the environment (`AmazonS3Builder::from_env`: `AWS_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_ALLOW_HTTP`), path-style unless
`AWS_VIRTUAL_HOSTED_STYLE_REQUEST` is set. An `http://` endpoint without
`AWS_ALLOW_HTTP=true` is refused when the endpoint is parsed, naming the variable (2026-12-29,
RC3: the first request failed as a "builder error"). With no credentials in the environment
`object_store` asks the instance metadata service, right on EC2 and elsewhere 17 s of silence
before an error; a note on stderr says so at once, naming the variables (2026-12-29, RC3). `Place::object` and `Endpoints::object` give the
store and the key below its prefix for a path, and every place that would touch a file
system for a path asks them first: the driver (`issue_blocking` routes an object path to
`object::issue` before the run's API sees it, whatever the API), the manifest check
(`Manifest::read_object`), the residency sample (skipped: no page cache of this host's to
sample), and `aeiou datagen`.

**The mapping** (the table of §3.65):

| Op | Request |
|---|---|
| `open` (read) | none: the handle (`OpenFile::object`) is the store and the key, no descriptor, not counted among the open files |
| `open` for writing (`WRONLY`, with or without `CREAT`, `TRUNC`) | none: the handle carries an `Upload`, empty; the object is new whatever was at its key (a POSIX `open` without `CREAT` of a missing file would fail; the engine does not ask). `WRONLY` alone begins one (`CREAT` or `TRUNC` without it is refused by V18; 2026-10-15) |
| `write` at the effective offset | the bytes, made from the payload before the op's clock (`object::make`, the positional content of `run::fill`, counted with it; §12), appended to the part being filled; a part of `--object-part-mib` that fills goes out before the write returns, the first starting a multipart upload (`CreateMultipartUpload`, `UploadPart`). An offset other than the bytes written so far is `ESPIPE` (V18); a trace that writes an object so, without its line expecting the error (a multipart upload's parts as they came, out of an object log), is refused before the gate, naming the open and the first such write (`trace::check_root`, `OpenInfo::unordered`; 2026-11-02, `FS_API_SWEEP.md` S-29) |
| `close` of a handle opened for writing | one `PUT` of what was written when no part went out (an empty object for no writes), else the last part and `CompleteMultipartUpload`, so the close is a timed op that can carry most of an object's transfer; a sub-actor closing a handle it inherited sends nothing, as it closes no descriptor. An upload dropped unfinished (a failed run) is aborted. V18 refuses an open for writing with no close after it in its body; should an actor still end with an upload unsent, or open its path again, the run fails (`ActorState::unclosed`, 2026-10-15) rather than count an object it never made. A handle whose path was unlinked, or renamed over, while it was open makes no object at its close, as POSIX leaves no file: nothing is sent, or the multipart upload is aborted (2026-10-15; its close once put back the object the `unlink` deleted, which the namespace manifest, dropping unlinked paths, left out) |
| `read` at the effective offset | one `GET` of `bytes=off-(off+len-1)` streamed into the actor's buffer ring (one copy, from the HTTP client's buffers); a range over the end is a short read, a start at or past it the server's 416, a read of 0 bytes |
| `access` (contract 0.42) | `HEAD`, as `stat`: `ENOENT` for a missing object, any mode found when it is there (a store has no permissions to ask) |
| `stat`, `fstat` | `HEAD`; a 404 is followed by a `LIST` below the key, size 0 when it finds one (a directory), `ENOENT` otherwise. `fstat` of a handle being written is its written size, sent nothing; `stat` of an object not yet closed is `ENOENT`, as the store has none |
| `readdir` | `LIST` with the delimiter `/` (`list_with_delimiter`, every page): objects plus common prefixes, names beginning `.aeiou` not counted, nor the directory's own marker, a key that ends in `/` as a console's "Create folder" makes (2026-12-29, RC3); none, and no entry, for a directory listed since it was opened or rewound |
| `lseek`, `fadvise`, `fsync`, `fdatasync` | none (an upload is durable at its `close`; a seek away from the end shows at the next write; an `lseek` of a listed directory starts its listing again) |
| `ioctl` | none; `TCGETS` is `ENOTTY`, as for a regular file |
| `unlink` | `DELETE` of the key (2026-12-29, RC3: until then a bulk `DeleteObjects` of one key, `POST /BUCKET?delete`, `object_store`'s own choice, which not every store implements and `objectlog.rs` reads as no unlink); a missing key is no error, as S3 has it, so an `expect: [ENOENT]` is never used. A handle open for writing on the path (the actor's, or one it inherited) is marked, and its close makes no object |
| `rename` | a copy on the server (`CopyObject`) and a `DELETE` of the source: two requests, not atomic, a reader between them sees both names; the target may be under another endpoint's prefix in the same bucket (on the same server); one in another bucket or outside the object store is `EXDEV`. S3 copies at most 5 GiB in one `CopyObject`, and `object_store` 0.14.2 has no multipart copy (`UploadPartCopy`): a copy that fails is followed by a `HEAD` of the source, and one over 5 GiB is `EFBIG`, naming the limit (2026-10-15); a store that copies more (MinIO) renames it. A source the actor has open for writing, its upload unsent, is `EBUSY`: its object is made by its close (V18), so the copy would find none, or an older one, and the close would put the object back at the old name, where POSIX renames the open file; a handle open for writing on the target makes no object at its close, as at an `unlink` (2026-10-15) |
| `mkdir`, `rmdir` | none: a prefix is no object (and is not recorded among the objects created) |
| `read` of a handle opened for writing | `EBADF`, as for `O_WRONLY` |
| `open` with `APPEND`, `RDWR`, `EXCL`, or `CREAT` or `TRUNC` without `WRONLY`; `truncate`; `ftruncate`; `fallocate` | refused by V18 at `aeiou check` (`schema/README.md` §4); `EOPNOTSUPP` here should one come (a read-only `CREAT` or `TRUNC` opens for reading) |

The structural checks are the POSIX ones: a read returns the computed count, `readdir` the
computed entries. Errors carry an errno for `expect` lists and the check (`object::errno_of`):
`NotFound` is `ENOENT`, `PermissionDenied` and `Unauthenticated` `EACCES`, the rest `EIO`, with
the store's message.

**Namespaces.** An object namespace's root is a prefix (`run::prepare_namespaces`): rank 0
`LIST`s every key below it before the gate and refuses a non-empty one, or, with
`--clean-namespaces`, deletes them in batches (`DeleteObjects`, `delete_stream`), leaving the keys of a
dataset or an input namespace placed below it, through the namespace's endpoint or its own in
the same bucket, and those of another output namespace below it, which are its own to check (endpoints are compared by server and bucket and their full keys, a `//` in one read as `/` as in every key, never by
store: each has its own); there is nothing to create. The root's own marker (`PREFIX/`) is the root,
not an object in it: neither refused nor deleted. A marker below it is a key `object_store`
cannot name (its `Path` drops the last `/`), so the root is listed again after the deletes and
a run is refused, naming it, when one is left (2026-12-29, RC3: the root was reported emptied). The namespace manifest is one `PUT` of
`.aeiou-namespace.json` at the prefix after the run (`NamespaceManifest::write_object`),
atomic as the rename into place is for a directory, and a run reading the namespace as
`input` `GET`s it (`read_object`) for the same checks (V14, V15, `--max-gap`). The objects a
run records as created are the ones it opened with `CREAT` or renamed to, as under POSIX.
`--object-part-mib` (default 8, 5 to 5120, S3's bounds on a part; `run` only, layered,
refused without an object name) sets the part size; `aeiou datagen` keeps 8 MiB. Memory: part
buffers in a pool per actor thread (or event loop), made and pre-faulted before a write's
clock starts (`object::make`, ~~`object::reserve`,~~ as `run::Ring` is for a POSIX write), one
for each part the write fills or begins (2026-12-29, RC3: one more was made for every writing
thread, whatever it wrote), so at least one part for each object being written, which the
limits check holds against the host's memory (§11), and filled again once
the store lets go of them (2026-10-15: each part was a new, zero-filled allocation inside the
write's latency, charging the backend more than its API), each back in the pool of the thread
that took it, on whichever thread the store lets go of it (2026-12-29, RC3: under `--s3 async`
an object's last part went to a runtime worker's pool, which nothing takes from, and the loop
made another for every object). S3 takes at most 10,000 parts
and 5 TiB per object, so a run's upload, whose size is not known up front, refuses the write
that would send part 10,001 or pass 5 TiB (`EFBIG`, naming the limit) before sending it; a
failed upload is aborted, so the store keeps no parts of it. Under `--s3 async` an event loop
that ends with ops in flight (the run failed) cancels them and waits, up to 10 s, for the
aborts of the uploads they held (`object::quiesce`); the process once exited first, leaving
the upload on the store whenever a part was on its way (2026-10-15). The request that begins
an upload (`CreateMultipartUpload`) runs on a task of its own, which the loop waits for too
and which aborts the upload when the op that wanted it was cancelled before the answer came:
the store makes the upload whatever becomes of its answer, and a cancelled op once dropped
the request and never learned the upload's id (2026-10-15, a store slow to answer under load).

**Threads.** One multi-thread tokio runtime per process, built on the first object call
with `--object-threads` workers (default 2; `run` and `datagen`, layered, refused when no
name is placed in an object store) and parked until the process exits, as the driver note of
§3.65 expects of any library with a runtime. An actor's thread runs each op to completion
with `Handle::block_on`: the request is built and signed on the actor's thread, the workers
drive the connections, and an actor has one op in flight, as under `sync`. That is under an
API with a thread per actor (`sync`, `posix-aio`, `mmap`, which apply to the `posix` names).
~~So a run with an object name ... refuses `io_uring` and `libaio` until a completion on the
runtime can wake an event loop.~~ *The event-loop bridge (built 2026-10-09):* an op is split
in three, `object::start` on the actor's thread (what is local: the actor's tables, the
checks; a write's payload goes into the part before it, `object::make`, off the op's clock), a future that owns what it sends (the store's client,
the key, the parts, a read's buffer), and `object::settle` on the actor's thread with its
answer (the tables of created and removed paths, the upload back to its handle). A
thread-per-actor API runs the three in a row (`object::issue`, `block_on`); an event loop
(`uring.rs`, `Objects`) `spawn`s the future on the runtime and parks the actor, and the
worker that finishes it queues the answer and writes the loop's eventfd, on which the loop
keeps a read posted (the engine's own: a ring read, an AIO poll) while any object op is in
flight, as it does for a barrier's release; the loop settles the queued answers on its own
thread. Under a loop the workers build and sign the requests too, so `--object-threads`
bounds the CPU the object ops get, as it would an asynchronous application's. A read's
buffer is owned by its op while in flight: plain memory (no alignment: no `O_DIRECT` on a
socket) from a pool of the ring's kind (§8: `--buffer-mib` a loop and the reads in flight;
2026-12-30, RC5: a FIFO whose every small buffer grew in turn to the largest read, 1.2 GiB for
300 reads of 4 MiB, one in flight, after 2,100 of 4 KiB). A write
that fills no part, `open`, and the local ops complete inline on the loop. An upload is
lent to the future while a part goes out, so a second op on it meanwhile (two actors writing
one object at once, which V18's order from 0 could only meet by timing) is `EBUSY`, under
every API. *An API per protocol (decided the same night, §3.65):* the bridge showed that
`--io-api io_uring` never named what carried an object op, so the S3 names have their own
option, `--s3 blocking` (the thread-per-actor path above) or `--s3 async` (the loops), and
`--posix` (renamed from `--io-api`) names the POSIX names' API alone; either way the requests
go over `epoll` sockets on the runtime's workers. The limits check counts the workers among
the threads (§11). Refused one by the kernel (`ulimit -u`, a cgroup's `pids.max`), a worker or
the thread that looks a server's name up, the engine fails its first request with an error that
names the limits, after up to 10 s of asking again (2026-12-30, RC4: tokio panicked, or the
request waited for that thread for ever). The run prints `s3 engine: object_store 0.14.2 on tokio (epoll sockets)
runtime threads N` ~~`object engine: object_store 0.14.2  runtime threads N`~~ and, under each object
endpoint, that the mount counters and the residency sample do not cover it; the JSON report
records `object_threads`, `object_part_mib`, and each endpoint's `uri`, with the `server` it is
on, the environment's URL without its user, password, or query, and the `region`, which the run
prints too (2026-12-29, RC3: two stores' reports read the same). A failed request's error, which
names it by its URL, is said without them too (2026-12-30, RC7). An endpoint or a `ROOT` with
credentials in it (`s3://KEY:SECRET@BUCKET`), or of another scheme, is refused and not repeated,
and so is a URL of the environment (`AWS_ENDPOINT_URL`, `AWS_PROXY_URL`, a credential service's)
that the run would use and the library fails on, or in which where a password ends cannot be told
(a `/` in it not written `%2F`). Such a variable that is empty is taken as not set.

**Timeouts and retries (2026-10-15, RC1 review, bug R31).** A request has no deadline:
`object_store`'s default of 30 s from the first byte sent to the last received cut off any
part the store took longer to take (a 40 MiB part at 1 MiB/s was sent six times and the op
failed `EIO` after 180 s), and a POSIX op has no deadline either; how long the store takes is
what the run measures, so a store that stops answering stalls the op, as a hard NFS mount
does (Ctrl-C stops the run: since 2026-12-30, RC4, under `--s3 blocking` and in a datagen too,
which waited for the answer for ever. Once this host is stopped, by a signal or by another host's failure,
an op's request is dropped at once (`object::block_until`, as an event loop drops its own); any
other, a listing, a manifest, a datagen's object, has 10 s more (`object::block`, `STOP_WAIT`),
as have the aborts of the uploads left; a datagen that fails is stopped in the same way, so
its error does not wait for the other writers' objects or its progress manifest). The connect timeout (5 s) stays: a server that accepts no
connection is down. The client keys of the environment (`AWS_TIMEOUT`,
`AWS_CONNECT_TIMEOUT`, …) still apply for whoever wants a deadline. The retry policy is
`object_store`'s, pinned in `object.rs` (`retry_config`): a request the store answers 5xx,
429, or 408, or whose connection fails (a timeout or an interruption only when the request is
idempotent, as all of the engine's are; a delete is not to `object_store`, so the engine's HTTP
client gives it the error as one it sends again, 2026-12-29, RC3: a connection that broke under
an `unlink` failed the run), is sent again after a backoff from 100 ms doubling to 15 s, at most 10 times
within 180 s of the first. Retrying is what every S3 SDK does, so it is the application's API
and part of the op, its backoff inside the op's latency; a benchmark must not hide a
throttling store there, so every failed request is counted by cause (`object::retries`, in
the HTTP client the engine plugs into `object_store`) and the report says so: the text line
`object retries N  (503 ×n, timeout ×m)` under any object endpoint, a `WARNING` when N > 0, and
`result.object` and a warning in the JSON report (§12). The count is the process's, the
checks before the gate included; a run that fails reports no result, and its error names the
retries `object_store` made. ~~Not counted: a `200` whose body holds an error, which
`object_store` retries only for a `CompleteMultipartUpload`.~~ Counted too since 2026-12-29
(RC3), from the answer's body as `object_store` reads it: a `GET` whose body breaks off, which
it resumes with a new ranged `GET` (`body`), and a `200` whose text holds an error, which it
sends again for `CompleteMultipartUpload`, `CopyObject`, and `DeleteObjects` (`200 SlowDown`,
`200 InternalError`). A completion sent again after its answer was lost, broke off, or was a 5xx is answered 404
`NoSuchUpload` when the store had done it: the object is then looked at (one `HEAD`), and the op
is done when it is this upload's, by its size, the parts its ETag counts, and a date not before
the upload was begun by the server's clock (`done_before`; 2026-12-30, RC4: the run failed).
Refusing to retry was weighed
and rejected: an idle connection the server closed is a transport error any long run meets,
and failing the run on it would measure luck.

**`aeiou datagen`.** A dataset declared `s3`: the prefix must hold no key (a
`LIST`); each file (or chunk object) is one `PUT`, or a multipart upload in parts of
`object::DEFAULT_PART` (8 MiB) when larger, or of the whole MiB that keeps an object over
78 GiB within 10,000 parts (`object::part_for`; over 5 TiB is refused before a request), each
part made from the payload and sent before the next, and the upload aborted should a part or
the completion fail, or a part not be made (a container writer that drifts from its layout,
checked part by part and its end before the completion, or a stop between parts: no object
is left that a resume would take for whole; 2026-10-15); the manifest is one `PUT` of `.aeiou-dataset.json` at the prefix (atomic, so no
temporary name), and there is no `syncfs`. An `array` dataset is refused: a sparse layout
written at offsets has no object form. The writers' threads make the requests, as actors do.
A container dataset in a store is written the same way by a build with the cargo feature
`formats` (`write_container`: the format's writer fills each part, checked against the layout
part by part), and by `aeiou-datagen`, which streams each file from its format
class's writer into an upload in the same 8 MiB parts, through `obstore` over the same
`object_store` (`builder/REFERENCE.md` §6, `DESIGN_REVIEW.md` §3.69, 2026-10-11).

**Tests.** `tests/object.rs`, compiled with the feature: datagen into a MinIO bucket of 20
MiB samples (three parts each) whose bytes equal the POSIX writer's files of the same names,
read back to the dry run's fingerprint under `sync`, `posix-aio`, `mmap`, `io_uring`, and
`libaio`; the listing walk and directory `stat`s of `file_per_sample` over four prefixes of
1,300 objects, with its header reads past every object's end, under `sync` and `io_uring`;
and the refusals, which need no server. The tests that need one start MinIO from the binary `TEST_MINIO_BIN` names, on a free port of a loopback address no other test's
server has (`server_address`; 2026-12-29, RC3: two MinIOs started at once on one port both stay
up and share its connections) with a directory of their own, and create the bucket with `curl --aws-sigv4`; they fail, naming
it, when it is unset (a Rust test has no skipped state; `DESIGN_REVIEW.md` §3.75 item iv). CI's `runner-tests` job (every test of the runner, since `object` became a default feature,
2026-10-16) and its `runner-object` job download the last MinIO release that
has binaries (`RELEASE.2025-09-07T16-13-09Z`; the project stopped publishing them and archived
its repository) and check its SHA-256 before running them. Since the writes: the shared KV
store (`lmcache_shared_fs`) written into a bucket with 6 MiB chunks in 5 MiB parts (every chunk
file a two-part upload, then a copy and a `DELETE`), to the dry run's fingerprint; a second
run refused on the non-empty prefix and one with `--clean-namespaces` (under `io_uring`)
that empties it but the system prompts' keys; each object's bytes equal to the file a POSIX run of the same
abstract writes under the same name, and no temporary name left; the reader
(`lmcache_shared_fs_reader`) reading the namespace as `input` from its manifest object, to its
fingerprint, under `sync` and `libaio`; and a write past the upload's end failing the run
under V18. Endpoints in one bucket: a dataset and an input namespace placed below an output
namespace's prefix through their own endpoints kept by `--clean-namespaces`, and a `rename`
between two endpoints' prefixes done, one into another bucket `EXDEV`. A store that throttles:
a proxy answering two requests `503 SlowDown`, the run succeeding with `object retries 2
(503 ×2)`, its warning, and `result.object` in the JSON report.

## 17. Use cases and the lock (2026-10-22)

The reasoning is `DESIGN_REVIEW.md` §3.78, the forms `schema/README.md` §8 and
`schema/lock.schema.json`; `case.rs` holds the code. A **lock** (`case.lock.json`, written by
`aeiou-params lock`, never edited) is the one file that names everything a run of a use case
takes. `run`, `dry-run`, and `datagen` take one in place of the abstract:

- `--case NAME` walks aeiou's `workloads/` (`--workloads DIR`; by default `../workloads` beside
  the executable, the release tarball's `bin/`, else the source checkout's) for every
  `case.lock.json` and takes the one whose `name` is `NAME` (`mechanism/case`) or whose case is;
  none or several are a usage error listing every match, and with none every lock that could
  not be read and why (a broken lock of the case named is reported as broken, not as missing).
  `--case-file PATH` reads the lock at
  `PATH`, no search. A lock of several runs (a writer and its reader) is run one at a time,
  `--case-run NAME` naming the run by its abstract; the flag is refused for a lock of one run, and a lock of two runs of one abstract is refused, by
  `aeiou-params lock` and when it is read (2026-12-30, RC4: the second could not be named).
- The run's abstract is `workloads/` joined with the run's `abstract`, and its canonical hash
  must be the lock's `ast_sha256`: a changed abstract is refused, naming both hashes, until the
  lock is remade. `--expect-case-sha` (the lock file's SHA-256) and `--expect-workload-id`
  refuse a mismatch before anything is done.
- The run's entries are the bottom layer of the parameters (`eval::ParamSet`, path `lock
  NAME`): a `--params-file` or `--param` may replace a default and must give a required value,
  and never replaces a locked one (`--param b: locked by lock toy/job`). An entry whose value is
  a storage-reported rule keeps the abstract's source (§4, *Storage-reported values*).
- **Identity options.** A lock's `run` table sets `seed`, `posix`, `cache`, `s3`,
  `time_scale`, `rank_rotate`, `write_compress`, `stale_window`: the value where no layer gives one, and a
  locked one refuses another (`--posix io_uring: the lock toy/job locks posix at sync`). A
  lock whose rules froze the identity options (`freeze.identity_options`) locks every one,
  those it does not name at their defaults (the abstract's API and cache mode, seed 0,
  time-scale 1, rank-rotate 0, write-compress 1, stale-window 60), but not one it leaves
  `required`, which is the submission's (2026-12-30, RC4: any seed but 0 was refused). A dry run resolves them as the
  run does, of the same kinds and with the same refusals, so both print one workload id (RC2
  review, 2026-12-29: `"time_scale": 1` was an integer in the dry run's and 1.0 in the run's). One
  the lock leaves `required` must be given, by the flag or a layer of it: a run without it is a
  usage error that names the flag (until the same day it took the default in silence). What the run
  passes over (§14) is passed over before the lock is asked, and a refusal of a lower layer's value
  names the layer (2026-12-30, RC5). `dry-run`
  and `datagen` ask for the seed alone, having no flag for the others.
- **The header** prints `case NAME  run R  lock PATH sha256 HASH`, `workload id ID`, and every
  parameter with its value, its state (`locked`, `default`, `required`, or `given` by the
  command line), and its source (`abstract`, `rules`, a fragment's path, a parameter file, or
  `--param`); the report's `case` block holds the same and the lock itself (§12). The lock's
  `attributes` (the case's accelerator and model architecture) follow the scale on the line
  `seed S  replicas R  tp T  pp P  gpus G  accelerator A  model-architecture M  params: ...`.

**The workload id** is the SHA-256 of the canonical form (`canon.rs`) of
`{"lock_version": 1, "run": {"ast_sha256", "params", "options"}, "with": [...]}`: for the
run executed, every declared parameter's value in effect (a default the command line
replaced is its new value), `{"required": true}` for one the lock leaves required (the
submission's) and the abstract's storage-reported rule for one no layer replaced (the
storage's number is the report's), and the identity options in effect (`null` for a protocol
the abstract has no names on, `{"required": true}` for one the lock leaves required); for each other run of the lock, its `ast_sha256` and its
entries' values (`{"required": true}` for a required one), sorted by `ast_sha256`. The lock's
name, docs, sources, constraints, freeze, and provenance are not in it, so a corrected `doc`
does not split results. `--replicas` is not in it: the scale is the submission's.

**Facts and results.** A constraint (a rules file's, copied into the lock in the AST's
expression form with `{"fact": n}` and `{"result": n}` leaves) reads these names, and each is
defined once here; a change of a definition is a recorded decision:

| Name | Known at | Definition |
|---|---|---|
| `fact.replicas` | resolve | *R*, the replicas (`--replicas`) |
| `fact.gpus` | resolve | the GPUs, *R* × `tp` × `pp` (contract 0.32) |
| `fact.dataset_bytes` | resolve | every dataset's bytes as `datagen` writes them (`project.rs`) |
| `fact.min_samples_per_replica` | resolve | the least, over the consumed (`map`, `stream`) datasets, of floor(`count` / *R*); refused when the lock is read for an abstract with none (2026-12-30, RC4) |
| `fact.hosts` | gate | the hosts of the run |
| `fact.sum_host_mem` | gate | the hosts' memory summed, each host's `MemTotal` or its cgroup `memory.max`, whichever is less |
| `fact.min_host_mem` | gate | the least of those |
| `fact.max_replicas_per_host` | gate | ceil(*R* / hosts) |
| `param.NAME` | resolve | a case's own constraint only (`[[constraint]]` in its `case.toml`, brief item 85, E6, 2026-12-01): the parameter's number in effect, `tp` and `pp` the run's scale; a name the abstract does not declare as a number, the run's scale's `replicas` and `gpus`, and a parameter the storage reports are refused when the lock is read (`case::check_param_names`); a dry run judges such constraints before its walk (`case::failed_early`) |
| `result.elapsed_s` | after | seconds from the start gate to the end of the run |
| `result.busy_fraction` | after | compute × time-scale / (compute × time-scale + stall) over every take of every instance but each instance's first, which waits on the pipeline filling |
| `result.min_gpu_busy_fraction` | after | the least, over the instances that take, of that busy fraction |
| `result.group.MEASURE.count` | after | the measured groups of that `measure` that ended (`result.span.SPAN.` until contract 0.36, 2026-12-03), in a timeline's lanes (contract 0.20) or outside a timeline (contract 0.24; §2 "D and lag, reported"); SPAN must be a span of the abstract, checked when the lock is read; 0 when none was judged, and `.sum_s` and `.open` with it, while every other statistic of the group then has no value and a constraint that reads one does not pass, whatever its form, its verdict saying `no value: no instance of the group was judged` (2026-12-29, RC3: the run was an error, `not known here`) |
| `result.group.MEASURE.sum_s`, `.p50_s`, `.p90_s`, `.p99_s`, `.max_s` | after | their D, from launch to last completion, summed, nearest-rank median, 90th (since 2026-12-04, stage 6 of brief item 83 (i)) and 99th percentile, and largest, in seconds |
| `result.group.MEASURE.added_p50_s`, `.added_p90_s`, `.added_p99_s`, `.added_max_s` | after | stage 6 of brief item 83 (i), P7 (h): in a timeline, what each instance took past its D on its lane's demand clock (its `compute`s' demand parts; §2), the latency the storage and the run's order added to it, nearest-rank, in seconds; absent outside a timeline |
| `result.group.MEASURE.open` | after | contract 0.39 (V43): a keyed measured group's judged instances that nothing closed (a turn the cut at W + M left open), counted in none of the other statistics |
| `result.emit.NAME`, `.raw`, and for `hist` `.count`, `.mean`, `.p50`, `.p90`, `.p99`, `.max` | after | contract 0.41 (V46): an `emit`'s value reduced over every instance and host, in its own unit; an instant's on rank 0's clock, `.raw` (an instant's alone) the hosts' own; a `hist` has its statistics alone, no bare name; NAME must be an `emit` of the abstract, checked when the lock is read (2026-12-29, RC3) (§4, "Hooks, the run's clock, emits, and content"); a percentile is of a histogram of four buckets per octave, and since 2026-12-29 (RC3) it is its bucket's **upper** edge, at most `.max`: never under the true one, over it by less than a quarter (from 4 up), so a constraint never passes for the bucket (it was the lower edge, as the latencies' of §12 still are, which no constraint reads) |
| `result.phase.NAME.start_s`, `.end_s`, `.wall_s` | after | contract 0.41: a phase outside a timeline, its first op's issue and its last op's completion over every instance and host, seconds from the run's start on rank 0's clock, and between them; NAME, which may hold hyphens (`ior-easy-write`), dots, and spaces, must be a phase the abstract can have, either arm of a `cond` among them, checked when the lock is read (2026-12-29, RC3) |
| `result.count.NAME`, `result.count.NAME.judged` | after | contract 0.39 (V44): a `count`'s sum from time zero on, and its part where the lane's demand clock was in the judged window (every instant without a window), 0 when the statement never ran; NAME must be a `count` of the abstract, checked when the lock is read |
| `result.group.MEASURE.late_share` | after | P7 (h): the host's time summed over the instances (as `late_pPP_s` counts it) as a fraction of their D summed; 0 outside a timeline |
| `result.group.MEASURE.pPP_cCC_s` | after | contract 0.36 (P6 (b)): the upper bound of a CC % confidence interval for D's PPth percentile, PP and CC whole percents 1 to 99, distribution-free, the order statistic of rank r, the least with P(Binomial(n, PP/100) < r) ≥ CC/100; infinite when the count is too small (299 at p99 and 95 %) |
| `result.group.MEASURE.late_pPP_s` | after | contract 0.37 (P7 (b)): the nearest-rank PPth percentile, PP a whole percent 1 to 99, of each instance's host lateness (its ops' latency's start less their `ready`, so the making of a write's bytes in it since 2026-12-29) summed over the ops of its own lane, in seconds; 0 outside a timeline. The lateness budget, a constraint with `invalid = true` (`late_p99_s <= f × the threshold`) |
| `result.group.MEASURE.window_p99_s` | after | the largest, over the 5-minute windows of start (planned in a timeline, the run's clock outside one), of a window's nearest-rank p99 of D |
| `result.lag.p50_s`, `.p99_s`, `.max_s` | after | the final L of a timeline's body lanes that issued ops, nearest-rank median and 99th percentile, and largest, in seconds; refused when the lock is read for an abstract with no timeline or whose every timeline is `order: "run"`, which has no lag (§2) |

A hyphen after `result.phase.` could be a phase's or a minus: `aeiou-params lock` reads the
**longest** phase the abstract declares that fits there (`result.phase.a-b.wall_s` is phase
`a-b`'s, never `a` less something), and where it declares none that fits, the name ends at the
first `.start_s`, `.end_s`, or `.wall_s`; write a subtraction with spaces, `result.phase.a.end_s -
result.phase.b.start_s`. The names both programs know, and what they refuse, are held by one file
of cases, `schema/constraint-names.json` (2026-12-29, RC3): beside the groups, counts, emits, and
phases, `result.lag.*` and `added_*` are refused of an abstract with no timeline (`result.lag.*` also
where every timeline is `order: "run"`), and the busy
fractions of one with no `take`, by `aeiou-params lock` and when the lock is read.

A constraint is checked at the latest time of the names it reads, with integer arithmetic and
comparison where both operands are integers (`div` the floor and `mod` Euclidean, as the
abstract's; exact past 2^53, where
a float rounds a byte count) and a float otherwise; a `div` or `mod` by zero is refused. A name the
abstract can give and this run did not (a phase in which no op was issued, an emit no instance
reached, a lag with no op, a busy fraction where no instance took twice, as a group with none
judged) has no value: a constraint that reads it does not pass, whatever its form, and says why
(`no value: no op was issued in a phase of that name`; 2026-12-30, RC4: the run ended as an error, `not known here`). Every
name is resolved when the lock is read, so a misspelled one fails at `dry-run`, never after a
long run; `dry-run` judges the constraints known at resolve and lists the others with their
time. A run judges them at resolve, before the model's first op; at the **gate**, on rank 0
once every host's `Hello` (and so its facts) is in and before its own `ready`, so a failure
refuses the run on every host before any I/O (one host judges its own facts); and **after the
run**, on the merged report. Each verdict is printed (`constraint at the gate: pass … (fact.x
= …)`) and recorded in the report's `constraints`. A failure at resolve or the gate is an
invalid run (exit 1); a failure after the run is a valid run that **did not pass**: the
report is written with every verdict and no error, and the exit status is 3 (rank 0 alone;
the other hosts exit 0, and `aeiou-launch` exits 3 when no rank failed otherwise). One marked
`invalid` that fails after the run makes it an invalid run on every host (exit 1; until
2026-12-29, RC2, the others had been told the run was valid before it was judged).

**Step times** (2026-10-22, `DESIGN_REVIEW.md` §3.78 point 15; `run::StepTimes`). A step of
an instance that takes is what follows a `take`, to its next: its **compute** is the time its
`compute` sleeps took (the emulated compute as slept, so its spread is the timer's overshoot
and shows an overloaded client), and its **delay** is from the end of its last compute (its
start when it computed nothing) to the return of the next `take` (the wait for data, and a
barrier where the abstract has one: the storage's signal). A step's compute is the main line's
own, under every backend: what the sub-actors of a `parallel` compute is in the step's `delay`
(and not in `busy`), so the delay is the storage's signal only where no `parallel` of the step
computes (2026-12-29, RC3: the thread backends added sub-actor 0's compute to the step's, the
event loops none). An instance's last step has a
compute and no delay. Two histograms in the report's latency buckets, over every step of every
instance, and the ten slowest delays with each one's instance and step (`step compute (N
steps): p50 … p99 … max …`, `step delay …`, `slowest delays: 6.5ms gpu#0 step 0, …`; the
report's `steps`). Each instance's thread keeps its own, fixed-size, with two clock reads per
step; they are merged bucket by bucket with the statistics (`Stats::merge`), per host and on
rank 0, so nothing is stored per step and nothing is written during the run.

**No I/O of aeiou's own during the run** (a rule, §3.78 point 16). Between the gate and the end
of a run, nothing the runner writes for its own records touches a file system: the report,
the step times, and the counters are held in memory and written after the end (the
run's directory is made before the gate, so a place it cannot be made is found then; a
timeline's order log and series are written during the run, to that directory, which the gate
holds apart from the storage under test). `builder/tests/test_no_io.py` holds a run to it under `strace -f -y`: between its first
and last op on a dataset file, every path a call names and every file a write goes to is under
`--root`, `/proc`, `/sys`, or `/dev`. Outside the runner's reach: a shell redirect of its
output belongs off the system under test; `--results` is held there by the gate.

## 18. Listing the cases: `aeiou cases` (2026-10-23)

`aeiou cases` lists the use cases a binary can run by `--case NAME` (item 40,
`DESIGN_REVIEW.md` §3.80). It reads `workloads/catalog.json` (`catalog_version` 1), the index
`aeiou-catalog write` generates beside `CATALOG.md` and `check` holds to the records, and
never the records themselves: the catalog's derivations (the API, writes, inputs, the
captures' status, the measured classes) have one author, the Python tool. The index holds the
vocabulary, a list of `{name, source, level, multiple, values}` in the dictionary's order (a
measured attribute's values are its classes), and every case a lock names, in the tree's
order: `name` (the lock's), `dir`, `lock`, `description`, `gpus`, its curated `attributes`
(the mechanism's and its own), and per run `ast`, `does` (the AST's doc), `is` (its parameter
files' docs, in order), and its derived and measured `attributes`. A mechanism with no case
has no lock to run, and no row.

- **The list.** Every case, of every kind, with its kind, GPU counts, category and class,
  and application, and what each run does. `--where ATTR=VALUE` keeps the cases with the value
  and `--where ATTR!=VALUE` drops them; every filter must hold. A case has a value when it or
  its mechanism records it (one of several, for an attribute of several values) or when any of
  its runs derives or measures it, so `--where inputs=yes` keeps a case whose reader reads what
  its writer wrote. An attribute or a value outside the vocabulary is a usage error naming the
  valid ones.
- **One case.** `aeiou cases NAME` finds the case as `--case` finds a lock (`mechanism/case`,
  or the case alone when one matches; several refused with each, none with the names near
  it), and prints its records' paths, its attributes in the dictionary's order, per run what
  it does and is, its attributes, and what its lock fixes (`locked`), leaves to a run
  (`defaults`), and requires of a submission (`required`), then the
  commands that make its data and run it at its first GPU count (`--case-run` for a lock of several
  runs, `--param NAME=VALUE` for each required value, the identity options' flags likewise, and the
  listing's `--workloads` when it was given). Each is one that runs as printed, DIR, PREFIX, and
  the values filled in (RC2 review, 2026-12-29; `listing::commands`, held over every committed case
  by `every_command_printed_is_one_that_runs`): `datagen` where a corpus or a state is still to
  make, so once for a writer and its reader and not at all for an abstract that has neither;
  `--results PREFIX` for a timeline of `order: run`; and for namespaces that are `input`, first the
  run that writes them, the lock's own or that of the case whose run writes the same patterns and
  shares the most values, with `--param` for those it does not share. *NAME* with `--where` on the command line is a usage error.
- **The vocabulary** is the help's: `aeiou cases --help` reads the index of `--workloads` (or
  the default's) when it prints, every attribute with its values and no meanings, which
  `CATALOG.md` gives; with no index it says why.
- **Near names.** A name that matches nothing, for `aeiou cases NAME` and for `--case NAME` of
  `dry-run`, `datagen`, and `run`, names those whose case contains it (three characters or
  more) or is within two edits of it, eight at most, and `aeiou cases`.
- **Options** (§14). *NAME* and `--workloads` are fixed, as for `--case`; `--where` (a list:
  `AEIOU_WHERE` whitespace-separated, an array in the `[cases]` table) and `--[no-]json` are
  layered, so a standing filter can live in a config file. The options block comes first, as
  for every subcommand; `--json` carries it in the document instead, with the workloads
  directory, the number of cases, and the matching rows as the index holds them.
