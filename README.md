# aeiou: Author Execute I/O

> **To run a workload, start with [`QUICKSTART.md`](QUICKSTART.md)**: the release tarball, a first
> run, the use cases, and step by step the Scout KV cache workload (`agentx-scout-b200`). This
> README is the overview and the guide for changing aeiou.

**aeiou** is a reproducible, abstract-driven storage workload benchmark. You *author* a
workload as a short program over POSIX I/O operations, the shape of what a real
application does, and *execute* it against a storage system, on one host or many, so that
every system under test sees the same multiset of operations and the results compare.

It was written at [Hammerspace](https://hammerspace.com) out of the MLPerf Storage working
group's need for benchmarks that reproduce the scripted I/O sequences of AI training and
inference jobs: the `open`, two `lseek`s, `read` to EOF, `close` of a PyTorch loader
worker; a checkpoint's items streamed through one buffer; the dependent rounds of a
DiskANN beam search; a KV cache's write-then-read lag. The tool itself is general. Nothing
in it is named for MLPerf, and what is specific to the working group's process is listed in
one place (`PROJECT_BRIEF.md` §8) so that any other user, a storage vendor's QA, a
filesystem developer, a researcher, can ignore it.

## Two audiences, two tool suites

aeiou serves two people, whose needs overlap like a Venn diagram, and has a suite of tools for
each, with one document between them (`DESIGN_REVIEW.md` §3.90).

- **The benchmark engineer** wants to recreate an application's I/O on a storage system,
  without the application. The suite is the runner (`aeiou`), the builder (`aeiou-build`,
  `aeiou-params`), and the catalog of workloads (`aeiou-catalog`, `workloads/CATALOG.md`): pick
  a workload, set its sizes, generate its dataset, run it, and compare the results across
  systems.
- **The researcher** wants to understand an application from a trace of it and may never run
  anything. The suite is `aeiou-trace`: the trace's locality metrics (`metrics`), and its
  **digest** (`digest`), which reduces a trace of gigabytes to its path templates, its lanes and
  their phases, a verdict per site on what the trace decides (a permutation pass or a draw, a
  keyed store, a checkpoint's saves), the questions the trace cannot decide, asked of its owner
  and recorded as their answers, and the metrics of the same calls.

The **digest** is where the two meet. A researcher may want nothing more from a trace. A
benchmark engineer fits an abstract and a parameter file to a digest, and the fit is checked
against the digest alone, never the trace. That separates interests: an owner who will not
publish a trace, since it names their files, may publish its digest, and a benchmarking
organization recreates the I/O of the now anonymous application from it. Built today: the
digest, its questions, the application records it answers from, and the comparison
of a fitted abstract's run with a digest, structure and numbers (`aeiou-trace compare`). To come: a trace described in prose, in the catalog's own words, before any abstract is fitted
(`PROJECT_BRIEF.md` §6 item 51); and the redaction that makes a digest safe to publish (item
53).

## Where to start

Pick the row that matches what you have; each path is spelled out below.

| You have | You want | Path | Needs |
|---|---|---|---|
| A storage system | To measure it with a workload already written | **A** | the runner |
| A job like a shipped workload, at other sizes | The shipped workload at your job's sizes | **B** | the runner, `aeiou-params` |
| An application not yet modeled | An abstract of it that scales and compares | **C** | `strace`, the builder, analysis (a person, or Claude) |
| An application and one capture of it | That capture played back exactly, as soon as possible | **D** | `strace`, `aeiou-trace` |
| A trace of an application | To understand what it does, without running anything | **E** | `strace`, `aeiou-trace` |

**What the tools do and do not do.** `aeiou-build` does not read traces: it compiles a Python
builder script, which someone wrote, into an abstract. `aeiou-trace` measures an `strace`
(`metrics`), digests it into what the trace decides and what its owner must answer (`digest`,
path E), judges an abstract against it (`compare --judge`), and exports it for literal
playback (`export`). Nothing in the suite turns a trace into a builder script: recognizing
the application's loops, its datasets and how it reads them, what it draws at random, and
which calls depend on which is analysis, done by a person or by asking Claude (Claude Code)
in this repository, which has the tools, the existing workloads, and the rules at hand.
Fitting the parameters of a script to a trace is a script per capture kit today
(`workloads/<category>/<mechanism>/kit/`); a general `aeiou-fit` is not built.

**A. Run a shipped workload.** Start with [QUICKSTART.md](QUICKSTART.md) (the release tarball)
or [Quick start](#quick-start) below (from source). Choose a workload from
[`workloads/CATALOG.md`](workloads/CATALOG.md), where every case has a description in prose,
then `aeiou check`, `aeiou dry-run` (op counts and the fingerprint, no I/O), `aeiou datagen`
(the dataset, once per root), `aeiou run`. The fingerprint `dry-run` prints must equal the one
`run` prints.

**B. A shipped workload at your job's sizes.** Write the abstract's defaults as a parameter
file, edit it to your job's values, check it, and run with it; for model loads and `.npz`
datasets, `aeiou-params safetensors` and `aeiou-params npz` read the values from your real
files:

```
aeiou-params defaults -o mine.params.json ABSTRACT
aeiou-params check ABSTRACT mine.params.json
aeiou dry-run ABSTRACT --replicas 8 --seed 1 --params-file mine.params.json
```

If the trace of your job would differ from the shipped one in *sequence* (other calls, another
order, another reader), not just in sizes, it is path C.

**C. Model a new application (the recommended sequence).**

1. **Read the application first.** Its source and vendor documentation say what it does and
   why; a trace only shows what it did once. Note its I/O API: an `strace` sees POSIX calls
   and the kernel AIO calls, but not `io_uring` submissions or reads through a mapping (for
   those, exact call counts and a page-residency probe stand in, as for the model-load and
   IVF-search workloads, or the eBPF capture's records of both, since 2026-11-04).
2. **Capture an strace** of the real application, at a size small enough to trace, on the
   storage you will name with `--root`:

   ```
   strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%process,sync,msync,madvise,munmap,mremap,mlock,mlock2,io_setup,io_submit,io_getevents,io_pgetevents,io_cancel,io_destroy \
       -o trace.txt <command>
   aeiou-trace metrics trace.txt --root /mnt/data -o trace.metrics.json
   ```

   Keep the command, the application's versions, and its logs: they go in the capture's
   record.
3. **Ask Claude to analyze the trace and write the abstract**: give it `trace.txt`,
   `trace.metrics.json`, the application's source or name and version, and the command line.
   Ask for a builder script under the right `workloads/<category>/<mechanism>/` directory.
   Claude chooses that directory: the category from the seventeen in
   [workloads/attributes.toml](workloads/attributes.toml), and the mechanism's name for the I/O
   mechanism, never the use case. Have it say which it chose and why, and confirm before it
   builds: every case built on the abstract names it by that path, so a later rename touches
   them all. You need to agree with the reasoning, not to know the vocabulary. Ask for the script
   built with `aeiou-build --hermetic --twice`, and a parameter file fitted to the capture, then judged
   against the trace. Use Claude Opus 5.5 or a more capable model for this step. (A person can do the same by hand: the builder's language is
   [aeiou-abstract(7)](man/aeiou-abstract.7.md), the shipped scripts are the examples.)
4. **Judge the abstract against the trace**, at its fitted parameters and against other seeds
   of itself, so it is not asked to be nearer the trace than it is to itself:

   ```
   aeiou dry-run x.ast.json --replicas 1 --params-file fitted.params.json --seed 1 --metrics-json abstract.metrics.json
   for s in 2 3 4; do aeiou dry-run x.ast.json --replicas 1 --params-file fitted.params.json --seed $s --metrics-json self$s.json; done
   aeiou-trace compare trace.metrics.json abstract.metrics.json --judge --self self2.json --self self3.json --self self4.json
   ```

   A row outside its tolerance means the script, not just a parameter, is wrong more often
   than not: back to step 3 with the rows.
5. **Commit it as a case** with its capture (`cases/<case>/captures/<capture>/`, the verdict
   in `capture.toml`), and regenerate the catalog: [workloads/README.md](workloads/README.md),
   "Adding one". Traces you may not publish stay out of the tree; the metrics document and
   the verdict are what is committed.
6. **Scale it.** The abstract is now a shape: a parameter file at a real job's sizes is a
   new case (path B), with no new trace.

**D. Play back one capture exactly.** `aeiou-trace export` writes the trace as the file the
runner's `trace` node executes literally, one lane per traced task, with no analysis:

```
aeiou-trace export trace.txt --root /mnt/data -o app.jsonl       # prints the sha256
```

then a builder script with one actor of `count=1` whose body is `w.trace("app.jsonl",
sha256)`, and `aeiou run` with `--replicas 1` ([runner/REFERENCE.md](runner/REFERENCE.md) §13).
It is that one capture and nothing more: one process on one host, at the sizes it was
traced at, in the order that day's timing produced, and never CLOSED, so it is not a
result to compare across systems. It is a quick check of a storage system against an
application, and a reference to run beside path C's abstract; it does not replace it.

**E. Understand an application from its trace.** Capture the strace as in path C, step 2, then
digest it:

```
aeiou-trace digest trace.txt --root /mnt/data -o trace.digest.json
```

On a terminal the digest first asks what the trace cannot decide: which application it is
(guessed from its paths and the records under `applications/`), the few options of it that
change its storage workload, and then, per site, facts such as how many files of a kind exist
at full scale and questions such as whether a set is read once per pass or drawn at random,
each with "don't know" among the answers. It prints a report of what it found and writes the
document, with the answers beside it as `trace.answers.json`, so the same trace and answers
give the same digest again with no questions asked. The digest is also where path C starts: an
abstract is fitted to it.

## Why another benchmark

Most storage benchmarks describe a workload as a probability per operation: so many percent
reads of such a size at such a queue depth. Real jobs are sequences, and the sequence is
what storage sees: the metadata calls around every file, the order a reader walks a
checkpoint, how far apart a block's write and its re-read are, which blocks are hot and for
how long. A probability mix has no sequence, so it can neither reproduce those effects nor
be checked against the application it claims to model.

An aeiou **abstract** keeps the sequence and makes everything the application draws at
random a *positional* function of a seed, so the workload is exact: two runs with the same
abstract, seed, instance count, and parameters issue the same operations on every system,
the run's **fingerprint** proves it, and the locality metrics of the stream are compared
with the same metrics taken from an `strace` of the real application.

## Theory of operation

An abstract goes through five stages, each a tool of the suite.

1. **Author.** A Python script declares the workload with the builder package: parameters,
   datasets (sample spaces that exist before the run), namespaces (the objects the run
   creates), and actors whose bodies are loops, bindings, forks into sub-actors, channels,
   barriers, emulated compute, and the I/O operations. The calls that look like I/O
   are declarations: Python runs once at build time and generates *structure*. `aeiou-build`
   runs the script (with `--hermetic --twice`, as CI does: in two isolated children whose
   hashes must agree) and writes the **AST**, one JSON document
   whose canonical SHA-256 is the workload's identity. The AST is the only thing the runner
   executes and the only thing an author publishes. Its slots are filled by **parameter
   files**, so one published shape carries several measured parameter sets.

2. **Check and dry-run.** `aeiou check` validates a document against the schema and the
   semantic rules. `aeiou dry-run` walks every actor instance without I/O and prints the
   operation counts, bytes, and the fingerprint: the order-independent hash of the multiset
   of positioned operations. It can print one instance's stream, and it can compute the
   stream's **locality metrics**: reuse distance, sequential runs, popularity skew, request
   sizes, fan-out and depth, read/write mix.

3. **Generate data.** `aeiou datagen` writes the datasets the abstract declares, container
   formats (TFRecord, tar, HDF5, Parquet) included, to directories or object stores: names
   from the pattern, sizes from the dataset seed, content from a positional generator with
   controlled dedupe and compression ratios, so any byte is a pure function of (dataset
   seed, file, offset) and nothing is stored to describe it. A manifest at each dataset root
   hashes to the **dataset id**, which a run checks before it starts.

4. **Run.** `aeiou run` executes the abstract against the storage under one of nine I/O
   backends (POSIX calls, io_uring, POSIX AIO, and libaio, each buffered or direct, and
   mmap), and the names it places in an object store through Apache `object_store`, blocking
   or async; one host or several through a TCP coordinator with no MPI. It checks every
   result structurally and never looks at the bytes; it reports latency histograms, per-step
   stall, host counters (tasks, io-wq workers, CPU, RSS, the mount's NFS RPC deltas), and
   the fingerprint, which must be the dry run's. A result is the abstract's hash, the
   parameters in effect, and the dataset ids.

5. **Calibrate.** `aeiou-trace` computes the same locality metrics from an `strace` of the
   real application and compares the two documents row by row against a tolerance per
   class; an abstract is accepted for a workload class when it is within tolerance of its
   application, and no nearer than it is to itself at another seed. For the dynamic half of
   the calibration, a trace can also be exported as the file a `trace` node executes
   literally, one lane per traced task, so the application's own call sequence runs through
   the same runner against the same storage.

### The ideas underneath

- **Randomness is positional.** A draw is keyed on (seed, actor id, the site of the draw,
  the enclosing loop indices). No draw counters, no shared random state, no clock, no
  completion order: every instance's stream can be computed alone, in any order, on any
  host, and the multiset of operations is fixed before the run.
- **Sharding is a formula.** `consume` draws samples without replacement through a keyed
  Feistel permutation of the dataset at position `g + G·(b·B + j)`, which splits an epoch
  over `G` instances with no coordination and no per-file data structure. Datasets of fifty
  million files cost nothing to hold.
- **The fingerprint is order-independent.** It sums per-operation hashes, so timing can
  never change it, and two runs that agree executed the same positioned operations.
- **Data is reproducible, not self-describing.** No block headers (they force a dedupe
  ratio of one); dedupe and compression are ratios the generator honours (dedupe in whole
  4 KiB blocks, near `D` where sizes vary or framing sits between samples:
  `runner/REFERENCE.md` §5); the runner checks
  counts and errnos only, and content verification is an offline tool, never in a scored run.
- **Datasets are sample spaces; the runner is format-ignorant.** A container format (Parquet,
  HDF5, TFRecord, tar) is a generic framing formula in the AST plus a reader protocol the
  builder emits as plain operations; the runner computes every offset from the formula and
  reads no container metadata.
- **Random access is the null model.** The structure storage can exploit in data-dependent
  workloads (reuse, skew, dependency shape, write-then-read lag) is expressed with positional
  distributions and `x @ i`, a binding read at an earlier index of its loop, and checked
  against traces.
- **The abstract declares its application's API.** A workload is comparable across systems
  only under the backend the traced application uses (`sync` for PyTorch, `mmap` for
  safetensors, `libaio` for DiskANN); any other backend is a different workload on the
  storage and the run says so. Anything an `LD_PRELOAD` shim could do under an unmodified
  application belongs to the system under test.
- **Access is layered, and one run may mix protocols.** Formats sit above the access APIs,
  and below them each choice is a separate axis: the protocol (POSIX or S3) and the
  endpoint of each dataset and namespace, the API, one per protocol (`--posix sync`,
  `io_uring`, `libaio`, …; `--s3 blocking` or `async`), the cache mode of the POSIX names
  (`--cache per-open` or `direct`), the transport (TCP or RDMA), and the buffer (host or
  GPU memory). Since the protocol belongs to a dataset or namespace rather than to the run,
  one run can read its prompts from a POSIX tier and its KV chunks from an object tier, as
  KV-cache engines with several storage tiers do, with the same op stream and fingerprint
  either way (decided 2026-10-09; the API and cache axes and the per-namespace protocol and
  `--endpoint` built, and the object engine's reads and writes on Apache `object_store`, blocking or async, beside any POSIX API;
  `PROJECT_BRIEF.md` §6 item 25).
- **Every option has a provenance.** Options resolve through the command line, the
  environment, a TOML file, and the default; what the identity depends on is the command
  line's alone; every invocation prints what it resolved and from where, and on several
  hosts the coordinator records every host's and prints what differs.

## The tools

| Tool | Language | What it does | Manual |
|---|---|---|---|
| `aeiou` | Rust | `check`, `dry-run`, `datagen`, `run` | [aeiou(1)](man/aeiou.1.md) |
| `aeiou-build` | Python | builder scripts to abstracts, hermetically | [aeiou-build(1)](man/aeiou-build.1.md) |
| `aeiou-params` | Python | parameter files: defaults, check, from real shards and archives | [aeiou-params(1)](man/aeiou-params.1.md) |
| `aeiou-datagen` | Python | container datasets through their format classes; deprecated, since `aeiou datagen` writes every format | [aeiou-datagen(1)](man/aeiou-datagen.1.md) |
| `aeiou-trace` | Rust | metrics of an strace or an object-store log, the `trace` node's file, the digest a fit is made from, and the comparison of the application's digest with the abstract's | [aeiou-trace(1)](man/aeiou-trace.1.md) |
| `aeiou-catalog` | Python | the workload catalog: records against their dictionary, each case's shape, `CATALOG.md`, each case's description in prose, and `describe` for any abstract | [aeiou-catalog(1)](man/aeiou-catalog.1.md) |
| `aeiou-header` | Python | the header bytes of an HDF5 file from libhdf5, run by `aeiou datagen` beside it | [aeiou-header(1)](man/aeiou-header.1.md) |
| `aeiou-launch` | sh | one `aeiou run`, `aeiou datagen`, or `aeiou-datagen` rank per host over ssh | [aeiou-launch(1)](man/aeiou-launch.1.md) |

The option layers and the config file are [aeiou-config(5)](man/aeiou-config.5.md); the
abstract, its JSON form, its rules, parameter files, and manifests are
[aeiou-abstract(7)](man/aeiou-abstract.7.md). Every tool reports a wrong command line in
one frame, listing every missing argument at once, and exits 2.

## Repository layout

| Path | What |
|---|---|
| `builder/` | The Python package `aeiou` and its six tools (`aeiou/`), and its tests (`tests/`). The workloads it builds live under `workloads/`. [README](builder/README.md), [reference](builder/REFERENCE.md). |
| `schema/` | The AST contract: the JSON Schema, the reference validator `check.py`, and the parameter-file schema. [README](schema/README.md). |
| `workloads/` | The committed abstracts, one directory per I/O mechanism under its category (`input-pipeline/map/file-per-sample/`, `kvcache/lmcache-local-disk/`, …): the authoring script and the AST generated beside it (never edited by hand), the capture kit (`kit/`), test-sized parameter sets (`params/`), and the cases, each a parameter set describing one workload with its description in prose and the captures of the traced application under it; the catalog, `CATALOG.md`, generated from the records in the vocabulary of `attributes.toml` (`DESIGN_REVIEW.md` §3.66). [README](workloads/README.md), [catalog](workloads/CATALOG.md). |
| `runner/` | The Rust workspace: the `aeiou` binary and `aeiou-launch`. [README](runner/README.md), [reference](runner/REFERENCE.md). |
| `man/` | The manual pages, in Markdown with man-page sections; the test suites hold them to the tools' `--help`. [index](man/README.md). |
| `QUICKSTART.md` | The guide shipped in the release tarball: first run, first bug report. |
| `CAPTURE.md` | The trace owner's guide to `aeiou-trace capture`, shipped in the release tarball beside it. |
| `.github/workflows/` | CI (`ci.yml`) and the release tarball (`release.yml`). |
| `PROJECT_BRIEF.md` | Requirements, decisions, open items (§6), and the one list of what is MLPerf-specific (§8). |
| `NAPKIN_MATH.md` | Memory and IOPS estimates, the risk register, the spikes. |
| `GRAMMAR_OPTIONS.md` | The semantic model and the authoring options; Option D, the Python builder over a JSON AST, is what was built. |
| `ABSTRACTS.md` | The target workloads written on paper first, the constructs they needed, and what each trace later corrected. |
| `DESIGN_REVIEW.md` | The reasoning log: every design decision with its date, what it replaced, and why. |
| `RC1_BUG_LOG.md` | The release-candidate review's bug log, append-only: each bug, its fix, and its evidence, replayable from the tag `pre-rc1-review`. |

## Technologies

**Runner (Rust, edition 2021).** `clap` for the command line, `serde`/`serde_json` for the
AST and the reports, `toml` for the config file, `sha2` for identities, `xxhash-rust`
(xxh3) for positional keys and the fingerprint, its own SFC64 for the positional payload,
`libc` and the `io-uring` crate for the backends, `anyhow` for errors. The object engine,
the cargo feature `object`, on by default: Apache `object_store` (S3), `tokio`, `futures`,
`bytes`; `formats`, also on by default, the container writers of `aeiou datagen`, with
`crc32c`. Blocking `std::net` for the coordinator, tokio only in the
object engine; no MPI. Linux interfaces: `io_uring` (with `SQPOLL`,
`DEFER_TASKRUN`, `COOP_TASKRUN`, io-wq worker caps), the kernel AIO calls, glibc POSIX AIO,
`mmap` with `madvise`, `O_DIRECT`, `posix_fadvise`, `mincore`, `/proc/sys/vm/drop_caches`,
`/proc/self/mountstats` for NFS RPC counts, `getrusage`, the rlimits and sysctls a run
checks before its gate.

**Builder (Python ≥ 3.12).** `jsonschema` is the only dependency of the package; `hatchling`
builds it and `uv` locks it. The `formats` extra brings the libraries of the format
classes, `pyarrow`, `h5py`, `numpy` (whose `SFC64` makes the payload, the Rust writer's
bytes), `crc32c`, and `xxhash`; the `s3` extra brings `obstore`, Python's binding of
Apache `object_store`, for `aeiou-datagen` into a bucket. PEP 578 audit hooks make the
hermetic build. `aeiou-catalog` ~~and the Python half of `aeiou-trace`~~ (`aeiou-trace` has none since 2026-11-01) is standard library only; `aeiou-header`
needs h5py, and the release ships it as one PyInstaller file carrying Python, numpy, and h5py.

**Contract.** JSON Schema draft 2020-12 for the AST and the parameter file; canonical JSON
(sorted keys, no whitespace, shortest-round-trip floats) under SHA-256 for identities.

**Calibration.** `strace -f --seccomp-bpf -ttt -T -y -v` of the real applications: PyTorch `DataLoader`,
NumPy, `torch.distributed.checkpoint`, safetensors, DiskANN, FAISS, vLLM with LMCache.

**CI.** GitHub Actions, four jobs: the builder tests with the hermetic rebuild of every
abstract against the committed ASTs and every parameter file against its abstract; the
runner's whole suite (`cargo nextest`), the object engine's tests against a pinned MinIO
included; the object engine's tests again in a build without `formats`, with
`aeiou-datagen` into the bucket read back to the dry-run fingerprint; and
the integration job that diffs the Rust checker against the reference checker, runs every
Python test against the binary (the container datasets to their fingerprints, the metrics of
an strace of the runner held to its own dry run), and checks the workload catalog. A test
skipped for something its job built fails (`AEIOU_REQUIRE`), and a job without something by
design (the quick job builds no runner) deselects what needs it, never skipping it
(`AEIOU_WITHOUT`). A tag `vX.Y.Z` runs a second
workflow that builds the release tarball and attaches it to a GitHub Release (`.github/workflows/release.yml`).

## Quick start

To run the benchmark, download a release: the tarball attached to every tag (the runner,
`aeiou-header`, `aeiou-launch`, the manual pages, the abstracts with their cases and catalog,
and the builder's wheel, one for x86_64 Linux and one for aarch64) needs no Rust, no Python, and no build;
[QUICKSTART.md](QUICKSTART.md) is the guide for it.

```
bin/aeiou cases                                                     # the use cases, and how to run each
bin/aeiou dry-run --case jpeg-50m --replicas 8 --seed 1
bin/aeiou datagen --case jpeg-50m --root /mnt/sut --param samples=4000
bin/aeiou run --case jpeg-50m --root /mnt/sut --replicas 8 --seed 1 --param samples=4000 --param steps=50 --results /mnt/results/jpeg-50m   # /mnt/results must exist, on other storage
```

### Building from source

A clone is for changing aeiou: authoring workloads, the runner, the builder. It needs
[rustup](https://rustup.rs) and [uv](https://docs.astral.sh/uv/getting-started/installation/),
and strace to trace; everything else is a version the checkout names (`DESIGN_REVIEW.md` §3.82,
§3.83), which they and `dev.sh` fetch: Rust (`rust-toolchain.toml`), the crates
(`runner/Cargo.lock`), uv's version, the Python (`builder/.python-version`, always one uv
downloads, never the system's), the packages (`builder/uv.lock`), and nextest, MinIO, and
cargo-llvm-cov (pinned in `dev.sh` by SHA-256, for x86_64 and for aarch64).

```
./dev.sh setup          # the runner (target/release/aeiou), builder/.venv, aeiou-header beside the binary
./dev.sh check          # CI's four jobs, the same steps (one: ./dev.sh check runner)
./dev.sh cov            # coverage of the Rust and the Python, per file
runner/target/release/aeiou cases      # the runner
builder/.venv/bin/aeiou-build --help   # the Python tools, every one in builder/.venv/bin/
```

The Python tools run in `builder/.venv` by their own first line, from any directory, with
nothing to activate. `pip install -e builder` takes none of these pins: a tool run from a
checkout under another Python says so on stderr, and the tests refuse any package that is not
`uv.lock`'s.

The workloads shipped as abstracts: small-file training, large-sample training (`.npz`),
checkpoint write and restore (`torch.distributed.checkpoint`), model load (safetensors),
DiskANN search and index build, IVF search (FAISS), KV-cache serving and a shared KV store
(vLLM with LMCache), and streaming training over TFRecord, Parquet, and HDF5 containers.
The eight application workloads have each been traced against their real application (two
of them, model load and IVF search, read through a mapping, which an `strace` cannot see,
so their fit rests on exact call counts and a page-residency probe instead); the container
workloads' reader protocols were traced at the library level, pyarrow, h5py, and `tarfile`
on a loopback NFS mount, TFRecord's from source.

## Status (2026-11-12)

A working proof of concept, measured so far on ext4 and on a loopback NFS v4.2 mount on
one development box, whose GPU has now replayed the agentic KV-cache load through vLLM and
LMCache (item 21: `keep` measured, buffered and `O_DIRECT` both traced; the buffered replay corrected 2026-10-08 and the main agent's and sub-agents' prompts modelled apart, its pair not yet accepted; run again at three times the engine's KV pool, that pair accepted (again since 2026-11-06, the sub-agents' side runs modelled), the engine and CPU tier a fixed reference, item 24; the context tree as a digest finding not built, item 69). Built and tested: everything described above, the nine backends, the
multi-host coordinator (two ranks on `localhost`), the limit checks, the cold-start
controls, the JSON report, the locality metrics on both sides with tolerances (over extents, byte ranges, since 2026-10-22, `DESIGN_REVIEW.md` §3.79), the `trace`
node under every backend, the option layers, the usage-error frame, and `datagen` across
hosts with `O_DIRECT` (each host its slice of the ids, one manifest once every host has
reported; the launcher takes host files and `pdsh`-style ranges), and `aeiou-datagen`, the
container writer, across hosts the same way, speaking the same coordinator protocol
(2026-10-11), and `aeiou datagen` writing TFRecord and tar itself behind the cargo feature
`formats`, the Python writer's bytes at two to four times its speed, and HDF5 with its
header from `aeiou-header`, a one-file tool beside `aeiou` that rank 0 alone runs, and Parquet by our own
writer, pyarrow's bytes but for `created_by` (2026-10-12), and the datagen manifest written from
the start with its progress, and `datagen --resume ROOT`, which finishes a corpus from that
manifest alone on any host count, and `datagen --grow N ROOT` and `--shrink N ROOT`, which
make a corpus the one a datagen of count N writes, and `datagen --settle ROOT`, which keeps
what an interrupted one reached at whole directories, every datagen handing its ids out in
id order from one queue on rank 0, and Ctrl-C stopping every host with the manifest true
(2026-10-12), and contract 0.8, one dataset shape: a `layout` (`whole`, `chunked`,
`compound`, `array`), an `access` (`map`, `stream`, `indexed`), and `format.framing`
(2026-10-13, `DESIGN_REVIEW.md` §3.72), and contract 0.9, a consumed dataset's `inventory`
(the same day, §3.73), and contract 0.10, a pattern's divisor named by a parameter
(`{id div files_per_directory}`) and the layout parameters' standard names (the same day, §3.75), and the step barrier every step by default in the training workloads, its latency measured on up to 32 ranks (2026-10-14, §3.71 point 4), and the abstract in prose: every case's `DESCRIPTION.md`, a paragraph and an account generated from its AST, parameters, records, and shape, each paragraph in `CATALOG.md`, and `aeiou-catalog describe` for any AST (the same day, §3.76), and the release-candidate
review (2026-10-14 to 2026-10-16, `RC1_BUG_LOG.md`: 176 bugs, each fixed with its evidence)
and release 0.2.0 (2026-10-16), then 0.2.1 the same day, every build with the object engine and
the container writers (`object` and `formats` default features, `DESIGN_REVIEW.md` §3.65), then 0.3.0 (2026-10-24), an aarch64 tarball beside the x86_64 one, each built natively (§3.84), then 0.4.0 (2026-11-04): `aeiou-trace` in Rust (its metrics, export, digest and interview, and compare, §3.89), the filesystem API sweep's fixes (`FS_API_SWEEP.md`), and `aeiou-trace capture` with its strace and eBPF sources and the request library (§3.96), then 0.5.0 (2026-11-24): the eBPF source's io_uring requests, faults on mappings, libaio and POSIX AIO completions (§3.98), no secret in a capture (§3.97), timelines in the contract and their run side, planner and executor (contracts 0.15 to 0.22, §3.99), the cache statements (from 0.18), a range of accepted contract versions (§3.100, brief item 80), and the tiered KV abstracts on LMCache's multi-process server, G3 and G4 together, a cache one layer since contract 0.29, the floor every committed abstract carries (brief items 70, 74, 78, 82); an abstract of 0.4.0's contract (0.14) is not read by 0.5.0, then 0.6.0 (2026-12-03): a timeline ordered by the run, its order log, the dry run fed it, and the demand fingerprint (contract 0.30, brief item 83 (i)), a node's timeline with caches and resources counted (0.31) and the storage's answers that steer the G4 adapter (0.34), the gate after a run of several hosts (brief item 84), the run's size in replicas, `--gpus` dropped, the accelerator and the model's architecture with every result (0.32, brief item 85), one namespace in a document (0.33, brief item 86), and `group` (0.35, brief item 87); an abstract of 0.5.0's floor (0.29) is not read by 0.6.0, whose floor is 0.33, then 0.7.0 (2026-12-04): load points and the SLA (brief item 83 (i)): a run's directory (`aeiou run --results PREFIX`), a measured `group` in place of `span` with its confidence bound (contract 0.36), a lane's demand clock, a `compute`'s recompute off it, and a timeline's judged `window` (0.37), a store of `present: touch` in a measured group, a namespace's `state` made by `aeiou datagen` as the history before time zero leaves it, on one host and several (0.38, brief item 59), what a run reports (its identity, each measured group's p90, its p99's bound, the host's late share, the latency added, the recompute time, each cache's fill, and the case's floor), and a measured group's `key` and `close` and the `count` statement (0.39); an abstract of 0.6.0's floor (0.33) is not read by 0.7.0, whose floor is 0.36, then 0.8.0 (2026-12-09): a draw's site named by its binding (contract 0.40, brief item 91) with `aeiou-catalog write --same-plan` as its guard, the Scout case moved to B200 in FP8 (`agentx-scout-b200`, the H100 case retired; brief item 90) with `aeiou dry-run --instances`, the KV session generator's fidelity against the AgentX corpus (brief items 71 and 74: the held-out harness `kit/heldout.py`, the tolerance file and its verdict, the main agent's shared prefix and prefix breaks, its second prompt, and a session's traits drawn together with its pace; Scout at 190 sessions a copy), and the Scout case step by step in `QUICKSTART.md`; its floor is still 0.36. Then 0.9.0 (2026-12-18): IO500 as a validation of aeiou (brief item 88): contract 0.41 (`hook`, `clock` and `emit`, a namespace's `content`, `hosts` and `host_ranks`), 0.42 (the `access` op, `permute` with IOR's LFSR, a content's `field`), and 0.43 (`name_matches`, `table`); IO500's seven mechanisms under `workloads/benchmarks/io500/`, each judged against a capture of real IO500, and the contest package (`kit/contest.py`, IO500, IO500 without its verification, and aeiou's `suite` in turn on the same clients; `QUICKSTART.md`'s "IO500 against aeiou"); the digest's gaps found by a blind test and fixed (G18 to G27) and the application records of IO500 and its tools; the runner's cost an op cut (unkeyed hashing, paths built with no allocation, the payload made two blocks at a time and timed apart, no record kept per created path, and brief item 94's lowering: parameter-only expressions folded once); its floor is still 0.36. Then 0.10.0 (2026-12-29): the KV generator's fidelity (brief item 74: a session drawn whole as one of the AgentX corpus's session trees, with a common prompt trace and AgentX's reader, a main agent's waits in two modes, its growth by its request's index, a sub-agent's opening from its sibling's, and every side of the verdict on the same sessions; Scout at 175 sessions a copy, calibrated over forty-eight seeds), the KV workload's pass and fail criteria and its steady-state start (brief item 97, the start built and off by default, the design files `BENCHMARK_DESIGN.md` by mechanism and case), `ANALYSIS_LESSONS.md` (brief item 98), and the B200 kit, a real engine under the Scout case's load, traced, shipped in the tarball (brief item 99); its floor is still 0.36, then 0.10.1 (2026-12-30): the Scout case end to end under `aeiou run` (brief item 101), the bugs of three reviews (`RC2_BUG_LOG.md`, `RC3_BUG_LOG.md`, `RC4_BUG_LOG.md`), among them a wheel without its `schema/` and a B200 kit that could not finish, and nine cases with new locks (`parquet/imagenet-rows`, both of `diskann-search`, `faiss-ivf-ondisk`'s, both of `safetensors-load`, and the three of `lmcache-local-disk`), whose results by workload id are not 0.10.0's, then 0.10.2 (2026-12-30): the 174 bugs of a fourth review (`RC5_BUG_LOG.md`), among them a rank 0 whose own name is its loopback address, where no other host reached it, and a B200 kit that ends a floor with one failed request in a thousand or fewer as `done, but`; ten cases have new locks, their plans unmoved (the five of `npy-per-sample`, both of `lmcache-shared-fs`, both of `safetensors-load`, and `faiss-ivf-ondisk`'s), so their results by workload id are not 0.10.1's, and a corpus of `lmcache-shared-fs`'s `sysp` and `subp` made before is made again, then 0.10.3 (2026-12-30): the 31 bugs of a fifth review (`RC6_BUG_LOG.md`; its minor findings, listed and not fixed, in `RC6_MINOR.md`), among them a KV run's report that showed nothing of a host that stood still, which now gives the operations each request waited for, a trace taken under a symbolic link that lost half its calls, and secrets left in `capture.json`; both cases of `diskann-search` have new locks, their plans unmoved, so their results by workload id are not 0.10.2's, then 0.10.4 (2026-12-31): the 43 bugs of a sixth review (`RC7_BUG_LOG.md`; its minor findings, listed and not fixed, in `RC7_MINOR.md`), among them a trace's files mixed up between processes and hosts, an export of today's `mv` that could not be replayed, and passwords left in a report or a capture; `dcp-load` reads each item's end as torch does on a file system of 4 KiB blocks and `diskann-build` a base of 64 MiB or less in one read, so `dcp-load`'s four cases and `sift1m-13-shards` have new locks, their plans unmoved, and their results by workload id are not 0.10.3's; a trace exported before is exported again before it is replayed, and parameters made before by the kits of `dcp-load`, `faiss-ivf-ondisk`, and `diskann-search` are made again, then 0.10.5 (2026-12-31): the 26 bugs of a seventh review, of the trace tools and the scripts that make parameters (`RC8_BUG_LOG.md`; its minor findings, listed and not fixed, in `RC8_MINOR.md`), among them a person's log that `--clean-namespaces` deleted after a replay, and a digest's saves, writers, and retention counted wrong; `file-per-sample` reads an image as Pillow does on a file system of 4 KiB blocks, about a seventh of the reads planned there before, so `imagefolder-jpeg` and `jpeg-50m` have new locks, their plans at 1 MiB unmoved, and their results by workload id are not 0.10.4's; digests whose saves, writers, or retention were relied on are made again, and so are `dcp-load`'s parameters of a nested checkpoint, then 0.10.6 (2026-12-31): the 15 bugs of an eighth review, of the same tools and scripts (`RC9_BUG_LOG.md`; its minor findings, listed and not fixed, in `RC9_MINOR.md`), among them a digest that decided epochs stopped early to be a draw with replacement, a Keras, HDF5, or `.npz` checkpoint to be none, and one process's resume to be an index search, and replays of a `cmake` build, of a script that appends to a log and reads it, and of `dd oflag=direct` that stopped; `diskann-build` plans the writes of its vectors' rows as DiskANN makes them (at 200 dimensions and more the plan had up to half again as many, or, where the C++ library is older than GCC 13's, as on Ubuntu 22.04, as few as a seventh), so `sift1m-13-shards` has a new lock and workload id, its ops unmoved, and its results by workload id are not 0.10.5's; parameters of `diskann-build` fitted to a trace are made again, and so are digests whose selection, order, rewrites, retention, or restores were relied on, then 0.10.7 (2027-01-01): 15 bugs of a ninth review, of the same tools and scripts (`RC10_BUG_LOG.md`; its findings not fixed in `RC10_MINOR.md`), among them a digest that decided a loader which opens a shard for each record to be a draw of shards, a killed `strace` capture read as whole, the keys of an S3 server access log decoded once where S3 encodes them twice, replays of programs that hand files to one another, or that only open an `io_uring`, refused, and a person's file listed as the trace's after a rename or an exchange; `aeiou-params safetensors` takes a vocabulary `--tp` does not divide and says where every rank is planned to read much of the model whole, as with Mixtral and OPT, whose parameters are made again with the options its manual page gives; `cc_timing.py` no longer counts a sub-agent's transcript as a session; no committed case's lock or plan moved; digests of such loaders and replays' trees of such traces are made again, then 0.10.8 (2027-01-01): 9 bugs of a tenth review, of the same tools and scripts (`RC11_BUG_LOG.md`; its findings not fixed in `RC11_MINOR.md`), among them a digest that took a training set of one `.pt`, `.npz`, or `.h5` file a sample for searches inside one file, a person's file opened to read and write listed as the trace's, which a replay with `--clean-namespaces` removed, replays refused of logs followed by `tail -f` or appended to by several processes and of object logs that list a prefix they fill, and a KV fit that shared every session's first prompt for one edited message (`--main-prefix` now states a shared prompt); training sets not read whole, as a few columns of Parquet files, are still digested as searches, which the report now says; no committed case's lock or plan moved; digests of such training sets, exports of such traces, and KV parameters fitted to one's own traces are made again, then 0.10.9 (2027-01-01): 12 bugs of an eleventh review, of the same tools and scripts (`RC12_BUG_LOG.md`; its findings not fixed in `RC12_MINOR.md`), among them a replay on a copy that followed a symbolic link out of `--root` and removed the original's files, now refused; a job that resumed from its checkpoint digested as a KV cache; a scan of files in the order of their names not taken for one; the true number of passes refused; a replay of pyarrow's directory markers that hid the data under them; a shared system prompt fitted as each session's own; and a case's `[[constraints]]` dropped without a word; a search of several files is now asked a data set's questions too; no committed case's lock or plan moved; exports of object logs, KV parameters fitted to one's own traces, locks of one's own cases with `[[constraints]]`, and digests of resumed jobs and of scans in the order of names are made again. The workload catalog
(2026-10-10, `workloads/CATALOG.md`; seventeen categories since 2026-10-11, AI and not, each
with its directory, ~~twelve~~ eleven of them still empty): ~~thirteen mechanisms and twenty-six cases~~ ~~seventeen mechanisms and thirty-one cases (2026-12-14, IO500's four with their example cases, brief item 88)~~ twenty mechanisms and thirty-eight cases (2026-12-16, IO500's seven with their example cases, its whole run `suite` among them, brief item 88) under
`workloads/` (~~fifteen examples, one use case, ten `unsettled`~~ ~~seventeen examples, three use cases, eleven `unsettled`~~ twenty-four examples, three use cases, eleven `unsettled`), each labeled in the vocabulary of `workloads/attributes.toml`, with the shape
its dry run measures, checked in CI by `aeiou-catalog`. Use cases and the lock (2026-10-22,
`PROJECT_BRIEF.md` §6 item 33, `DESIGN_REVIEW.md` §3.78, `runner/REFERENCE.md` §17): contract
0.11 (required parameters, the `scale` tag, values the storage reports, `st_blksize`),
parameter files of version 2 whose entries are locked, default, or required, combined by
agreement, a benchmark's rules file, and `aeiou-params lock`, which writes a case's
`case.lock.json` (re-locked by `aeiou-build`, checked by `aeiou-catalog`); `run`, `dry-run`,
and `datagen` by `--case NAME` or `--case-file`, the workload id beside the lock's hash,
constraints on the `fact.` and `result.` names judged at resolve, at the gate, and after the
run (exit 3 for a valid run that did not pass), and the step-time histograms with the ten
slowest delays; the five input-pipeline abstracts take their job and GPU values from cases,
`npy_per_sample`'s from the use case `unet3d-h100`, and since 2026-10-23 `dcp_save` (item 38's
first), its write buffer the `st_blksize` of its output namespace, read by a probe file
(contract 0.12), `dcp_load`, its read buffers the `st_blksize` of its input namespaces, and the
three LMCache abstracts, the model's, the deployment's, and the load's values (contract 0.13:
rule V3 judges a required parameter in an `at` offset when its value is given),
`safetensors_load`, the model's shards and tensor table and the deployment's `tp`, and
`diskann_build`, the base's shape, the build's configuration, its graphs, and its compute, and
`diskann_search`, the same index, the search's configuration and load, and its CPU, and
`faiss_ivf_ondisk`, its index, the search's configuration and load, and its CPU, the prefetch
threads derived.

`aeiou-trace capture` (2026-11-03, brief item 54, phase 1, `DESIGN_REVIEW.md` §3.96) starts a
real application under strace after checking the node, and with `--ranks` every node and
across them (any failure starts no node; waivers only by name), and writes the trace beside
its record, `capture.json`; on several nodes, through `aeiou-launch` or inside the
application's own launcher, the commands start at one barrier, each clock is measured
against rank 0's, and rank 0 writes `capture-set.json`. The trace owner's guide is
`CAPTURE.md`. Since phase 2 (the same day) a capture with an `--endpoint` preloads the
capture's library (`libaeiou_capture.so`, in the tarball's `lib/`), which records the heads of
the application's HTTP requests and responses seen through a shared libssl or libc's socket
calls, credentials never kept, into `requests.jsonl`, and sends each endpoint an anchor
`HEAD` at the start and the end; `metrics`, `export`, and `digest` take the capture directory.
Since phase 3 (the same day) `--source ebpf`, and `auto` where it can load, traces the same
calls with probes the binary carries (aya, on the raw tracepoints, the BPF object built from
`runner/capture-ebpf/` with a pinned nightly), at a fraction of strace's cost a call, the
records converted to strace's own text so every reader is unchanged; it needs root or the
file capabilities `cap_bpf,cap_perfmon` once per node, and any lost event is loud.
Since 2026-11-04 (brief item 62, §3.97) no secret of the owner's is in a capture: the strace
line prints `execve`'s arguments and environment as addresses and no call's bytes, as the
eBPF source already did, `capture.json` keeps the command line with every value named as a
secret and every URL's password redacted (`--argv none` the program alone), and `metrics`
and `digest` warn of a trace taken by hand that prints them.
Since 2026-11-04 (brief item 54 phase 4, step 1, §3.98) the eBPF source traces `io_uring`'s
requests too, where the kernel has its tracepoints: each request as the kernel takes it and
each completion, written as `aeiou_uring_sqe` and `aeiou_uring_cqe` records after a header of
the trace's format (`runner/REFERENCE.md` §13), and read as the calls they do, one
`io_uring_enter`'s a fan-out; a capture of this runner's own `--posix io_uring` engine, with and
without SQPOLL, reads as its `--posix sync` run does.
Since 2026-11-04 (phase 4, step 2, §3.98 "Phase 4 step 2") it traces the page faults on mappings
of files too: a thread's faults on a file, one after another at one stride and ended by a quiet
time (`--fault-gap`, 1 ms), written as `aeiou_fault` runs and counted by `metrics` apart from
the calls (`faults`), not replayed by `export` (brief item 65); the `fault-around` check makes
a capture where the kernel maps no page beside a faulting one (`fault_around_bytes` at one page: set and
put back by root, else set by the owner or waived); a fault still maps the whole folio its page
is in, up to 2 MiB, which no setting changes (the pages each mapped, brief item 67). Decided with it: the abstract holds what the
application demands, and readahead, caching, and the rest of the storage stack's response are
the system under test's, judged by the performance it delivers.
Since 2026-11-04 (phase 4, step 3, §3.98 "Phase 4 step 3") it traces libaio's completions too:
when the kernel posted each request's result (`aeiou_aio_issue` and `aeiou_aio_complete`
records), so a request counts at its completion with the bytes it moved, paired by a number,
not by the reused `aio_data`, a completion inside its `io_submit` (buffered kernel AIO) and one
read from the ring with no call are noted; a capture of this runner's own `--posix libaio`
engine, buffered and direct, reads as its `--posix sync` run does.
Since 2026-11-05 (phase 4, step 4, §3.98 "Phase 4 step 4") it traces POSIX AIO when run as
root (a uprobe needs `CAP_SYS_ADMIN`; under file capabilities, brief item 68): uprobes on
glibc's `aio_read`, `aio_write`, `aio_fsync`, `lio_listio`, `aio_return`, `aio_suspend`, and
`aio_cancel` record who issued each request and when (`aeiou_aio_read` and its kin), and an
`aeiou_aio_serve` names the request a glibc helper thread's `pread64` or `pwrite64` serves, so a
request counts once, in the thread that issued it, where strace sees only the helper's call; a
capture of this runner's own `--posix posix-aio` engine reads as its `--posix sync` run does.

`aeiou cases` (2026-10-23, item 40) lists the use cases a binary can run by `--case NAME`,
filtered by the catalog's attributes (`--where ATTR=VALUE`, `--where ATTR!=VALUE`), and shows
one with the commands that run it; it reads `workloads/catalog.json`, which `aeiou-catalog
write` generates beside `CATALOG.md`, and its `--help` gives the whole vocabulary.

Contract 0.15 (2026-11-12, brief items 71 and 72, `DESIGN_REVIEW.md` §3.99, provisional until a
second workload uses it): the `timeline`, lanes planned together and walked in planned order
(`publish`, `published`, `entry`, a `parallel` not joined), `prev`, the value a binding took
in its loop's previous iteration, and the `array`, values drawn once by position; rules V30 to
V32 in both checkers. `aeiou check` and `aeiou dry-run` walk a timeline; `aeiou run` refuses
one until its run side, issuing each lane's ops at their planned times, is built (item 72 (7)).

Contract 0.16 (2026-11-12, brief items 71 and 75, `DESIGN_REVIEW.md` §3.99, provisional likewise):
the `seq`, a sequence of blocks kept as a shared tree (`fresh`, `shared`, `prefix`, `cat`,
`seq_len`, and `chunk_key`, a chunk's key from every block up to its end), and a timeline's
`caches`, tiers that keep everything or evict the least recently used past a capacity, met by
`lookup` in planned order; rule V33 in both checkers. Item 75's cache is built for one tier and
LRU; ~~LMCache's watermark eviction, vLLM's GPU pool as a tier, and the engine's queue are not~~.
Contract 0.17 (the same day): a timeline's entries in groups, so the sessions of one engine
share its timeline and cache while each draws from its own prompts.
Contract 0.18 (the same day, the user's choices): tiers as general pieces with each system's
policy written in the abstract: a victim `order` of expressions, holds, `full` (skip, wait, or
fail), a timeline's counted `resources` with `acquire` and `release`, and `now`; rule V34. With
them vLLM's GPU pool and the engine's request slots are written in an abstract and held to the
reference request by request. Not built: ~~LMCache's watermark eviction (a timed trigger), what an
eviction issues (an unlink, a write to the tier below),~~ `preempt`, and Dynamo's tiers.
Contract 0.19 (2026-11-13, the user's answers): timed eviction (`evict {every, when, count}`,
the rule an expression over what the tier holds), an eviction body run for each victim on
eviction lanes (an unlink is an op of the plan), and `probe`, `touch`, and `store` over a range
of chunks or an array of them (a store's `taken`, what it newly stored, and `present: renew`),
so G2 above G3 (NVIDIA's names, adopted the same day) and LMCache's planned drop are
written in the abstract; rule V35. ~~Not yet written with them: the KV abstract's G2 and G3.~~
Written with them (2026-11-13, the user's choices): `lmcache_local_disk_tiered`, beside
`lmcache_local_disk` in its mechanism, the AgentX session generator (`kit/agentx.py sessions`)
on one engine with G1, G2, and G3 at the WG's example sizes and ~~the in-process connector's traced
chunk calls~~ (since 2026-11-23, brief item 70) the multi-process server's `fs_native` adapter's calls and lookup rules, the G4 abstract's with one adapter, its case `agentx-tiered` unsettled ~~and dry-run only until item 72 (7); the older
abstract and its four cases stay runnable until then~~, run since item 72 (7); the older
abstract (the slot model) and its four cases retired 2026-11-14, their captures kept as the
kit's evidence (`kit/captures/`). Its G1 and G2 issue no ops, only G3 does;
G3 and G4 active together in one abstract is queued (brief item 78).
Contract 0.20 (2026-11-13, the first step of item 72 (7)'s run side, `DESIGN_REVIEW.md` §3.99, the
note "The run side of timelines"): a timeline's store `workers`, `submit`, a body run on a worker
lane at the submitting lane's planned time, and `span`, the part of a lane whose storage wait D a
run will measure; rule V36. The plan only: `aeiou run` still refuses a timeline. The tiered
abstract's G3 writes are on store workers and its reads a span, its fingerprint unchanged.
The planner (2026-11-13, step 2, `runner/REFERENCE.md` §2): a timeline's walk as owned records,
each with its executor lane, planned time, and path-order edges, `dry-run` driven by it. The
executor (step 3, `runner/REFERENCE.md` §2): `aeiou run` issues a timeline's ops at their planned
times plus each lane's lag under `--posix io_uring` and `libaio`, and (step 4) under the blocking
backends, the tiered abstract's declared API included, a thread each live lane. Step 5's first
part (2026-11-14): each `span`'s D, from its launch to its last op's completion, and the body
lanes' final lag, in the text and JSON reports and as `result.span.SPAN.*` and `result.lag.*`
for a case's constraints. Contract 0.25 (2026-11-22, brief item 78): a `probe` over several tiers, the leading run of the keys some tier holds and which tier serves each, LMCache's lookup over two L2 adapters; with it `lmcache_local_disk_tiered_g4`, G3 and G4 active together, each a namespace of its own placed by `--endpoint`, and the what-if case `agentx-tiered-g4` (`unsettled`; LMCache's multi-process server, the one with two L2 adapters, captured 2026-11-22, and since 2026-11-23 the abstract's calls on a chunk file are its `fs_native` adapter's, a temporary file and a `rename` for a store, a held chunk never rewritten, a `stat` of every key looked up in each tier and before every store, the lookups and loads on each adapter's four workers; brief item 74). Contract 0.26 (2026-11-23): a `submit` its span waits for (`join`), the span's D and its lane holding the wait for bodies that workers carry, LMCache's loads; run side only, nothing in the plan or the fingerprint (not done: an adapter's unlinks are still on eviction lanes of their own). Contract 0.28 (2026-11-23): `holds`, `set`, `run`, and `below`, what a tier holds of a key range as a set and sets combined and measured, so that a lookup's rules (which run is the hit, which tier serves a key) are the abstract's statements and not the instruction's; the G4 abstract's lookup is written from them, a probe over several tiers used by no committed abstract now (plan side only; not done: ~~one cache a layer and the tiers gone, stage 2, undecided~~ built the same day as contract 0.29). Contract 0.29 (2026-11-23, brief item 82 stage 2): a cache is one layer, a timeline's `caches` a list of them with no tiers under a cache, and `holds`, `touch`, and `store` name a cache alone; a cache's fill is the expressions `used: CACHE` and `entries: CACHE`, on a lane and in its own eviction rule; removed are `probe` (of one tier, now a `holds` and its `run`, which the builder's `probe` writes; of several, the sets of 0.28), the statement `used`, a store's `bind`, and `present: renew`; the builder's caches are objects (`g2 = cache(...)`, `g2.used`). Not an addition, so the floor of the versions read rose from 0.23 to 0.29, the first time: every committed AST carries 0.29, and every lock, workload id, and shape hash changed; no fingerprint did (the two KV abstracts plan the same ops at seeds 1 and 2 of their cases; the others changed in their version alone). Plan side only. Not done: a store's `present` from sets; the vector database's functions (brief item 81). Contract 0.27 (2026-11-23): `used`, a tier's fill read by a lane, what the G4 abstract decides its load by: every chunk of a lookup's hit that G2 lacks is loaded, the ones the GPU holds too, all of them when G2 has room and none when it has not, as LMCache's multi-process server does (its source read, not traced; plan side only; not done: ~~the loads submitted only once every adapter's lookup has answered~~ (built the same day: a span `lookup` and a span `load` in turn, no contract change)). Contract 0.24 (2026-11-22): a `span` outside a timeline, the elapsed time of its body each time it is entered, reported as a timeline's spans are; the first addition under the version range (brief item 80, built the same day: a document carries the lowest contract version that holds what it uses, so no committed AST, lock, or workload id moved for it). In use since the same day in `dcp_save` (span `shard`, a rank's shard file from `mkdir` to `close`) and `dcp_load` (span `load`, a rank's restore to its shard's close); not in `diskann_search`, whose span of a query's rounds is left out by decision: its new sample puts a row of `sift1m-cache`'s capture outside tolerance (a row at the edge of it before), and it waits for the work on the vector database cases (brief item 81, queued, not started). Contract 0.23 (2026-11-22, `DESIGN_REVIEW.md` §3.100): `probe`, `touch`, and `store` act on key ranges, a key any integer, `store` does what `lookup` did (`present: touch`, `hold`, `found`), and the `lookup` and `choose` nodes are builder functions. Contract 0.22 (2026-11-14, `DESIGN_REVIEW.md` §3.100): a `submit`
body and an eviction body read no `published` and no `entry`. Contract 0.21 (the same day): a span's `staging`, the workers whose
staging its reads draw on while in flight, so staging counts loads beside pending stores; a run
whose staging overflowed (a store would have been dropped) is invalid, and so is one whose host
lateness p99 passes 10 ms; `--lag-ceiling SECS` and `--on-certain-failure stop|continue`
(default stop: at a would-be drop, the ceiling, or a case's window constraint already lost, the
run issues nothing more and reports where it stopped). ~~`--series FILE`~~ `--series` (with `--results`, since 2026-12-03), a JSON line a second of
run time and of planned time for each instance (ops by kind, bytes, write latency, edge waits,
lateness, live lanes, staging, the workers' backlog, the eviction backlog, the planner's lead,
eviction batches), its peaks and the edge waits in the reports, with each workers' backlog peak
and each eviction batch's duration and overage past the next batch's planned start;
`--emit-trace` writes a timeline's ops at their planned times, each executor lane a lane. Not yet
in the series: the tiers' capacity held. `agentx-tiered` ran on a local disk at one session
(2026-11-14, valid, its fingerprint dry-run's, no G3 reads at a size a local disk holds); ~~next:
`lmcache_local_disk` retired~~ then `lmcache_local_disk`, the slot model, and its four cases
retired (2026-11-14), the mechanism's captures kept in its kit, outside the catalog.

A timeline whose order follows the run (brief item 83 (i); decided 2026-11-27, `DESIGN_REVIEW.md`
§3.100): contract 0.30's `order: "run"`, and, first under a simulated run, the walk fed with
each op's completion, its log, and the log's replay (2026-11-29, `runner/REFERENCE.md` §2). On
the two-adapter KV abstract with its tiers made small, storage that answers at once is asked
the plan's ops, a read of 500 ms changes the loads, stores, and unlinks, and the log replays
to the same ops at the same planned times. The same day: `aeiou run` feeds such a timeline
under every POSIX backend and writes the clocks it fed (~~`--order-log DIR`~~ `order/` in the run's directory, `--results`, since 2026-12-03, required for one);
`aeiou dry-run --order` ~~DIR~~ RUN walks the run from that log, to the run's fingerprint; the
`demand` statement (rule V37) states what a lane asks, its hashes summed to a demand
fingerprint that the dry run and the run print and `aeiou run --expect-demand` checks; and
both KV abstracts are opted in, their timeline of run order and every prompt and session
stated as demand, carrying contract 0.30, their plans and fingerprints as they were. Not done:
a run of the case's size on a system, ~~the demand merged over several hosts, a gate on a
stored chunk found missing~~ (built 2026-12-02 with brief item 84's stage 3: the demand summed
over the hosts, and the gate after the run, where a chunk found missing on a private directory is
an illegal answer), load points and the SLA.

The KV workload as a node's (brief item 84, stage 1, 2026-12-01; `DESIGN_REVIEW.md` §3.100, the
note "Item 84's contract: designed and approved"): contract 0.31's caches and resources declared
`count` times and named by `index`, `member` in an eviction body, a `parallel` over `from` and
`step`, and a timeline keyed by its lanes; both KV abstracts an actor `node` of `nodes`
instances, each with `copies_node` engines (their G1 and slots) and `servers_node` LMCache
servers (their G2, a G3 directory of their own, made at the node's start, and their books of
G4), session s on node s mod nodes (until item 85's stage B, below), its demand the same however the sessions are spread, by
dry run. Not done: ~~the answers that steer on a shared adapter (stage 2)~~ (built 2026-12-02, contract
0.34: `answered`, `answer`, and `keep`, the order log `aeiou-order 2`, the G4 abstract steered by
its storage's answers; `DESIGN_REVIEW.md` §3.100, the note "Item 84's stage 2 built"), ~~several hosts (stage
3)~~ (built 2026-12-02: the gate after the run, each host judging its storage's answers by every host's
changes of names, the clocks' offsets taken out, `--stale-window`; the note "Item 84's stage 3: the gate,
decided and built")~~, and the run's size in replicas (item 85)~~.

The run's size in replicas (brief item 85, stage A, 2026-12-01; `DESIGN_REVIEW.md` §3.100, the
note "Item 85: replicas, designed and approved", E1 to E3 and E7): contract 0.32, the floor
raised, reserves the run's scale, `replicas` (`--replicas R`, in place of `--gpus`, dropped),
`tp` and `pp` (a case's, 1 when absent), and `gpus`, R × TP × PP; an actor's default count is
R, and `dcp_save`, `dcp_load`, and `safetensors_load` count one actor a GPU. Every abstract
regenerated and every lock re-locked; every committed case's fingerprint unchanged but
`five-tensors`'s (one replica of 8 GPUs where it ran 2 of its TP-8 group). Every result prints
replicas, TP, PP, and GPUs; the facts are `fact.replicas`, `fact.gpus`,
`fact.min_samples_per_replica`, `fact.max_replicas_per_host`. ~~Not done: stage B, the KV
abstracts' nodes derived from `gpus_node` and TP × PP, a file a KV rank, and the
Llama-4-Scout case (E4 to E6).~~

Item 85's stage B (2026-12-01; `DESIGN_REVIEW.md` §3.100, the note "Item 85's stage B: the
nodes and the rank files built"): the KV abstracts' copies are the replicas, `max(1, gpus_node
div (tp × pp))` a node, the nodes as many as they fill (`nodes` and `copies_node` gone), copy c
serving sessions `c × sessions_copy` onward (`sessions` is now `sessions_copy`, a copy's), an
engine larger than a node a server on each node it spans; a chunk a file a KV rank (`mla` for
PP alone), named `RANK@KEY`; G1 counted as vLLM's hybrid allocator keeps it (`g1_token_bytes`,
`g1_window_bytes`); a case's own constraints over its parameters (`[[constraint]]` in
`case.toml`, `param.NAME`), judged at resolve, and by a dry run before its walk; the case
~~`agentx-scout-h100`, Llama-4-Scout at TP 8 on a node of eight H100s~~ `agentx-scout-b200`
(2026-12-04: Llama-4-Scout in FP8 at TP 8 on a node of eight B200s, the H100 case retired), `moe`, with vLLM's startup
check. One copy's demand is stage 1's. ~~Not done: the model's architecture printed with every
result~~ (E3 built 2026-12-02: the lock carries the case's `accelerator` and
`model-architecture`, printed after the scale by `run` and `dry-run` and in the JSON report).
Not done: a capture of LMCache with Scout, and item 84's stages 2 and 3.

One namespace in an abstract (brief item 86, 2026-12-02; `DESIGN_REVIEW.md` §3.100, the note
"One namespace: a name is bound once in a document"): contract 0.33, the floor raised, rule V38
in both checkers: every name an expression reads (`let`, the indices of `loop`, `parallel`,
`loader`, `array`, and a key range, the `bind` of `holds` and `set`, a store's `found` and
`taken`) is bound by one statement in the document; where it may be read is unchanged. The
builder refuses a second binding where it is made, naming the line of the first, and numbers
the names it makes itself; `Keys.named` names a key range again; parquet's `read_all` takes a
prefix. `aeiou-build` refuses a script whose inner Python scope rebinds a name of an enclosing
scope, ~~or of `from aeiou import *`~~ and, since the same day, a script with a star import: the
committed scripts import the names they read (`builder/aeiou/scope.py`). The committed abstracts' 385
reused names renamed, every abstract regenerated and every lock re-locked; every fingerprint
and demand at seed 1 unchanged.

A group of statements (brief item 87, 2026-12-02; `DESIGN_REVIEW.md` §3.100, the note "Item 87:
the group statement"): contract 0.35, an addition, rule V40 in both checkers. `group {name,
body}` is one statement in its parent whatever it holds, and a draw in it is keyed by its name
and its path within it, wherever it stands, so the statements after it keep their draws when
what it holds changes; it is transparent to scope. The runner splices each group into its parent
as it reads the document, after annotating the sites; both checkers judge the spliced document
and name the document's paths. The builder's `with c.group(name):`. The KV script's
`chunk_ops` is a group where it is called, in both KV abstracts, which retired the eight `let`s
of nothing that kept the G4 path's statement count the G3 path's: the KV demand moved once,
and is now one in all three KV cases (`625f8b5e2e2c5331`, 8103 statements, at seed 1 and one
replica), where the padding had left the G3 cases' (`c6deb2b2323dab6e`) and the G4 case's
(`950042ac4cb28bdc`) apart; no other case's fingerprint or demand moved.

Every tool a build uses is a version the repository names (2026-10-24, `DESIGN_REVIEW.md`
§3.82): the Python (`builder/.python-version`, 3.12.13, always one uv downloads, never the
system's), uv (0.13.5, `required-version` in `builder/pyproject.toml`, installed in CI by
checksum), the packages and the build backend and PyInstaller (`uv.lock`), Rust
(`rust-toolchain.toml`, 1.99.1), nextest, the CI image (`ubuntu-24.04`), and pandoc; the release
ships the lock's requirements and the Python beside its wheel, which `QUICKSTART.md` installs.
strace is the image's. A clone builds and checks through `dev.sh` (2026-10-24, §3.83): `setup`, `check [JOB]...`
(each CI job is `./dev.sh check JOB`), `cov`, and `fetch` (MinIO, nextest, cargo-llvm-cov by
SHA-256, for x86_64 and, since 2026-10-25, aarch64); a tool run from a checkout under another Python warns, and the tests refuse a package
that is not the lock's. Submitters run the release.

Not built, in rough order of interest:

- IO500 as a validation of aeiou outside AI, first since 2026-12-14 (brief item 88, planned
  2026-12-03, resumed and revised 2026-12-14, stage A started): its components and whole run
  under `workloads/benchmarks/io500/`, judged against captures of the real benchmark; aeiou
  against IOR and mdtest on the same hardware, for the same ops, as a contest of load
  generation (the same timer, CPU per op, a ceiling test, ranks as threads and as processes, the
  coordinator at ten nodes); and a register of the gaps found (`IO500_REGISTER.md`). Stage A1
  built 2026-12-14: contract 0.41's `hook` (`aeiou run --hook NAME=COMMAND`), the run's `clock`
  and `emit`, every phase's wall time over the hosts, a namespace's `content` (IOR's buffer),
  and `hosts` and `host_ranks`; ~~the IO500 mechanisms themselves not yet~~ the mechanisms
  `ior-easy`, `ior-hard`, `mdtest-easy`, `mdtest-hard` (A3, 2026-12-14), `md-workbench` and
  `find` (A5, 2026-12-14 and 15), contract 0.42 (`access`, `permute`, a content's `field`,
  2026-12-15), and `suite`, IO500's whole run in both modes (2026-12-16), each judged
  `accepted` against a capture of real IO500, and the contest package
  `workloads/benchmarks/io500/kit/contest.py` (A6, 2026-12-16: IO500, IO500 without its
  verification, and aeiou's `suite` in turn on the same clients, each phase with its spread;
  `QUICKSTART.md`, "IO500 against aeiou"). Stage B's analysis on the laptop (2026-12-16 and
  17): the blind digest of real IO500 against an answer key, gaps G18 to G27 fixed but G22 (a
  stated limit), a capture set read as one capture, and the application records of IO500, IOR,
  mdtest, pfind, and md-workbench; `aeiou run` of `suite` captured and compared with IO500
  (every data site IO500's; G28, G29, and G31 fixed, G30 and G32 stated limits); and contract
  0.43 (2026-12-17, G33): `name_matches`, a name tested against a glob, in place of find's
  arithmetic over a name's digits, and `table`, a lookup by band or by key, in place of the KV
  generator's chains of `cond`. Not yet:
  the rates on the same storage, and the ten-node contest, with it the suite's use cases (`IO500_REGISTER.md` G17).

- The rest of the KV workload's comparability by demand (brief item 83 (i)): ~~the demand
  merged over several hosts,~~ `--order` with `--metrics` and `--emit-trace`, ~~the gate on a
  stored chunk found missing and~~ ~~the count of "G2 has no room" (deferred: it needs a counter statement in the contract)~~ (built 2026-12-04, contract 0.39's `count`), load points and the SLA
  (decided 2026-12-03, `DESIGN_REVIEW.md` §3.100, the note "Load points and the SLA, under
  debate"; built in stages: stage 1, a run's directory `--results PREFIX` in place of
  `--report-json` and `--order-log`, checked at the gate on every host for being shared and
  apart from the storage under test, built 2026-12-03; stage 2, contract 0.36, a measured `group` in place of `span` with the confidence bound `pPP_cCC_s` and a constraint's `invalid`, built 2026-12-03; stage 3, contract 0.37, a lane's demand clock (`demand_now`), a `compute`'s `recompute`, and a timeline's judged `window` and history, with each measured group's floor from the dry run and its host lateness `late_pPP_s`, built 2026-12-03; stage 4, the KV generator at a load point (turns of steps from `062126`'s gaps classified by `kit/gaps.py`, P3's interim compute, the `ttft` measured group, `sessions_copy` the sessions alive at W) and the Scout case's SLA (a placeholder 4.0 s), lateness budget, `alpha`, and the floor in `shape.json` held by the catalog, built 2026-12-04; stage 5, contract 0.38, brief item 59's state on one host (a namespace's `state`, made by
  `aeiou datagen` as the history before time zero leaves it, with each file's ages; a run at
  H > 0 walking the history in memory; the run's check and dirty marker; the reset from the run's
  order log; the difference to another plan; `--drop-caches` on by default), built 2026-12-04, on several hosts the same day; stage 6, the report's remaining fields (the run's `identity` in one object with each state's manifest hash, each measured group's p90, p99 bound, lateness share, and the latency it added past its demand-clock D, the recompute time, each cache's fill at W and at the end, and the case's floor with its α check) and the docs, built 2026-12-04, ~~but for the turns' latencies, which need the session's steps grouped by turn, and the count of "G2 has no room" and recompute in tokens, which need a counter statement, deferred~~ and its deferred work the same day, contract 0.39: a measured group's `key` and `close`, the KV generator's `turn` from a human's input to the first token of the turn's last request, and the `count` statement, its `requests`, `recompute_tokens`, and `g2_no_room`, no KV draw moved; then contract 0.40, a draw's site named by its binding (`sites: "binding"`, rule V45, brief item 91) with `aeiou-catalog write --same-plan` as the guard for an edit meant to move nothing, and brief item 90, the Scout case moved to B200 in FP8 (`agentx-scout-b200`, the H100 case retired), one prefill at a time an engine and a request's G1 window held as it runs, and `sessions_copy` ~~160~~ 140 calibrated over twelve seeds pooled (140 since item 71's held-out rerun fixed the fit's tables, 2026-12-04), the catalog judging the pooled floor, `aeiou dry-run --instances` the diagnostic, built 2026-12-04), and ~~the multi-node
  question (brief item 84)~~ a run of the KV case on several real hosts (brief item 84's stages
  built 2026-12-02).

- The capture's other sources (brief item 54): ~~the HTTP-head shim for object requests (phase
  2),~~ (built 2026-11-03) ~~eBPF system calls that do not slow the application (phase 3),~~
  (built 2026-11-03) the `sudo -n` helper for hosts without file capabilities (phase 3b), and
  ~~uprobes,~~ the request heads by libssl uprobes, cuFile, and libnfs, ~~faults on mappings,
  `io_uring`, and libaio's completions~~ (built 2026-11-04), ~~POSIX AIO~~ (built 2026-11-05) (phase 4; decided
  2026-11-04 with the trace format they write, strace's text extended by records of aeiou's own,
  `DESIGN_REVIEW.md` §3.98).

- ~~The abstract rendered as prose (`PROJECT_BRIEF.md` §6 item 27), from the AST and the case's
  measured shape; the workload catalog it would join is built (2026-10-10, below).~~ Built
  2026-10-14 (`DESIGN_REVIEW.md` §3.76); the same for a raw trace not yet.
- The access layers (decided 2026-10-09, `PROJECT_BRIEF.md` §6 item 25; mixed protocols included; the API
  and the cache mode as separate axes, contract 0.6, and the protocol and `--endpoint` per
  dataset and namespace built the same day, the mount counters still `--root`'s alone):
  transport and buffer beside them; ~~then object storage through Apache `object_store` behind a feature flag (item 17; ~~`s3dlio`~~ decided 2026-10-09, `DESIGN_REVIEW.md` §3.65),~~
  ~~the object engine's writes (object namespaces, multipart at `close`, V18) and~~ ~~the object engine's event-loop
  bridge,~~ its reads of datasets and its writes of namespaces (multipart at `close`, V18) on Apache `object_store` (the cargo feature `object`, on by default since 2026-10-16),
  under `--s3 blocking` or `async` (an API per protocol, contract 0.7), built 2026-10-09 (item 17, `runner/REFERENCE.md` §16); `aeiou-datagen` (the Python container writer) to object stores built 2026-10-11, each file streamed into an upload with no local copy, and every writer, HDF5 and Parquet included, holding a piece of its file rather than the file (`DESIGN_REVIEW.md` §3.69); a measurement against a real store not yet; and the backends from the brief's list not yet written: `gds`, `nixl-posix`, `libnfs`.
- A run on real hosts (the coordinator's connect window and heartbeat constants have only
  met `localhost`), and tensor-parallel sharding of a KV chunk, where `--replicas` is today
  independent engines rather than one TP group (`PROJECT_BRIEF.md` §6 item 20).
- `aeiou-verify`, the offline content verifier that takes a dataset manifest and
  regenerates any byte; `aeiou-fit`, the fitting of parameter files from a trace (each
  capture kit today has its own fitting script).
- Format classes for Arrow IPC, MDS, and Megatron `.bin`/`.idx`, and the Parquet-to-Arrow
  conversion abstract (item 15).
- An `O_DIRECT` checkpoint writer to trace (item 19); a recorded wait time per lane and a
  cap on the file for the `trace` node; `RLIMIT_MEMLOCK` in the limit checks;
  wall-clock-bounded phases (a contract change).
- Computed holds (item 24): what a KV engine holds derived from its pool in the runner,
  not drawn at one reference engine.
- ~~`datagen --resume` (rewrite what is missing or short, by size alone),~~ growing a corpus
  in place, and a run over the first *S* ids of a larger corpus (item 23): one long datagen
  on a fleet, then a series of runs growing toward the saturation point. First, decided
  2026-10-11 (`DESIGN_REVIEW.md` §3.70): the container formats written by `aeiou datagen`
  in Rust behind a cargo feature `formats`, so that item 23 is built once, in Rust;
  TFRecord, tar, and HDF5 built 2026-10-12 (HDF5's header from `aeiou-header` beside
  `aeiou`), ~~Parquet not yet~~ Parquet the same day (our own writer, pyarrow's bytes but for
  `created_by`); the manifest written from the start, `writing` with the ids not yet
  written, rewritten every `--progress-secs`, and `complete` at the end, the same day.
  `datagen --resume ROOT` the same day (the unfinished ids written again, whole, from the
  manifest alone, on any host count); ~~Resume, whole directories,~~ grow
  and shrink the same day, settle, claims in id order, and Ctrl-C the same day; subset runs (`aeiou run --subset`, whole directories of the corpus, 2026-10-13; whole directories not required of a corpus, §3.71), ~~the inventory variant not yet;~~ the inventory the same day (contract 0.9, `DESIGN_REVIEW.md` §3.73: a consumed dataset's file list, read in place of a walk, its shape `[measure]` until a traced job reads one); ~~a sizing step for
  training corpora proposed the same day (`DESIGN_REVIEW.md` §3.71).~~ the sizing step for
  training corpora left to the WG's `mlpstorage` (2026-10-13, `DESIGN_REVIEW.md` §3.74);
  the host facts in the report, the dataset projection in `dry-run`, and the capacity check
  in `datagen` built the same day; `div` by a parameter (contract 0.10, `DESIGN_REVIEW.md`
  §3.75) the same day.
- Fidelity for small datasets (item 28: per-node miss-ratio curves, cold-start time, a
  validation run on one realistic node), the harness's topology in the report (item 29),
  and concurrent mixes of cases (item 30, critical but not yet; `DESIGN_REVIEW.md` §3.67).
- Retiring `aeiou-datagen`, the Python writer, now that `aeiou datagen` writes every format
  class (item 32, decided 2026-10-14): deprecated meanwhile, no new features, the byte
  reference in tests until then.
- Recapturing the seventeen committed traces as extent metrics (item 34, 2026-10-22), until
  which they are judged on the block metrics `--metrics-block` keeps; and the extent metrics
  split by byte role, a format's framing against its payload (item 35).
- Traces of the three containers never traced, `hdf5_map`, `parquet_stream`, and
  `tfrecord_stream`, each fitted to an example case that replaces its `unsettled` one (item
  36); a lognormal's `sigma` as an expression, so a case gives it (item 37); `faiss_ivf_ondisk`'s
  index-file reads derived from its arrays' sizes, as stdio's buffer follows `st_blksize` (item
  38's open point); and a use case per accelerator (item 39) for the jobs after Unet3D, whose
  `unet3d-a100`, `unet3d-h100`, and `unet3d-b200` are built, and a B300 once measured.
- For the driver that runs aeiou as subprocesses (raised by `mlpstorage`'s planning note,
  2026-10-28, `DESIGN_REVIEW.md` §3.85): a schema for the JSON report, the build identity in
  it, and a reader in the wheel (`PROJECT_BRIEF.md` §6 item 41); `aeiou report check`, which
  recomputes a report's lock hash, workload id, and fingerprint (item 42); the dry run's
  projection as a report document (item 43); headline figures a lock declares as expressions,
  tokens/s or samples/s, evaluated after the run (item 44); the WG's closed workloads as cases,
  RetinaNet over `file_per_sample`, the Llama checkpoints, a `llama3.1-8b` KV model, Milvus
  traced, and `mi355` (item 45); and an integrator's manual page with launcher one-liners and
  an example rules file (item 46). Measured the same day (`DESIGN_REVIEW.md` §3.46): the DLIO
  fork's Unet3D read stream is not the real loader's (one whole-file read per sample, the
  corpus re-read 1.3–2.5× by its worker pre-warm), so the WG's cases take its parameters and
  never its op stream, and results across a transition to aeiou will not be comparable with
  the ones before it.
- Fitting an abstract to a trace without the trace leaving its owner (raised by the user
  2026-10-28, §3.85): ~~`aeiou-trace digest`, the structural summary a fit is made from, with
  every path literal a field,~~ `aeiou-trace digest` built 2026-10-29 (`DESIGN_REVIEW.md`
  §3.87): path templates, lanes and phases, a verdict per site on what the trace decides
  between a permutation pass and a draw with replacement, on order, and on size, and the open
  questions ranked by their divergence at the scale the benchmark will run; and, built the same
  day (§3.88), the digest asks those questions on a terminal, facts first, checks every answer
  against the trace, and records answers with provenance in the document and an answers file
  beside it that `--answers` replays; and `applications/`, records of traced applications by
  product directory and version file (PyTorch DCP, LMCache, safetensors, DiskANN, FAISS,
  Milvus, Qdrant), from which the digest recognizes the application by its paths, asks its
  version and the few options that change its storage workload, names the blind spots, and
  takes the record's assertions as answers with the record as provenance; and three more site
  kinds beside the sample set, keyed lookup (KV caches, RAG leaf fetches: keys, hits, the lag
  from write to read, where the keys came from), bulk write (checkpoints, index builds: every
  field of the name a rank or a step that varies or stays, rewrites, syncs), and within one
  open (index traversal: reuse, skew against a uniform spread, runs, and whether the file fits
  in memory and the reads depend on each other, which no trace decides), each with its own
  facts and questions; and object-store request logs, MinIO's audit log and Amazon S3's server
  access log, read by `metrics`, `export`, and `digest` in place of an strace, each request
  turned into the calls the object engine issues for it. Decided the same day (§3.89, with the
  user): one observation document carrying a trace's structure and its metrics, a comparison of
  two of them (structure by equality, numbers by the tolerance classes) whose run side comes
  from `aeiou dry-run --emit-trace` or an strace of `aeiou run`, and the trace-side tools in
  Rust, since a real trace runs to several gigabytes. Built the same day (stage 1): `aeiou-trace`
  is a binary of the runner's crate, its strace reader, exporter, and object-log reader ported
  from the Python and held to a golden corpus of every trace the Python tests used, 13 to 15
  times faster and in a tenth to a twentieth of the memory; `compare` and `digest` still run the
  Python's until their stages. The step-4 verdicts revised with the user 2026-10-30 and built
  in the Python digest 2026-10-31 (§3.88): keyed is writes and reads interleaving, a hex name
  only supporting it; all writes before all reads is two sites, a bulk write and a reader;
  reads of paths never written before the first write a restore; a bulk write's saves found
  as bursts (simultaneous across lanes, one writer, staggered) with their interval, its
  retention (kept, keeps N, unsafe), and whether it is a checkpoint, which a rewrite or a read
  after the first write refutes and nothing in a trace decides. Built the same day (stage 2):
  the digest in Rust, `runner/aeiou/src/digest.rs`, streaming, held to a golden corpus of every
  trace, answer set, and report the Python digest's tests made; its document is version 2, the
  metrics of the same calls beside the structure and each site's facts with the least value the
  trace allows; on an strace of 200 MB it takes 7.8 s and 0.21 GB where the Python took 14.5 s and
  1.7 GB. Built the same day (stage 3): the interview, the application records, and the answers
  file in Rust (`interview.rs`, `applications.rs`), the binary asking itself with no hand-off to
  Python and the records built into it, held to every interview the Python's tests ran, recorded
  first. Built 2026-11-01 (stage 4): `aeiou-trace compare` in Rust (`compare.rs`), the last of
  the tool that was Python, its numbers held to every comparison the Python's tests made,
  recorded first, and two digests' structure compared by equality (templates paired by text,
  by hand, or by shape; each pair's verdicts, the owner's asserted answers in place of
  undecided ones, op kinds, motifs, and peak of lanes; the runner's own I/O set aside); and
  `aeiou dry-run --emit-trace`, the abstract's op stream as a trace file, a lane per context
  and the instances interleaved, whose digest at one instance has the dry run's own numbers.
  Built 2026-11-02: `metrics`'s `--instance-root`, `--chain-gap-us`, and `--metrics-block` on the
  digest, whose `metrics` section of an strace is now the strace's own reading; and nothing
  drops a truncate (item 56, §3.92): `truncate(2)` exported, run by the `trace` node, and an op
  of the abstract (contract 0.14), `fallocate`'s mode carried end to end under rule V29 (a hole
  punched is never replayed as an allocation), and the digest's `space`, what each template's
  calls did to the space its files hold, with the bytes its truncates discarded, compared by
  kind in `compare`; and a descriptor a trace never shows opened (held from before `strace`
  began) given an open synthesized at its first use, so its calls are replayed, with a
  warning from every tool that reads it that the trace is incomplete and which opens it lacks.
  To
  build next: stage 5, the Python's
  remains retired and the committed captures rewrapped; a storage-reported value used only with
  evidence that the application derives from it, the digest recording the `st_blksize` a trace
  saw and asking whether a site's size follows it (item 55, decided 2026-11-01, §3.91);
  `aeiou-catalog disclose`, every string
  and number a contribution would publish (item 47); a digest redacted for publication, its
  path literals tokenized and its owner's names dropped (item 53, queued 2026-10-31); a trace's
  phases in the catalog, measured per phase and described in prose from its digest (item 51); an
  eBPF capture of what `strace` cannot see (mapping faults, `io_uring` operations) and a capture
  kit with its instructions for a trace's owner (item 54, queued 2026-10-31); a fitting skill in the open skill format
  over those tools and `aeiou-fit`, evaluated against the committed captures, beside a written
  procedure for the same work without an LLM (item 48).
- The case for calling aeiou a "scalable trace" (raised by the user 2026-10-28, §3.85): the
  definition, the measured comparison of the `trace` node replicated against the abstract at
  scale, a scale-invariance check in the catalog, ~~`dry-run --emit-trace`,~~ (built 2026-11-01,
  §3.89 stage 4) and the gaps stated (item 49).

## License

Apache License 2.0. See `LICENSE`.
