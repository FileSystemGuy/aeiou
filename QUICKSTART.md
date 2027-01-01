# Quick start from the release tarball

This is the fastest way to a first run and a first bug report. It needs no Rust toolchain
and, for the runner alone, no Python.

Not sure which path is yours (run a shipped workload, run one at your job's sizes, model a
new application from an `strace`, or play one capture back)? The repository README's
[Where to start](https://github.com/FileSystemGuy/aeiou#where-to-start) lays out each,
with the recommended sequence of tools.

A clone of the repository is for changing aeiou, not for running it: its README's
[Building from source](https://github.com/FileSystemGuy/aeiou#building-from-source) is
`./dev.sh setup`, after rustup and uv.

## What is in the tarball

| Path | What |
|---|---|
| `bin/aeiou` | The runner: `check`, `dry-run`, `datagen`, `run`. x86_64 or aarch64 Linux (one tarball each, `-x86_64-linux` and `-aarch64-linux`), glibc 2.34 or newer (RHEL 9, Ubuntu 22.04, Debian 12 and later). Links nothing but libc. Reads and writes S3 object stores as well as directories (**aeiou**(1), OBJECT STORES). |
| `bin/aeiou-trace` | The trace side, for the owner of a real application's trace: the capture that starts the application under a trace and records how (`CAPTURE.md`), its metrics, the digest a fit is made from (with its questions and the application records built in), the `trace` node's file, and the comparison of the application's digest with an abstract's (`aeiou dry-run --emit-trace`). No Python. |
| `bin/aeiou-header` | Made by `aeiou datagen`, never by you: the header of an HDF5 file, from libhdf5 (one file carrying Python, numpy, h5py). It must stay beside `bin/aeiou`; only the host of rank 0 runs it, so client hosts need `aeiou` alone. |
| `bin/aeiou-launch` | One `aeiou run`, `aeiou datagen`, `aeiou-datagen`, or `aeiou-trace capture` rank per host over ssh. A POSIX shell script. |
| `lib/libaeiou_capture.so` | The library `aeiou-trace capture` preloads into the application to record its object-store requests (`CAPTURE.md`). It is found beside `bin/`, so keep the two together. |
| `share/man/` | The manual pages as roff: `man -l share/man/man1/aeiou.1`, or `MANPATH=$PWD/share/man man aeiou`. |
| `man/` | The same pages as Markdown. |
| `workloads/` | The committed abstracts (`*.ast.json`), the only thing the runner executes, one directory per I/O mechanism under its category (`input-pipeline/map/file-per-sample/`, `kvcache/lmcache-local-disk/`, …), each with its README and catalog record (`mechanism.toml`), its cases (`cases/<case>/params.json`: a parameter set describing one workload, with its records, its description in prose (`DESCRIPTION.md`), measured `shape.json`, and, where fitted, the parameters fitted to its captures), and, for some, test-sized parameter files in `params/`; the catalog, `CATALOG.md`, and its vocabulary, `attributes.toml`. The authoring scripts, capture kits, and trace metrics stay in the repository, except two kits: IO500's contest package (`benchmarks/io500/kit/`) and the KV kit (`kvcache/lmcache-local-disk/kit/`, whose `B200.md` is the recipe for running Scout on vLLM with LMCache on a B200 node under the case's load, traced). |
| `wheel/` | The Python builder, for those who want to author workloads or describe one in prose, with `requirements.txt` (the versions and hashes of what it needs, from the lock it was tested with) and `python-version` (that Python); installed below. |
| `QUICKSTART.md`, `CAPTURE.md`, `LICENSE` | This guide; the trace owner's guide to `aeiou-trace capture`; the Apache License 2.0. |

## First run

```
tar xzf aeiou-0.10.6-x86_64-linux.tar.gz && cd aeiou-0.10.6-x86_64-linux     # or -aarch64-linux
export PATH=$PWD/bin:$PATH

# 1. the runner validates every shipped abstract and prints its hash and op counts
aeiou check $(find workloads -name '*.ast.json')

# 2. write the small-file training workload's dataset (4000 files, ~470 MiB) under the storage to test
W=workloads/input-pipeline/map/file-per-sample
aeiou datagen $W/file_per_sample.ast.json --root /mnt/sut/aeiou \
    --params-file $W/params/smoke.params.json

# 3. run it: 2 emulated GPUs, 50 steps, its report and text in a directory of its own,
#    /mnt/results/smoke-<UTC time>/ (on storage other than the one under test; /mnt/results
#    itself must exist: aeiou makes only the run's directory in it). It drops this host's
#    caches first, which needs root: run it as root (sudo -n "$(command -v aeiou)" run ..., as
#    sudo does not search this PATH), or add --no-drop-caches for a run that starts warm
aeiou run $W/file_per_sample.ast.json --root /mnt/sut/aeiou --replicas 2 --seed 1 \
    --params-file $W/params/smoke.params.json --results /mnt/results/smoke

# 4. the same run scaled out over two client hosts, one emulated GPU on each
aeiou-launch node1 node2 -- $PWD/bin/aeiou run $PWD/$W/file_per_sample.ast.json \
    --root /mnt/sut/aeiou --replicas 2 --seed 1 \
    --params-file $PWD/$W/params/smoke.params.json --results /mnt/results/smoke-2hosts
```

`--root` is the storage under test: a directory on the mount you want to measure. The
dataset lands under it as `train/`; `aeiou run` refuses a dataset whose manifest does not
match the abstract's definition, so regenerate after changing a dataset parameter.
`--time-scale 0` drops the emulated GPU compute and runs the I/O back to back.

Step 4 reads the dataset step 2 wrote. `aeiou-launch` starts one rank per host over ssh, so
each host needs passwordless ssh from here, the storage mounted at the same path, and the
unpacked tarball at the same path as here. The paths are absolute because the remote shell
starts in the home directory, without this shell's `PATH`. The first host is the
coordinator, and the others must reach it under the name given. Rank 0 prints the fingerprint
of all the hosts under `--- all 2 hosts`, and it must equal the one step 3 printed: the same
workload was executed, each host issuing its share. The first host makes the run's directory
and writes the merged report there, `report.json`, and every other host its own beside it, with
each host's text, so `--results` must be on storage every host shares and must not be the
storage under test (another mount, such as a home directory over NFS): every host checks both
at the start gate and the run is refused otherwise. Keep a run's directory: a later reset of
state a run modified reads its order log there. See **aeiou-launch**(1) for longer host lists.

`aeiou run` drops every client's page cache, dentries, and inodes before the start gate, which
needs root on every host, in steps 3 and 4 alike (`sudo -n`); on a host without it give
`--no-drop-caches`, and the report records a run that started warm.

**A workload whose storage holds state across runs** (the KV caches: a namespace declared
`state`) starts from what `aeiou datagen` makes, the files the history before time zero leaves,
with their ages; a run marks it dirty, and the next run is refused until `aeiou datagen` with the
same options resets it. The reset reads the run's order log from the run's directory, so keep
that directory until then: without it the reset is slower and says so. Deleting a state's files,
its `.aeiou-state.json`, or its `.aeiou-state.dirty` by hand gives a refusal or an invalid run,
never a wrong result. The time between datagen and the run is yours and the report gives it.

Each command prints the options it resolved and where each came from (command line,
`AEIOU_*` environment, `--config` file, default) before it does anything, so the report
and the command line of a run never disagree.

## Use cases

A case is an abstract with the values of one job, run by its name. `aeiou cases` lists every
case this release can run, and `--where` narrows the list by the catalog's attributes
(`aeiou cases --help` gives them all; `workloads/CATALOG.md` says what each means):

```
aeiou cases --where category=kvcache --where 'kind!=example'
aeiou cases sift1m-nocache            # one case, and the commands that run it
aeiou datagen --case diskann-search/sift1m-nocache --root /mnt/sut/aeiou-diskann
aeiou run --case diskann-search/sift1m-nocache --replicas 1 --root /mnt/sut/aeiou-diskann
```

A case's constraints are judged in the run: one that fails after the run is a valid run that
did not pass (exit 3), and one marked `invalid` (the KV cases' host lateness budget) an invalid
run (exit 1). A KV case's report gives its time to first token over the judged requests with
the 95 % bound of its p99 that its SLA reads, what the storage added to each request past its
demand, the host's lateness share, each cache's fill at the measured window's start and at the
end, and the case's floor on ideal storage; its `identity` object is what to compare to know two
runs are the same load point.

## The Scout KV cache workload

The case `lmcache-local-disk/agentx-scout-b200` is the KV cache of agentic coding sessions
(a main agent and its sub-agents, each session a whole session tree of a real corpus) served by
Llama-4-Scout-17B-16E in FP8 on vLLM with LMCache. **One replica is one inference engine: one
node of eight B200 GPUs running one copy of the model at tensor parallelism 8.** `--replicas N`
is N such engines, each with its own sessions (175 alive at a time), its own G1 (GPU memory) and
G2 (host DRAM), which are modelled and issue no I/O, and its own G3, a directory of LMCache
chunk files on the storage under test, `kv/SERVER/` under `--root`, 7.68 TB of capacity an
engine. Each request looks its prompt's chunks up in G3 (`stat`), loads the chunks of the hit
that G2 lacks (`open`, one whole-file `read`, `close`; none when G2 has no room, and the
engine recomputes them instead), stores the new ones (write to a temporary name,
`rename` into place), and G3 evicts by `unlink` when it is full.

**How tensor parallelism appears in the I/O.** A chunk (256 tokens of KV) is eight files of
6 MiB, one for each TP rank, because each GPU holds only its own attention heads' share of the
KV. A request's chunks are loaded whole, all eight ranks' files, before its prefill starts, and
off the engine's critical path (LMCache's multi-process server): a slow load delays that one
request's first token, and every other request keeps running. The workload does **not** model
LMCache's layer-by-layer loading, where the eight GPUs read each layer's KV just as the forward
pass reaches that layer, so one slow read stalls the step of every request in the batch on all
eight GPUs at once. Nor does it model expert parallelism. The case's `README.md` gives the
reasons and the other limits.

**What a run is.** A run is a load point on a demand clock: 1,800 s of warm-up then 1,800 s
measured, so about an hour, plus a few minutes of planning before the start gate. Per engine,
at seed 1, the plan is about 91 million ops: 18 million whole-file reads (104 TiB, about 29 GiB/s
averaged over the hour), 2.3 million files written (13 TiB), 26 million `stat`s, and 1.4 million
`unlink`s. That is the plan on ideal storage. Which tier holds a chunk follows the run (the
order of the cache events is the run's), so on real storage the loads, stores, and unlinks
change with its timing; the demand (the sessions, their arrival, their prompts) never changes.
Planning one engine took 165 s and 0.6 GB on 20 threads, and four engines took 219 s and
2.1 GB.

The case passes when the 95 % upper bound of the p99 time to first token over the measured
window's requests is at most 4.0 s, a placeholder until the WG sets the threshold. On ideal
storage that bound is under 2.0 s, the compute's share of the SLA. A run whose host fell behind
its own schedule (lateness p99 above 0.2 s) is invalid. One engine's p99 is noisy: on ideal
storage, 11 of 48 seeds miss 4.0 s at one replica, about one run in ten misses it at four
replicas, and one in twenty at six (2026-12-29). So run at least `--replicas 4`, as the WG's
draft rules propose (`WGRulesToDo.md` item 52, not in force), and know that a miss on ideal
storage is possible: the case's `README.md` gives the shares and their cause, a few cold prefills
of over 600,000 tokens.

```
C=lmcache-local-disk/agentx-scout-b200
aeiou cases agentx-scout-b200                # the case: model, node, parameters, commands

# 1. the plan on ideal storage: its demand fingerprint, the floor of time to first token
aeiou dry-run --case $C --replicas 4 --seed 1

# 2. make the state G3 starts from (empty at this case's history of 0 s, ~5 min of planning)
aeiou datagen --case $C --replicas 4 --seed 1 --root /mnt/sut/aeiou-kv

# 3. the run: about an hour and a quarter; the report in /mnt/results/scout-<UTC time>/
aeiou run --case $C --replicas 4 --seed 1 --root /mnt/sut/aeiou-kv \
    --expect-demand 35a14d9b17515cea --results /mnt/results/scout
```

- Before its gate the run walks its plan for what it will write, for 10 s at most, and refuses a run
  that does not fit. This case's plan is longer than that, so the `space:` line says `at least` and
  that the space was checked only so far: take what the run writes from step 1's `written`, and
  leave room above it, since the storage's answers change it.
- `--expect-demand` refuses a run whose demand differs from the published one. The value is
  the `demand` line of step 1's dry run, and it depends on `--replicas` and `--seed`:
  `5b3806ddaa4308e9` at one replica and seed 1, `35a14d9b17515cea` at four.
- The run's report gives the time to first token's p50, p90, p99, and the p99's bound, judged
  against the SLA. It also gives what the storage added to each request past its demand, the
  host's lateness share, the recompute time (prompts whose KV the storage could not give back
  in time), each cache's fill, the counts of requests and G3 loads and stores, and the floor on
  ideal storage. Two runs are the same load point when their reports' `identity` objects are
  equal. Exit 0 means it passed, 3 that it ran but missed the SLA, and 1 that the run was
  invalid.
- The state is the seed's: give step 2 the `--seed` of step 3, or the run is refused. The window
  is an hour, and the run ends when the requests in flight at its end have (long replies still
  decoding, up to about 20 minutes); step 1 prints when, `timeline: the last lane ends`.
- `aeiou run` drops every client's caches first, which needs root (`sudo -n`). Without root,
  give `--no-drop-caches`, and the report records the warm start.
- A run leaves G3 dirty, and the next run is refused until step 2 runs again with the same
  options. That reset reads the run's order log in its results directory, so keep the
  directory.
- On several client hosts, give the same command to `aeiou-launch` (see **First run** above).
  The engines are split across the hosts, and each engine's G3 directory stays its own.
- For a first try at smaller sizes, `--param sessions_copy=40 --param g3_bytes=500000000000`
  (40 sessions an engine, a 500 GB G3) runs on less storage. That is another load point: its
  `identity` and demand differ, and it does not compare with the case's results.

## Other workloads

Every `workloads/**/*.ast.json` runs the same way. Most abstracts require the values of a
job, which a case gives (above) or a parameter file does; `aeiou dry-run ABSTRACT --replicas 1`
alone names every value it still lacks, and `--param k=v` gives one. The `tfrecord_stream`, `parquet_stream`, and
`hdf5_map` workloads read container files (TFRecord, Parquet, HDF5) that `aeiou datagen`
writes as it writes any other. Each abstract's dataset lands under its `--root` (`train/`
for `file_per_sample` and `parquet_stream` alike), so give each workload a root of its own:

```
aeiou datagen --case parquet/imagenet-rows --root /mnt/sut/aeiou-parquet --param samples=2048
```

The Python builder in `wheel/` is needed only to author workloads (to change a shipped one,
clone the repository, which holds the authoring scripts); a trace is compared with an abstract
by `bin/aeiou-trace`:

```
uv venv --python "$(cat wheel/python-version)" --managed-python .venv
uv pip install --python .venv/bin/python --require-hashes -r wheel/requirements.txt
uv pip install --python .venv/bin/python --no-deps wheel/aeiou-0.10.6-py3-none-any.whl
```

That is the environment the release was tested in: the Python in `wheel/python-version`, one
[uv](https://docs.astral.sh/uv/) downloads (never the system's), and every library at the
version and hash in `wheel/requirements.txt`. Without uv, `python3 -m venv .venv &&
.venv/bin/pip install --require-hashes -r wheel/requirements.txt && .venv/bin/pip install
--no-deps wheel/aeiou-0.10.6-py3-none-any.whl` installs the same libraries under whatever
Python 3.12 or later the system has.

The manual pages, in `share/man/` and as Markdown in `man/`: **aeiou**(1), the runner;
**aeiou-launch**(1); **aeiou-build**(1), **aeiou-params**(1), **aeiou-trace**(1),
**aeiou-catalog**(1), **aeiou-datagen**(1) (deprecated: `aeiou datagen` writes every
format), and **aeiou-header**(1), which `aeiou datagen` runs; **aeiou-config**(5), the
configuration file; **aeiou-abstract**(7), the abstract language.

## IO500 against aeiou

`workloads/benchmarks/io500/kit/contest.py` runs IO500 and aeiou's `suite` (IO500's whole
run as an abstract) on the same clients and storage, in turn and repeated, and reports each
phase with its spread. It needs only Python's standard library, a built IO500 (its
`prepare.sh` run), and the `mpirun` IO500 was built with. It runs on the first client, with
the IO500 configuration you would submit (the checks below say which settings aeiou follows):

```
python3 workloads/benchmarks/io500/kit/contest.py --io500 ~/io500 --config io500.ini \
    --aeiou "$PWD/bin/aeiou" --hosts client1,client2 --ranks-per-host 16 --rounds 3 -o ~/contest
```

Each round runs three arms, one after another, in an order rotated from round to round:

- `io500`: IO500 as your configuration says. Its first round's counts size the other two arms,
  so all three do the same work.
- `io500-unverified`: IO500 rebuilt in the output directory without its four verifying flags,
  run at those counts. This is IOR and mdtest doing what aeiou does, which never verifies.
- `aeiou`: `aeiou run` of the suite at those counts, one process a host, its ranks threads.

The data directory is your configuration's `datadir` and must start empty. Every arm leaves
it empty. The aeiou arm writes IO500's timestamp file beside it, in `DATADIR.results`, as
IO500 keeps its own result directory out of the data directory, and removes it after. Put the
output directory on other storage: aeiou refuses results kept on the storage under test.

Before anything runs, the script checks:

- ssh reaches every host without a prompt;
- both binaries are on every host;
- the launcher starts as many processes as asked, hosts × `--ranks-per-host`;
- the output directory holds no earlier contest's rounds (the rebuilt IO500 in it is used again);
- on several hosts, the data and output directories are the same on every one;
- the output directory is on another file system than the data directory (the link probe
  aeiou's own check of its results makes), so the aeiou arm is not refused after the others ran;
- when the aeiou arm runs, the configuration holds no setting that arm cannot follow. It runs the
  suite's own calls, IO500's defaults: POSIX with no options, a file a rank in ior-easy, and so on.
  An `API` with options (`POSIX --posix.odirect`), `filePerProc = FALSE`, or a phase switched off
  (`run = FALSE`) would have the arms do different work, so each such setting is named and refused. Without the aeiou arm nothing is;
- when the aeiou arm runs, what it needs: `DATADIR.results` empty or not there (an aeiou arm that
  failed leaves its files in it, yours to move away) and on the data directory's file system
  (so give a `datadir` below a mount point, not the mount point itself), the suite and one version of aeiou on every
  host, the coordinator's port free, and the configuration's drop of the caches, run once on every host.

It reports every problem at once and asks nothing. An `mpirun` of another MPI than IO500's
starts each rank as a job of its own, which only IO500's result files tell: an IO500 arm is
stopped as soon as they name another number of ranks than asked. The output directory gets `contest.md` and
`contest.json`. They give each phase's score, IO500's way (GiB/s or kIOPS), as its median and
range for each arm (written after every round, so a round that fails leaves the finished ones), along with each arm's client CPU on every host. The formula row is IO500's
formula over that arm's phases: an IO500 score only for the `io500` arm.

Ctrl-C, `SIGTERM`, or `SIGHUP` ends what it started and says which rounds stand and what is left.

Compare the finds apart from the other phases. pfind balances its walk between ranks as it
goes, while aeiou splits the walk evenly before it starts. Use `--mode extended` for the
extended mode, and `--arms io500,aeiou` to leave an arm out.

## Reporting a problem

Send the command line, everything the tool printed (the options block at the top
included), the `report.json` of its `--results` directory when there is one, and `uname -r`. For a run on a network mount,
`mount | grep sut` and the API and cache mode you used (`--posix`, `--cache`, printed in the options block)
decide what the numbers mean, so include them.

## From source instead

To patch and rebuild, clone the repository and follow the quick start in its `README.md`:
`cargo build --release` in `runner/` (the default features, the release binary's: the container writers and the S3 engine) and `uv sync --extra test --extra formats` in
`builder/`.
