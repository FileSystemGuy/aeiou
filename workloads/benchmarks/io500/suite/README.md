# `suite`: IO500's whole run, every phase in its order (2026-12-16)

Every phase IO500 at 81c4196 runs, in its order (`phase-definitions.h`), with IOR and mdtest
e4e4578 under its POSIX backend and pfind 2742734 (`IO500_REGISTER.md` F1 to F22; brief item 88,
stage A5, step 4). A reproduction of IO500's defined operations, never an IO500 score
(`DESIGN_REVIEW.md` §3.100, D8). `suite.py` emits two abstracts, IO500's two modes:

- `suite`, the standard mode: ior-easy-write, mdtest-easy-write, timestamp, ior-hard-write,
  mdtest-hard-write, find, ior-easy-read, mdtest-easy-stat, ior-hard-read, mdtest-hard-stat,
  mdtest-easy-delete, mdtest-hard-read, mdtest-hard-delete, ior-rnd4K-easy-read. The last is
  unscored but not optional, so it runs in both modes.
- `suite_extended`, `--mode=extended`: the optional phases added where IO500 places them,
  mdworkbench-create after mdtest-easy-write, find-easy after timestamp, find-hard after find,
  mdworkbench-bench after find-hard, and mdworkbench-delete after mdtest-hard-stat.

One example case each, `standard-toy` and `extended-toy`, the size captured. A real run's counts
become a case's parameters by `../kit/io500_counts.py` (`suite.params.json`,
`suite_extended.params.json`).

## Characteristics

Each rank is an actor instance (`--replicas` the ranks, D5). Every phase is its mechanism's,
from the class's shared module (D7): [`ior-easy`](../ior-easy/), [`ior-hard`](../ior-hard/),
[`mdtest-easy`](../mdtest-easy/), [`mdtest-hard`](../mdtest-hard/),
[`md-workbench`](../md-workbench/), and [`find`](../find/). `builder/tests/test_kits.py`
(`test_io500_suites_phases_are_their_mechanisms`) checks every phase on every instance at two
hosts' ranks. In each, the phase issues the same ops in the same order as its mechanism's
abstract at the same counts. Around the phases, IO500's own steps:

- **Setup**: rank 0 makes `ior-easy` and `ior-hard` in the data directory, then a barrier.
- **IO500's loop before each phase** (F21): with `drop_caches = 1`, every rank calls the
  `drop_caches` hook, IO500's `drop-caches = TRUE` (its command bound by `aeiou run --hook
  drop_caches=COMMAND`, the generic meaning `aeiou run --drop-caches`'s), then a barrier. No
  drop before the timestamp phase, a dummy in IO500.
- **The timestamp phase** (F19): rank 0 creates the empty `results/timestampfile`
  (`O_WRONLY|O_CREAT|O_TRUNC`) and closes it. The file is in a namespace of its own,
  `io500_results`, rooted at `results`. Before `find`, rank 0 opens and closes it
  (`phase_find.c`, `fopen(r)`). Before `find` and `find-hard`, rank 0 states it for `-newer`
  (pfind's `lstat`), before pfind's timer.
- **`find` in the extended mode** also walks md-workbench's sets, as IO500's does: `mdworkbench`
  and its `RANK_D` sets, last in the plan's order, each set's `file-I` names stated where they
  hold `01`.
- **Cleanup**, once every phase has run: each rank removes its ior-easy file, rank 0 the
  directories and ior-hard's file.
- **Emits**: each phase's, under its mechanism's names with a tag (`e`, `h`, `me`, `mh`, `w`,
  `fe`, `fw`, `fh`, `rnd4k_`): IOR's open and close instants and bytes, mdtest's timer and
  items, md-workbench's, and pfind's. Each `result.phase.NAME.wall_s` is the phase's first issue
  to its last completion.
- **Scaling**: by the counts and the ranks, as each mechanism's.

Generated: its class's README, [`benchmarks/io500`](../README.md), and every case side by side, [`CATALOG.md`](../../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** Two example cases at four ranks.

**Evidence.**
- Two captures of 2026-12-16 (`cases/*/captures/2026-12-16/`): IO500 run in each mode at toy
  size with a one-second stonewall, its result directory apart from its data directory.
- The sources are `IO500_REGISTER.md` F1 to F22. Reading `phase-definitions.h` and `main.c`
  for the order found that ior-rnd4K-easy-read runs in the standard mode too (F23).

**Matches.**
- `aeiou-trace compare --judge` gives `accepted` on both, every distance 0.000. `suite`: 36
  rows within tolerance, 1 not judged (the top 0.1 % of 4,005 objects is fewer than 10).
  `suite_extended`: 37 within. Held by `builder/tests/test_trace.py`
  (`test_capture_pair_against_the_tolerances`).
- The call counts were compared by hand. Of `suite`'s 121,311 calls and `suite_extended`'s
  221,424, these differ from the trace:
  - The timestamp file's calls are the abstract's alone: 2 `open`, 2 `close`, and 1 `stat` in
    `suite`; 2, 2, and 2 in `suite_extended`. The capture's root is the data directory, and the
    file is in the result directory.
  - In the trace, each find has one `open`, `fstat`, and `close` more: pfind's second open of
    its start.
  - The trace has one `rmdir` more: IO500 removes its data directory at its end.

**Reproducibility.** No draws: the same ops at any seed (`shape.json`).

**Comparability.** Operation-level, by the fingerprint and the lock's workload id (D1). A run is
buffered `sync`.

**Limits.** Each mechanism's, and:
- One timestamp `signature` for every phase that writes bytes. IO500 gives each phase its own,
  a hash of the phase's name and the run's start time. The bytes are in no metric and never
  verified.
- IO500's other result files are not issued: each phase's `.txt` and `.csv`, `result.txt`,
  md-workbench's position file `mdworkbench.status`, and pfind's `.csv`. They are its report.
- Unless `--endpoint io500_results=DIR` places it, the result directory is `results/` under
  `--root`, inside the data directory. `find`'s listing of the data directory then has one
  entry more than IO500's, though no call more. Place it apart, as IO500's `resultdir` is.
- IO500 checks that each write phase ran at least the stonewall (`verify_stonewall`; its time
  around `phase->run()`, mdtest's second of sleep included, F14). That check is a use case's
  constraint, not yet written: the example cases run toy counts.
- No pause between phases (IO500's `pause-dir`).

## How the traces were taken

IO500, IOR, pfind, and Open MPI's headers built as `IO500_REGISTER.md` says ("How A2 was
built"). The configuration: `[global] timestamp-datadir = FALSE`, `timestamp-resultdir = FALSE`,
`drop-caches = FALSE`; `[debug] stonewall-time = 1`; ior-easy's `transferSize = 2m, blockSize =
32m`; ior-hard's `segmentCount = 1000`; `n = 1000` for both mdtests; `[mdworkbench]
precreatePerSet = 100, filesPerProc = 100`.

```
aeiou-trace capture --source strace --root datafiles -o cap -- mpirun -np 4 ./io500 toy.ini [--mode=extended]
io500_counts.py results -o params                                          # suite.params.json, suite_extended.params.json
aeiou-trace metrics cap/trace.txt --root datafiles \
    --instance-root <pid of each rank's io500> ... -o trace.metrics.json   # the pids that execve io500
aeiou dry-run suite.ast.json --params-file cases/standard-toy/params.json --replicas 4 --metrics-json a.json
aeiou-trace compare --judge trace.metrics.json a.json --self ...           # seeds 2 to 4
```
