# `find`: IO500's find phases, pfind over the tree the writes leave (2026-12-15)

IO500's `find-easy`, `find-hard`, and `find` as IO500 at 81c4196 runs pfind 2742734
(`IO500_REGISTER.md` F17 to F19; brief item 88, stage A5). A reproduction of IO500's defined
operations, never an IO500 score (`DESIGN_REVIEW.md` §3.100, D8). `find.py` emits three abstracts,
each with the writes that make the tree its find walks first and the deletes that clear it after,
in IO500's order:

- `find_easy`: mdtest-easy-write, `find-easy` (`DATA/mdtest-easy/ -name "*01*"`),
  mdtest-easy-delete.
- `find_hard`: mdtest-hard-write, `find-hard` (`DATA/mdtest-hard/ -newer RESULTS/timestampfile
  -size 3901c -name "*01*"`), mdtest-hard-delete.
- `find`: ior-easy-write, mdtest-easy-write, ior-hard-write, mdtest-hard-write, `find` (`DATA
  -newer ... -size 3901c -name "*01*"`, the standard mode's), mdtest-easy-delete,
  mdtest-hard-delete.

One example case each, `easy-toy-4-ranks`, `hard-toy-4-ranks`, `whole-toy-4-ranks`, the size
captured. A real run's counts become a case's parameters by `../kit/io500_counts.py`, from the
writes before the find.

## Characteristics

Each rank is an actor instance (`--replicas` the ranks, D5). The writes and deletes are the
mechanisms' (`../ior-easy`, `../ior-hard`, `../mdtest-easy`, `../mdtest-hard`), from the class's
shared module. A find:

- **Start**: a barrier (IO500's loop, F21), then pfind's timer. Every rank opens the start
  directory (`open` of `O_RDONLY|O_DIRECTORY|O_CLOEXEC`, `fstat`) and never closes it.
- **The walk**: the tree's directories numbered in the plan's order; directory k read by rank
  k mod ranks: `open`, `fstat`, `readdir` (pfind's `getdents64` of 32 KiB until empty), `close`.
  The start, directory 0, is read through rank 0's handle on it.
  - `find`: the data directory, `ior-easy`, `ior-hard`, `mdtest-easy`, its test directory and a
    tree a rank, `mdtest-hard`, its test directory and its one tree.
  - `find-easy`: from `mdtest-easy`; `find-hard`: from `mdtest-hard`.
- **The names**: a name matches when it holds `01` (`-name "*01*"`, an unanchored regex, F17),
  tested by the runner on the name it formats, the glob `*01*` (`Namespace.name_contains`, G12;
  contract 0.43's `name_matches`, G33, in place of G12's arithmetic on the name's digits). In `find`
  and `find-hard` every matching name is stated (`stat` for pfind's `lstat`), entry i of
  directory k by rank (k + i) mod ranks (G14). `find-easy` issues no call for a name.
- **Emits**: `find_start` (min), `find_end` (max), `find_ns` (max), and `find_entries`, the names
  that are not directories, matched or not: pfind's rate is `find_entries` over `find_ns`.
- **Scaling**: by the writes' counts and the ranks. A directory's names are read by one rank
  and stated by all.

Generated: its class's README, [`benchmarks/io500`](../README.md), and every case side by side, [`CATALOG.md`](../../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** Three example cases at four ranks. No use case yet (stage A5's `suite`).

**Evidence.**
- Three captures of 2026-12-15 (`cases/*/captures/2026-12-15/`), IO500 run in its extended mode
  with only each case's phases.
- The traces showed:
  - each rank's `realpath` of the start (`readlink` of each component, `faccessat2` of a start
    ending in `/`), then `opendir` of it, never closed;
  - one rank reading a directory, its names stated only where they hold `01` and the find tests
    `-newer` or `-size`: 0 in `find-easy`, 36 in `find-hard`, 73 in `find`;
  - stealing at this size: one directory's matching names stated by every rank (F18).
- The sources are `IO500_REGISTER.md` F17 to F19.

**Matches.**
- `aeiou-trace compare --judge` gives `accepted` on each: `find_easy` 11 rows within tolerance,
  6 not judged (no bytes, so the popularity rows); `find_hard` 23 and 1; `find` 24 and 1; none
  outside. Held by `builder/tests/test_trace.py` (`test_capture_pair_against_the_tolerances`).
- The writes dominate those numbers, so the find phases' own calls were compared by hand. Their
  `stat`s and directory reads are the trace's (6, 3, and 12 reads). Each has one `open` and one
  `fstat` fewer, from pfind's second open of the start (below).

**Reproducibility.** No draws: the same ops at any seed (`shape.json`).

**Comparability.** Operation-level, by the fingerprint and the lock's workload id (D1). A run is
buffered `sync`.

**Limits.**
- Not issued: pfind's `realpath` (`readlink`~~, `faccessat2`~~); rank 0's ~~`access` and~~
  `statfs` in mdtest's phases (G10). Since contract 0.42 every rank's `faccessat2(F_OK)` of a start
  ending in `/` (find-easy's, find-hard's) is issued as an `access`, and IOR's and mdtest's
  `access` in the phases around the find; the timestamp file and pfind's `lstat` of it, in the result directory
  (F19).
- pfind opens the start a second time to read it, a second handle on one path. The abstract
  holds one handle a path, so rank 0 reads through the one it has: one `open`, `fstat`, and
  `close` fewer a find.
- Who reads and states what is G14's fixed partition, not pfind's stealing (F18), which follows
  timing. The counts are equal; which rank issues an op differs.
- `stat` follows a symbolic link where pfind's `lstat` does not; the tree holds none (S-40).
- The trees here are the standard mode's. In the extended mode `find` also walks md-workbench's
  sets; that is the `suite`'s.

## How the traces were taken

IO500, IOR, pfind, and Open MPI's headers built as `IO500_REGISTER.md` says ("How A2 was built").
Each configuration: `[debug] stonewall-time = 1`, `n = 1000` for both mdtests, ior-easy's
`transferSize = 2m, blockSize = 32m`, ior-hard's `segmentCount = 1000`, the case's phases
`run = TRUE` and every other `run = FALSE`, `[mdworkbench] run = FALSE` (md-workbench's phases
read that key, not their own), `drop-caches = FALSE`.

```
aeiou-trace capture --source strace --root datafiles -o cap -- mpirun -np 4 ./io500 find-easy.ini --mode=extended
aeiou-trace metrics cap/trace.txt --root datafiles \
    --instance-root <pid of each rank's io500> ... -o trace.metrics.json   # the pids that execve io500
aeiou dry-run find_easy.ast.json --params-file cases/easy-toy-4-ranks/params.json --replicas 4 --metrics-json a.json
aeiou-trace compare --judge trace.metrics.json a.json --self ...           # seeds 2 to 4
```
