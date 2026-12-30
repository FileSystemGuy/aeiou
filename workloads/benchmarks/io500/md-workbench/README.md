# `md_workbench`: IO500's md-workbench, small objects in ten sets a rank (2026-12-14)

IO500's `mdworkbench-create`, `mdworkbench-bench`, and `mdworkbench-delete`, the phases of its
extended mode, as IO500 at 81c4196 runs IOR e4e4578's md-workbench under its POSIX backend
(`IO500_REGISTER.md` F20, F21; brief item 88, stage A5). A reproduction of IO500's defined
operations, never an IO500 score (`DESIGN_REVIEW.md` §3.100, D8). One case, `toy-4-ranks`, the
size it was captured at. A real run's counts and signature become a case's parameters by
`../kit/io500_counts.py` (G15).

## Characteristics

Small files of one size, 3,901 bytes (`obj_bytes`, md-workbench's `-S` unset), in ten sets a rank
(`-D=10`), each a directory `mdworkbench/RANK_SET`. Each rank is an actor instance (`--replicas`
the ranks, D5). The phases (`-O=1`, so a set's objects go to its neighbours):

- **Setup**: IO500's, as `ior_easy`'s.
- **Create** (`mdworkbench-create`, `-1`):
  - Rank 0 makes `mdworkbench`, then a barrier.
  - Each rank makes its ten sets, then `precreate` (`-P`) objects a set, item-major (item 0 of
    every set, then item 1): `open(O_RDWR|O_CREAT, 0664)`, `lseek` to 0, one `write` of the
    object, `close`.
- **Bench** (`mdworkbench-bench`, `-2 -R=2 -X`): two rounds, each a barrier then `per_round`
  (`-I`) items of the ten sets, item-major. For item f of set d in round g:
  - rank r − (d + 1)'s object `f + g·per_round` of set d is stated (`stat`), opened read-only,
    sought to 0, read whole, closed, and removed;
  - then rank r + (d + 1)'s object `precreate + f + g·per_round` of set d is created and written as
    in the create.
  - So each set is a FIFO of `precreate` objects: the oldest read and removed, a new one made,
    by other ranks than its own.
- **Delete** (`mdworkbench-delete`, `-3`): no barrier before it; each rank removes its objects
  from item 2·`per_round` on, set by set, and each set after its objects; then rank 0 removes
  `mdworkbench`.
- **Cleanup**: IO500's, as `ior_easy`'s.
- **Emits**: `mwcreate_*`, `mwbench0_*`, `mwbench1_*`, `mwdelete_*` (`_start` min, `_end` max,
  `_ns` max, `_items` sum), md-workbench's timer from a phase's start on each rank to its last
  op, before the reduction rank 0 waits for (F20).
- **Content**: md-workbench's timestamp words (`--dataPacketType=timestamp`), the 64-bit
  `rank << 32 | signature + i` (contract 0.41's `word`), the `signature` IO500's `-G`.
- **Scaling**: by `precreate`, `per_round`, and the ranks; a set holds `precreate` objects
  throughout the bench. IO500 sets both counts from mdtest-easy-write's rate unless its
  configuration gives them (F21). Keep `per_round` at or below `precreate` (Limits).

Generated: its class's README, [`benchmarks/io500`](../README.md), and every case side by side, [`CATALOG.md`](../../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** One example case, `toy-4-ranks`: four ranks, 100 objects a set precreated, 100 items a
set a round. No use case yet (stage A5's `suite`).

**Evidence.**
- A capture of 2026-12-14 (`cases/toy-4-ranks/captures/2026-12-14/`), IO500 run in its extended
  mode with only md-workbench's three phases.
- The trace showed:
  - the calls on `mdworkbench` by count: 41 `mkdir` and 41 `rmdir` (the prefix and 40 sets),
    20,000 `openat`, `lseek`, and `close`, 12,000 `write` and `unlink`, 8,000 `newfstatat` and
    `read`;
  - the create's `O_RDWR|O_CREAT` with 0664, the read's `O_RDONLY`, one call an object's bytes.
- The sources are `IO500_REGISTER.md` F20 and F21.

**Matches.**
- `aeiou-trace compare --judge` gives `accepted`: 31 rows within tolerance, 0 outside, none not
  judged, the popularity rows among them.
- Held by `builder/tests/test_trace.py` (`test_capture_pair_against_the_tolerances`).
- Found on the way: the dry run's `--metrics` took different instances' files for one when it
  merged them (a counter of each walk's own), so the popularity rows failed; a file is now keyed
  by its path (`runner/aeiou/src/metrics.rs`, `Metrics::file`), and no committed capture's
  verdict moved.

**Reproducibility.** No draws: the same 100,097 ops at any seed (`shape.json`).

**Comparability.** Operation-level, by the fingerprint and the lock's workload id (D1). A run is
buffered `sync`.

**Limits.**
- Not issued: rank 0's ~~`access` and~~ `statfs` (G10; md-workbench asks no `access` of the data
  directory, the capture shows none); md-workbench's position file,
  `RESULTS/mdworkbench.status`, outside the data directory.
- Not done: the bench's verification of what it reads (`-X`). The runner never interprets data
  (G5).
- ~~Until contract 0.42 (G13) every object carries the timestamp words of the rank that writes it;
  md-workbench writes a bench's object with those of the rank its name carries. Bytes differ,
  never their count or place.~~ Since contract 0.42 (2026-12-15, G13) every object carries the
  timestamp words of the rank its name holds, md-workbench's `writeRank`, by a content's `field`.
- `per_round` above `precreate` cannot be run, and nothing in the abstract refuses it (the contract
  has no bound on a parameter, 2026-12-29): an item past the precreated ones is an object another
  rank creates in the same round, in no order with its read. The dry run plans it; `aeiou run` stops in
  `mdworkbench-bench` with a `stat mdworkbench/RANK_SET/file-N: No such file or directory`.
  md-workbench itself warns of it and counts errors, and IO500 then marks the run invalid.
  `../kit/io500_counts.py` and `../kit/contest.py` refuse such counts.
- IO500's drop of caches before a phase is not here (the capture ran with `drop-caches = FALSE`);
  the `suite` step adds IO500's loop.
- The neighbour rule at any rank count beyond 4, and on several hosts, is read from
  md-workbench's source (F20), not traced.

## How the trace was taken

IO500, IOR, and Open MPI's headers built as `IO500_REGISTER.md` says ("How A2 was built"). In
`mdworkbench.ini`: `[debug] stonewall-time = 1`, `[mdworkbench] precreatePerSet = 100`,
`filesPerProc = 100`, every phase but md-workbench's `run = FALSE`, `drop-caches = FALSE`.

```
aeiou-trace capture --source strace --root datafiles -o cap -- mpirun -np 4 ./io500 mdworkbench.ini --mode=extended
aeiou-trace metrics cap/trace.txt --root datafiles \
    --instance-root <pid of each rank's io500> ... -o trace.metrics.json   # the pids that execve io500
aeiou dry-run md_workbench.ast.json --params-file cases/toy-4-ranks/params.json --replicas 4 --metrics-json a.json
aeiou-trace compare --judge trace.metrics.json a.json --self ...           # seeds 2 to 4
```
