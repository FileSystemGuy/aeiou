# `mdtest_hard`: IO500's mdtest-hard, small files in one shared directory (2026-12-14)

IO500's `mdtest-hard-write`, `-stat`, `-read`, and `-delete` as IO500 at 81c4196 runs mdtest
e4e4578 under IOR's POSIX backend (`IO500_REGISTER.md` F3, F5, F7 to F10, F13 to F16; brief item
88, stage A3). A reproduction of IO500's defined operations, never an IO500 score
(`DESIGN_REVIEW.md` §3.100, D8). One case, `toy-4-ranks`, the size it was captured at. A real
run's count becomes a case's `items` by `../kit/io500_counts.py` (G6).

## Characteristics

Every rank's files are in one directory, `mdtest-hard/test-dir.0-0/mdtest_tree.0`, each 3,901
bytes. Each rank is an actor instance (`--replicas` the ranks, D5). The phases are mdtest's
`-n ITEMS -t -w 3901 -e 3901 -F -P -N 1`, with no `-u`, so there is one tree.

- **Setup**: IO500's, as `ior_easy`'s.
- **Write** (`mdtest-hard-write`):
  - Rank 0 makes `mdtest-hard`, `test-dir.0-0`, and the tree.
  - Then mdtest's timer: a barrier, then `items` × (`open(O_RDWR|O_CREAT, 0664)`, `lseek(0)`,
    `write 3901`, `close`) of `file.mdtest.{rank}.{i}`.
  - Then the `sync` hook (`-Y`), then a barrier.
- **Stat** (`mdtest-hard-stat`): `items` × `stat` of rank r + 1's items.
- **Read** (`mdtest-hard-read`): `items` × (`open(O_RDONLY)`, `lseek(0)`, `read 3901`, `close`) of
  rank r + 2's items.
- **Delete** (`mdtest-hard-delete`): `items` × `unlink` of rank r + 3's items. Then rank 0 removes
  the tree and `test-dir.0-0`.
- Each of these phases is mdtest's timer: a barrier, the items, (the sync,) a barrier.
- **Cleanup**: IO500's, as `ior_easy`'s.
- **Data**: IOR's `timestamp` words (F13), byte-identical to mdtest's files (F16).
- **Emits**: `write_*`, `stat_*`, `read_*`, and `delete_*`, as `mdtest_easy`'s.
- **Scaling**: by `items` (D1), `stride`, and the ranks. One directory holds every rank's items,
  `items × replicas` of them.

Generated: its class's README, [`benchmarks/io500`](../README.md), and every case side by side, [`CATALOG.md`](../../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** One example case, `toy-4-ranks`: four ranks, 1,000 items a rank. No use case yet (stage
A5's `suite`).

**Evidence.**
- A capture of 2026-12-14 (`cases/toy-4-ranks/captures/2026-12-14/`), taken as `ior_easy`'s.
  - Only mdtest-hard's four phases ran, `n 1000`, a one-second stonewall.
- The trace showed:
  - the `lseek` before each write and read (F10);
  - the neighbour rule rank by rank;
  - one tree made and removed by rank 0.
- The bytes were checked against mdtest's own files by `cmp` (F16).

**Matches.**
- `aeiou-trace compare --judge` gives `accepted`: 27 rows within tolerance, 0 outside, 1 not
  judged. The one is the top 0.1 % of objects; 2,000 objects are too few.
- Each rank is an instance (`--instance-root`), the abstract at seeds 1 to 4. Held by
  `builder/tests/test_trace.py` (`test_capture_pair_against_the_tolerances`).
- `aeiou run` of the toy case ran to its end, its hook `sync` called 4 times (A3, by hand; not a
  test).

**Reproducibility.** No draws: the same 40,020 ops at any seed (`shape.json`: `stable`, nothing
`moving`). `signature` changes the bytes, never the ops.

**Comparability.** Operation-level, by the fingerprint and the lock's workload id (D1). A run is
buffered `sync`.

**Limits.** As `mdtest_easy`'s: ~~no `access` or~~ no `statfs` (G10; rank 0's `access` issued
since contract 0.42 as mdtest-easy's, and before the read too, 6 in all), `sync(2)` in place of the forked
`sync(1)` (F9), no one-second sleep (F14, G9), and the count a parameter (D1). Also not done:
mdtest's verification of every word read (`-X`, F4; G5).
