# `mdtest_easy`: IO500's mdtest-easy, empty files in a tree per rank (2026-12-14)

IO500's `mdtest-easy-write`, `mdtest-easy-stat`, and `mdtest-easy-delete` as IO500 at 81c4196
runs mdtest e4e4578 under IOR's POSIX backend (`IO500_REGISTER.md` F5, F7 to F10, F14, F15; brief
item 88, stage A3). A reproduction of IO500's defined operations, never an IO500 score
(`DESIGN_REVIEW.md` §3.100, D8). One case, `toy-4-ranks`, the size it was captured at. A real
run's count becomes a case's `items` by `../kit/io500_counts.py` (G6).

## Characteristics

Metadata only: no byte is read or written. Each rank is an actor instance (`--replicas` the ranks,
D5). The phases are mdtest's `-n ITEMS -u -L -F -N 1`; under mdtest's rule (F7) a later phase takes
the items of the rank `stride` (`-N`) past the one before.

- **Setup**: IO500's, as `ior_easy`'s.
- **Write** (`mdtest-easy-write`):
  - Rank 0 makes `mdtest-easy` and `mdtest-easy/test-dir.0-0`; each rank makes its tree,
    `mdtest_tree.{rank}.0`.
  - Then mdtest's timer: a barrier, then `items` × (`open(O_RDWR|O_CREAT, 0664)`, `close`) of
    `file.mdtest.{rank}.{i}` in the tree of rank r + 1, i in order 0 … `items` − 1.
  - Then the `sync` hook (`-Y`), then a barrier.
- **Stat** (`mdtest-easy-stat`): a barrier, `items` × `stat` of rank r + 1's items in the tree of
  r + 2, a barrier.
- **Delete** (`mdtest-easy-delete`): a barrier, `items` × `unlink` of rank r + 3's items in the
  tree of r + 4, a barrier.
  - Then each rank removes its own tree (r + 4 is r at four ranks, never in general), and rank 0
    removes `test-dir.0-0`.
- **Cleanup**: IO500's, as `ior_easy`'s.
- **Emits**: `write_*`, `stat_*`, and `delete_*` (`_start` min, `_end` max, `_items` sum), mdtest's
  timer from the barrier before the items to the barrier after them, the sync inside it (F8).
- **Scaling**: by `items` (IO500's count after stonewalling, D1), `stride`, and the ranks. A
  directory holds one rank's items.

Generated: its class's README, [`benchmarks/io500`](../README.md), and every case side by side, [`CATALOG.md`](../../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** One example case, `toy-4-ranks`: four ranks, 1,000 items a rank. No use case yet (stage
A5's `suite`).

**Evidence.**
- A capture of 2026-12-14 (`cases/toy-4-ranks/captures/2026-12-14/`), taken as `ior_easy`'s.
  - Only mdtest-easy's three phases ran, `n 1000`, a one-second stonewall.
- The trace showed:
  - the tree rule rank by rank;
  - the items in order 0 … n − 1 in every phase;
  - the one `mkdir` a tree;
  - each rank's fork of `sh -c sync` and `sync(1)` after its creates.
- The sources are `IO500_REGISTER.md` F7 to F10.

**Matches.**
- `aeiou-trace compare --judge` gives `accepted`: 9 rows within tolerance, 0 outside, 6 not
  judged. The six are the popularity rows, as no bytes or objects are read or written.
- Held by `builder/tests/test_trace.py` (`test_capture_pair_against_the_tolerances`). The calls
  are checked by their counts and kinds; a metadata-only trace has no locality rows.
- `aeiou run` of the toy case ran to its end, its hook `sync` called 4 times (A3, by hand; not a
  test).

**Reproducibility.** No draws: the same 16,026 ops at any seed (`shape.json`: `stable`, nothing
`moving`).

**Comparability.** Operation-level, by the fingerprint and the lock's workload id (D1). A run is
buffered `sync`.

**Limits.**
- Not issued: ~~rank 0's `access(F_OK)` before each `mkdir` and once a later phase, and~~ its
  `statfs` once a phase (G10). Since contract 0.42 rank 0's `access(F_OK)` is issued as the
  capture shows: of each base directory before its `mkdir` (`ENOENT`), of `mdtest-easy` before
  the stat and the delete, and of `test-dir.0-0` before its `rmdir`, 5 in all.
- mdtest's `-Y` forks `sh` and `sync(1)` on every rank (F9). Here it is the `sync` hook,
  `sync(2)` in the instance, unless `aeiou run --hook sync=COMMAND` binds a command (contract
  0.41).
- Not done: mdtest's one-second sleep before every test (F14). IO500's printed phase time holds
  it and its rate does not (G9).
- The count is a parameter (D1). The tree rule at any stride or rank count beyond 4 ranks,
  `-N 1`, is read from mdtest's source (F7), not traced.
