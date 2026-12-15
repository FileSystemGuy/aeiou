# `ior_hard`: IO500's ior-hard, one shared file strided by rank (2026-12-14)

IO500's `ior-hard-write` and `ior-hard-read` as IO500 at 81c4196 runs IOR e4e4578 under its POSIX
backend (`IO500_REGISTER.md` F1 to F3, F5, F6, F13, F15; brief item 88, stage A3). A reproduction
of IO500's defined operations, never an IO500 score (`DESIGN_REVIEW.md` §3.100, D8). One case,
`toy-4-ranks`, the size it was captured at. A real run's count becomes a case's `segments` by
`../kit/io500_counts.py` (G6).

## Characteristics

Every rank writes one shared file, `ior-hard/file`, in 47,008-byte transfers interleaved by rank,
then reads it back. Each rank is an actor instance (`--replicas` the ranks, D5).

- **Setup**: as `ior_easy`'s. Rank 0 makes `ior-easy` and `ior-hard` (`stat`, `stat` finding
  none, `mkdir` 0700).
- **Write** (`ior-hard-write`): rank 0 alone `stat`s the file and finds none, then a barrier.
  - Then every rank does `open(O_RDWR|O_CREAT, 0664)` of the same file (F2), and a barrier.
  - Then for each segment s in 0 … `segments` − 1, an `lseek(SET)` to `(s · replicas + rank) ·
    xfer`, then a `write xfer`.
  - Then `fsync`, a barrier, `close`, a barrier, and a `stat`.
- **Read** (`ior-hard-read`): the same with `open(O_RDONLY)` and no `fsync`.
  - Each rank reads the blocks of the rank `host_ranks` past it (`-C -Q 1`).
  - On one host those are its own blocks.
- **Cleanup**: IO500's, as `ior_easy`'s. Each rank unlinks its ior-easy file, expecting `ENOENT`.
  Rank 0 unlinks `ior-hard/file` and removes the directories.
- **Data**: IOR's `timestamp` words (F13), a rank's own in every transfer it writes.
- **Emits**: `write_*` and `read_*`, as `ior_easy`'s.
- **Scaling**: by `segments` (IO500's count after stonewalling, D1) and the ranks. `xfer` is
  IO500's fixed 47,008 bytes, not a multiple of any page or block, which is the point of the
  phase.

Generated: its class's README, [`benchmarks/io500`](../README.md), and every case side by side, [`CATALOG.md`](../../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.** One example case, `toy-4-ranks`: four ranks, 1,000 segments. No use case yet (stage
A5's `suite`).

**Evidence.**
- A capture of 2026-12-14 (`cases/toy-4-ranks/captures/2026-12-14/`), taken as `ior_easy`'s.
  - Only ior-hard's two phases ran, `segmentCount 1000`, a one-second stonewall.
- The trace showed:
  - rank r writing blocks r, r + 4, r + 8, …;
  - every rank opening with `O_CREAT`;
  - only rank 0 `stat`ing first;
  - the read-back of each rank's own blocks on one host.
- What the sources say is `IO500_REGISTER.md` F1 to F16.

**Matches.**
- `aeiou-trace compare --judge` gives `accepted`: 29 rows within tolerance, 0 outside, 3 not
  judged. The three are the top 0.1 %, 1 %, and 10 % of objects; one file is fewer than ten.
- Each rank is an instance (`--instance-root`), the abstract at seeds 1 to 4. Held by
  `builder/tests/test_trace.py` (`test_capture_pair_against_the_tolerances`).
- `aeiou run` of the toy case ran to its end (A3, by hand; not a test).

**Reproducibility.** No draws: the same 16,044 ops at any seed (`shape.json`: `stable`, nothing
`moving`). `signature` changes the bytes, never the ops.

**Comparability.** Operation-level, by the fingerprint and the lock's workload id (D1). A run is
buffered `sync`, IOR POSIX's calls.

**Limits.**
- As `ior_easy`'s: ~~no `access` and~~ no `statfs` (G10; rank 0's `access(F_OK)` of the file
  after its `stat`, before the create, issued since contract 0.42), no verification of the reads (`-R`, G5), and
  the count a parameter (D1).
- The interleaving across hosts and the read-back shift (`host_ranks`) are read from IOR's
  source (F6). They were traced on one host only.
