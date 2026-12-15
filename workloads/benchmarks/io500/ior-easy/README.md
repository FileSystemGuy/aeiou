# `ior_easy`: IO500's ior-easy, a file per rank (2026-12-14)

IO500's `ior-easy-write` and `ior-easy-read` as IO500 at 81c4196 runs IOR e4e4578 under its POSIX
backend (`IO500_REGISTER.md` F1 to F3, F5, F6, F13, F15; brief item 88, stage A3). A reproduction
of IO500's defined operations, never an IO500 score (`DESIGN_REVIEW.md` §3.100, D8). One case,
`toy-4-ranks`, the size it was captured at. A real run's counts become a case's parameters by
`../kit/io500_counts.py` (G6).

Since contract 0.42 (2026-12-15, G11) `ior_easy.py` emits a second abstract, `ior_easy_rnd4k`:
ior-easy-write, then `ior-rnd4K-easy-read` in place of ior-easy-read, with its case
`rnd4k-toy-4-ranks`.

## Characteristics

Write, then read back, then remove. Each rank is an actor instance (`--replicas` the ranks, D5).

- **Setup**, rank 0: for each of `ior-easy` and `ior-hard`, a `stat` of the root, a `stat` that
  finds no directory, a `mkdir` 0700. IO500's setup makes both whatever phases run.
- **Write** (`ior-easy-write`): a `stat` of the rank's file finding none, then a barrier.
  - Then `open(O_RDWR|O_CREAT, 0664)` of `ior-easy/ior_file_easy.{rank:08}` and a barrier.
  - Then `transfers` × (`lseek(SET)`, `write xfer`) at offsets 0, xfer, 2·xfer, …
  - Then `fsync` (`-e`), a barrier, `close`, a barrier, and a `stat`.
- **Read** (`ior-easy-read`): the same steps with `open(O_RDONLY)` and no `fsync`.
  - Each rank reads the file of the rank `host_ranks` past it, `(id + host_ranks) mod replicas`
    (`-C -Q 1`, ranks placed on hosts in blocks).
  - On one host that is the rank's own file.
- **Random read** (`ior-rnd4K-easy-read`, `ior_easy_rnd4k` alone; IO500's `-z -z -z -t 4096
  -b 4096 -s -1 -C -Q 2` with wear-out):
  - Each rank `stat`s the file of the rank `2 × host_ranks` past it, IOR's pretend rank, for its
    size, the LFSR's range.
  - Then the read's steps with `reads` × (`lseek(SET)`, `read 4096`), read k at 4096 × value k of
    IOR's LFSR permutation of the file's `transfers × xfer / 4096` blocks seeded by the pretend
    rank + 1 (contract 0.42's `permute`, `ior_lfsr`): each block at most once while `reads` is at
    most the blocks, in no order a storage system can predict but by IOR's generator.
  - `reads` is IO500's count after stonewalling, every rank going on to the largest (D1).
- **Cleanup**: each rank unlinks its file, then rank 0 removes the directories. Rank 0 also
  unlinks `ior-hard/file` and removes `mdtest-easy` and `mdtest-hard`, expecting `ENOENT`.
- **Data**: IOR's `timestamp` words, `rank << 32 | signature + i`, the same bytes in every
  transfer of a rank (contract 0.41's `content`, F13).
- **Emits**: `write_start`, `write_end` and `read_start`, `read_end`, IOR's timer from the
  earliest open to the latest close over the ranks (F1). Also `write_bytes` and `read_bytes`;
  the random read's as `rnd4k_read_start`, `rnd4k_read_end`, `rnd4k_read_bytes`.
- **Scaling**: by `transfers` (IO500's count after stonewalling, D1), `xfer` (2 MiB by default),
  and the ranks.

Generated: its class's README, [`benchmarks/io500`](../README.md), and every case side by side, [`CATALOG.md`](../../../CATALOG.md); each case's `shape.json` and `DESCRIPTION.md` beside it.

## Fidelity

**Kind.**
- One example case, `toy-4-ranks`: four ranks, 16 transfers of 2 MiB a rank.
- One of `ior_easy_rnd4k`, `rnd4k-toy-4-ranks`: the same write, then 6,191 reads of 4 KiB a rank.
- No use case yet. A use case at IO500's 300-second stonewall, with its check after the run, is
  stage A5's `suite`.

**Evidence.**
- A capture of 2026-12-14 (`cases/toy-4-ranks/captures/2026-12-14/`).
  - Real IO500 81c4196 with IOR e4e4578, both built in a scratch directory.
  - Run under Open MPI 4.1.6 as `mpirun -np 4` on one host (ext4, Linux 6.18).
  - Only the two phases ran, with a one-second stonewall.
  - Traced from the start by `aeiou-trace capture --source strace`.
- `ior_easy_rnd4k`'s of 2026-12-15 (`cases/rnd4k-toy-4-ranks/captures/2026-12-15/`), the same way
  with ior-easy-write and ior-rnd4K-easy-read alone.
- What the traces and sources showed is `IO500_REGISTER.md` F1 to F16.
- The metrics and the capture record (`trace.capture.json`, the trace's SHA-256) are kept; the
  raw trace is not.

**Matches.**
- `aeiou-trace compare --judge` gives `accepted`: 29 rows within tolerance, 0 outside. Each rank's
  process is an instance (`--instance-root`), the abstract at seeds 1 to 4.
  `builder/tests/test_trace.py` (`test_capture_pair_against_the_tolerances`) holds the verdict.
- `aeiou run` of this abstract was itself captured. Each rank's calls were IO500's in order, but
  ~~for the `access` below~~ for IOR's `access`, issued since contract 0.42 (A3, by hand; not a
  test).
- Since contract 0.42 (2026-12-15, G10) each rank's `access(F_OK)` of its file after the `stat`
  that finds none, before its create, as the capture shows: the capture's metrics, made again by
  the `aeiou-trace` that counts `access`, hold 4 of them, and the verdict is unchanged.
- `ior_easy_rnd4k`: `accepted`, 30 rows within tolerance, every distance 0; every rank's 6,191 read
  offsets in the trace are IOR's LFSR's, one by one (the case's README).
- The bytes follow F13's formula. The same `content` gave files byte-identical to mdtest's (F16).

**Reproducibility.**
- The abstract draws nothing: the same 303 ops at any seed (`shape.json`: `stable`, nothing
  `moving`).
- `signature` changes the bytes, never the ops. IO500 makes a new signature every run from the
  phase's name and the time; 4711 is its value when that hash is degenerate.

**Comparability.**
- Operation-level, by the fingerprint and the lock's workload id (D1: no `order: "run"`).
- The abstract declares no backend, so a run is buffered `sync`, which issues IOR POSIX's calls.
- IO500's own numbers are compared with aeiou's phase marks and emits, not its score (D8).

**Limits.**
- Not issued:
  - ~~IOR's `access(F_OK)` before its create, and~~ rank 0's `statfs` once a phase (G10: `statfs` a
    stated limit; `access` issued since contract 0.42).
  - ~~ior-rnd4K-easy-read's LFSR-permuted 4 KiB reads (G11, open).~~ Issued since contract 0.42
    (2026-12-15, G11) by `ior_easy_rnd4k`.
  - The data directory's own removal; the run's root is kept.
- Not done: IOR's verification of every word read (`-R`, F4). The runner never interprets data,
  and the standalone arm without `-R` is the equal comparison (G5).
- The count is a parameter, not the clock's (D1). A run shorter than IO500's stonewall says
  nothing of IO500's validity until a use case's constraint judges it.
- Traced on one host only. The read-back shift across hosts (`host_ranks`) is read from IOR's
  source (F6), not traced.

## How the trace was taken

IO500, IOR, and Open MPI's headers built as `IO500_REGISTER.md` says ("How A2 was built"). In
`toy.ini`: `[debug] stonewall-time = 1`, `[ior-easy] transferSize = 2m, blockSize = 32m`, every
phase but `ior-easy-write` and `ior-easy-read` `run = FALSE`, `drop-caches = FALSE`.

```
aeiou-trace capture --source strace --root datafiles -o cap -- mpirun -np 4 ./io500 toy.ini
aeiou-trace metrics cap/trace.txt --root datafiles \
    --instance-root <pid of each rank's io500> ... -o trace.metrics.json   # the pids that execve io500
aeiou dry-run ior_easy.ast.json --params-file cases/toy-4-ranks/params.json --replicas 4 --metrics-json a.json
aeiou-trace compare --judge trace.metrics.json a.json --self ...           # seeds 2 to 4
```
