# IO500 against aeiou: the register (brief item 88)

Started 2026-12-14 (stage A0, `DESIGN_REVIEW.md` §3.100, the note "IO500 resumed first: a contest
of load generation"). The deliverable of brief item 88: what IO500's sources say each phase does
(**F**, facts, with their sources), and what aeiou lacks or does differently to reproduce it or to
compete with it on equal terms (**G**, gaps, each placed in the *capture*, the *analysis*, the
*contract*, the *runner*, or the *contest*, the comparison's own fairness). A gap is closed when it
is fixed or written down as a stated limit; the item is finished when every gap is. Append-only
in numbering: a fact found wrong is struck and corrected, never renumbered.

Sources, read at IO500's pins (cloned 2026-12-14, not in the repository):
`github.com/IO500/io500` at `81c4196` (2026-11-12); IOR and mdtest, `github.com/hpc/ior` at
`e4e4578` (2026-10-23, IO500's `IOR_HASH`); pfind, `github.com/VI4IO/pfind` at `2742734`
(IO500's `PFIND_HASH`, not yet read). IO500's rules: `io500.org/rules/submission`, read
2026-12-14. Paths below are `io500/src/…` and `ior/src/…`.

## Facts

- **F1, IOR's timer.** Each rank takes `OPEN_START` just after a barrier, then create or open,
  `OPEN_STOP`, a barrier (`-g`), `RDWR_START`, every transfer and, for a write under `-e`, one
  `fsync` after the last (`ior.c` 1985, inside the transfer loop's function), `RDWR_STOP`, a
  barrier (`-g`), `CLOSE_START`, close, `CLOSE_STOP`, a barrier (`ior.c` 1259–1287 write,
  1426–1448 read). The phase's time is the latest `CLOSE_STOP` less the earliest `OPEN_START`
  over the ranks (`ior.c` 760–777, `MPI_MIN` of even timers, `MPI_MAX` of odd); its bandwidth
  the bytes over that time (`phase_ior.c`, `aggFileSizeForBW / time`). Outside the time: the
  `unlink` of an old file before the write (`ior.c` 1252–1255) and the `stat` after the close
  (`CheckFileSize`, 1291, 1452).
- **F2, IOR's calls (POSIX).** Per transfer `lseek` then `write` or `read`, looped on a short
  count (`aiori-POSIX.c` 739, 754–826); a write's create `open(O_CREAT|O_RDWR, mode)` with no
  `O_TRUNC` and no `O_EXCL` (594, 611), every rank creating ior-hard's one shared file
  (`ior.c` 1262); a read's open `O_RDONLY` (667–683); `fsync` (865); `close` (893).
- **F3, the data IO500 writes.** IO500's `dataPacketType` defaults to `timestamp`
  (`phase_opt.c` 16, passed to every IOR and mdtest phase), for which IOR's per-transfer fill
  returns at once (`utilities.c` 94): the buffer is filled once a test, so every transfer of a
  rank carries the same bytes, its 8-byte word *i* `rank << 32 | (seed + i)` (the verifier's
  expectation, `utilities.c` 243–244). The write path spends no CPU on content; the data
  dedupes across a rank's transfers and compresses. IO500's rule 12 forbids the storage reducing
  data by its content.
- **F4, verification on reads.** IO500 passes `-R` to ior-easy-read and ior-hard-read
  (`phase_ior_easy_read.c`, `phase_ior_hard_read.c`) and `-X` to mdtest-hard-read
  (`phase_mdtest_hard_read.c`). Each such transfer flips one byte of the buffer, reads, and
  compares every 8-byte word with its expectation (`ior.c` 1746–1753, `utilities.c` 195–255;
  `mdtest.c` 758–763), inside the timer. IO500's rules require no content check (rule 8 asks
  only that fresh data be readable from another client); the check is the tools' flags.
- **F5, stonewalling and the counts.** A write phase runs until 300 s (`-D`, `-W`), then every
  rank goes on to the largest count any rank reached (`stoneWallingWearOut=1`, `ior.c`
  1902–1975), so every rank does the same number; the count is stored in the phase's status file
  (`ior-output.c` 403; mdtest's `-x`) and read back by its read phases (`ior.c` 1335; `mdtest.c`
  1293), so a read does what its write did. A write shorter than the stonewall makes the run
  invalid (`phase_ior.c`; rule 4).
- **F6, IOR's read-back shift.** Under `-C -Q 1` a rank reads as `pretendRank = (rank +
  rankOffset) % ranks` (`ior.c` 1797) with `rankOffset = (1 × shift) % ranks`, `shift` 1 when
  ranks are placed round-robin over nodes and the ranks on node 0 when placed in blocks, the
  placement detected at run time (`ior.c` 894–898, 1347–1354). Which file a rank reads depends
  on the ranks a node.
- **F7, mdtest's neighbour.** `-N 1` counts ranks, not nodes: a rank creates its own items, stats
  rank + N's, reads rank + 2N's, removes rank + 3N's (`mdtest.c` 807–810, 758).
- **F8, mdtest's timer.** `t_start` after a barrier, then every item, then `phase_end`: `-Y`'s
  sync and a barrier, then `t_end` (`mdtest.c` 1251–1286, 293–307); the rate is the items over
  `t_end − t_start` (932–942).
- **F9, mdtest's `-Y` is a shell command.** The POSIX backend's sync is `system("sync")`
  (`aiori-POSIX.c` 870–875): every rank forks and runs `sync(1)` once a write phase, inside the
  timer.
- **F10, mdtest's create.** Per item `open(O_CREAT|O_WRONLY)`, for mdtest-hard a 3,901-byte write
  at offset 0, `close` (`mdtest.c` 370–438); the fill a no-op under `timestamp` (F3).

## Gaps

- **G1, contract: no `sync` op** (F9). D4 named it for contract 0.36, which went to `group`
  (2026-12-03); now 0.41. Open: `sync(2)` issued directly, or the fork and `sync(1)` mdtest
  makes, its cost the application's.
- **G2, contract: no hosts' count or ranks a host** (F6). `replicas` reserves the ranks; IOR's
  shift needs the ranks on node 0, so `hosts` (or ranks a host) reserved, and the placement
  (blocks or round-robin) a parameter of the case.
- **G3, contest and runner: IOR's and mdtest's timer** (F1, F8). aeiou's per-phase report sums
  its ops' I/O time; it reports no wall time from a barrier to a barrier over every rank, and a
  measured `group` outside a timeline may not hold a `barrier`. A phase's time as IOR and mdtest
  take it is needed before any rate is compared.
- **G4, contest: content** (F3). Whether aeiou's generator can write every op of an actor with
  the same bytes, at no CPU a write, and what its own fill costs a write: to be measured in A4.
- **G5, contest: verification's CPU** (F4). IO500's reads pay a compare of every word; aeiou
  never compares. The third arm, standalone `ior` and `mdtest` without `-R` and `-X`, is the
  equal comparison; IO500 itself is reported beside it.
- **G6, analysis: the counts are the clock's** (F5). The counts helper reads the status files
  `ior-easy.stonewall`, `ior-hard.stonewall`, `mdtest-easy.stonewall`, `mdtest-hard.stonewall`
  in IO500's result directory, each the count alone as a decimal integer, written by rank 0
  (`utilities.c` 1052–1062).
