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
  on the ranks a node. (G2's proposal: `(id + host_ranks) mod replicas`, P2′.)
- **F7, mdtest's neighbour.** `-N 1` counts ranks, not nodes: a rank creates its own items, stats
  rank + N's, reads rank + 2N's, removes rank + 3N's (`mdtest.c` 807–810, 758). Confirmed by a capture on four ranks
  (F15's toy, `-np 4`, 2026-12-14), with the directories it left out: under `-u` (mdtest-easy)
  rank r makes tree r (`mdtest_tree.r.0`) and, after a barrier, creates its items in tree r + N,
  stats in tree r + 2N, reads in r + 3N, removes in r + 4N (`mdtest.c` 814–823, 316–325), so
  every stage touches a tree another rank made; without `-u` (mdtest-hard) every item is in the
  one `mdtest_tree.0`. IOR's read-back on one host reads each rank's own file (F6's shift the
  ranks on node 0, all four).
- **F8, mdtest's timer.** `t_start` after a barrier, then every item, then `phase_end`: `-Y`'s
  sync and a barrier, then `t_end` (`mdtest.c` 1251–1286, 293–307); the rate is the items over
  `t_end − t_start` (932–942).
- **F9, mdtest's `-Y` is a shell command.** The POSIX backend's sync is `system("sync")`
  (`aiori-POSIX.c` 870–875): every rank forks and runs `sync(1)` once a write phase, inside the
  timer.
- **F10, mdtest's create.** ~~Per item `open(O_CREAT|O_WRONLY)`, for mdtest-hard a 3,901-byte write
  at offset 0, `close` (`mdtest.c` 370–438); the fill a no-op under `timestamp` (F3).~~ Corrected
  by the capture (F15): mdtest asks the backend for `IOR_WRONLY|IOR_CREAT` (`mdtest.c` 370–438),
  and IOR's POSIX create opens `O_RDWR|O_CREAT` whatever is asked (F2), so per item
  `openat(O_RDWR|O_CREAT)`, for mdtest-hard `lseek(0, SEEK_SET)` and a 3,901-byte `write`, then
  `close`; mdtest-easy's items empty, no write. The fill a no-op under `timestamp` (F3), the
  buffer filled once (`mdtest.c` 2560–2561).

- **F11, sync's place in IOR (added 2026-12-14, the user's question whether `system("sync")` is
  a callout for a vendor's sync, as find's `external-script` is).** It is not, by the code and
  the docs. `-Y` came in as a shell command (`4df051b`, 2019-08-26, "New option -Y to invoke the
  sync command"; its help, "call the sync command after each phase (included in the timing;
  note it causes all IO to be flushed from your node)"), and six days later moved into the
  backend interface (`e3db175`, `.sync` in `aiori.h` 114, "synchronize every pending operation
  for this storage"): DAOS's DFS calls `dfs_sync`, and CephFS, IME, Gfarm, CHFS, FINCHFS, and
  both S3 backends have their own (`.sync =` in each `aiori-*.c`); libnfs has none. The vendor's
  hook is the backend, chosen for the whole run by IO500's `api`; the POSIX backend's shell
  command is its plain form (`sync(1)` with no argument calls `sync(2)`). IO500 has callouts
  only for `drop-caches-cmd` and the find phases' `external-script`; mdtest's `prologue` and
  `epilogue` shell hooks are not passed by IO500. A `sync` found first on `PATH` would be
  taken, but nothing documents it and rule 2 (no edits) argues against it.
- **F12, IOR's clock over nodes.** `GetTimeStamp` is `gettimeofday` (`utilities.c` 969–979), and
  F1's earliest start and latest end are taken from each node's own clock; the skew correction
  is commented out as obsolete (`TimeDeviation`, `utilities.c` 981–1007; `ior.c` 303). A node's
  clock offset enters IOR's phase time as it is; mdtest's time is rank 0's alone (F8).
- **F13, IOR's buffer under `timestamp`, exactly.** Filled once (`generate_memory_pattern`,
  `utilities.c` 160–193): 8-byte word *i* is `rank << 32 | (signature + i)`, little-endian, and
  each byte past the last whole word is the low byte of its own index in the buffer; the
  signature is `-G`'s value, which IO500 sets per phase (`u_phase_unique_random_number`).
  ior-hard's 47,008 bytes are 5,876 whole words; mdtest-hard's 3,901 are 487 and five bytes
  (mdtest's own fill read in A2: the same, F16).

- **F14, mdtest sleeps a second before every test** (`mdtest.c` 2645, unconditional, in the loop
  over process counts, once under IO500). IO500 times a phase around `phase->run()`
  (`main.c` 475–478), so every mdtest phase's printed time, and its check against the stonewall
  (484–490), hold that second; its rate does not, being mdtest's own items over its own time
  (`phase_mdtest.c` 4–9, F8). Found in the toy capture as 1.04 s with no call on either rank
  before the first stat; the capture's `--seccomp-bpf` filter traces no sleep.
- **F15, the toy capture, phase by phase (A2, 2026-12-14).** IO500 at its pins built in the
  scratchpad, two ranks under Open MPI 4.1.6 on one host (ext4), a one-second stonewall and toy
  sizes (ior-easy 2 MiB transfers, 32 MiB a rank; ior-hard 1,000 segments; mdtest 1,000 items a
  rank), captured by `aeiou-trace capture --source strace` (10 s, 21 MB). The calls on the data
  directory of each rank, phase by phase (phases split at rank 0's create of `results/PHASE.txt`):
  - ior-easy-write: `openat(O_RDWR|O_CREAT)`, 16 × (`lseek SEEK_SET`, `write` 2 MiB), `fsync`,
    `close`; ior-hard-write the same on the one shared file, 1,000 × 47,008 bytes (F2).
  - mdtest-easy-write: 1,000 × (`openat(O_RDWR|O_CREAT)`, `close`), a `mkdir` a rank's directory;
    then each rank's `/bin/sh` and `/usr/bin/sync` by `vfork` (F9). mdtest-hard-write: 1,000 ×
    (`openat(O_RDWR|O_CREAT)`, `lseek`, `write` 3,901, `close`) and the same sync (F10).
  - find (pfind, inside IO500's process, its `find.csv` written at its end): `getdents64` × 12 and
    `newfstatat` × about 18 a rank.
  - ior-easy-read, ior-hard-read: `openat(O_RDONLY)`, (`lseek`, `read`) a transfer, `close`, no
    `fsync`; ior-rnd4K-easy-read 8,192 × (`lseek`, `read` 4,096).
  - mdtest-easy-stat, mdtest-hard-stat: 1,000 × `newfstatat` a rank; mdtest-hard-read 1,000 ×
    (`openat(O_RDONLY)`, `lseek`, `read` 3,901, `close`); the deletes 1,000 × `unlink` a rank and
    each directory's `rmdir`.
  - Outside the items: rank 0's `access` and `statfs` of the data directory once a phase, and
    `newfstatat` of IOR's file before and after (F1). No `O_TRUNC`, `O_EXCL`, or `O_DIRECT`
    anywhere.
- **F16, the bytes (A2, 2026-12-14).** Files written by the built `ior` (`-G 12345`, ior-hard's
  shared file, 2 ranks, 3 segments) and `mdtest` (`-w 3901 -G 777`) match F13's formula at every
  transfer and every item, rank by rank. The same files written by `aeiou run` under contract
  0.41's `content` (`actor.id << 32 | 777 + word`, 3,901 bytes, 2 replicas) are byte-identical
  to mdtest's (`cmp`).

How A2 was built (none of it installed on the host): GNU m4 1.4.19, autoconf 2.71, and automake
1.16.5 from GNU's tarballs into the scratchpad, `aclocal` given the host's macros
(`ACLOCAL_PATH=/usr/share/aclocal`, else `PKG_CHECK_MODULES` goes unexpanded and autoconf blames
`AC_SUBST`); Open MPI's headers from Ubuntu's `libopenmpi-dev` 4.1.6 unpacked (`dpkg -x`) beside
the host's runtime, with a two-line `mpicc` over them; then IO500's own `prepare.sh`.

## Gaps

- **G1, contract: no `sync` op** (F9, F11). D4 named it for contract 0.36, which went to `group`
  (2026-12-03); now 0.41. ~~Open: `sync(2)` issued directly, or the fork and `sync(1)` mdtest
  makes, its cost the application's.~~ Proposed: `sync(2)` issued directly (F11: a vendor's
  sync is another backend, not another command); mdtest's fork and exec, once a rank a write
  phase, a stated difference (`DESIGN_REVIEW.md` §3.100, "Contract 0.41 proposed"); revised the
  same day to a named hook, `hook {name: sync, scope: instance}`, `sync(2)` by default and a
  command the person running may bind (P1′; `WGRulesToDo.md` 53). **Fixed 2026-12-14**, contract
  0.41 built: `hook` of scope `instance`, `host`, or `run`, and `aeiou run --hook NAME=COMMAND`
  (`DESIGN_REVIEW.md` §3.100, "Contract 0.41, built").
- **G2, contract: no hosts' count or ranks a host** (F6). `replicas` reserves the ranks; IOR's
  shift needs the ranks on node 0, so `hosts` (or ranks a host) reserved, and the placement
  (blocks or round-robin) a parameter of the case. **Fixed 2026-12-14**, contract 0.41: `hosts`
  and `host_ranks` reserved, blocks alone (P2′), IOR's read-back `(id + host_ranks) mod
  replicas`.
- **G3, contest and runner: IOR's and mdtest's timer** (F1, F8). aeiou's per-phase report sums
  its ops' I/O time; it reports no wall time from a barrier to a barrier over every rank, and a
  measured `group` outside a timeline may not hold a `barrier`. A phase's time as IOR and mdtest
  take it is needed before any rate is compared. Proposed 2026-12-14: `clock` and `emit` with a
  reduction over every instance (P3′), the clock's values reaching only an `emit` (V46).
  **Fixed 2026-12-14**, contract 0.41: `clock` and `emit`, and every phase marked by the runner
  from its first op's issue to its last op's completion over every host
  (`result.phase.NAME.wall_s`, rank 0's clock).
- **G4, contest: content** (F3, F13). Whether aeiou's generator can write every op of an actor with
  the same bytes, at no CPU a write, and what its own fill costs a write: to be measured in A4.
  Rule 12 makes content irrelevant to a valid system's work, but not to the client's: at ratio
  1 aeiou does no compression work, yet fills every byte of every write with a fresh SFC64
  stream (`run.rs` `fill`, `payload.rs` `Filler`), where IOR fills once. So turning off
  compression and dedupe saves nothing; a content filled once an actor does. Proposed
  (2026-12-14): a namespace's `content` of a word formula, filled once an actor and every write
  a prefix of it, written as IOR's F13 bytes, so the CPU is equal and real IOR's `-R` can
  verify what aeiou wrote (`DESIGN_REVIEW.md` §3.100, "Contract 0.41 proposed"). **Contract
  part fixed 2026-12-14**, contract 0.41's `content`: an instance's words made once and copied
  into each write; the copy's cost, and a write with none, are A4's to measure.
- **G5, contest: verification's CPU** (F4). IO500's reads pay a compare of every word; aeiou
  never compares. The third arm, standalone `ior` and `mdtest` without `-R` and `-X`, is the
  equal comparison; IO500 itself is reported beside it.
- **G6, analysis: the counts are the clock's** (F5). ~~The counts helper reads the status files
  `ior-easy.stonewall`, `ior-hard.stonewall`, `mdtest-easy.stonewall`, `mdtest-hard.stonewall`
  in IO500's result directory, each the count alone as a decimal integer, written by rank 0
  (`utilities.c` 1052–1062).~~ Corrected 2026-12-14 by A3: each phase's `cleanup` unlinks its
  status file (`phase_ior_easy.c` 28–29 and the other three), so a finished run has none. **Fixed
  2026-12-14**: `workloads/benchmarks/io500/kit/io500_counts.py RESULTS_DIR -o OUT_DIR` writes the
  four mechanisms' parameter files from what stays: IOR's write `.txt`, its line `stonewalling
  pairs accessed min: A max: B` (`ior.c` 1932), B a rank's transfers or segments, and ior-easy's
  `xfersize`; mdtest's `.csv` (`--saveRankPerformanceDetails`), its row `all,ITEMS` the count
  the phase ran (`mdtest.c` 1478: the worn-out maximum in the write, 1228, the status file's
  count in the later phases, 1299), a later phase's first; never mdtest's `N tasks, M files`,
  printed at its start with the configured `-n` (2668). Checked on two stonewalled toy runs
  (four ranks, one second): mdtest-easy at `-n 5000000` stopped at max 86,303, every phase's
  CSV row 86,303, its `.txt` still `-n 5000000`; ior-easy at `blockSize 2g`, `max: 836`, so
  `transfers` 836. `builder/tests/test_kits.py` (`test_io500_counts_*`).
- **G7, contest: the clock over hosts** (F12). aeiou's phase time over several hosts, put on rank
  0's clock by the offsets the coordinator measures (`Server::clocks`), is the truer one; IOR's
  is each node's raw clock. Both reported, with the largest offset, so a gap that is skew is
  seen as skew.
- **G8, capture: a root removed during the capture** (F15). IO500 removes its data directory at its
  end, and the capture's check at the end said each of the root's mount fields "was ... and is
  null". **Fixed 2026-12-14**: one line, `--root PATH: not there at the end (why)`
  (`capture.rs` `root_changes`).
- **G10, contract: `access` and `statfs`** (F15). Before its create each IOR rank calls
  `access(F_OK)` on its file (after a `stat` that finds none), and rank 0 calls `access` and
  `statfs` on the data directory once a phase; the contract has neither call. Open: an `access`
  op (a generic call, on NFS an ACCESS or GETATTR of its own) in a contract after 0.41, and
  `statfs` the same or a stated limit (rank 0, once a phase, outside IOR's timer). Until decided
  the abstracts leave both out, said in their Fidelity. **Decided 2026-12-14** (the user, "I agree
  with both recommendations"): an `access` op in the next contract (0.42), issued by the four
  abstracts where IOR and mdtest call it; `statfs` a stated limit. Not built yet.
- **G11, contract: ior-rnd4K's permutation** (F2). `ior-rnd4K-easy-read` (`-z -z -z`, IOR's
  random offsets) reads ior-easy's file in 4 KiB transfers at offsets permuted by IOR's LFSR,
  seeded by its pretend rank + 1; the contract has a positional draw but no expression for a
  given generator's permutation, so the abstract cannot issue IOR's offsets, only offsets of the
  same multiset in another order. Open: a `permute` expression naming the generator (IOR's LFSR,
  defined by its source), or the order stated as a limit with the multiset kept. Until decided
  `ior_easy` holds no rnd4K phase, and the plan's rnd4K case waits. **Decided 2026-12-14** (the user,
  "I agree with both recommendations"): a `permute` expression naming the generator, IOR's LFSR
  defined from its source, in contract 0.42, so the random reads issue IOR's offsets in IOR's
  order. Not built yet.
- **G9, contest: mdtest's second** (F14). An aeiou phase holds no sleep; a comparison of phase
  times with IO500's printed ones takes the second off IO500's, or compares rates, which hold
  none. The standalone arm (G5) runs mdtest with the same sleep.
