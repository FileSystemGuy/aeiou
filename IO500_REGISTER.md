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
(IO500's `PFIND_HASH`, ~~not yet read~~ read 2026-12-14 for A5, with IOR's `md-workbench.c`). IO500's rules: `io500.org/rules/submission`, read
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

- **F17, pfind's calls (A5, 2026-12-14; `pfind.c` at `2742734`, the toy capture's find phase).**
  Every rank resolves the start directory (`realpath`: `readlink`, `getcwd`) and opens it
  (`opendir`, never closed: glibc's `openat(O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_DIRECTORY)` and
  `fstat`); rank 0 `lstat`s the timestamp file when `-newer` is given (`pfind.c` 162–170). A
  directory is read by `opendir`, `getdents64` of 32 KiB until empty, and `closedir`
  (`find_do_readdir`, 563–700). Of each entry, `.` and `..` skipped: a directory is queued
  without a name test; any other is tested against `-name`, `*01*` turned into the unanchored
  regex `.*01.*` (`pfind-options.c` 75–93), so a name matches when it contains `01`; a matching
  one is `lstat`ed by path (`newfstatat`) only when a test needs its inode (`-newer` against
  the timestamp's `st_ctime`, `-size 3901c`), else counted found with no call (`needs_stat`,
  209–211, 650–668). `find-easy` (`mdtest-easy/`, `-name` alone) therefore issues no `stat`;
  `find` (the whole data directory) and `find-hard` (`mdtest-hard/`) `stat` every matching name.
  The rate is every non-directory entry seen, matched or not (`total_files`), over the slowest
  rank's time from before `realpath` to the end of the walk (`pfind.c` 487, `phase_find.c`),
  in kIOPS. IO500 always passes `-C` (count, no output) and `-q 10000`.
- **F18, pfind's distribution (A5).** Rank 0 starts with the root and every other rank steals:
  an idle rank asks a random rank (`rand() % size`) for half its queue (`pfind.c` 380–455);
  the queue holds directories and the matching names waiting for their `lstat`, so one large
  directory is read by one rank (no `-H`) while its `lstat`s are spread by stealing; the end is
  a token passed round the ranks (277–318). Which rank reads which directory and `stat`s which
  name follows timing. In the toy capture (two ranks, 1,000 items) each rank read about half
  the directories and `stat`ed the names it read itself: nothing was stolen at that size.
- **F19, the timestamp phase (A5).** Rank 0 alone `fopen(w)`s and closes
  `RESULTS/timestampfile` (`phase_timestamp.c`): `openat(O_WRONLY|O_CREAT|O_TRUNC)`, `close`,
  in the result directory, not the data directory. `find` alone has rank 0 `fopen(r)` it before
  pfind starts (`phase_find.c` 19–26).
- **F20, md-workbench (A5; `ior/src/md-workbench.c` at `e4e4578`, `phase_mdworkbench*.c`).**
  IO500 runs it three times, `-1` (precreate), `-2 -R=2 -X` (two benchmark rounds, the read
  verified), `-3` (cleanup), each `-D=10 -O=1 -t=0.0`, `-S` unset (3,901 bytes), and `-P` and `-I`
  equal, set from mdtest-easy-write's rate when the config does not give them
  (`precreatePerSet = rate × min(stonewall, 60) × 1000 / ranks / 10`; `phase_mdworkbench.c`),
  with no stonewall. The tree: `DATA/mdworkbench/R_D/file-I`. Precreate: rank 0 `mkdir`s the
  prefix, a barrier, then each rank `mkdir`s its ten sets and creates `P` files a set, item-major
  (for each `f`, each `d`): create ~~`WRONLY|CREAT`~~ `RDWR|CREAT`, 0664 (the 2026-12-14 capture; corrected 2026-12-15), `lseek` to 0, one write of the size, close. A round: a
  barrier, then `I` items of ten sets each: `stat`, open `RDONLY`, read, close, and `unlink` of
  the item `f + start` of rank `r − (d+1)`'s set `d`, then a create and write of item
  `P + f + start` for rank `r + (d+1)` in the same set, a FIFO window of `P` files a set; `start`
  moves by `I` a round, kept between runs in `RESULTS/mdworkbench.status`. Cleanup: no barrier,
  each rank unlinks its own remaining items (from `2I`), `rmdir`s its sets, rank 0 the prefix.
  Content: IOR's `timestamp` pattern of the file's named rank (`writeRank`), not the writer's;
  the round's read verified (`-X`). Its rate is the round's ops over the slowest rank's time.
- **F21, IO500's loop around a phase (A5; `main.c` 420–478).** For each phase not a dummy, with
  `drop-caches` set, every rank runs the drop command; then a barrier; then rank 0 times
  `phase->run()`. A phase's printed time is rank 0's.
- **F22, md-workbench's `run` keys (A5, 2026-12-15; `phase_mdworkbench_create.c`, `_bench.c`,
  `_delete.c`).** Each phase reads a `run` key of its own section and then tests
  `mdworkbench_o.run`, the `[mdworkbench]` section's: `[mdworkbench-create] run = FALSE` is read
  and ignored, and only `[mdworkbench] run = FALSE` keeps the three from running. Found when the
  find captures ran md-workbench they had turned off.
- **F23, the modes' phases (A5 step 4, 2026-12-16; `main.c` 22, `phase-definitions.h`, each
  phase's `type`).** A phase is skipped in the standard mode only when its type carries
  `IO500_PHASE_FLAG_OPTIONAL` (`RUN_PHASE`): md-workbench's three, find-easy, and find-hard.
  ior-rnd4K-easy-read's type is `IO500_PHASE_READ` alone, so it runs in both modes, last; it is
  unscored (`IO500_NO_SCORE`), not optional. The standard toy capture ran it (its
  `ior-rnd4K-easy-read.txt` written; `result.txt`'s phases). The order: ior-easy-write,
  mdtest-easy-write, mdworkbench-create, timestamp, find-easy, ior-hard-write,
  mdtest-hard-write, find, find-hard, mdworkbench-bench, ior-easy-read, mdtest-easy-stat,
  ior-hard-read, mdtest-hard-stat, mdworkbench-delete, mdtest-easy-delete, mdtest-hard-read,
  mdtest-hard-delete, ior-rnd4K-easy-read. In the extended mode `find` runs while
  mdworkbench-create's sets exist, so it walks them too. Four phases check the stonewall
  (`verify_stonewall`): the four writes, ior-easy, mdtest-easy, ior-hard, and mdtest-hard.
- **F24, pfind's stealing at find-hard (stage B, 2026-12-18; the disk contest's `find-hard.csv`,
  `rates/disk-g33/`, and pfind alone on a copy of the tree under strace).** mdtest-hard's
  683,776 files are one directory, read by one rank under pfind and under the suite alike (F18,
  G14); 19,968 names contain `01` and are `lstat`ed, the same calls in both (aeiou's report: 20,002
  ops). pfind's reader `stat`s none of them: it sends all 19,968 away (`work items send`), and
  each of the other seven ranks sends about 4,400 steal requests, stealing about one name each, and
  spends 0.23 to 0.30 s `in job stealing` of a 0.26 to 0.32 s phase. The `lstat`s run beside the
  read in both (strace: the other ranks `stat` from 11 ms after the reader opens the directory,
  the walk ending 40 ms after its last `getdents64`). A single-threaded `ls -f` of the directory
  takes 0.16 s, the suite's whole find-hard (0.161 s): the suite is bound by the read, pfind by a
  message round trip a stolen name. aeiou's find-hard at 1.66 of the unverified IO500's rate is
  pfind's own cost, as find-easy's 1.90 is (its stealing and its `regexec` of every name), not
  storage work the suite leaves out. **A stated limit,** D2's consequence as G30 is: the runner
  has no traffic between ranks to model it with, and it is not I/O.
- **F25, ior-hard-read's two clusters on loopback NFS are one stalled `open` (stage B,
  2026-12-18; `rates/nfs300/`, each arm's own timings, aeiou's report, and the client's
  `/proc/self/mountstats`).** The phase ran at about 0.55 or 0.80 to 0.93 GiB/s in every arm. The
  slow rounds are the fast rate plus one stall of about 5 s at the phase's start: aeiou's slowest
  `open` in its two slow rounds 5.18 and 5.25 s (its phase 12.806 and 12.807 s), 0.13 s in its fast
  round (8.08 s), its slowest read 48 ms in any; IOR's own columns put the unverified IO500's
  round-1 stall in its open (5.17 s, its reads 8.45 s) and the verified IO500's round-2 stall in
  its reads (11.98 s against 7.7 to 9.0). Without the stall aeiou's slow rounds run at about
  0.92 GiB/s, the unverified IO500's fast rounds 0.91 and 0.93: **the phase is at parity**; its
  median, 0.60, says which rounds stalled. The stall is the storage's, not a client's: the
  loopback server grants a delegation at nearly every open (since the mount, 5.2 M OPENs, 7.0 M
  DELEGRETURNs, 14 CLOSEs: a file closes on the client and its delegation goes back later, in
  bulk; the DELEGRETURNs queued 46,494 s in all), and an open that meets the client's returns
  waits for them. That link is inferred from the counters, not traced (the server's delegation
  table and the client's tracepoints are root's). To confirm, should it matter: the NFS rates
  again with the server's delegations off (`fs.leases-enable = 0`), the two clusters gone if this
  is so. Any multi-round rate on NFS 4 is to be read with it: the median of a phase that opens
  once is its rounds' stall count.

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
  `xfersize` (its command line's `-t` since 2026-12-29: IOR rounds the printed size); mdtest's `.csv` (`--saveRankPerformanceDetails`), its row `all,ITEMS` the count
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
  abstracts where IOR and mdtest call it; `statfs` a stated limit. ~~Not built yet.~~ **Built
  2026-12-15** (contract 0.42, V50): `access` issued by `ior_easy`, `ior_hard`, `mdtest_easy`,
  `mdtest_hard`, and the three finds (pfind's `faccessat2` of a start ending in `/` too, every
  rank), after IOR's `stat` where IOR makes both; `aeiou-trace` counts `access`, `faccessat`, and
  `faccessat2` as the op, and the eight IO500 captures' metrics were made again with it, every
  verdict unchanged. The sweep found md-workbench asks none.
- **G11, contract: ior-rnd4K's permutation** (F2). `ior-rnd4K-easy-read` (`-z -z -z`, IOR's
  random offsets) reads ior-easy's file in 4 KiB transfers at offsets permuted by IOR's LFSR,
  seeded by its pretend rank + 1; the contract has a positional draw but no expression for a
  given generator's permutation, so the abstract cannot issue IOR's offsets, only offsets of the
  same multiset in another order. Open: a `permute` expression naming the generator (IOR's LFSR,
  defined by its source), or the order stated as a limit with the multiset kept. Until decided
  `ior_easy` holds no rnd4K phase, and the plan's rnd4K case waits. **Decided 2026-12-14** (the user,
  "I agree with both recommendations"): a `permute` expression naming the generator, IOR's LFSR
  defined from its source, in contract 0.42, so the random reads issue IOR's offsets in IOR's
  order. ~~Not built yet.~~ **Built 2026-12-15** (contract 0.42, V49): `permute {gen: ior_lfsr,
  n, seed, at}`, IOR's `u_lfsr_range` ported line for line (`runner/aeiou/src/permute.rs`), held
  to goldens IOR's own `utilities-rand.c` printed (`runner/aeiou/tests/permute/`, eighteen
  `(n, seed)` pairs); `ior_easy.py` emits `ior_easy_rnd4k`, ior-easy-write then
  ior-rnd4K-easy-read, with its case `rnd4k-toy-4-ranks` judged `accepted` against a capture of
  real IO500 (every distance 0, and each rank's 6,191 read offsets IOR's one by one); its count
  `reads` from the read's result file (`kit/io500_counts.py`).
- **G9, contest: mdtest's second** (F14). An aeiou phase holds no sleep; a comparison of phase
  times with IO500's printed ones takes the second off IO500's, or compares rates, which hold
  none. The standalone arm (G5) runs mdtest with the same sleep.

- **G12, contract: find's name test** (F17). The contract has no strings: an expression cannot
  ask whether a name contains `01`. The names are the namespaces' patterns over integer fields
  (`ior_file_easy.{rank:08}`, `file.mdtest.{owner}.{i}`, `file-{i}`), so the test is arithmetic
  on the fields: a field of `w` digits (zero-padded, or `n` unpadded with its digit count)
  contains `01` at digit `k` when `(n div 10^k) mod 100 = 1`, the `0` a real digit; the
  literal parts of a pattern hold no `01` across a field's edge in IO500's names. Proposed: a
  builder helper writing that arithmetic (no contract change), the literal-edge case refused.
  **Decided 2026-12-14** (the user, A5's four questions, each as recommended). ~~Not built
  yet.~~ **Built 2026-12-15**: `Namespace.name_contains(text, **fields)` in the builder, True or
  False when the build can tell, else an `or` over each digit position of each integer field;
  refused where arithmetic cannot decide (a digit or another field beside an integer field, a
  string field given as an expression, a hexadecimal field, a parameter divisor, text mixing
  digits and other characters); held against Python's own test of the formatted name
  (`builder/tests/test_name_contains.py`).
- **G13, contract: a content of the file's own rank** (F20). md-workbench writes each file with
  the `timestamp` words of the rank its name carries, `(r + d + 1) mod ranks` in a round, not the
  writer's; contract 0.41's content reads only `word`, the instance, and parameters (V48), so the
  round's files would carry the writer's words. Rule 12 makes the bytes irrelevant to a valid
  system and aeiou never verifies; F16's byte-identity would not hold for them. Proposed: the
  content may read the written object's integer name fields (`field: NAME`), in 0.42 beside G10
  and G11, made once a file rather than once an instance; or a stated limit. **Decided
  2026-12-14**: the fields, in 0.42. ~~Not built yet.~~ **Built 2026-12-15** (contract 0.42,
  V48 grown): `{"field": NAME}` in a content, an integer field of the written object;
  `md_workbench` writes each object with the timestamp words of the rank its name holds,
  md-workbench's `writeRank` (`md-workbench.c` 702, `generate_memory_pattern`'s
  `rank << 32 | seed + i`), so F16's identity holds for its files too. Its verdict is unchanged
  (the bytes are in no metric).
- **G14, runner: pfind's distribution** (F18; D2 decided a fixed partition). Proposed: the
  directories in the walk's order of the plan, directory `k` read by instance `k mod ranks`; the
  `lstat`s of a directory's matching names spread over every instance, the `j`-th by
  `(k + j) mod ranks`, as stealing spreads them at scale (F18's toy, where the reader `stat`ed
  its own, is the small case); no wait between a directory's read and its names' `lstat`s, so a
  rank may `stat` a name before its directory is read, a stated difference in order. **Decided
  2026-12-14**: spread over every instance (`i` the entry's index among all the directory's
  names, the deviation accepted). ~~Not built yet.~~ **Built 2026-12-15**: `lib/io500.py`'s
  `Walk` and `find_phase`, `workloads/benchmarks/io500/find/`.
- **G15, contest: md-workbench's counts** (F20). `-P` and `-I` come from mdtest-easy-write's rate,
  against "never learn from the run": parameters (D1), the counts helper reading them from
  IO500's `mdworkbench-create` result (its `Args:` line). **Built 2026-12-14**:
  `kit/io500_counts.py` reads `-P`, `-I`, and the signature `-G` from the latest md-workbench
  phase's `Args:` line, the ranks from its `Nodemap:`; `md_workbench` takes them as `precreate`,
  `per_round`, and `signature`.
- **G16, builder: the suite's shared phases** (D7). `aeiou-build --hermetic` denies reads outside
  the script's directory, so `suite` cannot import its components' builders; D7's fallback
  repeats them, held equal phase by phase by a test. ~~Open: the repeat, or the harness admitting
  a class's shared module (`workloads/benchmarks/io500/lib/`).~~ **Decided 2026-12-14**: the
  harness admits a class's shared module, `workloads/benchmarks/io500/lib/`, which every IO500
  script imports. ~~Not built yet.~~ **Built 2026-12-14** (f9edf22).
- **G17, contest: the suite's use cases** (D1, F5, F23). Stage A5 planned use cases `standard`
  and `extended` beside the toy example cases: IO500's geometry locked (ior-hard's 47,008 bytes,
  mdtest's 3,901, `-N 1`), the counts the submitter's, and IO500's stonewall check after the run
  (each write phase's `result.phase.NAME.wall_s` at least 300 s). The counts are the clock's, so
  every system has its own: the counts must be required values. No committed case yet has a
  required value, and the catalog measures every case's shape from its values. ~~Open for the
  user (2026-12-16).~~ **Decided 2026-12-16** (the user chose the recommendation): deferred to
  stage B, whose ten-node run of real IO500 gives counts; the use cases are written then, those
  counts their defaults and the four stonewall checks their constraints. Until then the example
  cases stand.

### Stage B, the blind digest test (2026-12-16)

The answer key `workloads/benchmarks/io500/kit/digest_key.json` (25 items) was committed
(4123bf9) before `aeiou-trace digest` ran on any IO500 capture. The first run: standard mode,
four ranks, `kit/toy.ini`, one strace capture around `mpirun`, the digest given the trace and
the data root alone (`--no-questions`, no instance roots, no application record). Scored by
`kit/score_digest.py`: 14 met, 2 missed, 9 judged. Both misses are the key's: O2 calls a
sequential pass over a whole file `sequential` where the digest's word is `whole`
(`digest.rs` `class`), and O3's pattern `mdtest-hard/` matched the directory templates, the
item template's opens being `whole` 8,000 as the key says. Met: every template with its fields
and counts, every request size, ior-hard's positioned opens, four lanes (one a rank, `mpirun`
and its daemons nothing on the data directory, L1), the find's walk, nothing outside the data
directory, no truncation. The gaps the run found:

- **G18, capture and analysis: the wall clock stepped during the capture.** strace stamps
  each call with the wall clock, and this host's stepped back 0.81 s mid-run; the digest sorted
  each lane's units by their stamps (`lanes_out`), so it put mdtest-hard-stat after
  mdtest-easy-delete (L2 missed), though the trace's lines were in order. The capture had
  recorded the drift (`realtime_minus_monotonic` 1.82 s apart at start and end) and said
  nothing. The cause on this host (2026-12-16): `adjtimex`'s tick at 10,599 µs where 10,000 is
  nominal, the system clock 6% fast against the hardware counter, and systemd-timesyncd
  stepping it back every 32 s poll (offset −1.86 s each time). ~~the tick is being set by
  something on the host, not yet identified~~ Confirmed the same day: two time-keepers with two
  references. WSL keeps the guest on the Windows clock by raising the tick while the guest is
  behind, timesyncd stepped it to NTP, and Windows was 1.07 s off NTP because its time service
  (`w32time`) was not running. With timesyncd stopped the tick fell to 10,000 within two minutes
  and the steps ended; the user then disabled timesyncd and started and resynchronized
  `w32time`, after which the guest is within 1 to 8 ms of three NTP servers, the tick nominal,
  no step in three minutes watched. A host's problem, not aeiou's; but a cluster's clocks can
  step too, so: **fixed the same day.** The digest
  keeps a lane's units in the trace's order (its slots are taken as the calls come), held by
  `digest::tests::a_lanes_phases_follow_the_trace_not_a_stepped_clock` (red first); every
  golden digest unchanged. The capture watches the clocks while the command runs (every 200 ms:
  a step is a jump of the wall clock against the monotonic one over 20 ms between samples,
  beyond slewing's 0.1 ms), and the system clock's rate against `CLOCK_MONOTONIC_RAW`; a step
  under strace, or a rate off by over 0.1%, prints a warning saying what it does to the trace,
  recorded as `clock.steps`, `clock.rate_ppm`, and `clock.warnings` in `capture.json`
  (`capture::tests::the_clock_watch_finds_steps_and_the_clocks_rate`, red first; a 40 s
  capture on this host warned of a −1.843 s step and a 6.03% rate). *Also found:* every
  duration measured on this host by the monotonic clock is 6% long, so the rates of stage A's
  ceiling test and A6's contest here are 6% low in absolute terms, their comparisons unchanged.
- **G19, analysis: several writers of one file read as a rewrite.** ior-hard's four ranks
  write disjoint stripes of one file, each once; the digest's site 8/write says "1 rewritten",
  `rewrite: overwrite (1 path(s) written again)` (R1 missed). A path written by several lanes
  is not written again unless a byte range is. ~~Open: the design.~~ **Fixed 2026-12-17:** a
  rewrite is an open that writes a byte of its path an earlier write wrote: every path's
  written ranges are kept, joined where they touch (memory a path and a range, never a call;
  past 65,536 ranges a path is judged by its opens, as before, and the notes say
  `rewrites_judged_by_opens`), across a truncate and an unlink, so a name written again from
  the start is one (a `latest.pt` saved over itself), and moved by a rename; an `O_APPEND`
  write never is. Several opens of one path are said as `writers` (`digest::tests::
  a_rewrite_is_a_byte_written_again`, red first, and two more). ior-hard reads `new_names`,
  4 writers, under strace, eBPF, and the stonewall: R1's evidence. No golden moved.
- **G20, analysis: reads at positions within a file hidden by its other opens.**
  ior-rnd4K-easy-read's opens (one a rank, about 5,000 to 6,000 positioned 4 KiB reads, each
  block once, IOR's LFSR) fall into the same `set` site as ior-easy-read's sequential opens of
  the same files (site 3/read, `size: drawn`); no `within` site describes them, since a
  `within` site needs the template's one open (K2 missed). ~~Open: the design.~~ **Fixed
  2026-12-17:** the opens of a set that only read, each at eight positions or more, are a
  `within` site of their own however many, pooled (`opens`, reads, each open's distinct
  offsets, skew weighted by its reads), and the set's other opens are judged apart; an open's
  offsets are summed at its close, so no open's are kept after it (`digest::tests::
  opens_that_read_at_many_positions_are_a_within_site_of_their_own`, red first). rnd4K: a
  `within` site, 4 opens, 32,768 reads, 32,768 distinct, reuse 0, uniform, under strace and
  eBPF (25,660 stonewalled), and ior-easy-read's set `size: constant` in all four captures, so
  G26's stonewalled `size` is gone (strace against eBPF: `structure: same`); ior-hard's read, four
  ranks reading stripes of one file, a `within` site too. *2027-01-01 (RC11):* an open that reads its
  whole file as a loader does stays the set's; rnd4K's, over its file some 1,500 times, is none. **Found while building, fixed:** the
  digest read an exported `lseek` with no `ret` (a 0, left out as every call's 0 is) as no
  move, so the read after a seek to 0 was placed after the read before: rnd4K showed 32,764
  distinct offsets of 32,768, one block a rank "read twice", which the trace does not do
  (`digest::tests::a_seek_to_zero_moves_the_position_to_zero`, red first). No golden moved.
- **G21, analysis: metadata alone forced into data sites.** mdtest-easy's empty files (create,
  stat, unlink) and the directories the find walks became `set` sites whose open questions are
  training's ("does the application revisit a sample within one pass?"), three of the seven
  questions asked (K3 missed). A template with no data moved needs its own kind or none. ~~Open:
  the design.~~ **Fixed 2026-12-17:** a template that moves no data, opened twice or more or of
  two items or more, is a `metadata` site: its items, its life judged as each lane's order of
  stages (`open > stat > unlink`), the stages over all lanes shown as phases (`open then stat
  then unlink`), the items each lane made shown, the items' lifetimes, one fact (items at
  scale), and no question (`digest::tests::a_template_that_moves_no_data_is_a_metadata_site`,
  red first). mdtest-easy's files: 4,000 items, `open > stat > unlink`, 1,000 a rank, all
  removed, lifetime p50 4.29 s; the tree directories `mkdir > open > fstat > readdir > rmdir;
  mkdir > rmdir`; the root `open > fstat; stat > open > fstat > readdir`; the open questions 11
  to 7, the sample set's gone from them. Found while building: the life judged over all lanes,
  `then` against `with`, differed between runs (the root's ranks interleave by timing), and
  each lane's with `then` and `with` differed too (a lane that walked one directory of the
  find against one that walked several), so the judged life is each lane's order and the
  overlap is shown. Every pair of the captures compares `structure: same` (strace and eBPF,
  both stonewall pairs, a full run against a stonewalled one). No golden moved.
- **G22, analysis: no relation between ranks.** That a rank's mdtest-easy items are made in
  the next rank's tree and read and removed by others (F7), or which rank reads which IOR file
  back (F6), are relations between a lane and a field's value; the digest reports fields and
  lanes apart (R2, R3 not shown). Proposed a stated limit for now: the abstract author reads it
  from the source, as A3 did.
- **G23, analysis: a capture set is not read as one capture.** `CAPTURE.md`'s way for a program
  with its own launcher, a capture a rank inside `mpirun` sharing a `--capture-id`, works
  (four captures and `capture-set.json` on one host, 2026-12-16; `--source` must be named and
  the roots exist before), but `aeiou-trace metrics`, `digest`, and `compare` each read one
  trace, so its captures are not one workload's. Stage A captured around `mpirun` instead and
  named the ranks' pids by hand (`--instance-root`). ~~Open: the design.~~ **Fixed 2026-12-17:**
  a capture set's directory (rank 0's, with `capture-set.json`) is read as one capture by
  `metrics`, `digest`, and `export` (`capset.rs`): the nodes' traces merged on rank 0's clock
  by the offsets the set holds, rank 0's own fixed at 0 (its offset from itself is noise), each
  node's lines in their order, its pids numbered `rank × 10,000,000 + pid`, a clone's result
  among them, each node's first process an instance, the set and its offsets and bounds in the
  documents (`trace_tool::a_capture_set_is_read_as_one_capture`, `capset::tests`, red first).
  The set of 2026-12-16 (four captures inside `mpirun`): four instances, 16 met, 0 missed, 9
  judged, and `structure: same` against b3, the strace around `mpirun` whose pids were named
  by hand. **Found while building, fixed:** a process first seen with no clone of its own was
  given to the one clone still unfinished, which in a set could be another node's
  (`strace::tests::a_process_is_adopted_only_by_a_clone_of_its_own_node`, red first); and a
  node's first process was noted `threads_without_clone`. No golden moved.

~~Still to run: a second capture of a different stonewall and load (D1, D2), an eBPF capture of
the same run as the strace one's cross-check, and the application records (addition 6).~~

**The second round (2026-12-17), on the host's clock fixed.** The same run captured twice, by
strace and by eBPF (`--accept fault-around`: IO500's POSIX backends map no file), neither
capture recording a step, the rate −39 ppm. The key corrected where it was wrong (O2 and O3
above; each item says so in its `corrected`, `builder/tests/test_kits.py`
`test_the_committed_keys_offset_items_are_in_the_digests_words`, red first): last night's digest
and both of today's then score 16 met, 0 missed, 9 judged. Judged from the documents: L1 met
(four lanes, one a rank; `mpirun` and its daemons nothing on the data directory) and **L2 met
in both** (every lane's data phases in IO500's thirteen in order, the find's few stats between
mdtest-hard-write and ior-easy-read), so G18's fix holds; R1 missed (G19), K2 missed (G20),
K3 missed (G21), R2 and R3 not shown (G22), all as before; D1 and D2 wait for the capture of
another stonewall. The eBPF digest has the strace one's templates, sites, and phases, and
`aeiou-trace compare` of the two finds three differences, each explained:

- the data directory's `peak lanes`, 3 under strace and 1 under eBPF: how many ranks walked it
  at once in the find, a matter of timing (D2's kind);
- ior-easy's read `size`, `drawn` under strace and `constant` under eBPF: **D1 seen across two
  captures.** Under eBPF every rank's rnd4K read its 8,192 blocks (32,768 reads of 4 KiB, as K2
  says); under strace, ten times slower, the 1 s stonewall stopped them at 24,504 (2026-12-16)
  and 25,660 (today), unequal over the ranks, so the site's bytes an open differ. A count set by
  the clock, which one trace cannot tell from the workload's, and the digest says nothing;
- mdtest-easy items' `order`, `permuted` under strace and `other` under eBPF: G24.

Two gaps found:

- **G24, analysis: a set's order judged on its lanes merged.** `order_of` (`digest.rs`) takes a
  pass's touches in the trace's order over every lane, so four ranks each creating its own items
  in sequence read as one interleaving, whose verdict follows the ranks' timing: `permuted`
  under strace (wrong, and what it would make an author write is a shuffle), `other` under
  eBPF. A lane's own order is what the application chose; the merge is the run's. ~~Open: the
  design (order a lane, and the lanes' share of the set apart).~~ **Fixed 2026-12-17:** a set's
  order is each lane's over the lane's own passes, sorted naturally (a number in a name as the
  number: mdtest's `file.mdtest.1.10` after `.9`, which as text it is not, so even one lane read
  as no scan), with the `step` a lane takes (1, or more where lanes split one scan); the merged
  order shown beside it; and the set's `shares` among its lanes (`digest::tests::
  a_sets_order_is_each_lanes_own_and_its_shares_are_said`, `paths_sort_by_their_fields`, red
  first). mdtest-easy's and mdtest-hard's items: `sequential`, step 1, `disjoint`, in all four
  captures (strace, eBPF, both stonewalls), the merged order `permuted` or `other` as the run
  went. Four golden digests moved, one verdict (`digest_corpus.rs` names them).
- **G25, analysis: an eBPF capture's digest says it is strace's.** The eBPF source writes its
  trace in strace's text, and the digest takes its source from the trace's header, `strace`
  when none (`digest.rs`, the metrics' header), not from the `capture.json` beside it; both
  documents say `source: strace`. The digest is meant to be published in place of the trace,
  so its provenance must be the capture's. ~~Open: small, to fix with the next digest change.~~
  **Fixed 2026-12-17:** a trace whose `capture.json` beside it names it (file and sha256) takes
  the record's source, the digest's and its metrics', `metrics`' too, and the digest's notes
  add `capture` (the source and the checks waived); `compare` describes it as an `ebpf capture`
  (`trace_tool::a_captures_trace_is_its_sources_and_carries_its_waivers`, red first); this
  run's eBPF capture digests as `ebpf`, `fault-around` waived.

*Also seen:* `aeiou-trace compare … | head` exits 101, ~~the standard output closed under it
making `println!` panic~~ standard error closed under its closing line (`2>&1 | head`) making
`eprintln!` panic; a tool of the suite should end quietly on a closed pipe. ~~Minor, open.~~
**Fixed 2026-12-17:** every message of the runner and of `aeiou-trace` goes through
`eprintln_or_drop!` (`lib.rs`), so a tool keeps its own status (`compare_tool::
a_closed_standard_error_keeps_the_tools_own_status`, `usage::a_reader_that_goes_away_is_a_quiet_141`,
red first), and `usage::no_message_goes_through_a_macro_that_panics_on_a_closed_pipe` holds
the crate to it. *Also seen, open:* a capture directory read after its root is gone
(`--root datafiles`, IO500 removing it) takes the bare name for a bucket and looks for
`requests.jsonl`; `./datafiles` works. Small: a root not there is a directory's when the
capture's record says so.

~~Still to run: the capture of another stonewall and load (D1, D2), and the application records
(addition 6).~~

**The third round (2026-12-17): two stonewalls, for D1 and D2.** `kit/toy.ini` stonewalls
nothing under eBPF (every write ends before its 1 s at toy.ini's sizes, so its counts are the
file's), so the same run with larger caps, captured by eBPF a stonewall of 1 s and of 2 s, one
after the other: first ior-easy's `blockSize` 1g, ior-hard's `segmentCount` 20000, both mdtests'
`n` 20000 (ior-easy and both mdtests reached their caps before the stonewall, only ior-hard was
stopped by it: 2,148 MiB against 3,461 MiB); then ior-easy back to 32m and both `n` 200000. The
second pair's counts, every rank's equal (the stonewall's wear-out) and set by the clock:

| | 1 s | 2 s |
|---|---|---|
| mdtest-easy items a rank | 74,851 | 121,480 |
| mdtest-hard items a rank | 25,803 | 52,946 |
| ior-hard segments a rank | 12,712 | 20,000 (its cap) |

~~ior-easy could not be stonewalled here: this host writes it into the page cache at about 6.7
GiB/s, so a stonewall of 1 s needs a cap over 7 GiB, more than the disk had free.~~ With space
made (the same day), a third pair with ior-easy's `blockSize` 4g stonewalled it too: 809
transfers of 2 MiB a rank at 1 s and 586 at 2 s, *fewer at the longer stonewall* (the page
cache's writeback throttling the second run), every rank's equal (a lane's 1,618 against 1,172
MiB); and the read beside it: ior-rnd4K-easy-read, stonewalled at 1 s after 342,805 reads of 4
KiB a rank (1,339 of the file's 1,618 MiB), read all 1,172 MiB at 2 s, so its site's `size` is
`drawn` in one and `constant` in the other, `compare`'s only difference of structure there. A
count set by the run, then, is neither the workload's nor even monotonic in the stonewall. The find's
share a rank (directories read, stats) differs between runs of one configuration: 3, 10 | 3, 28
| 3, 22 | 3, 13 under strace and 3, 12 | 1, 27 | 1, 24 | 7, 10 under eBPF; 10, 145 | 2, 730 |
0, 1,244 | 0, 1,786 and 10, 38 | 2, 1,022 | 0, 1,669 | 0, 1,176 for the first pair (the same
items). Scored, each digest 14 met, 2 missed, 9 judged: T3 and T4 miss on the item counts only
(the key's are toy.ini's 1,000 a rank), every other item as in the second round. Judged:

- **D1 missed.** The digest of one trace cannot tell a count set by the clock from the
  workload's (the key says so), and asks the owner for each as a fact ("How many files of this
  kind…"); `compare` of the two, the place it could, finds the structure the same but for
  `peak lanes`, its structure holding no count and its metrics all ratios, so the counts'
  doubling shows only in the reuse distance's quantiles (2.5 GiB against 4 GiB). G26.
- **D2 missed.** The find's shares are in the lanes, which `compare` shows and does not judge;
  what it does judge, `peak lanes`, is as much the run's timing (1 against 2 here, 3 against 1
  in the second round), and it counts as a difference of structure, so two captures of one
  workload exit 1 ("the structure differs"). G27.

Two gaps found:

- **G26, analysis: a count set by the run is not told from the workload's.** Two captures of
  one workload under different stonewalls (or loads) differ in their templates' paths, opens,
  and bytes, and nothing reports it as such: the digest cannot alone, and `compare` does not
  hold counts. Open: the design (`compare` reporting each template's counts and calling a count
  that differs while the structure holds set by the run, never a fact to fit). **Fixed
  2026-12-17:** `compare` shows each pair's paths, opens, bytes written and read, and units a
  lane; one that differs is `set by the run` (a parameter, not a fact to fit), and the
  structure's last line counts them, never as differences (`compare_tool::
  what_the_run_sets_is_shown_and_never_a_difference`, red first). The two stonewalls now
  compare `structure: same; set by the run: 10, split by the run: 7`: D1 reported. *Not
  caught:* a verdict a stonewall moves. ior-easy's read site's `size` is `drawn` under strace
  (each rank's rnd4K stopped at its own count) and `constant` under eBPF (none stopped), a
  difference of structure that is the run's; G20's own site for rnd4K will hold it, and a
  stonewall cut short still makes it `drawn`. ~~Open.~~ Gone with G20 (2026-12-17).
- **G27, analysis: what differs by timing judged as structure, and lanes' shares not judged.**
  `peak lanes` and a set's merged order (G24) follow the run's timing, yet decide `compare`'s
  verdict; the lanes' shares of a template (the find's directories, by pfind's work stealing),
  which do, are not judged. ~~Open: the design.~~ **Fixed 2026-12-17:** `peak lanes` is shown,
  noted as the run's timing; a set's merged order is never the verdict (G24); a template's
  units a lane, one total split otherwise, are `split by the run`, and a set's `shares` is not
  judged where one side has one lane. The find's shares between runs now read so (D2
  reported: seven splits between the stonewalls, three between strace and eBPF).
- **G28, runner: its own calls on the data root, a lane of their own** (addition 4). The
  runner's main thread stats and lists the root (its empty check) and fsyncs it after the
  namespace manifest; `compare` set aside the manifest's names but not these, so a capture of
  `aeiou run` had a fifth lane and the root's life, ops, and motifs differed from IO500's.
  **Fixed 2026-12-17** (the user's choice of where: the digest, from the capture record, with a
  thread's name as a later addition if a lane is ever set aside wrongly): in a capture whose
  record says the command was `aeiou run`, a lane whose every call is on the root or a
  `.aeiou` name (since 2026-12-30, RC5, one with any call on a `.aeiou` name, whatever else it
  calls) is set aside before the analysis, said in the note `runner_lanes`
  (`trace_tool::the_runners_own_lane_is_set_aside_in_a_capture_of_aeiou_run`, red first).
- **G29, runner: a handle the abstract never closes, closed at the actor's end** (addition 4).
  pfind opens its start directory and never closes it, which the suite's find states; every
  backend closed it when the actor ended, a `close` IO500 never makes. **Fixed 2026-12-17:** a
  file the abstract left open, held by its actor alone, is left to the process's exit; an
  object's handle never is (V18) (`run::a_handle_the_abstract_never_closes_is_left_to_the_process_exit`,
  every POSIX backend, red first).
- **G30, contract: which rank walks a directory** (addition 4; D2). Under pfind's work
  stealing a rank may make a tree directory and remove it without walking it; the fixed
  partition (D2) gives every rank the directories it made, so mdtest-easy's tree has one life
  (`mkdir > open > fstat > readdir > rmdir`) where IO500's has two. **A stated limit,** D2's
  consequence; no fixed partition gives the mix work stealing does.
- **G31, kit: the aeiou arm's result directory in the data directory** (addition 4).
  `contest.py` ran `suite` with its `io500_results` namespace under `--root`, so the timestamp
  file and a manifest were written in the data directory, which IO500 keeps apart (its
  `resultdir`); the abstract has offered `--endpoint io500_results=DIR` since A5. **Fixed
  2026-12-17:** the arm places it at `DATADIR.results`, beside the data directory, and removes
  it after (`test_contest_launches_every_host_without_a_prompt`, red first;
  `QUICKSTART.md`).
- **G32, contract: two handles on one path.** pfind reads the start directory through a second
  handle (`opendir`, `getdents64`, `closedir`) beside the one every rank opened and keeps; the
  contract keys a handle by its path, so the suite's find reads the start through the kept
  one (`lib/io500.py` `Walk`, which says so). The runner's close at the end (G29) hid it; with
  it gone, rank 0's root shows `open fstat readdir` where IO500's shows `open fstat` and
  `open fstat readdir close`: an open, an `fstat`, and a close fewer. **A stated limit**
  (the user, 2026-12-17: "one extra or missing operation out of the millions of operations
  executed is not a big deal"): the delta is three calls a find phase on rank 0, IO500's
  `open`, `fstat`, and `close` of the start's second handle, documented here and in the
  suite's `Walk`; handles told apart in the contract are not built for it.
- **G33, runner: a find's test of a name costs the runner ~5.6 µs** (addition 3). pfind matches
  `-name` by `regexec` on each name of a directory (`pfind-options.c` 75–99 rewrites the glob to an
  unanchored regex, `pfind.c` 672); the contract has no string operation, so `name_contains`
  (G12) built the test from the name's integer fields' decimal digits, an `or` of a term a digit
  position, 225 to 931 nodes, evaluated by the VM on every name a rank owns. On the local disk
  (8 ranks, 4.9 M names) aeiou's find ran at 0.15 of the unverified IO500's rate and find-hard at
  0.41, the runner bound by its own CPU (27 s of it for 1.4 s of I/O): the storage saw stats at a
  fraction of pfind's rate. **Decided 2026-12-17, ~~building~~ built the same day:** contract 0.43's `name_matches`, a
  glob tested on the object's name by the runner (V51), and, from the survey of every committed
  abstract's expressions the same day, its `table` (V52), the ranged and exact lookups the KV
  generator unrolled into chains (`DESIGN_REVIEW.md` §3.100, "String operations and the
  contract's complex operations"). The name tests of `find`, `find_hard`, `suite`, and
  `suite_extended` are one node each, no plan moved; the rates are run again with it.

~~Still to run: the application records (addition 6).~~

**The application records (addition 6), 2026-12-17** (`DESIGN_REVIEW.md` §3.100, "The
application records"). Five records in `applications/`: `io500` (26.4, IO500's
`io500-sc26_v4`), `ior`, `mdtest`, and `md-workbench` (4.1, IOR's `4.1.0+dev` at IO500's
pin), and `pfind` (2026.6.11, its commit's date; it has no releases). A new kind `program`,
and `version_form`, said with the version question. An IO500 trace is offered as IO500 (its
signatures explain more templates than mdtest's, which match too); IOR's and mdtest's own runs
as themselves; pfind and md-workbench, with no path to tell them by, from the list
(`applications::identification_by_path_signatures`,
`the_io500_record_answers_what_its_trace_leaves_open`,
`an_io500_trace_is_identified_and_its_version_asked_in_its_form`, red first). The capture
set's digest with `--application io500@26.4`: open questions 7 to 2 (both `memory`, the
submitter's sizing), 5 assertions, 1 the trace had decided (mdtest-hard's order), none
refused; score 16 met, 0 missed, 9 judged, unchanged (no key item is about identification).
**Found while building, fixed:** since G20 a phase may hold a set and a `within` site, and the
digest found an answer's site by template and phase alone, so the record's `dependency` for
the rnd4K reads was refused as "the trace decided : null"
(`digest::tests::an_answer_reaches_the_site_of_its_question_when_a_phase_holds_two`, red
first); the interview showed the wrong site for such a question; and `compare` took a phase's
first site, so the rnd4K reads were never compared
(`compare_tool::a_phase_of_two_sites_is_compared_site_by_site`, red first). Every pair of the
captures still compares `structure: same`, now with the `within` rows.

**`aeiou run` captured and compared (addition 4), 2026-12-17.** `suite` at the counts of the
eBPF capture of 2026-12-17 (`io500_counts.py`: 16 transfers, 1,000 segments, 1,000 items each,
8,192 random reads), four ranks as threads, captured around `aeiou run` by eBPF and by strace
exactly as IO500 was, digested blind, and compared with IO500's capture of the same source.
Every data site is IO500's, kind, verdicts, sizes, writers, and lives, the `within` rows among
them. Found: G28 to G32. After G28, G29, and the results placed apart (G31): the digest of
`aeiou run` scores 16 met, 0 missed, 9 judged, as IO500's does, and compares with three
differences, G30's (mdtest-easy's tree) and G32's (the root's open, `fstat`, and close), both
stated limits, the same by eBPF and by strace.

**The rates on the same storage (addition 3), begun 2026-12-17.** `kit/contest.py` on this
laptop's ext4 disk (WSL2), 8 ranks, IO500's stonewall at 10 s, three rounds in rotated orders,
extended mode; IO500 sized its counts (16 GiB of ior-easy and 7.5 GiB of ior-hard at most,
272,388 mdtest-easy and 90,780 mdtest-hard items a rank), the other two arms ran them. No
caches dropped (no root): what the reads show is the clients' own cost, which is the question.
aeiou's median against the unverified IO500's, the arm doing aeiou's work: the data phases 0.85
to 1.13, within the rounds' spread; mdtest-hard-read 0.96; the other metadata phases 0.77 to
0.94 (open: parameter folding, brief item 94, to be measured against them); find 0.15 and
find-hard 0.41 (G33); find-easy 2.4, pfind's own cost (its work stealing and its `regexec` of
every name, where the suite issues no test a name for a find that states nothing). The formula
28.6 against 32.1. Report: `~/MLPerfStorage/stage-b-2026-12-17/rates/`. ~~Still to run: NFS, on a
loopback export of a directory on this disk, then again after G33.~~

After G33 (contract 0.43, 2845db6), the same disk and settings, 2026-12-17 night (IO500 sized
462,682 mdtest-easy and 85,472 mdtest-hard items a rank): find 0.82 (was 0.15), find-hard 1.66
(was 0.41), find-easy 1.90; the formula 31.99 against 32.04 (was 28.6 against 32.1). The data
phases 0.96 to 1.04; the metadata phases 0.77 (mdworkbench-bench) to 0.96 (mdtest-hard-delete),
mdtest-easy-write 0.84, the stats 0.85 and 0.86. ~~find-hard above 1 is open: the suite's
find-hard against pfind's on the same tree, which calls each issues a name, is the next look.~~
find-hard above 1 is pfind's work stealing, a message a stolen name (F24, 2026-12-18): the same
calls, the suite bound by one rank's read of the directory.
Report: `rates/disk-g33/`.

NFS, the same settings on a loopback NFS 4.2 export (`sync`) of a directory on this disk: a
create waits for the disk, about 1,000 a second, so the 10 s stonewall left 1,354 mdtest-easy and
714 mdtest-hard items a rank and the finds' trees too small to judge (their rates are their
start). The data phases 0.94 to 1.07, mdworkbench 0.98 to 1.12, mdtest-easy write and stat 0.96
and 1.06, mdtest-hard-stat 0.85, mdtest-hard-read 0.76 and mdtest-hard-delete 0.31, both with
spreads wider than the gap at a few hundred files a rank. The verified IO500's reads reached
23 to 25 GiB/s in some rounds, its page cache's. Report: `rates/nfs/`. To judge the finds and
the hard phases on NFS: a stonewall of about 300 s. A contest's `-o` must be apart from its data
directory (aeiou's check of its results, `runner/REFERENCE.md` §12): on the same file system
aeiou refuses after the IO500 arms have run; ~~`contest.py` could refuse before them~~
`contest.py` refuses before them since 2026-12-18 (its preflight makes the same link probe).

NFS again with a 300 s stonewall, 2026-12-18 (`rates/nfs300/`; 4.1 h, about 1,650 s an arm;
IO500 sized 37,343 mdtest-easy and 6,598 mdtest-hard items a rank). aeiou's median against the
unverified IO500's: the formula 3.69 against 3.50 (1.05). The metadata phases 0.89 to 1.04:
mdtest-easy-write, mdtest-hard-write, mdworkbench-create and -bench, mdtest-easy-stat, and
find 1.00; mdtest-hard-stat and -read 0.95, mdtest-easy-delete 0.98, mdtest-hard-delete 1.04,
mdworkbench-delete 0.89. The data phases: ior-easy-write 0.87 and ior-hard-write 1.10 (the arms'
spreads overlap), ior-easy-read 1.04, ior-hard-read 0.60, bimodal in both arms (aeiou 0.547 to
0.867 GiB/s, the unverified IO500 0.514 to 0.911), its median on aeiou's low mode in two rounds
of three (F25: one `open` stalled about 5 s by the client's delegation returns, in every arm;
without it the phase is at parity). find-hard 2.06 and find-easy 3.13, pfind's stealing (F24) at about 52,000 names a
directory. mdworkbench-bench, 0.77 on the disk, is 1.00 here: where storage is the bound the
runner keeps up, so the disk's metadata gap is the runner's CPU a call (brief item 94).

The disk again after brief item 94 (2bf0df0: the fold and the two fixes; md-workbench's bench
13 % less user CPU alone), 2026-12-18 night, the settings of `rates/disk-g33/`
(`rates/disk-94/`). aeiou's median against the unverified IO500's, then before: mdworkbench-bench
0.82 (0.77), its rate 409.5 kIOPS against 389, the rounds' ranges [398.6, 420.4] and [373.6,
401.5] barely overlapping; mdworkbench-create 0.99 (0.89) and -delete 0.95 (0.93);
mdtest-easy-write 0.94 (0.84), -stat 0.88 (0.85), -delete 0.91 (0.90); mdtest-hard-write 1.00
(1.03), -stat 0.94 (0.86), -read 0.96, -delete 1.02 (0.96); the formula 33.47 against 32.82
(1.02). The client CPU of aeiou's arm 1,611 s against 1,648 (the unverified IO500's 1,430 and
1,454). The IO500 arms moved as much between the two nights (mdtest-easy-write 404 to 372 kIOPS),
so a phase's ratio within about 0.05 of before is the rounds' noise; what holds is the bench's
rate, up 5 %, and the gap left there, 0.82, the interpreter's walk to each op (`ARCHITECTURE.md`
§10a, brief item 95). One round of aeiou's mdtest-hard-read ran from the page cache (373 kIOPS
in 1.6 s against 43 and 44 in 14 s, the same 2,438,849 ops): no arm drops caches, so which files
an earlier phase's writes left resident varies by round; the median is the other two rounds'.
