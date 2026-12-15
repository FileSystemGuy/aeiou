"""IO500's mdtest-hard (brief item 88, stage A3): 3,901-byte files in one directory every rank shares,
created and written, stated, read, and removed by mdtest e4e4578 under IOR's POSIX backend as IO500
at 81c4196 runs it (`IO500_REGISTER.md` F3, F5, F7, F8, F9, F10, F13, F14, F15, F16).

IO500 restricted to mdtest-hard-write, -stat, -read, and -delete (`-n ITEMS -t -w 3901 -e 3901 -F
-P -N 1`, no `-u`): rank 0 makes the data directory's `ior-easy` and `ior-hard` directories (IO500's
setup makes both whatever runs) and mdtest's `mdtest-hard`, `test-dir.0-0`, and the one tree
`mdtest_tree.0`; rank r creates its items, `file.mdtest.r.i`, each `open(O_RDWR|O_CREAT)`, `lseek`
to 0 and a 3,901-byte `write` of IOR's timestamp words (F13), `close`, then syncs (`-Y`); stats
rank r + 1's items, reads rank r + 2's (`open(O_RDONLY)`, `lseek`, `read` 3,901, `close`), removes
rank r + 3's (F7); rank 0 removes the tree; then IO500's cleanup. Each phase is mdtest's timer: a
barrier, the items, (the sync,) a barrier. The count of items is a parameter (D1).

Rank 0's `access(F_OK)` of each base directory before its `mkdir`, of `mdtest-hard` before each
later phase, and of `test-dir.0-0` before its `rmdir` (contract 0.42, G10). Not here: rank 0's
`statfs` once a phase (G10); mdtest's `sync` is `system("sync")`, a shell and `sync(1)` forked by every
rank (F9), here the `sync` hook, `sync(2)` in the instance (contract 0.41); mdtest's verification
of every word read (`-X`, F4; the third arm, G5); mdtest's second of sleep before every test
(F14, G9); and the removal of the data directory itself at IO500's end.
"""
from aeiou import Workload
from io500 import (cleanup, ior_easy_files, mdtest_hard_delete, mdtest_hard_items, mdtest_hard_read, mdtest_hard_stat,
                   mdtest_hard_write, setup, timestamp_words, top_dirs)

w = Workload("mdtest_hard", doc="IO500's mdtest-hard: 3,901-byte files in one shared directory, created and written, "
                                 "synced, stated, read, and removed by the neighbouring ranks, as IO500 runs mdtest.")
P = w.P
w.param("items", kind=int, unit="count",
        doc="items a rank creates, and so stats, reads, and removes: IO500's count after stonewalling, the same on "
            "every rank (D1)")
w.param("item_bytes", 3901, unit="bytes", doc="mdtest's -w and -e: every item's size, fixed by IO500")
w.param("stride", 1, unit="count", doc="mdtest's -N: the neighbour, in ranks, whose items a later phase takes")
w.param("signature", 4711, unit="count",
        doc="mdtest's timestamp signature (-G): IO500 hashes the phase's name with the run's start time, so it "
            "changes every run; its words are rank << 32 | signature + i")

SEED = 0x10500f
top = top_dirs(w, SEED)
item = mdtest_hard_items(w, SEED, P.item_bytes, timestamp_words(P.signature))
easy = ior_easy_files(w, SEED)               # ior-easy's files, which IO500's cleanup removes whatever ran

with w.actor("rank", count=P.replicas) as r:     # an IO500 rank an instance (D5)
    setup(r, top)
    mdtest_hard_write(r, top, item, items=P.items, size=P.item_bytes)
    mdtest_hard_stat(r, top, item, items=P.items, stride=P.stride, ranks=P.replicas)
    mdtest_hard_read(r, top, item, items=P.items, size=P.item_bytes, stride=P.stride, ranks=P.replicas)
    mdtest_hard_delete(r, top, item, items=P.items, stride=P.stride, ranks=P.replicas)
    cleanup(r, top, easy=easy, ran_mdtest_hard=True)

if __name__ == "__main__":
    w.write()
