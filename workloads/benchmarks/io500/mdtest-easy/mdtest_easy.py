"""IO500's mdtest-easy (brief item 88, stage A3): empty files, a directory tree per rank, created,
stated, and removed by mdtest e4e4578 under IOR's POSIX backend as IO500 at 81c4196 runs it
(`IO500_REGISTER.md` F5, F7, F8, F9, F10, F14, F15).

IO500 restricted to mdtest-easy-write, mdtest-easy-stat, and mdtest-easy-delete (`-n ITEMS -u -L -F
-N 1`): rank 0 makes the data directory's `ior-easy` and `ior-hard` directories (IO500's setup
makes both whatever runs) and mdtest's `mdtest-easy` and `test-dir.0-0`; rank r makes its tree,
`mdtest_tree.r.0`, and after a barrier creates its items, `file.mdtest.r.i`, empty
(`open(O_RDWR|O_CREAT)` and `close`), in the tree of rank r + 1, then syncs (`-Y`); in the stat
phase it stats rank r + 1's items in the tree of r + 2; in the delete phase it removes rank r + 3's
items in its own tree, r + 4 = r with N = 1 under mdtest's rule for any ranks (F7), and its tree;
then IO500's cleanup. Each phase is mdtest's timer: a barrier, the items, (the sync,) a barrier.
The count of items is a parameter (D1): IO500 takes it from its clock, every rank creating the
largest count any reached.

Rank 0's `access(F_OK)` of each base directory before its `mkdir`, of `mdtest-easy` before each
later phase, and of `test-dir.0-0` before its `rmdir` (contract 0.42, G10). Not here: rank 0's
`statfs` once a phase (G10); mdtest's `sync` is `system("sync")`, a shell and `sync(1)` forked by every
rank (F9), here the `sync` hook, `sync(2)` in the instance (contract 0.41); mdtest's second of
sleep before every test (F14, G9); and the removal of the data directory itself at IO500's end.
"""
from aeiou import Workload
from io500 import cleanup, ior_easy_files, mdtest_easy, mdtest_easy_namespaces, setup, top_dirs

w = Workload("mdtest_easy", doc="IO500's mdtest-easy: empty files in a tree per rank, created and synced, stated, and "
                                 "removed by the neighbouring ranks, as IO500 runs mdtest.")
P = w.P
w.param("items", kind=int, unit="count",
        doc="items a rank creates, and so stats and removes: IO500's count after stonewalling, the same on every "
            "rank (D1)")
w.param("stride", 1, unit="count", doc="mdtest's -N: the neighbour, in ranks, whose items a later phase takes")

SEED = 0x10500d
top = top_dirs(w, SEED)
tree, item = mdtest_easy_namespaces(w, SEED)
easy = ior_easy_files(w, SEED)               # ior-easy's files, which IO500's cleanup removes whatever ran

with w.actor("rank", count=P.replicas) as r:     # an IO500 rank an instance (D5)
    setup(r, top)
    mdtest_easy(r, top, tree, item, items=P.items, stride=P.stride, ranks=P.replicas)
    cleanup(r, top, easy=easy, ran_mdtest_easy=True)

if __name__ == "__main__":
    w.write()
