"""IO500's find phases (brief item 88, stage A5): pfind walking the tree IO500's write phases
leave, a name matching when it holds `01`, as IO500 at 81c4196 runs pfind 2742734
(`IO500_REGISTER.md` F17 to F19). Three abstracts, each with the writes that make its tree first,
then its find, then the deletes that clear it, as IO500 runs them in its order:

- `find_easy`: mdtest-easy-write, `find-easy` (`DATA/mdtest-easy/ -name "*01*"`), mdtest-easy-delete;
- `find_hard`: mdtest-hard-write, `find-hard` (`DATA/mdtest-hard/ -newer RESULTS/timestampfile
  -size 3901c -name "*01*"`), mdtest-hard-delete;
- `find`: ior-easy-write, mdtest-easy-write, ior-hard-write, mdtest-hard-write, `find` (`DATA
  -newer ... -size 3901c -name "*01*"`, the standard mode's), mdtest-easy-delete,
  mdtest-hard-delete.

pfind's distribution is work stealing (F18), timing's; here the fixed partition G14 decided
(2026-12-14): directory k of the plan's order read by rank k mod ranks, a directory's matching
names spread over every rank. pfind's `faccessat2(F_OK)` of a start ending in `/` (find-easy's and
find-hard's), every rank's, and IOR's and mdtest's `access` in the phases before and after (contract
0.42, G10). Not here: pfind's `readlink` of each component of the start (its `realpath`), its
second open of the start to read it, the timestamp file (the result directory), rank 0's `statfs`
(G10).
"""
from aeiou import MiB, Workload, gpu_id
from io500 import (cleanup, find_phase, ior_easy_files, ior_hard_file, ior_phase, mdtest_easy_delete,
                   mdtest_easy_namespaces, mdtest_easy_write, mdtest_hard_delete, mdtest_hard_items, mdtest_hard_write,
                   setup, timestamp_words, top_dirs)

SEED = 0x105001


def params(w, *, ior=False, easy=False, hard=False):
    P = w.P
    if ior:
        w.param("transfers", kind=int, unit="count",
                doc="ior-easy's transfers a rank: IO500's count after stonewalling (D1)")
        w.param("xfer", 2 * MiB, unit="bytes", doc="ior-easy's transfer size, IO500's transferSize (default 2m)")
        w.param("segments", kind=int, unit="count",
                doc="ior-hard's segments a rank: IO500's count after stonewalling (D1)")
        w.param("hard_xfer", 47008, unit="bytes", doc="ior-hard's transfer and block size, fixed by IO500")
    if easy:
        w.param("easy_items", kind=int, unit="count",
                doc="mdtest-easy's items a rank: IO500's count after stonewalling (D1)")
    if hard:
        w.param("hard_items", kind=int, unit="count",
                doc="mdtest-hard's items a rank: IO500's count after stonewalling (D1)")
        w.param("item_bytes", 3901, unit="bytes", doc="mdtest-hard's -w and -e, fixed by IO500")
    if easy or hard:
        w.param("stride", 1, unit="count", doc="mdtest's -N: the neighbour, in ranks, whose items a later phase takes")
    if ior or hard:
        w.param("signature", 4711, unit="count",
                doc="the timestamp signature (-G) of the phases that write bytes, one for all here: IO500 hashes "
                    "each phase's name with the run's start time; its words are rank << 32 | signature + i")
    return P


def easy_tree(walk, dirs, trees, items, p):
    """mdtest-easy's tree: the base's test directory, a tree a rank holding rank t − N's items."""
    walk.dir(dirs.object(name="mdtest-easy/test-dir.0-0"))
    walk.dirs("ftree", p.replicas, lambda t: trees.object(base="mdtest-easy", t=t),
              names=("fe", p.easy_items, lambda t, i: (items, {"base": "mdtest-easy", "t": t,
                                                               "owner": (t + p.replicas * p.stride - p.stride) % p.replicas,
                                                               "i": i})))


def hard_tree(walk, dirs, items, p):
    """mdtest-hard's tree: the base's test directory and its one tree, every rank's items."""
    walk.dir(dirs.object(name="mdtest-hard/test-dir.0-0"))
    walk.dir(dirs.object(name="mdtest-hard/test-dir.0-0/mdtest_tree.0"),
             names=("fh", p.replicas * p.hard_items,
                    lambda i: (items, {"base": "mdtest-hard", "owner": i // p.hard_items, "i": i % p.hard_items})))


def find_easy():
    w = Workload("find_easy", doc="IO500's find-easy: pfind over mdtest-easy's trees, names holding 01 counted with "
                                   "no call, after mdtest-easy-write and before its delete.")
    P = params(w, easy=True)
    top = top_dirs(w, SEED)
    tree, item = mdtest_easy_namespaces(w, SEED)
    easy = ior_easy_files(w, SEED)
    with w.actor("rank", count=P.replicas) as r:     # an IO500 rank an instance (D5)
        setup(r, top)
        mdtest_easy_write(r, top, tree, item, items=P.easy_items, stride=P.stride, ranks=P.replicas)
        start = top.object(name="mdtest-easy")
        find_phase(r, "find-easy", start, lambda wk: (wk.dir(start), easy_tree(wk, top, tree, item, P)),
                   ranks=P.replicas, stat_matches=False, slash=True)
        mdtest_easy_delete(r, top, tree, item, items=P.easy_items, stride=P.stride, ranks=P.replicas)
        cleanup(r, top, easy=easy, ran_mdtest_easy=True)


def find_hard():
    w = Workload("find_hard", doc="IO500's find-hard: pfind over mdtest-hard's one directory, every name holding 01 "
                                   "stated, after mdtest-hard-write and before its delete.")
    P = params(w, hard=True)
    top = top_dirs(w, SEED)
    hitem = mdtest_hard_items(w, SEED, P.item_bytes, timestamp_words(P.signature))
    easy = ior_easy_files(w, SEED)
    with w.actor("rank", count=P.replicas) as r:
        setup(r, top)
        mdtest_hard_write(r, top, hitem, items=P.hard_items, size=P.item_bytes)
        start = top.object(name="mdtest-hard")
        find_phase(r, "find-hard", start, lambda wk: (wk.dir(start), hard_tree(wk, top, hitem, P)),
                   ranks=P.replicas, stat_matches=True, slash=True)
        mdtest_hard_delete(r, top, hitem, items=P.hard_items, stride=P.stride, ranks=P.replicas)
        cleanup(r, top, easy=easy, ran_mdtest_hard=True)


def find_whole():
    w = Workload("find", doc="IO500's find: pfind over the whole data directory after the four write phases, every "
                              "name holding 01 stated, then mdtest's deletes.")
    P = params(w, ior=True, easy=True, hard=True)
    top = top_dirs(w, SEED)
    words = timestamp_words(P.signature)
    easyf = ior_easy_files(w, SEED, words)
    hardf = ior_hard_file(w, SEED, words)
    tree, item = mdtest_easy_namespaces(w, SEED)
    hitem = mdtest_hard_items(w, SEED, P.item_bytes, words)

    def whole(wk):
        wk.dir(wk.start)                                              # the data directory
        wk.dir(top.object(name="ior-easy"),
               names=("fi", P.replicas, lambda i: (easyf, {"dir": "ior-easy", "rank": i})))
        wk.dir(top.object(name="ior-hard"), names=("fj", 1, lambda i: (hardf, {"dir": "ior-hard"})))
        wk.dir(top.object(name="mdtest-easy"))
        easy_tree(wk, top, tree, item, P)
        wk.dir(top.object(name="mdtest-hard"))
        hard_tree(wk, top, hitem, P)

    with w.actor("rank", count=P.replicas) as r:
        mine = r.let("mine", easyf.object(dir="ior-easy", rank=gpu_id))
        hf = r.let("hf", hardf.object(dir="ior-hard"))
        setup(r, top)
        r.stat(mine, expect=["ENOENT"])               # IOR's check for an old file to remove (ior.c 1252)
        r.access(mine, expect=["ENOENT"])             # and its access(F_OK) after it (G10)
        ior_phase(r, "ior-easy-write", mine, "RDWR|CREAT", "write", count=P.transfers, xfer=P.xfer,
                  at=lambda j: j * P.xfer, index="j", tag="e")
        mdtest_easy_write(r, top, tree, item, items=P.easy_items, stride=P.stride, ranks=P.replicas, tag="me")
        with r.when(gpu_id == 0):
            r.stat(hf, expect=["ENOENT"])
            r.access(hf, expect=["ENOENT"])
        ior_phase(r, "ior-hard-write", hf, "RDWR|CREAT", "write", count=P.segments, xfer=P.hard_xfer,
                  at=lambda s: (s * P.replicas + gpu_id) * P.hard_xfer, index="s", tag="h")
        mdtest_hard_write(r, top, hitem, items=P.hard_items, size=P.item_bytes, tag="mh")
        find_phase(r, "find", top.object(name="."), whole, ranks=P.replicas, stat_matches=True)
        mdtest_easy_delete(r, top, tree, item, items=P.easy_items, stride=P.stride, ranks=P.replicas, tag="me")
        mdtest_hard_delete(r, top, hitem, items=P.hard_items, stride=P.stride, ranks=P.replicas, tag="mh")
        cleanup(r, top, easy_mine=mine, hard=hf, ran_mdtest_easy=True, ran_mdtest_hard=True)


find_easy()
find_hard()
find_whole()

if __name__ == "__main__":
    for wl in Workload._registry:
        wl.write()
