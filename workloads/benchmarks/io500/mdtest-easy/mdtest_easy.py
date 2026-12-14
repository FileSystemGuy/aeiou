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

Not here: rank 0's `access(F_OK)` before each `mkdir` and once a later phase, and its `statfs`
once a phase (G10); mdtest's `sync` is `system("sync")`, a shell and `sync(1)` forked by every
rank (F9), here the `sync` hook, `sync(2)` in the instance (contract 0.41); mdtest's second of
sleep before every test (F14, G9); and the removal of the data directory itself at IO500's end.
"""
from aeiou import Workload, clock, gpu_id

w = Workload("mdtest_easy", doc="IO500's mdtest-easy: empty files in a tree per rank, created and synced, stated, and "
                                 "removed by the neighbouring ranks, as IO500 runs mdtest.")
P = w.P
w.param("items", kind=int, unit="count",
        doc="items a rank creates, and so stats and removes: IO500's count after stonewalling, the same on every "
            "rank (D1)")
w.param("stride", 1, unit="count", doc="mdtest's -N: the neighbour, in ranks, whose items a later phase takes")

SEED = 0x10500d
top = w.namespace("io500_dirs", pattern="{name}", fields={"name": str}, size=0, seed=SEED)
tree = w.namespace("mdtest_easy_tree", pattern="{base}/test-dir.0-0/mdtest_tree.{t}.0", fields={"base": str, "t": int},
                   size=0, seed=SEED)
item = w.namespace("mdtest_easy_item", pattern="{base}/test-dir.0-0/mdtest_tree.{t}.0/file.mdtest.{owner}.{i}",
                   fields={"base": str, "t": int, "owner": int, "i": int}, size=0, seed=SEED)
easy = w.namespace("ior_easy_file", pattern="{dir}/ior_file_easy.{rank:08}", fields={"dir": str, "rank": int},
                   size=0, seed=SEED)            # ior-easy's files, which IO500's cleanup removes whatever ran


def nb(k):
    """The rank k strides past this one (mdtest.c 806-823)."""
    return (gpu_id + k * P.stride) % P.replicas


def timed(a, label):
    """mdtest's timer (F8): a barrier, then its start, recorded on rank 0's clock."""
    a.barrier("global")
    return a.let(f"{label}_t0", clock())


def done(a, label, t0, n):
    a.barrier("global")
    t1 = a.let(f"{label}_t1", clock())
    a.emit(f"{label}_start", t0, "min")
    a.emit(f"{label}_end", t1, "max")
    a.emit(f"{label}_items", n, "sum")


with w.actor("rank", count=P.replicas) as r:     # an IO500 rank an instance (D5)
    with r.phase("setup"), r.when(gpu_id == 0):
        for d in ("ior-easy", "ior-hard"):        # IO500's setup: u_create_datadir, each phase's directory
            r.stat(top.object(name="."))
            r.stat(top.object(name=d), expect=["ENOENT"])
            r.mkdir(top.object(name=d), mode=0o700)
    r.barrier("global")
    with r.phase("mdtest-easy-write"):
        with r.when(gpu_id == 0):                 # mdtest's base directories, rank 0's
            r.mkdir(top.object(name="mdtest-easy"), mode=0o775)
            r.mkdir(top.object(name="mdtest-easy/test-dir.0-0"), mode=0o775)
        r.barrier("global")
        r.mkdir(tree.object(base="mdtest-easy", t=gpu_id), mode=0o775)
        w0 = timed(r, "write")
        with r.loop("ci", P.items) as ci:
            f = r.let("f", item.object(base="mdtest-easy", t=nb(1), owner=gpu_id, i=ci))
            r.open(f, "RDWR|CREAT", mode=0o664)
            r.close(f)
        r.hook("sync")                            # -Y: every rank's sync (F9)
        done(r, "write", w0, P.items)
    with r.phase("mdtest-easy-stat"):
        s0 = timed(r, "stat")
        with r.loop("si", P.items) as si:
            r.stat(item.object(base="mdtest-easy", t=nb(2), owner=nb(1), i=si))
        done(r, "stat", s0, P.items)
    with r.phase("mdtest-easy-delete"):
        d0 = timed(r, "delete")
        with r.loop("di", P.items) as di:
            r.unlink(item.object(base="mdtest-easy", t=nb(4), owner=nb(3), i=di))
        done(r, "delete", d0, P.items)
        r.rmdir(tree.object(base="mdtest-easy", t=gpu_id))
        r.barrier("global")
        with r.when(gpu_id == 0):
            r.rmdir(top.object(name="mdtest-easy/test-dir.0-0"))
    with r.phase("cleanup"):                       # IO500's cleanup: each rank its ior-easy file, rank 0 the rest
        r.barrier("global")
        r.unlink(easy.object(dir="ior-easy", rank=gpu_id), expect=["ENOENT"])
        r.barrier("global")
        with r.when(gpu_id == 0):
            r.rmdir(top.object(name="ior-easy"))
            r.rmdir(top.object(name="mdtest-easy"))
            r.unlink(top.object(name="ior-hard/file"), expect=["ENOENT"])
            r.rmdir(top.object(name="ior-hard"))
            r.rmdir(top.object(name="mdtest-hard"), expect=["ENOENT"])

if __name__ == "__main__":
    w.write()
