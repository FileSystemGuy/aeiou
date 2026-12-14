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

Not here: rank 0's `access(F_OK)` before each `mkdir` and once a later phase, and its `statfs`
once a phase (G10); mdtest's `sync` is `system("sync")`, a shell and `sync(1)` forked by every
rank (F9), here the `sync` hook, `sync(2)` in the instance (contract 0.41); mdtest's verification
of every word read (`-X`, F4; the third arm, G5); mdtest's second of sleep before every test
(F14, G9); and the removal of the data directory itself at IO500's end.
"""
from aeiou import Workload, clock, gpu_id, word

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
top = w.namespace("io500_dirs", pattern="{name}", fields={"name": str}, size=0, seed=SEED)
item = w.namespace("mdtest_hard_item", pattern="{base}/test-dir.0-0/mdtest_tree.0/file.mdtest.{owner}.{i}",
                   fields={"base": str, "owner": int, "i": int}, size=P.item_bytes, seed=SEED,
                   content=gpu_id * 2**32 + P.signature + word())
easy = w.namespace("ior_easy_file", pattern="{dir}/ior_file_easy.{rank:08}", fields={"dir": str, "rank": int},
                   size=0, seed=SEED)            # ior-easy's files, which IO500's cleanup removes whatever ran


def nb(k):
    """The rank k strides past this one (mdtest.c 806-810)."""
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
    with r.phase("mdtest-hard-write"):
        with r.when(gpu_id == 0):                 # mdtest's directories, rank 0's: one tree for every rank
            r.mkdir(top.object(name="mdtest-hard"), mode=0o775)
            r.mkdir(top.object(name="mdtest-hard/test-dir.0-0"), mode=0o775)
            r.mkdir(top.object(name="mdtest-hard/test-dir.0-0/mdtest_tree.0"), mode=0o775)
        w0 = timed(r, "write")
        with r.loop("ci", P.items) as ci:
            f = r.let("f", item.object(base="mdtest-hard", owner=gpu_id, i=ci))
            r.open(f, "RDWR|CREAT", mode=0o664)
            r.lseek(f, 0, "SET")
            r.write(f, P.item_bytes)
            r.close(f)
        r.hook("sync")                            # -Y: every rank's sync (F9)
        done(r, "write", w0, P.items)
    with r.phase("mdtest-hard-stat"):
        s0 = timed(r, "stat")
        with r.loop("si", P.items) as si:
            r.stat(item.object(base="mdtest-hard", owner=nb(1), i=si))
        done(r, "stat", s0, P.items)
    with r.phase("mdtest-hard-read"):
        r0 = timed(r, "read")
        with r.loop("ri", P.items) as ri:
            g = r.let("g", item.object(base="mdtest-hard", owner=nb(2), i=ri))
            r.open(g, "RDONLY")
            r.lseek(g, 0, "SET")
            r.read(g, P.item_bytes)
            r.close(g)
        done(r, "read", r0, P.items)
    with r.phase("mdtest-hard-delete"):
        d0 = timed(r, "delete")
        with r.loop("di", P.items) as di:
            r.unlink(item.object(base="mdtest-hard", owner=nb(3), i=di))
        done(r, "delete", d0, P.items)
        with r.when(gpu_id == 0):
            r.rmdir(top.object(name="mdtest-hard/test-dir.0-0/mdtest_tree.0"))
            r.rmdir(top.object(name="mdtest-hard/test-dir.0-0"))
    with r.phase("cleanup"):                       # IO500's cleanup: each rank its ior-easy file, rank 0 the rest
        r.barrier("global")
        r.unlink(easy.object(dir="ior-easy", rank=gpu_id), expect=["ENOENT"])
        r.barrier("global")
        with r.when(gpu_id == 0):
            r.rmdir(top.object(name="ior-easy"))
            r.rmdir(top.object(name="mdtest-easy"), expect=["ENOENT"])
            r.unlink(top.object(name="ior-hard/file"), expect=["ENOENT"])
            r.rmdir(top.object(name="ior-hard"))
            r.rmdir(top.object(name="mdtest-hard"))

if __name__ == "__main__":
    w.write()
