"""IO500's whole run (brief item 88, stage A5, step 4): every phase IO500 at 81c4196 runs, in its
order (`phase-definitions.h`), with IOR and mdtest e4e4578 under its POSIX backend and pfind 2742734
(`IO500_REGISTER.md` F1 to F22). Two abstracts, IO500's two modes:

- `suite`, the standard mode: ior-easy-write, mdtest-easy-write, timestamp, ior-hard-write,
  mdtest-hard-write, find, ior-easy-read, mdtest-easy-stat, ior-hard-read, mdtest-hard-stat,
  mdtest-easy-delete, mdtest-hard-read, mdtest-hard-delete, ior-rnd4K-easy-read (unscored, but
  not optional: it runs in both modes, `phase_ior_rnd4k_easy_read.c` 69);
- `suite_extended`, `--mode=extended`, which adds the optional phases where IO500 places them:
  mdworkbench-create after mdtest-easy-write, find-easy after timestamp, find-hard after find,
  mdworkbench-bench after it, and mdworkbench-delete after mdtest-hard-stat.

Each phase is its mechanism's, from the class's shared module (D7): `../ior-easy`, `../ior-hard`,
`../mdtest-easy`, `../mdtest-hard`, `../md-workbench`, `../find`; a test holds every phase's ops
to its mechanism's at the same parameters (`builder/tests/test_kits.py`). Around them IO500's own
steps: its setup; before every phase its loop (F21), `drop_caches` when the case asks
(`drop_caches = 1`, IO500's `drop-caches = TRUE`, the command bound by `aeiou run --hook
drop_caches=COMMAND`) and a barrier; the timestamp phase, rank 0's empty `timestampfile` in the
result directory, a namespace of its own (F19), which `find` opens and both finds of `-newer`
`lstat`; and its cleanup once every phase has run.

What differs from IO500, beyond each mechanism's own limits: one timestamp `signature` for every
phase that writes bytes, where IO500 hashes each phase's name with the run's start time (the
bytes are in no metric and never verified); `find` in the extended mode walks md-workbench's sets
too, as IO500's does, so its ops are `../find`'s plus those of `mdworkbench/`; IO500's result
files other than the timestamp file (each phase's `.txt` and `.csv`, md-workbench's position
file) are its report and not issued.
"""
from aeiou import MiB, Workload, field, gpu_id, permute, word
from io500 import (MDW_SETS, cleanup, easy_tree, find_phase, hard_tree, io500_loop, ior_easy_files, ior_hard_file,
                   ior_phase, mdtest_easy_delete, mdtest_easy_namespaces, mdtest_easy_stat, mdtest_easy_write,
                   mdtest_hard_delete, mdtest_hard_items, mdtest_hard_read, mdtest_hard_stat, mdtest_hard_write,
                   mdworkbench_bench, mdworkbench_create, mdworkbench_delete, mdworkbench_namespaces, results_dir, setup,
                   timestamp, timestamp_words, top_dirs)

SEED = 0x105005
BLOCK = 4096                                      # ior-rnd4K's -t and -b, fixed by IO500


def params(w, extended):
    P = w.P
    w.param("transfers", kind=int, unit="count",
            doc="ior-easy's transfers a rank, written and read: IO500's count after stonewalling (D1)")
    w.param("xfer", 2 * MiB, unit="bytes", doc="ior-easy's transfer size, IO500's transferSize (default 2m)")
    w.param("segments", kind=int, unit="count",
            doc="ior-hard's segments a rank, written and read: IO500's count after stonewalling (D1)")
    w.param("hard_xfer", 47008, unit="bytes", doc="ior-hard's transfer and block size, fixed by IO500")
    w.param("easy_items", kind=int, unit="count",
            doc="mdtest-easy's items a rank, created, stated, and removed: IO500's count after stonewalling (D1)")
    w.param("hard_items", kind=int, unit="count",
            doc="mdtest-hard's items a rank, created, stated, read, and removed: IO500's count after stonewalling (D1)")
    w.param("item_bytes", 3901, unit="bytes", doc="mdtest-hard's -w and -e, fixed by IO500")
    w.param("stride", 1, unit="count", doc="mdtest's -N: the neighbour, in ranks, whose items a later phase takes")
    w.param("signature", 4711, unit="count",
            doc="the timestamp signature (-G) of every phase that writes bytes, one for all here: IO500 hashes "
                "each phase's name with the run's start time; its words are rank << 32 | signature + i")
    w.param("reads", kind=int, unit="count",
            doc="4 KiB reads a rank makes in ior-rnd4K-easy-read: IO500's count after stonewalling (D1)")
    w.param("drop_caches", 0, unit="count",
            doc="1 to drop the caches before every phase as IO500's drop-caches = TRUE does (every rank, the "
                "drop_caches hook), 0 not to (IO500's default)")
    if extended:
        w.param("precreate", kind=int, unit="count",
                doc="md-workbench's objects a set precreated (-P): IO500's precreatePerSet, from "
                    "mdtest-easy-write's rate unless set (G15)")
        w.param("per_round", kind=int, unit="count",
                doc="md-workbench's items a set a round (-I): IO500's filesPerProc, equal to precreate unless set (G15)")
        w.param("obj_bytes", 3901, unit="bytes", doc="md-workbench's -S: every object's size, its default under IO500")
    return P


def suite(extended):
    name = "suite_extended" if extended else "suite"
    doc = ("IO500's whole run in its extended mode: every phase in IO500's order, md-workbench, find-easy, and "
           "find-hard among them, as IO500 runs IOR, mdtest, md-workbench, and pfind."
           if extended else
           "IO500's whole run in its standard mode: ior-easy, mdtest-easy, ior-hard, mdtest-hard, find, and the "
           "random 4 KiB reads, every phase in IO500's order, as IO500 runs IOR, mdtest, and pfind.")
    w = Workload(name, doc=doc)
    P = params(w, extended)
    drop = P.drop_caches
    top = top_dirs(w, SEED)
    res = results_dir(w, SEED)
    words = timestamp_words(P.signature)
    easyf = ior_easy_files(w, SEED, words)
    hardf = ior_hard_file(w, SEED, words)
    tree, item = mdtest_easy_namespaces(w, SEED)
    hitem = mdtest_hard_items(w, SEED, P.item_bytes, words)
    if extended:
        # the timestamp words of the rank the object's name holds (G13, F20)
        sets, objs = mdworkbench_namespaces(w, SEED, P.obj_bytes, field("rank") * 2**32 + P.signature + word())
    easy = dict(items=P.easy_items, stride=P.stride, ranks=P.replicas, tag="me")
    hard = dict(items=P.hard_items, stride=P.stride, ranks=P.replicas, tag="mh")

    def whole(wk):
        """`find`'s walk (find.py's), and in the extended mode md-workbench's sets, last in the plan."""
        wk.dir(wk.start)
        wk.dir(top.object(name="ior-easy"), names=("fi", P.replicas, lambda i: (easyf, {"dir": "ior-easy", "rank": i})))
        wk.dir(top.object(name="ior-hard"), names=("fj", 1, lambda i: (hardf, {"dir": "ior-hard"})))
        wk.dir(top.object(name="mdtest-easy"))
        easy_tree(wk, top, tree, item, P)
        wk.dir(top.object(name="mdtest-hard"))
        hard_tree(wk, top, hitem, P)
        if extended:
            # mdworkbench-create's sets, RANK_D, each holding file-0 to file-(precreate - 1)
            wk.dir(top.object(name="mdworkbench"))
            wk.dirs("fwsets", P.replicas * MDW_SETS,
                    lambda t: sets.object(base="mdworkbench", rank=t // MDW_SETS, d=t % MDW_SETS),
                    names=("fw", P.precreate, lambda t, i: (objs, {"base": "mdworkbench", "rank": t // MDW_SETS,
                                                                   "d": t % MDW_SETS, "i": i})))

    with w.actor("rank", count=P.replicas) as r:     # an IO500 rank an instance (D5)
        mine = r.let("mine", easyf.object(dir="ior-easy", rank=gpu_id))
        theirs = r.let("theirs", easyf.object(dir="ior-easy", rank=(gpu_id + P.host_ranks) % P.replicas))  # -C -Q 1 (F6)
        hf = r.let("hf", hardf.object(dir="ior-hard"))
        ts = r.let("ts", res.object(name="timestampfile"))
        setup(r, top)

        io500_loop(r, drop)
        r.stat(mine, expect=["ENOENT"])               # IOR's check for an old file to remove (ior.c 1252)
        r.access(mine, expect=["ENOENT"])             # and its access(F_OK) after it (G10)
        ior_phase(r, "ior-easy-write", mine, "RDWR|CREAT", "write", count=P.transfers, xfer=P.xfer,
                  at=lambda j: j * P.xfer, index="j", tag="e")
        io500_loop(r, drop)
        mdtest_easy_write(r, top, tree, item, **easy)
        if extended:
            io500_loop(r, drop)
            mdworkbench_create(r, top, sets, objs, precreate=P.precreate, size=P.obj_bytes, tag="w")
        io500_loop(r)                                 # a dummy phase: no drop
        timestamp(r, res)
        if extended:
            io500_loop(r, drop)
            start = top.object(name="mdtest-easy")
            find_phase(r, "find-easy", start, lambda wk: (wk.dir(start), easy_tree(wk, top, tree, item, P)),
                       ranks=P.replicas, stat_matches=False, slash=True, tag="fe")
        io500_loop(r, drop)
        with r.when(gpu_id == 0):
            r.stat(hf, expect=["ENOENT"])             # IOR's check, rank 0's alone on the shared file
            r.access(hf, expect=["ENOENT"])
        ior_phase(r, "ior-hard-write", hf, "RDWR|CREAT", "write", count=P.segments, xfer=P.hard_xfer,
                  at=lambda s: (s * P.replicas + gpu_id) * P.hard_xfer, index="s", tag="h")
        io500_loop(r, drop)
        mdtest_hard_write(r, top, hitem, items=P.hard_items, size=P.item_bytes, tag="mh")
        io500_loop(r, drop)
        find_phase(r, "find", top.object(name="."), whole, ranks=P.replicas, stat_matches=True, newer=ts,
                   opened=True, tag="fw")
        if extended:
            io500_loop(r, drop)
            start = top.object(name="mdtest-hard")
            find_phase(r, "find-hard", start, lambda wk: (wk.dir(start), hard_tree(wk, top, hitem, P)),
                       ranks=P.replicas, stat_matches=True, slash=True, newer=ts, tag="fh")
            io500_loop(r, drop)
            mdworkbench_bench(r, objs, precreate=P.precreate, per_round=P.per_round, size=P.obj_bytes,
                              ranks=P.replicas, tag="w")
        io500_loop(r, drop)
        ior_phase(r, "ior-easy-read", theirs, "RDONLY", "read", count=P.transfers, xfer=P.xfer,
                  at=lambda j: j * P.xfer, index="j", tag="e")
        io500_loop(r, drop)
        mdtest_easy_stat(r, top, item, **easy)
        io500_loop(r, drop)
        ior_phase(r, "ior-hard-read", hf, "RDONLY", "read", count=P.segments, xfer=P.hard_xfer,
                  at=lambda s: (s * P.replicas + (gpu_id + P.host_ranks) % P.replicas) * P.hard_xfer, index="s",
                  tag="h")                            # -C -Q 1 (F6)
        io500_loop(r, drop)
        mdtest_hard_stat(r, top, hitem, **hard)
        if extended:
            io500_loop(r, drop)
            mdworkbench_delete(r, top, sets, objs, precreate=P.precreate, per_round=P.per_round, tag="w")
        io500_loop(r, drop)
        mdtest_easy_delete(r, top, tree, item, **easy)
        io500_loop(r, drop)
        mdtest_hard_read(r, top, hitem, size=P.item_bytes, **hard)
        io500_loop(r, drop)
        mdtest_hard_delete(r, top, hitem, **hard)
        io500_loop(r, drop)
        # -C -Q 2: the file of the rank two hosts on; IOR's pretend rank, which seeds the LFSR (G11)
        pretend = r.let("pretend", (gpu_id + 2 * P.host_ranks) % P.replicas)
        far = r.let("far", easyf.object(dir="ior-easy", rank=pretend))
        blocks = r.let("blocks", P.transfers * P.xfer // BLOCK)
        r.stat(far)                               # the file's size, the LFSR's range (-s -1)
        ior_phase(r, "ior-rnd4K-easy-read", far, "RDONLY", "read", count=P.reads, xfer=BLOCK,
                  at=lambda k: BLOCK * permute("ior_lfsr", n=blocks, seed=pretend + 1, at=k), index="k",
                  tag="rnd4k_")
        cleanup(r, top, easy_mine=mine, hard=hf, ran_mdtest_easy=True, ran_mdtest_hard=True)
    return w


suite(extended=False)
suite(extended=True)

if __name__ == "__main__":
    for wl in Workload._registry:
        wl.write()
