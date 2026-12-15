"""IO500's phases as builder code, shared by the mechanisms under `workloads/benchmarks/io500/` and
their suite (brief item 88, A5; `IO500_REGISTER.md` G16, decided 2026-12-14: a class's shared
module, which `aeiou-build` puts on a script's import path and admits under `--hermetic`).

Each function writes one piece of IO500 at 81c4196 as it runs IOR and mdtest e4e4578 under its
POSIX backend, the facts it follows named in its docstring. It takes the namespaces and the
expressions it needs (a count, a size) rather than parameters by name, since a mechanism and the
suite name their parameters apart (the suite holds ior-easy's and ior-hard's transfer sizes
both). `tag` prefixes every name a piece binds or emits, so the suite can hold every phase in one
document, a name bound once (V38); a mechanism passes none and keeps the names it had.
"""
from aeiou import clock, gpu_id, word

SETUP_DIRS = ("ior-easy", "ior-hard")


# ---- namespaces -------------------------------------------------------------------------------

def top_dirs(w, seed):
    """The data directory's entries by name: IO500's and mdtest's directories."""
    return w.namespace("io500_dirs", pattern="{name}", fields={"name": str}, size=0, seed=seed)


def ior_easy_files(w, seed, words=None):
    """ior-easy's file per rank, `ior-easy/ior_file_easy.RANK` (eight digits). With `words`, the
    file ior-easy writes, its content IOR's timestamp words; without, the name alone (a phase that
    only removes it)."""
    # the directory a field, so the namespace's root is the run's and IO500's setup makes `ior-easy` itself
    if words is None:
        return w.namespace("ior_easy_file", pattern="{dir}/ior_file_easy.{rank:08}", fields={"dir": str, "rank": int},
                           size=0, seed=seed)
    return w.namespace("ior_easy_file", pattern="{dir}/ior_file_easy.{rank:08}", fields={"dir": str, "rank": int},
                       size="as_written", seed=seed, content=words)


def ior_hard_file(w, seed, words):
    """ior-hard's one shared file, `ior-hard/file`."""
    return w.namespace("ior_hard_file", pattern="{dir}/file", fields={"dir": str}, size="as_written", seed=seed,
                       content=words)


def timestamp_words(signature):
    """IOR's and mdtest's `timestamp` buffer (F3, F13): word i of rank r is r << 32 | signature + i."""
    return gpu_id * 2**32 + signature + word()


# ---- IO500's own steps ------------------------------------------------------------------------

def setup(r, top):
    """IO500's setup (u_create_datadir): rank 0 makes each IOR phase's directory, whatever runs,
    after a stat of the data directory and of the name; then a barrier."""
    with r.phase("setup"), r.when(gpu_id == 0):
        for d in SETUP_DIRS:
            r.stat(top.object(name="."))
            r.stat(top.object(name=d), expect=["ENOENT"])
            r.mkdir(top.object(name=d), mode=0o700)
    r.barrier("global")


def cleanup(r, top, *, easy_mine=None, easy=None, hard=None, ran_mdtest_easy=False, ran_mdtest_hard=False):
    """IO500's cleanup: each rank removes its ior-easy file, then rank 0 the directories and
    ior-hard's file. What a phase that ran left is removed as such; what none made is removed
    expecting ENOENT, as IO500 removes it whatever ran. `easy_mine` is the rank's ior-easy file
    when ior-easy ran, else `easy` its namespace; `hard` the shared file when ior-hard ran."""
    with r.phase("cleanup"):
        r.barrier("global")
        if easy_mine is not None:
            r.unlink(easy_mine)
        else:
            r.unlink(easy.object(dir="ior-easy", rank=gpu_id), expect=["ENOENT"])
        r.barrier("global")
        with r.when(gpu_id == 0):
            r.rmdir(top.object(name="ior-easy"))
            r.rmdir(top.object(name="mdtest-easy"), expect=None if ran_mdtest_easy else ["ENOENT"])
            if hard is not None:
                r.unlink(hard)
            else:
                r.unlink(top.object(name="ior-hard/file"), expect=["ENOENT"])
            r.rmdir(top.object(name="ior-hard"))
            r.rmdir(top.object(name="mdtest-hard"), expect=None if ran_mdtest_hard else ["ENOENT"])


# ---- IOR --------------------------------------------------------------------------------------

def ior_phase(a, label, h, how, op, *, count, xfer, at, index, tag=""):
    """IOR's test as IO500 runs it (F1): a barrier, open, a barrier, `count` transfers of `xfer`
    bytes, transfer k at `at(k)` (`lseek` then `write` or `read`, F2), a write's fsync (-e), a
    barrier, close, a barrier, then its stat of the file (CheckFileSize). Its time is the latest
    close's end less the earliest open's start, emitted on rank 0's clock."""
    with a.phase(label):
        a.barrier("global")
        t_open = a.let(f"{tag}{op}_t_open", clock())
        a.open(h, how, mode=0o664 if op == "write" else None)
        a.barrier("global")
        with a.loop(f"{tag}{op}_{index}", count) as k:
            a.lseek(h, at(k), "SET")
            if op == "write":
                a.write(h, xfer)
            else:
                a.read(h, xfer)
        if op == "write":
            a.fsync(h)
        a.barrier("global")
        a.close(h)
        t_close = a.let(f"{tag}{op}_t_close", clock())
        a.barrier("global")
        a.stat(h)
        a.emit(f"{tag}{op}_start", t_open, "min")
        a.emit(f"{tag}{op}_end", t_close, "max")
        a.emit(f"{tag}{op}_bytes", count * xfer, "sum")


# ---- mdtest -----------------------------------------------------------------------------------

def neighbour(k, stride, ranks):
    """The rank k strides past this one (mdtest's -N, F7; mdtest.c 806-823)."""
    return (gpu_id + k * stride) % ranks


def timed(a, label):
    """mdtest's timer (F8): a barrier, then its start, recorded on rank 0's clock."""
    a.barrier("global")
    return a.let(f"{label}_t0", clock())


def done(a, label, t0, n):
    """The timer's end: a barrier, then the phase's start, end, and items emitted."""
    a.barrier("global")
    t1 = a.let(f"{label}_t1", clock())
    a.emit(f"{label}_start", t0, "min")
    a.emit(f"{label}_end", t1, "max")
    a.emit(f"{label}_items", n, "sum")


def mdtest_easy_namespaces(w, seed):
    """mdtest-easy's trees, one a rank, and its empty items (`-u -L -F`)."""
    tree = w.namespace("mdtest_easy_tree", pattern="{base}/test-dir.0-0/mdtest_tree.{t}.0", fields={"base": str, "t": int},
                       size=0, seed=seed)
    item = w.namespace("mdtest_easy_item", pattern="{base}/test-dir.0-0/mdtest_tree.{t}.0/file.mdtest.{owner}.{i}",
                       fields={"base": str, "t": int, "owner": int, "i": int}, size=0, seed=seed)
    return tree, item


def mdtest_hard_items(w, seed, size, words):
    """mdtest-hard's items, every rank's in one directory, `size` bytes of timestamp `words`."""
    return w.namespace("mdtest_hard_item", pattern="{base}/test-dir.0-0/mdtest_tree.0/file.mdtest.{owner}.{i}",
                       fields={"base": str, "owner": int, "i": int}, size=size, seed=seed, content=words)


def mdtest_easy(r, top, tree, item, *, items, stride, ranks, tag=""):
    """mdtest-easy's three phases (`-n ITEMS -u -L -F -N 1`, F7 to F10): rank 0 makes the base
    directories; rank r makes its tree and creates its items, empty, in the tree of rank r + N,
    then syncs (-Y); stats rank r + N's items in the tree of r + 2N; removes rank r + 3N's in the
    tree of r + 4N, then its own tree, and rank 0 the base. Each timed as mdtest times it."""
    nb = lambda k: neighbour(k, stride, ranks)  # noqa: E731
    with r.phase("mdtest-easy-write"):
        with r.when(gpu_id == 0):                 # mdtest's base directories, rank 0's
            r.mkdir(top.object(name="mdtest-easy"), mode=0o775)
            r.mkdir(top.object(name="mdtest-easy/test-dir.0-0"), mode=0o775)
        r.barrier("global")
        r.mkdir(tree.object(base="mdtest-easy", t=gpu_id), mode=0o775)
        w0 = timed(r, f"{tag}write")
        with r.loop(f"{tag}ci", items) as ci:
            f = r.let(f"{tag}f", item.object(base="mdtest-easy", t=nb(1), owner=gpu_id, i=ci))
            r.open(f, "RDWR|CREAT", mode=0o664)
            r.close(f)
        r.hook("sync")                            # -Y: every rank's sync (F9)
        done(r, f"{tag}write", w0, items)
    with r.phase("mdtest-easy-stat"):
        s0 = timed(r, f"{tag}stat")
        with r.loop(f"{tag}si", items) as si:
            r.stat(item.object(base="mdtest-easy", t=nb(2), owner=nb(1), i=si))
        done(r, f"{tag}stat", s0, items)
    with r.phase("mdtest-easy-delete"):
        d0 = timed(r, f"{tag}delete")
        with r.loop(f"{tag}di", items) as di:
            r.unlink(item.object(base="mdtest-easy", t=nb(4), owner=nb(3), i=di))
        done(r, f"{tag}delete", d0, items)
        r.rmdir(tree.object(base="mdtest-easy", t=gpu_id))
        r.barrier("global")
        with r.when(gpu_id == 0):
            r.rmdir(top.object(name="mdtest-easy/test-dir.0-0"))


def mdtest_hard_write(r, top, item, *, items, size, tag=""):
    """mdtest-hard's write (`-n ITEMS -t -w 3901 -e 3901 -N 1`): rank 0 makes the one tree; every
    rank creates its items there and writes each whole (`lseek`, `write`), then syncs (-Y)."""
    with r.phase("mdtest-hard-write"):
        with r.when(gpu_id == 0):                 # mdtest's directories, rank 0's: one tree for every rank
            r.mkdir(top.object(name="mdtest-hard"), mode=0o775)
            r.mkdir(top.object(name="mdtest-hard/test-dir.0-0"), mode=0o775)
            r.mkdir(top.object(name="mdtest-hard/test-dir.0-0/mdtest_tree.0"), mode=0o775)
        w0 = timed(r, f"{tag}write")
        with r.loop(f"{tag}ci", items) as ci:
            f = r.let(f"{tag}f", item.object(base="mdtest-hard", owner=gpu_id, i=ci))
            r.open(f, "RDWR|CREAT", mode=0o664)
            r.lseek(f, 0, "SET")
            r.write(f, size)
            r.close(f)
        r.hook("sync")                            # -Y: every rank's sync (F9)
        done(r, f"{tag}write", w0, items)


def mdtest_hard_stat(r, item, *, items, stride, ranks, tag=""):
    """mdtest-hard's stat: rank r + N's items."""
    with r.phase("mdtest-hard-stat"):
        s0 = timed(r, f"{tag}stat")
        with r.loop(f"{tag}si", items) as si:
            r.stat(item.object(base="mdtest-hard", owner=neighbour(1, stride, ranks), i=si))
        done(r, f"{tag}stat", s0, items)


def mdtest_hard_read(r, item, *, items, size, stride, ranks, tag=""):
    """mdtest-hard's read: rank r + 2N's items, each opened, read whole, and closed."""
    with r.phase("mdtest-hard-read"):
        r0 = timed(r, f"{tag}read")
        with r.loop(f"{tag}ri", items) as ri:
            g = r.let(f"{tag}g", item.object(base="mdtest-hard", owner=neighbour(2, stride, ranks), i=ri))
            r.open(g, "RDONLY")
            r.lseek(g, 0, "SET")
            r.read(g, size)
            r.close(g)
        done(r, f"{tag}read", r0, items)


def mdtest_hard_delete(r, top, item, *, items, stride, ranks, tag=""):
    """mdtest-hard's delete: rank r + 3N's items, then rank 0 the tree."""
    with r.phase("mdtest-hard-delete"):
        d0 = timed(r, f"{tag}delete")
        with r.loop(f"{tag}di", items) as di:
            r.unlink(item.object(base="mdtest-hard", owner=neighbour(3, stride, ranks), i=di))
        done(r, f"{tag}delete", d0, items)
        with r.when(gpu_id == 0):
            r.rmdir(top.object(name="mdtest-hard/test-dir.0-0/mdtest_tree.0"))
            r.rmdir(top.object(name="mdtest-hard/test-dir.0-0"))
