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


def results_dir(w, seed):
    """IO500's result directory, `results/` (its `resultdir`), apart from the data directory: only
    the timestamp file is written here (F19), the one result file a later phase reads. Its root,
    `results`, may be placed by `aeiou run --endpoint io500_results=DIR`."""
    return w.namespace("io500_results", pattern="results/{name}", fields={"name": str}, size=0, seed=seed)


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


def io500_loop(r, drop=None):
    """IO500's loop before a phase (F21, `main.c` 420-445): with `drop-caches` set, every rank
    runs the drop command (the `drop_caches` hook, each instance's, IO500's `drop-caches-cmd`
    bound by `aeiou run --hook drop_caches=COMMAND`), skipped before a dummy phase (`drop` None);
    then a barrier."""
    if drop is not None:
        with r.when(drop == 1):
            r.hook("drop_caches")
    r.barrier("global")


def timestamp(r, res):
    """IO500's timestamp phase (F19): rank 0 alone creates the empty `timestampfile` in the
    result directory, `fopen(w)` (`O_WRONLY|O_CREAT|O_TRUNC`), and closes it. A dummy phase: no
    cache drop before it."""
    with r.phase("timestamp"), r.when(gpu_id == 0):
        h = r.let("tsfile", res.object(name="timestampfile"))
        r.open(h, "WRONLY|CREAT|TRUNC", mode=0o664)
        r.close(h)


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
    mdtest_easy_write(r, top, tree, item, items=items, stride=stride, ranks=ranks, tag=tag)
    mdtest_easy_stat(r, top, item, items=items, stride=stride, ranks=ranks, tag=tag)
    mdtest_easy_delete(r, top, tree, item, items=items, stride=stride, ranks=ranks, tag=tag)


def mdtest_easy_write(r, top, tree, item, *, items, stride, ranks, tag=""):
    """mdtest-easy-write: the base directories, the rank's tree, its items in the tree of r + N."""
    nb = lambda k: neighbour(k, stride, ranks)  # noqa: E731
    with r.phase("mdtest-easy-write"):
        with r.when(gpu_id == 0):                 # mdtest's base directories, rank 0's, each asked for first (G10)
            for d in ("mdtest-easy", "mdtest-easy/test-dir.0-0"):
                r.access(top.object(name=d), expect=["ENOENT"])
                r.mkdir(top.object(name=d), mode=0o775)
        r.barrier("global")
        r.mkdir(tree.object(base="mdtest-easy", t=gpu_id), mode=0o775)
        w0 = timed(r, f"{tag}write")
        with r.loop(f"{tag}ci", items) as ci:
            f = r.let(f"{tag}f", item.object(base="mdtest-easy", t=nb(1), owner=gpu_id, i=ci))
            r.open(f, "RDWR|CREAT", mode=0o664)
            r.close(f)
        r.hook("sync")                            # -Y: every rank's sync (F9)
        done(r, f"{tag}write", w0, items)


def base_asked(r, top, base):
    """Rank 0's `access(F_OK)` of mdtest's base directory before a test (G10)."""
    with r.when(gpu_id == 0):
        r.access(top.object(name=base))


def mdtest_easy_stat(r, top, item, *, items, stride, ranks, tag=""):
    """mdtest-easy-stat: rank r + N's items in the tree of r + 2N."""
    nb = lambda k: neighbour(k, stride, ranks)  # noqa: E731
    with r.phase("mdtest-easy-stat"):
        base_asked(r, top, "mdtest-easy")
        s0 = timed(r, f"{tag}stat")
        with r.loop(f"{tag}si", items) as si:
            r.stat(item.object(base="mdtest-easy", t=nb(2), owner=nb(1), i=si))
        done(r, f"{tag}stat", s0, items)


def mdtest_easy_delete(r, top, tree, item, *, items, stride, ranks, tag=""):
    """mdtest-easy-delete: rank r + 3N's items in the tree of r + 4N, then the rank's own tree,
    and rank 0 the base."""
    nb = lambda k: neighbour(k, stride, ranks)  # noqa: E731
    with r.phase("mdtest-easy-delete"):
        base_asked(r, top, "mdtest-easy")
        d0 = timed(r, f"{tag}delete")
        with r.loop(f"{tag}di", items) as di:
            r.unlink(item.object(base="mdtest-easy", t=nb(4), owner=nb(3), i=di))
        done(r, f"{tag}delete", d0, items)
        r.rmdir(tree.object(base="mdtest-easy", t=gpu_id))
        r.barrier("global")
        with r.when(gpu_id == 0):
            r.access(top.object(name="mdtest-easy/test-dir.0-0"))
            r.rmdir(top.object(name="mdtest-easy/test-dir.0-0"))


def mdtest_hard_write(r, top, item, *, items, size, tag=""):
    """mdtest-hard's write (`-n ITEMS -t -w 3901 -e 3901 -N 1`): rank 0 makes the one tree; every
    rank creates its items there and writes each whole (`lseek`, `write`), then syncs (-Y)."""
    with r.phase("mdtest-hard-write"):
        with r.when(gpu_id == 0):                 # mdtest's directories, rank 0's: one tree for every rank
            for d in ("mdtest-hard", "mdtest-hard/test-dir.0-0"):
                r.access(top.object(name=d), expect=["ENOENT"])     # each base asked for first (G10)
                r.mkdir(top.object(name=d), mode=0o775)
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


def mdtest_hard_stat(r, top, item, *, items, stride, ranks, tag=""):
    """mdtest-hard's stat: rank r + N's items."""
    with r.phase("mdtest-hard-stat"):
        base_asked(r, top, "mdtest-hard")
        s0 = timed(r, f"{tag}stat")
        with r.loop(f"{tag}si", items) as si:
            r.stat(item.object(base="mdtest-hard", owner=neighbour(1, stride, ranks), i=si))
        done(r, f"{tag}stat", s0, items)


def mdtest_hard_read(r, top, item, *, items, size, stride, ranks, tag=""):
    """mdtest-hard's read: rank r + 2N's items, each opened, read whole, and closed."""
    with r.phase("mdtest-hard-read"):
        base_asked(r, top, "mdtest-hard")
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
        base_asked(r, top, "mdtest-hard")
        d0 = timed(r, f"{tag}delete")
        with r.loop(f"{tag}di", items) as di:
            r.unlink(item.object(base="mdtest-hard", owner=neighbour(3, stride, ranks), i=di))
        done(r, f"{tag}delete", d0, items)
        with r.when(gpu_id == 0):
            r.rmdir(top.object(name="mdtest-hard/test-dir.0-0/mdtest_tree.0"))
            r.access(top.object(name="mdtest-hard/test-dir.0-0"))
            r.rmdir(top.object(name="mdtest-hard/test-dir.0-0"))


# ---- md-workbench -----------------------------------------------------------------------------

MDW_SETS = 10          # IO500's -D=10
MDW_ROUNDS = 2         # IO500's -R=2 in mdworkbench-bench
MDW_DIRMODE = 0o775    # md-workbench.c's DIRMODE


def mdworkbench_namespaces(w, seed, size, words):
    """md-workbench's sets, `mdworkbench/RANK_SET`, and its objects, `mdworkbench/RANK_SET/file-I`,
    `size` bytes of `words` (F20)."""
    sets = w.namespace("mdworkbench_set", pattern="{base}/{rank}_{d}", fields={"base": str, "rank": int, "d": int},
                       size=0, seed=seed)
    objs = w.namespace("mdworkbench_obj", pattern="{base}/{rank}_{d}/file-{i}",
                       fields={"base": str, "rank": int, "d": int, "i": int}, size=size, seed=seed, content=words)
    return sets, objs


def _mdw_timed(a, label):
    """md-workbench's timer for a phase (F20): from the phase's start on each rank to its last op;
    its time the slowest rank's, its end a reduction rank 0 waits for (`end_phase`)."""
    return a.let(f"{label}_t0", clock())


def _mdw_done(a, label, t0, items):
    t1 = a.let(f"{label}_t1", clock())
    a.barrier("global")                       # end_phase's reductions: rank 0 has every rank's
    a.emit(f"{label}_start", t0, "min")
    a.emit(f"{label}_end", t1, "max")
    a.emit(f"{label}_ns", t1 - t0, "max")
    a.emit(f"{label}_items", items, "sum")


def mdworkbench_create(r, top, sets, objs, *, precreate, size, tag=""):
    """mdworkbench-create (`-1`, F20): rank 0 makes the prefix, a barrier, then each rank makes
    its ten sets and creates `precreate` objects a set, item-major: create, one write of the
    size (`lseek`, `write`), close."""
    with r.phase("mdworkbench-create"):
        with r.when(gpu_id == 0):
            r.mkdir(top.object(name="mdworkbench"), mode=MDW_DIRMODE)
        r.barrier("global")
        t0 = _mdw_timed(r, f"{tag}mwcreate")
        with r.loop(f"{tag}mwc_d", MDW_SETS) as d:
            r.mkdir(sets.object(base="mdworkbench", rank=gpu_id, d=d), mode=MDW_DIRMODE)
        with r.loop(f"{tag}mwc_f", precreate) as f:
            with r.loop(f"{tag}mwc_fd", MDW_SETS) as d:
                h = r.let(f"{tag}mwc_h", objs.object(base="mdworkbench", rank=gpu_id, d=d, i=f))
                r.open(h, "RDWR|CREAT", mode=0o664)
                r.lseek(h, 0, "SET")
                r.write(h, size)
                r.close(h)
        _mdw_done(r, f"{tag}mwcreate", t0, precreate * MDW_SETS)


def mdworkbench_bench(r, objs, *, precreate, per_round, size, ranks, tag=""):
    """mdworkbench-bench (`-2 -R=2 -X`, F20): two rounds, each a barrier then `per_round` items of
    the ten sets: of rank r − (d+1)'s set d, item `f + start` stated, opened, read whole, closed,
    and removed; then item `precreate + f + start` of rank r + (d+1)'s set d created and written.
    `start` moves by `per_round` a round."""
    with r.phase("mdworkbench-bench"):
        for g in range(MDW_ROUNDS):
            r.barrier("global")
            t0 = _mdw_timed(r, f"{tag}mwbench{g}")
            with r.loop(f"{tag}mwb{g}_f", per_round) as f:
                with r.loop(f"{tag}mwb{g}_d", MDW_SETS) as d:
                    prev = f + g * per_round
                    reader = (gpu_id + MDW_SETS * ranks - (d + 1)) % ranks
                    old = r.let(f"{tag}mwb{g}_old", objs.object(base="mdworkbench", rank=reader, d=d, i=prev))
                    r.stat(old)
                    r.open(old, "RDONLY")
                    r.lseek(old, 0, "SET")
                    r.read(old, size)
                    r.close(old)
                    r.unlink(old)
                    new = r.let(f"{tag}mwb{g}_new", objs.object(base="mdworkbench", rank=(gpu_id + d + 1) % ranks, d=d,
                                                                 i=precreate + prev))
                    r.open(new, "RDWR|CREAT", mode=0o664)
                    r.lseek(new, 0, "SET")
                    r.write(new, size)
                    r.close(new)
            _mdw_done(r, f"{tag}mwbench{g}", t0, per_round * MDW_SETS)


def mdworkbench_delete(r, top, sets, objs, *, precreate, per_round, tag=""):
    """mdworkbench-delete (`-3`, F20): no barrier of its own; each rank removes its objects still
    there, from item 2 × `per_round`, set by set, and each set; then, once rank 0 has every
    rank's reduction, rank 0 removes the prefix."""
    with r.phase("mdworkbench-delete"):
        t0 = _mdw_timed(r, f"{tag}mwdelete")
        start = MDW_ROUNDS * per_round
        with r.loop(f"{tag}mwd_d", MDW_SETS) as d:
            with r.loop(f"{tag}mwd_f", precreate) as f:
                r.unlink(objs.object(base="mdworkbench", rank=gpu_id, d=d, i=f + start))
            r.rmdir(sets.object(base="mdworkbench", rank=gpu_id, d=d))
        _mdw_done(r, f"{tag}mwdelete", t0, precreate * MDW_SETS)
        with r.when(gpu_id == 0):
            r.rmdir(top.object(name="mdworkbench"))


# ---- pfind ------------------------------------------------------------------------------------

FIND_TEXT = "01"       # IO500's -name "*01*" (F17): a name matches when it holds "01"


def _spread(a, name, count, k, ranks):
    """The entries `i` of the walk's `k`-th directory (`count` of them, in the plan's order) this
    instance takes under G14's partition, `(k + i) mod ranks`: a loop from its first, stepping by
    `ranks`. `k` stays below 64 × ranks in every walk here."""
    return a.loop(name, count, start=(gpu_id + ranks * 64 - k) % ranks, step=ranks)


class Walk:
    """One find's walk (F17, F18; G14, decided 2026-12-14): its directories numbered in the plan's
    order, directory k read by instance k mod ranks, and the names of a directory that match
    spread over every instance, entry i by (k + i) mod ranks, stated when the find needs their
    inode (`stat_matches`: IO500's `find` and `find-hard`, whose `-newer` and `-size` need it;
    not `find-easy`, `-name` alone). A read is glibc's opendir (`openat` of `O_RDONLY|
    O_DIRECTORY|O_CLOEXEC`, its `O_NONBLOCK` dropped as the contract drops it, then `fstat`),
    `getdents64` until empty, and closedir; the start, directory 0, is read through the handle
    every instance opened it with (pfind opens it again to read it, a second handle on one path
    the abstract does not hold apart: rank 0's open, `fstat`, and close fewer a find, a stated limit,
    `IO500_REGISTER.md` G32). `entries` counts every name that is not a directory,
    matched or not: pfind's rate."""

    def __init__(self, a, ranks, stat_matches, tag, start):
        self.a, self.ranks, self.stat_matches, self.tag, self.start = a, ranks, stat_matches, tag, start
        self.k, self.entries = 0, 0

    def _read(self, h):
        a = self.a
        if h is self.start:
            a.readdir(h)
            return
        a.open(h, "RDONLY|DIRECTORY|CLOEXEC")
        a.fstat(h)
        a.readdir(h)
        a.close(h)

    def _names(self, name, count, entry_of, k):
        """`count` names of directory `k`, entry i `entry_of(i)` an object of a namespace given
        as `(namespace, fields)`, each stated where it matches and the find needs it."""
        if not self.stat_matches:
            return
        with _spread(self.a, f"{self.tag}{name}", count, k, self.ranks) as i:
            ns, fields = entry_of(i)
            m = ns.name_contains(FIND_TEXT, **fields)
            if m is True:
                self.a.stat(ns.object(**fields))
            elif m is not False:
                with self.a.when(m):
                    self.a.stat(ns.object(**fields))

    def dir(self, h, names=None):
        """A directory, read by instance k mod ranks; `names` `(name, count, entry_of)`, its
        entries that are not directories."""
        k = self.k
        with self.a.when(gpu_id == k % self.ranks):     # the start, k = 0, through instance 0's handle
            self._read(h)
        if names is not None:
            self.entries = self.entries + names[1]
            self._names(*names, k)
        self.k += 1

    def dirs(self, name, count, dir_of, names=None):
        """`count` directories, `dir_of(t)` the t-th, read by instance (k + t) mod ranks; `names`
        `(name, count, entry_of(t, i))`, the entries of each."""
        k0 = self.k
        with _spread(self.a, f"{self.tag}{name}", count, k0, self.ranks) as t:
            self._read(self.a.let(f"{self.tag}{name}_h", dir_of(t)))
        if names is not None:
            nname, ncount, entry_of = names
            self.entries = self.entries + count * ncount
            if self.stat_matches:
                with self.a.loop(f"{self.tag}{name}_n", count) as t:
                    self._names(nname, ncount, lambda i: entry_of(t, i), k0 + t)
        self.k += count


def find_phase(r, label, start, walk, *, ranks, stat_matches, slash=False, newer=None, opened=False, tag=""):
    """One of IO500's finds (F17): a barrier (IO500's loop, F21), then pfind's timer from before
    its `realpath` of the start (`readlink` of each component, not issued, and, every instance,
    `faccessat2(F_OK)` of a start ending in `/`, `slash`, G10) to the end of the walk; every instance opens the start (opendir, never
    closed); `walk(Walk)` walks the tree; then the reduction rank 0 waits for. Emits `_start`
    (min), `_end` (max), `_ns` (max), and `_entries`, the names pfind's rate counts. `newer`, the
    timestamp file of `-newer` (F19), which rank 0 `lstat`s before the timer (`pfind.c` 176-183)
    and, in `find` (`opened`), first opens and closes (`phase_find.c` 16-24, `fopen(r)`)."""
    with r.phase(label):
        r.barrier("global")
        if newer is not None:
            with r.when(gpu_id == 0):
                if opened:
                    r.open(newer, "RDONLY")
                    r.close(newer)
                r.stat(newer)
        t0 = r.let(f"{tag}find_t0", clock())
        if slash:
            r.access(start)
        r.open(start, "RDONLY|DIRECTORY|CLOEXEC")
        r.fstat(start)
        w = Walk(r, ranks, stat_matches, tag, start)
        walk(w)
        t1 = r.let(f"{tag}find_t1", clock())
        r.barrier("global")
        r.emit(f"{tag}find_start", t0, "min")
        r.emit(f"{tag}find_end", t1, "max")
        r.emit(f"{tag}find_ns", t1 - t0, "max")
        r.emit(f"{tag}find_entries", w.entries, "max")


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
