"""A second interpreter of the abstracts, written from `schema/README.md` and
`runner/REFERENCE.md` §2 rather than ported from the runner, held to the runner's fingerprints (RC4 review).
What the documents had left out was found by writing it, and is §2's *Exactly* paragraphs since.

It reads a part of the language: the nodes and expressions the abstracts of `CASES` hold, and no
timeline, framing, `permute`, or glob. A kind it lacks is a KeyError or an AttributeError here,
never a wrong number. The runner's fingerprint changing here and in its own goldens is a changed
definition; here alone, a definition the documents do not state.
"""

import itertools
import json
import math
import os
import pathlib
import re
import struct
import subprocess

import pytest

xxhash = pytest.importorskip("xxhash")

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNNER = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou"))
M, GAMMA = 2**64 - 1, 0x9E3779B97F4A7C15
OPS = ["open", "close", "read", "write", "lseek", "ioctl", "fstat", "stat", "fsync", "fdatasync", "unlink", "ftruncate", "fallocate",
       "mkdir", "rmdir", "rename", "readdir", "fadvise", "truncate", "access"]
FLAGS = ["RDONLY", "WRONLY", "RDWR", "CREAT", "TRUNC", "EXCL", "APPEND", "CLOEXEC", "DIRECTORY", "DIRECT", "SYNC", "DSYNC", "NOATIME", "NOFOLLOW"]
AUX = {"lseek": ["SET", "CUR", "END"], "ioctl": ["TCGETS", "FIONREAD", "BLKGETSIZE64"],
       "fadvise": ["NORMAL", "RANDOM", "SEQUENTIAL", "WILLNEED", "DONTNEED", "NOREUSE"]}
DISTS = {"const", "uniform", "uniform64", "normal", "lognormal", "empirical", "zipf", "hotset", "mixture"}
HANDLES = {"file", "dir", "object", "inventory", "consume", "pick"}


# ---- randomness (REFERENCE §2: keys, words, permutation)

def xxh(data, seed):
    return xxhash.xxh3_64_intdigest(data, seed & M)


def words(*xs):
    return b"".join(struct.pack("<Q", x & M) for x in xs)


def labelled(seed, label, *parts):
    return xxh(label.encode() + b"\0" + words(*parts), seed)


def mix(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
    return z ^ (z >> 31)


class Words:
    def __init__(self, key):
        self.z = key

    def word(self):
        self.z = (self.z + GAMMA) & M
        return mix(self.z)

    def unit(self):
        return (self.word() >> 11) * 2.0**-53

    def normal(self):
        a = ((self.word() >> 11) + 1) * 2.0**-53
        return math.sqrt(-2 * math.log(a)) * math.cos(2 * math.pi * self.unit())


def perm(n, key, x):
    bits = max(2, (n - 1).bit_length())
    while True:
        wl, wr = bits - bits // 2, bits // 2
        left, right = x >> wr, x & ((1 << wr) - 1)
        for i in range(4):
            turned = ((i << 48) | (i >> 16)) & M
            left, right = right, left ^ (mix(key ^ turned ^ (right * GAMMA & M)) & ((1 << wl) - 1))
            wl, wr = wr, wl
        x = left << wr | right
        if x < n:
            return x


def integer(x):
    """The nearest integer, half away from zero (V10)."""
    if isinstance(x, float):
        n = math.floor(abs(x)) + (abs(x) % 1 >= 0.5)
        return n if x >= 0 else -n
    assert isinstance(x, int), x
    return int(x)


def ceil_div(a, b):
    return -(-a // b)


# ---- names and datasets

class Pattern:
    def __init__(self, text, params):
        self.parts = []
        for part in re.split(r"(\{[^}]*\})", text):
            if part.startswith("{"):
                name, _, spec = part[1:-1].partition(":")
                name, *by = name.split()
                part = (name, by[0], int(by[1]) if by[1].isdigit() else params[by[1]], spec) if by else (name, None, 1, spec)
            self.parts.append(part)

    def name(self, fields):
        out = ""
        for part in self.parts:
            if isinstance(part, str):
                out += part
                continue
            field, op, by, spec = part
            v = fields[field]
            if op:
                v = v // by if op == "div" else v % by
            out += v if isinstance(v, str) else format(v & M if spec.endswith("x") else v, spec)
        return out


class Dataset:
    def __init__(self, m, name, d):
        self.m, self.d, self.seed, self.name = m, d, d["seed"], name
        self.count = m.static(d["count"])
        self.slot = m.static(d["slot"]) if "slot" in d else None
        self.pattern = Pattern(d["pattern"], m.params)
        self.dir_by = next((p[2] if p[1] else 1 for p in self.pattern.parts[:-1] if not isinstance(p, str)), None) if "/" in d["pattern"] else 0
        self.sizes = {}

    def size(self, i):
        assert 0 <= i < self.count
        if i not in self.sizes:
            n = integer(self.m.sample(self.m.dist(self.d["size"]), Words(xxh(words(i), self.seed))))
            self.sizes[i] = min(n, self.slot) if self.slot else n
        return self.sizes[i]

    def file_size(self, i):
        return (self.count - 1) * self.slot + self.size(self.count - 1) if self.slot else self.size(i)

    def dirs(self):
        return 0 if self.dir_by == 0 else 1 if self.dir_by is None else ceil_div(self.count, self.dir_by)

    def rank(self, r):
        return perm(self.count, labelled(self.seed, "rank"), r)


class Model:
    def __init__(self, ast, seed, replicas, params, hosts):
        self.ast, self.seed, self.replicas = ast, seed, replicas
        self.params = {k: p.get("default") for k, p in ast.get("params", {}).items()} | params
        for k, v in self.params.items():          # a value the storage reports, unset
            if isinstance(v, dict) and "from" in v:
                self.params[k] = v["fallback"]
        self.scale = {"replicas": replicas, "tp": self.params.get("tp", 1), "pp": self.params.get("pp", 1), "hosts": hosts, "host_ranks": ceil_div(replicas, hosts)}
        self.scale["gpus"] = replicas * self.scale["tp"] * self.scale["pp"]
        self.binding = ast.get("sites") == "binding"
        self.nobody = Instance(self, 0, replicas)
        self.datasets = {k: Dataset(self, k, d) for k, d in ast.get("datasets", {}).items()}
        self.patterns = {k: Pattern(n["pattern"], self.params) for k, n in ast.get("namespaces", {}).items()}

    def static(self, e):
        return integer(self.nobody.value(e, ""))

    def dist(self, d):
        return self.nobody.dist(d, "")

    def sample(self, dist, w, over=None):
        """One draw of `dist`, its arguments values already; `over` the dataset a `pick` is of."""
        (kind, a), = dist.items()
        if kind == "const":
            return a
        if kind == "uniform":
            return a["lo"] + w.word() % (a["hi"] - a["lo"])
        if kind == "uniform64":
            return struct.unpack("<q", words(w.word()))[0]
        if kind in ("normal", "lognormal"):
            z = w.normal()
            x = a["mean"] + a["sd"] * z if kind == "normal" else a["median"] * math.exp(a["sigma"] * z)
            x = x if a.get("min") is None else max(x, a["min"])
            return integer(float(x if a.get("max") is None else min(x, a["max"])))
        if kind in ("empirical", "mixture"):
            values, weights = (a["values"], a["weights"]) if kind == "empirical" else zip(*((d, x) for x, d in a))
            sums = [*itertools.accumulate(weights)]
            u = w.unit() * sums[-1]
            v = next((v for v, s in zip(values, sums) if u < s), values[-1])
            return v if kind == "empirical" or v is None else self.sample(v, w, over)
        assert kind == "zipf"
        n, s, u = over.count, a["s"], w.unit()
        x = math.exp(u * math.log(n + 1)) if s == 1 else (u * ((n + 1.0) ** (1 - s) - 1) + 1) ** (1 / (1 - s))
        return over.rank(min(max(math.floor(x), 1), n) - 1)


# ---- the walk

class Below(Exception):
    """An `x @ i` before the loop's start: the `cond` around it takes its other arm."""


class Body:
    def __init__(self, nodes, pointer, depth, up):
        self.nodes, self.pointer, self.depth, self.up, self.names = nodes, pointer, depth, up, {}


ARITHMETIC = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "div": lambda a, b: a // b,
              "mod": lambda a, b: a % abs(b), "ceil_div": ceil_div, "min": min, "max": max,
              "eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "lt": lambda a, b: a < b, "le": lambda a, b: a <= b,
              "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b}


class Instance:
    def __init__(self, m, actor, count):
        self.m, self.actor, self.count = m, actor, count
        self.frames = []            # the indices around: (name, value, from, step, trips, a loader's)
        self.scope, self.shift = None, None
        self.open, self.written, self.kept, self.fields = {}, {}, {}, {}
        self.hashes = 0

    def key(self, pointer):
        site = xxh(pointer.encode(), 0x5174E5E17E5E0000)
        return xxh(words(self.actor, site, *(f[1] for f in self.frames)), self.m.seed)

    # expressions, each with its JSON pointer
    def int(self, e, p):
        return integer(self.value(e, p))

    def value(self, e, p):
        if not isinstance(e, dict):
            return e
        (kind, a), = e.items()
        if kind in DISTS:
            return e
        if kind in HANDLES:
            return self.handle(e, p)
        q = f"{p}/{kind}"
        if kind in ARITHMETIC:
            return ARITHMETIC[kind](*(self.value(x, f"{q}/{i}") for i, x in enumerate(a)))
        if kind in ("and", "or"):
            return (all if kind == "and" else any)(self.value(x, f"{q}/{i}") for i, x in enumerate(a))
        return getattr(self, "e_" + kind)(a, p, q)

    def e_param(self, a, p, q):
        return self.m.params[a] if a in self.m.params else self.m.scale[a]

    def e_index(self, a, p, q):
        return next(f[1] for f in reversed(self.frames) if f[0] == a)

    def e_actor(self, a, p, q):
        return self.actor if a == "id" else self.count

    def e_clock(self, a, p, q):
        return 0                    # it reaches an `emit` alone

    def e_not(self, a, p, q):
        return not self.value(a, q)

    def e_draw(self, a, p, q):
        return self.m.sample(self.dist(a, q), Words(self.key(p)))

    def e_elem(self, a, p, q):
        i = self.int(a["index"], q + "/index")
        assert i >= 0
        return self.array(a["array"])[i]

    def e_len(self, a, p, q):
        return len(self.array(a))

    def e_count(self, a, p, q):
        return self.m.datasets[a].count

    def e_dirs(self, a, p, q):
        return self.m.datasets[a].dirs()

    def e_size(self, a, p, q):
        h = self.handle(a, q)
        if h[0] == "sample":
            return h[1].size(h[2])
        path, size = self.target(h)
        return self.written[path] if size is None else size

    def e_offset(self, a, p, q):
        kind, d, i = self.handle(a, q)
        return i * d.slot if kind == "sample" and d.slot else 0

    def e_cond(self, a, p, q):
        arms = ("then", "else") if self.value(a["if"], q + "/if") else ("else", "then")
        try:
            return self.value(a[arms[0]], f"{q}/{arms[0]}")
        except Below:
            return self.value(a[arms[1]], f"{q}/{arms[1]}")

    def array(self, name):
        s = self.scope
        while s:
            if ("array", name) in s.names:
                return s.names["array", name]
            s = s.up
        return self.m.params[name]

    def e_ref(self, name, p=None, q=None):
        if name in self.fields:
            return self.fields[name]
        s = self.scope
        if self.shift:              # in a definition evaluated again: its body's names again too
            s, before = self.shift
            for k in reversed(range(before)):
                if s.nodes[k].get("let", {}).get("name") == name:
                    return self.again(s, k)
            s = s.up
        while name not in s.names:
            s = s.up
        return s.names[name]

    def again(self, s, k):
        let = s.nodes[k]["let"]
        at = (id(let), *(f[1] for f in self.frames))
        if at not in self.kept:
            outer, self.shift = self.shift, (s, k)
            try:
                self.kept[at] = self.value(let["value"], self.binding(let["name"], f"{s.pointer}/{k}/let") + "/value")
            finally:
                self.shift = outer
        return self.kept[at]

    def e_at(self, a, p, q):
        i, s = self.int(a["index"], q + "/index"), self.shift[0] if self.shift else self.scope
        while True:
            k = next((k for k, n in enumerate(s.nodes) if n.get("let", {}).get("name") == a["ref"]), None)
            if k is not None:
                break
            s = s.up
        frames, (name, _, start, *rest) = self.frames, self.frames[s.depth - 1]
        if i < start:
            raise Below
        self.frames = [*frames[:s.depth - 1], (name, i, start, *rest)]
        try:
            return self.again(s, k)
        finally:
            self.frames = frames

    def binding(self, name, pointer):
        return f"/binding/{name}" if self.m.binding else pointer

    def dist(self, d, p):
        """`d` with its arguments evaluated; a value that is no distribution, as a `const`."""
        if not (isinstance(d, dict) and set(d) <= DISTS):
            v = self.value(d, p)
            return self.dist(v, "") if isinstance(v, dict) else {"const": v}
        (kind, a), = d.items()
        if kind == "const":
            return {kind: self.value(a, f"{p}/const")}
        if kind == "mixture":
            return {kind: [(x["weight"], x["dist"] and self.dist(x["dist"], f"{p}/{kind}/{i}/dist")) for i, x in enumerate(a)]}
        return {kind: {k: self.value(v, f"{p}/{kind}/{k}") for k, v in a.items()}}

    # handles: ("sample", "file", "dir", or "inventory", dataset, id), ("chunk", dataset, (id, k)),
    # or an object's ("object", path, size)
    def handle(self, h, p):
        (kind, a), = h.items()
        q = f"{p}/{kind}"
        if kind == "ref":
            return self.e_ref(a)
        if kind == "object":
            space = self.m.ast["namespaces"][a["namespace"]]
            fields = {k: self.value(v, f"{q}/fields/{k}") for k, v in a["fields"].items()}
            size = None
            if space["size"] != "as_written":
                outer, self.fields = self.fields, fields
                size = self.int(space["size"], "")
                self.fields = outer
            return kind, self.m.patterns[a["namespace"]].name(fields), size
        if kind == "inventory":
            return kind, self.m.datasets[a], 0
        if kind == "consume":
            return "sample", self.m.datasets[a], self.consume(self.m.datasets[a])
        if "of" in a:
            _, d, i = self.handle(a["of"], q + "/of")
        else:
            d = self.m.datasets[a["dataset"]]
            i = self.int(a["id"], q + "/id") if "id" in a else None
        if "chunk" in a:
            return "chunk", d, (i, self.int(a["chunk"], q + "/chunk"))
        if kind != "pick":
            return kind, d, i
        w = Words(self.key(p))
        return "sample", d, w.word() % d.count if "dist" not in a else integer(self.m.sample(self.dist(a["dist"], q + "/dist"), w, d))

    def consume(self, d):
        """The position's sample: the batch of the innermost loader's frame, else the innermost's."""
        cut = max((k for k, f in enumerate(self.frames) if f[5]), default=len(self.frames) - 1)
        batch, item, items = 0, 0, 1
        for k, (_, v, start, step, trips, _) in enumerate(self.frames):
            if k <= cut:
                batch = batch * trips + (v - start) // step
            else:
                item, items = item * trips + (v - start) // step, items * trips
        epoch = d.count // (self.count * items)
        base = labelled(self.m.seed, "consume", labelled(0, d.name))
        return perm(d.count, labelled(base, "epoch", batch // epoch), self.actor + self.count * (batch % epoch * items + item))

    def target(self, h):
        """The path and size of what an op on handle `h` names; no size: `as_written`."""
        kind, d, i = h
        if kind == "object":
            return d, i
        if kind == "inventory":
            top = d.d["pattern"].split("{")[0].rpartition("/")[0]
            return (top and top + "/") + d.d["inventory"]["name"], self.m.static(d.d["inventory"]["entry"]) * d.count
        if kind == "dir":
            return d.pattern.name({"id": i * (d.dir_by or 1)}).rpartition("/")[0], None
        if kind == "chunk":
            chunk = self.m.static(d.d["chunk"])
            assert 0 <= i[1] * chunk < d.size(i[0])
            return d.pattern.name({"id": i[0], "k": i[1]}), min(chunk, d.size(i[0]) - i[1] * chunk)
        return d.pattern.name({"id": 0 if d.slot else i}), d.file_size(i)

    # statements
    def body(self, nodes, p, depth=None):
        self.scope = Body(nodes, p, len(self.frames), self.scope)
        for i, node in enumerate(nodes):
            (kind, a), = node.items()
            getattr(self, "n_" + kind, self.op(kind))(a, f"{p}/{i}/{kind}")
        self.scope = self.scope.up

    def nothing(self, a, p):
        pass

    n_barrier = n_channel = n_put = n_take = n_hook = n_emit = n_compute = nothing

    def n_let(self, a, p):
        self.scope.names[a["name"]] = self.value(a["value"], self.binding(a["name"], p) + "/value")

    def n_array(self, a, p):
        p = self.binding(a["name"], p)
        n, frames, got = self.int(a["count"], p + "/count"), self.frames, []
        for i in range(n):
            self.frames = [*frames, (a["index"], i, 0, 1, n, False)]
            got.append(self.value(a["value"], p + "/value"))
        self.frames = frames
        self.scope.names["array", a["name"]] = got

    def turns(self, a, p, start, step, trips, loader=False):
        for k in range(trips):
            self.frames.append((a["index"], start + step * k, start, step, trips, loader))
            self.body(a["body"], p + "/body")
            self.frames.pop()

    def n_loop(self, a, p):
        start, to, step = (self.int(a.get(k, other), f"{p}/{k}") for k, other in (("from", 0), ("to", None), ("step", 1)))
        self.turns(a, p, start, step, max(0, ceil_div(to - start, step)))

    def n_parallel(self, a, p):
        self.turns(a, p, *(self.int(a.get(k, other), f"{p}/{k}") for k, other in (("from", 0), ("step", 1), ("width", None))))

    def n_loader(self, a, p):
        self.turns(a, p, 0, 1, self.int(a["batches"], p + "/batches"), loader=True)

    def n_phase(self, a, p):
        self.body(a["body"], p + "/body")

    def n_group(self, a, p):
        """Transparent to names; its draws keyed by its own name under path sites."""
        p = p if self.m.binding else f"/group/{a['name']}"
        for i, node in enumerate(a["body"]):
            (kind, x), = node.items()
            getattr(self, "n_" + kind, self.op(kind))(x, f"{p}/body/{i}/{kind}")

    def n_cond(self, a, p):
        arm = "then" if self.value(a["if"], p + "/if") else "else"
        self.body(a.get(arm) or [], f"{p}/{arm}")

    # ops
    def issue(self, kind, path, offset=0, length=0, aux=0, to=None):
        text = path.encode() + (b"" if to is None else b"\0" + to.encode())
        at = struct.pack("<I", len(self.frames)) + words(*(f[1] for f in self.frames))
        self.hashes += xxh(bytes([OPS.index(kind) + 1]) + words(self.actor) + at + words(offset, length, aux) + text, 0x0F1E6E12A1E70000)

    def op(self, kind):
        return lambda a, p: self.an_op(kind, a, p)

    def an_op(self, kind, a, p):
        if kind == "rename":
            (old, _), (new, _) = (self.target(self.handle(a[k], f"{p}/{k}")) for k in ("from", "to"))
            if old in self.written:
                self.written[new] = self.written.pop(old)
            return self.issue(kind, old, to=new)
        where = "dir" if kind in ("mkdir", "rmdir", "readdir") else "file"
        path, size = self.target(self.handle(a[where], f"{p}/{where}"))
        if kind == "open":
            mode = a.get("mode")
            self.open[path] = 0
            if size is None and "TRUNC" in a["flags"]:
                self.written[path] = 0
            return self.issue(kind, path, aux=sum(1 << FLAGS.index(f) for f in a["flags"]) + ((2**31 if mode == 0 else mode or 0) << 32))
        if kind in ("read", "write"):
            return self.move(kind, a, p, path, size)
        if kind == "lseek":
            off = self.int(a["offset"], p + "/offset")
            self.open[path] = off + {"SET": 0, "CUR": self.open[path], "END": self.written.get(path) if size is None else size}[a["whence"]]
            return self.issue(kind, path, off, aux=AUX[kind].index(a["whence"]))
        if kind == "fadvise":
            return self.issue(kind, path, *(self.int(a.get(k, 0), f"{p}/{k}") for k in ("offset", "len")), AUX[kind].index(a["advice"]))
        aux = {"mkdir": lambda: a.get("mode", 0o777), "ioctl": lambda: AUX[kind].index(a["request"]),
               "access": lambda: sum({"F_OK": 0, "X_OK": 1, "W_OK": 2, "R_OK": 4}[x] for x in a["mode"])}
        assert kind in aux or kind in ("close", "fstat", "stat", "fsync", "fdatasync", "unlink", "rmdir", "readdir"), kind
        self.issue(kind, path, aux=aux.get(kind, int)())

    def move(self, kind, a, p, path, size):
        n, given, repeat = self.int(a["len"], p + "/len"), a.get("offset") is not None, a.get("repeat", 1)
        off = self.int(a["offset"], p + "/offset") if given else self.open[path]
        size = self.written.get(path) if size is None else size
        eof = repeat == "until_eof"
        left = None if eof else self.int(repeat, p + "/repeat")
        while left != 0:
            self.issue(kind, path, off, n)
            got = n if kind == "write" or size is None else min(max(size - off, 0), n)
            off += got
            if kind == "write":
                self.written[path] = max(self.written.get(path, 0), off)
            left = got and None if eof else left - 1          # to the read that finds nothing
        if not given:
            self.open[path] = off


def fingerprint(ast, seed, replicas, params, hosts):
    m, total = Model(ast, seed, replicas, params, hosts), 0
    for name, a in ast["actors"].items():
        count = replicas if "count" not in a else integer(Instance(m, 0, replicas).value(a["count"], ""))
        for g in range(count):
            i = Instance(m, g, count)
            i.body(a["body"], f"/actors/{name}/body")
            total += i.hashes
    return f"{total & M:016x}"


CASES = ["benchmarks/io500/ior-easy/cases/toy-4-ranks/params.json", "benchmarks/io500/ior-hard/cases/toy-4-ranks/params.json",
         "benchmarks/io500/mdtest-easy/cases/toy-4-ranks/params.json", "benchmarks/io500/mdtest-hard/cases/toy-4-ranks/params.json",
         "checkpointing/dcp-save/cases/toy-6-items/params.json", "checkpointing/dcp-load/cases/mixed-9-items/params.json",
         "input-pipeline/map/file-per-sample/params/smoke.params.json", "model-loading/safetensors-load/params/synthetic.params.json",
         "kvcache/lmcache-shared-fs/cases/sharegpt-chat/writer.params.json", "kvcache/lmcache-shared-fs/cases/sharegpt-chat/reader.params.json",
         "vector-search/faiss-ivf-ondisk/cases/sift1m-ivf1024-pq32/params.json"]


@pytest.mark.skipif(not RUNNER.exists(), reason="no runner binary")
@pytest.mark.parametrize("case", CASES)
def test_the_runners_fingerprint_is_the_documents(case, seed=7, replicas=3, hosts=2):
    file = ROOT / "workloads" / case
    doc = json.loads(file.read_text())
    ast, = (ROOT / "workloads").glob(f"**/{doc['abstract']}.ast.json")
    params = {k: v.get("default", v.get("locked")) for k, v in doc["params"].items() if "default" in v or "locked" in v}
    r = subprocess.run([str(RUNNER), "dry-run", str(ast), "--params-file", str(file), "--seed", str(seed), "--replicas", str(replicas), "--ranks", str(hosts)],
                       capture_output=True, text=True)
    said = re.search(r"^fingerprint ([0-9a-f]{16})", r.stdout, re.M)
    assert said, r.stdout + r.stderr
    assert fingerprint(json.loads(ast.read_text()), seed, replicas, params, hosts) == said[1]
