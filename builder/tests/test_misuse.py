"""The builder's refusals of API misuse: each raises `BuildError` at the call that misuses the
API, naming what was misused, so an author sees the line of the script and never a later
validation error or a Python exception from inside the builder."""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from aeiou import *  # noqa: F401,F403
from aeiou.nodes import BuildError


def _kit():
    """A workload with one dataset of each kind of lookup, a namespace, an input namespace,
    and an open actor body."""
    w = Workload("m")
    P = w.params(n=4, spf=8)
    k = SimpleNamespace(w=w, P=P)
    k.ds = w.dataset("d", pattern="d/{id}", layout="whole", access="map", count=P.n, size=const(10), seed=1)
    k.arr = w.dataset("arr", pattern="a/vectors.bin", layout="array", access="indexed", count=8, size=const(4), slot=4, seed=2)
    k.idx = w.dataset("ix", pattern="i/{id}", layout="whole", access="indexed", count=8, size=const(4), seed=3)
    k.ns = w.namespace("o", pattern="o/{k}", fields={"k": int}, size="as_written", seed=4)
    k.inp = w.namespace("in_", pattern="in/{k}", fields={"k": int}, size=8, seed=5, input=True)
    return k


DECLARATIONS = [
    ("an inventory not a dict", lambda k: k.w.dataset("e", pattern="e/{id}", layout="whole", access="map", count=1, size=const(1), seed=1,
                                                       inventory=["inv.txt"]), "dataset e: inventory is {'name': file, 'entry': bytes}"),
    ("a parameter twice", lambda k: k.w.param("n", 3), "parameter 'n' declared twice"),
    ("an unknown unit", lambda k: k.w.param("q", 3, unit="furlongs"), "parameter q: unknown unit 'furlongs'"),
    ("a formula default", lambda k: k.w.param("q", k.P.n + 1), "parameter q: a default is a scalar, a distribution, or an array of these, not a formula"),
    ("an unparsable divisor", lambda k: k.w.dataset("e", pattern="e/{id div 0}/{id}", layout="whole", access="map", count=1, size=const(1), seed=1),
     "dataset e: pattern `e/{id div 0}/{id}`"),
    ("a bad layout", lambda k: k.w.dataset("e", pattern="e/{id}", layout="flat", access="map", count=1, size=const(1), seed=1),
     "dataset e: layout must be one of whole, chunked, compound, array, got 'flat'"),
    ("a bad access", lambda k: k.w.dataset("e", pattern="e/{id}", layout="whole", access="random", count=1, size=const(1), seed=1),
     "dataset e: access must be one of map, stream, indexed, got 'random'"),
    ("a chunked dataset without chunk", lambda k: k.w.dataset("e", pattern="e/{id}/{k}", layout="chunked", access="map", count=1, size=const(1), seed=1),
     "dataset e: layout `chunked` needs `chunk` (V20)"),
    ("a whole dataset with samples_per_file", lambda k: k.w.dataset("e", pattern="e/{id}", layout="whole", access="map", count=1, size=const(1), seed=1,
                                                                     samples_per_file=2), "dataset e: layout `whole` takes no `samples_per_file` (V20)"),
    ("an array with fields", lambda k: k.w.dataset("e", pattern="e/{id}", layout="array", access="indexed", count=1, size=const(1), seed=1, slot=1),
     "dataset e: an array is one file: its pattern has no fields, got ['id'] (V20)"),
    ("a consumed array", lambda k: k.w.dataset("e", pattern="e/x.bin", layout="array", access="map", count=1, size=const(1), seed=1, slot=1),
     "dataset e: an array is `indexed`: its slots are looked up by position (V21)"),
    ("a chunked pattern without k", lambda k: k.w.dataset("e", pattern="e/{id}", layout="chunked", access="map", count=1, size=const(1), seed=1, chunk=4),
     "dataset e: a `chunked` dataset's pattern fields are ['id', 'k'], got ['id'] (V20)"),
    ("consumed directories by mod", lambda k: k.w.dataset("e", pattern="e/{id mod 4}/{id}", layout="whole", access="map", count=1, size=const(1), seed=1),
     "dataset e: a consumed dataset's directories are `{id div D}` or none, never `mod`"),
    ("a namespace field of a float", lambda k: k.w.namespace("p", pattern="p/{k}", fields={"k": float}, size="as_written", seed=1),
     "namespace p: field k must be int or str"),
    ("a namespace size over another name", lambda k: k.w.namespace("p", pattern="p/{k}", fields={"k": int}, size=k.w.field("j") * 2, seed=1),
     "namespace p: size may reference only its fields and params"),
    ("a name used twice", lambda k: k.w.namespace("d", pattern="q/{k}", fields={"k": int}, size="as_written", seed=1),
     "namespace 'd': name already used"),
    ("a format without a class", lambda k: k.w.dataset("e", pattern="e/{id}", layout="compound", access="stream", count=1, size=const(1), seed=1,
                                                        samples_per_file=1, format={"reader": "x"}), "dataset e: format needs a `class`"),
    ("an unknown format key", lambda k: k.w.dataset("e", pattern="e/{id}", layout="compound", access="stream", count=1, size=const(1), seed=1,
                                                     samples_per_file=1, format={"class": "x", "layout": {}}), "dataset e: unknown format key 'layout'"),
    ("a framing not a dict", lambda k: k.w.dataset("e", pattern="e/{id}", layout="compound", access="stream", count=1, size=const(1), seed=1,
                                                    samples_per_file=1, format={"class": "x", "framing": []}), "dataset e: format framing must be a dict"),
    ("an unknown framing key", lambda k: k.w.dataset("e", pattern="e/{id}", layout="compound", access="stream", count=1, size=const(1), seed=1,
                                                      samples_per_file=1, format={"class": "x", "framing": {"tail": 1}}), "dataset e: unknown framing key 'tail'"),
    ("no columns", lambda k: k.w.dataset("e", pattern="e/{id}", layout="compound", access="stream", count=1, size=const(1), seed=1,
                                          samples_per_file=1, format={"class": "x", "framing": {"columns": []}}), "dataset e: framing columns must be a non-empty list"),
    ("an unknown column key", lambda k: k.w.dataset("e", pattern="e/{id}", layout="compound", access="stream", count=1, size=const(1), seed=1,
                                                     samples_per_file=1, format={"class": "x", "framing": {"columns": [{"width": 1}]}}),
     "dataset e: unknown column key 'width'"),
    ("a negative column weight", lambda k: k.w.dataset("e", pattern="e/{id}", layout="compound", access="stream", count=1, size=const(1), seed=1,
                                                        samples_per_file=1, format={"class": "x", "framing": {"columns": [{"weight": -1}]}}),
     "dataset e: column weight must be a non-negative number"),
    ("column weights short of one", lambda k: k.w.dataset("e", pattern="e/{id}", layout="compound", access="stream", count=1, size=const(1), seed=1,
                                                           samples_per_file=1, format={"class": "x", "framing": {"columns": [{"weight": 0.5}]}}),
     "dataset e: column weights sum to 0.5, not 1"),
    ("a parameter set on P", lambda k: setattr(k.P, "n", 3), "declare parameters with Workload.param() or Workload.params()"),
    ("an undeclared parameter", lambda k: k.P.nope, "no parameter 'nope'; declared: ['n', 'pp', 'spf', 'tp']"),
    ("dirs() of an array", lambda k: k.arr.dirs, "dirs() on array dataset arr: an array is one file"),
    ("file(id) of an array", lambda k: k.arr.file(3), "array dataset arr has one file; call file() with no id"),
    ("file() without an id", lambda k: k.ds.file(), "file() on dataset d needs an id"),
    ("dir() of an array", lambda k: k.arr.dir(0), "dir() on array dataset arr: an array is one file"),
    ("consume() of an indexed dataset", lambda k: k.idx.consume(), "consume() on dataset ix, which is `indexed`"),
]


@pytest.mark.parametrize("what, misuse, why", DECLARATIONS, ids=[c[0] for c in DECLARATIONS])
def test_a_declaration_misused_is_refused_by_name(what, misuse, why):
    k = _kit()
    with pytest.raises((BuildError, AttributeError), match=re.escape(why)):
        misuse(k)


def _choose_none(a):
    with a.choose("arm"):
        pass


def _choose_zero(a):
    with a.choose("arm") as c, c.arm(0):
        a.compute(1)


def _otherwise_alone(a):
    a.otherwise().__enter__()


STATEMENTS = [
    ("a duplicate errno", lambda k, a: a.stat(k.ds.pick(), expect=["ENOENT", "ENOENT"]), "expect: duplicate errno"),
    ("a duplicate flag", lambda k, a: a.open(k.ds.pick(), "RDONLY|RDONLY"), "open: duplicate flag"),
    ("no flags", lambda k, a: a.open(k.ds.pick(), ""), "open: at least one flag"),
    ("a file that is no handle", lambda k, a: a.stat("d/0"), "file: expected a handle (a binding, dataset file/dir, or namespace object), got 'd/0'"),
    ("let of a distribution", lambda k, a: a.let("x", uniform(1, 2)), "let x: bind draw(dist), not the distribution itself"),
    ("a channel twice", lambda k, a: (a.channel("c", 2), a.channel("c", 2)), "channel 'c' already declared"),
    ("a loader over a channel", lambda k, a: (a.channel("c", 2), a.loader("c", workers=1, prefetch=1, batches=1).__enter__()),
     "channel 'c' already declared"),
    ("a put to no channel", lambda k, a: a.put("c", 0), "channel 'c' not declared in this actor"),
    ("a bad barrier group", lambda k, a: a.barrier("Global!"), "barrier group"),
    ("otherwise without when", lambda k, a: _otherwise_alone(a), "otherwise() must directly follow a when() or an answer() block"),
    ("choose without arms", lambda k, a: _choose_none(a), "choose() needs at least one arm"),
    ("choose of zero weight", lambda k, a: _choose_zero(a), "choose: total weight is zero"),
    ("a phase named by a number", lambda k, a: a.phase(3).__enter__(), "phase name must be a string or an expression"),
    ("a trace without its hash", lambda k, a: a.trace("t.jsonl", "abc"), "trace sha256 must be 64 hex digits"),
    ("a write to a container", lambda k, a: a.write(k.ds.pick().container, 4), "write on dataset d: datasets are read-only"),
    ("a write to an input namespace", lambda k, a: a.write(k.inp.object(k=0), 4), "write on input namespace in_: input namespaces are read-only (schema/README.md V14)"),
    ("a read repeat of a word", lambda k, a: a.read(k.ds.pick(), 4, repeat="forever"), "read repeat must be until_eof, a count, or an expression; got 'forever'"),
    ("a write until_eof", lambda k, a: a.write(k.ns.object(k=0), 4, repeat="until_eof"), "write has no until_eof; give a count"),
    ("an lseek whence", lambda k, a: a.lseek(k.ds.pick(), 0, "HOLE"), "lseek whence must be one of ('SET', 'CUR', 'END')"),
    ("an ioctl request", lambda k, a: a.ioctl(k.ds.pick(), "FIOCLEX"), "ioctl request must be one of"),
    ("an fadvise advice", lambda k, a: a.fadvise(k.ds.pick(), "SOON"), "fadvise advice must be one of"),
    ("rmdir of a dataset directory", lambda k, a: a.rmdir(k.ds.dir(0)), "rmdir on dataset d: datasets are read-only"),
    ("a readdir repeat", lambda k, a: a.readdir(k.ds.dir(0), repeat="once"), "readdir repeat is always until_end"),
]


@pytest.mark.parametrize("what, misuse, why", STATEMENTS, ids=[c[0] for c in STATEMENTS])
def test_a_statement_misused_is_refused_by_name(what, misuse, why):
    k = _kit()
    with k.w.actor("x") as a:
        with pytest.raises(BuildError, match=re.escape(why)):
            misuse(k, a)


def test_what_the_misused_forms_build_when_used_right():
    """The forms next to each refusal, built and validated: a single errno, a parameter's
    listing, `count`, channels with put and take, a compute of a distribution, a loop step, a
    repeat inside a loop named `rep`, ftruncate, fallocate with and without a mode, and truncate
    by path (contract 0.14) on a posix namespace, and rmdir."""
    k = _kit()
    assert dir(k.P) == ["n", "pp", "spf", "tp"]       # tp and pp the builder declares (contract 0.32)
    with k.w.actor("x") as a:
        assert a.indices == ()
        a.stat(a.let("p0", k.ds.pick()), expect="ENOENT")
        a.channel("c", 2)
        with a.loop("i", k.ds.count, step=2):
            a.put("c", a.index)
            a.take("c")
            a.compute(a.draw("w", uniform(1, 2)))
        with a.loop("rep", 2):
            a.read(a.let("p1", k.ds.pick()), 4, repeat=3)
        f = a.let("f", k.ns.object(k=0))
        a.open(f, "WRONLY|CREAT")
        a.write(f, 8)
        a.ftruncate(f, 4)
        a.fallocate(f, 8, offset=0)
        a.fallocate(f, 4, offset=0, mode=("KEEP_SIZE", "PUNCH_HOLE"))
        a.close(f)
        a.truncate(f, 2)
        a.mkdir(k.ns.object(k=1))
        a.rmdir(k.ns.object(k=1))
    ast = k.w.build()
    body = ast["actors"]["x"]["body"]
    assert body[0] == {"let": {"name": "p0", "value": {"pick": {"dataset": "d"}}}}
    assert body[1] == {"stat": {"file": {"ref": "p0"}, "expect": ["ENOENT"]}}
    assert body[3]["loop"]["to"] == {"count": "d"} and body[3]["loop"]["step"] == 2
    assert body[3]["loop"]["body"][2] == {"let": {"name": "w", "value": {"draw": {"uniform": {"lo": 1, "hi": 2}}}}}
    assert body[3]["loop"]["body"][3] == {"compute": {"ns": {"ref": "w"}}}
    # the repeat's generated index does not shadow the author's `rep`
    assert body[4]["loop"]["body"][1]["loop"]["index"] == "rep_1"
    assert [next(iter(n)) for n in body[6:]] == ["open", "write", "ftruncate", "fallocate", "fallocate", "close",
                                                 "truncate", "mkdir", "rmdir"]
    assert "mode" not in body[9]["fallocate"] and body[10]["fallocate"]["mode"] == ["KEEP_SIZE", "PUNCH_HOLE"]
    assert body[12]["truncate"]["len"] == 2


def test_a_workload_without_actors_is_refused():
    w = Workload("empty")
    with pytest.raises(BuildError, match="workload empty: no actors"):
        w.build()


def test_a_fallocate_mode_the_kernel_refuses_or_a_truncate_of_a_dataset_is_refused():
    """V29, in the reference checker's words (contract 0.14): a flag the schema does not know,
    a flag twice, PUNCH_HOLE without KEEP_SIZE, two operations, KEEP_SIZE with one that sizes
    the file itself; and a truncate is a changing op (V12)."""
    k = _kit()
    with k.w.actor("x") as a:
        f = a.let("f", k.ns.object(k=0))
        a.open(f, "WRONLY|CREAT")
        for mode, why in [(("HOLE",), "mode flag 'HOLE'"), (("KEEP_SIZE", "KEEP_SIZE"), "a flag twice"),
                          (("PUNCH_HOLE",), "PUNCH_HOLE without KEEP_SIZE: a hole is punched only with KEEP_SIZE \\(V29\\)"),
                          (("ZERO_RANGE", "PUNCH_HOLE"), "ZERO_RANGE and PUNCH_HOLE together"),
                          (("KEEP_SIZE", "INSERT_RANGE"), "INSERT_RANGE with KEEP_SIZE: it takes no other flag")]:
            with pytest.raises(BuildError, match=why):
                a.fallocate(f, 4, mode=mode)
        with pytest.raises(BuildError, match="truncate on dataset d: datasets are read-only"):
            a.truncate(k.ds.pick(), 0)


def test_an_access_is_written_with_its_mode_and_a_mode_access_refuses_is_refused():
    """`access` (contract 0.42, rule V50): `F_OK` by default, the permissions one or a list; F_OK
    with a permission, a mode twice, or a mode `access(2)` lacks refused; the document carries 0.42."""
    k = _kit()
    with k.w.actor("x") as a:
        f = a.let("f", k.ns.object(k=0))
        a.access(f, expect="ENOENT")
        a.access(f, ("R_OK", "W_OK"))
        for mode, why in [(("F_OK", "R_OK"), "F_OK stands alone"), (("R_OK", "R_OK"), "a mode twice"),
                          ("RW_OK", "F_OK, or some of R_OK, W_OK, X_OK"), ((), "F_OK, or some of R_OK, W_OK, X_OK")]:
            with pytest.raises(BuildError, match=why):
                a.access(f, mode)
    ast = k.w.build()
    body = ast["actors"]["x"]["body"]
    assert body[1] == {"access": {"file": {"ref": "f"}, "mode": ["F_OK"], "expect": ["ENOENT"]}}
    assert body[2] == {"access": {"file": {"ref": "f"}, "mode": ["R_OK", "W_OK"]}}
    assert ast["ast"] == "0.42"


def test_a_permute_is_written_and_a_generator_or_literal_v49_refuses_is_refused():
    """`permute` (contract 0.42, rule V49): written with its generator and operands; an unknown
    generator, a literal `n` below 1, or a literal `at` below 0 refused; the document carries 0.42."""
    from aeiou import permute
    k = _kit()
    with k.w.actor("x") as a:
        f = a.let("f", k.ns.object(k=0))
        a.open(f, "WRONLY|CREAT")
        with a.loop("i", 3) as i:
            a.write(f, 4096, offset=4096 * permute("ior_lfsr", n=8, seed=gpu_id + 1, at=i))
        a.close(f)
    for kw, why in [(dict(gen="lcg", n=8, seed=1, at=0), "generator 'lcg'"), (dict(gen="ior_lfsr", n=0, seed=1, at=0), "n 0, not at least 1"),
                    (dict(gen="ior_lfsr", n=8, seed=1, at=-1), "at -1, not at least 0")]:
        gen = kw.pop("gen")
        with pytest.raises(BuildError, match=why):
            permute(gen, **kw)
    ast = k.w.build()
    w = ast["actors"]["x"]["body"][2]["loop"]["body"][0]["write"]
    assert w["offset"]["mul"][1] == {"permute": {"gen": "ior_lfsr", "n": 8, "seed": {"add": [{"actor": "id"}, 1]}, "at": {"index": "i"}}}
    assert ast["ast"] == "0.42"


def test_a_content_reads_the_written_objects_integer_fields():
    """A content's `field(name)` (contract 0.42, V48): the written object's integer field, written
    as `{"field": name}`; a string field, one the namespace lacks, or a field outside a content is
    refused when the document is checked; the document carries 0.42."""
    from aeiou import field
    w = Workload("fw")
    ns = w.namespace("o", pattern="o/{r}.{s}", fields={"r": int, "s": str}, size="as_written", seed=4,
                     content=field("r") * 2**32 + word())
    with w.actor("x") as a:
        f = a.let("f", ns.object(r=gpu_id, s="a"))
        a.open(f, "WRONLY|CREAT")
        a.write(f, 4096)
        a.close(f)
    ast = w.build()
    assert ast["namespaces"]["o"]["content"]["word"] == {"add": [{"mul": [{"field": "r"}, 2**32]}, {"word": {}}]}
    assert ast["ast"] == "0.42"
    with pytest.raises(BuildError, match="field: a field name, not 3"):
        field(3)
    for bad in ("s", "nope"):
        w = Workload(f"fw_{bad}")
        ns = w.namespace("o", pattern="o/{r}.{s}", fields={"r": int, "s": str}, size="as_written", seed=4, content=field(bad))
        with w.actor("x") as a:
            a.write(a.let("f", ns.object(r=0, s="a")), 8)
        with pytest.raises(BuildError, match="integer fields"):
            w.build()
    w = Workload("fw_out")
    ns = w.namespace("o", pattern="o/{r}", fields={"r": int}, size="as_written", seed=4)
    with w.actor("x") as a:
        a.write(a.let("f", ns.object(r=0)), 8, offset=field("r"))
    with pytest.raises(BuildError, match="outside a namespace's `content`"):
        w.build()


def test_a_namespaces_size_is_never_a_distribution():
    """A dataset's `size` takes a distribution and a namespace's never (V4): said where it is
    declared, with the script's line (RC5, 2026-12-30: "{'const': 5000} is not valid under any of
    the given schemas" was all, once the script had ended)."""
    w = Workload("sz")
    w.param("need", kind=Dist)
    w.param("have", lognormal(median=10, sigma=1))
    for size in (const(5000), w.P.need, w.P.have):
        with pytest.raises(BuildError, match="namespace o: `size` is an integer expression over its fields and params, or \"as_written\", never a distribution"):
            w.namespace("o", pattern="o/{k}", fields={"k": int}, size=size, seed=1)
    w.namespace("o", pattern="o/{k}", fields={"k": int}, size=5000, seed=1)


def test_the_references_first_example_builds():
    """The abstract `builder/REFERENCE.md` §1 opens with, as it stands there (RC5, 2026-12-30: it
    used four parameters it never declared and a name it never imported)."""
    text = (Path(__file__).parent.parent / "REFERENCE.md").read_text()
    code = text[text.index("## 1. Writing an abstract"):].split("```python\n", 1)[1].split("```", 1)[0]
    names = {}
    exec(compile(code, "REFERENCE.md", "exec"), names)
    assert names["w"].build()["name"] == "file_per_sample"


def test_a_table_is_written_and_a_lookup_v52_refuses_is_refused():
    """`table` (contract 0.43, rule V52): by band (`from_`) or by key, over a parameter array or a
    list of integers and parameters, its values any arm `when` takes, a distribution among them;
    refused when built: neither or both forms, a bound computed, literal bounds out of order, keys
    repeated, values not one a bound, a miss with no default, a default where none can miss."""
    from aeiou import table, uniform
    k = _kit()
    P = k.w.params(edges=[0, 10, 100])
    with k.w.actor("x") as a:
        with a.loop("i", 3) as i:
            band = a.let("band", table(i * 7, from_=P.edges))
            v = a.let("v", table(i, keys=[0, k.P.n], values=[5, i + 1], default=0))
            n = a.draw("n", table(band, from_=[0, 2], values=[uniform(1, 2), uniform(3, 4)], default=uniform(0, 1)))
            f = a.let("f", k.ns.object(k=i))
            a.open(f, "WRONLY|CREAT")
            a.write(f, v + n + 1)
            a.close(f)
    for kw, why in [(dict(), "one of `from_` and `keys`"), (dict(from_=[1], keys=[1]), "one of `from_` and `keys`"),
                    (dict(from_=[Index("i")]), "an integer literal or a parameter"),
                    (dict(from_=[5, 3]), "not in order, 5 before 3"), (dict(keys=[3, 3], default=0), "not in order, 3 before 3"),
                    (dict(from_=[1, 2], values=[1], default=0), "holds 1 for 2 bounds"),
                    (dict(from_=[1, 2], values=[1, 2]), "`default` needed"), (dict(keys=[1, 2]), "`default` needed"),
                    (dict(from_=[1, 2], default=0), "never misses"), (dict(from_="edges"), "a parameter array or a list")]:
        with pytest.raises(BuildError, match=why):
            table(0, **kw)
    ast = k.w.build()
    body = ast["actors"]["x"]["body"][0]["loop"]["body"]
    assert body[0]["let"]["value"] == {"table": {"at": {"mul": [{"index": "i"}, 7]}, "from": "edges"}}
    assert body[1]["let"]["value"] == {"table": {"at": {"index": "i"}, "keys": [0, {"param": "n"}], "values": [5, {"add": [{"index": "i"}, 1]}],
                                                 "else": 0}}
    assert ast["ast"] == "0.43"
