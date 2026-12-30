"""Builder tests: every abstract builds and validates; committed ASTs match; construction-time
errors fire; the hermetic harness denies what it should; build-twice agrees."""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
BUILDER = HERE.parent
ROOT = BUILDER.parent
WORKLOADS = ROOT / "workloads"


def ast_path(name):
    """The committed AST `name`, wherever its mechanism lives under workloads/ (DESIGN_REVIEW.md §3.66)."""
    return next(WORKLOADS.rglob(f"{name}.ast.json"))


# a kit's scripts and a class's shared modules (`lib/`, A5) are not abstracts
ABSTRACTS = sorted(p for p in WORKLOADS.rglob("*.py") if not {"kit", "lib"} & set(p.relative_to(WORKLOADS).parts))
sys.path.insert(0, str(BUILDER))

from aeiou import *  # noqa: E402
from aeiou import emit, cli  # noqa: E402
from aeiou.validate import validate, op_counts  # noqa: E402


def build_script(path):
    return {wl.name: wl.build() for wl in cli._run_script(path)}


@pytest.mark.parametrize("script", ABSTRACTS, ids=[p.stem for p in ABSTRACTS])
def test_abstract_builds_and_matches_committed(script):
    asts = build_script(script)
    assert asts, "script made no Workload"
    for name, ast in asts.items():
        validate(ast, name)                                   # schema + semantic rules
        assert op_counts(ast)
        committed = script.parent / f"{name}.ast.json"
        assert committed.exists(), f"{committed} missing: run `aeiou-build {script}`"
        assert emit.sha256(emit.load(committed)) == emit.sha256(ast), \
            f"{name}: committed AST differs from the builder's output; regenerate and review the diff"


def test_canonical_form_matches_check_py():
    """The builder's canonical bytes are the reference checker's."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("chk", ROOT / "schema" / "check.py")
    chk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chk)
    ast = emit.load(ast_path("file_per_sample"))
    assert chk.canonical(ast) == emit.canonical(ast)


def test_on_disk_form_round_trips():
    for script in ABSTRACTS:
        for name, ast in build_script(script).items():
            text = emit.render(ast, {"ast_sha256": emit.sha256(ast)})
            back = json.loads(text)
            assert emit.sha256(back) == emit.sha256(ast), name
            assert list(back)[-1] == "provenance" and list(back)[:2] == ["ast", "name"], name


# ---- construction-time discipline ----

def _wl():
    w = Workload("t")
    P = w.params(n=10, xfer=1 * MiB)
    ds = w.dataset("d", pattern="d/{id:06}", layout="whole", access="map", count=1000, size=const(1 * MiB), seed=1)
    return w, P, ds


def test_python_control_flow_over_symbolic_values_is_refused():
    w, P, ds = _wl()
    with pytest.raises(TypeError, match="cannot be iterated"):
        for _ in P.n:
            pass
    with pytest.raises(TypeError, match="no truth value"):
        if P.n > 3:
            pass
    with pytest.raises(TypeError, match="symbolic"):
        range(P.n)
    with pytest.raises(TypeError, match="ceil_div"):
        P.n / 2
    # an f-string held the repr, and every iteration of a loop wrote one file (RC2)
    ns = w.namespace("runs", pattern="runs/{r}", fields={"r": "str"}, size=1, seed=1)
    with w.actor("text") as a:
        with a.loop("i", 3) as i:
            for make in (lambda: ns.object(r=f"run{i}"), lambda: ns.object(r=f"run{i:04}"), lambda: ns.object(r="run%s" % i),
                         lambda: a.phase(f"step {i}").__enter__(), lambda: str(P.n)):
                with pytest.raises(TypeError, match="no text at build time"):
                    make()
            assert repr(i) == "<Index {'index': 'i'}>"


def test_callables_and_foreign_objects_do_not_enter_nodes():
    w, P, ds = _wl()
    with w.actor("a") as a:
        f = a.let("f", ds.pick())
        with pytest.raises(BuildError, match="callables"):
            a.read(f, lambda: 5)
        with pytest.raises(BuildError, match="cannot use"):
            a.read(f, object())


def test_at_rule_at_construction():
    w, P, ds = _wl()
    w.param("gap", uniform(1, 5))
    w.param("bad", uniform(0, 5))
    with w.actor("a") as a:
        with a.loop("r", P.n) as r:
            d = a.draw("d", P.gap)
            a.let("x", when(d <= r, a.ref("x").at(r - d), 0))          # ok: d >= 1
            a.let("y", when(True, a.ref("y").at(r - 1), 0))            # ok: literal
            with pytest.raises(BuildError, match="provably >= 1"):
                a.let("z", a.ref("z").at(r))
            with pytest.raises(BuildError, match="provably >= 1"):
                e = a.draw("e", P.bad)
                a.let("z", a.ref("z").at(r - e))
            with pytest.raises(BuildError, match="provably >= 1"):
                a.let("z", a.ref("z").at(r + 1))
        with pytest.raises(BuildError, match="outside any loop"):
            a.let("q", a.ref("q").at(0))


def test_a_required_parameter_in_an_at_offset_is_judged_when_given():
    """Contract 0.13 (DESIGN_REVIEW.md §3.78): rule V3 can prove nothing of a required parameter
    until a value is given, so a document that draws an `at` offset from one passes, at
    construction and in check.py, and the value given is judged as any other's: by
    `aeiou-params check` and `lock` (`given_rules`) and by the runner's `check_given`. A
    parameter with a default is still judged on it."""
    import copy
    from aeiou import params as AP
    from aeiou.validate import _load
    _, check = _load()
    w, P, ds = _wl()
    w.param("gap", kind=Dist)
    with w.actor("a") as a:
        with a.loop("r", P.n) as r:
            d = a.draw("d", P.gap)
            a.let("x", when(d <= r, a.ref("x").at(r - d), 0))
            a.stat(ds.file(a.ref("x")))
    ast = w.build()
    assert ast["ast"] == "0.40"  # a draw: `sites: "binding"` (contract 0.40)
    assert ast["params"]["gap"] == {"kind": "dist"}
    assert not check.Check(copy.deepcopy(ast), "t").run()
    assert AP.given_rules(ast, {}) == []                                   # a fragment that leaves it to another
    assert AP.given_rules(ast, {"gap": {"uniform": {"lo": 1, "hi": 5}}}) == []
    e = AP.given_rules(ast, {"gap": {"uniform": {"lo": 0, "hi": 5}}})
    assert len(e) == 1 and "`x @` names a binding of this loop body" in e[0] and "provably >= 1" in e[0], e
    w, P, ds = _wl()
    w.param("gap", uniform(0, 5))
    with w.actor("a") as a:
        with a.loop("r", P.n) as r:
            d = a.draw("d", P.gap)
            with pytest.raises(BuildError, match="provably >= 1"):
                a.let("x", when(d <= r, a.ref("x").at(r - d), 0))
    doc = copy.deepcopy(ast)
    doc["params"]["gap"] = {"default": {"uniform": {"lo": 0, "hi": 5}}}
    assert any("provably >= 1" in x for x in check.Check(doc, "t").run())


def test_at_rule_offset_may_be_an_expression_provably_at_least_one():
    """Contract 0.5 (DESIGN_REVIEW.md §3.57): the offset may be `add` of a term >= 1 and a
    term >= 0, where `mod` (Euclidean in the runner), a loop index whose start is not below
    zero, a literal, and a draw with min >= 0 are >= 0. The rule covers every binding of the
    same loop body, earlier ones included, and both validators (the builder's at construction
    and `schema/check.py` at build) agree."""
    w, P, ds = _wl()
    w.param("gap", uniform(1, 5))
    w.param("bad", uniform(0, 5))
    with w.actor("a") as a:
        with a.loop("r", P.n) as r:
            d = a.draw("d", P.gap)
            kp = a.draw("kp", P.bad)
            a.let("x", when(d <= r, a.ref("x").at(r - (r % d + 1)), 0))   # the per-round draw: r − (r mod d + 1)
            a.let("x2", when(True, a.ref("x2").at(r - (r + d)), 0))       # an index (start 0) plus a draw >= 1
            a.let("x3", when(True, a.ref("x3").at(r - (kp + 1)), 0))      # a draw >= 0 plus a literal >= 1
            a.let("x4", when(d <= r, a.ref("kp").at(r - (r % d + 1)), 0))  # an earlier binding of this body, stepping back: fine
            with pytest.raises(BuildError, match="provably >= 1"):
                a.let("z", when(True, a.ref("z").at(r - (r % d)), 0))     # >= 0 only
            with pytest.raises(BuildError, match="provably >= 1"):
                a.let("z", when(True, a.ref("z").at(r - (kp + kp)), 0))
            with pytest.raises(BuildError, match="provably >= 1"):
                a.let("z", when(True, a.ref("z").at(r - d * 2), 0))       # `mul` is not a form the rule knows
            with pytest.raises(BuildError, match="binding of this loop body"):
                a.let("z", a.ref("kp").at(r + 1))                         # an earlier binding of this body, looking ahead
            with a.loop("j", P.n, start=-2) as j:
                with pytest.raises(BuildError, match="provably >= 1"):
                    a.let("z", when(True, a.ref("z").at(j - (j + 1)), 0))  # an index that may be negative
            with a.loop("k", P.n, start=d) as k:
                a.let("ok", when(True, a.ref("ok").at(k - (k + 1)), 0))    # a start provably >= 0 (here >= 1)
            with a.loop("m", P.n) as m:
                a.let("ok2", a.ref("kp").at(m + 1))                        # a binding of an enclosing body is free
    w.build()


def test_as_written_until_eof_needs_the_creating_handle():
    w, P, ds = _wl()
    ns = w.namespace("o", pattern="o/{k}", fields={"k": int}, size="as_written", seed=2)
    with w.actor("a") as a:
        with a.loop("k", P.n) as k:
            c = a.let("c", ns.object(k=k))
            a.open(c, "WRONLY|CREAT")
            a.write(c, P.xfer)
            a.close(c)
            a.open(c, "RDONLY")
            a.read(c, P.xfer, repeat="until_eof")                      # same binding: ok
            other = a.let("other", ns.object(k=k))
            with pytest.raises(BuildError, match="as_written"):
                a.read(other, P.xfer, repeat="until_eof")
    w.build()


def test_misc_construction_errors():
    w, P, ds = _wl()
    with pytest.raises(BuildError, match="reserved"):
        w.param("gpus", 4)
    with pytest.raises(BuildError, match="unknown flag"):
        with w.actor("a") as a:
            a.open(ds.file(0), "RDONLY|BOGUS")
    w, P, ds = _wl()
    with w.actor("a") as a:
        with pytest.raises(BuildError, match="no loop index"):
            with a.every(5):
                pass
        with a.loop("i", P.n):
            with pytest.raises(BuildError, match="shadows"):
                with a.loop("i", P.n):
                    pass
        with pytest.raises(BuildError, match="not declared"):
            a.take("nope")
        with pytest.raises(BuildError, match="errno"):
            a.stat(ds.file(0), expect=["nope"])
    ns = w.namespace("o", pattern="o/{k}", fields={"k": int}, size=0, seed=2)
    with pytest.raises(BuildError, match="fields"):
        ns.object(j=1)
    with pytest.raises(BuildError, match="pattern fields"):
        w.namespace("p", pattern="p/{k}/{j}", fields={"k": int}, size=0, seed=2)


def test_integer_repeat_becomes_a_loop_and_lint_catches_unrolling():
    w, P, ds = _wl()
    with w.actor("a") as a:
        f = a.let("f", ds.file(0))
        a.read(f, P.xfer, repeat=P.n)
    ast = w.build()
    node = ast["actors"]["a"]["body"][1]
    assert "loop" in node and node["loop"]["index"] == "rep" and node["loop"]["to"] == {"param": "n"}
    assert "read" in node["loop"]["body"][0]

    w, P, ds = _wl()
    with w.actor("a") as a:
        f = a.let("f", ds.file(0))
        for _ in range(3):                                            # hand-unrolled
            a.read(f, P.xfer)
    with pytest.raises(BuildError, match="hand-unrolled"):
        w.build()
    w.lint = False
    w.build()


def test_validator_catches_what_construction_cannot():
    w, P, ds = _wl()
    with w.actor("a") as a:
        a.let("f", ds.consume())                                      # consume outside any loop (V6)
    with pytest.raises(BuildError, match="consume"):
        w.build()
    w, P, ds = _wl()
    with w.actor("a") as a:
        with a.loop("i", P.n):
            a.let("x", a.ref("never_bound"))                          # unresolved forward reference (V1)
    with pytest.raises(BuildError, match="never_bound"):
        w.build()


def test_datasets_are_read_only_and_names_are_reserved():
    w, P, ds = _wl()
    with w.actor("a") as a:
        f = a.let("f", ds.file(0))
        a.open(f, "RDONLY")
        with pytest.raises(BuildError, match="read-only"):
            a.open(f, "WRONLY|CREAT")
        with pytest.raises(BuildError, match="read-only"):
            a.write(f, 1)
        with pytest.raises(BuildError, match="read-only"):
            a.unlink(ds.pick())
        with pytest.raises(BuildError, match="read-only"):
            a.rename(ds.file(1), ds.file(2))
    with pytest.raises(BuildError, match="reserved"):
        w.dataset("m", pattern="m/.aeiou-{id}", layout="whole", access="map", count=1, size=const(1), seed=1)
    with pytest.raises(BuildError, match="reserved"):
        w.namespace("n", pattern="x/.aeiou-dataset.json/{k}", fields={"k": int}, size=0, seed=1)
    with pytest.raises(BuildError, match="shares root"):
        w.dataset("d2", pattern="d/other_{id:06}", layout="whole", access="map", count=1, size=const(1), seed=1)
    with pytest.raises(BuildError, match="inside dataset"):
        w.namespace("n2", pattern="d/out/{k}", fields={"k": int}, size=0, seed=1)
    with pytest.raises(BuildError, match="are nested"):                          # either way round
        w.dataset("d3", pattern="d/sub/f_{id:06}", layout="whole", access="map", count=1, size=const(1), seed=1)
    with pytest.raises(BuildError, match="are nested"):
        w.dataset("d4", pattern="top_{id:06}", layout="whole", access="map", count=1, size=const(1), seed=1)
    w.namespace("ok", pattern="dd/{k}", fields={"k": int}, size=0, seed=1)      # `dd/` is not under `d/`


def test_check_py_enforces_v12_v13_on_a_hand_written_ast():
    """The reference checker, not only the builder, refuses these."""
    import copy
    from aeiou.validate import _load
    _, check = _load()
    base = emit.load(ast_path("faiss_ivf_ondisk"))
    ast = copy.deepcopy(base)
    ast["actors"]["gpu"]["body"][5]["open"]["flags"] = ["RDWR"]
    assert any("V12" in e for e in check.Check(ast, "x").run())
    ast = copy.deepcopy(base)
    ast["datasets"]["lists"]["pattern"] = "ivf/.aeiou-lists.bin"
    assert any("V13" in e for e in check.Check(ast, "x").run())
    ast = copy.deepcopy(base)
    ast["datasets"]["lists2"] = copy.deepcopy(ast["datasets"]["lists"])
    assert any("shares root" in e for e in check.Check(ast, "x").run())
    assert not check.Check(copy.deepcopy(base), "x").run()


def test_an_inventory_is_a_constant_name_in_a_consumed_datasets_root():
    """Contract 0.9 (DESIGN_REVIEW.md §3.73): V22 in the builder and in check.py alike."""
    import copy
    from aeiou.validate import _load
    w = Workload("t")
    P = w.params(entry=24)

    def ds(name, pattern, access="map", inv="inventory.txt"):
        return w.dataset(name, pattern=pattern, layout="whole", access=access, count=10, size=const(1), seed=1,
                         inventory={"name": inv, "entry": P.entry})
    with pytest.raises(BuildError, match="only a consumed dataset"):
        ds("a", "a/{id}", access="indexed")
    with pytest.raises(BuildError, match="not a file name"):
        ds("b", "b/{id}", inv="x/list.txt")
    with pytest.raises(BuildError, match="reserved"):
        ds("c", "c/{id}", inv=".aeiou-list")
    with pytest.raises(BuildError, match="can produce"):
        ds("e", "e/f_{id:04}.jpg", inv="f_0012.jpg")
    with pytest.raises(BuildError, match="declares none"):
        w.dataset("plain", pattern="p/{id}", layout="whole", access="map", count=1, size=const(1), seed=1).inventory()
    train = ds("train", "train/{id div 1300:05}/img_{id:09}.jpg")
    with w.actor("gpu") as g:
        inv = g.let("inv", train.inventory())
        g.open(inv, "RDONLY")
        g.read(inv, 1 * MiB, repeat="until_eof")
        with pytest.raises(BuildError, match="read-only"):
            g.write(inv, 1)
        g.close(inv)
    ast = w.build()
    assert ast["ast"] == "0.36"
    assert ast["datasets"]["train"]["inventory"] == {"name": "inventory.txt", "entry": {"param": "entry"}}
    assert ast["actors"]["gpu"]["body"][0]["let"]["value"] == {"inventory": "train"}
    _, check = _load()
    assert not check.Check(copy.deepcopy(ast), "x").run()
    for mutate, needle in [
        (lambda a: a["datasets"]["train"].__setitem__("access", "indexed"), "only a consumed dataset"),
        (lambda a: a["datasets"]["train"]["inventory"].__setitem__("name", "01234"), "can produce in the dataset's root (V22)"),
        (lambda a: a["datasets"]["train"]["inventory"].__setitem__("name", ".aeiou-x"), "V13"),
        (lambda a: a["datasets"]["train"]["inventory"].__setitem__("name", "a/b"), "not a file name"),
        (lambda a: a["datasets"]["train"].pop("inventory"), "which declares none (V22)"),
    ]:
        bad = copy.deepcopy(ast)
        mutate(bad)
        assert any(needle in e for e in check.Check(bad, "x").run()), needle


def test_a_parameter_is_required_scale_or_storage_reported():
    """Contract 0.11 (DESIGN_REVIEW.md §3.78): a required parameter declares its kind and has no
    default; `scale` marks what a submission sizes; `st_blksize(of=…)` is a value the storage
    reports, its fallback the default the checks judge. The emitted AST passes check.py and the
    JSON Schema, and both refuse a source of no declared dataset (V28)."""
    import copy
    import jsonschema
    from aeiou.validate import _load
    w = Workload("t")
    w.param("batch", kind=int, unit="count")
    w.param("step_time", kind=Dist, unit="ns")
    w.param("sizes", kind=list[int])
    w.param("samples", 1000, scale=True)
    w.param("files_per_directory", kind=int)
    w.param("hdr_read", st_blksize(of="train", fallback=1 * MiB), unit="bytes")
    for bad, needle in [(dict(), "a default, or, for a required parameter, its kind"),
                        (dict(default=3, kind=int), "takes its kind from it"),
                        (dict(kind=dict), "kind is int, float, bool, str, Dist"),
                        (dict(kind=list[list]), "an array's kind is list[int]")]:
        with pytest.raises(BuildError, match=re.escape(needle)):
            w.param("x_" + str(len(needle)), **bad)
    with pytest.raises(BuildError, match="the fallback is a positive byte count"):
        st_blksize(of="train", fallback=0)
    train = w.dataset("train", pattern="train/{id div files_per_directory:05}/f_{id:09}", layout="whole", access="map",
                      count=w.P.samples, size=const(4096), seed=1)
    with w.actor("gpu") as g:
        with g.loop("s", w.P.batch):
            f = g.let("f", train.consume())
            g.open(f, "RDONLY"); g.read(f, w.P.hdr_read, repeat="until_eof"); g.close(f)
        g.compute(g.draw("step", w.P.step_time))
    ast = w.build()
    assert ast["ast"] == "0.40"  # a draw: `sites: "binding"` (contract 0.40)
    assert ast["params"]["batch"] == {"kind": "int", "unit": "count"}
    assert ast["params"]["step_time"] == {"kind": "dist", "unit": "ns"}
    assert ast["params"]["sizes"] == {"kind": "array", "items": "int"}
    assert ast["params"]["samples"] == {"default": 1000, "scale": True}
    assert ast["params"]["hdr_read"]["default"] == {"from": "st_blksize", "of": "train", "fallback": 1 * MiB}
    assert ast["actors"]["gpu"]["body"][-2] == {"let": {"name": "step", "value": {"draw": {"param": "step_time"}}}}, "a required dist is drawn"
    schema, check = _load()
    jsonschema.Draft202012Validator(schema).validate(ast)
    assert not check.Check(copy.deepcopy(ast), "x").run()
    bad = copy.deepcopy(ast)
    bad["params"]["hdr_read"]["default"]["of"] = "nope"
    assert check.Check(bad, "x").run() == ["x: params/hdr_read/default/of: `nope` is not a declared dataset or namespace (V28)"]
    w2 = Workload("t2")
    w2.param("b", st_blksize(of="nope", fallback=4096))
    with w2.actor("gpu") as g:
        g.compute(1)
    with pytest.raises(BuildError, match=re.escape("st_blksize(of='nope') names no declared dataset or namespace (V28)")):
        w2.build()


def test_a_storage_reported_value_may_name_a_namespace():
    """Contract 0.12 (DESIGN_REVIEW.md §3.78): `st_blksize(of=…)` may name a namespace, whose
    storage the runner probes; a name declared as neither is refused by the builder and by
    check.py (V28), and one declared as both by check.py (the builder refuses the second
    declaration)."""
    import copy
    from aeiou.validate import _load
    w = Workload("t")
    w.param("buf", st_blksize(of="out", fallback=1 * MiB), unit="bytes")
    out = w.namespace("out", pattern="out/o{n}", fields={"n": int}, size="as_written", seed=7)
    with w.actor("gpu") as g:
        o = g.let("o", out.object(n=0))
        g.open(o, "WRONLY|CREAT|TRUNC"); g.write(o, w.P.buf); g.close(o)
    ast = w.build()
    assert ast["ast"] == "0.36"
    assert ast["params"]["buf"]["default"] == {"from": "st_blksize", "of": "out", "fallback": 1 * MiB}
    _, check = _load()
    assert not check.Check(copy.deepcopy(ast), "x").run()
    with pytest.raises(BuildError, match=re.escape("dataset 'out': name already used")):
        w.dataset("out", pattern="d/f{id}", layout="whole", access="indexed", count=1, size=const(1), seed=1)
    both = copy.deepcopy(ast)
    both["datasets"] = {"out": {"layout": "whole", "access": "indexed", "pattern": "d/f{id}", "count": 1, "size": {"const": 1}, "seed": 1}}
    assert check.Check(both, "x").run() == ["x: params/buf/default/of: `out` is both a dataset and a namespace (V28)"]
    w2 = Workload("t2")
    w2.param("b", st_blksize(of="nope", fallback=4096))
    with w2.actor("gpu") as g:
        g.compute(1)
    with pytest.raises(BuildError, match=re.escape("st_blksize(of='nope') names no declared dataset or namespace (V28)")):
        w2.build()


def test_a_divisor_is_a_declared_integer_parameter():
    """Contract 0.10 (DESIGN_REVIEW.md §3.75): V23 in the builder and in check.py alike, and the
    Python port binds a divisor as the runner does, so the resolved definition names the width."""
    import copy
    from aeiou.validate import _load
    from aeiou.pattern import Pattern
    from aeiou.datagen import resolved_dataset
    w = Workload("t")
    P = w.params(files_per_directory=1300, ratio=0.5)
    with pytest.raises(BuildError, match="divisor `width` is not a declared parameter"):
        w.dataset("a", pattern="a/{id div width}/f_{id}", layout="whole", access="map", count=10, size=const(1), seed=1)
    with pytest.raises(BuildError, match="whose kind is not an integer"):
        w.dataset("b", pattern="b/{id div ratio}/f_{id}", layout="whole", access="map", count=10, size=const(1), seed=1)
    train = w.dataset("train", pattern="train/{id div files_per_directory:05}/img_{id:09}.jpg", layout="whole",
                      access="map", count=5000, size=const(1), seed=1)
    with w.actor("gpu") as g:
        with g.loop("d", train.dirs) as d:
            g.stat(g.let("dh", train.dir(d)))
    ast = w.build()
    assert ast["datasets"]["train"]["pattern"] == "train/{id div files_per_directory:05}/img_{id:09}.jpg"
    _, check = _load()
    assert not check.Check(copy.deepcopy(ast), "x").run()
    for mutate, needle in [
        (lambda a: a["params"].pop("files_per_directory"), "divisor `files_per_directory` is not a declared parameter (V23)"),
        (lambda a: a["params"]["files_per_directory"].__setitem__("default", 2.5), "whose kind is not an integer (V23)"),
    ]:
        bad = copy.deepcopy(ast)
        mutate(bad)
        assert any(needle in e for e in check.Check(bad, "x").run()), needle
    p = Pattern(ast["datasets"]["train"]["pattern"])
    assert p.params() == ["files_per_directory"]
    with pytest.raises(ValueError, match="not bound"):
        p.format(id=1)
    assert p.bind({"files_per_directory": 4096}).format(id=4096) == "train/00001/img_000004096.jpg"
    with pytest.raises(ValueError, match="positive divisor"):
        p.bind({"files_per_directory": 0})
    assert resolved_dataset(ast, "train", {"files_per_directory": 1300})["pattern"] == "train/{id div 1300:05}/img_{id:09}.jpg"


def test_a_sub_actor_positions_its_ops_on_an_inherited_handle():
    """V24 (2026-10-14) in check.py as in the runner's validator: in a `parallel` or `loader`
    body, a read or write without an offset, or an lseek, names a handle the body opened."""
    import copy
    from aeiou.validate import _load
    _, check = _load()
    f = {"file": {"dataset": "d", "id": 0}}
    ast = {"ast": "0.36", "name": "t",
           "datasets": {"d": {"pattern": "d/f{id}", "layout": "whole", "access": "indexed", "count": 1,
                              "size": {"const": 4096}, "seed": 1}},
           "actors": {"gpu": {"body": [
               {"open": {"file": f, "flags": ["RDONLY"]}},
               {"parallel": {"index": "p", "width": 2, "body": [
                   {"read": {"file": f, "len": 512, "offset": 0}},
                   {"open": {"file": f, "flags": ["RDONLY"]}},
                   {"lseek": {"file": f, "offset": 512, "whence": "SET"}},
                   {"read": {"file": f, "len": 512}},
                   {"close": {"file": f}}]}},
               {"read": {"file": f, "len": 512}},
               {"close": {"file": f}}]}}}
    assert not check.Check(copy.deepcopy(ast), "x").run()
    body = lambda a: a["actors"]["gpu"]["body"][1]["parallel"]["body"]
    for mutate, needle in [
        (lambda a: body(a)[0]["read"].pop("offset"), "parallel/body/0/read/file: read that uses the file position"),
        (lambda a: body(a).insert(0, {"lseek": {"file": f, "offset": 0, "whence": "SET"}}), "lseek that uses the file position"),
        (lambda a: body(a).pop(1), "lseek that uses the file position"),
        # an inner fork shares what the outer body opened
        (lambda a: body(a).insert(4, {"parallel": {"index": "q", "width": 2, "body": [{"read": {"file": f, "len": 1}}]}}),
         "parallel/body/4/parallel/body/0/read/file"),
    ]:
        bad = copy.deepcopy(ast)
        mutate(bad)
        errs = check.Check(bad, "x").run()
        assert any(needle in e and "(V24)" in e for e in errs), (needle, errs)
    # a timeline's lanes share what the actor opened before it (2026-12-30, RC5)
    tl = lambda *nodes: {"timeline": {"name": "tl", "body": list(nodes)}}
    lanes = copy.deepcopy(ast)
    lanes["actors"]["gpu"]["body"][1] = tl({"read": {"file": f, "len": 512, "offset": 0}})
    assert not check.Check(copy.deepcopy(lanes), "x").run()
    lanes["actors"]["gpu"]["body"][1] = tl({"read": {"file": f, "len": 512}})
    errs = check.Check(lanes, "x").run()
    assert any("timeline/body/0/read/file: read that uses the file position" in e and "(V24)" in e for e in errs), errs


# ---- the harness ----

def _run_cli(args, cwd=BUILDER):
    env = {**os.environ, "PYTHONPATH": str(BUILDER)}
    return subprocess.run([sys.executable, "-m", "aeiou.cli", *map(str, args)],
                          capture_output=True, text=True, cwd=str(cwd), env=env)


def test_hermetic_build_twice(tmp_path):
    script = ast_path("lmcache_shared_fs").parent / "lmcache_shared_fs.py"
    r = _run_cli(["--hermetic", "--twice", "-o", tmp_path, script])
    assert r.returncode == 0, r.stderr
    out = emit.load(tmp_path / "lmcache_shared_fs.ast.json")
    assert out["provenance"]["built_twice_identical"] is True
    assert out["provenance"]["ast_sha256"] == emit.sha256(out)
    assert out["provenance"]["generator"]["script"] == "lmcache_shared_fs.py"


@pytest.mark.parametrize("poison, needle", [
    ("import random\nn = random.randint(1, 9)", "random.randint"),
    ("import time\nt = time.time()", "time.time"),
    ("import os\nb = os.urandom(4)", "os.urandom"),
    ("import uuid\nu = uuid.uuid4()", "uuid.uuid4"),
    ("import datetime\nd = datetime.datetime.now()", "datetime.now"),
    ("import socket\nsock = socket.socket()", "socket"),
    ("import subprocess\nsubprocess.run(['true'])", "subprocess"),
    ("open('/etc/hostname').read()", "denied"),
    ("open('leak.txt', 'w').write('x')", "write"),
])
def test_hermetic_denies(tmp_path, poison, needle):
    script = tmp_path / "poisoned.py"
    script.write_text("from aeiou import Workload, const\n" + poison + "\n"
                      "w = Workload('p')\nP = w.params(n=3)\n"
                      "ds = w.dataset('d', pattern='d/{id}', layout='whole', access='map', count=10, size=const(1), seed=1)\n"
                      "with w.actor('a') as a:\n"
                      "    with a.loop('i', P.n):\n"
                      "        a.stat(a.let('f', ds.pick()))\n")
    r = _run_cli(["--hermetic", "-o", tmp_path, script])
    assert r.returncode == 1
    assert needle in r.stderr, r.stderr
    assert not (tmp_path / "p.ast.json").exists()
    # the same script builds without --hermetic (the poison is inert), so the harness is what refused it;
    # run it from tmp_path so the write poison's relative path lands there, not in the repo
    r = _run_cli(["-o", tmp_path, script], cwd=tmp_path)
    assert r.returncode == 0, r.stderr


def _class_tree(tmp_path, lib_body):
    """A class with a shared module and two mechanisms: `CLASS/lib/shared.py`, `CLASS/m/m.py`
    importing it, and `CLASS/other/secret.py`, which no script may read."""
    cls = tmp_path / "cls"
    (cls / "lib").mkdir(parents=True)
    (cls / "m").mkdir()
    (cls / "other").mkdir()
    (cls / "lib" / "shared.py").write_text(lib_body)
    (cls / "other" / "secret.py").write_text("X = 1\n")
    return cls


_SHARED = ("from aeiou import const\n\n\n"
           "def stats(actor, data, n):\n"
           "    with actor.loop('i', n):\n"
           "        actor.stat(actor.let('f', data.pick()))\n")
_USER = ("from aeiou import Workload, const\n"
         "from shared import stats\n"
         "w = Workload('m')\nP = w.params(n=3)\n"
         "ds = w.dataset('d', pattern='d/{id}', layout='whole', access='map', count=10, size=const(1), seed=1)\n"
         "with w.actor('a') as a:\n"
         "    stats(a, ds, P.n)\n")


def test_each_script_sees_its_own_class_s_shared_modules(tmp_path):
    """Two classes, each with a `lib/common.py` of its own, built by one command: the second script was
    given the first class's module, with no word of it, and wrote another abstract (RC4). A class with
    no such module has none either."""
    body = ("from aeiou import Workload, const\nfrom common import N\nw = Workload('%s')\n"
            "ds = w.dataset('d', pattern='d/{id}', layout='whole', access='map', count=N, size=const(1), seed=1)\n"
            "with w.actor('a') as a:\n    a.stat(a.let('f', ds.pick()))\n")
    for cls, n in (("a", 1), ("b", 2), ("c", None)):
        (tmp_path / cls / "m").mkdir(parents=True)
        (tmp_path / cls / "m" / f"s_{cls}.py").write_text(body % f"s_{cls}")
        if n:
            (tmp_path / cls / "lib").mkdir()
            (tmp_path / cls / "lib" / "common.py").write_text(f"N = {n}\n")
    a, b, c = (tmp_path / x / "m" / f"s_{x}.py" for x in "abc")
    for i, order in enumerate([(a, b, c), (b, a, c)]):
        out = tmp_path / f"out{i}"
        r = _run_cli(["-o", out, *order])
        got = {f.name: emit.load(f)["datasets"]["d"]["count"] for f in out.iterdir()}
        assert got == {"s_a.ast.json": 1, "s_b.ast.json": 2}, (got, r.stderr)
        assert r.returncode == 1 and "FAIL s_c.py: ModuleNotFoundError" in r.stderr and "common" in r.stderr, r.stderr


@pytest.mark.parametrize("flags", [(), ("--hermetic",), ("--check",)])
def test_a_script_that_exits_is_a_failure_and_the_others_are_built(tmp_path, flags):
    """`sys.exit(0)` in a script ended the whole command with status 0, the scripts after it unbuilt and
    `--check` as good as passed (RC4)."""
    exits = {"none": "sys.exit()", "zero": "sys.exit(0)", "text": "sys.exit('my own check failed')"}
    for name, how in exits.items():
        (tmp_path / f"{name}.py").write_text(f"import sys\n{how}\n")
    good = tmp_path / "good.py"
    good.write_text("from aeiou import Workload, const\nw = Workload('good')\n"
                    "ds = w.dataset('d', pattern='d/{id}', layout='whole', access='map', count=1, size=const(1), seed=1)\n"
                    "with w.actor('a') as a:\n    a.stat(a.let('f', ds.pick()))\n")
    if "--check" in flags:
        assert _run_cli([good]).returncode == 0
    r = _run_cli([*flags, *(tmp_path / f"{n}.py" for n in exits), good])
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert "good.ast.json" in r.stdout, r.stderr
    said = [line for line in r.stderr.splitlines() if line.startswith("FAIL ")]
    assert said == ["FAIL none.py: line 2: the script exited (sys.exit), so nothing it made is written",
                    "FAIL zero.py: line 2: the script exited (sys.exit: 0), so nothing it made is written",
                    "FAIL text.py: line 2: the script exited (sys.exit: my own check failed), so nothing it made is written"], r.stderr


@pytest.mark.parametrize("flags", [(), ("--hermetic",), ("--twice",)])
def test_a_failed_script_is_one_line_with_the_author_s_line(tmp_path, flags):
    """A builder's error named no line of the script, and a child's exception was twelve lines of the
    tool's own traceback where the page promises one (RC4)."""
    cls = _class_tree(tmp_path, "def deep(actor, f):\n    actor.open(f, 'RDNLY')\n")
    head = ("from aeiou import Workload, const\nfrom shared import deep\nw = Workload('w')\nP = w.params(n=4)\n"
            "ds = w.dataset('d', pattern='d/{id}', layout='whole', access='map', count=5, size=const(1), seed=1)\n"
            "with w.actor('a') as a:\n    f = a.let('f', ds.pick())\n")
    flag = "open: unknown flag 'RDNLY'; known: "
    cases = {"build": ("    a.open(f, 'RDNLY')\n", f"line 8: {flag}"),
             "deep": ("    deep(a, f)\n", f"line 2 of shared.py, called from line 8: {flag}"),
             "loop": ("    for i in range(P.n):\n        pass\n", "TypeError at line 8: "),
             "raise": ("\nraise ValueError('mine')\n", "ValueError at line 9: mine\n"),
             "syntax": ("    a.open(\n", "SyntaxError: '(' was never closed (syntax.py, line 8)\n")}
    for name, (body, _) in cases.items():
        (cls / "m" / f"{name}.py").write_text(head + body)
    r = _run_cli([*flags, "-o", tmp_path, *(cls / "m" / f"{n}.py" for n in cases)])
    lines = r.stderr.splitlines(keepends=True)
    assert r.returncode == 1 and len(lines) == len(cases), r.stderr
    for line, (name, (_, said)) in zip(lines, cases.items()):
        assert line.startswith(f"FAIL {name}.py: {said}"), r.stderr


def test_a_class_s_shared_module_is_imported_by_its_scripts(tmp_path):
    # A5 (G16, decided 2026-12-14): a class's `lib/`, beside its mechanisms, is on the script's
    # import path and readable under --hermetic; nothing else outside the script's directory is
    cls = _class_tree(tmp_path, _SHARED)
    script = cls / "m" / "m.py"
    script.write_text(_USER)
    r = _run_cli(["--hermetic", "--twice", "-o", tmp_path, script])
    assert r.returncode == 0, r.stderr
    out = emit.load(tmp_path / "m.ast.json")
    inline = tmp_path / "inline"
    inline.mkdir()
    (inline / "m.py").write_text(_SHARED.replace("from aeiou import const\n\n\n", "") + _USER.replace("from shared import stats\n", ""))
    r = _run_cli(["-o", inline, inline / "m.py"])
    assert r.returncode == 0, r.stderr
    assert emit.sha256(out) == emit.sha256(emit.load(inline / "m.ast.json")), "the same abstract as the code written inline"
    # a sibling mechanism stays out of reach
    script.write_text(_USER + "open(%r).read()\n" % str(cls / "other" / "secret.py"))
    r = _run_cli(["--hermetic", "-o", tmp_path, script])
    assert r.returncode == 1 and "denied" in r.stderr, r.stderr


def test_a_shared_module_is_held_to_the_script_s_naming_rules(tmp_path):
    # V38's check (brief item 86) reads the shared module as it reads the script
    cls = _class_tree(tmp_path, _SHARED + "\n\ndef bad(x):\n    def inner():\n        x = 1\n        return x\n    return inner\n")
    script = cls / "m" / "m.py"
    script.write_text(_USER)
    r = _run_cli(["-o", tmp_path, script])
    assert r.returncode == 1, r.stderr
    assert "shared.py" in r.stderr and "line 11" in r.stderr, r.stderr


def test_build_twice_detects_hash_order_dependence(tmp_path):
    script = tmp_path / "unstable.py"
    script.write_text("from aeiou import Workload, const\n"
                      "w = Workload('u')\nP = w.params(n=3)\n"
                      "ds = w.dataset('d', pattern='d/{id}', layout='whole', access='map', count=10, size=const(1), seed=1)\n"
                      "names = {'alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta'}\n"
                      "with w.actor('a') as a:\n"
                      "    with a.loop('i', P.n):\n"
                      "        for nm in names:\n"                  # set order depends on PYTHONHASHSEED
                      "            with a.phase(nm):\n"
                      "                a.stat(a.let('f_' + nm, ds.pick()))\n")
    r = _run_cli(["--twice", "-o", tmp_path, script])
    assert r.returncode == 1
    assert "not reproducible" in r.stderr, r.stderr


def test_check_mode_reports_drift(tmp_path):
    script = ast_path("faiss_ivf_ondisk").parent / "faiss_ivf_ondisk.py"
    r = _run_cli(["-o", tmp_path, script])
    assert r.returncode == 0, r.stderr
    r = _run_cli(["--check", "-o", tmp_path, script])
    assert r.returncode == 0 and "ok" in r.stdout
    p = tmp_path / "faiss_ivf_ondisk.ast.json"
    doc = emit.load(p)
    doc["params"]["prefetch_nthread"]["default"] = 65
    p.write_text(emit.render(doc))
    r = _run_cli(["--check", "-o", tmp_path, script])
    assert r.returncode == 1 and "DRIFT" in r.stdout


def test_a_workload_may_declare_its_apis_and_cache():
    """Contract 0.7 (`api` in 0.6, `backend` from 0.3): the APIs of the traced application, one
    per protocol, and its cache mode, a run's defaults; `direct` under `mmap` is no backend."""
    with pytest.raises(BuildError, match="posix must be one of"):
        Workload("w", posix="pread")
    with pytest.raises(BuildError, match="cache must be one of"):
        Workload("w", cache="dontcache")
    with pytest.raises(BuildError, match="s3 must be one of"):
        Workload("w", s3="threads")
    with pytest.raises(BuildError, match="page faults"):
        Workload("w", posix="mmap", cache="direct")
    # nor an open's own DIRECT (FS_API_SWEEP.md S-24)
    m = Workload("m", posix="mmap")
    md = m.dataset("d", pattern="d/f_{id:06}", layout="whole", access="map", count=1, size=const(1), seed=1)
    with m.actor("a", count=1) as a:
        with pytest.raises(BuildError, match="open with DIRECT under posix `mmap`: its reads are page faults on a mapping"):
            a.open(md.file(0), "RDONLY|DIRECT")
    w = Workload("w", posix="libaio", cache="direct")
    d = w.dataset("d", pattern="d/f_{id:06}", layout="whole", access="map", count=1, size=const(1), seed=1)
    with w.actor("a", count=1) as a:
        a.stat(d.file(0))
    ast = w.build()
    assert ast["posix"] == "libaio" and ast["cache"] == "direct" and list(ast)[:2] == ["ast", "name"]
    small = json.loads(ast_path("file_per_sample").read_text())
    assert not {"posix", "api", "cache", "s3", "backend"} & set(small)
    assert json.loads(ast_path("safetensors_load").read_text())["posix"] == "mmap"


def test_v19_apis_follow_the_protocols():
    """V19: an API is declared only for a protocol with names, and posix and s3 names together
    take APIs of one kind (event-driven or a thread per actor), defaults counted."""
    def build(protocols, **apis):
        w = Workload("v19", **apis)
        ds = [w.dataset(f"d{i}", pattern=f"d{i}/f_{{id:06}}", layout="whole", access="map", count=1, size=const(1), seed=1, protocol=p)
              for i, p in enumerate(protocols)]
        with w.actor("a", count=1) as a:
            for d in ds:
                a.stat(d.file(0))
        return w.build()

    with pytest.raises(BuildError, match=r"no dataset or namespace is `protocol: s3` \(V19\)"):
        build(["posix"], s3="async")
    with pytest.raises(BuildError, match=r"every dataset and namespace is `protocol: s3` \(V19\)"):
        build(["s3"], posix="io_uring")
    with pytest.raises(BuildError, match=r"every dataset and namespace is `protocol: s3` \(V19\)"):
        build(["s3"], cache="direct")
    with pytest.raises(BuildError, match="one is event-driven and the other a thread per actor"):
        build(["posix", "s3"], posix="io_uring")
    with pytest.raises(BuildError, match="one is event-driven and the other a thread per actor"):
        build(["posix", "s3"], s3="async")
    assert build(["s3"], s3="async")["s3"] == "async"
    assert build(["posix", "s3"], posix="libaio", s3="async")["posix"] == "libaio"
    assert "s3" not in build(["posix", "s3"], posix="mmap")


def test_protocol_per_dataset_and_namespace():
    """Contract 0.6 (`s3` was `object` until 0.7): a dataset or namespace may live in an S3
    store; namespaces sharing a root declare one protocol (V17); the protocol is not part of a
    dataset's identity."""
    from aeiou.datagen import resolved_dataset
    with pytest.raises(BuildError, match="protocol must be posix or s3"):
        Workload("p").namespace("n", pattern="o/{k:04}", fields={"k": int}, size=1, seed=1, protocol="object")
    w = Workload("p")
    d = w.dataset("d", pattern="d/f_{id:06}", layout="whole", access="map", count=1, size=const(1), seed=1, protocol="s3")
    w.namespace("a", pattern="o/{k:04}.a", fields={"k": int}, size=1, seed=2, protocol="s3")
    with pytest.raises(BuildError, match="V17"):
        w.namespace("b", pattern="o/{k:04}.b", fields={"k": int}, size=1, seed=3)
    with w.actor("x", count=1) as x:
        x.stat(d.file(0))
    ast = w.build()
    assert ast["datasets"]["d"]["protocol"] == "s3" and ast["namespaces"]["a"]["protocol"] == "s3"
    assert "protocol" not in resolved_dataset(ast, "d", {})


def test_v18_an_object_is_written_once_in_order():
    """V18: an object of a namespace in an object store is written once, in order from 0, by
    one upload, so `O_APPEND`, `O_RDWR`, `O_EXCL`, `ftruncate`, and `fallocate` on one are
    refused, by the builder and by the reference checker; a posix namespace keeps them."""
    import copy
    from aeiou.validate import _load
    _, check = _load()

    def build(protocol, body):
        w = Workload("v18")
        ns = w.namespace("o", pattern="o/{k:04}", fields={"k": int}, size="as_written", seed=1, protocol=protocol)
        with w.actor("x", count=1) as x:
            body(x, ns.object(k=0))
        return w.build()

    def plain(x, f):
        x.open(f, "WRONLY|CREAT|TRUNC")
        x.write(f, 4096)
        x.close(f)

    for bad in ("APPEND", "RDWR", "EXCL"):
        with pytest.raises(BuildError, match="V18"):
            build("s3", lambda x, f: x.open(f, f"WRONLY|CREAT|{bad}"))
    with pytest.raises(BuildError, match="V18"):
        build("s3", lambda x, f: x.ftruncate(f, 0))
    with pytest.raises(BuildError, match="V18"):
        build("s3", lambda x, f: x.fallocate(f, 4096))
    with pytest.raises(BuildError, match="V18"):
        build("s3", lambda x, f: x.truncate(f, 0))
    build(None, lambda x, f: x.open(f, "RDWR|CREAT"))
    ast = build("s3", plain)
    assert not check.Check(copy.deepcopy(ast), "x").run()
    ast["actors"]["x"]["body"][0]["open"]["flags"].append("APPEND")
    assert any("V18" in e for e in check.Check(ast, "x").run())
    # an upload is begun by WRONLY alone: CREAT or TRUNC on a read-only handle would make or
    # empty an object the handle never writes (RC1 review, bug R30)
    for bad in ("RDONLY|CREAT", "RDONLY|TRUNC", "CREAT"):
        with pytest.raises(BuildError, match="V18"):
            build("s3", lambda x, f: x.open(f, bad))
    build(None, lambda x, f: (x.open(f, "RDONLY|CREAT"), x.close(f)))
    ast = build("s3", plain)
    ast["actors"]["x"]["body"][0]["open"]["flags"] = ["RDONLY", "TRUNC"]
    assert any("open with TRUNC without WRONLY" in e and "(V18)" in e for e in check.Check(ast, "x").run())
    # the builder refuses in the checker's words (it said `declared protocol object`, the
    # protocol's name before contract 0.7)
    for flags, edit in [("RDONLY|TRUNC", None), ("WRONLY|CREAT|APPEND", None),
                        (None, lambda b: b.insert(1, {"ftruncate": {"file": b[0]["open"]["file"], "len": 0}})),
                        (None, lambda b: b.insert(1, {"fallocate": {"file": b[0]["open"]["file"], "len": 1}}))]:
        doc = build("s3", plain)
        body = doc["actors"]["x"]["body"]
        if flags:
            body[0]["open"]["flags"] = flags.split("|")
            with pytest.raises(BuildError) as e:
                build("s3", lambda x, f: (x.open(f, flags), x.close(f)))
        else:
            edit(body)
            kind = next(iter(body[1]))
            with pytest.raises(BuildError) as e:
                build("s3", lambda x, f: getattr(x, kind)(f, body[1][kind]["len"]))
        said = [m.split(": ", 2)[2] for m in check.Check(doc, "x").run() if "(V18)" in m]   # `x: path: why`
        assert said == [str(e.value)], (said, str(e.value))

    # the upload is sent by the close, so an s3 name opened for writing is closed later in the
    # same body, on the same handle, no `let` rebinding a name it reads in between (bug R29)
    def unclosed(x, f):
        x.open(f, "WRONLY|CREAT|TRUNC")
        x.write(f, 4096)
    with pytest.raises(BuildError, match="no close of that handle later in the same body"):
        build("s3", unclosed)
    build(None, unclosed)

    def nested(x, f):
        x.open(f, "WRONLY|CREAT|TRUNC")
        x.write(f, 4096)
        with x.when(gpu_id == 0):
            x.close(f)
        with x.otherwise():
            x.close(f)
    with pytest.raises(BuildError, match="V18"):
        build("s3", nested)

    def across_loop(x, f):
        x.open(f, "WRONLY|CREAT|TRUNC")
        with x.loop("i", 3):
            x.write(f, 4096)
        x.close(f)
    build("s3", across_loop)

    def reopened(x, f):
        x.open(f, "WRONLY|CREAT|TRUNC")
        x.write(f, 4096)
        x.open(f, "WRONLY|CREAT|TRUNC")
        x.write(f, 4096)
        x.close(f)
    with pytest.raises(BuildError, match="before it is opened again"):
        build("s3", reopened)
    ast = build("s3", plain)
    body = ast["actors"]["x"]["body"]
    body.insert(2, {"let": {"name": "g", "value": 1}})
    assert not check.Check(copy.deepcopy(ast), "x").run()
    ast["actors"]["x"]["body"] = [{"let": {"name": "f", "value": body[0]["open"]["file"]}},
                                  {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT"]}},
                                  {"let": {"name": "f", "value": body[0]["open"]["file"]}},
                                  {"close": {"file": {"ref": "f"}}}]
    assert any("no close of that handle" in e for e in check.Check(ast, "x").run())


def test_same_run_needs_input():
    """Contract 0.4, V15: `same_run` compares a run with the writer's manifest, which only an
    input namespace has; with `input` it is emitted on the namespace."""
    w = Workload("v15")
    with pytest.raises(BuildError, match="V15"):
        w.namespace("out", pattern="o/{k:04}", fields={"k": int}, size=4096, seed=1, same_run=True)
    ns = w.namespace("inp", pattern="i/{k:04}", fields={"k": int}, size=4096, seed=1, input=True, same_run=True)
    assert ns.spec["input"] is True and ns.spec["same_run"] is True


def test_a_state_namespace_is_contract_0_38_and_v42_holds():
    """Contract 0.38, V42 (brief item 59, stage 5 of item 83 (i)): `state=True` is emitted on the
    namespace and stamps 0.38; never with `input`, never on an object store, and namespaces
    sharing its root agree on it."""
    w = Workload("v42")
    with pytest.raises(BuildError, match="V42"):
        w.namespace("a", pattern="a/{k}", fields={"k": int}, size="as_written", seed=1, state=True, input=True)
    with pytest.raises(BuildError, match="V42"):
        w.namespace("b", pattern="b/{k}", fields={"k": int}, size="as_written", seed=1, state=True, protocol="s3")
    ns = w.namespace("s", pattern="s/{k}", fields={"k": int}, size="as_written", seed=1, state=True)
    with pytest.raises(BuildError, match="V42"):
        w.namespace("o", pattern="s/x{k}", fields={"k": int}, size=1, seed=2)
    assert ns.spec["state"] is True
    with w.actor("gpu", count=1) as a:
        f = a.let("f", ns.object(k=1))
        a.open(f, "WRONLY|CREAT")
        a.write(f, 4096)
        a.close(f)
    ast = w.build()
    assert ast["ast"] == "0.38" and ast["namespaces"]["s"]["state"] is True
    validate(ast)


def test_a_keyed_group_and_a_count_are_contract_0_39_and_v43_v44_hold():
    """Contract 0.39 (stage 6's deferred work of brief item 83 (i)): `group(key=, close=)` makes a
    measured group's instances of one key one (V43), `count(name, n)` adds to a run's counter
    (V44); both a timeline's, and stamp 0.39."""
    w = Workload("v43")
    ns = w.namespace("kv", pattern="kv/{k}", fields={"k": int}, size=1, seed=1)
    with w.actor("gpu", count=1) as a:
        with pytest.raises(BuildError, match="V43"):
            with a.group("g0", measure="turn", key=1, close=True):
                pass
        with pytest.raises(BuildError, match="V44"):
            a.count("c", 1)
        with a.timeline("tl"):
            with a.loop("i", 4) as i:
                with pytest.raises(BuildError, match="go together"):
                    with a.group("g1", measure="turn", key=i // 2):
                        pass
                with pytest.raises(BuildError, match="no `measure`"):
                    with a.group("g2", key=i // 2, close=True):
                        pass
                with a.group("g3", measure="turn", key=i // 2, close=i % 2 == 1):
                    a.stat(ns.object(k=i))
                a.count("steps", 1)
    ast = w.build()
    assert ast["ast"] == "0.39"
    body = ast["actors"]["gpu"]["body"][0]["timeline"]["body"][0]["loop"]["body"]
    assert body[0]["group"]["key"] == {"div": [{"index": "i"}, 2]} and "close" in body[0]["group"]
    assert body[1] == {"count": {"name": "steps", "n": 1}}
    validate(ast)


def test_a_document_with_a_draw_names_its_sites_by_binding_contract_0_40_and_v45_holds():
    """Contract 0.40 (brief item 91): a document whose actors' bodies hold a draw, `pick`, or
    `fresh` carries `sites: "binding"`, so its draws are keyed by their bindings' names and a
    statement added around one moves nothing; one outside a binding's value is refused (V45),
    by its path; a document with none carries no `sites` and keeps its version."""
    def build(extra=0, inline=False):
        w = Workload("v45")
        ns = w.namespace("kv", pattern="kv/{k}", fields={"k": int}, size=1, seed=1)
        with w.actor("gpu", count=1) as a:
            for e in range(extra):
                a.let(f"pad{e}", e)
            if inline:
                a.compute(draw(uniform(1, 9)))
            x = a.draw("x", uniform(0, 1000))
            a.stat(ns.object(k=x))
        return w.build()
    ast = build()
    assert ast["ast"] == "0.40" and ast["sites"] == "binding"
    assert build(extra=2)["actors"]["gpu"]["body"][2] == ast["actors"]["gpu"]["body"][0]
    with pytest.raises(BuildError, match=r"actors/gpu/body/0/compute/ns: a `draw` outside a binding's value.*\(V45\)"):
        build(inline=True)
    w = Workload("plain")
    ns = w.namespace("kv", pattern="kv/{k}", fields={"k": int}, size=1, seed=1)
    with w.actor("gpu", count=1) as a:
        a.stat(ns.object(k=1))
    plain = w.build()
    assert "sites" not in plain and plain["ast"] == "0.36"


def test_build_refuses_two_workloads_of_one_name(tmp_path):
    """An abstract's name is its file's: two Workloads of one name, in one script or in two
    scripts written to one directory, are refused, never one silently written over the other."""
    body = ("w = Workload('dup')\n"
            "ds = w.dataset('d', pattern='d/f{{id}}', layout='whole', access='indexed', count=4, size=const({n}), seed=1)\n"
            "with w.actor('gpu', count=1) as c:\n"
            "    f = c.let('f', ds.file(0))\n"
            "    c.open(f, 'RDONLY')\n"
            "    c.close(f)\n")
    one = tmp_path / "one.py"
    one.write_text("from aeiou import Workload, const\nfor n in (4096, 8192):\n"
                   + "".join("    " + line + "\n" for line in body.format(n="n").splitlines()))
    for flags in ([], ["--hermetic"]):
        r = _run_cli([*flags, "-o", tmp_path / "out", one])
        assert r.returncode == 1, (flags, r.stdout, r.stderr)
        assert "two Workloads named 'dup'" in r.stderr, (flags, r.stderr)
        assert not (tmp_path / "out" / "dup.ast.json").exists(), flags
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "s.py").write_text("from aeiou import Workload, const\n" + body.format(n=4096))
    (tmp_path / "b" / "s.py").write_text("from aeiou import Workload, const\n" + body.format(n=8192))
    r = _run_cli(["-o", tmp_path / "two", tmp_path / "a" / "s.py", tmp_path / "b" / "s.py"])
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert "also authored by" in r.stderr and str(tmp_path / "a" / "s.py") in r.stderr, r.stderr
    written = (tmp_path / "two" / "dup.ast.json").read_text()   # the first script's, not overwritten
    assert "4096" in written and "8192" not in written
    # each beside its own script: two directories, two files, no clash; one script named twice is one author
    r = _run_cli([tmp_path / "a" / "s.py", tmp_path / "b" / "s.py", tmp_path / "a" / "s.py"])
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "a" / "dup.ast.json").exists() and (tmp_path / "b" / "dup.ast.json").exists()


def test_literal_distribution_arguments_the_runner_cannot_draw_from_are_refused():
    """A literal argument that can only fail or mean nothing at run time is a BuildError naming
    the distribution, never an abstract that passes `aeiou check` and fails in `dry-run`
    (RC1 review): the runner's uniform is [lo, hi), its weights must total above zero."""
    nan, inf = float("nan"), float("inf")
    refused = [
        (lambda: uniform(4096, 4096), "uniform: empty range"),
        (lambda: uniform(8192, 4096), "uniform: empty range"),
        (lambda: empirical([4096, 8192], [0, 0]), "empirical: total weight is zero"),
        (lambda: empirical([4096, 8192], [1, -1]), "empirical weight"),
        (lambda: mixture((0, none), (0, const(4096))), "mixture: total weight is zero"),
        (lambda: mixture((nan, none), (1, const(4096))), "mixture weight"),
        (lambda: mixture((inf, none), (1, const(4096))), "mixture weight"),
        (lambda: lognormal(-5, 1.0), "lognormal: median -5"),
        (lambda: lognormal(0, 1.0), "lognormal: median 0"),
        (lambda: lognormal(4096, inf), "lognormal sigma"),
        (lambda: lognormal(4096, 1.0, min=8192, max=4096), "lognormal: min 8192 is above max 4096"),
        (lambda: normal(4096, -3), "normal: sd -3"),
        (lambda: normal(4096, 10, min=8192, max=4096), "normal: min 8192 is above max 4096"),
        (lambda: zipf(inf), "zipf s"),
        (lambda: zipf(nan), "zipf s"),
        (lambda: hotset(0, 1.0), "hotset needs 0 < fraction <= 1"),
        (lambda: hotset(0.5, 1.5), "hotset needs 0 < fraction <= 1"),
        (lambda: empirical([]), "empirical values must be non-empty scalars"),
        (lambda: empirical([const(1)]), "empirical values must be non-empty scalars"),
        (lambda: empirical([1, 2], [1]), "empirical: values and weights differ in length"),
        (lambda: mixture((1, none, 2)), r"each mixture arm is \(weight, dist-or-none\)"),
        (lambda: mixture(), "mixture needs at least one arm"),
        (lambda: mixture({0.5: const(1), 0.5: const(2)}), r"each mixture arm is \(weight, dist-or-none\)"),   # one arm by then
    ]
    for mk, msg in refused:
        with pytest.raises(BuildError, match=msg):
            mk()
    # the edges the runner draws from, and parameter references, which the runner checks
    w, P, ds = _wl()
    uniform(4095, 4096), normal(4096, 0), normal(4096, 1, min=4096, max=4096)
    empirical([1, 2], [0, 1]), mixture((0, none), (1, const(1)))
    # the forms the builder also takes: a dict of value to weight; a hot set's edges
    assert empirical({4096: 1, 8192: 3}).ast() == empirical([4096, 8192], [1, 3]).ast()
    assert [a["dist"] for a in mixture((0.5, const(1)), (0.5, const(2))).ast()["mixture"]] == [{"const": 1}, {"const": 2}]
    assert hotset(1, 0).ast() == {"hotset": {"fraction": 1.0, "weight": 0.0}}
    uniform(P.n, P.n), normal(4096, P.n, min=P.n, max=0), lognormal(P.n, 1.0)


def test_choose_weights_and_divisor_defaults_the_runner_cannot_use_are_refused():
    """`choose` arms of zero total weight or non-finite weight, and a `{id div D}` divisor
    whose default is not positive, are BuildErrors, not a dry-run failure or a bare
    ValueError from json (RC1 review)."""
    for weights, msg in (([0, 0], "choose: total weight is zero"),
                         ([float("nan"), 1], "arm weight"), ([float("inf"), 1], "arm weight")):
        w, P, ds = _wl()
        with w.actor("gpu", count=1) as c:
            with pytest.raises(BuildError, match=msg):
                with c.choose("arm") as ch:
                    for a in weights:
                        with ch.arm(a):
                            c.compute(1)
    for d in (0, -2):
        w = Workload("t")
        w.param("dd", d)
        with pytest.raises(BuildError, match=f"divisor `dd` is a parameter whose default {d} is not positive"):
            w.dataset("d", pattern="d{id div dd}/f{id}", layout="whole", access="indexed", count=4,
                      size=const(4096), seed=1)
    w = Workload("t")
    w.param("dd", 2)
    w.dataset("d", pattern="d{id div dd}/f{id}", layout="whole", access="indexed", count=4,
              size=const(4096), seed=1)


def test_check_py_v12_refuses_mkdir_and_rmdir_on_a_dataset_directory():
    """V12 covers a dataset's directories as the builder and V14 do: a hand-written AST that
    creates or removes one is refused by the reference checker (RC1 review)."""
    import copy
    from aeiou.validate import _load
    _, check = _load()
    base = {"ast": "0.36", "name": "m", "params": {},
            "datasets": {"d": {"pattern": "d/f{id}", "layout": "whole", "access": "map",
                               "count": 8, "size": {"const": 4096}, "seed": 1}},
            "actors": {"gpu": {"count": 1, "body": []}}}
    assert check.Check(copy.deepcopy(base), "x").run() == []
    for kind in ("mkdir", "rmdir"):
        ast = copy.deepcopy(base)
        ast["actors"]["gpu"]["body"] = [{kind: {"dir": {"dir": {"dataset": "d", "id": 0}}}}]
        errs = check.Check(ast, "x").run()
        assert any(f"{kind} on dataset `d`: datasets are read-only (V12)" in e for e in errs), errs


def _v3_chain(dist, params=None):
    """The `x @ i - d` loop of the rule V3 review (RC1, bug 30), `d` drawn from `dist`."""
    return {
        "ast": "0.36", "name": "v3_chain", "params": params or {},
        "datasets": {"d": {"pattern": "d/f{id}", "layout": "whole", "access": "indexed", "count": 4,
                           "size": {"const": 4096}, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"loop": {"index": "i", "to": 4, "body": [
            {"let": {"name": "d", "value": {"draw": dist}}},
            {"let": {"name": "x", "value": {"cond": {"if": {"gt": [{"index": "i"}, 0]},
             "then": {"add": [{"at": {"ref": "x", "index": {"sub": [{"index": "i"}, {"ref": "d"}]}}}, 1]},
             "else": 0}}}},
            {"let": {"name": "f", "value": {"file": {"dataset": "d", "id": 0}}}},
            {"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}},
            {"read": {"file": {"ref": "f"}, "len": {"add": [{"ref": "x"}, 1]}, "offset": 0}},
            {"close": {"file": {"ref": "f"}}}]}}]}},
    }


def test_at_rule_believes_no_minimum_a_maximum_undercuts():
    """The runner clamps a normal or lognormal to `min` and then to `max`, so a `max` below
    `min` makes every draw `max`; and a mixture whose every arm is `none` draws no number.
    Neither is an offset provably >= 1 (V3), in check.py or in the builder (RC1, bug 30)."""
    from aeiou.validate import _load
    _, check = _load()

    def errs(dist, params=None):
        return check.Check(_v3_chain(dist, params), "x").run()

    e = errs({"normal": {"mean": 5, "sd": 1, "min": 1, "max": 0}})
    assert any("normal: min 1 is above max 0" in x for x in e) and any("provably >= 1" in x for x in e), e
    e = errs({"lognormal": {"median": 5, "sigma": 1.0, "min": 2.5, "max": 1}})
    assert any("lognormal: min 2.5 is above max 1" in x for x in e) and any("provably >= 1" in x for x in e), e
    assert any("provably >= 1" in x for x in errs({"mixture": [{"weight": 1, "dist": None}]}))
    assert not errs({"normal": {"mean": 5, "sd": 1, "min": 1, "max": 9}})
    assert not errs({"mixture": [{"weight": 1, "dist": None}, {"weight": 1, "dist": {"const": 2}}]})
    # a `max` that is a parameter is judged on its default (the runner judges the value given)
    hi = {"normal": {"mean": 5, "sd": 1, "min": 1, "max": {"param": "hi"}}}
    assert not errs(hi, {"hi": {"default": 9}})
    e = errs(hi, {"hi": {"default": 0}})
    assert any("normal: min 1 is above max 0" in x for x in e) and any("provably >= 1" in x for x in e), e
    # the builder: the same judgement at construction
    w = Workload("t")
    P = w.params(n=4, hi=9, lo=0)
    with w.actor("a") as a:
        with a.loop("r", P.n) as r:
            d = a.draw("d", normal(5, 1, min=1, max=P.hi))
            a.let("x", when(d <= r, a.ref("x").at(r - d), 0))
            e2 = a.draw("e", normal(5, 1, min=1, max=P.lo))
            with pytest.raises(BuildError, match="provably >= 1"):
                a.let("z", when(True, a.ref("z").at(r - e2), 0))
            e3 = a.draw("e3", mixture((1, none)))
            with pytest.raises(BuildError, match="provably >= 1"):
                a.let("z", when(True, a.ref("z").at(r - e3), 0))


def _consume_twice(shape):
    """A workload whose dataset `d` is consumed by two `consume` nodes: in one loop body, in two
    sibling loops (a train phase, then an eval phase), or in two actors."""
    w = Workload("t")
    d = w.dataset("d", pattern="d/f{id:04}", layout="whole", access="map", count=16, size=const(1), seed=1)
    with w.actor("gpu") as a:
        with a.loop("j", 4):
            x = a.let("x", d.consume())
            a.stat(x)
            if shape == "body":
                y = a.let("y", d.consume())
                a.stat(y)
            elif shape == "one":
                a.stat(x)
        if shape == "siblings":
            with a.loop("k", 2):
                a.stat(d.consume())
    if shape == "actors":
        with w.actor("eval") as e:
            with e.loop("k", 2):
                e.stat(d.consume())
    return w


def test_a_dataset_is_consumed_in_one_place():
    """`consume` has no site: its sample is a function of the actor and the enclosing loop
    indices, so two `consume`s of one dataset return the same samples, a reuse the job does not
    have. Both checkers and the builder refuse the second (V6, RC1 review)."""
    for shape, first, second in [
        ("body", "actors/gpu/body/0/loop/body/0/let/value", "actors/gpu/body/0/loop/body/2/let/value"),
        ("siblings", "actors/gpu/body/0/loop/body/0/let/value", "actors/gpu/body/1/loop/body/0/stat/file"),
        ("actors", "actors/eval/body/0/loop/body/0/stat/file", "actors/gpu/body/0/loop/body/0/let/value"),
    ]:
        with pytest.raises(BuildError) as e:
            _consume_twice(shape).build()
        msg = str(e.value)
        assert f"t: {second}: a second `consume` of `d` (the first is at {first})" in msg, msg
        assert "consume once and use the handle in each place" in msg and "(V6)" in msg, msg
        assert msg.count("a second `consume`") == 1, msg
    # one `consume`, its handle used twice: one sample per position, accepted
    _consume_twice("one").build()


def test_a_dataset_size_is_never_below_zero():
    """A dataset's size below 0 passed check.py and reached `aeiou datagen` cast to u64 (a
    16384 PiB projection for `small - 100` at `small` 10). Rule V25 refuses it where the
    document shows it, with the runner's message and path, in check.py and so at build (RC1
    review); an `array`'s sizes are clamped to [0, slot] by the runner and are left alone."""
    from aeiou.validate import _load
    _, check = _load()

    def errs(size, params=None, layout="whole"):
        d = {"layout": layout, "access": "indexed", "pattern": "d/f{id:04}", "count": 4, "size": size, "seed": 1}
        if layout == "array":
            d.update(pattern="d/all", slot=64)
        ast = {"ast": "0.36", "name": "t", "params": params or {}, "datasets": {"d": d},
               "actors": {"gpu": {"body": [{"stat": {"file": {"file": {"dataset": "d", "id": 0}}}}]}}}
        return check.Check(ast, "t").run()

    def below(n):
        return [f"t: datasets/d/size: a size below 0: it can be {n} (V25)"]

    unbounded = ["t: datasets/d/size: a size below 0: the distribution is unbounded below; give it a `min` of 0 or more (V25)"]
    small = {"small": {"default": 10}}
    assert errs({"const": {"sub": [{"param": "small"}, 100]}}, small) == below(-90)
    assert errs({"sub": [{"param": "small"}, 100]}, small) == below(-90)
    assert errs({"const": -1}) == below(-1)
    assert errs({"uniform": {"lo": -5, "hi": 10}}) == below(-5)
    assert errs({"normal": {"mean": 4096, "sd": 100}}) == unbounded
    assert errs({"normal": {"mean": 4096, "sd": 100, "min": -3}}) == below(-3)
    assert errs({"normal": {"mean": 4096, "sd": 100, "min": 1, "max": {"neg": 7}}}) == below(-7)
    assert errs({"lognormal": {"median": -4096, "sigma": 0.5}}) == unbounded
    assert errs({"empirical": {"values": [4096, -2], "weights": [1, 1]}}) == below(-2)
    assert errs({"mixture": [{"weight": 1, "dist": {"const": 4096}},
                             {"weight": 1, "dist": {"normal": {"mean": 1, "sd": 1}}}]}) == unbounded
    assert errs({"param": "sz"}, {"sz": {"default": {"normal": {"mean": 4096, "sd": 9}}}}) == unbounded
    for ok in [{"normal": {"mean": 4096, "sd": 100, "min": 0}}, {"normal": {"mean": 4096, "sd": 0}},
               {"lognormal": {"median": 4096, "sigma": 0.5}}, {"const": {"sub": [{"param": "small"}, 10]}},
               {"const": -0.4},
               {"mixture": [{"weight": 0, "dist": {"const": -1}}, {"weight": 1, "dist": {"const": 4096}}]},
               {"normal": {"mean": 10, "sd": 100, "min": {"div": [-100, 1]}}}]:
        assert not errs(ok, small), ok
    assert not errs({"normal": {"mean": 32, "sd": 100}}, layout="array")
    # the builder: refused at build, through the same checker
    w = Workload("t")
    P = w.params(small=10)
    ds = w.dataset("d", pattern="d/{id:06}", layout="whole", access="indexed", count=4, size=const(P.small - 100), seed=1)
    with w.actor("gpu") as a:
        a.stat(ds.file(0))
    with pytest.raises(BuildError, match=r"datasets/d/size: a size below 0: it can be -90 \(V25\)"):
        w.build()


@pytest.mark.skipif(not pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).exists(), reason="runner binary not built")
def test_integers_outside_64_bits_are_refused_by_builder_checker_and_runner(tmp_path):
    """The contract's integers are i64, a seed u64 (schema/README.md §1). A Python int is
    unbounded; the runner's serde_json parses one past u64 as a float, so such an AST hashed
    and ran differently in the two languages. All three refuse it, with the same words."""
    import re
    from aeiou.validate import _load
    from aeiou import params as params_mod
    _, chk = _load()
    rng = "is outside the 64-bit signed range of the contract's integers (-2^63 to 2^63-1)"
    # the builder, where the author wrote it
    for big in (2 ** 63, 2 ** 64, -2 ** 63 - 1):
        w = Workload("t")
        with pytest.raises(BuildError, match=rf"parameter n: integer {big} {re.escape(rng)}"):
            w.params(n=big)
        with pytest.raises(BuildError, match=rf"const: integer {big} is outside"):
            const(big)
    w = Workload("t")
    P = w.params(n=2 ** 63 - 1, m=-2 ** 63, f=1e30)            # the ends fit; an integral float past them stays a float
    assert isinstance(w._param_specs["f"]["default"], float)
    ds = w.dataset("d", pattern="d/{id}", layout="whole", access="map", count=10, size=const(1), seed=2 ** 64 - 1)
    with w.actor("gpu") as a:
        a.compute(P.n)
    ast = w.build()
    with pytest.raises(BuildError, match=r"seed must be an integer in \[0, 2\^64\)"):
        w.dataset("e", pattern="e/{id}", layout="whole", access="map", count=10, size=const(1), seed=2 ** 64)
    # the checker, on a document the builder did not write; the runner says the same
    ast["params"]["n"]["default"] = 2 ** 64
    ast["datasets"]["d"]["seed"] = 2 ** 64
    ast["actors"]["gpu"]["body"][0]["compute"]["ns"] = {"add": [1, -2 ** 70]}
    want = [f"t: params/n/default: integer {2 ** 64} {rng}",
            f"t: datasets/d/seed: seed {2 ** 64} is outside 0 to 2^64-1",
            f"t: actors/gpu/body/0/compute/ns/add/1: integer {-2 ** 70} {rng}"]
    assert [e for e in chk.Check(ast, "t").run() if "outside" in e] == want
    with pytest.raises(BuildError, match=re.escape(want[0])):
        validate(ast, "t")
    f = tmp_path / "t.ast.json"
    f.write_text(json.dumps(ast, indent=2))
    out = subprocess.run([sys.executable, str(ROOT / "schema" / "check.py"), str(f)], capture_output=True, text=True)
    assert out.returncode == 1 and [l.strip() for l in out.stdout.splitlines()[1:]] == [w.replace("t:", "t.ast.json:", 1) for w in want]
    # a parameter file
    pset = {"params_version": 2, "abstract": "t", "params": {"n": {"default": [1, 2 ** 64]}}}
    assert params_mod.check(ast, pset, name="x") == [f"x: params/n/default/1: integer {2 ** 64} {rng}"]
    runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou"))
    out = subprocess.run([str(runner), "check", str(f)], capture_output=True, text=True)
    assert out.returncode != 0
    assert [l.strip() for l in (out.stdout + out.stderr).splitlines() if "is outside" in l] == want


def test_at_names_the_one_binding_of_its_name():
    """`x @ i` names a `let` of the body it is written in, before or after it (rule V3): check.py
    holds it to the step-back rule, as the runner evaluates it. ~~Over an outer `x`, the inner
    one ("which binding"), and an `at` on a name its body binds twice refused (RC1 review).~~
    Since contract 0.33 (V38, brief item 86) a name is bound once in a document, so an inner `x`
    over an outer one, and a body binding `x` twice, are refused as such."""
    from aeiou.validate import _load
    _, check = _load()

    def doc(outer, inner):
        return {
            "ast": "0.36", "name": "shadow",
            "namespaces": {"o": {"pattern": "o/{v}", "fields": {"v": "int"}, "size": 1, "seed": 3}},
            "actors": {"gpu": {"count": 1, "body": [{"loop": {"index": "i", "to": 3, "body": [
                {"let": {"name": outer, "value": {"mul": [{"index": "i"}, 1000]}}},
                {"loop": {"index": "j", "to": 4, "body": inner + [
                    {"stat": {"file": {"object": {"namespace": "o", "fields": {"v": {"ref": "x"}}}}}}]}}]}}]}},
        }

    def at(index):
        return {"cond": {"if": {"eq": [{"index": "j"}, 0]}, "then": 0,
                         "else": {"at": {"ref": "x", "index": index}}}}

    back = {"sub": [{"index": "j"}, 1]}
    assert not check.Check(doc("x0", [{"let": {"name": "y", "value": at(back)}},
                                      {"let": {"name": "x", "value": at(back)}}]), "x").run()
    # the `x` defined after the `at` is the one named: `j` itself does not step back
    e = check.Check(doc("x0", [{"let": {"name": "y", "value": at({"index": "j"})}},
                               {"let": {"name": "x", "value": {"index": "j"}}}]), "x").run()
    assert any("names a binding of this loop body" in x for x in e), e
    # an inner `x` over an outer one, and a body binding `x` twice: refused by V38
    e = check.Check(doc("x", [{"let": {"name": "x", "value": at(back)}}]), "x").run()
    assert any("`x` is bound already, at actors/gpu/body/0/loop/body/0/let: a name is bound once in a document (V38)" in x for x in e), e
    e = check.Check(doc("x0", [{"let": {"name": "x", "value": {"index": "j"}}},
                               {"let": {"name": "x", "value": at(back)}}]), "x").run()
    assert any("(V38)" in x for x in e), e


def _consume_under(shape):
    """A workload whose one `consume` of `d` sits under a loop whose count varies with an
    enclosing loop (`to`, `from` through a binding, a draw, a `parallel` width), or under loops
    of fixed count."""
    w = Workload("t")
    n = w.param("n", 3)
    d = w.dataset("d", pattern="d/f{id:04}", layout="whole", access="map", count=64, size=const(1), seed=1)
    with w.actor("gpu") as a:
        if shape == "actor_draw":
            m = a.let("m", draw(uniform(1, 4)))
        with a.loop("i", 3) as i:
            if shape == "to":
                with a.loop("j", 3 - i):
                    a.stat(d.consume())
            elif shape == "from":
                m = a.let("m", i)
                with a.loop("j", 3, start=m):
                    a.stat(d.consume())
            elif shape == "draw":
                m = a.let("m", draw(uniform(1, 4)))
                with a.loop("j", m):
                    a.stat(d.consume())
            elif shape == "parallel":
                with a.parallel("w", i + 1):
                    with a.loop("j", 2):
                        a.stat(d.consume())
            elif shape == "when":
                with a.loop("j", 3) as j:
                    with a.when(j < 3 - i):
                        a.stat(d.consume())
            elif shape == "actor_draw":
                with a.loop("j", m + n):
                    a.stat(d.consume())
            elif shape == "inside":
                x = a.let("x", d.consume())
                with a.loop("j", i + 1):
                    a.stat(x)
    return w


def test_a_consume_is_under_loops_of_fixed_count(tmp_path):
    """`consume`'s position is the row-major ordinal of its enclosing frames at fixed counts, so
    a loop around it whose count varies with an enclosing loop repeats positions: `loop i < 3 {
    loop j < 3 - i { stat consume d } }` statted `d/f0002` three times. Both checkers and the
    builder refuse it, naming the loop, with one message (V6, RC1 review)."""
    l0, l1 = "actors/gpu/body/0/loop/body/0", "actors/gpu/body/0/loop/body/1"

    def want(at, lp):
        return (f"t: {at}: a `consume` of `d` under a loop whose count varies with an enclosing loop ({lp}): "
                "its position is the row-major ordinal of the enclosing loops at fixed counts, so a count that "
                "varies repeats positions and draws the same samples, a reuse the job does not have; give the "
                "loop a fixed count (the most it can be, with a `cond`, the builder's `when`, inside to skip the "
                "rest) (V6)")

    runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou"))
    for shape, at, lp in [
        ("to", f"{l0}/loop/body/0/stat/file", f"{l0}/loop"),
        ("from", f"{l1}/loop/body/0/stat/file", f"{l1}/loop"),
        ("draw", f"{l1}/loop/body/0/stat/file", f"{l1}/loop"),
        ("parallel", f"{l0}/parallel/body/0/loop/body/0/stat/file", f"{l0}/parallel"),
    ]:
        with pytest.raises(BuildError) as e:
            _consume_under(shape).build()
        assert want(at, lp) in str(e.value), str(e.value)
        # the runner says the same of the same document
        if runner.exists():
            f = tmp_path / f"{shape}.ast.json"
            f.write_text(json.dumps(_consume_under(shape).build(validate=False)))
            out = subprocess.run([str(runner), "check", str(f)], capture_output=True, text=True)
            assert out.returncode != 0 and want(at, lp) in out.stdout + out.stderr, out.stdout + out.stderr
    # a fixed count, the rest skipped by a `when`; a count fixed for the actor; a varying loop
    # inside the `consume`'s, not around it: accepted
    for shape in ("when", "actor_draw", "inside"):
        _consume_under(shape).build()


def _size_errs(size):
    from aeiou.validate import _load
    _, check = _load()
    ast = {"ast": "0.36", "name": "t",
           "datasets": {"d": {"layout": "whole", "access": "indexed", "pattern": "d/f{id:04}", "count": 4,
                              "size": size, "seed": 1}},
           "actors": {"gpu": {"body": [{"stat": {"file": {"file": {"dataset": "d", "id": 0}}}}]}}}
    return check.Check(ast, "t").run()


def test_a_dataset_size_is_judged_and_printed_as_the_runner_judges_and_prints_it():
    """Rule V25 rounds a size as the runner rounds a draw (`f64::round`, `rng.rust_round`'s
    algorithm), not `int(abs(x) + 0.5)`, which refused -0.49999999999999994 and printed
    -(2^52 + 1) as -(2^52 + 2); every digit printed, as the runner prints it. A size that is no
    finite number is refused with the runner's message, not a traceback (RC1 review)."""
    def below(n):
        return [f"t: datasets/d/size: a size below 0: it can be {n} (V25)"]

    infinite = ["t: datasets/d/size: a size that is not a finite number (V25)"]
    assert _size_errs(-0.49999999999999994) == []
    assert _size_errs(-0.5) == below(-1)
    assert _size_errs(-4503599627370497.0) == below(-4503599627370497)
    assert _size_errs(-1e20) == below(-100000000000000000000)
    assert _size_errs({"mul": [-1e308, 10]}) == infinite
    assert _size_errs({"mul": [1e308, 10]}) == infinite
    assert _size_errs({"add": [{"mul": [1e308, 10]}, {"mul": [-1e308, 10]}]}) == infinite


def test_min_above_max_is_judged_and_printed_as_the_runner_judges_and_prints_it():
    """`min` above `max` is compared as the runner's clamp compares, in f64 (2^53 + 1 is not
    above 2^53 there), and printed with Python's repr, which the runner's message now uses too
    (RC1 review). The same comparison where rule V3 believes a `min` only under a `max` not below it."""
    from aeiou.validate import _load
    _, check = _load()
    assert _size_errs({"normal": {"mean": 0, "sd": 1, "min": 1e20, "max": 1e19}}) == [
        "t: datasets/d/size: normal: min 1e+20 is above max 1e+19"]
    assert _size_errs({"lognormal": {"median": 1, "sigma": 1.0, "min": 1e-5, "max": 1e-7}}) == [
        "t: datasets/d/size: lognormal: min 1e-05 is above max 1e-07"]
    assert _size_errs({"normal": {"mean": 0, "sd": 1, "min": 9007199254740993, "max": 9007199254740992}}) == []
    chain = _v3_chain({"normal": {"mean": 5, "sd": 1, "min": 9007199254740993, "max": 9007199254740992}})
    assert check.Check(chain, "x").run() == []


def test_a_size_that_is_not_a_number_is_refused_whatever_the_order():
    """A size whose least value is not a number (`inf - inf`) is judged as the runner judges it
    whatever the order of a `mixture`'s arms or of a `min`'s or `max`'s operands, and in the
    clamp of a `normal`: Python's `min` answered by argument order where the runner's
    `f64::min` dropped the NaN (RC1 review). An arm of `+inf` is no finite size either, and
    outranks an arm unbounded below."""
    nan = {"add": [{"mul": [1e308, 10]}, {"mul": [-1e308, 10]}]}

    def arm(x):
        return {"weight": 1, "dist": {"const": x}}

    normal = {"weight": 1, "dist": {"normal": {"mean": 0, "sd": 1}}}
    infinite = ["t: datasets/d/size: a size that is not a finite number (V25)"]
    for a, b in [(arm(nan), arm(5)), (arm(nan), arm(-3)), (arm({"mul": [1e308, 10]}), arm(5)), (arm(nan), normal)]:
        assert _size_errs({"mixture": [a, b]}) == infinite
        assert _size_errs({"mixture": [b, a]}) == infinite
    for op, x in [("min", 5), ("max", -5)]:
        assert _size_errs({op: [nan, x]}) == infinite
        assert _size_errs({op: [x, nan]}) == infinite
    assert _size_errs({"normal": {"mean": nan, "sd": 0, "min": 5}}) == infinite
    assert _size_errs({"normal": {"mean": nan, "sd": 0, "max": -5}}) == infinite
    assert _size_errs({"normal": {"mean": 0, "sd": 1, "min": nan, "max": 5}}) == infinite
    # a weight of 0 is never drawn
    assert _size_errs({"mixture": [{"weight": 0, "dist": {"const": nan}}, arm(5)]}) == []


def test_a_channel_or_loader_inside_a_fork_is_refused():
    """V26 (RC1 regression review), as the runner has it: a `channel` or `loader` inside a
    `parallel` or `loader` body is refused, at any depth; one declared by the actor and used by
    its sub-actors, or declared again in each iteration of the actor's loop, is not."""
    from aeiou.validate import _load
    _, check = _load()

    def errs(*body):
        return check.Check({"ast": "0.36", "name": "v26", "actors": {"gpu": {"body": list(body)}}}, "v26").run()

    chan = {"channel": {"name": "c", "capacity": 2}}

    def loader(*body):
        return {"loader": {"name": "q", "index": "b", "workers": 2, "prefetch": 1, "batches": 2, "body": list(body)}}

    def par(*body):
        return {"parallel": {"index": "p", "width": 2, "body": list(body)}}

    put_take = [{"put": {"channel": "c", "seq": {"index": "p"}}}, {"take": {"channel": "c"}}]
    take_q = {"loop": {"index": "s", "to": 2, "body": [{"take": {"channel": "q"}}]}}
    compute = {"compute": {"ns": 1}}
    # accepted: the actor declares, its sub-actors put and take; a channel and a loader per iteration
    assert errs(chan, par(*put_take)) == []
    assert errs({"loop": {"index": "e", "to": 2, "body": [chan, loader(compute), par(*put_take), take_q]}}) == []
    for body, path in [
        ([par(chan, *put_take)], "parallel/body/0/channel"),
        ([loader(chan), take_q], "loader/body/0/channel"),
        ([par(loader(compute), take_q)], "parallel/body/0/loader"),
        ([loader(par(chan)), take_q], "loader/body/0/parallel/body/0/channel"),
    ]:
        kind = path.rsplit("/", 1)[1]
        e = errs(*body)
        assert len(e) == 1, e
        assert e[0].startswith(f"v26: actors/gpu/body/0/{path}: a `{kind}` inside a `parallel` or `loader` body")
        assert e[0].endswith("(V26)")


NON_JSON = ["NaN", "Infinity", "-Infinity", "1e400", "-1e400"]


@pytest.mark.parametrize("lit", NON_JSON)
def test_non_json_numbers_are_refused_as_the_runner_refuses_them(tmp_path, lit):
    """Python's `json` takes `NaN`, `Infinity`, and `-Infinity`, and reads `1e400` as an
    infinity; the runner's serde_json refuses all of them at parse time. check.py crashed on
    such an AST and the builder's tools (emit.load, so aeiou-params, aeiou-catalog, aeiou-build
    --check) took it (RC1 review): every reader refuses it, as `aeiou check` does, wherever the
    literal sits (a scalar, inside an array, inside an object)."""
    from aeiou.usage import UsageError
    text = ast_path("file_per_sample").read_text(encoding="utf-8")
    assert text.count('"default": 1300') == 1
    for i, sub in enumerate([lit, f"[1, {lit}]", f'{{"x": [{lit}]}}']):
        f = tmp_path / f"t{i}.ast.json"
        f.write_text(text.replace('"default": 1300', f'"default": {sub}', 1), encoding="utf-8")
        out = subprocess.run([sys.executable, str(ROOT / "schema" / "check.py"), str(f)], capture_output=True, text=True)
        assert out.returncode == 1 and out.stdout.splitlines()[0] == f"FAIL {f.name}", out.stdout + out.stderr
        assert f"{f.name}: not an abstract (" in out.stdout and "Traceback" not in out.stderr, out.stdout + out.stderr
        with pytest.raises(UsageError, match="not an abstract"):
            emit.load(f)
        runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou"))
        if runner.exists():
            out = subprocess.run([str(runner), "check", str(f)], capture_output=True, text=True)
            assert out.returncode == 1 and "not an abstract (" in out.stdout + out.stderr, out.stdout + out.stderr
    # a valid document reads the same, and hashes the same, as plain json reads it
    for p in sorted(WORKLOADS.rglob("*.ast.json")):
        t = p.read_text(encoding="utf-8")
        assert emit.loads(t) == json.loads(t)


def test_non_finite_floats_authored_are_refused_with_their_path(tmp_path):
    """A NaN or infinity a script slips past the builder's scalar checks (a framing column's
    weight, a format writer's option) has no JSON form: the build refused it only when the
    writer's `allow_nan=False` raised, as "ValueError at line 258", and a hermetic child printed
    a traceback (RC1 review). validate() names it, in process and in the hermetic child."""
    script = tmp_path / "nanw.py"
    script.write_text("from aeiou import Workload, uniform\n"
                      "w = Workload('nanw')\n"
                      "ds = w.dataset('d', pattern='d/{id}.tfr', layout='compound', access='stream', count=4,\n"
                      "               samples_per_file=2, size=uniform(100, 200), seed=1,\n"
                      "               format={'class': 'tfrecord', 'framing': {'unit': 1, 'columns': [{'weight': float('nan')}],\n"
                      "                       'writer': {'x': float('inf')}}})\n"
                      "with w.actor('gpu') as g:\n"
                      "    g.compute(1)\n")
    want = ["nanw: datasets/d/format/framing/columns/0/weight: nan is not a JSON number",
            "nanw: datasets/d/format/framing/writer/x: inf is not a JSON number"]
    for flags in ([], ["--hermetic"]):
        r = _run_cli([*flags, "-o", tmp_path, script])
        assert r.returncode == 1, r.stderr
        assert all(w in r.stderr for w in want) and "Traceback" not in r.stderr and "ValueError" not in r.stderr, r.stderr
        assert not (tmp_path / "nanw.ast.json").exists()


def test_a_channel_a_loaders_workers_use_is_declared_once_or_beside_it():
    """V26 (RC1 regression review), as the runner has it: a channel a loader's workers put or
    take on is declared at one site, outside every loop or in the body the loader is in, the
    loader declared at one site; the workers run beside the actor, so one declared again under
    them was the old channel or the new one as timing had it."""
    from aeiou.validate import _load
    _, check = _load()

    def errs(*body):
        return check.Check({"ast": "0.36", "name": "v26", "actors": {"gpu": {"body": list(body)}}}, "v26").run()

    chan = {"channel": {"name": "c", "capacity": 2}}

    made = iter(range(100))

    def loader(name, *body):
        # each loader's index a name of its own (V38, contract 0.33): `b` in its body is its own
        b = f"b{next(made)}"
        body = json.loads(json.dumps(list(body)).replace('{"index": "b"}', '{"index": "%s"}' % b))
        return {"loader": {"name": name, "index": b, "workers": 2, "prefetch": 1, "batches": 2, "body": body}}

    def lp(*body):
        return {"loop": {"index": "e", "to": 2, "body": list(body)}}

    def cond(*body):
        return {"cond": {"if": 1, "then": list(body)}}

    lput = loader("q", {"put": {"channel": "c", "seq": {"index": "b"}}})
    ltake = loader("q", {"take": {"channel": "c"}})
    compute = {"compute": {"ns": 1}}
    # accepted: declared once, outside every loop; declared beside the loader in its loop
    assert errs(chan, lp(lput)) == []
    assert errs(lp(chan, lput)) == []
    assert errs(cond(chan), lp(lput)) == []
    for body, path, kind, ch in [
        ([chan, lput, lp(chan)], "1/loader/body/0", "put", "c"),
        ([lp(chan), lput], "1/loader/body/0", "put", "c"),
        ([chan, lput, chan], "1/loader/body/0", "put", "c"),
        ([lp(chan), ltake], "1/loader/body/0", "take", "c"),
        ([lp(chan, cond(lput))], "0/loop/body/1/cond/then/0/loader/body/0", "put", "c"),
        ([loader("q", compute), lp(chan, lput)], "1/loop/body/1/loader/body/0", "put", "c"),
        ([lp(loader("r", compute)), loader("q", {"take": {"channel": "r"}})], "1/loader/body/0", "take", "r"),
    ]:
        e = errs(*body)
        assert len(e) == 1, e
        assert e[0].startswith(f"v26: actors/gpu/body/{path}/{kind}: a `{kind}` on channel `{ch}` inside a `loader` body")
        assert "would depend on timing" in e[0] and e[0].endswith("(V26)")


def test_a_value_of_a_kind_the_runner_refuses_is_refused_at_check():
    """V27 (RC1 review, R18), as the runner has it: a value whose kind the document shows (a
    literal, a parameter by its value in effect, a binding by its value) where the runner
    refuses that kind is refused at check time, not when the run reaches it: `"count": "gpus"`
    passed both checkers and failed `run` with "expected an integer, got str". A float or a
    bool where an integer is needed is read as the runner reads it, and a kind the document
    does not show (a draw, a `cond` whose arms differ) is left to the run."""
    from aeiou.validate import _load
    _, check = _load()

    def errs(count, *body):
        actor = {"body": list(body)}
        if count is not None:
            actor["count"] = count
        return check.Check({
            "ast": "0.36", "name": "v27",
            "params": {"s": {"default": "x"}, "n": {"default": 2}, "d": {"default": {"uniform": {"lo": 1, "hi": 4}}},
                       "a": {"default": [1, 2]}},
            "datasets": {"ds": {"layout": "whole", "access": "indexed", "pattern": "d/f{id:04}", "count": 4, "size": 10, "seed": 1}},
            "namespaces": {"o": {"pattern": "o/{name}-{k:03}", "fields": {"name": "str", "k": "int"}, "size": 10, "seed": 2}},
            "actors": {"gpu": actor}}, "v27").run()

    def compute(ns):
        return {"compute": {"ns": ns}}

    def obj(name, k):
        return {"open": {"file": {"object": {"namespace": "o", "fields": {"name": name, "k": k}}}, "flags": ["WRONLY", "CREAT"]}}

    # accepted: what the runner reads as an integer, and what the document does not show
    for count, body in [
        (1.5, [compute(True)]),
        ({"param": "n"}, [compute({"draw": {"param": "d"}})]),
        ({"actor": "count"}, [compute({"cond": {"if": True, "then": 1, "else": "x"}})]),
        (1, [{"let": {"name": "x", "value": 3}}, compute({"add": [{"ref": "x"}, 1.5]})]),
        (1, [obj({"param": "s"}, 1.5)]),
        (None, [compute(1)]),
    ]:
        assert errs(count, *body) == [], (count, body)
    for count, body, want in [
        ("gpus", [compute(1)], "actors/gpu/count: expected an integer, got a string (V27)"),
        ({"param": "s"}, [compute(1)], "actors/gpu/count: expected an integer, got a string (V27)"),
        (1, [compute({"param": "d"})], "actors/gpu/body/0/compute/ns: expected an integer, got a distribution (V27)"),
        (1, [compute({"param": "a"})], "actors/gpu/body/0/compute/ns: expected an integer, got an array (V27)"),
        (1, [{"let": {"name": "x", "value": "x"}}, {"let": {"name": "y", "value": {"ref": "x"}}}, compute({"ref": "y"})],
         "actors/gpu/body/2/compute/ns: expected an integer, got a string (V27)"),
        (1, [{"let": {"name": "f", "value": {"file": {"dataset": "ds", "id": 0}}}}, compute({"ref": "f"})],
         "actors/gpu/body/1/compute/ns: expected an integer, got a handle (V27)"),
        (1, [compute({"add": [1, True]})], "actors/gpu/body/0/compute/ns/1: expected a number, got a bool (V27)"),
        (1, [compute({"neg": {"elem": {"array": "a", "index": "x"}}})], "actors/gpu/body/0/compute/ns/index: expected an integer, got a string (V27)"),
        (1, [compute({"cond": {"if": 0.5, "then": 1, "else": 2}})], "actors/gpu/body/0/compute/ns/if: expected a condition, got a float (V27)"),
        (1, [compute({"draw": {"normal": {"mean": "m", "sd": 1, "min": 0}}})], "actors/gpu/body/0/compute/ns/mean: expected a number, got a string (V27)"),
        (1, [{"loop": {"index": "i", "to": {"cond": {"if": True, "then": "a", "else": "b"}}, "body": []}}],
         "actors/gpu/body/0/loop/to: expected an integer, got a string (V27)"),
        (1, [{"stat": {"file": {"pick": {"dataset": "ds", "dist": "x"}}}}], "actors/gpu/body/0/stat/file/dist: expected an integer, got a string (V27)"),
        (1, [obj("a", True)], "actors/gpu/body/0/open/file/fields/k: expected an integer, got a bool (V27)"),
        (1, [obj(3, 1)], "actors/gpu/body/0/open/file/fields/name: expected a string, got an integer (V27)"),
    ]:
        assert errs(count, *body) == [f"v27: {want}"], (count, body)


def test_a_take_inside_a_loader_body_is_refused():
    """V26 (RC1 review, R20), as the runner has it: a `take` inside a `loader` body, at any
    depth, is refused; the workers run beside each other and the actor, so which of them took
    the item the actor put, and whether the run finished, was timing. A loader's body puts."""
    from aeiou.validate import _load
    _, check = _load()

    def errs(*body):
        return check.Check({"ast": "0.36", "name": "v26", "actors": {"gpu": {"body": list(body)}}}, "v26").run()

    chan = {"channel": {"name": "c", "capacity": 4}}

    made = iter(range(100))

    def loader(name, *body):
        # each loader's index a name of its own (V38, contract 0.33): `b` in its body is its own
        b = f"b{next(made)}"
        body = json.loads(json.dumps(list(body)).replace('{"index": "b"}', '{"index": "%s"}' % b))
        return {"loader": {"name": name, "index": b, "workers": 2, "prefetch": 1, "batches": 8, "body": body}}

    take = {"take": {"channel": "c"}}
    take_q = {"take": {"channel": "q"}}
    feed = {"loop": {"index": "j", "to": 8, "body": [{"put": {"channel": "c", "seq": {"index": "j"}}}, take_q]}}
    # accepted: the loader's body puts, the actor takes
    assert errs(chan, loader("q", {"put": {"channel": "c", "seq": {"index": "b"}}}), {"loop": {"index": "j", "to": 8, "body": [take_q, take]}}) == []
    for body, path, ch in [
        ([chan, loader("q", {"compute": {"ns": 1000}}, take), feed], "1/loader/body/1", "c"),
        ([chan, loader("q", {"loop": {"index": "i", "to": 1, "body": [{"cond": {"if": 1, "then": [take]}}]}}), feed], "1/loader/body/0/loop/body/0/cond/then/0", "c"),
        ([chan, loader("q", {"parallel": {"index": "p", "width": 1, "body": [take]}}), feed], "1/loader/body/0/parallel/body/0", "c"),
        ([loader("r", {"compute": {"ns": 1}}), loader("q", {"take": {"channel": "r"}}), {"loop": {"index": "j", "to": 8, "body": [take_q]}}], "1/loader/body/0", "r"),
    ]:
        assert errs(*body) == [f"v26: actors/gpu/body/{path}/take: a `take` on channel `{ch}` inside a `loader` body: the loader's workers run beside each other and the actor, so which of them took which item, and whether the run finished, would depend on timing; take in the actor, a loader's body only puts (V26)"]


def test_duplicate_keys_and_lone_surrogates_are_refused_as_the_runner_refuses_them(tmp_path):
    """Bug 76's `loads` still took JSON the runner's serde_json refuses (RC1 review, R21): a
    repeated field (`"name": "x", "name": "y"`, serde: "duplicate field `name`") and a `\\u`
    escape of half a UTF-16 pair (serde: "unexpected end of hex escape"); check.py said `ok`
    and `aeiou check` FAIL. Every reader refuses both now, a surrogate in a key too. A
    repeated key of a map (`params`) the runner reads as its last value; no writer repeats a
    key, so the Python readers refuse that as well."""
    from aeiou.usage import UsageError
    text = ast_path("file_per_sample").read_text(encoding="utf-8")
    name = '"name": "file_per_sample"'
    runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou"))
    for i, (old, new, said, runner_refuses) in enumerate([
        (name, f'{name}, {name}', "duplicate field `name`", True),
        (name, '"name": "file_per\\ud800sample"', "lone surrogate in hex escape (\\ud800)", True),
        (name, '"name": "file_per_sample\\udc00"', "lone surrogate in hex escape (\\udc00)", True),
        ('"params": {', '"params": {"a\\ud800": {"default": 1}, ', "lone surrogate in hex escape (\\ud800)", True),
        ('"params": {', '"params": {"step_time": {"default": 1}, ', "duplicate field `step_time`", False),
    ]):
        f = tmp_path / f"t{i}.ast.json"
        assert old in text
        f.write_text(text.replace(old, new, 1), encoding="utf-8")
        out = subprocess.run([sys.executable, str(ROOT / "schema" / "check.py"), str(f)], capture_output=True, text=True)
        assert out.returncode == 1 and out.stdout.splitlines()[:2] == [f"FAIL {f.name}", f"  {f.name}: not an abstract ({said})"], out.stdout + out.stderr
        with pytest.raises(UsageError, match="not an abstract"):
            emit.load(f)
        if runner.exists() and runner_refuses:
            out = subprocess.run([str(runner), "check", str(f)], capture_output=True, text=True)
            assert out.returncode == 1 and f"FAIL {f.name}" in out.stdout, out.stdout + out.stderr
    # a whole pair is one character, not a lone surrogate
    assert emit.loads('{"a": "\\ud83d\\ude00"}') == {"a": "\U0001F600"}
    # a valid document (every committed abstract and parameter file) reads as plain json reads it
    for p in sorted(WORKLOADS.rglob("*.json")):
        t = p.read_text(encoding="utf-8")
        assert emit.loads(t) == json.loads(t), p


def test_a_parameter_defined_through_itself_is_refused_with_its_cycle(tmp_path):
    """A parameter whose default names itself (`{"const": {"param": "pa"}}`), read as a dataset's
    size, overflowed the stack of `aeiou check` (exit 134) and raised RecursionError in
    check.py (RC1 review, R22): the rules that follow a `param` to its value (V3, V25) never
    returned. Both checkers refuse every parameter on a cycle, with the cycle, the same path
    and message, and judge the document no further; a parameter naming another is accepted."""
    def doc(params):
        return json.dumps({"ast": "0.36", "name": "cyc", "params": params,
                           "datasets": {"d": {"layout": "whole", "access": "indexed", "pattern": "d/f{id:04}", "count": 4,
                                              "size": {"param": "pa"}, "seed": 1}},
                           "actors": {"gpu": {"body": [{"stat": {"file": {"file": {"dataset": "d", "id": {"draw": {"param": "pa"}}}}}}]}}})
    runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou"))
    for i, (params, want) in enumerate([
        ({"pa": {"default": {"const": {"param": "pa"}}}}, ["params/pa: parameter `pa` is defined through itself (pa -> pa) (V1)"]),
        ({"pa": {"default": {"mixture": [{"weight": 1, "dist": {"param": "pb"}}]}},
          "pb": {"default": {"normal": {"mean": {"add": [{"param": "pc"}, 1]}, "sd": 1, "min": 1}}},
          "pc": {"default": {"const": {"param": "pa"}}}, "pd": {"default": {"const": {"param": "pa"}}}},
         ["params/pa: parameter `pa` is defined through itself (pa -> pb -> pc -> pa) (V1)",
          "params/pb: parameter `pb` is defined through itself (pb -> pc -> pa -> pb) (V1)",
          "params/pc: parameter `pc` is defined through itself (pc -> pa -> pb -> pc) (V1)"]),
        ({"pa": {"default": {"mixture": [{"weight": 1, "dist": {"param": "pb"}}]}}, "pb": {"default": {"const": 3}}}, []),
    ]):
        f = tmp_path / f"c{i}.ast.json"
        f.write_text(doc(params), encoding="utf-8")
        out = subprocess.run([sys.executable, str(ROOT / "schema" / "check.py"), str(f)], capture_output=True, text=True)
        assert "Traceback" not in out.stderr, out.stderr
        got = sorted(ln.split(": ", 1)[1] for ln in out.stdout.splitlines() if "(V1)" in ln)
        assert got == want and out.returncode == (1 if want else 0), out.stdout + out.stderr
        if runner.exists():
            r = subprocess.run([str(runner), "check", str(f)], capture_output=True, text=True)
            got = sorted(ln.strip().split(": ", 1)[1] for ln in r.stdout.splitlines() if "(V1)" in ln)
            assert got == want and r.returncode == (1 if want else 0), r.stdout + r.stderr


def test_a_draw_of_a_kind_the_runner_refuses_is_refused_at_check(tmp_path):
    """V27 (RC1 review, R25), as the runner has it: a draw yields a kind the document shows (a
    `const` its argument's, an `empirical` of one kind of value that kind, a `mixture` or `cond`
    whose arms yield one kind that kind, a parameter whose value is a distribution what that
    distribution yields), judged where the drawn value is read: `pa` given `{"const": {"param":
    "pb"}}` with `pb` a distribution, drawn as a `compute`'s `ns`, passed both checkers and
    failed `run` with "expected an integer, got dist". What the document does not show is left
    to the run, and a value a parameter file gives is held to it too."""
    from aeiou.validate import _load
    _, check = _load()
    U = {"uniform": {"lo": 1, "hi": 4}}

    def doc(size, *body):
        return {"ast": "0.36", "name": "v27",
                "params": {"n": {"default": 3}, "d": {"default": U}, "cd": {"default": {"const": {"param": "d"}}},
                           "cn": {"default": {"const": {"param": "n"}}}, "cs": {"default": {"const": "x"}}},
                "datasets": {"ds": {"layout": "whole", "access": "indexed", "pattern": "d/f{id:04}", "count": 4, "size": size, "seed": 1}},
                "namespaces": {"o": {"pattern": "o/{name}-{k:03}", "fields": {"name": "str", "k": "int"}, "size": 10, "seed": 2}},
                "actors": {"gpu": {"body": list(body)}}}

    def errs(size, *body):
        return check.Check(doc(size, *body), "v27").run()

    def compute(ns):
        return {"compute": {"ns": ns}}

    def obj(name, k):
        return {"open": {"file": {"object": {"namespace": "o", "fields": {"name": name, "k": k}}}, "flags": ["WRONLY", "CREAT"]}}

    redraw = {"let": {"name": "x", "value": {"draw": {"param": "cd"}}}}
    accepted = [
        ({"param": "cn"}, [compute({"draw": {"param": "cn"}})]),
        (10, [compute({"draw": {"cond": {"if": True, "then": {"param": "cn"}, "else": U}}})]),
        (10, [compute({"draw": {"mixture": [{"weight": 1, "dist": None}, {"weight": 1, "dist": 2}]}})]),
        (10, [redraw, compute({"draw": {"ref": "x"}})]),
        (10, [obj({"draw": {"param": "cs"}}, {"draw": {"empirical": {"values": [1.5, 2], "weights": [1, 1]}}})]),
    ]
    for size, body in accepted:
        assert errs(size, *body) == [], (size, body)
    refused = [
        (10, [compute({"draw": {"param": "cd"}})], "actors/gpu/body/0/compute/ns: expected an integer, got a distribution (V27)"),
        (10, [compute({"draw": {"const": {"param": "d"}}})], "actors/gpu/body/0/compute/ns: expected an integer, got a distribution (V27)"),
        (10, [compute({"draw": {"mixture": [{"weight": 1, "dist": {"param": "cd"}}]}})],
         "actors/gpu/body/0/compute/ns: expected an integer, got a distribution (V27)"),
        (10, [compute({"draw": {"param": "cs"}})], "actors/gpu/body/0/compute/ns: expected an integer, got a string (V27)"),
        (10, [compute({"add": [1, {"draw": {"empirical": {"values": ["a", "b"], "weights": [1, 1]}}}]})],
         "actors/gpu/body/0/compute/ns/1: expected a number, got a string (V27)"),
        (10, [{"cond": {"if": {"draw": {"const": 0.5}}, "then": []}}], "actors/gpu/body/0/cond/if: expected a condition, got a float (V27)"),
        (10, [redraw, compute({"ref": "x"})], "actors/gpu/body/1/compute/ns: expected an integer, got a distribution (V27)"),
        (10, [obj("a", {"draw": {"param": "cs"}})], "actors/gpu/body/0/open/file/fields/k: expected an integer, got a string (V27)"),
        (10, [{"stat": {"file": {"pick": {"dataset": "ds", "dist": {"param": "cd"}}}}}],
         "actors/gpu/body/0/stat/file/dist: expected an integer, got a distribution (V27)"),
        ({"const": {"param": "d"}}, [compute(1)], "datasets/ds/size: expected an integer, got a distribution (V27)"),
        ({"mixture": [{"weight": 1, "dist": None}]}, [compute(1)], "datasets/ds/size: expected an integer, got null (V27)"),
    ]
    for size, body, want in refused:
        assert errs(size, *body) == [f"v27: {want}"], (size, body)
    # a parameter drawn through itself is V1's, and following it does not recurse
    cyc = doc(10, compute(1))
    cyc["params"]["n"] = {"default": {"uniform": {"lo": {"draw": {"param": "n"}}, "hi": 9}}}
    assert check.Check(cyc, "v27").run() == ["v27: params/n: parameter `n` is defined through itself (n -> n) (V1)"]
    # the runner refuses the same documents with the same messages, and a parameter file giving
    # `cn` the const of a distribution is refused by aeiou-params check and the run alike
    runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).resolve()
    if runner.exists():
        for i, (size, body, *want) in enumerate(accepted + refused):
            f = tmp_path / f"c{i}.ast.json"
            f.write_text(json.dumps(doc(size, *body)), encoding="utf-8")
            r = subprocess.run([str(runner), "check", str(f)], capture_output=True, text=True)
            got = [ln.strip() for ln in r.stdout.splitlines() if "(V27)" in ln]
            assert got == [f"v27: {w}" for w in want] and r.returncode == (1 if want else 0), r.stdout + r.stderr
    a, f = tmp_path / "v27.ast.json", tmp_path / "v27.params.json"
    a.write_text(json.dumps(doc(10, compute({"draw": {"param": "cn"}}))), encoding="utf-8")
    f.write_text(json.dumps({"params_version": 2, "abstract": "v27", "params": {"cn": {"default": {"const": {"param": "d"}}}}}), encoding="utf-8")
    want = "v27: actors/gpu/body/0/compute/ns: expected an integer, got a distribution (V27)"
    r = subprocess.run([sys.executable, "-m", "aeiou.params", "check", str(a), str(f)], capture_output=True, text=True,
                       cwd=str(BUILDER), env={**os.environ, "PYTHONPATH": str(BUILDER)})
    assert r.returncode == 1 and want in r.stdout, r.stdout + r.stderr
    if runner.exists():
        r = subprocess.run([str(runner), "dry-run", "--replicas", "1", str(a), "--params-file", str(f)], capture_output=True, text=True, cwd=str(tmp_path))
        assert r.returncode == 1 and want in r.stderr, r.stderr


def test_a_comparison_or_array_read_the_runner_refuses_is_refused_at_check(tmp_path):
    """V27 (RC1 review, R26), as the runner has it: the runner compares two numbers, two
    strings, two bools, two handles, or `null` with anything, so `{"eq": [1, "a"]}` as a
    condition passed both checkers and failed `run` with "eq: cannot compare int with str"; an
    `elem`, `len`, or `sum` of a parameter that is not an array, or a `sum` of one holding other
    than numbers, likewise. What the document does not show is left to the run, and a value a
    parameter file gives is held to it too."""
    from aeiou.validate import _load
    _, check = _load()

    def doc(body):
        return {"ast": "0.36", "name": "v27",
                "params": {"n": {"default": 3}, "s": {"default": "x"}, "z": {"default": None}, "arr": {"default": [1, 2.5]},
                           "sarr": {"default": ["a", "b"]}, "d": {"default": {"uniform": {"lo": 1, "hi": 4}}}},
                "datasets": {"ds": {"layout": "whole", "access": "indexed", "pattern": "d/f{id:04}", "count": 4, "size": 10, "seed": 1}},
                "actors": {"gpu": {"body": [{"let": {"name": "h", "value": {"file": {"dataset": "ds", "id": 0}}}}, body]}}}

    def when(c):
        return {"cond": {"if": c, "then": [{"compute": {"ns": 1}}]}}

    def compute(ns):
        return {"compute": {"ns": ns}}

    accepted = [
        when({"eq": [1, 2.5]}),
        when({"lt": [{"param": "s"}, "a"]}),
        when({"ne": [True, {"lt": [1, 2]}]}),
        when({"eq": [None, {"param": "d"}]}),
        when({"eq": [{"ref": "h"}, {"ref": "h"}]}),
        when({"eq": [{"add": [1, 2]}, "a"]}),
        when({"eq": [{"elem": {"array": "sarr", "index": 0}}, "a"]}),
        compute({"add": [{"len": "sarr"}, {"sum": "arr"}]}),
    ]
    for body in accepted:
        assert check.Check(doc(body), "v27").run() == [], body
    refused = [
        (when({"eq": [1, "a"]}), "actors/gpu/body/1/cond/if: eq: cannot compare an integer with a string (V27)"),
        (when({"ge": [{"param": "n"}, True]}), "actors/gpu/body/1/cond/if: ge: cannot compare an integer with a bool (V27)"),
        (when({"not": {"ne": [{"param": "d"}, {"param": "d"}]}}),
         "actors/gpu/body/1/cond/if: ne: cannot compare a distribution with a distribution (V27)"),
        (when({"lt": [{"ref": "h"}, {"elem": {"array": "sarr", "index": 1}}]}),
         "actors/gpu/body/1/cond/if: lt: cannot compare a handle with a string (V27)"),
        (when({"eq": [{"param": "arr"}, {"count": "ds"}]}), "actors/gpu/body/1/cond/if: eq: cannot compare an array with an integer (V27)"),
        (compute({"len": "n"}), "actors/gpu/body/1/compute/ns: len: parameter `n` is not an array (V27)"),
        (compute({"elem": {"array": "z", "index": 0}}), "actors/gpu/body/1/compute/ns: elem: parameter `z` is not an array (V27)"),
        (compute({"sum": "sarr"}), "actors/gpu/body/1/compute/ns: sum: an element of `sarr` is a string (V27)"),
    ]
    for body, want in refused:
        assert check.Check(doc(body), "v27").run() == [f"v27: {want}"], body
    # the runner refuses the same documents with the same messages, and a parameter file giving
    # `arr` a string element is refused by aeiou-params check and the run alike
    runner = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).resolve()
    if runner.exists():
        for i, (body, *want) in enumerate([(b,) for b in accepted] + refused):
            f = tmp_path / f"c{i}.ast.json"
            f.write_text(json.dumps(doc(body)), encoding="utf-8")
            r = subprocess.run([str(runner), "check", str(f)], capture_output=True, text=True)
            got = [ln.strip() for ln in r.stdout.splitlines() if "(V27)" in ln]
            assert got == [f"v27: {w}" for w in want] and r.returncode == (1 if want else 0), r.stdout + r.stderr
    a, f = tmp_path / "v27.ast.json", tmp_path / "v27.params.json"
    a.write_text(json.dumps(doc(compute({"sum": "arr"}))), encoding="utf-8")
    f.write_text(json.dumps({"params_version": 2, "abstract": "v27", "params": {"arr": {"default": [4, "a"]}}}), encoding="utf-8")
    want = 'arr[1]: the default is a number, the value "a" is not'
    r = subprocess.run([sys.executable, "-m", "aeiou.params", "check", str(a), str(f)], capture_output=True, text=True,
                       cwd=str(BUILDER), env={**os.environ, "PYTHONPATH": str(BUILDER)})
    assert r.returncode == 1 and want in r.stdout, r.stdout + r.stderr
    if runner.exists():
        r = subprocess.run([str(runner), "dry-run", "--replicas", "1", str(a), "--params-file", str(f)], capture_output=True, text=True, cwd=str(tmp_path))
        assert r.returncode == 1 and want in r.stderr, r.stderr


def test_check_py_refuses_the_shared_refusal_cases_as_the_runner_does():
    """`runner/aeiou/tests/refusals.json`: documents with what each checker says of them, held
    by this test for check.py and by `golden.rs` for the runner (RC1 review). A case refused by
    a rule of `check.py` carries the errors both give, path and message; one the JSON Schema
    refuses carries the paths it refuses at (the runner states those rules too, in its words).
    Among them: a pattern the runner cannot parse (check.py took it), a `const` of an expression
    (check.py walked it as a distribution's arguments), a dataset field other than `{id}` and
    `{k}`, and an alias `let f = {ref: g}` of a dataset handle (a write through it passed the
    runner's V12, and a rebinding cycle sent check.py into a RecursionError), a handle chosen by
    `cond` from a dataset or input-namespace handle, and a handle position naming an integer
    (both passed both checkers)."""
    import jsonschema
    from aeiou.validate import _load
    schema, check = _load()
    validator = jsonschema.Draft202012Validator(schema)
    cases = json.loads((ROOT / "runner" / "aeiou" / "tests" / "refusals.json").read_text(encoding="utf-8"))
    assert len(cases) > 100
    for c in cases:
        ast, name = c["ast"], c["ast"]["name"]
        assert not check.int_range(ast), c["why"]
        paths = sorted({"/".join(map(str, e.absolute_path)) for e in validator.iter_errors(ast)})
        if "schema" in c:
            assert paths == c["schema"], c["why"]
            continue
        assert not paths, (c["why"], paths)
        assert check.Check(ast, name).run() == [f"{name}: {e}" for e in c["errors"]], c["why"]


# ---- contract 0.15: timelines, prev, arrays (DESIGN_REVIEW.md §3.99, brief items 71 and 72) ----

def test_a_timeline_its_publishes_reads_prev_and_an_array_serialize_and_validate():
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.timeline("tl") as tl:
            bs = a.array("bs", 3, "b", lambda b: draw(uniform(1, 9)))
            with a.parallel("k", 3, join=False) as s:
                s.compute(bs[s.index])
                s.publish(tl, v=bs[s.index], w=s.index)
            with a.loop("i", bs.len) as i:
                a.compute(5)
                x = a.let("x", a.ref("x").prev(0) + tl.published)
                a.stat(ds.file(when(x > 0, tl.entry(x - 1, "v"), 0)))
    ast = w.build()
    body = ast["actors"]["gpu"]["body"][0]["timeline"]
    assert body["name"] == "tl" and ast["ast"] == "0.40"
    arr, par, loop = body["body"]
    assert arr == {"array": {"name": "bs", "count": 3, "index": "b", "value": {"draw": {"uniform": {"lo": 1, "hi": 9}}}}}
    assert par["parallel"]["join"] is False
    assert par["parallel"]["body"][1] == {"publish": {"timeline": "tl", "values": {"v": {"elem": {"array": "bs", "index": {"index": "k"}}}, "w": {"index": "k"}}}}
    assert loop["loop"]["to"] == {"len": "bs"}
    assert loop["loop"]["body"][1]["let"]["value"] == {"add": [{"prev": {"ref": "x", "init": 0}}, {"published": "tl"}]}
    validate(ast)          # raises on an error


def test_a_parallel_joined_by_default_writes_no_join():
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.parallel("k", 2):
            pass
    assert "join" not in w.build()["actors"]["gpu"]["body"][0]["parallel"]


def _nested_timeline(a):
    with a.timeline("tl"):
        with a.timeline("tl2"):
            pass


def _array_in_loop(a):
    with a.loop("i", 2):
        a.array("bs", 1, "b", 0)


def _unjoined(a):
    with a.parallel("k", 1, join=False):
        pass


@pytest.mark.parametrize("build, needle", [
    (_unjoined, "join=False only inside a timeline"),
    (_nested_timeline, "inside a timeline"),
    (_array_in_loop, "inside a loop"),
    (lambda a: a.array("n", 1, "b", 0), "name of a parameter"),
    (lambda a: a.publish("tl"), "no values"),
])
def test_what_contract_0_15_refuses_is_refused_at_construction(build, needle):
    w, P, ds = _wl()
    with pytest.raises(BuildError, match=needle):
        with w.actor("gpu") as a:
            build(a)


# ---- contract 0.16: the seq value, a timeline's caches, lookup (DESIGN_REVIEW.md §3.99, brief item 75) ----

def test_a_seq_a_cache_and_a_lookup_serialize_and_validate():
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        disk, every = cache("disk", lru(), capacity=P.n), cache("all")
        with a.timeline("tl", caches=[disk, every]) as tl:
            with a.loop("i", 3):
                s = a.let("s", cat(prefix(a.ref("s").prev(shared(1, 4)), 4), fresh(4)))
                h = a.lookup(disk, chunk_keys(s, 4), "h")
                a.lookup(every, chunk_keys(s, 4), "g")
                a.publish(tl, p=s)
                with a.loop("c", seq_len(s) // 4, start=h) as c:
                    a.stat(ds.file(chunk_key(s, c, 4) % 1000))
    ast = w.build()
    t = ast["actors"]["gpu"]["body"][0]["timeline"]
    assert ast["ast"] == "0.40"  # a draw: `sites: "binding"` (contract 0.40)
    # a cache is one layer (contract 0.29): the list is the caches, with no `tiers` under them
    assert t["caches"] == [{"name": "disk", "order": [{"cached": "touched"}, {"cached": "pos"}], "capacity": {"param": "n"}}, {"name": "all"}]
    body = t["body"][0]["loop"]["body"]
    assert body[0]["let"]["value"] == {"cat": [{"prefix": [{"prev": {"ref": "s", "init": {"shared": {"id": 1, "n": 4}}}}, 4]}, {"fresh": 4}]}
    # a lookup is library (contract 0.23): one store that touches what it finds, `found` its hit
    whole = {"index": "j", "count": {"div": [{"seq_len": {"ref": "s"}}, 4]},
             "key": {"chunk_key": {"seq": {"ref": "s"}, "chunk": {"index": "j"}, "per": 4}}}
    assert body[1] == {"store": {"cache": "disk", "keys": whole, "present": "touch", "found": "h"}}
    assert "lookup" not in json.dumps(ast)
    assert body[4]["loop"]["from"] == {"ref": "h"}
    assert body[4]["loop"]["to"] == {"div": [{"seq_len": {"ref": "s"}}, 4]}
    assert body[4]["loop"]["body"][0]["stat"]["file"]["file"]["id"] == {"mod": [{"chunk_key": {"seq": {"ref": "s"}, "chunk": {"index": "c"}, "per": 4}}, 1000]}
    validate(ast)          # raises on an error


def test_a_byte_cache_and_its_lookup_size():
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        disk = cache("disk", lru(), capacity=1 * MiB, unit="bytes")
        with a.timeline("tl", caches=[disk]):
            a.lookup(disk, chunk_keys(a.let("s", fresh(8)), 4), "h", size=4096)
    t = w.build()["actors"]["gpu"]["body"][0]["timeline"]
    assert t["caches"][0]["unit"] == "bytes"
    assert t["body"][1]["store"]["size"] == 4096
    validate(w.build())


@pytest.mark.parametrize("build, needle", [
    (lambda a: a.lookup(cache("disk"), keys("j", 1, 0), "h"), "no timeline declares cache"),
    (lambda a: a.lookup("disk", keys("j", 1, 0), "h"), "its cache is one cache\\(...\\) made"),
    (lambda a: cache("x", lru()), "needs a capacity"),
    (lambda a: cache("x", full="wait"), "needs a capacity"),
    (lambda a: cache("x", [], capacity=3), "an empty `order`"),
    (lambda a: cache("x", full="later", capacity=3), "`skip`, `wait`, or `fail`"),
    (lambda a: cached("age"), "one of stored"),
    (lambda a: cache("x", unit="pages"), "`entries` or `bytes`"),
    (lambda a: cache("X y"), "cache"),
    (lambda a: a.acquire("slots", 1, "s"), "no timeline declares resource"),
    (lambda a: a.release("s"), "outside a timeline"),
])
def test_what_contract_0_16_refuses_is_refused_at_construction(build, needle):
    w, P, ds = _wl()
    with pytest.raises(BuildError, match=needle):
        with w.actor("gpu") as a:
            build(a)


# ---- contract 0.18: orders, holds, full, resources, now (DESIGN_REVIEW.md §3.99, brief items 72 and 75) ----

def test_an_order_holds_a_resource_and_now_serialize_and_validate():
    w, P, ds = _wl()
    vllm = [cached("freed"), -cached("pos")]
    with w.actor("gpu") as a:
        hbm = cache("hbm", vllm, capacity=P.n, full="wait")
        with a.timeline("tl", caches=[hbm], resources={"slots": 2}):
            with a.parallel("k", 3, join=False) as s:
                s.acquire("slots", 1, "slot")
                h = s.lookup(hbm, keys("j", 4, lambda j: j + s.index * 4), "h", hold="kv")
                s.stat(ds.file((h + now()) % 1000))
                s.compute(5)
                s.release("kv")
                s.release("slot")
    ast = w.build()
    t = ast["actors"]["gpu"]["body"][0]["timeline"]
    assert ast["ast"] == "0.36"
    assert t["caches"] == [{"name": "hbm", "order": [{"cached": "freed"}, {"neg": {"cached": "pos"}}],
                            "capacity": {"param": "n"}, "full": "wait"}]
    assert t["resources"] == [{"name": "slots", "capacity": 2}]
    body = t["body"][0]["parallel"]["body"]
    assert body[0] == {"acquire": {"resource": "slots", "n": 1, "hold": "slot"}}
    assert body[1]["store"] == {"cache": "hbm", "present": "touch", "hold": "kv", "found": "h",
                                "keys": {"index": "j", "count": 4, "key": {"add": [{"index": "j"}, {"mul": [{"index": "k"}, 4]}]}}}
    assert body[2]["stat"]["file"]["file"]["id"] == {"mod": [{"add": [{"ref": "h"}, {"now": {}}]}, 1000]}
    assert body[4:] == [{"release": {"hold": "kv"}}, {"release": {"hold": "slot"}}]
    validate(ast)


# ---- contract 0.19: timed eviction, eviction bodies, probe, touch, store (DESIGN_REVIEW.md §3.99) ----

def test_timed_eviction_an_eviction_body_and_ranges_serialize_and_validate():
    w, P, ds = _wl()
    # a rule reads its own cache's fill, so it is a function of the cache (contract 0.29)
    lmc = lambda me: timed(1_000_000_000, me.used * 10 >= P.n * 8, max_(1, me.entries * 2 // 10))
    with w.actor("gpu") as a:
        base = a.let("base", 7)
        g3 = cache("g3", [cached("touched"), -cached("pos")], capacity=P.n, evict=lmc,
                   on_evict=(4, lambda b: b.stat(ds.file((victim() + base) % 1000))))
        with a.timeline("tl", caches=[g3]):
            s = a.let("s", fresh(8))
            h = a.let("h", a.probe(g3, chunk_keys(s, 2), "hs"))
            a.touch(g3, chunk_keys(s, 2, 0, h))
            assert a.store(g3, chunk_keys(s, 2, h, 4, clip=False)) is None
            n = a.probe(g3, chunk_keys(s, 2, h, 4, clip=False), "ns")
            a.store(g3, chunk_keys(s, 2, h, 1))
            a.stat(ds.file(n % 1000))
            a.compute(10)
    ast = w.build()
    t = ast["actors"]["gpu"]["body"][1]["timeline"]
    got = t["caches"][0]
    assert got["evict"] == {"every": 1_000_000_000,
                            "when": {"ge": [{"mul": [{"used": "g3"}, 10]}, {"mul": [{"param": "n"}, 8]}]},
                            "count": {"max": [1, {"div": [{"mul": [{"entries": "g3"}, 2]}, 10]}]}}
    assert got["on_evict"] == {"lanes": 4, "body": [
        {"stat": {"file": {"file": {"dataset": "d", "id": {"mod": [{"add": [{"victim": {}}, {"ref": "base"}]}, 1000]}}}}}]}
    body = t["body"]
    # key ranges (contract 0.23): `chunk_keys` writes the range, cut at the sequence's end unless clip=False
    n_ = {"div": [{"seq_len": {"ref": "s"}}, 2]}
    # each range named where it is used, `j` and then the first `j_N` free (V38, contract 0.33)
    key = lambda j: {"chunk_key": {"seq": {"ref": "s"}, "chunk": {"index": j}, "per": 2}}    # noqa: E731
    # `probe` is library (contract 0.29): one `holds`, and the `run` of its array from the range's first index
    assert body[1] == {"holds": {"cache": "g3", "keys": {"index": "j", "count": n_, "key": key("j")}, "bind": "hs"}}
    assert body[2] == {"let": {"name": "h", "value": {"run": {"array": "hs", "from": 0}}}}
    assert body[3] == {"touch": {"cache": "g3", "keys": {"index": "j_1", "count": {"max": [0, {"min": [{"ref": "h"}, n_]}]}, "key": key("j_1")}}}
    after = lambda j: {"index": j, "from": {"ref": "h"}, "count": 4, "key": key(j)}    # noqa: E731
    assert body[4] == {"store": {"cache": "g3", "keys": after("j_2")}}
    assert body[5] == {"holds": {"cache": "g3", "keys": after("j_3"), "bind": "ns"}}
    frm = {"min": [{"ref": "h"}, n_]}
    assert body[6] == {"store": {"cache": "g3", "keys": {"index": "j_4", "from": frm, "count": {"max": [0, {"min": [1, {"sub": [n_, frm]}]}]}, "key": key("j_4")}}}
    assert body[7]["stat"]["file"]["file"]["id"] == {"mod": [{"run": {"array": "ns", "from": {"ref": "h"}}}, 1000]}
    assert "probe" not in json.dumps(ast) and "tier" not in json.dumps(ast)
    validate(ast)
    # a byte cache's store takes a size
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        g2 = cache("g2", lru(), capacity=1 * MiB, unit="bytes")
        with a.timeline("tl", caches=[g2]):
            a.store(g2, keys("j", 4, lambda j: j * 7), size=4096)
    assert w.build()["actors"]["gpu"]["body"][0]["timeline"]["body"][0]["store"] == {
        "cache": "g2", "keys": {"index": "j", "count": 4, "key": {"mul": [{"index": "j"}, 7]}}, "size": 4096}


def test_a_caches_fill_is_two_expressions_of_the_cache_object():
    """Contract 0.29 (brief item 82, stage 2; the user's `g2.used`, 2026-11-23): a cache is an
    object; `g2.used` and `g2.entries` are expressions, `used: g2` and `entries: g2` in the
    document, read on a lane where they stand; a statement names the cache by the object, and
    one that its timeline does not declare is refused when written."""
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        g2, g3 = cache("g2", lru(), capacity=P.n), cache("g3", lru(), capacity=P.n)
        other = cache("g4")
        assert isinstance(g2, Cache) and g2.name == "g2"
        with a.timeline("tl", caches=[g2, g3]):
            s = a.let("s", fresh(8))
            a.store(g2, chunk_keys(s, 1))
            room = a.let("room", P.n - g2.used)
            with a.when(room >= g3.entries):
                a.stat(ds.file(g2.entries))
            with pytest.raises(BuildError, match=r"holds: cache 'g4' is not one timeline `tl` declares \(V33\)"):
                a.holds(other, chunk_keys(s, 1), "x")
            with pytest.raises(BuildError, match=r"store: its cache is one cache\(...\) made"):
                a.store("g2", chunk_keys(s, 1))
    ast = w.build()
    body = ast["actors"]["gpu"]["body"][0]["timeline"]["body"]
    assert body[2] == {"let": {"name": "room", "value": {"sub": [{"param": "n"}, {"used": "g2"}]}}}
    assert body[3]["cond"]["if"] == {"ge": [{"ref": "room"}, {"entries": "g3"}]}
    assert ast["ast"] == "0.40"  # a draw: `sites: "binding"` (contract 0.40)
    validate(ast)
    # the same cache twice, or something that is no cache, in a timeline's list
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with pytest.raises(BuildError, match=r"cache 'g2' declared twice \(V33\)"):
            a.timeline("tl", caches=[cache("g2"), cache("g2")]).__enter__()
        with pytest.raises(BuildError, match=r"its caches are a list of cache\(...\), not dict"):
            a.timeline("tl", caches=[{"name": "g2"}]).__enter__()
        with pytest.raises(BuildError, match=r"`evict` is timed\(...\), or a function of the cache"):
            cache("g2", lru(), capacity=4, evict=lambda me: me.used)
    # a fill read where no timeline declares the cache is the checker's refusal at build
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        a.stat(ds.file(cache("g2").used))
    with pytest.raises(BuildError, match=r"used: no timeline declares cache `g2` around it \(V33\)"):
        w.build()


# ---- contract 0.20: workers, submit, span (DESIGN_REVIEW.md §3.99, the note "The run side of timelines") ----

def test_workers_submit_and_span_serialize_and_validate():
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.timeline("tl", workers={"store": (4, P.n * MiB)}):
            with a.loop("i", 3) as i:
                with a.group("mg0", measure="load"):
                    a.stat(ds.file(i))
                with a.submit("store"):
                    f = a.let("f", ds.file(i + 10))
                    a.stat(f)
                a.compute(5)
    ast = w.build()
    t = ast["actors"]["gpu"]["body"][0]["timeline"]
    assert t["workers"] == [{"name": "store", "lanes": 4, "staging": {"mul": [{"param": "n"}, MiB]}}]
    body = t["body"][0]["loop"]["body"]
    assert body[0] == {"group": {"name": "mg0", "measure": "load", "body": [{"stat": {"file": {"file": {"dataset": "d", "id": {"index": "i"}}}}}]}}
    assert body[1]["submit"]["workers"] == "store"
    assert [next(iter(n)) for n in body[1]["submit"]["body"]] == ["let", "stat"]
    assert ast["ast"] == "0.36"
    validate(ast)


def test_a_span_names_the_staging_its_loads_draw_on():
    """Contract 0.21 (the user's choice of 2026-11-14): `span(name, staging=WORKERS)`, whose reads
    draw on those workers' staging in a run; the workers must be the timeline's (V36)."""
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.timeline("tl", workers={"store": (4, P.n * MiB)}):
            with a.group("mg1", measure="load", staging="store"):
                a.stat(ds.file(1))
            with pytest.raises(BuildError, match=r"measured group `x`: timeline `tl` declares no workers `w` \(V36\)"):
                with a.group("mg2", measure="x", staging="w"):
                    pass
    ast = w.build()
    assert ast["actors"]["gpu"]["body"][0]["timeline"]["body"][0]["group"] == {"name": "mg1", "measure": "load", "staging": "store", "body": [{"stat": {"file": {"file": {"dataset": "d", "id": 1}}}}]}
    validate(ast)


def test_a_submit_its_span_waits_for_serializes_and_is_refused_outside_a_span():
    """Contract 0.26: `submit(workers, join=True)` in a span, the span and its lane waiting for
    the body (LMCache's loads on its adapter's workers); the document carries 0.26 for it, and
    outside a span it is refused when built."""
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.timeline("tl", workers={"io": (4, P.n * MiB)}):
            with a.group("mg3", measure="load", staging="io"):
                with a.loop("i", 3) as i:
                    with a.submit("io", join=True):
                        a.stat(ds.file(i))
            with a.submit("io"):
                a.stat(ds.file(9))
            with pytest.raises(BuildError, match=r"submit: `join` outside a measured group, which is what waits for the body \(V36\)"):
                with a.submit("io", join=True):
                    pass
    ast = w.build()
    body = ast["actors"]["gpu"]["body"][0]["timeline"]["body"]
    sub = body[0]["group"]["body"][0]["loop"]["body"][0]["submit"]
    assert sub["join"] is True and sub["workers"] == "io" and list(sub) == ["workers", "join", "body"]
    assert "join" not in body[1]["submit"]
    assert ast["ast"] == "0.36"
    validate(ast)


def test_workers_submit_and_span_refused_where_they_cannot_be():
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with pytest.raises(BuildError, match=r"submit: outside a timeline.*\(V36\)"):
            with a.submit("store"):
                pass
        with pytest.raises(BuildError, match=r"measured group `load`: `staging` names a timeline's workers, and no timeline encloses it \(V36\)"):
            with a.group("mg4", measure="load", staging="store"):                  # outside a timeline a span is contract 0.24's, with no staging
                pass
        with a.timeline("tl", workers={"store": (1, 1)}):
            with pytest.raises(BuildError, match=r"submit: timeline `tl` declares no workers `x` \(V36\)"):
                with a.submit("x"):
                    pass
            with a.group("mg5", measure="a"):
                # contract 0.36: measured groups nest, and one holds a `compute`
                with a.group("mg6", measure="b"):
                    a.compute(1)
                with pytest.raises(BuildError, match=r"a `parallel` in measured group `a`.*\(V36\)"):
                    with a.parallel("pk", 1):
                        pass
            with a.submit("store"):
                with pytest.raises(BuildError, match=r"a `compute` in a `submit` body.*\(V36\)"):
                    a.compute(1)
    with pytest.raises(BuildError, match="must match"):
        with w.actor("cpu") as b:
            with b.timeline("t2", workers={"Store": (1, 1)}):
                pass


def test_a_body_that_only_issues_ops_reads_no_timeline_state():
    """Contract 0.22 (V35, V36; `DESIGN_REVIEW.md` §3.100, the note of 2026-11-14): `published`
    and `entry` in a `submit` body or an eviction body are refused when the abstract is built;
    a `let` before the `submit` holds the value, and `now()` is the body's instant."""
    import aeiou.builder

    def build(in_submit, in_evict):
        w, P, ds = _wl()
        with w.actor("gpu") as a:
            caches = [cache("t", lru(), capacity=3, on_evict=(1, lambda b: b.stat(ds.file(in_evict(aeiou.builder.Timeline("tl"))))))]
            with a.timeline("tl", workers={"store": (1, 1024)}, caches=caches) as tl:
                a.publish(tl, a=1)
                seen = a.let("seen", tl.published)
                with a.submit("store"):
                    a.stat(ds.file(in_submit(tl, seen)))
        return w.build()

    build(lambda tl, seen: seen + now(), lambda tl: now())
    with pytest.raises(BuildError, match=r"submit/body/0/stat/file/id: published: in a `submit` body, which reads no state of its timeline \(V36\)"):
        build(lambda tl, seen: tl.published, lambda tl: now())
    with pytest.raises(BuildError, match=r"on_evict/body/0/stat/file/id: entry: in an `on_evict` body, which reads no state of its timeline \(V35\)"):
        build(lambda tl, seen: seen, lambda tl: tl.entry(0, "a"))


def test_a_store_that_touches_holds_and_binds_what_it_found():
    """Contract 0.23: `store` with `present="touch"`, `hold`, and `found`, on a cache that waits,
    which takes no other store; the Refs come back in the order found, taken."""
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        t = cache("t", [cached("freed"), cached("pos")], capacity=P.n, full="wait")
        with a.timeline("tl", caches=[t]):
            f, tk = a.store(t, keys("j", 2, lambda j: j + 10, frm=3), present="touch", hold="p", found="f", taken="tk")
            a.compute(0, recompute=f + tk.len)        # what a store found follows the run (V41)
            a.release("p")
    ast = w.build()
    body = ast["actors"]["gpu"]["body"][0]["timeline"]["body"]
    assert body[0] == {"store": {"cache": "t", "keys": {"index": "j", "from": 3, "count": 2, "key": {"add": [{"index": "j"}, 10]}},
                                 "present": "touch", "hold": "p", "found": "f", "taken": "tk"}}
    validate(ast)
    # a cache that waits takes only a store that touches; a span holds none that may wait
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        t = cache("t", lru(), capacity=4, full="wait")
        with a.timeline("tl", caches=[t]):
            a.store(t, keys("j", 1, 0))
    with pytest.raises(BuildError, match="waits when full, which only a store of `present: touch` decides"):
        w.build()
    # since contract 0.37 a measured group holds a store that touches, a wait for its cache's room
    # (G1's admission in a request's time to first token), and the document carries 0.37
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        t = cache("t", lru(), capacity=4, full="wait")
        with a.timeline("tl", caches=[t]):
            with a.group("mg7", measure="load"):
                a.store(t, keys("j", 1, 0), present="touch", hold="h")
            a.release("h")
    assert w.build()["ast"] == "0.37"
    # a store's `bind` and `present="renew"` went with contract 0.29
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        t = cache("t", lru(), capacity=4)
        with a.timeline("tl", caches=[t]):
            with pytest.raises(TypeError, match="bind"):
                a.store(t, keys("j", 1, 0), bind="n")
            with pytest.raises(BuildError, match="store present: one of keep, touch, not 'renew'"):
                a.store(t, keys("j", 1, 0), present="renew")


def test_taken_chunks_and_present_serialize_and_validate():
    """Contract 0.19: LMCache's G2 in front of G3: G3 stores only the chunks G2 newly took."""
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        g2, g3 = cache("g2", lru(), capacity=P.n), cache("g3", lru(), capacity=P.n)
        with a.timeline("tl", caches=[g2, g3]):
            s = a.let("s", fresh(8))
            t2 = a.store(g2, chunk_keys(s, 1, 0, 8, clip=False), taken="t2")
            t3 = a.store(g3, chunk_keys(s, 1, chunks=t2), taken="t3")
            a.touch(g3, chunk_keys(s, 1, chunks="t3", index="i"))
            with a.loop("n", t3.len) as j:
                a.stat(ds.file(t3[j] % 1000))
    ast = w.build()
    body = ast["actors"]["gpu"]["body"][0]["timeline"]["body"]
    key = lambda chunk: {"chunk_key": {"seq": {"ref": "s"}, "chunk": chunk, "per": 1}}
    of = lambda arr, i: {"index": i, "count": {"len": arr}, "key": key({"elem": {"array": arr, "index": {"index": i}}})}
    assert body[1] == {"store": {"cache": "g2", "keys": {"index": "j", "count": 8, "key": key({"index": "j"})}, "taken": "t2"}}
    # the chunks an array names: `pos` and `taken` are then indices into the array
    assert body[2] == {"store": {"cache": "g3", "keys": of("t2", "j_1"), "taken": "t3"}}
    assert body[3] == {"touch": {"cache": "g3", "keys": of("t3", "i")}}
    validate(ast)


@pytest.mark.parametrize("build, needle", [
    (lambda a, g: chunk_keys(a.let("s", fresh(4)), 1, 1, chunks="x"), "`chunks` in place of `frm`, not beside it"),
    (lambda a, g: chunk_keys(fresh(4), 1), "the sequence is a binding"),
    (lambda a, g: a.touch(g, fresh(4)), "its keys are a key range"),
    (lambda a, g: keys("J", 1, 0), "keys index"),
    (lambda a, g: a.store(g, keys("j", 1, 0), present="always"), "present: one of keep, touch"),
    (lambda a, g: a.store(g, keys("j", 1, 0), hold="p"), "holds what a store of present"),
    (lambda a, g: a.store(g, keys("j", 1, 0), taken="n"), "has the name of a parameter"),
])
def test_what_taken_chunks_and_present_refuse_is_refused_at_construction(build, needle):
    w, P, ds = _wl()
    with pytest.raises(BuildError, match=needle):
        with w.actor("gpu") as a:
            g = cache("g", lru(), capacity=4)
            with a.timeline("tl", caches=[g]):
                build(a, g)


@pytest.mark.parametrize("build, needle", [
    (lambda a: a.probe(cache("t"), keys("j", 1, 0), "h"), "holds: no timeline declares cache"),
    (lambda a: a.touch(cache("t"), keys("j", 1, 0)), "touch: no timeline declares cache"),
    (lambda a: a.store(cache("t"), keys("j", 1, 0)), "store: no timeline declares cache"),
    (lambda a: cache("x", capacity=3, evict=timed(1, True, 1)), "`evict` needs a capacity and an order"),
    (lambda a: cache("x", lru(), evict=timed(1, True, 1)), "needs a capacity"),
    (lambda a: cache("x", capacity=3, on_evict=(1, lambda b: None)), "`on_evict` with no `order`"),
    (lambda a: cache("x", lru(), capacity=3, on_evict=(1, None)), "fn writing the body"),
])
def test_what_contract_0_19_refuses_is_refused_at_construction(build, needle):
    w, P, ds = _wl()
    with pytest.raises(BuildError, match=needle):
        with w.actor("gpu") as a:
            build(a)


# ---- contract 0.17: a timeline's entries in groups (DESIGN_REVIEW.md §3.99) ----

def test_entries_in_groups_serialize_and_validate():
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.timeline("tl") as tl:
            with a.parallel("s", 2) as s:
                g = tl.group(s.index)
                s.publish(g, v=s.index)
                s.stat(ds.file(when(g.published > 0, g.entry(g.published - 1, "v"), 0)))
            a.stat(ds.file(tl.published))
    ast = w.build()
    assert ast["ast"] == "0.36"
    par = ast["actors"]["gpu"]["body"][0]["timeline"]["body"][0]["parallel"]["body"]
    assert par[0] == {"publish": {"timeline": "tl", "group": {"index": "s"}, "values": {"v": {"index": "s"}}}}
    got = par[1]["stat"]["file"]["file"]["id"]["cond"]
    assert got["if"] == {"gt": [{"published": {"timeline": "tl", "group": {"index": "s"}}}, 0]}
    assert got["then"]["entry"]["group"] == {"index": "s"}
    assert ast["actors"]["gpu"]["body"][0]["timeline"]["body"][1]["stat"]["file"]["file"]["id"] == {"published": "tl"}
    validate(ast)


def test_quantile_is_library_two_draws_and_a_let_over_existing_nodes():
    """`quantile` is a library function (ARCHITECTURE.md 7.1, rung 2), not a distribution of the
    contract: it emits a segment drawn by the grid's widths, a point drawn in it, and the
    interpolation between two elements of an integer table, integers throughout, and the
    nodes are the ones written by hand."""
    def build(lib):
        w = Workload("q")
        P = w.params(tab=[0, 10, 30, 100, 5, 6, 9, 20], n=4)
        with w.actor("gpu") as a:
            with a.loop("i", P.n):
                if lib:
                    x = quantile(a, "x", P.tab, [1, 2, 1], at=4, points=1 << 8)
                else:
                    s = a.draw("x_s", empirical([0, 1, 2], [1, 2, 1]))
                    f = a.draw("x_f", uniform(0, 1 << 8))
                    lo = P.tab[4 + s]
                    x = a.let("x", lo + (P.tab[4 + s + 1] - lo) * f // (1 << 8))
                a.compute(x)
        return w.build()
    lib, hand = build(True), build(False)
    assert lib == hand
    validate(lib)
    body = lib["actors"]["gpu"]["body"][0]["loop"]["body"]
    assert [next(iter(n)) for n in body] == ["let", "let", "let", "compute"]
    assert "quantile" not in json.dumps(lib)                 # nothing new in the document
    # the expression alone, of a segment and a point drawn apart (an array's element)
    w = Workload("q2")
    P = w.params(tab=[0, 10, 30])
    with w.actor("gpu") as a:
        s = a.draw("s", uniform(0, 2))
        f = a.draw("f", uniform(0, 16))
        a.compute(quantile_at(s, f, P.tab, points=16))
        lo = P.tab[0 + s]
        a.compute(lo + (P.tab[0 + s + 1] - lo) * f // 16)
    b = w.build()["actors"]["gpu"]["body"]
    assert b[2] == b[3]
    validate(w.build())


def test_choose_is_library_a_draw_of_the_arm_and_a_cond_an_arm():
    """`choose` is a library function (ARCHITECTURE.md 7.1; DESIGN_REVIEW.md §3.100, the note
    "The three unused composites"): a draw of the arm's index, an `empirical` over the arms'
    weights bound to the name given, and one `cond` an arm, the nodes written by hand; the
    contract's `choose` node is not emitted."""
    def build(lib):
        w = Workload("ch")
        P = w.params(n=4)
        with w.actor("gpu") as a:
            with a.loop("i", P.n):
                if lib:
                    with a.choose("op") as ch:
                        with ch.arm(3):
                            a.compute(1)
                        with ch.arm(0):
                            a.compute(2)
                        with ch.arm(1.5):
                            a.compute(3)
                else:
                    op = a.draw("op", empirical([0, 1, 2], [3, 0, 1.5]))
                    with a.when(op == 0):
                        a.compute(1)
                    with a.when(op == 1):
                        a.compute(2)
                    with a.when(op == 2):
                        a.compute(3)
                a.compute(4)
        return w.build()
    lib, hand = build(True), build(False)
    assert lib == hand
    validate(lib)
    body = lib["actors"]["gpu"]["body"][0]["loop"]["body"]
    assert [next(iter(n)) for n in body] == ["let", "cond", "cond", "cond", "compute"]
    assert "choose" not in json.dumps(lib)
    # the arm drawn is a binding like any other, and its name is the author's
    w = Workload("ch2")
    with w.actor("gpu") as a:
        with pytest.raises(BuildError, match="binding"):
            a.choose("Not A Name").__enter__()
        with a.choose("op") as ch, ch.arm(1):
            a.compute(1)
        a.compute(a.ref("op"))
    validate(w.build())


@pytest.mark.parametrize("build, needle", [
    (lambda a, P: quantile(a, "x", P.tab, []), "at least one segment"),
    (lambda a, P: quantile(a, "x", P.tab, [1, 0, -1]), "widths"),
    (lambda a, P: quantile(a, "x", P.tab, [1, 1], points=0), "points"),
])
def test_quantile_refuses_a_table_it_cannot_draw_from(build, needle):
    w = Workload("q")
    P = w.params(tab=[0, 10, 30])
    with w.actor("gpu") as a:
        with pytest.raises(BuildError, match=needle):
            build(a, P)


# ---- a range of contract versions (brief item 80; ARCHITECTURE.md 7.5) ----

def _later_contract(monkeypatch):
    """The contract as it would stand one version on, `0.99` having added `fsync`: the table
    of what each version added and the versions the schema lists, in both places they are read."""
    from aeiou.validate import _load
    schema, check = _load()
    def uses_fsync(ast):
        return '"fsync"' in json.dumps(ast)
    monkeypatch.setattr(check, "SINCE", check.SINCE + [("0.99", "an `fsync`", uses_fsync)])
    monkeypatch.setattr(check, "VERSIONS", check.VERSIONS + ["0.99"])
    for s in (schema, check.SCHEMA):
        monkeypatch.setitem(s["properties"]["ast"], "enum", check.VERSIONS)
    return check


def _versioned(sync: bool):
    w = Workload("v")
    ns = w.namespace("o", pattern="o/{k}", fields={"k": "int"}, size="as_written", seed=2)
    with w.actor("gpu") as a:
        f = a.let("f", ns.object(k=0))
        a.open(f, "WRONLY|CREAT")
        a.write(f, 4096)
        if sync:
            a.fsync(f)
        a.close(f)
    return w


def test_a_document_carries_the_lowest_version_that_holds_what_it_uses(monkeypatch):
    """Brief item 80: both checkers read every contract version from a floor to their own, and a
    document carries the lowest that holds what it uses, so an addition to the contract moves
    the hash, the lock, and the workload id of no abstract that does not use it. The builder
    stamps that version; a document carrying another, lower or higher, is refused."""
    from aeiou.validate import _load
    schema, check = _load()
    assert check.VERSIONS == schema["properties"]["ast"]["enum"] and check.FLOOR == check.VERSIONS[0] == "0.36"
    assert sorted(check.VERSIONS, key=check.version_key) == check.VERSIONS
    assert all(v in check.VERSIONS[1:] for v, _, _ in check.SINCE)       # nothing is "added" at the floor
    # the floor rose to 0.32 (2026-12-01, brief item 85, the run's scale reserved) and 0.33 (2026-12-02, brief item 86, V38): a change that is no
    # addition empties the table, and 0.30's and 0.31's additions are the floor's; 0.34 (2026-12-02, brief item 84's stage 2) added three statements,
    # and 0.35 (2026-12-02, brief item 87) the group
    # 0.36 (2026-12-03, brief item 83 (i)'s stage 2: `span` retired for a measured group) raised the floor and emptied the table
    # 0.37 (2026-12-03, its stage 3) added a compute's recompute, demand_now, and a timeline's window;
    # its stage 4 (2026-12-04) a store of `present: touch` in a measured group; 0.38 (its stage 5) a state namespace;
    # 0.39 (stage 6's deferred work, 2026-12-04) a keyed measured group and a count; 0.40 (brief item 91, the same day) a document's `sites`;
    # 0.41 (brief item 88, 2026-12-14) a hook, an emit, the run's clock, a content and its word, and `hosts` and `host_ranks`
    # 0.42 (brief item 88, 2026-12-15) an access, a permute, a content's field; 0.43 (G33, 2026-12-17) a name_matches and a table
    assert [(v, w) for v, w, _ in check.SINCE] == [("0.37", "a `compute`'s `recompute`"), ("0.37", "a `demand_now`"), ("0.37", "a timeline's `window`"),
                                                  ("0.37", "a store of `present: touch` in a measured group"), ("0.38", "a `state` namespace"),
                                                  ("0.39", "a measured group's `key` or `close`"), ("0.39", "a `count`"), ("0.40", "a document's `sites`"),
                                                  ("0.41", "a `hook`"), ("0.41", "an `emit`"), ("0.41", "a `clock`"), ("0.41", "a `word`"),
                                                  ("0.41", "a namespace's `content`"), ("0.41", "`hosts` or `host_ranks`"),
                                                  ("0.42", "an `access`"), ("0.42", "a `permute`"),
                                                  ("0.42", "a content's `field`"), ("0.43", "a `name_matches`"), ("0.43", "a `table`")]
    assert check.VERSIONS == ["0.36", "0.37", "0.38", "0.39", "0.40", "0.41", "0.42", "0.43"]
    plain = _versioned(False).build()
    assert plain["ast"] == check.FLOOR
    check = _later_contract(monkeypatch)
    # the same abstract, built by a builder one version on: the same document, the same hash
    assert _versioned(False).build() == plain
    synced = _versioned(True).build()
    assert synced["ast"] == "0.99"
    validate(plain), validate(synced)
    with pytest.raises(BuildError, match=r"v: ast: version `0.36`, but the document holds an `fsync`, which contract `0.99` added"):
        validate({**synced, "ast": "0.36"})
    with pytest.raises(BuildError, match=r"v: ast: version `0.99`, but the document holds nothing past contract `0.36`: "
                                         r"an abstract carries the lowest version that holds what it uses"):
        validate({**plain, "ast": "0.99"})
    with pytest.raises(BuildError, match="v: ast: "):                    # a version outside the range: the schema's refusal
        validate({**plain, "ast": "0.22"})
    with pytest.raises(BuildError, match="v: ast: "):                    # below the floor since it rose: 0.23 to 0.28
        validate({**plain, "ast": "0.28"})


def test_every_committed_abstract_is_read_unchanged_one_version_on(monkeypatch):
    """What item 80 is for: after an addition, every committed AST that does not use it is
    accepted as it is, at the version it carries, and that version is the lowest it could."""
    from aeiou.validate import _load
    _, check = _load()
    files = sorted((ROOT / "workloads").rglob("*.ast.json"))
    assert len(files) >= 14
    docs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    for later in (False, True):
        if later:
            check = _later_contract(monkeypatch)
        for f, d in zip(files, docs):
            d = {k: v for k, v in d.items() if k != "provenance"}
            if later and '"fsync"' in json.dumps(d):
                continue                                                  # it uses the addition: regenerated, and it alone
            assert d["ast"] == check.lowest(d)[0], f.name
            validate(d)
    assert any('"fsync"' in json.dumps(d) for d in docs)                  # the stand-in addition is used by some


# ---- contract 0.24: a span outside a timeline (review suggestion 4; DESIGN_REVIEW.md §3.100) ----

def _span_outside(body=None, **kw):
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.loop("i", 3):
            with a.group("mg8", measure="load", **kw):
                (body or (lambda a: a.stat(ds.file(1))))(a)
    return w


def test_a_timeline_of_run_order_serializes_and_validates():
    """Contract 0.30 (`DESIGN_REVIEW.md` §3.100, the note "The planner fed by the run: designed
    and approved"): a timeline says whose order its lanes are stepped in, `order="run"` for
    the run's, where a lane's clock after an op is the op's completion. The default, the
    plan's, is not written, so every abstract without it keeps its document and its version."""
    def build(**kw):
        w, P, ds = _wl()
        with w.actor("gpu") as a:
            with a.timeline("tl", **kw):
                a.stat(ds.file(1))
        return w.build()
    plain = build()
    assert plain["ast"] == "0.36" and "order" not in plain["actors"]["gpu"]["body"][0]["timeline"]
    assert build(order="plan") == plain
    ast = build(order="run")
    assert ast["ast"] == "0.36" and ast["actors"]["gpu"]["body"][0]["timeline"]["order"] == "run"
    validate(ast)
    with pytest.raises(BuildError, match=r"timeline 'tl': order 'clock', not 'plan' or 'run'"):
        build(order="clock")
    # below the floor, 0.32 since brief item 85, a document is refused whatever it holds
    with pytest.raises(BuildError, match=r"ast: '0.31' is not one of \['0.36', '0.37', '0.38', '0.39', '0.40', '0.41', '0.42', '0.43'\]"):
        validate({**ast, "ast": "0.31"})
    bad = json.loads(json.dumps(ast))
    bad["actors"]["gpu"]["body"][0]["timeline"]["order"] = "clock"
    with pytest.raises(BuildError, match="order"):
        validate(bad)


def test_a_demand_serializes_validates_and_is_contract_0_30():
    """Contract 0.30, rule V37: `c.demand(name=value, ...)` states what a lane of a timeline
    asks, integers by name, in the order of the names; the builder refuses one outside a
    timeline or with no values, and the checker one whose value reads what follows the run."""
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.timeline("tl", order="run"):
            with a.loop("i", 3) as i:
                a.demand(turn=i, len=7)
                a.stat(ds.file(1))
    ast = w.build()
    assert ast["ast"] == "0.36"
    d = ast["actors"]["gpu"]["body"][0]["timeline"]["body"][0]["loop"]["body"][0]
    assert d == {"demand": {"values": {"len": 7, "turn": {"index": "i"}}}}
    validate(ast)
    # a demand in a timeline of planned order is still 0.30's
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.timeline("tl"):
            a.demand(n=1)
    assert w.build()["ast"] == "0.36"
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with pytest.raises(BuildError, match=r"demand: outside a timeline, where no order follows the run \(V37\)"):
            a.demand(n=1)
        with a.timeline("tl"):
            with pytest.raises(BuildError, match=r"demand: no values \(V37\)"):
                a.demand()
    bad = json.loads(json.dumps(ast))
    bad["actors"]["gpu"]["body"][0]["timeline"]["body"][0]["loop"]["body"][0]["demand"]["values"]["len"] = {"now": {}}
    with pytest.raises(BuildError, match=r"reads `now`, which follows the run: a `demand` is the same for every system under test \(V37\)"):
        validate(bad)


def test_a_span_outside_a_timeline_serializes_validates_and_is_contract_0_24():
    """Contract 0.24: a `span` may stand outside a timeline, where a run reports the elapsed
    time of its body each time it is entered (the time to load a model, to write a checkpoint,
    of one query). It holds ops and a joined `parallel`. The first addition under the version
    range (brief item 80), below the floor since the floor rose to 0.29."""
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.loop("i", 3):
            with a.group("mg9", measure="load"):
                a.stat(ds.file(1))
                with a.parallel("k", 2) as s:
                    with s.phase("part"):
                        s.stat(ds.file(s.index))
    ast = w.build()
    assert ast["ast"] == "0.36"
    sp = ast["actors"]["gpu"]["body"][0]["loop"]["body"][0]
    assert sp["group"]["measure"] == "load" and [next(iter(n)) for n in sp["group"]["body"]] == ["stat", "parallel"]
    validate(ast)
    # a span in a timeline, as it was
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.timeline("tl"):
            with a.group("mg10", measure="load"):
                a.stat(ds.file(1))
    assert w.build()["ast"] == "0.36"


@pytest.mark.parametrize("body, what", [
    (lambda a: a.compute(5), "compute"),
    (lambda a: a.barrier("global"), "barrier"),
    (lambda a: a.channel("c", 2), "channel"),
    (lambda a: a.loader("ld", workers=1, prefetch=1, batches=1).__enter__(), "loader"),
    (lambda a: a.trace("t.jsonl", "0" * 64), "trace"),
])
def test_a_span_outside_a_timeline_holds_no_compute_and_no_wait_on_another_actor(body, what):
    with pytest.raises(BuildError, match=rf"a `{what}` in measured group `load`: outside a timeline it measures its own ops and a joined "
                                         r"`parallel`'s, never compute or a wait on another actor \(V36\)"):
        _span_outside(body).build()


def test_a_span_outside_a_timeline_takes_no_staging_and_no_span():
    with pytest.raises(BuildError, match=r"measured group `load`: `staging` names a timeline's workers, and no timeline encloses it \(V36\)"):
        _span_outside(staging="store").build()
    def nested(a):
        with a.parallel("k", 2) as s:
            with s.group("mg11", measure="inner"):
                pass
    _span_outside(nested).build()                       # contract 0.36: measured groups nest


# ---- contract 0.28: what a cache holds of a key range, as a set (DESIGN_REVIEW.md §3.100) ----
# (contract 0.27's statement `used` is 0.29's expressions: test_a_caches_fill_is_two_expressions_of_the_cache_object)

def test_holds_and_sets_serialize_validate_and_are_contract_0_28():
    """Contract 0.28: `holds(cache, keys, bind)` binds every index of a key range whose key a
    cache holds; `union`, `intersect`, and `minus` combine such arrays; `.run(frm)` and
    `.below(bound)` measure one. LMCache's lookup over two adapters written from them: the hit
    the leading run of what either holds, each key the first adapter's that holds it."""
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        g3, g4 = cache("g3", lru(), capacity=P.n), cache("g4", lru(), capacity=P.n)
        with a.timeline("tl", caches=[g3, g4]):
            s = a.let("s", fresh(8))
            s3 = a.holds(g3, chunk_keys(s, 2), "s3")
            s4 = a.holds(g4, chunk_keys(s, 2), "s4")
            from aeiou.builder import ArrayRef
            assert isinstance(s3, ArrayRef)
            both = a.union("any", s3, s4)
            h = a.let("h", both.run(0))
            a4 = a.minus("a4", s4, s3)
            a.intersect("twice", s3, s4)
            a.touch(g4, chunk_keys(s, 2, chunks=a4, count=a4.below(h)))
            with a.loop("r", s3.below(h)) as j:
                a.stat(ds.file(s3[j]))
            a.compute(10)
    ast = w.build()
    assert ast["ast"] == "0.40"  # a draw: `sites: "binding"` (contract 0.40)
    body = ast["actors"]["gpu"]["body"][0]["timeline"]["body"]
    assert body[1]["holds"]["cache"] == "g3" and body[1]["holds"]["bind"] == "s3" and "keys" in body[1]["holds"]
    assert body[3] == {"set": {"bind": "any", "op": "union", "of": ["s3", "s4"]}}
    assert body[4] == {"let": {"name": "h", "value": {"run": {"array": "any", "from": 0}}}}
    assert body[5] == {"set": {"bind": "a4", "op": "minus", "of": ["s4", "s3"]}}
    assert body[6] == {"set": {"bind": "twice", "op": "intersect", "of": ["s3", "s4"]}}
    assert body[7]["touch"]["keys"]["count"] == {"below": {"array": "a4", "bound": {"ref": "h"}}}
    assert body[8]["loop"]["to"] == {"below": {"array": "s3", "bound": {"ref": "h"}}}
    validate(ast)


@pytest.mark.parametrize("build, needle", [
    (lambda a, g, s: a.holds(g, chunk_keys(s, 2), "1f"), "binding '1f' must match"),
    (lambda a, g, s: a.holds(g, chunk_keys(s, 2), "n"), r"holds: `bind` 'n' has the name of a parameter \(V32\)"),
    (lambda a, g, s: a.union("x", a.holds(g, chunk_keys(s, 2), "f")), r"set: `of` names 1 array; an operation is over two or more \(V33\)"),
    (lambda a, g, s: a.minus("x", a.holds(g, chunk_keys(s, 2), "f"), a.store(g, chunk_keys(s, 2), taken="k")),
     r"set: its arrays are those a `holds` or a set bound, not ArrayRef \(V33\)"),
    (lambda a, g, s: a.union("n", *[a.holds(g, chunk_keys(s, 2), "f")] * 2), r"set: `bind` 'n' has the name of a parameter \(V32\)"),
])
def test_what_holds_and_sets_refuse_is_refused_at_construction(build, needle):
    w, P, ds = _wl()
    with pytest.raises(BuildError, match=needle):
        with w.actor("gpu") as a:
            g = cache("g", lru(), capacity=4)
            with a.timeline("tl", caches=[g]):
                build(a, g, a.let("s", fresh(8)))


def test_a_probe_over_two_caches_is_the_abstracts_own_lines():
    """Contract 0.25's `probe` over several tiers, gone with 0.29: the run some cache holds and
    which cache serves each key are written from `holds` and the set functions (the equivalence
    was held by the runner's tests under 0.28), and the old spellings are no longer the
    builder's."""
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        g3, g4 = cache("g3", lru(), capacity=P.n), cache("g4", lru(), capacity=P.n)
        with a.timeline("tl", caches=[g3, g4]):
            s = a.let("s", fresh(8))
            with pytest.raises(BuildError, match=r"holds: its cache is one cache\(...\) made"):
                a.probe([g3, g4], chunk_keys(s, 2), "u")
            with pytest.raises(TypeError):
                a.probe("lm", "g3", keys("j", 1, 0), "h")
            assert not hasattr(a, "used")
    import aeiou
    assert not hasattr(aeiou, "tier") and not hasattr(aeiou, "tier_attr")


def test_two_committed_abstracts_time_a_region_with_a_span_outside_a_timeline():
    """Contract 0.24 in use (the user's "proceed with the three spans as recommended", 2026-11-22):
    a rank's shard write in dcp_save and a rank's restore in dcp_load are each one span, outside
    a timeline; a span holds no `compute` and no `barrier`, so each stops
    short of the barrier its region ends with. The third, a query's rounds in diskann_search, is
    left out by the user's decision of the same day: its new sample puts a capture's row outside
    its tolerance, and it waits for the work on the vector database cases (brief item 79)."""
    def spans(nodes, out):
        for n in nodes:
            (kind, v), = n.items()
            if kind == "group" and "measure" in v:
                out.append((v["measure"], json.dumps(v["body"])))
            if isinstance(v, dict):
                for key in ("body", "then", "else"):
                    if isinstance(v.get(key), list):
                        spans(v[key], out)
        return out
    for name, span in [("dcp_save", "shard"), ("dcp_load", "load")]:
        doc = json.loads(ast_path(name).read_text())
        found = spans(doc["actors"]["gpu"]["body"], [])
        assert [n for n, _ in found] == [span], name
        assert doc["ast"] == "0.36", name
        assert '"compute"' not in found[0][1] and '"barrier"' not in found[0][1] and '"timeline"' not in json.dumps(doc), name


# ---- contract 0.31: members, a strided parallel, lane keys (DESIGN_REVIEW.md §3.100, the note
# "Item 84's contract: designed and approved", D1 and D2; brief item 84) ----

def test_members_a_strided_parallel_and_lane_keys_serialize_validate_and_are_contract_0_31():
    w, P, ds = _wl()
    g1 = cache("g1", lru(), capacity=4, count=P.n,
               on_evict=(1, lambda b: b.stat(ds.file(member() + victim() % 7))))
    with w.actor("gpu") as a:
        with a.timeline("tl", caches=[g1], resources={"slots": (2, P.n)}, keyed="lanes"):
            with a.parallel("s", 3, join=False, start=gpu_id, step=P.n) as s:
                eng = s.let("eng", s.index % P.n)
                s.acquire("slots", 1, "h", index=eng)
                s.store(g1[eng], keys("j", 2, s.index), present="touch", found="f")
                h = s.holds(g1[1], keys("j2", 2, s.index), "h1")
                s.stat(ds.file(g1[eng].used + h.len))
                s.release("h")
    ast = w.build()
    assert ast["ast"] == "0.36"
    tl = ast["actors"]["gpu"]["body"][0]["timeline"]
    assert tl["keyed"] == "lanes"
    assert tl["caches"][0]["count"] == {"param": "n"}
    assert {"member": {}} in tl["caches"][0]["on_evict"]["body"][0]["stat"]["file"]["file"]["id"]["add"]
    assert tl["resources"] == [{"name": "slots", "capacity": 2, "count": {"param": "n"}}]
    par = tl["body"][0]["parallel"]
    assert par["step"] == {"param": "n"} and par["from"] == {"actor": "id"}
    body = par["body"]
    assert body[1]["acquire"]["index"] == {"ref": "eng"}
    assert body[2]["store"]["index"] == {"ref": "eng"} and body[3]["holds"]["index"] == 1
    assert {"used": {"cache": "g1", "index": {"ref": "eng"}}} in body[4]["stat"]["file"]["file"]["id"]["add"]
    # without any of them, the floor
    w2, P2, ds2 = _wl()
    with w2.actor("gpu") as a:
        with a.timeline("tl", caches=[cache("g1", lru(), capacity=4)]):
            with a.parallel("s", 3, join=False) as s:
                s.stat(ds2.file(s.index))
    assert w2.build()["ast"] == "0.36"


def test_the_builder_refuses_a_key_that_is_neither_the_actors_nor_the_lanes():
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with pytest.raises(BuildError, match="keyed 'host', not 'actor' or 'lanes'"):
            with a.timeline("tl", keyed="host"):
                pass


# ---- contract 0.33: one namespace, a name bound once in an abstract (V38, brief item 86) ----

def test_a_second_binding_of_a_name_is_refused_where_it_is_made():
    """V38: a name is bound by one statement in the abstract, across actors and bodies; the
    builder refuses the second where it is made and says where the first was."""
    w, P, ds = _wl()
    with w.actor("a") as a:
        a.let("x", 1)
        with a.loop("i", P.n):
            with pytest.raises(BuildError, match=r"`x` is bound already, by the let at test_builder\.py:\d+: a name is bound once in an abstract \(V38\)"):
                a.let("x", 2)
        with pytest.raises(BuildError, match=r"`i` is bound already, by the loop at test_builder\.py:\d+"):
            with a.loop("i", P.n):
                pass
        with pytest.raises(BuildError, match=r"`i` is bound already"):
            a.let("i", 3)
    with w.actor("b") as b:
        with pytest.raises(BuildError, match=r"`x` is bound already"):
            b.let("x", 4)


def test_generated_names_are_numbered_across_the_abstract():
    """The builder's own names (an integer repeat's loop `rep`, a key range's `j` when its
    caller names none) take the first number free in the abstract, so two siblings never
    share one; a key range used twice is named again with `named`."""
    w, P, ds = _wl()
    with w.actor("a") as a:
        f = a.let("f", ds.file(0))
        a.read(f, P.xfer, repeat=P.n)
        a.read(f, P.xfer, repeat=P.n)
        g3 = cache("g3", [cached("touched")], capacity=P.n)
        with a.timeline("tl", caches=[g3]):
            s = a.let("s", fresh(8))
            a.touch(g3, chunk_keys(s, 2))
            a.touch(g3, chunk_keys(s, 2))
            ks = keys("k", 4, lambda k: k + 1)
            a.touch(g3, ks)
            with pytest.raises(BuildError, match=r"`k` is bound already.*key range.*named"):
                a.touch(g3, ks)
            a.touch(g3, ks.named("k2"))
    body = w.build()["actors"]["a"]["body"]
    assert [body[1]["loop"]["index"], body[2]["loop"]["index"]] == ["rep", "rep_1"]
    tl = body[3]["timeline"]["body"]
    assert [n["touch"]["keys"]["index"] for n in tl[1:]] == ["j", "j_1", "k", "k2"]
    assert tl[4]["touch"]["keys"]["key"] == {"add": [{"index": "k2"}, 1]}


def test_a_script_whose_inner_scope_rebinds_an_outer_name_is_refused(tmp_path, capsys):
    """V38's rule for the script itself (brief item 86): stage B's `E` was a Python name, which
    no rule of the contract sees, so `aeiou-build` reads the script first and refuses a
    function or lambda that binds a name its module binds. Comprehension variables are exempt,
    and `_`. ~~A name `from aeiou import *` brought in counted as bound by the module.~~ Since
    2026-12-02 (the user's "Add the restriction on "import *"") a star import is refused: a
    script imports the names it reads, so a name it never binds is a `NameError`, never one of
    `aeiou`'s (`s`, seconds, or `ns`)."""
    head = "from aeiou import Workload\nE, O = range(2)\n"
    tail = "w = Workload('t')\nwith w.actor('a') as a:\n    a.compute(1)\nif __name__ == '__main__':\n    w.write()\n"
    cases = {
        "local": ("def shape():\n    E = 3\n    return E\nshape()\n", "line 4: `E` in shape() is bound already, at line 2: a name is bound once in a script (V38)"),
        "param": ("f = lambda O: O\n", "line 3: `O` in a lambda is bound already, at line 2"),
        "star": ("from aeiou import *\n", "line 3: `from aeiou import *`: a script imports the names it reads, so a name it never binds is an error, never one a star import brought in (V38)"),
        "any star": ("from os.path import *\n", "line 3: `from os.path import *`: a script imports the names it reads"),
        "nested": ("def g():\n    x = 1\n    def h():\n        x = 2\n    return h\n", "line 6: `x` in h() is bound already, at line 4"),
    }
    for name, (body, want) in cases.items():
        p = tmp_path / f"{name}.py"
        p.write_text(head + body + tail, encoding="utf-8")
        assert cli.main([str(p)]) == 1, name
        err = capsys.readouterr().err
        assert want in err, (name, err)
    ok = tmp_path / "ok.py"
    ok.write_text(head + "def shape(n):\n    out = [k for k in range(n)]\n    for _ in out:\n        pass\n    return out\nshape(2)\n_ = 1\n" + tail,
                  encoding="utf-8")
    assert cli.main([str(ok), "--out", str(tmp_path)]) == 0, capsys.readouterr().err


def test_the_script_check_reads_every_form_of_binding():
    """`aeiou.scope` over Python's binding forms: an assignment of each kind, a `for`, `with`,
    `except`, `import`, a walrus (in a comprehension it binds the function's name), a default
    and a decorator evaluated where the function is defined, a class whose names its methods do
    not see, and `global` and `nonlocal`, which bind the outer name and so rebind nothing."""
    from aeiou import scope
    src = '''import os.path as osp
from aeiou import *
a = 1
b: int = 2
c, *d = 3, 4
e = 0
e += 1
def deco(fn):
    return fn
@deco
def f(x=a, *args, k=b, **kw):
    global e
    e = 2
    for (i, j) in [(1, 2)]:
        pass
    with open("x") as fh:
        pass
    try:
        pass
    except OSError as err:
        pass
    import json
    y = [(w := v) for v in range(2)]
    def g():
        nonlocal y
        y = 1
    return fh, err, json, w, i, j
class C(object, metaclass=type):
    q = 1
    def m(self):
        q = 2
        return q
'''
    assert scope.shadowed(src.replace("from aeiou import *\n", "from aeiou import Workload\n"), "t.py") == []
    bad = src + "def h(a, osp=None):\n    for c in ():\n        pass\n    with open('x') as d:\n        pass\n    s = lambda C: C\n"
    got = scope.shadowed(bad.replace("from aeiou import *\n", "from aeiou import s\n"), "t.py")
    want = [("a", "h()"), ("osp", "h()"), ("c", "h()"), ("d", "h()"), ("s", "h()"), ("C", "a lambda")]
    assert [(g.split("`")[1], g.split(" in ")[1].split(" is ")[0]) for g in got] == want, got


# ---- contract 0.34: the storage's answers (brief item 84's stage 2, DESIGN_REVIEW.md §3.100) ----

def _answers_wl(order="run"):
    from aeiou.dists import timed, victim
    w = Workload("t")
    w.param("retry", 1)
    kv = w.namespace("kv", pattern="kv/{key}", fields={"key": int}, size=1, seed=1)
    def body(b):
        with b.answer(lambda: b.unlink(kv.object(key=victim() % 1000), expect=["ENOENT"]), errno="ENOENT", plan=False):
            with b.when(w.P.retry != 0):
                b.keep()
    c = cache("c", [cached("stored")], capacity=4, evict=timed(100, True, 1), on_evict=(1, body))
    return w, kv, c


def test_answered_answer_and_keep_serialize_and_validate():
    """`answered` (a range of keys answered on workers, bound where its span stands), `answer`
    (one op and a branch on its answer, `otherwise()` its `else`), and `keep` in an `on_evict`
    body: contract 0.34, rule V39."""
    w, kv, c = _answers_wl()
    with w.actor("gpu", count=1) as a:
        with a.timeline("tl", caches=[c], workers={"w": (1, 4096)}, order="run"):
            h = a.holds(c, keys("k", 2, lambda k: k), "own")
            with a.group("mg12", measure="s"):
                with a.answered("q", 2, "w", bind="got", plan=h, frm=0) as (q, got):
                    a.stat(kv.object(key=q), expect=["ENOENT"])
            with a.loop("i", got.len) as i:
                with a.submit("w"):
                    with a.answer(lambda: a.stat(kv.object(key=got[i]), expect=["ENOENT"]), errno="ENOENT", plan=i == 0):
                        a.stat(kv.object(key=got[i] + 100))
                    with a.otherwise():
                        a.stat(kv.object(key=got[i] + 200))
    ast = w.build()
    assert ast["ast"] == "0.36"
    tl = ast["actors"]["gpu"]["body"][0]["timeline"]
    ev = tl["caches"][0]["on_evict"]["body"][0]["answer"]
    assert ev["then"] == [{"cond": {"if": {"ne": [{"param": "retry"}, 0]}, "then": [{"keep": {}}]}}]
    ans = tl["body"][1]["group"]["body"][0]["answered"]
    assert (ans["index"], ans["plan"], ans["bind"], ans["from"]) == ("q", "own", "got", 0)
    br = tl["body"][2]["loop"]["body"][0]["submit"]["body"][0]["answer"]
    assert br["match"] == {"errno": ["ENOENT"]} and "stat" in br["op"] and len(br["then"]) == len(br["else"]) == 1


def test_answered_and_answer_are_refused_where_they_mean_nothing():
    """V39 where the builder can see it: outside a run-ordered timeline, a span, or its body;
    workers not declared; a plan that is no set; an op that is not one op or does not expect
    what it matches; a body with no answering op; `keep` outside an `on_evict` body."""
    from aeiou.builder import BuildError
    w, kv, c = _answers_wl()
    with w.actor("gpu", count=1) as a:
        with pytest.raises(BuildError, match=re.escape("answer: outside a timeline, where nothing is planned (V39)")):
            with a.answer(lambda: a.stat(kv.object(key=1), expect=["ENOENT"]), errno="ENOENT", plan=True):
                pass
        with a.timeline("tp", workers={"w": (1, 4096)}):
            with pytest.raises(BuildError, match=re.escape("whose order is the plan's: no run answers it (V39)")):
                with a.answer(lambda: a.stat(kv.object(key=1), expect=["ENOENT"]), errno="ENOENT", plan=True):
                    pass
    w, kv, c = _answers_wl()
    with w.actor("gpu", count=1) as a:
        with a.timeline("tl", caches=[c], workers={"w": (1, 4096)}, order="run"):
            h = a.holds(c, keys("k", 2, lambda k: k), "own")
            with pytest.raises(BuildError, match=re.escape("answered: outside a measured group")):
                with a.answered("q", 2, "w", bind="got", plan=h):
                    pass
            with a.group("mg13", measure="s"):
                with pytest.raises(BuildError, match=re.escape("declares no workers `x` (V39)")):
                    with a.answered("q1", 2, "x", bind="g1"):
                        pass
                with pytest.raises(BuildError, match=re.escape("`plan` is a set")):
                    with a.answered("q2", 2, "w", bind="g2", plan="own"):
                        pass
                with pytest.raises(BuildError, match=re.escape("its body declares no answering op")):
                    with a.answered("q3", 2, "w", bind="g3"):
                        a.stat(kv.object(key=1))
                with a.loop("i", 2):
                    with pytest.raises(BuildError, match=re.escape("in a loop or a condition of measured group `s`")):
                        with a.answered("q4", 2, "w", bind="g4"):
                            pass
            for op, errno, needle in [(lambda: a.compute(1), "ENOENT", "a `compute` in a `submit` body"),
                                      (lambda: (a.stat(kv.object(key=1), expect=["ENOENT"]), a.stat(kv.object(key=2), expect=["ENOENT"])), "ENOENT", "writes 2 statement(s); it writes one op"),
                                      (lambda: None, "ENOENT", "writes 0 statement(s)"),
                                      (lambda: a.stat(kv.object(key=1)), "ENOENT", "`match` names ENOENT, which its `op` does not expect"),
                                      (lambda: a.stat(kv.object(key=1), expect=["ENOENT"]), [], "`match` names no error")]:
                with pytest.raises(BuildError, match=re.escape(needle)):
                    with a.answer(op, errno=errno, plan=True):
                        pass
    with w.actor("cpu", count=1) as a:
        with pytest.raises(BuildError, match=re.escape("keep: outside a cache's `on_evict` body, where there is no victim to keep (V39)")):
            a.keep()


# ---- contract 0.35: the group statement (brief item 87) ----

def test_a_group_serializes_binds_where_it_stands_and_validates():
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.loop("i", 2):
            with a.group("chunk"):
                x = a.draw("x", uniform(0, 9))
            a.stat(ds.file(x))
    ast = w.build()
    assert ast["ast"] == "0.40"  # a draw: `sites: "binding"` (contract 0.40)
    loop = ast["actors"]["gpu"]["body"][0]["loop"]
    assert loop["body"][0] == {"group": {"name": "chunk", "body": [{"let": {"name": "x", "value": {"draw": {"uniform": {"lo": 0, "hi": 9}}}}}]}}
    assert loop["body"][1]["stat"]["file"]["file"]["id"] == {"ref": "x"}
    validate(ast)          # raises on an error


def test_a_groups_name_is_an_identifier_used_once():
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with pytest.raises(BuildError, match=re.escape("group 'Bad' must match")):
            with a.group("Bad"):
                pass
        with a.group("g"):
            a.let("y", 1)
    with w.actor("cpu") as a:
        with pytest.raises(BuildError, match=re.escape("group `g` is named twice in the abstract; a group's name keys the draws in it (V40)")):
            with a.group("g"):
                pass


def test_an_answered_stands_in_a_group_of_its_span():
    """A group is transparent: an `answered` in a group directly in a span's body stands in the
    span's body, and binds where the span stands, for the builder as for the checkers."""
    w, kv, c = _answers_wl()
    with w.actor("gpu", count=1) as a:
        with a.timeline("tl", caches=[c], workers={"w": (1, 4096)}, order="run"):
            h = a.holds(c, keys("k", 2, lambda k: k), "own")
            with a.group("mg14", measure="s"):
                with a.group("look"):
                    with a.answered("q", 2, "w", bind="got", plan=h, frm=0) as (q, got):
                        a.stat(kv.object(key=q), expect=["ENOENT"])
            with a.loop("i", got.len) as i:
                a.stat(kv.object(key=got[i] + 100))
    ast = w.build()
    assert ast["ast"] == "0.36"
    validate(ast)


def test_a_recompute_demand_now_and_a_window_serialize_validate_and_are_contract_0_37():
    """Contract 0.37, rule V41 (brief item 83 (i)'s stage 3): a `compute`'s `recompute`, moving
    the planned clock alone; `demand_now()`, the lane's demand clock; and a timeline's `window`,
    W and M judging the measured groups and H the history. Each makes a document 0.37's; the
    builder refuses a recompute outside a timeline and a window with keys of its own, the
    checker a demand part that reads what follows the run."""
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with a.timeline("tl", order="run", window={"history": 100, "warmup": 5, "measured": P.n}):
            with a.loop("i", 3):
                with a.when(demand_now() < 30):
                    a.compute(10, recompute=5)
                    a.stat(ds.file(1))
    ast = w.build()
    assert ast["ast"] == "0.37"
    tl = ast["actors"]["gpu"]["body"][0]["timeline"]
    assert tl["window"] == {"history": 100, "warmup": 5, "measured": {"param": "n"}}
    cond = tl["body"][0]["loop"]["body"][0]["cond"]
    assert cond["if"] == {"lt": [{"demand_now": {}}, 30]}
    assert cond["then"][0] == {"compute": {"ns": 10, "recompute": 5}}
    validate(ast)
    # each alone makes 0.37's; none, 0.36's
    for body, want in ((lambda a: a.compute(1, recompute=1), "0.37"), (lambda a: a.demand(t=demand_now()), "0.37"), (lambda a: a.compute(1), "0.36")):
        w, P, ds = _wl()
        with w.actor("gpu") as a:
            with a.timeline("tl"):
                body(a)
        assert w.build()["ast"] == want
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        with pytest.raises(BuildError, match=r"compute: a recompute outside a timeline, where no clock is the demand's \(V41\)"):
            a.compute(1, recompute=2)
        with pytest.raises(BuildError, match=r"window takes `warmup` and `measured`, and `history`"):
            with a.timeline("tl", window={"warmup": 1}):
                pass
    bad = json.loads(json.dumps(ast))
    bad["actors"]["gpu"]["body"][0]["timeline"]["body"][0]["loop"]["body"][0]["cond"]["then"][0]["compute"]["ns"] = {"now": {}}
    with pytest.raises(BuildError, match=r"reads `now`, which follows the run: a `compute`'s `ns` in a timeline is its demand part"):
        validate(bad)


def test_hooks_emits_the_clock_and_a_content_serialize_validate_and_are_contract_0_41():
    """Contract 0.41 (brief item 88, stage A1; DESIGN_REVIEW.md §3.100, "Contract 0.41
    proposed"): a `hook` by name and scope (V47), `clock()` read and its value given to an
    `emit` (V46), `hosts` and `host_ranks` read, and a namespace's `content` of `word()` (V48).
    Each makes a document 0.41's; the builder refuses a hook or emit in a timeline, an unknown
    hook or reduction, and a content where no instance writes; the checker a clock's value
    anywhere but an emit."""
    w, P, ds = _wl()
    ns = w.namespace("o", pattern="o/{k}", fields={"k": int}, size="as_written", seed=5,
                     content=gpu_id * 2**32 + 7 + word())
    with w.actor("gpu") as a:
        t0 = a.let("t0", clock())
        f = a.let("f", ns.object(k=gpu_id))
        a.open(f, flags=["WRONLY", "CREAT"])
        a.write(f, P.n)
        a.close(f)
        a.hook("sync", "host")
        t1 = a.let("t1", clock())
        a.emit("start", t0, "min")
        a.emit("took", t1 - t0, "hist")
        a.emit("hr", P.host_ranks + P.hosts, "max")
    ast = w.build()
    assert ast["ast"] == "0.41"
    assert ast["namespaces"]["o"]["content"] == {"word": {"add": [{"add": [{"mul": [{"actor": "id"}, 2**32]}, 7]}, {"word": {}}]}}
    body = ast["actors"]["gpu"]["body"]
    assert {"hook": {"name": "sync", "scope": "host"}} in body
    assert {"emit": {"name": "took", "value": {"sub": [{"ref": "t1"}, {"ref": "t0"}]}, "reduce": "hist"}} in body
    validate(ast)
    # each alone makes 0.41's
    for body in (lambda a: a.hook("drop_caches"), lambda a: a.emit("x", 1, "sum"), lambda a: a.emit("x", P.hosts, "max")):
        w, P, ds = _wl()
        with w.actor("gpu") as a:
            body(a)
        assert w.build()["ast"] == "0.41"
    w, P, ds = _wl()
    with w.actor("gpu") as a:
        for call, want in ((lambda: a.hook("fsync"), r"hook `fsync`: no such hook"),
                           (lambda: a.hook("sync", "node"), r"scope 'node' is not"),
                           (lambda: a.emit("x", 1, "mean"), r"reduce 'mean' is not")):
            with pytest.raises(BuildError, match=want):
                call()
        with a.timeline("tl"):
            with pytest.raises(BuildError, match=r"a `hook` inside a timeline: .*\(V47\)"):
                a.hook("sync")
            with pytest.raises(BuildError, match=r"an `emit` inside a timeline: .*\(V46\)"):
                a.emit("x", 1, "sum")
    for kw, why in (({"input": True}, "an `input` namespace"), ({"state": True}, "a `state` namespace"),
                    ({"protocol": "s3"}, "an object store")):
        w, P, ds = _wl()
        with pytest.raises(BuildError, match=f"`content` on {re.escape(why)}"):
            w.namespace("q", pattern="q/{k}", fields={"k": int}, size="as_written", seed=6, content=word(), **kw)
    for name in ("hosts", "host_ranks"):
        w, P, ds = _wl()
        with pytest.raises(BuildError, match=f"`{name}` is reserved \\(contract 0.41\\)"):
            w.param(name, 1)
    bad = json.loads(json.dumps(ast))
    bad["actors"]["gpu"]["body"][3]["write"]["len"] = {"ref": "t0"}
    with pytest.raises(BuildError, match=r"reads the clock \(`t0`\): a clock's value reaches only an `emit` \(V46\)"):
        validate(bad)


# ---- RC2 ----

def test_a_name_that_is_an_expressions_kind_is_a_name():
    """The searches for a kind (a version's constructs, V46's clock, whether a body draws) skip the
    maps whose keys are names: a field `ref` given a binding had crashed the build (`unhashable
    type`), and an only actor named `draw` had been given `sites`. The checkers' own cases are
    `refusals.json`'s."""
    w = Workload("t")
    ns = w.namespace("o", pattern="o/{ref}", fields={"ref": "int"}, size=1, seed=1)
    with w.actor("draw") as a:
        q = a.let("q", 3)
        a.stat(ns.object(ref=q))
        t0 = a.let("t0", clock())
        a.emit("e", clock() - t0, "max")
    ast = w.build()
    assert ast["ast"] == "0.41" and "sites" not in ast


def test_rule_v3_judges_a_long_sum_once_and_a_binding_of_itself_not_at_all():
    """`_at_least` judged a sum's terms anew at each level, for k and for 0, so forty terms never
    ended, and a binding defined through itself had no end at all; an alias of itself sent the
    read-only rules round the same way. The checkers' own cases are `refusals.json`'s."""
    w = Workload("t")
    P = w.params(n=0)
    ns = w.namespace("o", pattern="o/{i}", fields={"i": "int"}, size=1, seed=1)
    with w.actor("gpu") as a:
        q = a.let("q", P.n)
        total = q
        for _ in range(40):
            total = total + q
        with a.loop("i", 9, start=total) as i:
            a.stat(ns.object(i=i))
    w.build()
    for name, value in (("f", lambda a: a.ref("f") + 1), ("h", lambda a: a.ref("h"))):
        w = Workload("t")
        ns = w.namespace("o", pattern="o/{i}", fields={"i": "int"}, size=1, seed=1)
        with w.actor("gpu") as a:
            x = a.let(name, value(a))
            if name == "h":
                a.write(x, 1)
            with a.loop("i", 9, start=x) as i:
                a.stat(ns.object(i=i))
        with pytest.raises(BuildError, match=f"binding `{name}` not in scope"):
            w.build()


def test_a_parameters_float_default_makes_a_float():
    """`ratio=1.0` was lifted to the integer 1, so `--param ratio=0.5` was refused as no integer."""
    w = Workload("t")
    P = w.params(ratio=1.0, batch=8, xs=[1.0, 2.5])
    ns = w.namespace("o", pattern="o/{i}", fields={"i": "int"}, size=1, seed=1)
    with w.actor("gpu") as a:
        with a.loop("i", P.batch) as i:
            a.stat(ns.object(i=i))
    ast = w.build()
    got = {k: ast["params"][k]["default"] for k in ("ratio", "batch", "xs")}
    assert json.dumps(got) == '{"ratio": 1.0, "batch": 8, "xs": [1.0, 2.5]}'


def test_twice_compares_the_names_of_both_builds(tmp_path):
    """A workload only one of the two builds makes: the first build's names alone were compared."""
    script = tmp_path / "u.py"
    script.write_text("from aeiou import Workload\n"
                      "for i in range(2 - hash('a') % 2):\n"             # 1 under PYTHONHASHSEED 1, 2 under 4242
                      "    w = Workload(f'u_{i}')\n    ns = w.namespace('o', pattern='o/{i}', fields={'i': 'int'}, size=1, seed=1)\n"
                      "    with w.actor('a') as a:\n        a.stat(ns.object(i=1))\n")
    r = _run_cli(["--twice", "-o", tmp_path, script])
    assert r.returncode == 1 and not list(tmp_path.glob("*.json")), r.stderr
    assert "not reproducible" in r.stderr and "['u_0'], the other ['u_0', 'u_1']" in r.stderr, r.stderr


def test_the_packages_own_example_builds(tmp_path):
    """Its docstring's example star-imported, which `aeiou-build` refuses (V38), and wrote its AST
    itself under it."""
    import textwrap
    import aeiou
    text = aeiou.__doc__.split("never runs a workload.\n", 1)[1]
    script = tmp_path / "s.py"
    script.write_text(textwrap.dedent(text))
    r = _run_cli(["--hermetic", "-o", tmp_path, script])
    assert r.returncode == 0 and (tmp_path / "file_per_sample.ast.json").exists(), r.stderr


A_SCRIPT = "from aeiou import Workload\nw = Workload('good')\nwith w.actor('a') as a:\n    a.compute(1)\nif __name__ == '__main__':\n    w.write()\n"


def test_an_output_that_cannot_be_written_is_one_line(tmp_path):
    """RC3 review: `-o` naming a file, or a directory that takes no file, was a traceback."""
    script = tmp_path / "a.py"
    script.write_text(A_SCRIPT)
    a_file = tmp_path / "file"
    a_file.write_text("")
    taken = tmp_path / "taken"
    (taken / "good.ast.json").mkdir(parents=True)
    for out in (a_file, taken):
        r = _run_cli([script, "-o", out])
        assert (r.returncode, r.stdout) == (1, ""), r.stdout
        assert re.fullmatch(rf"FAIL a\.py: {re.escape(str(out))}/good\.ast\.json: (File exists|Is a directory)\n", r.stderr), r.stderr


@pytest.mark.parametrize("flags", [(), ("--twice",), ("--hermetic",)])
def test_a_script_that_prints_builds(tmp_path, flags):
    """RC3 review: an isolated build's abstracts are read from the child's standard output, which
    a script's own `print` was mixed into: `JSONDecodeError`. And of one that fails, the reason is
    still the last line shown."""
    script = tmp_path / "a.py"
    script.write_text("print('hello')\n" + A_SCRIPT + "print('bye')\n")
    r = _run_cli([*flags, script])
    assert r.returncode == 0 and "wrote " in r.stdout, r.stderr
    script.write_text("print('hello')\nraise ValueError('the reason')\n")
    r = _run_cli([*flags, script])
    assert r.returncode == 1 and r.stderr.rstrip().splitlines()[-1].endswith("the reason"), r.stderr


def test_the_readmes_build_command_names_the_authoring_scripts():
    """RC3 review: builder/README.md's `find` took in a class's shared module (`lib/`), which
    makes no Workload, so the command failed."""
    line = next(x for x in (BUILDER / "README.md").read_text(encoding="utf-8").splitlines() if x.startswith(".venv/bin/aeiou-build "))
    found = subprocess.run(re.search(r"\$\((find .*?)\)", line)[1], shell=True, cwd=BUILDER, capture_output=True, text=True, check=True).stdout
    assert sorted((BUILDER / p).resolve() for p in found.split()) == ABSTRACTS


def test_two_mistakes_of_a_first_abstract_are_named_with_their_way_out():
    """RC4 review: a loop over a symbolic count, and a compute given in seconds, which planned
    none."""
    b = Workload("t")
    n = b.param("n", 4)
    with pytest.raises(TypeError, match=r"cursor\.loop\(name, n\), not range\(n\)"):
        range(n)
    with b.actor("gpu") as gpu:
        with pytest.raises(BuildError, match=r"0\.323 is under one nanosecond.*0\.323 s is 323000000"):
            gpu.compute(0.323)
        gpu.compute(0)
        gpu.compute(1.5)
