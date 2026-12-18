"""`Namespace.name_matches` and `name_contains`: a name tested against a glob (contract 0.43, rule
V51; `IO500_REGISTER.md` G33, decided 2026-12-17), in place of G12's arithmetic over a name's
digits (2026-12-14); the glob held to the runner's and check.py's by `schema/glob-cases.json`."""
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "builder"))


def test_the_builders_glob_is_check_pys_and_matches_the_shared_cases():
    """`aeiou/glob.py` is check.py's two functions, word for word, and both match
    `schema/glob-cases.json` as the runner's `glob.rs` does (its own test reads the file)."""
    from aeiou import glob as g
    from aeiou.validate import _load
    _schema, check = _load()
    src = (ROOT / "schema" / "check.py").read_text(encoding="utf-8")
    mine = (ROOT / "builder" / "aeiou" / "glob.py").read_text(encoding="utf-8")
    body = src[src.index("def glob_parse(text: str):"):src.index("def param_refs(x, out: set):")].rstrip()
    assert body in mine
    cases = json.loads((ROOT / "schema" / "glob-cases.json").read_text(encoding="utf-8"))
    for parse, match in ((g.glob_parse, g.glob_matches), (check.glob_parse, check.glob_matches)):
        for glob, name, want in cases["matches"]:
            pieces, why = parse(glob)
            assert why is None and match(pieces, name) == want, (glob, name)
        for glob, why in cases["refusals"]:
            assert parse(glob) == (None, why), glob


def _ns(pattern, fields):
    from aeiou.builder import Workload as W
    w = W("nm_" + str(abs(hash(pattern)) % 10**9))
    return w, w.namespace("n", pattern=pattern, fields=fields, size=0, seed=1)


def test_name_contains_is_the_glob_of_its_text_between_stars():
    """pfind's `-name TEXT`, an unanchored regex (`pfind-options.c` 75–99): the glob `*TEXT*`,
    a special character written as a class of itself; the namespace's object its operand."""
    from aeiou.nodes import Ref, ast_of
    _w, ns = _ns("{base}/test-dir.0-0/mdtest_tree.0/file.mdtest.{owner}.{i}", {"base": str, "owner": int, "i": int})
    got = ast_of(ns.name_contains("01", base="mdtest-hard", owner=Ref("o"), i=Ref("i")))
    assert got == {"name_matches": {"of": {"object": {"namespace": "n", "fields": {"base": "mdtest-hard", "owner": {"ref": "o"},
                                                                                   "i": {"ref": "i"}}}}, "glob": "*01*"}}
    assert ast_of(ns.name_contains("a*?[b", base="x", owner=Ref("o"), i=Ref("i")))["name_matches"]["glob"] == "*a[*][?][[]b*"


def test_a_name_known_when_built_is_decided_when_built():
    """Every field a literal: the name formatted as the runner formats it and tested now; text
    in a literal part of the name True whatever the fields; the directory never part of it."""
    from aeiou.nodes import Ref
    _w, ns = _ns("{d}/data.{i}", {"d": str, "i": int})
    assert ns.name_contains("data", d="x", i=Ref("i")) is True
    assert ns.name_contains("01", d="x01", i=0) is False
    assert ns.name_contains("01", d="x", i=1001) is True
    assert ns.name_matches("data.[0-9]", d="x", i=7) is True
    assert ns.name_matches("data.[0-9]", d="x", i=17) is False
    _w, ns2 = _ns("r/ior_file_easy.{rank:08}", {"rank": int})
    assert ns2.name_contains("01", rank=1) is True and ns2.name_contains("01", rank=2) is False


@pytest.mark.parametrize("call, needle", [
    (lambda ns: ns.name_matches("", d="x", i=0), "an empty glob"),
    (lambda ns: ns.name_matches("a[b", d="x", i=0), "unterminated class"),
    (lambda ns: ns.name_contains("", d="x", i=0), "an empty text"),
    (lambda ns: ns.name_matches("*", d="x"), "has fields"),
])
def test_a_name_test_that_cannot_be_written_is_refused(call, needle):
    from aeiou.nodes import BuildError
    _w, ns = _ns("{d}/data.{i}", {"d": str, "i": int})
    with pytest.raises(BuildError, match=needle):
        call(ns)


def test_a_name_test_is_written_into_a_document_of_0_43():
    """A `name_matches` in an actor's `when`, the document stamped 0.43 by what it uses."""
    from aeiou import Workload
    w = Workload("nm_doc")
    ns = w.namespace("o", pattern="d/item.{k}", fields={"k": int}, size="as_written", seed=1)
    with w.actor("x") as a:
        with a.loop("k", 4) as k:
            f = a.let("f", ns.object(k=k))
            with a.when(ns.name_matches("item.[0-1]*", k=k)):
                a.stat(f)
    ast = w.build()
    assert ast["ast"] == "0.43"
