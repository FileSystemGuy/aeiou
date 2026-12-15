"""`Namespace.name_contains`: find's `-name "*TEXT*"` as arithmetic over a name's integer fields
(brief item 88's A5, `IO500_REGISTER.md` G12, decided 2026-12-14), held against Python's own test
of the formatted name."""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

# ---- a name's text, as arithmetic (brief item 88's A5, IO500_REGISTER.md G12) ----

def _eval(x, env):
    """The integer value of an expression's AST over `env` (the field names' values): the
    operators `name_contains` writes."""
    if isinstance(x, bool) or isinstance(x, int):
        return int(x)
    if isinstance(x, dict) and "ref" in x:
        return env[x["ref"]]
    (op, args), = x.items()
    a = [_eval(v, env) for v in args]
    return {"div": lambda p, q: p // q, "mod": lambda p, q: p % q, "eq": lambda p, q: int(p == q),
            "ge": lambda p, q: int(p >= q), "and": lambda p, q: int(bool(p) and bool(q)),
            "or": lambda p, q: int(bool(p) or bool(q))}[op](*a)


def _contains(ns_pattern, text, fields, values):
    """`name_contains` of a namespace of `ns_pattern`, evaluated at `values` (the int fields
    referenced by name), against Python's own test of the formatted name's last component."""
    from aeiou.builder import Workload as W
    from aeiou.nodes import Ref, ast_of
    w = W("nc_probe_" + str(abs(hash((ns_pattern, text))) % 10**9))
    ns = w.namespace("n", pattern=ns_pattern, fields=fields, size=0, seed=1)
    refs = {k: (v if fields[k] is str else Ref(k)) for k, v in values.items()}
    got = ns.name_contains(text, **refs)
    got = got if isinstance(got, bool) else bool(_eval(ast_of(got), values))
    from aeiou.pattern import Pattern
    name = Pattern(ns_pattern).format(**values).rsplit("/", 1)[-1]
    return got, text in name


def test_a_name_s_text_is_its_fields_digits():
    pat = "{base}/test-dir.0-0/mdtest_tree.0/file.mdtest.{owner}.{i}"
    seen = set()
    for owner in (0, 1, 10, 101, 1001, 2010, 10000):
        for i in list(range(0, 1200, 7)) + [1010, 2001, 10001, 100100, 9_010_000, 10**17 + 1]:
            got, want = _contains(pat, "01", {"base": str, "owner": int, "i": int}, {"base": "mdtest-hard", "owner": owner, "i": i})
            assert got == want, (owner, i)
            seen.add(want)
    assert seen == {True, False}


def test_a_zero_padded_field_counts_its_leading_zeros():
    # ior_file_easy.00000001 holds "01", ior_file_easy.00000002 does not, 00000010 does
    for rank in list(range(0, 300)) + [10_000_001, 99_999_999]:
        got, want = _contains("{dir}/ior_file_easy.{rank:08}", "01", {"dir": str, "rank": int}, {"dir": "ior-easy", "rank": rank})
        assert got == want, rank
    for i in range(0, 1100, 3):
        got, want = _contains("{base}/{rank}_{d}/file-{i}", "01", {"base": str, "rank": int, "d": int, "i": int},
                              {"base": "mdworkbench", "rank": 3, "d": 1, "i": i})
        assert got == want, i


def test_a_name_s_literal_text_is_known_when_built():
    from aeiou.builder import Workload as W
    from aeiou.nodes import Ref
    w = W("nc_literals")
    ns = w.namespace("n", pattern="{d}/data.{i}", fields={"d": str, "i": int}, size=0, seed=1)
    assert ns.name_contains("data", d="x", i=Ref("i")) is True
    assert ns.name_contains("zz", d="x", i=Ref("i")) is False                  # no digits: fields never hold it
    assert ns.name_contains("01", d="x01", i=0) is False                       # the directory is not the name
    assert ns.name_contains("01", d="x", i=1001) is True                       # a constant field, decided now
    ns2 = w.namespace("m", pattern="file-{s}", fields={"s": str}, size=0, seed=1)
    assert ns2.name_contains("01", s="a01b") is True


@pytest.mark.parametrize("pattern, fields, values, text, needle", [
    ("x1{i}", {"i": int}, {"i": "ref"}, "01", "a digit beside"),            # "x1" then "0..." could span
    ("{a}{b}", {"a": int, "b": int}, {"a": "ref", "b": "ref"}, "01", "a digit beside"),
    ("v{i:x}", {"i": int}, {"i": "ref"}, "01", "hexadecimal"),
    ("v{i}", {"i": int}, {"i": "ref"}, "a1", "digits and other characters"),
    ("v{i}", {"i": int}, {"i": "ref"}, "", "empty"),
    ("v{s}", {"s": str}, {"s": "ref"}, "01", "a string field"),
])
def test_a_name_test_arithmetic_cannot_decide_is_refused(pattern, fields, values, text, needle):
    from aeiou.builder import Workload as W
    from aeiou.nodes import BuildError, Ref
    w = W("nc_refused_" + str(abs(hash((pattern, text))) % 10**9))
    ns = w.namespace("n", pattern=pattern, fields=fields, size=0, seed=1)
    with pytest.raises(BuildError, match=needle):
        ns.name_contains(text, **{k: Ref(k) for k in values})
