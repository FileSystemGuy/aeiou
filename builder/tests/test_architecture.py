"""`ARCHITECTURE.md` §5's table and the checkers say the same thing about where a statement may
stand. The section gives every statement a set of effects and every context (an actor's body
outside a timeline, a timeline's lane, a `span`'s body, a `submit`'s body, an `on_evict` body)
the effects it allows; rules V30, V34, V35, and V36 are those two tables read together. Here the
tables are read from the document itself, every statement of the schema is placed in every
context, and the two expressions that read a timeline's log (`published`, `entry`, which the
first table gives the effect `read`; contract 0.22) in an op of each, and `schema/check.py`'s `Check` (and, when the runner is built, `aeiou check`) must
refuse exactly the placements the tables refuse. A statement the schema gains and the document
does not classify fails, as does a ban list changed in a checker without the document."""
from __future__ import annotations

import copy
import json
import os
import pathlib
import re
import subprocess

import pytest

from aeiou.validate import _load

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUNNER = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou"))
DOC = ROOT / "ARCHITECTURE.md"
_, check = _load()
KINDS = set(check.SCHEMA["$defs"]["node"]["properties"])
OPS = KINDS - check.CONTROL
# the expressions the first table gives an effect: each is placed as the file id of a `stat`
EXPRS = {"published": {"published": "tl"}, "entry": {"entry": {"timeline": "tl", "index": 0, "key": "a"}},
         "used": {"used": "u"}, "entries": {"entries": "u"}}        # a cache's fill (contract 0.29)

# the contexts, by the words of the table's first column
# a row is the first context whose words it holds, so the longer names go first
CONTEXTS = {"spanout": "measured group's body outside a timeline", "outside": "An actor's body outside a timeline",
            "lane": "A timeline's lane", "span": "measured group's body", "submit": "`submit`'s body", "evict": "`on_evict` body"}

# a refusal for where a statement stands, in either checker's words (the two word them alike)
PLACEMENT = re.compile(r"inside a timeline|outside a timeline|in a `submit` body|in an `on_evict` body|in measured group `"
                       r"|inside timeline `|no timeline `tl` encloses|no timeline declares"
                       r"|outside a measured group, which|outside a cache's `on_evict` body")         # V39's (contract 0.34)

F = {"file": {"dataset": "d", "id": 1}}
O = {"object": {"namespace": "o", "fields": {"k": 0}}}
DIR = {"dir": {"dataset": "d", "id": 0}}
SEQ = {"shared": {"id": 1, "n": 2}}
STAT = {"stat": {"file": F}}
CACHE = {"cache": "u", "keys": {"index": "j", "count": 2, "key": {"chunk_key": {"seq": SEQ, "chunk": {"index": "j"}, "per": 1}}}}

# one small instance of every statement of the schema; a body holds one `stat`, so a statement
# that only encloses others shows the effect `op` alone
INSTANCES = {
    "let": {"name": "x", "value": 1},
    "loop": {"index": "i", "to": 1, "body": [STAT]},
    "cond": {"if": True, "then": [STAT]},
    "phase": {"name": "p", "body": [STAT]},
    "group": {"name": "gr", "body": [STAT]},          # contract 0.35: one statement in its parent
    "array": {"name": "arr", "count": 2, "index": "ai", "value": 1},
    "compute": {"ns": 1},
    "parallel": {"index": "k", "width": 1, "body": []},
    "channel": {"name": "ch", "capacity": 1},
    "put": {"channel": "ch", "seq": 0},
    "take": {"channel": "ch"},
    "barrier": {"scope": "host"},
    "loader": {"name": "ld", "index": "b", "workers": 1, "prefetch": 1, "batches": 1, "body": []},
    "trace": {"file": "t.jsonl", "sha256": "0" * 64},
    "timeline": {"name": "t2", "body": []},
    "publish": {"timeline": "tl", "values": {"a": 1}},
    "demand": {"values": {"a": 1}},
    "count": {"name": "c", "n": 1},
    "hook": {"name": "sync", "scope": "instance"},       # contract 0.41
    "emit": {"name": "e", "value": 1, "reduce": "sum"},
    "holds": {**CACHE, "bind": "b"},
    "set": {"bind": "x", "op": "union", "of": ["s0", "s0"]},
    "touch": {**CACHE},
    "store": {**CACHE},
    "acquire": {"resource": "r", "n": 1, "hold": "h"},
    "release": {"hold": "h0"},
    "submit": {"workers": "w", "body": [STAT]},
    "open": {"file": F, "flags": ["RDONLY"]},
    "close": {"file": F},
    "read": {"file": F, "len": 1},
    "write": {"file": O, "len": 1},
    "lseek": {"file": F, "offset": 0, "whence": "SET"},
    "ioctl": {"file": F, "request": "TCGETS"},
    "fadvise": {"file": F, "advice": "WILLNEED"},
    "fstat": {"file": F},
    "stat": {"file": F},
    "access": {"file": F, "mode": ["F_OK"]},
    "fsync": {"file": O},
    "fdatasync": {"file": O},
    "unlink": {"file": O},
    "truncate": {"file": O, "len": 0},
    "ftruncate": {"file": O, "len": 0},
    "fallocate": {"file": O, "len": 1},
    "mkdir": {"dir": DIR},
    "rmdir": {"dir": DIR},
    "rename": {"from": O, "to": {"object": {"namespace": "o", "fields": {"k": 1}}}},
    "readdir": {"dir": DIR, "repeat": "until_eof"},
    # contract 0.34 (V39): the storage's answers, placed in a timeline whose order follows the run
    "answered": {"index": "q", "count": 1, "workers": "w", "bind": "ab", "body": [{"stat": {"file": F, "expect": ["ENOENT"]}}]},
    "answer": {"op": {"stat": {"file": F, "expect": ["ENOENT"]}}, "match": {"errno": ["ENOENT"]}, "plan": False, "then": [STAT]},
    "keep": {},
}
ANSWERING = {"answered", "answer"}          # refused in a timeline of the plan's order (V39), whatever the context


def tables(text: str):
    """§5 of the document: each statement's effects, and each context's allowed effects (with
    whether its `fork` is the joined one alone)."""
    sec = text.split("### 5. The verifier", 1)[1].split("\n### 6.", 1)[0]
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in sec.splitlines() if ln.startswith("| `") or ln.startswith("| A")]
    effects, allows, joined_only = {k: set() for k in KINDS | set(EXPRS)}, {}, {}
    names = set()
    for r in rows:
        m = re.fullmatch(r"`(\w+)`", r[0])
        if m and len(r) == 3 and not any(w in r[0] for w in CONTEXTS.values()):
            names.add(m.group(1))
            named = OPS if m.group(1) == "op" else set(re.findall(r"`(\w+)`", r[2])) & set(effects)
            for k in named:
                effects[k].add(m.group(1))
    for r in rows:
        ctx = next((c for c, words in CONTEXTS.items() if words in r[0]), None)
        if ctx:
            allows[ctx] = set(re.findall(r"`(\w+)`", r[1]))
            assert allows[ctx] <= names, f"context `{r[0]}` allows an effect the first table lacks: {allows[ctx] - names}"
            joined_only[ctx] = "`fork` (joined)" in r[1]
    quiet = re.search(r"^((?:`\w+`,? (?:and )?)+)have no effect of their own", sec, re.M)
    none = set(re.findall(r"`(\w+)`", quiet.group(1)))
    return effects, allows, joined_only, none


def document(ctx: str, node: dict) -> dict:
    """An abstract with `node` in the context: a timeline with a cache, a resource, and workers,
    a hold `h0` taken for a `release` to give back."""
    ordered = {"name": "t", "order": [{"cached": "touched"}], "capacity": {"param": "n"}}
    tl = {"name": "tl", **({"order": "run"} if next(iter(node)) in ANSWERING else {}), "workers": [{"name": "w", "lanes": 1, "staging": 1024}],
          "resources": [{"name": "r", "capacity": 4}],
          "caches": [ordered, {"name": "u"}],
          "body": [{"publish": {"timeline": "tl", "values": {"a": 1}}}, {"acquire": {"resource": "r", "n": 1, "hold": "h0"}}]}
    if ctx == "lane":
        tl["body"].append(node)
    elif ctx == "span":
        tl["body"].append({"group": {"name": "outer", "measure": "outer", "body": [node]}})
    elif ctx == "submit":
        tl["body"].append({"submit": {"workers": "w", "body": [node]}})
    elif ctx == "evict":
        ordered["on_evict"] = {"lanes": 1, "body": [node]}
    if not (ctx == "lane" and "release" in node):
        tl["body"].append({"release": {"hold": "h0"}})
    body = [node] if ctx == "outside" else [{"group": {"name": "outer", "measure": "outer", "body": [node]}}] if ctx == "spanout" else [{"timeline": tl}]
    doc = {"ast": check.FLOOR, "name": "t", "params": {"n": {"default": 3}},
           "datasets": {"d": {"layout": "whole", "access": "map", "pattern": "d/{id}", "count": 10, "size": {"const": 1}, "seed": 1}},
           "namespaces": {"o": {"pattern": "o/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 2}},
           "actors": {"gpu": {"body": body}}}
    doc["ast"] = check.lowest(doc)[0]           # the version it carries is the lowest that holds what it uses
    return doc


def placements():
    """Every statement, `parallel` not joined beside the joined one, and each expression with an
    effect as the file id of a `stat`."""
    for kind in sorted(KINDS):
        yield kind, {kind: copy.deepcopy(INSTANCES[kind])}
    yield "parallel join:false", {"parallel": {**INSTANCES["parallel"], "join": False}}
    # a store that touches what it finds decides, on a tier that waits, before it changes anything
    yield "store present:touch", {"store": {**copy.deepcopy(INSTANCES["store"]), "present": "touch", "found": "b"}}
    # a group with a `measure` (contract 0.36, in place of 0.20's `span`) marks a measured region
    yield "group measure", {"group": {"name": "gm", "measure": "gm", "body": [copy.deepcopy(STAT)]}}
    for name, e in sorted(EXPRS.items()):
        yield f"{name} (expression)", {"stat": {"file": {"file": {"dataset": "d", "id": e}}}}


def by_table(name, node, ctx, effects, allows, joined_only):
    kind = next(iter(node))
    eff = set(effects[kind])
    if name.endswith(" (expression)"):
        eff |= effects[name.split()[0]]
    if name == "store present:touch":
        eff.add("stall")
    if name == "group measure":
        eff.add("measure")
    if kind in ("submit", "span", "loop", "cond", "phase", "group"):
        eff.add("op")                                   # the `stat` in its body
    if name == "parallel join:false" and joined_only[ctx]:
        return True
    return not eff <= allows[ctx]


def disagreements(refused_by_checker, text=None):
    effects, allows, joined_only, _ = tables(text or DOC.read_text(encoding="utf-8"))
    out = []
    for ctx in CONTEXTS:
        for name, node in placements():
            doc = document(ctx, node)
            table, code = by_table(name, node, ctx, effects, allows, joined_only), refused_by_checker(doc)
            if table != code:
                out.append(f"`{name}` in context `{ctx}`: the table {'refuses' if table else 'allows'} it, the checker {'refuses' if code else 'allows'} it")
    return out


def python_refuses(doc):
    return any(PLACEMENT.search(e) for e in check.Check(doc, "t").run())


def test_every_statement_has_an_instance_here():
    assert set(INSTANCES) == KINDS, f"statements of the schema with no instance in this test, or the reverse: {sorted(set(INSTANCES) ^ KINDS)}"


def test_the_document_classifies_every_statement():
    effects, allows, _, none = tables(DOC.read_text(encoding="utf-8"))
    assert set(allows) == set(CONTEXTS)
    unclassified = sorted(k for k in KINDS | set(EXPRS) if not effects[k] and k not in none)
    assert not unclassified, f"ARCHITECTURE.md §5 gives these statements no effect and does not list them as having none: {unclassified}"
    both = sorted(k for k in none if effects[k])
    assert not both, f"ARCHITECTURE.md §5 lists these as having no effect and gives them one: {both}"


def test_the_table_and_the_python_checker_place_statements_alike():
    assert disagreements(python_refuses) == []


@pytest.mark.skipif(not RUNNER.exists(), reason="runner binary not built")
def test_the_table_and_the_runner_place_statements_alike(tmp_path):

    def runner_refuses(doc, n=[0]):
        n[0] += 1
        f = tmp_path / f"t{n[0]}.ast.json"
        f.write_text(json.dumps(doc))
        r = subprocess.run([str(RUNNER), "check", str(f)], capture_output=True, text=True)
        return bool(PLACEMENT.search(r.stdout + r.stderr))
    assert disagreements(runner_refuses) == []


@pytest.mark.parametrize("ctx", CONTEXTS)
def test_now_is_read_in_every_context_of_a_timeline(ctx):
    """`now` is the lane's own clock, no state of the timeline: accepted in every context a
    timeline encloses, an eviction body and a `submit` body included, and refused outside one."""
    errs = check.Check(document(ctx, {"stat": {"file": {"file": {"dataset": "d", "id": {"now": {}}}}}}), "t").run()
    assert bool(errs) == (ctx in ("outside", "spanout")), errs
    assert all("now: outside a timeline" in e for e in errs)


@pytest.mark.parametrize("old, new, found", [
    # the measured group's row gaining `fork`: a `parallel` in one, which V36 refuses
    ("| A measured group's body | `op`, ", "| A measured group's body | `op`, `fork`, ", "`parallel` in context `span`: the table allows it, the checker refuses it"),
    # `holds` taken out of the first table: unclassified, so allowed everywhere by the table
    ("| `read` | Reads timeline state | `holds`; the expressions `published`, `entry`, `used`, and `entries` |", "| `read` | Reads timeline state | the expressions `published`, `entry`, `used`, and `entries` |", "`holds` in context `outside`: the table allows it, the checker refuses it"),
    # `entry` taken out: its op allowed in a `submit` body by the table
    ("the expressions `published`, `entry`, `used`, and `entries` |", "the expressions `published`, `used`, and `entries` |", "`entry (expression)` in context `submit`: the table allows it, the checker refuses it"),
    # a cache's fill taken out: read in an eviction body by the table
    ("the expressions `published`, `entry`, `used`, and `entries` |", "the expressions `published` and `entry` |", "`used (expression)` in context `evict`: the table allows it, the checker refuses it"),
    # the lane's row losing `write`
    ("`stall`, `read`, `write`, `fork` (joined or not)", "`stall`, `read`, `fork` (joined or not)", "`publish` in context `lane`: the table refuses it, the checker allows it"),
])
def test_a_wrong_table_is_caught(old, new, found):
    text = DOC.read_text(encoding="utf-8")
    assert text.count(old) == 1
    assert found in disagreements(python_refuses, text.replace(old, new))
