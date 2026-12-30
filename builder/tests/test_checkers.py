"""The two checkers refuse alike: `schema/check.py`'s semantic rules (`Check`) and the runner's
`aeiou check` (`validate.rs`) give every refusal at the same path in the same words. Each
document here breaks one rule; `Check` judges it directly (a document the JSON schema refuses
first in check.py still reaches the runner's own copy of the rule, so both copies are held to
one wording), and, when the runner is built, `aeiou check` judges the file."""
from __future__ import annotations

import copy
import json
import os
import pathlib
import subprocess

import pytest

from aeiou.validate import _load

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUNNER = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou"))
_, check = _load()

BASE = {"ast": "0.36", "name": "t",
        "params": {"n": {"default": 4}},
        "datasets": {"d": {"pattern": "d/{id}", "layout": "whole", "access": "map", "count": 8, "size": {"const": 10}, "seed": 1},
                     "arr": {"pattern": "a/v.bin", "layout": "array", "access": "indexed", "count": 4, "size": {"const": 4}, "slot": 4, "seed": 5},
                     "ix": {"pattern": "i/{id}", "layout": "whole", "access": "indexed", "count": 4, "size": {"const": 4}, "seed": 6}},
        "namespaces": {"o": {"pattern": "o/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 2},
                       "inp": {"pattern": "in/{k}", "fields": {"k": "int"}, "size": 8, "seed": 7, "input": True},
                       "s3o": {"pattern": "s3/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 8, "protocol": "s3"}},
        "actors": {"a": {"body": [{"stat": {"file": {"pick": {"dataset": "d"}}}}]}}}

PICK = {"pick": {"dataset": "d"}}


def obj(ns, **fields):
    return {"object": {"namespace": ns, "fields": fields or {"k": 0}}}


def loop(*nodes):
    return {"loop": {"index": "i", "to": 2, "body": list(nodes)}}


def body(*nodes):
    def edit(doc):
        doc["actors"]["a"]["body"] = list(nodes)
    return edit


def beside_timeline(*before, **kw):
    """An actor of the statements `before` and then a timeline of one `stat`."""
    return body(*before, {"timeline": {"name": "tl", "body": [{"stat": {"file": obj("o")}}], **kw}})


def ds(**kw):
    def edit(doc):
        doc["datasets"]["d"].update(kw)
    return edit


def framing(*weights):
    return ds(layout="compound", access="stream", samples_per_file=2,
              format={"class": "x", "framing": {"columns": [{"weight": w} for w in weights]}})


def extra(where, name, value):
    def edit(doc):
        doc[where][name] = value
    return edit


TOUCH_MANY = {"touch": {"cache": "c", "keys": {"index": "k", "count": 16777217, "key": 1}}}


def timeline(*nodes, order="run", name="tl", **kw):
    return {"timeline": {"name": name, "body": list(nodes), **({"order": order} if order != "plan" else {}), **kw}}


def cond(test, *nodes):
    return {"cond": {"if": test, "then": list(nodes)}}


def back(node, i="i"):
    """A binding read one iteration back and, past that, by the index `p` around it (V3)."""
    return {"let": {"name": "x", "value": {"cond": {"if": {"le": [{"index": i}, 0]}, "then": 1, "else": {"at": {"ref": "x", "index": {"sub": [{"index": i}, {"add": [1, node]}]}}}}}}}


NOW = {"lt": [{"now": {}}, 5]}          # what follows the run in a timeline of `order: run`
DEMAND = {"demand": {"values": {"k": 1}}}
COMPUTE = {"compute": {"ns": 7}}
FED = "under a condition, bound, or width that reads `now`, which follows the run: "
A = "actors/a/body/0"
T = f"{A}/timeline/body/0"
CASES = {
    # V30 (RC3): one timeline an actor, walked once
    "a timeline in a loop": (body(loop(timeline(COMPUTE))),
                             f"{A}/loop/body/0/timeline: a timeline in a `loop`, a `parallel`, or a `loader`: an actor walks one timeline, once (V30)"),
    "a timeline in a parallel": (body({"parallel": {"index": "w", "width": 1, "body": [timeline(COMPUTE, order="plan")]}}),
                                 f"{A}/parallel/body/0/timeline: a timeline in a `loop`, a `parallel`, or a `loader`: an actor walks one timeline, once (V30)"),
    "two timelines in an actor": (body(cond({"eq": [1, 1]}, timeline(COMPUTE)), timeline(COMPUTE, name="tm")),
                                  "actors/a/body/1/timeline: a second timeline in one actor: an actor walks one timeline, once (V30)"),
    # V37, V41 (RC3): a statement of the demand where how often it is walked follows the run
    "a demand under now": (body(timeline(cond(NOW, DEMAND))), f"{T}/cond/then/0/demand: {FED}a `demand` is the same for every system under test (V37)"),
    "a demand in an else under now": (body(timeline({"cond": {"if": NOW, "then": [], "else": [loop(DEMAND)]}})),
                                      f"{T}/cond/else/0/loop/body/0/demand: {FED}a `demand` is the same for every system under test (V37)"),
    "a demand in a loop to now": (body(timeline({"loop": {"index": "i", "to": {"now": {}}, "body": [DEMAND]}})),
                                  f"{T}/loop/body/0/demand: {FED}a `demand` is the same for every system under test (V37)"),
    "a compute in a parallel as wide as now": (body(timeline({"parallel": {"index": "i", "width": {"now": {}}, "body": [COMPUTE]}})),
                                               f"{T}/parallel/body/0/compute: {FED}a `compute`'s `ns` in a timeline is its demand part, the same for every system under test; "
                                               "one of `ns` 0 with a `recompute` may stand there (V41)"),
    # V3 (RC3): an index is at least 0 only from a start that is
    "at by a parallel's index from below 0": (body({"parallel": {"index": "p", "width": 2, "from": -5, "body": [loop(back({"index": "p"}))]}}),
                                              f"{A}/parallel/body/0/loop/body/0/let/value/else: `x @` names a binding of this loop body, so its index must be {{sub: [{{index: i}}, e]}} with e provably >= 1"),
    # datasets: V20, V21, V13, the framing (the first four the JSON schema refuses first in check.py)
    "compound without samples_per_file": (ds(layout="compound", access="stream"), "datasets/d: layout `compound` needs `samples_per_file` (V20)"),
    "whole with a chunk": (ds(chunk=4), "datasets/d/chunk: layout `whole` takes no `chunk` (V20)"),
    "a consumed array": (ds(pattern="d/x.bin", layout="array", slot=4), "datasets/d/access: an `array` is `indexed`: its slots are looked up by position (V21)"),
    "a negative column weight": (framing(-1, 2), "datasets/d/format/framing/columns: negative weight"),
    "an array with fields": (ds(layout="array", access="indexed", slot=4), "datasets/d/pattern: an `array` is one file: its pattern has no fields (V20)"),
    "chunked without k": (ds(layout="chunked", chunk=4), "datasets/d/pattern: a `chunked` dataset's pattern needs a `{k}` field (V20)"),
    "whole with k": (ds(pattern="d/{id}/{k}"), "datasets/d/pattern: `{k}` names a chunk: only a `chunked` dataset has one (V20)"),
    "no id": (ds(pattern="d/x{k}", layout="chunked", chunk=4), "datasets/d/pattern: the pattern needs an `{id}` field (V20)"),
    "consumed directories by mod": (ds(pattern="d/{id mod 4}/{id}"),
                                    "datasets/d/pattern: a consumed dataset's directories are `{id div D}` or none, never `mod`, so a subset of it is whole directories (V21)"),
    "weights short of one": (framing(0.5), "datasets/d/format/framing/columns: weights sum to 0.5, not 1: the sample's bytes must land somewhere once"),
    # V9: 4 columns' names of 179 bytes, in the footer's schema and in its one row group (RC4)
    "Parquet column names past the footer": (ds(layout="compound", access="stream", samples_per_file=16, format={"class": "parquet", "framing": {
        "unit": 16, "file_header": 4, "file_footer": 264, "file_footer_per_unit": 288, "columns": [{"weight": 1}],
        "writer": {"rows_per_group": 16, "columns": [["image" + "x" * 40, "binary"], ["label0" + "x" * 40, "int8"], ["c1" + "x" * 40, "int16"], ["label2" + "x" * 40, "int8"]]}}}),
        "datasets/d/format/framing/writer/columns: the Parquet footer takes 642 bytes or more, the column names in it 2 times, and the framing holds 544: shorter names (V9)"),
    "gpus declared": (extra("params", "gpus", {"default": 2}), "params/gpus: `gpus` is reserved and set by the runner (V2)"),
    "nested roots": (extra("datasets", "e", dict(BASE["datasets"]["d"], pattern="d/e/{id}", seed=3)),
                     "datasets/e: root `d/e/` and root `d/` of dataset `d` are nested (V13)"),
    "empirical lengths": (ds(size={"empirical": {"values": [1, 2], "weights": [1]}}), "datasets/d/size: empirical: values and weights differ in length"),
    "uniform64 size": (ds(size={"uniform64": {}}), "datasets/d/size: a size below 0: the distribution is unbounded below; give it a `min` of 0 or more (V25)"),
    "a mixture arm below 0": (ds(size={"mixture": [{"weight": 1, "dist": {"zipf": {"s": 1.1}}}, {"weight": 1, "dist": {"const": -3}}]}),
                              "datasets/d/size: a size below 0: it can be -3 (V25)"),
    # namespaces: V13, V14, V15, V17
    "a namespace inside a dataset": (extra("namespaces", "q", {"pattern": "d/q/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 9}),
                                     "namespaces/q: root `d/q/` lies inside dataset `d`'s root `d/` (V13)"),
    "input differs on one root": (extra("namespaces", "q", {"pattern": "o/q{k}", "fields": {"k": "int"}, "size": 8, "seed": 9, "input": True}),
                                  "namespaces/q: shares root `o/` with namespace `o` but `input` differs (V14)"),
    "protocol differs on one root": (extra("namespaces", "q", {"pattern": "o/q{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 9, "protocol": "s3"}),
                                     "namespaces/q: shares root `o/` with namespace `o` but `protocol` differs (V17)"),
    "same_run without input": (extra("namespaces", "q", {"pattern": "q/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 9, "same_run": True}),
                               "namespaces/q: `same_run` without `input`: only an input namespace has a writer to compare with (V15)"),
    # statements
    "a put to no channel": (body({"put": {"channel": "c", "seq": 0}}), f"{A}/put: channel `c` not declared"),
    "a take from no channel": (body({"take": {"channel": "c"}}), f"{A}/take: channel `c` not declared"),
    "a write to an input namespace": (body({"write": {"file": obj("inp"), "len": 4}}), f"{A}/write/file: write on input namespace `inp`: input namespaces are read-only (V14)"),
    "an open for writing of an input namespace": (body({"open": {"file": obj("inp"), "flags": ["WRONLY"]}}, {"close": {"file": obj("inp")}}),
                                                  f"{A}/open/flags: open for writing on input namespace `inp`: input namespaces are read-only (V14)"),
    "ftruncate of an s3 object": (body({"open": {"file": obj("s3o"), "flags": ["WRONLY"]}}, {"ftruncate": {"file": obj("s3o"), "len": 0}}, {"close": {"file": obj("s3o")}}),
                                  "actors/a/body/1/ftruncate/file: ftruncate on namespace `s3o`, declared `protocol: s3`: an object is written once, in order from 0, and has no ftruncate (V18)"),
    "until_eof of an object never written": (body({"let": {"name": "f", "value": obj("o")}}, {"read": {"file": {"ref": "f"}, "len": 4, "repeat": "until_eof"}}),
                                             "actors/a/body/1/read: until_eof on an as_written object needs the handle binding the creating writes used (same position)"),
    "a write to a container": (body({"write": {"file": {"file": {"of": PICK}}, "len": 4}}), f"{A}/write/file: write on dataset `d`: datasets are read-only (V12)"),
    "a write to a unit": (body({"write": {"file": {"unit": {"of": PICK, "index": 0}}, "len": 4}}), f"{A}/write/file: write on dataset `d`: datasets are read-only (V12)"),
    # expressions
    "an unknown param": (body({"compute": {"ns": {"param": "zz"}}}), f"{A}/compute/ns: unknown param `zz`"),
    "an index out of scope": (body({"compute": {"ns": {"index": "i"}}}), f"{A}/compute/ns: index `i` not in scope"),
    "elem of an unknown array": (body({"compute": {"ns": {"elem": {"array": "zz", "index": 0}}}}), f"{A}/compute/ns: unknown parameter array `zz`"),
    "len of an unknown array": (body({"compute": {"ns": {"len": "zz"}}}), f"{A}/compute/ns: unknown parameter array `zz`"),
    "count of an unknown dataset": (body({"compute": {"ns": {"count": "zz"}}}), f"{A}/compute/ns: unknown dataset `zz`"),
    "dirs of an array": (body({"compute": {"ns": {"dirs": "arr"}}}), f"{A}/compute/ns: `dirs` needs a dataset named by ids, not an `array`: got `arr`"),
    "dirs of an unknown dataset": (body({"compute": {"ns": {"dirs": "zz"}}}), f"{A}/compute/ns: `dirs` needs a dataset named by ids, not an `array`: got `zz`"),
    "at of an unknown binding": (body(loop({"let": {"name": "x", "value": {"at": {"ref": "y", "index": {"sub": [{"index": "i"}, 1]}}}}})),
                                 f"{A}/loop/body/0/let/value: `at` names unknown binding `y`"),
    "at outside a loop": (body({"let": {"name": "x", "value": {"at": {"ref": "x", "index": 0}}}}), f"{A}/let/value: `at` outside any loop"),
    # handles
    "a handle binding out of scope": (body({"stat": {"file": {"ref": "nope"}}}), f"{A}/stat/file: handle binding `nope` not in scope"),
    "a file of a null id": (body({"stat": {"file": {"file": {"dataset": "d", "id": None}}}}), f"{A}/stat/file: file handle needs either {{dataset, id}} or {{of}}"),
    "a file of an unknown dataset": (body({"stat": {"file": {"file": {"dataset": "zz", "id": 0}}}}), f"{A}/stat/file: unknown dataset `zz`"),
    "an inventory of an unknown dataset": (body({"stat": {"file": {"inventory": "zz"}}}), f"{A}/stat/file: unknown dataset `zz`"),
    "a dir of an array": (body({"readdir": {"dir": {"dir": {"dataset": "arr", "id": 0}}, "repeat": "until_end"}}),
                          f"{A}/readdir/dir: `dir` needs a dataset named by ids, not an `array`: got `arr`"),
    "an object of an unknown namespace": (body({"stat": {"file": obj("zz")}}), f"{A}/stat/file: unknown namespace `zz`"),
    "an object of other fields": (body({"stat": {"file": obj("o", j=0, a=1)}}), f'{A}/stat/file: object fields ["a", "j"] != namespace fields ["k"]'),
    "a consume of an unknown dataset": (body(loop({"stat": {"file": {"consume": "zz"}}})), f"{A}/loop/body/0/stat/file: unknown dataset `zz`"),
    "a consume of an indexed dataset": (body(loop({"stat": {"file": {"consume": "ix"}}})),
                                        f"{A}/loop/body/0/stat/file: `consume` from `ix`, which is `indexed`: its items are looked up by id (`file`, `pick`), never drawn from the shuffle (V21)"),
    "a pick of an unknown dataset": (body({"stat": {"file": {"pick": {"dataset": "zz"}}}}), f"{A}/stat/file: unknown dataset `zz`"),
    # V46: a cache's values are the plan's, so a `capacity` reads no clock (RC3)
    "a cache's capacity by the clock": (beside_timeline(caches=[{"name": "c", "capacity": {"mod": [{"clock": {}}, 7]}, "order": [{"cached": "stored"}]}]),
                                        f"{A}/timeline/caches/0/capacity: clock: inside a timeline, whose lanes have a planned clock (`now`) and measured groups (V46)"),
    "a cache's capacity by a clock's name": (beside_timeline({"let": {"name": "t0", "value": {"clock": {}}}}, caches=[{"name": "c", "capacity": {"mod": [{"ref": "t0"}, 7]}, "order": [{"cached": "stored"}]}]),
                                             "actors/a/body/1/timeline/caches/0/capacity: reads the clock (`t0`): a clock's value reaches only an `emit` (V46)"),
    # V30: what a planned run does not carry out around an actor's timeline (RC3)
    **{f"{what} beside a timeline": (beside_timeline(node), f"{A}/{kind}: a {what} in an actor that has a timeline: around its timeline a planned run only issues the actor's ops "
                                                     "and computes, one at a time (V30)")
       for what, kind, node in [
           ("`barrier`", "barrier", {"barrier": {"scope": "global"}}),
           ("`hook`", "hook", {"hook": {"name": "sync", "scope": "run"}}),
           ("`emit`", "emit", {"emit": {"name": "e", "value": 1, "reduce": "max"}}),
           ("`channel`", "channel", {"channel": {"name": "c", "capacity": 2}}),
           ("`take`", "take", {"take": {"channel": "c"}}),
           ("`loader`", "loader", {"loader": {"name": "l", "index": "b", "workers": 1, "prefetch": 1, "batches": 1, "body": []}}),
           ("measured group", "group", {"group": {"name": "g", "measure": "m", "body": [{"compute": {"ns": 1}}]}})]},
    "a barrier after a timeline, in a loop": (body({"timeline": {"name": "tl", "body": []}}, loop({"barrier": {"scope": "global"}})),
                                              "actors/a/body/1/loop/body/0/barrier: a `barrier` in an actor that has a timeline: around its timeline a planned run only issues the actor's ops "
                                              "and computes, one at a time (V30)"),
    # V24: a directory's position is shared as a file's is (RC3)
    "a readdir of an inherited directory": (body({"let": {"name": "dd", "value": {"dir": {"dataset": "d", "id": 0}}}}, {"open": {"file": {"ref": "dd"}, "flags": ["RDONLY", "DIRECTORY"]}},
                                                 {"parallel": {"index": "w", "width": 2, "body": [{"readdir": {"dir": {"ref": "dd"}, "repeat": "until_end"}}]}}),
                                            "actors/a/body/2/parallel/body/0/readdir/dir: readdir of a handle this `parallel`, `loader`, or `timeline` body did not open: its sub-actors or lanes share the "
                                            "descriptor and its position, so which of them listed the entries would depend on timing; open the directory in the body (V24)"),
    "DIRECT under mmap": (lambda doc: (body({"open": {"file": obj("o"), "flags": ["WRONLY", "CREAT", "DIRECT"]}})(doc), doc.__setitem__("posix", "mmap")),
                          f"{A}/open/flags: open with DIRECT under `mmap`: its reads are page faults on a mapping, through the page cache"),
    "until_eof of an object of an unknown namespace": (body({"let": {"name": "f", "value": obj("zz")}}, {"read": {"file": {"ref": "f"}, "len": 4, "repeat": "until_eof"}}),
                                                       f"{A}/let/value: unknown namespace `zz`"),
    # the refusal of a statement an `answered` body may not hold, and no word that it answers nothing (RC3)
    "a measured group in an answered": (body({"timeline": {"name": "tl", "order": "run", "workers": [{"name": "w", "lanes": 1, "staging": 0}], "body": [{"group": {"name": "g", "measure": "g", "body": [
        {"answered": {"index": "q", "count": 2, "workers": "w", "bind": "got", "body": [
            {"group": {"name": "h", "measure": "h", "body": [{"stat": {"file": obj("o"), "expect": ["ENOENT"]}}]}}]}}]}}]}}),
                                        f"{A}/timeline/body/0/group/body/0/answered/body/0: a `group` in an `answered` body, which only issues its ops on a worker lane (V39)"),
    # RC4: a count no walk could hold, and a pattern's field wider than a file name
    "an array of too many": (body({"array": {"name": "xs", "index": "j", "count": 16777217, "value": 1}}),
                             f"{A}/array/count: array `xs`: count 16777217, past the 16777216 an array may have"),
    "a key range of too many": (body(timeline(TOUCH_MANY, caches=[{"name": "c"}])),
                                f"{A}/timeline/body/0/touch/keys/count: touch: count 16777217, past the 16777216 a key range may have"),
    "a cache and a resource of too many": (body(timeline(caches=[{"name": "c", "count": 1048577}], resources=[{"name": "r", "capacity": 1, "count": 1048577}])),
                                           f"{A}/timeline/caches/0/count: cache `c`: count 1048577, past the 1048576 a timeline may have"),
    "a timeline of too many lanes": (body(timeline({"parallel": {"index": "w", "width": 1048577, "body": []}})),
                                     f"{A}/timeline/body/0/parallel/width: parallel `w`: width 1048577, past the 1048576 lanes a timeline may start at once"),
    "a field wider than a name": (lambda d: d["namespaces"]["o"].update(pattern="o/{k:0256}"),
                                  "namespaces/o/pattern: pattern `o/{k:0256}`: width 256 in `{k:0256}`, past the 255 bytes of a file name"),
    # V38 (contract 0.33): one namespace, a name bound by one statement in the document
    "a let shadowing an outer let": (body({"let": {"name": "x", "value": 1}}, loop({"let": {"name": "x", "value": 2}})),
                                     "actors/a/body/1/loop/body/0/let/name: `x` is bound already, at actors/a/body/0/let: a name is bound once in a document (V38)"),
    "two sibling loops of one index": (body(loop({"compute": {"ns": 1}}), loop({"compute": {"ns": 2}})),
                                       "actors/a/body/1/loop/index: `i` is bound already, at actors/a/body/0/loop: a name is bound once in a document (V38)"),
    "a let named as a loop's index": (body(loop({"let": {"name": "i", "value": 1}})),
                                      "actors/a/body/0/loop/body/0/let/name: `i` is bound already, at actors/a/body/0/loop: a name is bound once in a document (V38)"),
    "an array's index named as a let": (body({"let": {"name": "j", "value": 1}}, {"array": {"name": "xs", "count": 2, "index": "j", "value": {"index": "j"}}}),
                                        "actors/a/body/1/array/index: `j` is bound already, at actors/a/body/0/let: a name is bound once in a document (V38)"),
    "one name in two actors": (lambda doc: (body({"let": {"name": "x", "value": 1}})(doc),
                                            doc["actors"].__setitem__("b", {"body": [{"let": {"name": "x", "value": 2}}]})),
                               "actors/b/body/0/let/name: `x` is bound already, at actors/a/body/0/let: a name is bound once in a document (V38)"),
}


def _runner_errors(path: pathlib.Path) -> list[str]:
    r = subprocess.run([str(RUNNER), "check", str(path)], capture_output=True, text=True)
    assert r.returncode == 1, r.stdout + r.stderr
    return [ln.strip() for ln in r.stdout.splitlines() if ln.startswith("    t: ")]


@pytest.mark.parametrize("name", sorted(CASES))
def test_both_checkers_refuse_at_one_path_in_one_wording(name, tmp_path):
    edit, want = CASES[name]
    doc = copy.deepcopy(BASE)
    edit(doc)
    errors = check.Check(copy.deepcopy(doc), "t").run()
    assert f"t: {want}" in errors, errors
    if RUNNER.exists():
        f = tmp_path / "t.ast.json"
        f.write_text(json.dumps(doc))
        assert _runner_errors(f) == errors


@pytest.mark.parametrize("edit", [
    body({"channel": {"name": "c", "capacity": 2}},
         {"cond": {"if": {"eq": [1, 1]}, "then": [{"put": {"channel": "c", "seq": 0}}, {"take": {"channel": "c"}}]}}),
    body({"read": {"file": PICK, "len": 4, "repeat": {"param": "n"}}}),
    body(loop({"let": {"name": "x", "value": {"at": {"ref": "x", "index": {"sub": [{"index": "i"}, {"draw": {"empirical": {"values": [1, 2], "weights": [1, 1]}}}]}}}}})),
    ds(size={"mixture": [{"weight": 1, "dist": {"zipf": {"s": 1.1}}}, {"weight": 1, "dist": {"const": 3}}]}),
    body({"cond": {"if": {"eq": [1, 1]}, "then": [timeline(COMPUTE)], "else": [timeline(COMPUTE, name="tm")]}}),
    body(timeline(cond(NOW, DEMAND, COMPUTE), order="plan")),
    lambda d: (d.update(ast="0.37"), body(timeline(cond(NOW, {"compute": {"ns": 0, "recompute": 5}}), cond({"eq": [1, 1]}, DEMAND, COMPUTE)))(d)),
    body({"parallel": {"index": "p", "width": 2, "from": 5, "body": [loop(back({"index": "p"}))]}}),
], ids=["channels in a cond arm", "a read repeat of an expression", "at of a draw of at least 1", "a mixture with an arm of no known least",
        "a timeline in each arm of a cond", "a demand under now in a timeline of the plan's order", "a recompute under now", "at by a parallel's index from 5"])
def test_both_checkers_accept(edit, tmp_path):
    doc = copy.deepcopy(BASE)
    edit(doc)
    assert check.Check(copy.deepcopy(doc), "t").run() == []
    if RUNNER.exists():
        f = tmp_path / "t.ast.json"
        f.write_text(json.dumps(doc))
        r = subprocess.run([str(RUNNER), "check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0 and "ok   t.ast.json" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("edit,at", [
    (lambda d: d["namespaces"]["o"].update(seed=1.0), "namespaces/o/seed"),
    (body({"open": {"file": obj("o"), "flags": ["WRONLY", "CREAT"], "mode": 420.0}}), f"{A}/open/mode"),
], ids=["a seed", "a mode"])
def test_an_integer_written_as_a_float_is_refused(edit, at, tmp_path, capsys):
    """RC3: `1.0` where the contract has an integer is refused by the runner's parser, and passed
    check.py, whose JSON schema library takes it for one."""
    doc = copy.deepcopy(BASE)
    edit(doc)
    f = tmp_path / "t.ast.json"
    f.write_text(json.dumps(doc))
    assert check.main([str(f)]) == 1
    assert f"t.ast.json: {at}: " in capsys.readouterr().out
    if RUNNER.exists():
        r = subprocess.run([str(RUNNER), "check", str(f)], capture_output=True, text=True)
        assert r.returncode == 1 and "invalid type: floating point" in r.stdout + r.stderr, r.stdout + r.stderr


def test_a_kind_no_schema_has_is_named_by_check():
    """An expression of a kind the schema does not define (the schema refuses it before `Check`
    in check.py, and the runner's parser before its rules) is named, never a crash."""
    doc = copy.deepcopy(BASE)
    body({"compute": {"ns": {"bogus": 1}}})(doc)
    assert check.Check(doc, "t").run() == [f"t: {A}/compute/ns: unhandled expression kind `bogus`"]


def test_the_schemas_default_of_an_actors_count_is_the_runners(tmp_path):
    """RC4: one instance a replica (V2, contract 0.32); the schema's default had stayed `gpus`,
    which is another number where `tp` or `pp` is not 1."""
    assert check.SCHEMA["$defs"]["actor"]["properties"]["count"]["default"] == {"param": "replicas"}
    if RUNNER.exists():
        doc = copy.deepcopy(BASE)
        doc["params"]["tp"] = {"default": 1, "cli": False}
        f, tp = tmp_path / "t.ast.json", tmp_path / "tp.json"
        f.write_text(json.dumps(doc))
        tp.write_text(json.dumps({"params_version": 2, "abstract": doc["name"], "params": {"tp": {"default": 4}}}))
        r = subprocess.run([str(RUNNER), "dry-run", str(f), "--params-file", str(tp), "--replicas", "3"], capture_output=True, text=True)
        assert r.returncode == 0 and "actor a: 3 instance(s)" in r.stdout and "gpus 12" in r.stdout, r.stdout + r.stderr


def test_a_document_is_checked_once(monkeypatch):
    """RC4: `aeiou-build` checked each abstract as it was built, again for the op counts it prints,
    and again for each case it locked; and each use of an element of a parameter array read the
    whole array for its elements' kind. The same document is judged once a process, a changed one
    (an integer made the float of its value among them) anew, and a refusal is never kept."""
    from aeiou import validate as v
    _, check = v._load()
    n, runs, kinds = 60, [], []
    ast = {"ast": "0.36", "name": "once", "doc": "t", "params": {"a": {"default": [7] * n}}, "datasets": {"d": BASE["datasets"]["d"]},
           "actors": {"app": {"body": [{"let": {"name": f"x{i}", "value": {"add": [1, {"elem": {"array": "a", "index": 0}}]}}}
                                       for i in range(20)] + [{"stat": {"file": PICK}}, {"compute": {"ns": 5}}]}}}
    run, pkind = check.Check.run, check.Check.pkind
    monkeypatch.setattr(check.Check, "run", lambda self: runs.append(1) or run(self))
    monkeypatch.setattr(check.Check, "pkind", staticmethod(lambda x: kinds.append(1) or pkind(x)))
    v.validate(ast)
    assert len(kinds) < 3 * n
    v.validate(json.loads(json.dumps(ast)), "once.ast.json")
    assert v.op_counts(ast) == {"stat": 1}
    assert len(runs) == 1
    ast["actors"]["app"]["body"][-1]["compute"]["ns"] = 5.0
    v.validate(ast)
    assert len(runs) == 2
    ast["actors"]["app"]["body"][-2]["stat"]["file"]["pick"]["dataset"] = "none"
    for name in ("one", "two"):
        with pytest.raises(v.BuildError, match=f"{name}: actors/app"):
            v.validate(ast, name)
    assert len(runs) == 4
