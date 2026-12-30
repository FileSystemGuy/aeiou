"""Rule V27 over the whole schema (RC4 review): every place the schema has an expression is judged
for the kind the runner reads there, found by a walk of the schema and not from a list, so a place
added to it is judged by both checkers or named below as one that takes any kind.
"""

import copy
import json
import subprocess

from test_checkers import RUNNER, check

DEFS = check.SCHEMA["$defs"]
EXPR = {"expr", "distref", "exprlike"}

# places that take a value of any kind: what reads the value judges it
ANY = {"node/let/value", "node/array/value", "node/publish/values/*", "expr/cond/then", "expr/cond/else", "expr/prev/init", "expr/draw", "dist/const"}


def _target(schema):
    return schema.get("$ref", "").rsplit("/", 1)[-1]


def positions(schema, at, seen, out):
    """The places of `schema`, each by its path from the definition that holds it; a list of
    arguments (`args2`, `argsN`) is its operator's."""
    r = _target(schema)
    if r in EXPR and at not in EXPR:        # `expr` is itself one of `distref`'s alternatives
        out.add(at)
    if r in ("args2", "argsN"):
        out.add(f"{at}/*")
    elif r:
        if r not in seen:
            seen.add(r)
            positions(DEFS[r], r, seen, out)
        return
    for k, v in schema.get("properties", {}).items():
        positions(v, f"{at}/{k}", seen, out)
    for k in ("items", "additionalProperties"):
        if isinstance(schema.get(k), dict):
            positions(schema[k], f"{at}/*", seen, out)
    for v in schema.get("anyOf", []) + schema.get("oneOf", []):
        positions(v, at, seen, out)


def fits(schema, x):
    while "$ref" in schema:
        schema = DEFS[_target(schema)]
    alts = schema.get("anyOf", []) + schema.get("oneOf", [])
    if alts:
        return any(fits(v, x) for v in alts)
    t = schema.get("type")
    if t == "object":
        return isinstance(x, dict) and (schema.get("additionalProperties") is not False or set(x) <= set(schema["properties"]))
    if t == "array":
        return isinstance(x, list)
    return x in schema["enum"] if "enum" in schema else not isinstance(x, (dict, list))


def places(schema, x, at, path, out):
    """Where the document `x` has an expression: `(position, path)` of each."""
    r = _target(schema)
    if r in EXPR and at not in EXPR:
        out.append((at, path))
    if r:
        return places(DEFS[r], x, at if r in ("args2", "argsN") else r, path, out)
    for k, v in x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else ():
        sub = schema.get("properties", {}).get(k) if isinstance(x, dict) else schema.get("items")
        if sub is not None:
            places(sub, v, f"{at}/{k}" if isinstance(x, dict) else f"{at}/*", path + [k], out)
        elif isinstance(x, dict) and isinstance(schema.get("additionalProperties"), dict):
            places(schema["additionalProperties"], v, f"{at}/*", path + [k], out)
    for v in schema.get("anyOf", []) + schema.get("oneOf", []):
        if fits(v, x):
            places(v, x, at, path, out)


def obj(a=0):
    return {"object": {"namespace": "o", "fields": {"a": a}}}


def loop(index, *body, **kw):
    return {"loop": {"index": index, "to": 3, **kw, "body": list(body)}}


def let(name, value):
    return {"let": {"name": name, "value": value}}


def i(name):
    return {"index": name}


COUNTED = {k: 1 for k in ("file_header", "file_header_per_sample", "file_header_per_unit", "file_footer", "file_footer_per_sample",
                          "file_footer_per_unit", "file_align", "unit_header", "unit_header_per_sample", "unit_footer", "unit_footer_per_sample", "unit_align")}
FRAMING = {**COUNTED, "unit": 2, "columns": [{"weight": 1, **{k: 1 for k in ("header", "fixed", "row_header", "row_footer", "row_align", "align")}}]}
DOC = {
    "ast": "0.43", "name": "k",
    "params": {"p": {"default": 2}},
    "datasets": {
        "d": {"pattern": "d/{id}", "layout": "compound", "access": "map", "count": 64, "samples_per_file": 4, "seed": 1,
              "size": {"uniform": {"lo": 1, "hi": 9}}, "format": {"class": "x", "framing": FRAMING}, "inventory": {"name": "d.txt", "entry": 9}},
        "ch": {"pattern": "c/{id}/{k}", "layout": "chunked", "access": "map", "count": 4, "chunk": 4, "seed": 2, "size": {"normal": {"mean": 9, "sd": 1, "min": 1, "max": 20}}},
        "arr": {"pattern": "a/v.bin", "layout": "array", "access": "indexed", "count": 4, "slot": 64, "seed": 3, "size": {"lognormal": {"median": 9, "sigma": 1, "min": 1, "max": 20}}}},
    "namespaces": {
        "o": {"pattern": "o/{a}", "fields": {"a": "int"}, "size": 64, "seed": 4},
        "w": {"pattern": "w/{a}", "fields": {"a": "int"}, "size": "as_written", "seed": 5, "content": {"word": {"word": {}}}}},
    "actors": {
        "plain": {"count": 1, "body": [
            let("s", {"cat": [{"fresh": 8}, {"prefix": [{"shared": {"id": 1, "n": 8}}, 4]}]}),
            {"array": {"name": "xs", "index": "x", "count": 3, "value": i("x")}},
            {"channel": {"name": "c", "capacity": 2}}, {"put": {"channel": "c", "seq": 0}}, {"take": {"channel": "c"}},
            {"loader": {"name": "l", "index": "b", "workers": 1, "prefetch": 1, "batches": 1, "body": []}},
            {"parallel": {"index": "w", "from": 0, "step": 1, "width": 2, "body": []}},
            {"emit": {"name": "e", "value": 1, "reduce": "max"}},
            {"open": {"file": obj(), "flags": ["RDWR", "CREAT"]}},
            {"read": {"file": obj(), "offset": 0, "len": 4, "repeat": 2}}, {"write": {"file": obj(), "offset": 0, "len": 4, "repeat": 2}},
            {"lseek": {"file": obj(), "offset": 0, "whence": "SET"}}, {"fadvise": {"file": obj(), "offset": 0, "len": 0, "advice": "NORMAL"}},
            {"fallocate": {"file": obj(), "offset": 0, "len": 4}}, {"ftruncate": {"file": obj(), "len": 4}}, {"truncate": {"file": obj(), "len": 4}},
            {"phase": {"name": "p", "body": []}},
            loop("r", let("back", {"cond": {"if": {"le": [i("r"), 0]}, "then": 1, "else": {"at": {"ref": "back", "index": {"sub": [i("r"), 1]}}}}}),
                 let("last", {"prev": {"ref": "back", "init": 0}}), **{"from": 0, "step": 1}),
            {"cond": {"if": {"and": [{"eq": [1, 1]}, {"or": [{"not": {"ne": [1, 2]}}, {"lt": [1, 2]}]}]}, "then": []}},
            {"cond": {"if": {"or": [{"gt": [1, 2]}, {"ge": [1, 2]}]}, "then": []}},
            let("n", {"add": [1, {"mul": [2, {"neg": {"div": [4, {"mod": [5, {"ceil_div": [6, {"min": [1, {"max": [2, 3]}]}]}]}]}}]}]}),
            {"stat": {"file": obj({"draw": {"mixture": [{"weight": 1, "dist": {"const": 3}}]}})}},
            let("t", {"table": {"at": 1, "from": [0, 2], "values": [3, 4], "else": 5}}), let("u", {"table": {"at": 1, "keys": [0, 2], "values": [3, 4], "else": 5}}),
            let("q", {"permute": {"gen": "ior_lfsr", "n": 8, "seed": 1, "at": 0}}), let("z", {"seq_len": {"ref": "s"}}),
            let("y", {"elem": {"array": "xs", "index": 1}}), let("v", {"draw": {"const": 2}}),
            {"stat": {"file": obj({"chunk_key": {"seq": {"ref": "s"}, "chunk": 0, "per": 4}})}},
            {"stat": {"file": {"file": {"dataset": "ch", "id": 1, "chunk": 0}}}}, {"stat": {"file": {"dir": {"dataset": "d", "id": 0}}}},
            let("f", {"pick": {"dataset": "d", "dist": {"zipf": {"s": 1.1}}}}),
            let("g", {"unit": {"of": {"ref": "f"}, "index": 0}}), let("h", {"column": {"of": {"ref": "g"}, "index": 0}})]},
        "lanes": {"body": [{"timeline": {
            "name": "tl", "order": "run", "window": {"history": 0, "warmup": 0, "measured": 9},
            "caches": [{"name": "a", "count": 2, "capacity": 8, "unit": "bytes", "order": [{"cached": "stored"}], "evict": {"every": 5, "when": {"gt": [{"used": "a"}, 4]}, "count": 1},
                        "on_evict": {"lanes": 1, "body": []}}, {"name": "b"}],
            "resources": [{"name": "r", "count": 2, "capacity": 4}], "workers": [{"name": "k", "lanes": 1, "staging": 1}],
            "body": [
                {"group": {"name": "g", "measure": "g", "key": 1, "close": {"eq": [1, 1]}, "body": [{"compute": {"ns": 1, "recompute": 0}}]}},
                {"holds": {"cache": "a", "index": 1, "keys": {"index": "k0", "from": 0, "count": 2, "key": i("k0")}, "bind": "h0"}},
                {"touch": {"cache": "a", "index": 1, "keys": {"index": "k1", "count": 2, "key": i("k1")}}},
                {"store": {"cache": "a", "index": 1, "size": 1, "keys": {"index": "k2", "count": 2, "key": i("k2")}}},
                let("fill", {"used": {"cache": "a", "index": 1}}), let("many", {"entries": {"cache": "a", "index": 1}}),
                let("lead", {"run": {"array": "h0", "from": 0}}), let("low", {"below": {"array": "h0", "bound": 2}}),
                {"acquire": {"resource": "r", "index": 1, "n": 1, "hold": "held"}}, {"release": {"hold": "held"}},
                {"publish": {"timeline": "tl", "group": 1, "values": {"v": 3}}}, let("got", {"published": {"timeline": "tl", "group": 1}}),
                let("was", {"entry": {"timeline": "tl", "group": 1, "index": 0, "key": "v"}}),
                {"count": {"name": "n", "n": 1}}, {"demand": {"values": {"d": 1}}},
                {"group": {"name": "ask", "measure": "ask", "body": [{"answered": {"index": "j", "from": 0, "count": 2, "workers": "k", "bind": "ans", "body": [
                    {"answer": {"op": {"stat": {"file": obj(i("j")), "expect": ["ENOENT"]}}, "match": {"errno": ["ENOENT"]}, "plan": {"eq": [1, 1]}, "then": [], "else": []}}]}}]}}]}}]}}}


def wrong(doc, path, value):
    d = copy.deepcopy(doc)
    at = d
    for k in path[:-1]:
        at = at[k]
    at[path[-1]] = value
    return d


def test_every_place_the_schema_has_an_expression_is_judged(tmp_path):
    """Each place holds, in `DOC`, a value both checkers take, and a string or a float in its
    stead is refused by both, in the same words, where the walk would refuse it."""
    want, held = set(), []
    positions(check.SCHEMA, "", set(), want)
    places(check.SCHEMA, DOC, "", [], held)
    assert len(want) > 150 and want == {at for at, _ in held}
    assert check.Check(copy.deepcopy(DOC), "k").run() == []
    docs, unjudged = {}, set()
    for n, (at, path) in enumerate(held):
        said = []
        for m, value in enumerate(("zz", 1.5)):
            name = f"k{n}_{m}"
            docs[name] = dict(wrong(DOC, path, value), name=name)
            errors = check.Check(copy.deepcopy(docs[name]), name).run()
            said += errors
            (tmp_path / f"{name}.ast.json").write_text(json.dumps(docs[name]))
            docs[name] = errors
        if not said:
            unjudged.add(at)
    assert unjudged == ANY
    if RUNNER.exists():
        r = subprocess.run([str(RUNNER), "check", *map(str, sorted(tmp_path.glob("*.json")))], capture_output=True, text=True)
        got = {name: [] for name in docs}
        for line in r.stdout.splitlines():
            name, colon, _ = line.strip().partition(": ")
            if colon and name in got:
                got[name].append(line.strip())
        assert got == docs
