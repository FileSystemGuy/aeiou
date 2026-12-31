"""Validate abstract ASTs against schema/abstract-ast.schema.json and the semantic rules of
schema/README.md, print each AST's canonical hash and op-kind counts.

Usage: builder/.venv/bin/python schema/check.py [file.ast.json ...]   (default: workloads/**/*.ast.json)

The reference checker: the Rust validator (`aeiou check`) must refuse what this refuses, at the
same path with the same message, and CI diffs the two over the committed ASTs. It needs only jsonschema.
"""
import copy
import hashlib
import re
import json
import math
import pathlib
import sys
from collections import Counter

import jsonschema

HERE = pathlib.Path(__file__).resolve().parent
SCHEMA = json.loads((HERE / "abstract-ast.schema.json").read_text(encoding="utf-8"))

# The contract versions read (brief item 80; ARCHITECTURE.md 7.5): every one from the floor to
# the latest, as the schema lists them. A document carries the lowest that holds what it uses,
# so an addition changes the hash, the lock, and the workload id of no abstract without it.
VERSIONS = list(SCHEMA["properties"]["ast"]["enum"])
FLOOR = VERSIONS[0]

# What each version past the floor added: (version, what, a test of a document that uses it).
# An addition to the contract is a row here and in the runner's validate.rs, with the version
# in the schema's list; a change that is not an addition (a removal, another meaning) raises
# the floor to its version and empties the table, and every abstract is regenerated.
# Emptied when the floor rose to 0.29 (2026-11-23, brief item 82 stage 2), and again at 0.32.

# The names of the run's scale (contract 0.32, brief item 85), read by `{param: NAME}` whether
# declared or not: `replicas` and `gpus` the runner's, `tp` and `pp` 1 when undeclared.
RESERVED = ("replicas", "tp", "pp", "gpus", "hosts", "host_ranks")
# set by the runner, never declared (V2): the replicas, the GPUs, and since contract 0.41 the hosts
# (`--ranks`) and the instances on host 0 (`host_ranks`, `ceil(replicas / hosts)`)
RUNNER_SET = ("replicas", "gpus", "hosts", "host_ranks")


# Emptied when the floor rose to 0.32 (2026-12-01, brief item 85: the run's scale reserved, not
# an addition); its rows 0.30 and 0.31 below it. Emptied when the floor rose to 0.36 (2026-12-03,
# brief item 83 (i)'s stage 2: `span` retired for a measured `group`, not an addition); its rows
# 0.34 and 0.35 below it.
SINCE: list = [
    ("0.37", "a `compute`'s `recompute`", lambda ast: _any_node(ast, lambda k, a: k == "compute" and "recompute" in a)),
    ("0.37", "a `demand_now`", lambda ast: _uses(ast, "demand_now")),
    ("0.37", "a timeline's `window`", lambda ast: _any_node(ast, lambda k, a: k == "timeline" and "window" in a)),
    ("0.37", "a store of `present: touch` in a measured group", lambda ast: _any_node(ast, lambda k, a: k == "group" and "measure" in a and _any_node(
        {"actors": {"x": {"body": a["body"]}}}, lambda k2, a2: k2 == "store" and a2.get("present") == "touch"))),
    ("0.38", "a `state` namespace", lambda ast: any(n.get("state") for n in ast.get("namespaces", {}).values())),
    ("0.39", "a measured group's `key` or `close`", lambda ast: _any_node(ast, lambda k, a: k == "group" and ("key" in a or "close" in a))),
    ("0.39", "a `count`", lambda ast: _any_node(ast, lambda k, a: k == "count")),
    ("0.40", "a document's `sites`", lambda ast: "sites" in ast),
    ("0.41", "a `hook`", lambda ast: _any_node(ast, lambda k, a: k == "hook")),
    ("0.41", "an `emit`", lambda ast: _any_node(ast, lambda k, a: k == "emit")),
    ("0.41", "a `clock`", lambda ast: _uses(ast, "clock")),
    # a content's `word` is the next row's, and refused anywhere else (V48)
    ("0.41", "a `word`", lambda ast: _has_key(ast.get("actors", {}), "word", names=True)),
    ("0.41", "a namespace's `content`", lambda ast: any("content" in n for n in ast.get("namespaces", {}).values())),
    ("0.41", "`hosts` or `host_ranks`", lambda ast: any(
        _reads_param(ast.get(m, {}), ("hosts", "host_ranks"), names=True) for m in MAPS)),
    ("0.42", "an `access`", lambda ast: _any_node(ast, lambda k, a: k == "access")),
    ("0.42", "a `permute`", lambda ast: _uses(ast, "permute")),
    ("0.42", "a content's `field`", lambda ast: any(reads_field(n.get("content", {}).get("word"))
                                                    for n in ast.get("namespaces", {}).values())),
    ("0.43", "a `name_matches`", lambda ast: _uses(ast, "name_matches")),
    ("0.43", "a `table`", lambda ast: _uses(ast, "table")),
]


def name_map(key: str, v) -> bool:
    """Whether `v`, the value of the key `key`, is keyed by names a person chose, never by an
    expression's kind: an object handle's or a namespace's `fields`, a `publish`'s or `demand`'s
    `values`. A search for a kind skips such a map's keys (RC2: a field named `clock` was taken
    for the run's), as it does the names of the document's own maps (`params`, `datasets`,
    `namespaces`, `actors`), which its caller says."""
    return key in ("fields", "values") and isinstance(v, dict)


def _reads_param(v, params, names=False) -> bool:
    """Whether `v` anywhere reads one of the parameters `params` (`{param: NAME}`); `names` when
    `v` itself is keyed by names (`name_map`)."""
    if isinstance(v, list):
        return any(_reads_param(x, params) for x in v)
    if isinstance(v, dict):
        if not names and len(v) == 1 and v.get("param") in params:
            return True
        return any(_reads_param(x, params, not names and name_map(k, x)) for k, x in v.items())
    return False


def unbound_draws(ast: dict) -> list:
    """Each draw, `pick`, and `fresh` in an actor's body outside the value of a `let` or an
    `array`, by its document path and kind, sorted by path (rule V45, contract 0.40): under
    `sites: "binding"` a binding's name is a draw's site. As the runner's `sites::annotate`."""
    out = []

    def walk(x, path, names=False):
        if isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, path + [str(i)])
        elif isinstance(x, dict):
            if not names and len(x) == 1:
                k, v = next(iter(x.items()))
                if k in ("let", "array") and isinstance(v, dict) and "name" in v:
                    return          # a binding's value: its name is the site
                if k in ("draw", "pick", "fresh"):
                    out.append(("/".join(path), k))
            for k, v in x.items():
                # an object handle's fields and a publish's or demand's values are names
                walk(v, path + [k], names=not names and k in ("fields", "values") and isinstance(v, dict))
    for name, actor in sorted(ast.get("actors", {}).items()):
        if isinstance(actor, dict):
            walk(actor.get("body", []), ["actors", name, "body"])
    return sorted(out)


def _has_key(v, key: str, names=False) -> bool:
    """Whether an object anywhere in `v` has the key `key` alone: an expression of that kind;
    `names` when `v` itself is keyed by names (`name_map`). As the runner's `clock::has_key`."""
    if isinstance(v, list):
        return any(_has_key(x, key) for x in v)
    if isinstance(v, dict):
        return (not names and len(v) == 1 and key in v) or any(_has_key(x, key, not names and name_map(k, x)) for k, x in v.items())
    return False


# the document's maps, each keyed by names, which hold every expression in it
MAPS = ("params", "datasets", "namespaces", "actors")


def _uses(ast: dict, key: str) -> bool:
    """Whether an expression of kind `key` stands anywhere in the document (RC2: a `permute` in a
    namespace's `size` was not seen, and the document carried a version without it)."""
    return any(_has_key(ast.get(m, {}), key, names=True) for m in MAPS)


def _any_node(ast: dict, test) -> bool:
    """Whether `test` holds of a statement anywhere in the document, the bodies of a timeline's
    caches' `on_evict` included. As the runner's `ast::any_node`."""
    def walk(nodes):
        for node in nodes:
            kind, a = next(iter(node.items()))
            if test(kind, a):
                return True
            if kind == "timeline" and any(walk(c["on_evict"]["body"]) for c in a.get("caches", []) if "on_evict" in c):
                return True
            if kind in ("loop", "parallel", "loader", "phase", "group", "timeline", "submit", "answered", "span") and walk(a["body"]):
                return True
            if kind == "cond" and (walk(a["then"]) or walk(a.get("else", []))):
                return True
            if kind == "answer" and (walk([a["op"]]) or walk(a.get("then", [])) or walk(a.get("else", []))):
                return True
        return False
    return any(walk(a["body"]) for a in ast.get("actors", {}).values())


def version_key(v: str):
    """A version in order: `0.9` before `0.23`."""
    return tuple(int(x) for x in v.split("."))


def lowest(ast: dict):
    """The lowest contract version that holds what the document uses, and the thing in it that
    needs that version (None at the floor)."""
    need, why = FLOOR, None
    for version, what, used in SINCE:
        if version_key(version) > version_key(need) and used(ast):
            need, why = version, what
    return need, why


def version_error(ast: dict):
    """Why the document's version is not the one it carries by that rule, or None."""
    v = ast.get("ast")
    need, why = lowest(ast)
    if v not in VERSIONS or v == need:
        return None                     # a version outside the list is the schema's refusal
    if version_key(v) < version_key(need):
        return f"version `{v}`, but the document holds {why}, which contract `{need}` added: it carries `{need}`"
    return (f"version `{v}`, but the document holds nothing past contract `{need}`: an abstract carries the lowest "
            f"version that holds what it uses, `{need}`")

CONTROL = {"let", "loop", "parallel", "channel", "put", "take", "loader", "barrier",
           "compute", "cond", "phase", "group", "trace", "timeline", "publish", "demand", "count", "array", "hook", "emit",
           "acquire", "release", "holds", "set", "touch", "store", "submit", "answered", "answer", "keep", "span"}
# V30: what a timeline's lanes may not hold: they are planned, never waiting on one another
NOT_IN_TIMELINE = {"loader", "channel", "put", "take", "barrier", "trace"}
# V46, V47 (contract 0.41): neither a callout nor a reading of the run's clock stands among a
# timeline's lanes, whose ops a run issues at their planned times
NOT_IN_TIMELINE_041 = {"emit": ("an", "V46"), "hook": ("a", "V47")}
# V30: what an actor that has a timeline may not hold around it, which a planned run does not carry
# out: anything that waits on another actor or a worker, reads the run's clock, or is measured
NOT_AROUND_TIMELINE = {"loader", "channel", "put", "take", "barrier", "trace", "hook", "emit", "span"}
HOOKS = ("drop_caches", "sync")
# V46: what a clock's value is combined by, and V48: what a content's word is made of
CLOCK_OPS = ("add", "sub", "neg")
CONTENT_OPS = ("add", "sub", "mul", "div", "mod", "ceil_div", "min", "max", "neg")
INDEX_BINDERS = {"loop", "parallel", "loader"}
FALLOC_SIZED = ("COLLAPSE_RANGE", "INSERT_RANGE", "WRITE_ZEROES")   # take no KEEP_SIZE (V29)


def falloc_refused(mode):
    """Why a `fallocate` mode is not one the kernel takes (`vfs_fallocate`), or None: at most one
    operation besides KEEP_SIZE, PUNCH_HOLE only with it, and none with the ones that size the
    file themselves (V29, contract 0.14)."""
    ops = [f for f in mode if f != "KEEP_SIZE"]
    keep = "KEEP_SIZE" in mode
    if len(ops) > 1:
        return f"{ops[0]} and {ops[1]} together: a mode is at most one operation"
    if ops == ["PUNCH_HOLE"] and not keep:
        return "PUNCH_HOLE without KEEP_SIZE: a hole is punched only with KEEP_SIZE"
    if ops and ops[0] in FALLOC_SIZED and keep:
        return f"{ops[0]} with KEEP_SIZE: it takes no other flag"
    return None


MUTATING_OPS = {"write", "truncate", "ftruncate", "fallocate", "unlink"}          # V12 and V14, plus rename, mkdir, rmdir, and open flags
WRITE_FLAGS = {"WRONLY", "RDWR", "CREAT", "TRUNC", "APPEND"}
RESERVED_PREFIX = ".aeiou"                                            # V13: the manifest and sidecars


def param_kind(p: dict):
    """A parameter's kind (contract 0.11): its declared `kind` when required, else its
    default's (`int`, `float`, `bool`, `str`, `dist`, `array`), as the runner's `Kind::of`."""
    if "kind" in p:
        return p["kind"]
    d = p.get("default")
    if isinstance(d, dict):
        return "int" if "from" in d else "dist"
    if isinstance(d, list):
        return "array"
    if isinstance(d, bool):
        return "bool"
    return "int" if isinstance(d, int) else "float" if isinstance(d, float) else "str"


def dataset_root(d: dict) -> str:
    """Constant directory prefix of a dataset's pattern (an array's: its file's directory)."""
    prefix = d["pattern"].split("{", 1)[0]
    return prefix.rpartition("/")[0]


_LOWER, _DIGITS = set("abcdefghijklmnopqrstuvwxyz"), set("0123456789")


# The most values an `array` and keys a key range hold, and members a cache or a resource and
# lanes a timeline's `parallel` have (README §1): `ast.rs`'s MAX_ITEMS and MAX_MEMBERS
MAX_ITEMS, MAX_MEMBERS = 1 << 24, 1 << 20


def pattern_fields(src: str) -> list:
    """The fields of a path pattern as the runner parses it (`runner/aeiou/src/pattern.rs`), each
    `(name, op, param, in_dir)`: `op` `div`, `mod`, or None, `param` the parameter naming the
    divisor or None, `in_dir` whether the field is in the directory part. A pattern the runner
    cannot parse raises ValueError with the runner's message."""
    fields, rest = [], src
    while "{" in rest:
        after = rest[rest.index("{") + 1:]
        if "}" not in after:
            raise ValueError(f"pattern `{src}`: unclosed `{{`")
        spec, rest = after.split("}", 1)
        expr, colon, fmt = spec.partition(":")
        expr, fmt = expr.strip(), fmt.strip() if colon else ""
        words = expr.split()
        op = param = None
        if len(words) == 1:
            name = words[0]
        elif len(words) == 3:
            name, op, n = words
            if op not in ("div", "mod"):
                raise ValueError(f"pattern `{src}`: unknown field operator `{op}`")
            if n[0] in _LOWER or n[0] == "_":
                if not set(n) <= _LOWER | _DIGITS | {"_"}:
                    raise ValueError(f"pattern `{src}`: bad parameter name `{n}` in `{{{spec}}}`")
                param = n
            else:
                if not re.fullmatch(r"[+-]?[0-9]+", n) or not -2**63 <= int(n) < 2**63:
                    raise ValueError(f"pattern `{src}`: bad number in `{{{spec}}}`")
                if int(n) <= 0:
                    raise ValueError(f"pattern `{src}`: `{op} {int(n)}` needs a positive divisor")
        else:
            raise ValueError(f"pattern `{src}`: cannot parse field `{{{spec}}}`")
        if not name or not set(name) <= _LOWER | _DIGITS | {"_"}:
            raise ValueError(f"pattern `{src}`: bad field name `{name}`")
        digits = fmt[1:] if fmt.startswith("0") else fmt
        digits = digits[:-1] if digits.endswith(("x", "d")) else digits
        if digits and (not re.fullmatch(r"\+?[0-9]+", digits) or int(digits) >= 2**64):
            raise ValueError(f"pattern `{src}`: bad format `{fmt}` in `{{{spec}}}`")
        if digits and int(digits) > 255:            # NAME_MAX
            raise ValueError(f"pattern `{src}`: width {int(digits)} in `{{{spec}}}`, past the 255 bytes of a file name")
        fields.append((name, op, param, "/" in rest))
    return fields


def parses(src: str) -> bool:
    """Whether the runner can parse the path pattern `src` (`pattern_fields`)."""
    try:
        pattern_fields(src)
    except ValueError:
        return False
    return True


def protocols(ast: dict, traces: bool) -> tuple:
    """(posix, s3): the protocols an abstract has names on. `posix` when a dataset or namespace
    declares it (or none), when a `trace` node runs (its files are under --root), or when no
    name is `s3`."""
    declared = [d.get("protocol", "posix") for d in ast.get("datasets", {}).values()]
    declared += [n.get("protocol", "posix") for n in ast.get("namespaces", {}).values()]
    s3 = "s3" in declared
    return ("posix" in declared or traces or not s3), s3


def round_away(x: float) -> float:
    """Round to the nearest integer, halves away from zero, as the runner rounds a draw (V10):
    Rust's `f64::round`, the algorithm of `aeiou.rng.rust_round` without its cast to i64 (a
    float, unsaturated; NaN and the infinities as they are). No `x + 0.5`: that sum rounds
    itself, -0.49999999999999994 to -1 and -(2^52 + 1) to -(2^52 + 2)."""
    if not math.isfinite(x):
        return x
    a = abs(x)
    r = math.floor(a)
    if a - r >= 0.5:  # exact: `a - r` is a float's fraction part
        r += 1
    return math.copysign(float(r), x)


def least_of(x: float, y: float) -> float:
    """The lesser of two V25 values, NaN when either is (an undefined value, refused as no finite
    size). Python's `min` answers by argument order with a NaN, and Rust's `f64::min` drops it:
    neither is the value, and the two checkers must judge one document alike."""
    return math.nan if math.isnan(x) or math.isnan(y) else min(x, y)


def most_of(x: float, y: float) -> float:
    """The greater of two V25 values, NaN when either is (`least_of`)."""
    return math.nan if math.isnan(x) or math.isnan(y) else max(x, y)


def integral(x: float) -> str:
    """A rounded value as the runner prints it in a message (`{:.0}` of the f64): every digit,
    never saturated at 64 bits nor in exponent form."""
    return f"{x:.0f}"


def _no_constant(name):
    raise ValueError(f"`{name}` is not JSON")


def _finite(text):
    x = float(text)
    if math.isinf(x):
        raise ValueError(f"number {text} is out of range")
    return x


def _no_duplicates(pairs):
    """An object whose key appears twice: serde_json refuses a repeated field of a struct
    ("duplicate field") and keeps the last of a repeated key of a map (`datasets`,
    `params`, a parameter file's top level); Python's `json` keeps the last of both. No
    writer of these files repeats a key, so every repeat is refused, the map's too."""
    seen = {}
    for k, v in pairs:
        if k in seen:
            raise ValueError(f"duplicate field `{k}`")
        seen[k] = v
    return seen


def _no_lone_surrogate(doc):
    """serde_json refuses a `\\u` escape of half a UTF-16 pair; Python's `json` keeps it as a
    lone surrogate in the string (a whole pair it joins into one character, so a surrogate
    left in a key or a value is a lone one)."""
    stack = [doc]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            stack.extend(x.keys())
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
        elif isinstance(x, str) and (m := _SURROGATE.search(x)):
            raise ValueError(f"lone surrogate in hex escape (\\u{ord(m.group()):04x})")
    return doc


_SURROGATE = re.compile("[\ud800-\udfff]")


def loads(text):
    """JSON as the runner's serde_json reads it: Python's `json` also takes `NaN`, `Infinity`,
    and `-Infinity`, and turns a number past the 64-bit float range (`1e400`) into an
    infinity; serde_json refuses all four, and so does this, and a repeated key or a
    lone surrogate in a string as well."""
    return _no_lone_surrogate(json.loads(text, parse_constant=_no_constant, parse_float=_finite,
                                         object_pairs_hook=_no_duplicates))


def int_range(doc, path=()) -> list:
    """(path, message) for every integer outside the contract's range (§1): 64-bit signed,
    a dataset's or namespace's `seed` 64-bit unsigned. JSON integers are unbounded and Python
    keeps them exact; the runner's would parse as a float, so the AST would hash and run
    differently there. The runner's `canon::int_range_errors` has the same rule and wording.
    A non-finite float, which JSON cannot hold (`loads` refuses it in a file), is refused in an
    AST the builder made."""
    out = []
    if isinstance(doc, dict):
        for k, v in doc.items():
            out += int_range(v, path + (k,))
    elif isinstance(doc, list):
        for i, v in enumerate(doc):
            out += int_range(v, path + (i,))
    elif isinstance(doc, int) and not isinstance(doc, bool):
        if len(path) == 3 and path[0] in ("datasets", "namespaces") and path[2] == "seed":
            if not 0 <= doc <= 2 ** 64 - 1:
                out.append((path, f"seed {doc} is outside 0 to 2^64-1"))
        elif not -2 ** 63 <= doc <= 2 ** 63 - 1:
            out.append((path, f"integer {doc} is outside the 64-bit signed range of the contract's integers "
                              f"(-2^63 to 2^63-1)"))
    elif isinstance(doc, float) and not math.isfinite(doc):
        out.append((path, f"{doc} is not a JSON number (NaN and the infinities have no JSON form)"))
    return out


def canonical(ast: dict) -> bytes:
    """Canonical form: sorted keys, no whitespace, ASCII escapes, provenance removed. Floats
    serialize with Python's repr (shortest round-trip), which is what the builder emits. The
    on-disk file is the same JSON pretty-printed; only these bytes are hashed."""
    stripped = {k: v for k, v in ast.items() if k != "provenance"}
    return json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode()


def arrays_of(nodes):
    """The arrays the statements of a body bind in it: a `holds`, a `set`, an `answered`, a store's
    `taken`, and an `array`, those of a measured group, transparent to scope (V40), among them.
    As the runner's `arrays_of`."""
    out = set()
    for n in nodes:
        kind, a = next(iter(n.items()))
        if kind in ("holds", "set", "answered"):
            out.add(a["bind"])
        elif kind == "store" and "taken" in a:
            out.add(a["taken"])
        elif kind == "array":
            out.add(a["name"])
        elif kind == "span":
            out |= arrays_of(a["body"])
    return out


def unpositional(v, here):
    """V30, V31: the rule a definition falls under when it reads the timeline (`published`,
    `entry`) or a `prev` directly, or (V33) an array of `here`, bound in the definition's loop.
    As the runner's `unpositional`."""
    if isinstance(v, list):
        return next((r for r in (unpositional(x, here) for x in v) if r), None)
    if not isinstance(v, dict) or len(v) != 1:
        return None
    k, a = next(iter(v.items()))
    if k in ("published", "entry", "now"):
        return "V30"
    if k == "demand_now":
        return "V41"
    if k == "prev":
        return "V31"
    if k in ("run", "below", "used", "entries"):
        # what a cache holds as the step being walked sees it (contract 0.29: these stand where
        # a `probe` and a `used` bound a name)
        return "V33r"
    if (k == "len" and a in here) or (k == "elem" and a["array"] in here):
        return "V33a"
    # every other kind by what it is made of: a draw's arguments, a handle's fields, a
    # `name_matches`'s path (RC2: `draw(uniform(0, now))` had passed)
    return next((r for r in (unpositional(x, here) for x in operands(k, a)) if r), None)


# the arguments of a kind in the runner's order (`ast::each_child`): two of one message a
# document must come out alike from both checkers
OPERAND_ORDER = ("seq", "id", "chunk", "per", "of", "index", "from", "bound", "group", "if", "then", "else", "n", "seed", "at",
                 "lo", "hi", "mean", "median", "sd", "min", "max", "dist", "init")


def operands(k, a):
    """What an expression, distribution, or handle of kind `k` with the argument `a` is made of,
    in the runner's order: the names in it (a dataset, a glob, a weight) are values that hold no
    expression, and an object handle's fields are names of values, in order."""
    if k == "table":
        return table_parts(a)
    if k == "object":
        return [v for _, v in sorted(a["fields"].items())]
    if k == "mixture":
        return [arm["dist"] for arm in a]
    if isinstance(a, list):
        return a
    if isinstance(a, dict):
        return [a[x] for x in OPERAND_ORDER if x in a] if k in OPERAND_RECORDS else [a]
    return []


# the kinds whose argument is a record of parts; every other's is an operand or a list of them
OPERAND_RECORDS = {"at", "elem", "run", "below", "cond", "shared", "chunk_key", "permute", "name_matches", "used", "entries",
                   "published", "entry", "prev", "uniform", "normal", "lognormal", "file", "dir", "pick", "unit", "column"}


def table_parts(a):
    """A `table`'s expressions and arms in the runner's order: `at`, a list's bounds or keys,
    the values, `else` (contract 0.43)."""
    parts = [a.get("at")]
    for b in ("from", "keys"):
        if isinstance(a.get(b), list):
            parts += a[b]
    parts += a.get("values") or []
    if "else" in a:
        parts.append(a["else"])
    return parts


def fed_read(v, fed):
    """V37: what in `v` follows the run, in the document's words: a cache's fill, the lane's
    clock, or a name of `fed` (`fed_names`), wherever in it: a draw's arguments, a handle's
    fields. `published`, `entry`, and `prev` are not looked into: a run's demand fingerprint is
    compared with the dry run's. As the runner's `fed_read`."""
    if not isinstance(v, dict) or len(v) != 1:
        return None
    k, a = next(iter(v.items()))
    if k in ("published", "entry", "prev"):
        return None
    if k in ("used", "entries", "now"):
        return f"`{k}`"
    if k in ("ref", "index", "len", "sum"):
        return f"`{a}`" if a in fed else None
    if k in ("at", "elem", "run", "below"):
        name = a["ref"] if k == "at" else a["array"]
        if name in fed:
            return f"`{name}`"
    return next((r for r in (fed_read(x, fed) for x in operands(k, a)) if r), None)


def clock_names(ast: dict) -> dict:
    """V46: the names whose value reads the run's clock, each with its readings net (`clock_degree`):
    every `let` whose value reads `clock` or such a name, to a fixed point. By name: a name is
    bound once in a document (V38)."""
    lets = []

    def walk(v):
        if isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            if len(v) == 1 and "let" in v and isinstance(v["let"], dict) and "name" in v["let"]:
                lets.append((v["let"]["name"], v["let"].get("value")))
            for x in v.values():
                walk(x)
    walk(ast.get("actors", {}))
    # first which names read the clock, to a fixed point; then their readings, again to one (a
    # name's value may read a name found later in the walk), at most one round a binding
    timed = {}
    while True:
        more = {n: 0 for n, e in lets if n not in timed and clock_read(e, timed)}
        if not more:
            break
        timed.update(more)
    value = dict(lets)
    for _ in range(len(lets) + 1):
        nxt = {n: clock_degree(value[n], timed) for n in timed}
        if nxt == timed:
            break
        timed = nxt
    return timed


def clock_read(v, timed, names=False):
    """V46: what in `v` reads the run's clock, in the document's words (`clock`, or a name of
    `timed`), or None; `names` when `v` itself is keyed by names (`name_map`)."""
    if isinstance(v, list):
        return next((r for r in (clock_read(x, timed) for x in v) if r), None)
    if not isinstance(v, dict):
        return None
    if not names and len(v) == 1:
        k, a = next(iter(v.items()))
        if k == "clock":
            return "clock"
        if k == "ref" and a in timed:
            return a
        if k == "at" and isinstance(a, dict) and a.get("ref") in timed:
            return a["ref"]
    return next((r for r in (clock_read(x, timed, not names and name_map(k, x)) for k, x in v.items()) if r), None)


def clock_combined(v, timed):
    """V46: the first expression kind other than `add`, `sub`, and `neg` that takes a clock's
    value as an operand, or None."""
    if isinstance(v, list):
        return next((r for r in (clock_combined(x, timed) for x in v) if r), None)
    if not isinstance(v, dict) or len(v) != 1:
        return None
    k, a = next(iter(v.items()))
    if k in ("clock", "ref", "at"):
        return None
    if k not in CLOCK_OPS and clock_read(a, timed):
        return k
    return clock_combined(a, timed)


def clock_degree(v, timed) -> int:
    """V46: a value's clock readings, net: `clock` 1, a timed name its own, `add` the sum,
    `sub` the difference, `neg` the negation, anything else 0."""
    if not isinstance(v, dict) or len(v) != 1:
        return 0
    k, a = next(iter(v.items()))
    if k == "clock":
        return 1
    if k == "ref":
        return timed.get(a, 0)
    if k == "at" and isinstance(a, dict):
        return timed.get(a.get("ref"), 0)
    if k == "add":
        return clock_degree(a[0], timed) + clock_degree(a[1], timed)
    if k == "sub":
        return clock_degree(a[0], timed) - clock_degree(a[1], timed)
    if k == "neg":
        return -clock_degree(a, timed)
    return 0


def content_word(e, params, fields=None) -> bool:
    """V48: whether a content's `word` reads `word`, the instance, the namespace's integer
    `fields` (contract 0.42's `field`), parameters, and literals alone, combined by the arithmetic
    of `CONTENT_OPS`."""
    if isinstance(e, bool) or e is None:
        return False
    if isinstance(e, int):
        return True
    if not isinstance(e, dict) or len(e) != 1:
        return False
    k, a = next(iter(e.items()))
    if k == "word":
        return True
    if k == "field":
        return isinstance(a, str) and (fields or {}).get(a) == "int"
    if k == "actor":
        return a in ("id", "count")
    if k == "param":
        return a in params or a in RESERVED
    if k == "neg":
        return content_word(a, params, fields)
    if k in CONTENT_OPS:
        return isinstance(a, list) and all(content_word(x, params, fields) for x in a)
    return False


def reads_field(e) -> bool:
    """Whether a content's word reads a `field` (contract 0.42), following arithmetic alone."""
    if isinstance(e, list):
        return any(reads_field(x) for x in e)
    if not isinstance(e, dict) or len(e) != 1:
        return False
    k, a = next(iter(e.items()))
    return k == "field" or ((k == "neg" or k in CONTENT_OPS) and reads_field(a))


def fed_names(nodes):
    """V37: the names in a timeline's body that follow the run: what a `holds`, a `set`, and a
    store's `found` and `taken` bind, and every `let` and `array` whose value (or count) reads
    one of them, a cache's fill, or the lane's clock, and every loop's and `parallel`'s index
    whose `from` or `step` does, to a fixed point. By name, whatever the scope."""
    fed, lets = set(), []

    def walk(nodes):
        for node in nodes:
            kind, a = next(iter(node.items()))
            if kind in ("holds", "set"):
                fed.add(a["bind"])
            elif kind == "answered":
                fed.add(a["bind"])
                walk(a["body"])
            elif kind == "store":
                fed.update(a[k] for k in ("found", "taken") if k in a)
            elif kind == "let":
                lets.append((a["name"], [a["value"]]))
            elif kind == "array":
                lets.append((a["name"], [a["count"], a["value"]]))
            elif kind in ("loop", "parallel", "phase", "span", "submit"):
                if kind in ("loop", "parallel"):
                    lets.append((a["index"], [a[k] for k in ("from", "step") if k in a]))
                walk(a["body"])
            elif kind in ("cond", "answer"):
                walk(a.get("then", []))
                walk(a.get("else", []))
    walk(nodes)
    while True:
        more = [n for n, es in lets if n not in fed and any(fed_read(e, fed) for e in es)]
        if not more:
            return fed
        fed.update(more)


def publishes(nodes, name, out):
    """V30: the keys the `publish`es of timeline `name` give, anywhere in its body."""
    for node in nodes:
        kind, a = next(iter(node.items()))
        if kind == "publish" and a["timeline"] == name:
            out.update(a["values"])
        elif kind in ("loop", "parallel", "loader", "phase", "timeline", "span"):
            publishes(a["body"], name, out)
        elif kind == "cond":
            publishes(a["then"], name, out)
            publishes(a.get("else", []), name, out)


def holds(nodes, out):
    """V34: the holds the `acquire`s and `store`s of a timeline's body name, anywhere in it."""
    for node in nodes:
        kind, a = next(iter(node.items()))
        if kind == "acquire" or (kind == "store" and "hold" in a):
            out.add(a["hold"])
        elif kind in ("loop", "parallel", "loader", "phase", "span"):
            holds(a["body"], out)
        elif kind == "cond":
            holds(a["then"], out)
            holds(a.get("else", []), out)


# V33: what a cache's `order` may read through: arithmetic, comparisons, logic, and `cond`
ORDER_THROUGH = {"add", "sub", "mul", "div", "mod", "ceil_div", "min", "max", "eq", "ne", "lt", "le",
                 "gt", "ge", "and", "or", "neg", "not"}


def order_reads(e):
    """V33: the first thing a cache's `order` reads that it may not (an order reads parameters,
    literals, and `cached`), by its JSON key. As the runner's `order_reads`."""
    return plan_reads(e, "cached")


def plan_reads(e, also):
    """V33 (contract 0.19): what a cache's `order` (`also` "cached"), `evict` `when` and
    `count` (`also` "used": its own `used` and `entries`), or `evict` `every` and `on_evict`
    `lanes` (`also` None) reads that it may not: parameters, literals, and `also`, through
    arithmetic, comparisons, logic, and `cond`. As the runner's `plan_reads`."""
    if isinstance(e, list):
        return next((r for r in (plan_reads(x, also) for x in e) if r), None)
    if not isinstance(e, dict):
        return None
    k, a = next(iter(e.items()))
    if k == "param" or (also is not None and k == also) or (also == "used" and k == "entries"):
        return None
    if k in ORDER_THROUGH:
        return plan_reads(a, also)
    if k == "cond":
        return plan_reads(a["if"], also) or plan_reads(a["then"], also) or plan_reads(a["else"], also)
    if k == "table":
        return next((r for r in (plan_reads(x, also) for x in table_parts(a)) if r), None)
    return k


# V35: what an `on_evict` body may not hold: anything that plans time, holds, or changes a cache
# or a timeline (a body issues its victim's ops at its tick)
EVICT_BANS = {"compute", "holds", "touch", "store", "acquire", "release", "publish", "demand", "count", "parallel",
              "loader", "channel", "put", "take", "barrier", "timeline", "trace", "submit", "answered", "span"}


def expects(nodes) -> set:
    """V39: the errors the ops of a body expect, through its loops and conditions: an op with
    `expect` is an answering op (contract 0.34). As the runner's `expects`."""
    out = set()
    for node in nodes:
        kind, a = next(iter(node.items()))
        if not isinstance(a, dict):
            continue
        out.update(a.get("expect") or [])
        if kind == "answer":
            out |= expects([a["op"]])
        for k in ("body", "then", "else"):
            if isinstance(a.get(k), list):
                out |= expects(a[k])
    return out


def nested_answered(nodes, p, at):
    """V39: the `answered`s nested in a loop or a condition of a span's body statement at index
    `at`, with their paths. As the runner's `nested_answered`."""
    out = []
    for k, node in enumerate(nodes):
        kind, a = next(iter(node.items()))
        np = p + [at + k, kind]
        bodies = [("body", a["body"])] if kind in ("loop", "phase") else \
            [("then", a["then"]), ("else", a.get("else", []))] if kind == "cond" else []
        for key, b in bodies:
            for i, n in enumerate(b):
                if next(iter(n)) == "answered":
                    out.append(np + [key, i, "answered"])
            out += nested_answered(b, np + [key], 0)
    return out


def evict_bans(nodes, p, out):
    """V35: the statements of an `on_evict` body it may not hold, with their paths. As the
    runner's `evict_bans`."""
    for i, node in enumerate(nodes):
        kind, a = next(iter(node.items()))
        np = p + [i]
        if kind in EVICT_BANS:
            out.append((np, "group" if kind == "span" else kind))     # a measured group (contract 0.36)
        elif kind in ("loop", "phase"):
            evict_bans(a["body"], np + [kind, "body"], out)
        elif kind == "cond":
            evict_bans(a["then"], np + ["cond", "then"], out)
            evict_bans(a.get("else", []), np + ["cond", "else"], out)
        elif kind == "answer":
            evict_bans(a.get("then", []), np + ["answer", "then"], out)
            evict_bans(a.get("else", []), np + ["answer", "else"], out)


# V36: what a `span` may not hold: a fork of the lane (a `submit`'s body is a worker's, not the
# span's); contract 0.36: a `compute` and an `acquire` it may hold, and contract 0.37 a `store` of
# `present: touch`, which may wait for its cache's room (G1's admission)
SPAN_BANS = {"parallel"}


def span_bans(nodes, p, out):
    """V36: the statements of a `span` it may not hold, with their paths. As the runner's
    `span_bans`."""
    for i, node in enumerate(nodes):
        kind, a = next(iter(node.items()))
        np = p + [i]
        if kind in SPAN_BANS:
            out.append((np, kind))
        elif kind in ("loop", "phase"):
            span_bans(a["body"], np + [kind, "body"], out)
        elif kind == "cond":
            span_bans(a["then"], np + ["cond", "then"], out)
            span_bans(a.get("else", []), np + ["cond", "else"], out)
        elif kind == "answer":
            span_bans(a.get("then", []), np + ["answer", "then"], out)
            span_bans(a.get("else", []), np + ["answer", "else"], out)


# V36 (contract 0.24): what a `span` outside a timeline may not hold: emulated compute, a wait
# on another actor, a scope of its own. Its own ops and a joined `parallel`'s are what it measures.
SPAN_BANS_OUTSIDE = {"compute", "barrier", "channel", "put", "take", "loader", "timeline", "trace"}


def span_bans_outside(nodes, p, out):
    """V36: the statements of a `span` outside a timeline it may not hold, with their paths. As
    the runner's `span_bans_outside`."""
    for i, node in enumerate(nodes):
        kind, a = next(iter(node.items()))
        np = p + [i]
        if kind in SPAN_BANS_OUTSIDE:
            out.append((np, kind))
        elif kind in ("loop", "phase", "parallel"):
            span_bans_outside(a["body"], np + [kind, "body"], out)
        elif kind == "cond":
            span_bans_outside(a["then"], np + ["cond", "then"], out)
            span_bans_outside(a.get("else", []), np + ["cond", "else"], out)


def glob_parse(text: str):
    """The pieces of a `name_matches` glob (contract 0.43, V51), or why it is none: `*` any run,
    `?` one character, `[...]` one of a class (`[!...]` one outside it, `a-z` a range, a `]` first
    a member); no escapes. As the runner's `glob.rs`."""
    if text == "":
        return None, "an empty glob"
    out, i = [], 0
    while i < len(text):
        c = text[i]
        if c == "*":
            if not out or out[-1] != ("*",):
                out.append(("*",))
            i += 1
        elif c == "?":
            out.append(("?",))
            i += 1
        elif c == "[":
            j = i + 1
            neg = j < len(text) and text[j] == "!"
            if neg:
                j += 1
            start, ranges = j, []
            while True:
                if j >= len(text):
                    return None, f"an unterminated class at character {i + 1}"
                if text[j] == "]" and j > start:
                    break
                if j + 2 < len(text) and text[j + 1] == "-" and text[j + 2] != "]":
                    ranges.append((text[j], text[j + 2]))
                    j += 3
                else:
                    ranges.append((text[j], text[j]))
                    j += 1
            out.append(("[", tuple(ranges), neg))
            i = j + 1
        else:
            out.append(("c", c))
            i += 1
    return out, None


def glob_matches(pieces, name: str) -> bool:
    """Whether `name`, the whole of it, matches parsed glob `pieces`. As the runner's."""
    pi = ni = 0
    star = None
    while ni < len(name):
        step = False
        if pi < len(pieces):
            q = pieces[pi]
            if q[0] == "*":
                star = (pi, ni)
                pi += 1
                continue
            if q[0] == "?":
                step = True
            elif q[0] == "c":
                step = q[1] == name[ni]
            else:
                step = any(lo <= name[ni] <= hi for lo, hi in q[1]) != q[2]
        if step:
            pi += 1
            ni += 1
        elif star is not None:
            pi, ni = star[0] + 1, star[1] + 1
            star = (star[0], star[1] + 1)
        else:
            return False
    return all(q[0] == "*" for q in pieces[pi:])


def param_refs(x, out: set):
    """V1: the parameters a value names with `param`, anywhere in it (a distribution's
    arguments, a mixture's arms, an expression's operands, a handle's expressions; not a
    namespace object's field names, which are names, not nodes). As the runner's `pvalue_refs`."""
    if isinstance(x, dict):
        if len(x) == 1 and isinstance(x.get("param"), str):
            out.add(x["param"])
            return
        if len(x) == 1 and isinstance(x.get("table"), dict):
            for b in ("from", "keys"):
                if isinstance(x["table"].get(b), str):
                    out.add(x["table"][b])
        for k, v in x.items():
            if k == "fields" and isinstance(v, dict):
                for f in v.values():
                    param_refs(f, out)
            else:
                param_refs(v, out)
    elif isinstance(x, list):
        for v in x:
            param_refs(v, out)


def without_nulls(x, schema: dict):
    """The document as the runner reads it: a `null` on an optional key that holds an expression
    is the key left out (V27), on every such key (RC2: a few had been read so, and on the others
    this refused what the runner ran). `x`, which `schema` accepts, unchanged; a parameter's
    `default`, where `null` is the `none` outcome, stays."""
    branches = [schema]
    while any("properties" not in b and k in b for b in branches for k in ("$ref", "anyOf", "oneOf")):
        branches = [c for b in branches for c in (
            [b] if "properties" in b else [SCHEMA["$defs"][b["$ref"].rsplit("/", 1)[1]]] if "$ref" in b
            else b.get("anyOf") or b.get("oneOf") or [b])]
    if isinstance(x, list):
        items = next((b["items"] for b in branches if "items" in b), None)
        return x if items is None else [without_nulls(v, items) for v in x]
    if not isinstance(x, dict):
        return x
    for b in branches:
        props, rest = b.get("properties", {}), b.get("additionalProperties")
        kept = set(props) if b.get("maxProperties") == 1 else {"default", *b.get("required", [])}      # a kind's, `{neg: null}`
        if set(b.get("required", [])) <= set(x) and (isinstance(rest, dict) or props and set(x) <= set(props)):
            return {k: without_nulls(v, props.get(k, rest)) for k, v in x.items()
                    if v is not None or k in kept or k not in props}
    return x


def splice_groups(ast: dict):
    """A copy of the document with every `group` spliced into its parent (contract 0.35, rule
    V40), as the runner's `Ast::splice_groups`: its statements stand where it stood, in order.
    With it, each group's name and the document path of the statement, in document order, and
    for each statement the splice moved, its spliced path and its path in the document."""
    doc = copy.deepcopy(ast)
    named, remap = [], {}
    unmeasured_staging, unmeasured_key = [], []

    def expand(nodes, orig, out):
        for i, node in enumerate(nodes):
            kind, a = next(iter(node.items()))
            at = orig + [str(i)]
            if kind == "group" and isinstance(a, dict) and "measure" in a:
                # a measured group (contract 0.36) stays one statement, the run's measured part,
                # named by its `measure`; its body spliced in turn
                named.append((a.get("name"), at + ["group"]))
                span = {"name": a["measure"], "body": a.get("body", [])}
                for k in ("staging", "key", "close"):
                    if k in a:
                        span[k] = a[k]
                out.append(({"span": span}, at, "group"))
            elif kind == "group" and isinstance(a, dict):
                named.append((a.get("name"), at + ["group"]))
                if "staging" in a:
                    unmeasured_staging.append(at + ["group"])
                if "key" in a or "close" in a:
                    unmeasured_key.append(at + ["group"])
                expand(a.get("body", []), at + ["group", "body"], out)
            else:
                out.append((node, at, kind))

    def splice(body, flat, orig):
        items = []
        expand(body, orig, items)
        new = []
        for k, (node, at, okind) in enumerate(items):
            here = flat + [str(k)]
            kind, a = next(iter(node.items()))
            if here != at or kind != okind:
                remap[tuple(here + [kind])] = at + [okind]
                remap[tuple(here)] = at
            if isinstance(a, dict):
                seg = []
                if kind == "timeline":
                    seg = [(c, ["caches", str(c), "on_evict", "body"]) for c, cache in enumerate(a.get("caches", []))
                           if isinstance(cache, dict) and "on_evict" in cache]
                    for c, s in seg:
                        o = a["caches"][c]["on_evict"]
                        o["body"] = splice(o["body"], here + [kind] + s, at + [kind] + s)
                for key in ("body", "then", "else"):
                    if isinstance(a.get(key), list):
                        a[key] = splice(a[key], here + [kind, key], at + [okind, key])
            new.append(node)
        return new

    for aname, actor in sorted(doc.get("actors", {}).items()):
        if isinstance(actor, dict) and isinstance(actor.get("body"), list):
            root = ["actors", aname, "body"]
            actor["body"] = splice(actor["body"], root, root)
    return doc, named, remap, (unmeasured_staging, unmeasured_key)


def one_kind(v):
    """A parameter's default as the runner takes it: an array that holds a float is an array of
    floats, its integers the floats they equal (RC4). As `ast.rs`'s `one_kind`."""
    if isinstance(v, list) and any(isinstance(x, float) for x in v):
        return [float(x) if isinstance(x, int) and not isinstance(x, bool) else x for x in v]
    return v


class Check:
    def __init__(self, ast: dict, name: str):
        # the rules judge the document with its `group`s spliced away (contract 0.35), and name
        # the document's paths; the version and the integer range judge it as written
        self.doc = ast = without_nulls(ast, SCHEMA)
        ast, self.groups, self.remap, (self.unmeasured_staging, self.unmeasured_key) = splice_groups(ast)
        self.ast, self.name, self.errors = ast, name, []
        self.params = set(ast.get("params", {}))
        self.datasets = ast.get("datasets", {})
        self.namespaces = ast.get("namespaces", {})
        self.ops = Counter()
        self.traces = False
        # inside a `parallel`, `loader`, or `timeline` body: the handles opened so far in the innermost one (V24)
        self.fork_opens = None
        # V26: inside a `loader` body, the loader's name and the path of the body it is in
        self.loader = None
        # V26: an actor's channel declarations (`channel` and `loader`), by name: the path of
        # the body each is in, and whether a loop encloses it
        self.sites = {}
        # the `consume`s inside a loop, by dataset, in document order (V6)
        self.consumes = {}
        # V6: a `consume` under a loop whose count varies, by path: the innermost such loop's path
        self.consume_varying = {}
        # V27: the one kind of a parameter array's elements, once read (None: several)
        self.elem_kinds = {}
        # V27: the parameters whose distributions `drawkind` is following
        self.drawing = set()
        # V30: the enclosing timeline's name and the keys its `publish`es give
        self.timeline = None
        self.planned = False            # V30: the actor being checked has a timeline
        self.timeline_order = None
        self.fed = set()                # V37: the enclosing timeline's names that follow the run
        # V37, V41: what an enclosing condition, bound, or width reads that follows the run
        self.fed_by = None
        # V33: the enclosing timeline's caches, each with its unit and what it does when full
        self.caches = {}
        # V33: checking a cache's `order`, where `cached` may be read
        self.in_order = False
        # V33: checking a cache's `evict` `when` and `count`, where `used` and `entries` read
        # that cache at the tick (contract 0.29): its name
        self.in_evict = None
        # V35: checking an `on_evict` body, where `victim` may be read
        self.in_on_evict = False
        # V35, V36 (contract 0.22): checking a body that only issues ops, an `on_evict`'s or a
        # `submit`'s, with its rule: it reads no state of its timeline (`published`, `entry`)
        self.op_body = None
        # V34: the enclosing timeline's resources, and the holds its `acquire`s and `store`s name
        self.resources = set()
        self.holds = set()
        # V36: the enclosing timeline's workers, and the span being checked
        self.workers = set()
        self.span = None
        # V32: the loops enclosing the node being checked
        self.loops = 0
        # V30: a walk of the actor so far has passed a timeline
        self.walked = False
        # V31: the next `body` is a `loop`'s
        self.loop_next = False

    def param_value(self, name):
        """The value in effect of parameter `name` (None when it is not declared): its default
        when the document is judged; `aeiou-params check` overrides this with the value a
        parameter file gives, as the runner's `check_given` judges a run (`DESIGN_REVIEW.md` §3.57).
        None too for a required parameter (contract 0.11), and a storage-reported one's is its
        fallback."""
        d = self.ast.get("params", {}).get(name, {}).get("default")
        if isinstance(d, dict) and "from" in d:
            return d.get("fallback")
        return one_kind(d)

    def required(self, name):
        """Parameter `name` is declared with no default (contract 0.11): a later layer gives it."""
        p = self.ast.get("params", {}).get(name)
        return isinstance(p, dict) and "default" not in p

    def param_cycles(self) -> bool:
        """V1: a parameter whose value in effect names, through `param`s, the parameter itself
        is defined by nothing (and the rules that follow a `param` to its value, V3, V25, would
        never return). Each parameter on a cycle is refused with the shortest one, its names in
        sorted order at each step. True when there is one. As the runner's `param_cycles`."""
        declared = self.ast.get("params", {})

        def refs(name):
            out = set()
            param_refs(self.param_value(name), out)
            return sorted(n for n in out if n in declared)
        found = False
        for start in sorted(declared):
            prev, queue = {}, []
            for n in refs(start):
                prev.setdefault(n, start)
                queue.append(n)
            while queue:
                n = queue.pop(0)
                if n == start:
                    chain, cur = [start], prev[start]
                    while cur != start:
                        chain.append(cur)
                        cur = prev[cur]
                    chain.append(start)
                    self.err(["params", start], f"parameter `{start}` is defined through itself ({' -> '.join(reversed(chain))}) (V1)")
                    found = True
                    break
                for m in refs(n):
                    if m not in prev:
                        prev[m] = n
                        queue.append(m)
        return found

    def err(self, path, msg):
        """An error at a path of the spliced document, named by the document's."""
        self.errors.append(f"{self.name}: {self.shown(path)}: {msg}")

    def shown(self, path):
        """The document's path of a spliced one, as text."""
        p = [str(x) for x in path]
        for n in range(len(p), 0, -1):
            o = self.remap.get(tuple(p[:n]))
            if o is not None:
                return "/".join(o + p[n:])
        return "/".join(p)

    def v40_groups(self):
        """V40 (contract 0.35): a group's name is an identifier, and names one group in the
        document, since it keys the draws in it. Its paths are the document's already. As the
        runner's `v40_groups`; a name that is no identifier is the schema's."""
        first = {}
        for g, at in self.groups:
            here = "/".join(at) + "/name"
            if g in first:
                self.errors.append(f"{self.name}: {here}: group `{g}` is named twice in the document (also {'/'.join(first[g])}); "
                                   "a group's name keys the draws in it (V40)")
            else:
                first[g] = at
        for at in self.unmeasured_staging:
            self.errors.append(f"{self.name}: {'/'.join(at)}/staging: a group with no `measure` draws on no staging; "
                               "`staging` is a measured part's (V36)")
        for at in self.unmeasured_key:
            self.errors.append(f"{self.name}: {'/'.join(at)}: a group with no `measure` has no instances to make one; "
                               "`key` and `close` are a measured group's (V43)")

    def v45_sites(self):
        """V45 (contract 0.40): under `sites: "binding"`, a draw, `pick`, or `fresh` in a body is
        in a binding's value, which names its site. As the runner's `v45_sites`; a `sites` that
        is neither `path` nor `binding` is the schema's refusal too."""
        s = self.doc.get("sites")
        if s is not None and s not in ("path", "binding"):
            self.errors.append(f"{self.name}: sites: `{s}` is not one of path, binding")
        if s == "binding":
            for at, what in unbound_draws(self.doc):
                self.errors.append(f"{self.name}: {at}: a `{what}` outside a binding's value: under `sites: \"binding\"` a draw's "
                                   "site is the name of the `let` or `array` whose value holds it, so bind it and read the name (V45)")

    def layout_fields(self, d: dict, path: list):
        """V20 (the fields each layout takes) and V21 (access), contract 0.8."""
        layout = d["layout"]
        need, may = {"whole": ((), ()), "chunked": (("chunk",), ()), "compound": (("samples_per_file",), ("format",)),
                     "array": (("slot",), ())}[layout]
        for k in ("samples_per_file", "chunk", "slot", "format"):
            if k in need and k not in d:
                self.err(path, f"layout `{layout}` needs `{k}` (V20)")
            elif k in d and k not in need and k not in may:
                self.err(path + [k], f"layout `{layout}` takes no `{k}` (V20)")
        # a pattern the runner cannot parse is refused by `reserved`, with the runner's message,
        # and has no fields to judge here
        parsed = pattern_fields(d["pattern"]) if parses(d["pattern"]) else None
        fields = {f[0] for f in parsed or ()}
        if parsed is not None:
            if layout == "array" and fields:
                self.err(path + ["pattern"], "an `array` is one file: its pattern has no fields (V20)")
            elif layout == "chunked" and "k" not in fields:
                self.err(path + ["pattern"], "a `chunked` dataset's pattern needs a `{k}` field (V20)")
            elif layout in ("whole", "compound") and "k" in fields:
                self.err(path + ["pattern"], "`{k}` names a chunk: only a `chunked` dataset has one (V20)")
            elif layout != "array" and "id" not in fields:
                self.err(path + ["pattern"], "the pattern needs an `{id}` field (V20)")
            # the run formats a dataset's names from `id` and `k` alone
            for f in sorted(fields - {"id", "k"}):
                self.err(path + ["pattern"], f"`{{{f}}}` is no field of a dataset: its names are formatted from `{{id}}` and, `chunked`, `{{k}}` (V20)")
        if layout == "array" and d["access"] != "indexed":
            self.err(path + ["access"], "an `array` is `indexed`: its slots are looked up by position (V21)")
        # the `id` fields of the directory part, as the runner reads them (`{ id  mod 16}` too)
        if d["access"] in ("map", "stream") and any(f[0] == "id" and f[1] == "mod" and f[3] for f in parsed or ()):
            self.err(path + ["pattern"], "a consumed dataset's directories are `{id div D}` or none, never `mod`, so a subset of it is whole directories (V21)")

    def inventory(self, d: dict, path: list):
        """V22 (contract 0.9, DESIGN_REVIEW.md §3.73): a dataset's inventory is a file directly in
        its root, of a consumed dataset, named so the pattern cannot produce it."""
        inv = d.get("inventory")
        if inv is None:
            return
        ip = path + ["inventory"]
        if d["access"] not in ("map", "stream"):
            self.err(ip, "only a consumed dataset (`map` or `stream`) has an inventory: it stands in for the walk of a corpus the job draws from (V22)")
        n = inv["name"]
        root = dataset_root(d)
        sibling = (d["pattern"][len(root) + 1:] if root else d["pattern"]).split("/")[0]
        glob = "[0-9a-f -]+".join(re.escape(s) for s in re.split(r"\{[^}]*\}", sibling))
        if n in ("", ".", "..") or any(c in n for c in "/{}"):
            self.err(ip + ["name"], f"`{n}` is not a file name: the inventory lies directly in the dataset's root, its name a constant (V22)")
        elif n.startswith(RESERVED_PREFIX):
            self.err(ip + ["name"], f"`{n}` begins with `{RESERVED_PREFIX}`, reserved for the manifest (V13)")
        elif parses(d["pattern"]) and re.fullmatch(glob, n):
            self.err(ip + ["name"], f"`{n}` is a name the pattern `{d['pattern']}` can produce in the dataset's root (V22)")

    # ---- entry ----
    def run(self):
        for path, msg in int_range(self.doc):
            self.errors.append(f"{self.name}: {'/'.join(map(str, path))}: {msg}")
        bad = version_error(self.doc)
        if bad:
            self.err(["ast"], bad)
        self.v40_groups()
        self.v45_sites()
        # V2 (contract 0.32, brief item 85): the run's scale is the runner's; `tp` and `pp`, when
        # declared, an integer of default 1 that no flag sets
        for name in RUNNER_SET:
            if name in self.params:
                self.err(["params", name], f"`{name}` is reserved and set by the runner (V2)")
        for name in ("tp", "pp"):
            p = self.ast.get("params", {}).get(name)
            if p is not None and not (type(p.get("default")) is int and p["default"] == 1
                                      and p.get("kind", "int") == "int" and p.get("cli") is False):
                self.err(["params", name], f"`{name}` is reserved: declared, it is an integer of default 1 that no flag sets (`cli: false`) (V2)")
        for pname, p in self.ast.get("params", {}).items():
            self.value(self.param_value(pname), ["params", pname])
            # V28 (contract 0.11; a namespace, 0.12): a storage-reported value is read from the
            # storage of a declared dataset or namespace, one name saying which
            src = p.get("default") if isinstance(p, dict) else None
            if isinstance(src, dict) and "from" in src:
                of = src.get("of")
                if of not in self.datasets and of not in self.namespaces:
                    self.err(["params", pname, "default", "of"], f"`{of}` is not a declared dataset or namespace (V28)")
                elif of in self.datasets and of in self.namespaces:
                    self.err(["params", pname, "default", "of"], f"`{of}` is both a dataset and a namespace (V28)")
                if not (isinstance(src.get("fallback"), int) and src["fallback"] >= 1):
                    self.err(["params", pname, "default", "fallback"], f"{src.get('fallback')} is not a positive byte count (V28)")
        # every rule after this one follows a `param` to its value; through a cycle it would
        # never return, so a document with one is judged no further
        if self.param_cycles():
            return self.errors
        roots = {}
        for dname, d in self.datasets.items():
            body = d
            self.layout_fields(body, ["datasets", dname])
            self.inventory(body, ["datasets", dname])
            self.exprlike(body["size"], ["datasets", dname, "size"], Scope(self), dist_ok=True)
            self.drawn(body["size"], ["datasets", dname, "size"], Scope(self))
            if body.get("layout") != "array":
                self.size_not_negative(body["size"], ["datasets", dname, "size"])
            self.expr(body["count"], ["datasets", dname, "count"], Scope(self))
            self.typed(body["count"], ["datasets", dname, "count"], Scope(self))
            for k in ("samples_per_file", "chunk", "slot"):
                if k in body:
                    self.expr(body[k], ["datasets", dname, k], Scope(self))
                    self.typed(body[k], ["datasets", dname, k], Scope(self))
            if "inventory" in body:
                self.expr(body["inventory"]["entry"], ["datasets", dname, "inventory", "entry"], Scope(self))
                self.typed(body["inventory"]["entry"], ["datasets", dname, "inventory", "entry"], Scope(self))
            framing = body.get("format", {}).get("framing")
            if framing:
                lp = ["datasets", dname, "format", "framing"]
                for k, v in framing.items():
                    if k == "columns":
                        weights = [c.get("weight", 0) for c in v]
                        if any(w < 0 for w in weights):
                            self.err(lp + ["columns"], "negative weight")
                        elif abs(sum(weights) - 1) > 1e-9:
                            self.err(lp + ["columns"], f"weights sum to {sum(weights)}, not 1: the sample's bytes must land somewhere once")
                        for i, c in enumerate(v):
                            for ck, cv in c.items():
                                if ck != "weight":
                                    self.expr(cv, lp + ["columns", i, ck], Scope(self))
                                    self.typed(cv, lp + ["columns", i, ck], Scope(self))
                    elif k != "writer":
                        self.expr(v, lp + [k], Scope(self))
                        self.typed(v, lp + [k], Scope(self))
                self.parquet_footer(body, framing, lp)
            self.reserved(body["pattern"], ["datasets", dname])
            root = dataset_root(d)
            if root in roots:
                self.err(["datasets", dname], f"shares root `{root}/` with dataset `{roots[root]}` (V13)")
            for other, owner in roots.items():
                inner, outer = (root, other) if len(root) > len(other) else (other, root)
                if inner != outer and (outer == "" or inner.startswith(outer + "/")):
                    self.err(["datasets", dname], f"root `{root}/` and root `{other}/` of dataset `{owner}` are nested (V13)")
            roots[root] = dname
        nroots = {}
        for nname, n in self.namespaces.items():
            if n["size"] != "as_written":
                self.expr(n["size"], ["namespaces", nname, "size"], Scope(self, fields=set(n["fields"])))
                self.typed(n["size"], ["namespaces", nname, "size"], Scope(self, fields=set(n["fields"])))
            self.reserved(n["pattern"], ["namespaces", nname])
            nroot = n["pattern"].split("{", 1)[0].rpartition("/")[0]
            for root, dname in roots.items():
                if root and (nroot == root or nroot.startswith(root + "/")):
                    self.err(["namespaces", nname], f"root `{nroot}/` lies inside dataset `{dname}`'s root `{root}/` (V13)")
            # V14: namespaces sharing a root share its manifest, so they agree on `input`
            inp = bool(n.get("input", False))
            if nroot in nroots and nroots[nroot][1] != inp:
                self.err(["namespaces", nname], f"shares root `{nroot}/` with namespace `{nroots[nroot][0]}` but `input` differs (V14)")
            # V17: and a root is in one place, so they agree on `protocol`
            proto = n.get("protocol", "posix")
            if nroot in nroots and nroots[nroot][2] != proto:
                self.err(["namespaces", nname], f"shares root `{nroot}/` with namespace `{nroots[nroot][0]}` but `protocol` differs (V17)")
            # V42: a root's manifest is a state's or not
            state = bool(n.get("state", False))
            if nroot in nroots and nroots[nroot][3] != state:
                self.err(["namespaces", nname], f"shares root `{nroot}/` with namespace `{nroots[nroot][0]}` but `state` differs (V42)")
            nroots.setdefault(nroot, (nname, inp, proto, state))
            # V42: a state is made by datagen and changed by the run, with its ages set by utimensat
            if state and inp:
                self.err(["namespaces", nname], "`state` with `input`: a state is made before the run and changed by it, an input only read (V42)")
            if state and proto == "s3":
                self.err(["namespaces", nname], "`state` on an object store: a state's files carry their ages in the plan, set with `utimensat`, which an object has no form of (V42)")
            # V15: `same_run` compares this run with the writer's manifest, which only an input has
            if n.get("same_run") and not inp:
                self.err(["namespaces", nname], "`same_run` without `input`: only an input namespace has a writer to compare with (V15)")
            # V48 (contract 0.41): a declared content is an instance's, written by the run
            if "content" in n:
                if inp:
                    self.err(["namespaces", nname], "`content` on an `input` namespace, which this abstract never writes (V48)")
                if state:
                    self.err(["namespaces", nname], "`content` on a `state` namespace, whose files `aeiou datagen` writes, not an instance (V48)")
                if proto == "s3":
                    self.err(["namespaces", nname], "`content` on an object store, whose objects are sent whole at `close` (V48)")
                if not content_word(n["content"]["word"], self.params, n.get("fields", {})):
                    self.err(["namespaces", nname, "content", "word"],
                             "a content's word reads `word`, the instance (`actor`), the namespace's integer fields (`field`), parameters, and literals, by "
                             + ", ".join(f"`{o}`" for o in CONTENT_OPS[:-1]) + f", and `{CONTENT_OPS[-1]}` (V48)")
        for aname, a in self.ast["actors"].items():
            scope = Scope(self)
            if "count" in a:
                self.expr(a["count"], ["actors", aname, "count"], scope)
                self.typed(a["count"], ["actors", aname, "count"], scope)
            self.sites = {}
            self.walked = False
            self.channel_sites(a["body"], ["actors", aname, "body"], False)
            self.planned = _any_node({"actors": {aname: a}}, lambda k, x: k == "timeline")
            self.body(a["body"], ["actors", aname, "body"], scope)
        self.v6_one_consume()
        self.v19()
        self.v38_one_namespace()
        self.v46_clock()
        return self.errors

    def v46_clock(self):
        """V46 (contract 0.41): the run's clock is read outside a timeline alone, and its value,
        through `let`s alone, reaches an `emit`'s `value` and nothing else (no op, count,
        condition, draw, or binding read by one), added and subtracted only; an emit's value is
        a duration (its readings net 0) or an instant (net 1), an instant reduced by `min` or
        `max`. Names are bound once in a document (V38), so a clock's names are found by name.
        As the runner's `v46_clock`."""
        timed = clock_names(self.ast)

        def stmts(nodes, path, in_tl):
            for i, node in enumerate(nodes):
                kind, a = next(iter(node.items()))
                p = path + [i, kind]
                if not isinstance(a, dict):
                    continue
                tl = in_tl or kind == "timeline"
                for key, v in a.items():
                    if key in ("body", "then", "else") and isinstance(v, list):
                        stmts(v, p + [key], tl)
                    elif key == "op" and kind == "answer":
                        stmts([v], p + [key], tl)
                    elif key == "caches" and kind == "timeline":
                        # an eviction body's statements, and every other value of a cache, which
                        # the plan follows (RC3: a `capacity` that read the clock passed)
                        for j, c in enumerate(v):
                            for part, x in sorted(c.items()):
                                if part != "on_evict":
                                    field(kind, a, part, x, p + ["caches", j, part], True)
                                    continue
                                for k2, y in sorted(x.items()):
                                    if k2 == "body":
                                        stmts(y, p + ["caches", j, part, k2], True)
                                    else:
                                        field(kind, a, k2, y, p + ["caches", j, part, k2], True)
                    else:
                        field(kind, a, key, v, p + [key], tl)

        def field(kind, a, key, v, p, in_tl):
            if in_tl and _has_key(v, "clock", name_map(key, v)):
                self.err(p, "clock: inside a timeline, whose lanes have a planned clock (`now`) and measured groups (V46)")
                return
            read = clock_read(v, timed, name_map(key, v))
            if not read:
                return
            if (kind, key) not in (("let", "value"), ("emit", "value")):
                self.err(p, f"reads the clock (`{read}`): a clock's value reaches only an `emit` (V46)")
                return
            bad = clock_combined(v, timed)
            if bad:
                self.err(p, f"`{bad}` of a clock's value: a clock's values are only added and subtracted (V46)")
                return
            if kind == "emit":
                deg = clock_degree(v, timed)
                if deg not in (0, 1):
                    self.err(p[:-1], f"emit `{a['name']}`: {deg} clock readings, net; an emit's value is a duration (0) or an instant (1) (V46)")
                elif deg == 1 and a.get("reduce") not in ("min", "max"):
                    self.err(p[:-1], f"emit `{a['name']}`: an instant is reduced by `min` or `max` (V46)")

        # what is fixed before a run starts reads no clock: a parameter, a dataset, a namespace, an
        # actor's count (RC2)
        def fixed(v, path):
            if _has_key(v, "clock", name_map(path[-1], v)):
                self.err(path, "clock: outside an actor's body, where the run is not yet running: what is fixed before a run "
                               "never follows its time; read it in a `let` of a body, for an `emit` (V46)")

        for pname, p in sorted(self.ast.get("params", {}).items()):
            fixed(p, ["params", pname])
        for m in ("datasets", "namespaces"):
            for name, d in sorted(self.ast.get(m, {}).items()):
                for key, v in sorted(d.items()):
                    fixed(v, [m, name, key])
        for aname, actor in self.ast["actors"].items():
            fixed(actor.get("count"), ["actors", aname, "count"])
            stmts(actor["body"], ["actors", aname, "body"], False)

    def v6_one_consume(self):
        """V6: a dataset is consumed in one place. A `consume` has no site: its sample is a
        function of the actor's number and the ordinals of its enclosing frames alone
        (runner/REFERENCE.md §2), so two `consume`s of one dataset (in one body, in sibling
        loops, or in two actors) meet at the same positions and return the same samples.
        A `consume` under a loop whose count varies with an enclosing loop repeats positions alike:
        the ordinal assumes fixed counts. Reported in the runner's order: datasets by name, actors
        by name, then document order."""
        for ds in sorted(self.consumes):
            paths = sorted(self.consumes[ds], key=lambda q: q[1])  # stable: document order within an actor
            first = self.shown(paths[0])
            for i, q in enumerate(paths):
                loop = self.consume_varying.get(tuple(q))
                if loop is not None:
                    self.err(q, f"a `consume` of `{ds}` under a loop whose count varies with an enclosing loop "
                                f"({self.shown(loop)}): its position is the row-major ordinal of the "
                                "enclosing loops at fixed counts, so a count that varies repeats positions and draws "
                                "the same samples, a reuse the job does not have; give the loop a fixed count (the "
                                "most it can be, with a `cond`, the builder's `when`, inside to skip the rest) (V6)")
                if i == 0:
                    continue
                self.err(q, f"a second `consume` of `{ds}` (the first is at {first}): `consume` has no site, so its sample "
                            "depends only on the actor and the enclosing loop indices, and two of them draw the same samples, "
                            "a reuse the job does not have; consume once and use the handle in each place, or put the one "
                            "`consume` in an inner loop so each draw has its own position (V6)")

    def v38_one_namespace(self):
        """V38 (contract 0.33): every name an expression reads is bound by one statement in the
        document, across actors; where it may be read is V11's. The first binding found, in the
        order of the actors and of their statements, is kept and every later one refused. As the
        runner's `v38_one_namespace`."""
        first = {}

        def bind(name, path, field):
            if name in first:
                self.err(path + field, f"`{name}` is bound already, at {self.shown(first[name])}: a name is bound once in a document (V38)")
            else:
                first[name] = path

        def walk(nodes, path):
            for i, node in enumerate(nodes):
                kind, a = next(iter(node.items()))
                p = path + [i, kind]
                if not isinstance(a, dict):
                    continue
                if kind == "let":
                    bind(a["name"], p, ["name"])
                elif kind in ("loop", "parallel", "loader"):
                    bind(a["index"], p, ["index"])
                elif kind == "array":
                    bind(a["index"], p, ["index"])
                    bind(a["name"], p, ["name"])
                elif kind in ("holds", "touch", "store"):
                    bind(a["keys"]["index"], p, ["keys", "index"])
                elif kind == "answered":
                    bind(a["index"], p, ["index"])
                if kind in ("holds", "set", "answered"):
                    bind(a["bind"], p, ["bind"])
                if kind == "store":
                    for k in ("found", "taken"):
                        if k in a:
                            bind(a[k], p, [k])
                if kind == "timeline":
                    for c, cache in enumerate(a.get("caches", [])):
                        if "on_evict" in cache:
                            walk(cache["on_evict"]["body"], p + ["caches", c, "on_evict", "body"])
                for k in ("body", "then", "else"):
                    if isinstance(a.get(k), list):
                        walk(a[k], p + [k])

        for aname, actor in sorted(self.ast["actors"].items()):
            walk(actor["body"], ["actors", aname, "body"])

    def v19(self):
        """V19: an API is declared only for a protocol the abstract has names on, and an
        abstract with both declares APIs of one scheduling (event-driven or a thread per actor),
        defaults counted."""
        posix, s3 = protocols(self.ast, self.traces)
        if "s3" in self.ast and not s3:
            self.err(["s3"], "declared, but no dataset or namespace is `protocol: s3` (V19)")
        for key in ("posix", "cache"):
            if key in self.ast and not posix:
                self.err([key], "declared, but every dataset and namespace is `protocol: s3` (V19)")
        if posix and s3:
            api, s = self.ast.get("posix", "sync"), self.ast.get("s3", "blocking")
            if (api in ("io_uring", "libaio")) != (s == "async"):
                self.err(["s3" if "s3" in self.ast else "posix"],
                         f"posix `{api}` and s3 `{s}`: one is event-driven and the other a thread per actor; "
                         "an abstract with both protocols declares APIs of one kind (V19)")

    def parquet_footer(self, body, framing, path):
        """V9: a Parquet file names its columns in its footer, once and once a row group, so names
        too long for the footer the framing holds make a dataset no writer can. Judged by the least
        the footer takes (a file of empty samples), where the framing's numbers are literals;
        `aeiou datagen` judges the files' own (2026-12-30, RC4; as validate.rs)."""
        writer = framing.get("writer")
        columns = writer.get("columns") if isinstance(writer, dict) else None
        if body["format"].get("class") != "parquet" or not isinstance(columns, list) or not columns:
            return
        if not all(isinstance(c, list) and len(c) == 2 and all(isinstance(x, str) for x in c) for c in columns):
            return
        spf = body.get("samples_per_file")
        numbers = [spf, framing.get("unit", spf)] + [framing.get(k, 0) for k in ("file_footer", "file_footer_per_sample", "file_footer_per_unit")]
        if not all(type(x) is int and 0 <= x < 1 << 31 for x in numbers) or not spf or not numbers[1]:
            return
        spf, unit, footer, per_sample, per_unit = numbers
        units = -(-spf // unit)
        names = sum(len(n.encode()) for n, _ in columns)
        narrow, binary = (sum(1 for _, t in columns if t in ts) for ts in (("int8", "int16", "uint8"), ("binary",)))
        least = 70 + 9 * len(columns) + names + 9 * narrow + units * (11 + 33 * len(columns) + names + 8 * binary)
        held = max(footer + per_sample * spf + per_unit * units - 8, 0)
        if least > held:
            self.err(path + ["writer", "columns"], f"the Parquet footer takes {least} bytes or more, the column names in it {1 + units} times, "
                                                   f"and the framing holds {held}: shorter names (V9)")

    def reserved(self, pattern, path):
        for comp in pattern.split("/"):
            if comp.startswith(RESERVED_PREFIX):
                self.err(path, f"path component `{comp}` begins with `{RESERVED_PREFIX}`, reserved for the manifest (V13)")
        # the pattern as the runner parses it: a field it cannot read is refused with its message
        try:
            fields = pattern_fields(pattern)
        except ValueError as e:
            return self.err(path + ["pattern"], str(e))
        # V23 (contract 0.10, DESIGN_REVIEW.md §3.75): a divisor named in a pattern is a declared
        # parameter whose kind is an integer (its default's, or, required, its `kind`; 0.11)
        for name in [f[2] for f in fields if f[2] is not None]:
            p = self.ast.get("params", {}).get(name)
            if p is None:
                self.err(path + ["pattern"], f"divisor `{name}` is not a declared parameter (V23)")
            elif param_kind(p) != "int":
                self.err(path + ["pattern"], f"divisor `{name}` is a parameter whose kind is not an integer (V23)")

    # ---- V27: the kind a value is known to have ----
    KINDS = {"int": "an integer", "float": "a float", "bool": "a bool", "str": "a string", "none": "null",
             "dist": "a distribution", "array": "an array", "handle": "a handle", "seq": "a seq"}
    # where the runner needs an integer or a number it reads a float, rounded, and a bool as 0 or 1
    NOT_NUMBER = {"str", "none", "dist", "array", "handle", "seq"}
    # an operand of arithmetic is an integer or a float
    NOT_OPERAND = NOT_NUMBER | {"bool"}
    # a condition is a bool or an integer
    NOT_CONDITION = NOT_NUMBER | {"float"}
    # a phase's name is an integer or a string
    NOT_NAME = {"float", "bool", "none", "dist", "array", "handle", "seq"}

    @staticmethod
    def pkind(v):
        """The kind of a parameter value."""
        if isinstance(v, bool):
            return "bool"
        if isinstance(v, int):
            return "int"
        if isinstance(v, float):
            return "float"
        if isinstance(v, str):
            return "str"
        if v is None:
            return "none"
        return "array" if isinstance(v, list) else "dist"

    def kind(self, e, scope):
        """V27: the kind (`KINDS`) a value, distribution, or handle is known to have where the
        document shows it: a literal, a parameter by its value in effect, an element of a
        parameter array whose elements are of one kind, a binding by its value, a handle, a
        distribution, an expression whose result is an integer or a bool whatever its operands, a
        `cond` whose arms are of one kind. None when it is not known before the run."""
        if not isinstance(e, dict):
            return self.pkind(e)
        if len(e) != 1:
            return None
        k, a = next(iter(e.items()))
        if k in ("ref", "index") and a in scope.fields:
            return None
        if k == "ref":
            return scope.kind_of(a)
        if k == "at":
            return None if a["ref"] in scope.forward else scope.kind_of(a["ref"])
        if k == "param":
            if a in self.params and "default" not in self.ast["params"][a] and self.param_value(a) is None:
                return self.ast["params"][a].get("kind")       # required, no value yet (contract 0.11)
            return self.pkind(self.param_value(a)) if a in self.params else ("int" if a in RESERVED else None)
        if k == "elem":
            if a["array"] in self.elem_kinds:
                return self.elem_kinds[a["array"]]
            v = self.param_value(a["array"]) if a["array"] in self.params else None
            if v is None and a["array"] in self.params and "default" not in self.ast["params"][a["array"]]:
                return self.ast["params"][a["array"]].get("items")
            kinds = {self.pkind(x) for x in v} if isinstance(v, list) else set()
            self.elem_kinds[a["array"]] = kinds.pop() if len(kinds) == 1 else None
            return self.elem_kinds[a["array"]]
        if k in ("index", "actor", "count", "dirs", "len", "run", "below", "published", "size", "offset", "unit_index", "units", "chunks",
                 "seq_len", "chunk_key", "permute", "now", "demand_now", "cached", "used", "entries", "victim", "member", "clock", "word", "field"):
            return "int"
        if k in ("fresh", "shared", "prefix", "cat"):
            return "seq"
        if k in ("eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not"):
            return "bool"
        if k == "cond":
            t = self.kind(a["then"], scope)
            return t if t == self.kind(a["else"], scope) else None
        if k == "table":
            if not isinstance(a, dict) or a.get("values") is None:
                return "int"
            ks = [self.kind(v, scope) for v in a["values"] + ([a["else"]] if "else" in a else [])]
            return ks[0] if ks and all(x == ks[0] for x in ks) else None
        if k == "name_matches":
            return "bool"
        if k == "draw":
            return self.drawkind(a, scope)
        if k in SCHEMA["$defs"]["handle"]["properties"]:
            return "handle"
        if k in SCHEMA["$defs"]["dist"]["properties"]:
            return "dist"
        return None

    def drawkind(self, d, scope):
        """V27: the kind a draw of `d` (a distribution, or an expression) yields where the
        document shows it: a `const` its argument's kind; `uniform`, `uniform64`, `normal`,
        `lognormal`, `zipf`, `hotset` an integer; an `empirical` whose values are of one kind
        that kind; a `mixture` whose arms yield one kind that kind (a `null` arm null); a
        parameter whose value is a distribution what that distribution yields; a `cond` whose
        arms yield one kind that kind; any other expression its own kind, drawn as a constant.
        None when it is not known before the run. As the runner's `draw_kind`."""
        if isinstance(d, dict) and len(d) == 1:
            k, a = next(iter(d.items()))
            if k in SCHEMA["$defs"]["dist"]["properties"]:
                if k == "const":
                    return self.kind(a, scope)
                if k == "empirical":
                    kinds = {self.pkind(v) for v in a["values"]}
                elif k == "mixture":
                    kinds = {"none" if arm["dist"] is None else self.drawkind(arm["dist"], scope) for arm in a}
                else:
                    return "int"
                return kinds.pop() if len(kinds) == 1 else None
            if k == "param" and a in self.params and isinstance(self.param_value(a), dict):
                # a parameter defined through itself is refused by V1 (after the parameters'
                # values are walked, so this walk may meet one first)
                if a in self.drawing:
                    return None
                self.drawing.add(a)
                try:
                    # a parameter's distribution is judged where it is declared, no binding in scope
                    return self.drawkind(self.param_value(a), Scope(self))
                finally:
                    self.drawing.discard(a)
            if k == "cond":
                t = self.drawkind(a["then"], scope)
                return t if t == self.drawkind(a["else"], scope) else None
            if k == "table" and isinstance(a, dict) and a.get("values") is not None:
                ks = [self.drawkind(v, scope) for v in a["values"] + ([a["else"]] if "else" in a else [])]
                return ks[0] if ks and all(x == ks[0] for x in ks) else None
        k = self.kind(d, scope)
        return None if k == "dist" else k

    def check_table(self, a, p, scope, binding):
        """V52 (contract 0.43): a `table`'s bounds or keys fixed before the run, in order where
        literal; a value an entry; `else` where a miss can be; its arms of one kind. As the
        runner's `table`."""
        self.expr(a["at"], p + ["at"], scope)
        self.typed(a["at"], p + ["at"], scope)
        if ("from" in a) == ("keys" in a):
            self.err(p, "table: one of `from` and `keys` (V52)")
            return
        exact = "keys" in a
        what = "keys" if exact else "from"
        b = a[what]
        n = None
        if isinstance(b, str):
            if b in self.params:
                self.array(b, "table", p + [what], numbers=True)
            else:
                self.err(p + [what], f"table: `{b}` is no parameter array (V52)")
            # its length by the value in effect, as a list's (RC2)
            v = self.param_value(b) if b in self.params else None
            n = len(v) if isinstance(v, list) else None
        else:
            lits = []
            for i, e in enumerate(b):
                if isinstance(e, int) and not isinstance(e, bool):
                    lits.append(e)
                elif isinstance(e, dict) and len(e) == 1 and "param" in e:
                    self.expr(e, p + [what, i], scope)
                    self.typed(e, p + [what, i], scope)
                else:
                    self.err(p + [what, i], f"table: each of `{what}` is an integer literal or a parameter (V52)")
            if len(lits) == len(b):
                for x, y in zip(lits, lits[1:]):
                    if (x >= y) if exact else (x > y):
                        self.err(p + [what], f"table: `{what}` not in order, {x} before {y} (V52)")
                        break
            n = len(b)
        values = a.get("values")
        if values is not None and n is not None and len(values) != n:
            one, unit = ("key", "keys") if exact else ("bound", "bounds")
            self.err(p + ["values"], f"table: `values` holds {len(values)} for {n} {unit}; a value a {one} (V52)")
        misses = exact or values is not None
        if "else" not in a and misses:
            self.err(p, "table: `else` needed, the value of an `at` in no entry (V52)")
        elif "else" in a and not misses:
            self.err(p + ["else"], "table: a `from` without `values` never misses; no `else` (V52)")
        for i, v in enumerate(values or []):
            self.exprlike(v, p + ["values", i], scope, dist_ok=True, binding=binding)
        if "else" in a:
            self.exprlike(a["else"], p + ["else"], scope, dist_ok=True, binding=binding)
        if values is not None:
            ks = {k for k in (self.kind(v, scope) for v in values + ([a["else"]] if "else" in a else [])) if k is not None}
            if len(ks) > 1:
                self.err(p, "table: its values are not of one kind (V52)")

    def typed(self, e, p, scope, want="an integer", refuse=NOT_NUMBER):
        """V27: a value the runner needs as `want` is not of a kind it refuses there. A `null` on
        an optional key is gone by here (`without_nulls`)."""
        k = self.kind(e, scope)
        if k in refuse:
            self.err(p, f"expected {want}, got {self.KINDS[k]} (V27)")

    def drawn(self, d, p, scope):
        """V27: a size or a pick's distribution is drawn (an expression that is not a
        distribution as a constant) and what it yields is read as an integer."""
        k = self.drawkind(d, scope)
        if k in self.NOT_NUMBER:
            self.err(p, f"expected an integer, got {self.KINDS[k]} (V27)")

    def value(self, v, path):
        if isinstance(v, list):
            for i, x in enumerate(v):
                self.value(x, path + [i])
        elif isinstance(v, dict):
            self.dist(v, path, Scope(self))

    # ---- statements ----
    def body(self, nodes, path, scope):
        self.body_scope(nodes, path, scope)

    def body_into(self, nodes, path, scope):
        """A measured group's body, transparent to scope (V40): walked as a body, then what it
        bound joins the enclosing body's, read after the group as a group of structure's is. As
        the runner's `body_into`."""
        inner = self.body_scope(nodes, path, scope)
        scope.bindings.update(inner.bindings)
        scope.kinds.update(inner.kinds)
        scope.reads.update(inner.reads)
        scope.varying -= set(inner.bindings)
        scope.varying |= inner.varying
        scope.arrays |= inner.arrays
        scope.taken |= inner.taken
        scope.sets |= inner.sets
        scope.here |= inner.here
        scope.unpositional.update(inner.unpositional)

    def body_scope(self, nodes, path, scope):
        scope = scope.child()
        scope.loop_body, self.loop_next = self.loop_next, False
        # `at` may forward-reference a binding defined later in the same loop body
        lets = [n["let"]["name"] for n in nodes if "let" in n]
        scope.forward = set(lets)
        scope.twice = {x for x in lets if lets.count(x) > 1}
        scope.here |= arrays_of(nodes)
        for n in nodes:
            if "let" in n and unpositional(n["let"]["value"], scope.here):
                scope.unpositional[n["let"]["name"]] = unpositional(n["let"]["value"], scope.here)
        for i, node in enumerate(nodes):
            kind, args = next(iter(node.items()))
            p = path + [i, kind]
            if kind not in CONTROL:
                self.ops[kind] += 1
            if kind == "open":
                self.closed_later(args, nodes[i + 1:], p, scope)
            if kind in NOT_IN_TIMELINE and self.timeline is not None:
                self.err(p, f"a `{kind}` inside a timeline: its lanes are planned, never waiting on one another but by a joined `parallel` (V30)")
                continue
            if kind in NOT_IN_TIMELINE_041 and self.timeline is not None:
                art, rule = NOT_IN_TIMELINE_041[kind]
                self.err(p, f"{art} `{kind}` inside a timeline: a run issues a lane's ops at their planned times, so neither a callout "
                            f"nor a reading of the run's clock stands among them ({rule})")
                continue
            if kind in NOT_AROUND_TIMELINE and self.planned and self.timeline is None:
                what = "measured group" if kind == "span" else f"`{kind}`"
                self.err(p, f"a {what} in an actor that has a timeline: around its timeline a planned run only issues the actor's ops "
                            "and computes, one at a time (V30)")
            getattr(self, "n_" + kind, self.n_op)(args, p, scope)
        return scope

    # V18: an object is made by the `close` that sends its upload, so an s3 name opened for
    # writing is closed by a later op of the same body, on the same handle, before an `open`
    # of it again or a `let` of a name it reads: a close in a nested body may not run, and an
    # upload never closed would be discarded
    def closed_later(self, a, rest, p, scope):
        if "WRONLY" not in a["flags"]:
            return
        ns = self.object_store_namespace(a["file"], scope)
        if not ns:
            return
        h = json.dumps(a["file"], sort_keys=True)
        for node in rest:
            kind, b = next(iter(node.items()))
            if kind == "close" and json.dumps(b["file"], sort_keys=True) == h:
                return
            if (kind == "open" and json.dumps(b["file"], sort_keys=True) == h) or (kind == "let" and json.dumps({"ref": b["name"]})[1:-1] in h):
                break
        self.err(p + ["file"], f"open for writing on namespace `{ns}`, declared `protocol: s3`, with no close of that handle later in the same body (before it is opened again or a name it reads is bound again): an object is made by one upload that its close sends, so an upload never closed would be discarded (V18)")

    def n_let(self, a, p, scope):
        self.exprlike(a["value"], p + ["value"], scope, dist_ok=False, binding=a["name"])
        # an alias (`{ref: g}`) is bound to what `g` is here, as the run binds it: the rules that
        # follow a binding to its handle or distribution (V3, V12, V14, V18) read through it, and
        # a later `let` of `g` (`let g = {ref: f}`) changes nothing, nor makes a cycle to follow
        v = a["value"]
        if isinstance(v, dict) and set(v) == {"ref"} and scope.bound(v["ref"]):
            v = scope.lookup(v["ref"])
        scope.bind(a["name"], v, self.varies(a["value"], scope), self.kind(a["value"], scope), self.may_name(a["value"], scope))
        rule = unpositional(a["value"], scope.here)
        if rule:
            scope.unpositional[a["name"]] = rule
        else:
            scope.unpositional.pop(a["name"], None)

    def n_loop(self, a, p, scope):
        for k in ("from", "to", "step"):
            if k in a:
                self.expr(a[k], p + [k], scope)
                self.typed(a[k], p + [k], scope)
        nonneg = "from" not in a or self.at_least(a["from"], 0, scope)
        varies = any(self.varies(a[k], scope) for k in ("from", "to", "step") if k in a)
        outer = self.under_fed(*(a[k] for k in ("from", "to", "step") if k in a))
        self.loop_next = True
        self.loops += 1
        self.body(a["body"], p + ["body"], scope.with_index(a["index"], nonneg, p if varies else None))
        self.loops -= 1
        self.fed_by = outer

    def at_most(self, e, p, most, say):
        """A count the document shows to be past `most` is refused here, in the walk's words."""
        n = self.number(e)
        if isinstance(n, int) and n > most:
            self.err(p, say(n))

    def n_parallel(self, a, p, scope):
        if a.get("join") is False and self.timeline is None:
            self.err(p + ["join"], "a `parallel` not joined outside a timeline: only a timeline's lanes may run on without their parent waiting (V30)")
        for k in ("from", "step"):              # the index's values, `from + step × k` (contract 0.31)
            if k in a:
                self.expr(a[k], p + [k], scope)
                self.typed(a[k], p + [k], scope)
        self.expr(a["width"], p + ["width"], scope)
        self.typed(a["width"], p + ["width"], scope)
        if self.timeline is not None:
            self.at_most(a["width"], p + ["width"], MAX_MEMBERS,
                         lambda n: f"parallel `{a['index']}`: width {n}, past the {MAX_MEMBERS} lanes a timeline may start at once")
        nonneg = "from" not in a or self.at_least(a["from"], 0, scope)
        varies = self.varies(a["width"], scope)
        outer = self.under_fed(*(a[k] for k in ("width", "from", "step") if k in a))
        self.fork_body(a["body"], p + ["body"], scope.with_index(a["index"], nonneg, p if varies else None).forked())
        self.fed_by = outer

    # V26: a channel is the actor's, shared by its sub-actors, so one declared in a sub-actor
    # would be declared by each of them, and which declaration replaced which depends on timing
    def declared_outside_forks(self, kind, p):
        if self.fork_opens is not None:
            self.err(p, f"a `{kind}` inside a `parallel` or `loader` body: its channel is the actor's, shared by every sub-actor, so each sub-actor would declare it again over the others' and what it holds would depend on timing; declare it before the fork (V26)")

    def channel_sites(self, nodes, path, in_loop):
        for i, node in enumerate(nodes):
            kind, a = next(iter(node.items()))
            p = path + [i, kind]
            if kind in ("channel", "loader"):
                self.sites.setdefault(a["name"], []).append((path, in_loop))
            if kind in ("cond", "answer"):
                self.channel_sites(a.get("then", []), p + ["then"], in_loop)
                self.channel_sites(a.get("else", []), p + ["else"], in_loop)
            elif kind in ("loop", "parallel", "loader", "phase", "submit", "answered", "span"):
                self.channel_sites(a["body"], p + ["body"], in_loop or kind == "loop")

    # V26: a loader's workers run beside the actor, so a channel they put or take on that the
    # actor declares again while they run (in a loop the loader is not declared again in, or
    # at a second site) would be the old one or the new one as timing had it
    # A `take` there is refused outright (2026-10-15): the workers take beside each other and
    # the actor, so which of them got which item, and whether the run finished, was timing
    def used_by_workers(self, kind, channel, p):
        if self.loader is not None and kind == "take":
            self.err(p, f"a `take` on channel `{channel}` inside a `loader` body: the loader's workers run beside each other and the actor, so which of them took which item, and whether the run finished, would depend on timing; take in the actor, a loader's body only puts (V26)")
            return
        sites = self.sites.get(channel)
        if self.loader is None or not sites:
            return
        lname, lbody = self.loader
        if len(sites) == 1 and (not sites[0][1] or (sites[0][0] == lbody and len(self.sites[lname]) == 1)):
            return
        self.err(p, f"a `{kind}` on channel `{channel}` inside a `loader` body: the loader's workers run beside the actor, so the channel is declared at one site, outside every loop or next to a loader declared at one site; declared again while they run, which declaration a worker reached would depend on timing (V26)")

    def n_loader(self, a, p, scope):
        for k in ("workers", "prefetch", "batches"):
            self.expr(a[k], p + [k], scope)
            self.typed(a[k], p + [k], scope)
        self.declared_outside_forks("loader", p)
        scope.channels.add(a["name"])
        varies = self.varies(a["batches"], scope)
        outer, self.loader = self.loader, (a["name"], p[:-2])
        self.fork_body(a["body"], p + ["body"], scope.with_index(a["index"], True, p if varies else None).forked())
        self.loader = outer

    # V6: the kinds that draw (keyed on the enclosing indices), and those fixed for an actor
    DRAWS = {"draw", "consume", "pick", "uniform", "uniform64", "normal", "lognormal", "empirical",
             "zipf", "hotset", "mixture"}
    INVARIANT = {"param", "actor", "len", "sum", "count", "dirs", "inventory"}

    def varies(self, e, scope):
        """V6: whether an expression, distribution, or handle can take another value at another
        iteration of an enclosing frame: it names a loop index (or `at`), a binding that varies,
        or draws inside a frame (a draw is keyed on the enclosing indices). Parameters and the
        actor number are fixed for an actor's walk."""
        if isinstance(e, list):
            return any(self.varies(x, scope) for x in e)
        if not isinstance(e, dict):
            return False
        k, a = next(iter(e.items()))
        if k in ("index", "at", "published", "entry", "prev", "now", "demand_now", "cached", "used", "entries", "victim", "member", "clock", "word", "field"):
            return True
        if k == "fresh":                     # new blocks at every position, as a draw
            return bool(scope.indices) or self.varies(a, scope)
        if k in ("shared", "chunk_key"):
            return any(self.varies(v, scope) for v in a.values())
        if k == "permute":
            return any(self.varies(a[f], scope) for f in ("n", "seed", "at"))
        if k == "table":
            return any(self.varies(x, scope) for x in table_parts(a))
        if k == "name_matches":
            return self.varies(a["of"], scope)
        if k == "ref":
            return scope.is_varying(a)
        if k in self.DRAWS:
            return bool(scope.indices)
        if k == "len" and a in scope.taken:
            return True
        if k in ("run", "below"):
            return True
        if k in self.INVARIANT:
            return False
        if k == "elem":
            return a["array"] in scope.taken or self.varies(a["index"], scope)
        if k in ("file", "dir", "unit", "column", "cond"):
            return any(self.varies(v, scope) for v in a.values())
        if k == "object":
            return any(self.varies(v, scope) for v in a["fields"].values())
        return self.varies(a, scope)

    def fork_body(self, nodes, path, scope):
        outer, self.fork_opens = self.fork_opens, []
        self.body(nodes, path, scope)
        self.fork_opens = outer

    def n_channel(self, a, p, scope):
        self.expr(a["capacity"], p + ["capacity"], scope)
        self.typed(a["capacity"], p + ["capacity"], scope)
        self.declared_outside_forks("channel", p)
        scope.channels.add(a["name"])

    def n_put(self, a, p, scope):
        if a["channel"] not in scope.channels:
            self.err(p, f"channel `{a['channel']}` not declared")
        self.used_by_workers("put", a["channel"], p)
        self.expr(a["seq"], p + ["seq"], scope)
        self.typed(a["seq"], p + ["seq"], scope)

    def n_take(self, a, p, scope):
        if a["channel"] not in scope.channels:
            self.err(p, f"channel `{a['channel']}` not declared")
        self.used_by_workers("take", a["channel"], p)

    def n_barrier(self, a, p, scope):
        pass

    def n_compute(self, a, p, scope):
        self.expr(a["ns"], p + ["ns"], scope)
        self.typed(a["ns"], p + ["ns"], scope)
        # contract 0.37: in a timeline the demand part moves the demand clock, so it is the
        # demand's; what follows the run goes in `recompute`; as the runner's
        if self.timeline is not None:
            what = fed_read(a["ns"], self.fed)
            if what:
                self.err(p + ["ns"], f"reads {what}, which follows the run: a `compute`'s `ns` in a timeline is its demand part, the same for every system under test; what follows the run is its `recompute` (V41)")
            if self.fed_by and (type(a["ns"]) is not int or a["ns"] != 0):
                self.err(p, f"under a condition, bound, or width that reads {self.fed_by}, which follows the run: a `compute`'s `ns` in a timeline is its demand part, the same for every system under test; one of `ns` 0 with a `recompute` may stand there (V41)")
        if "recompute" in a:
            if self.timeline is None:
                self.err(p + ["recompute"], "recompute: outside a timeline, where no clock is the demand's (V41)")
            self.expr(a["recompute"], p + ["recompute"], scope)
            self.typed(a["recompute"], p + ["recompute"], scope)

    def n_cond(self, a, p, scope):
        self.expr(a["if"], p + ["if"], scope)
        self.typed(a["if"], p + ["if"], scope, "a condition", self.NOT_CONDITION)
        outer = self.under_fed(a["if"])
        before = self.walked
        self.body(a["then"], p + ["then"], scope)
        after, self.walked = self.walked, before
        if "else" in a:
            self.body(a["else"], p + ["else"], scope)
        self.walked |= after
        self.fed_by = outer

    def under_fed(self, *exprs):
        """V37, V41: enter a statement whose condition, bounds, or width `exprs` are: when one
        follows the run, so does how often what is in it is walked (`fed_by`). What to put back
        after it. As the runner's `under_fed`."""
        outer = self.fed_by
        if self.timeline_order == "run" and outer is None:
            self.fed_by = next((w for w in (fed_read(e, self.fed) for e in exprs) if w), None)
        return outer

    def n_phase(self, a, p, scope):
        self.expr(a["name"], p + ["name"], scope)
        self.typed(a["name"], p + ["name"], scope, "an integer or a string", self.NOT_NAME)
        self.body(a["body"], p + ["body"], scope)

    def reads_state(self, what, p):
        """V35, V36 (contract 0.22): `published` and `entry` read the timeline's log, which a
        body that only issues ops does not: its lane steps after the lane that evicted or
        submitted, so what it would read is the planner's order, not the abstract's."""
        if self.op_body:
            self.err(p, f"{what}: in {self.op_body[0]}, which reads no state of its timeline ({self.op_body[1]})")

    def n_submit(self, a, p, scope):
        """V36: a `submit` names workers of its timeline; its body only issues ops; with `join`
        (contract 0.26) it is in a span, which waits for it."""
        if a.get("join") and self.timeline is not None and self.span is None:
            self.err(p, "submit: `join` outside a measured group, which is what waits for the body (V36)")
        if self.timeline is None:
            self.err(p, "submit: outside a timeline, where nothing is planned (V36)")
        elif a["workers"] not in self.workers:
            self.err(p, f"submit: timeline `{self.timeline[0]}` declares no workers `{a['workers']}` (V36)")
        bans = []
        evict_bans(a["body"], p + ["body"], bans)
        for bp, what in bans:
            self.err(bp, f"a `{what}` in a `submit` body, which only issues its ops on a worker lane (V36)")
        outer, self.span = self.span, None
        self.op_body = ("a `submit` body", "V36")
        self.body(a["body"], p + ["body"], scope)
        self.op_body = None
        self.span = outer

    def n_answered(self, a, p, scope):
        """V39 (contract 0.34): an `answered` runs its body once a key on workers of its
        timeline, whose order follows the run, in a `span`, which waits for the bodies as a
        joined `submit`'s; the body issues at least one answering op (one with `expect`) and
        only ops; `plan` an array a `holds`, a `set`, or an `answered` bound; `bind` an array,
        fed (V37). As the runner's `Node::Answered`."""
        if self.timeline is None:
            self.err(p, "answered: outside a timeline, where nothing is planned (V39)")
        else:
            t = self.timeline[0]
            if self.timeline_order != "run":
                self.err(p, f"answered: in timeline `{t}`, whose order is the plan's: no run answers it (V39)")
            if a["workers"] not in self.workers:
                self.err(p, f"answered: timeline `{t}` declares no workers `{a['workers']}` (V39)")
            if self.span is None:
                self.err(p, "answered: outside a measured group, which is what waits for its bodies (V39)")
        if "plan" in a and a["plan"] not in scope.sets:
            self.err(p + ["plan"], f"answered: `plan` `{a['plan']}` is no array a `holds`, a `set`, or an `answered` bound before it (V39)")
        for k in ("from", "count"):
            if k in a:
                self.expr(a[k], p + [k], scope)
                self.typed(a[k], p + [k], scope)
        if not expects(a["body"]):
            self.err(p, "answered: its body declares no answering op, one with `expect` (V39)")
        bans = []
        evict_bans(a["body"], p + ["body"], bans)
        for bp, what in bans:
            self.err(bp, f"a `{what}` in an `answered` body, which only issues its ops on a worker lane (V39)")
        outer, self.span = self.span, None
        self.op_body = ("an `answered` body", "V39")
        nonneg = "from" not in a or self.at_least(a["from"], 0, scope)
        self.body(a["body"], p + ["body"], scope.with_index(a["index"], nonneg, None))
        self.op_body = None
        self.span = outer
        self.set_bind("answered", a, p, scope)

    def n_answer(self, a, p, scope):
        """V39 (contract 0.34): an `answer` issues one op that declares `expect`, in a timeline
        whose order follows the run, and walks `then` when the op's answer is an error `match`
        names, each one the op expects, `else` otherwise, both holding only ops; `plan`, in a
        walk nobody feeds, whether it matches. As the runner's `Node::Answer`."""
        if self.timeline is None:
            self.err(p, "answer: outside a timeline, where nothing is planned (V39)")
        elif self.timeline_order != "run":
            self.err(p, f"answer: in timeline `{self.timeline[0]}`, whose order is the plan's: no run answers it (V39)")
        op, opp = a["op"], p + ["op"]
        okind, oa = next(iter(op.items()))
        if okind in CONTROL:
            self.err(opp, f"answer: `op` is a `{okind}`, not one op (V39)")
        else:
            if okind in ("read", "write") and "repeat" in oa:
                self.err(opp, f"answer: `op` is a `{okind}` of many ops, not one (V39)")
            expected = oa.get("expect") or []
            if not a["match"]["errno"]:
                self.err(p + ["match"], "answer: `match` names no error (V39)")
            for e in a["match"]["errno"]:
                if e not in expected:
                    self.err(p + ["match"], f"answer: `match` names {e}, which its `op` does not expect (V39)")
            self.body([op], opp, scope)
        self.expr(a["plan"], p + ["plan"], scope)
        self.typed(a["plan"], p + ["plan"], scope, "a condition", self.NOT_CONDITION)
        for k in ("then", "else"):
            bans = []
            evict_bans(a.get(k, []), p + [k], bans)
            for bp, what in bans:
                self.err(bp, f"a `{what}` in an `answer`'s `{k}`, which only issues ops (V39)")
            self.body(a.get(k, []), p + [k], scope)

    def n_keep(self, a, p, scope):
        """V39 (contract 0.34): a `keep` stands in a cache's `on_evict` body, whose victim it keeps.
        As the runner's `Node::Keep`."""
        if not self.in_on_evict:
            self.err(p, "keep: outside a cache's `on_evict` body, where there is no victim to keep (V39)")

    def n_span(self, a, p, scope):
        """V36: a `span`, not in another. In a timeline it holds nothing planned, and the staging
        its reads draw on (contract 0.21) is its timeline's workers. Outside one (contract 0.24)
        it takes no staging and holds no compute and no wait on another actor."""
        if self.timeline is None:
            if "staging" in a:
                self.err(p, f"measured group `{a['name']}`: `staging` names a timeline's workers, and no timeline encloses it (V36)")
        elif "staging" in a and a["staging"] not in self.workers:
            self.err(p, f"measured group `{a['name']}`: timeline `{self.timeline[0]}` declares no workers `{a['staging']}` (V36)")
        # contract 0.39: a keyed measured group's instances on a lane are one by `key`, the one
        # whose `close` holds ending it; both the demand's, read where it begins; as the runner's
        if "key" in a and "close" in a:
            if self.timeline is None:
                self.err(p, f"measured group `{a['name']}`: `key` and `close` outside a timeline, whose lanes alone make one instance of several (V43)")
            self.expr(a["key"], p + ["key"], scope)
            self.typed(a["key"], p + ["key"], scope)
            self.expr(a["close"], p + ["close"], scope)
            self.typed(a["close"], p + ["close"], scope, "a condition", self.NOT_CONDITION)
            for k in ("key", "close"):
                what = fed_read(a[k], self.fed)
                if what:
                    self.err(p + [k], f"reads {what}, which follows the run: a measured group's `{k}` says which requests are one, the demand's, the same for every system under test (V43)")
        elif "key" in a or "close" in a:
            self.err(p, f"measured group `{a['name']}`: `key` and `close` go together: the instances of one key are one until the one that closes it (V43)")
        bans = []
        if self.timeline is None:
            span_bans_outside(a["body"], p + ["body"], bans)
            for bp, what in bans:
                self.err(bp, f"a `{what}` in measured group `{a['name']}`: outside a timeline it measures its own ops and a joined "
                             "`parallel`'s, never compute or a wait on another actor (V36)")
        else:
            span_bans(a["body"], p + ["body"], bans)
            for bp, what in bans:
                self.err(bp, f"a `{what}` in measured group `{a['name']}`: it measures a lane's own time, never a fork of it (V36)")
        outer, self.span = self.span, a["name"]
        self.body_into(a["body"], p + ["body"], scope)
        self.span = outer
        # an `answered` stands in the span's body and binds where the span stands (V39)
        for i, node in enumerate(a["body"]):
            kind, b = next(iter(node.items()))
            if kind == "answered":
                scope.arrays.add(b["bind"])
                scope.taken.add(b["bind"])
                scope.sets.add(b["bind"])
            else:
                for dp in nested_answered([node], p + ["body"], i):
                    self.err(dp, f"answered: in a loop or a condition of measured group `{a['name']}`; it stands in the group's body, "
                             "and binds where the group stands (V39)")

    def n_trace(self, a, p, scope):
        self.traces = True

    def n_timeline(self, a, p, scope):
        if self.timeline is not None:
            self.err(p, f"a timeline inside timeline `{self.timeline[0]}`: lanes are planned in one timeline at a time (V30)")
            return
        # a run numbers an actor's lanes once, and ends each once
        if self.loops or self.fork_opens is not None:
            self.err(p, "a timeline in a `loop`, a `parallel`, or a `loader`: an actor walks one timeline, once (V30)")
        elif self.walked:
            self.err(p, "a second timeline in one actor: an actor walks one timeline, once (V30)")
        self.walked = True
        for k in ("history", "warmup", "measured"):
            if k not in a.get("window", {}):
                continue
            e = a["window"][k]
            r = plan_reads(e, None)
            if r:
                self.err(p + ["window", k], f"its window's `{k}` reads `{r}`; it reads only parameters and literals (V41)")
                continue
            self.expr(e, p + ["window", k], scope)
            self.typed(e, p + ["window", k], scope)
        self.caches = {}
        on_evict = []
        # declared to the timeline's body only once every one is checked: a capacity or an order
        # reads no cache, and a rule its own alone
        declared = {}
        for i, t in enumerate(a.get("caches", [])):
            tp = p + ["caches", i]
            if t["name"] in declared:
                self.err(tp, f"cache `{t['name']}` declared twice (V33)")
                continue
            if "capacity" not in t:
                if "order" in t:
                    self.err(tp, f"cache `{t['name']}`: an `order` with no `capacity`, so nothing is ever evicted (V33)")
                if t.get("full", "skip") != "skip":
                    self.err(tp, f"cache `{t['name']}`: `full` `{t['full']}` with no `capacity`, so it is never full (V33)")
            if t.get("order") == []:
                self.err(tp + ["order"], f"cache `{t['name']}`: an empty `order` (V33)")
            if "capacity" in t:
                self.expr(t["capacity"], tp + ["capacity"], scope)
                self.typed(t["capacity"], tp + ["capacity"], scope)
            if "count" in t:
                bad = plan_reads(t["count"], None)
                if bad:
                    self.err(tp + ["count"], f"cache `{t['name']}`: its `count` reads `{bad}`; a count reads only parameters and literals (V33)")
                else:
                    self.expr(t["count"], tp + ["count"], scope)
                    self.typed(t["count"], tp + ["count"], scope)
                    self.at_most(t["count"], tp + ["count"], MAX_MEMBERS,
                                 lambda n: f"cache `{t['name']}`: count {n}, past the {MAX_MEMBERS} a timeline may have")
            for o, e in enumerate(t.get("order", [])):
                op = tp + ["order", o]
                bad = order_reads(e)
                if bad:
                    self.err(op, f"cache `{t['name']}`: its `order` reads `{bad}`; an order reads only parameters, literals, and `cached` (V33)")
                    continue
                self.in_order = True
                self.expr(e, op, scope)
                self.in_order = False
                self.typed(e, op, scope)
            if "evict" in t:
                ev, ep = t["evict"], tp + ["evict"]
                if "capacity" not in t:
                    self.err(tp, f"cache `{t['name']}`: `evict` with no `capacity` (V33)")
                if "order" not in t:
                    self.err(tp, f"cache `{t['name']}`: `evict` with no `order`, so it has no victims (V33)")
                if t.get("full") == "wait":
                    self.err(tp, f"cache `{t['name']}`: `evict` with `full` `wait`; a timed cache's room comes at its ticks, not at a release (V33)")
                for k, also in (("every", None), ("when", "used"), ("count", "used")):
                    bad = plan_reads(ev[k], also)
                    if bad:
                        what = "parameters, literals, and its own `used` and `entries`" if also else "parameters and literals"
                        self.err(ep + [k], f"cache `{t['name']}`: its `evict` `{k}` reads `{bad}`; it reads only {what} (V33)")
                        continue
                    self.in_evict = t["name"]
                    self.expr(ev[k], ep + [k], scope)
                    self.in_evict = None
                    if k == "when":
                        self.typed(ev[k], ep + [k], scope, "a condition", self.NOT_CONDITION)
                    else:
                        self.typed(ev[k], ep + [k], scope)
            if "on_evict" in t:
                oe, op = t["on_evict"], tp + ["on_evict"]
                if "order" not in t:
                    self.err(tp, f"cache `{t['name']}`: `on_evict` with no `order`, so nothing is evicted (V35)")
                bad = plan_reads(oe["lanes"], None)
                if bad:
                    self.err(op + ["lanes"], f"cache `{t['name']}`: its `on_evict` `lanes` reads `{bad}`; it reads only parameters and literals (V35)")
                else:
                    self.expr(oe["lanes"], op + ["lanes"], scope)
                    self.typed(oe["lanes"], op + ["lanes"], scope)
                bans = []
                evict_bans(oe["body"], op + ["body"], bans)
                for bp, what in bans:
                    self.err(bp, f"a `{what}` in an `on_evict` body, which only issues the victim's ops at its tick (V35)")
                if "evict" not in t and _any_node({"actors": {"x": {"body": oe["body"]}}}, lambda k, x: k == "keep"):
                    self.err(op, f"cache `{t['name']}`: a `keep` in its `on_evict` body, and no timed `evict` to take the victim again (V39)")
                on_evict.append((oe["body"], op + ["body"]))
            declared[t["name"]] = (t.get("unit", "entries"), t.get("full", "skip"))
        self.caches = declared
        self.resources = set()
        for i, r in enumerate(a.get("resources", [])):
            rp = p + ["resources", i]
            if r["name"] in self.resources:
                self.err(rp, f"resource `{r['name']}` declared twice (V34)")
            self.resources.add(r["name"])
            self.expr(r["capacity"], rp + ["capacity"], scope)
            self.typed(r["capacity"], rp + ["capacity"], scope)
            if "count" in r:
                bad = plan_reads(r["count"], None)
                if bad:
                    self.err(rp + ["count"], f"resource `{r['name']}`: its `count` reads `{bad}`; a count reads only parameters and literals (V34)")
                else:
                    self.expr(r["count"], rp + ["count"], scope)
                    self.typed(r["count"], rp + ["count"], scope)
                    self.at_most(r["count"], rp + ["count"], MAX_MEMBERS,
                                 lambda n: f"resource `{r['name']}`: count {n}, past the {MAX_MEMBERS} a timeline may have")
        self.workers = set()
        for i, w in enumerate(a.get("workers", [])):
            wp = p + ["workers", i]
            if w["name"] in self.workers:
                self.err(wp, f"workers `{w['name']}` declared twice (V36)")
            self.workers.add(w["name"])
            for k in ("lanes", "staging"):
                bad = plan_reads(w[k], None)
                if bad:
                    self.err(wp + [k], f"workers `{w['name']}`: its `{k}` reads `{bad}`; it reads only parameters and literals (V36)")
                    continue
                self.expr(w[k], wp + [k], scope)
                self.typed(w[k], wp + [k], scope)
        keys = set()
        publishes(a["body"], a["name"], keys)
        self.holds = set()
        holds(a["body"], self.holds)
        self.fed = fed_names(a["body"])
        self.timeline = (a["name"], keys)
        self.timeline_order = a.get("order", "plan")
        # an eviction body sees what the timeline sees where it stands, and `victim`
        for b, bp in on_evict:
            self.in_on_evict, self.op_body = True, ("an `on_evict` body", "V35")
            self.fork_body(b, bp, scope.child().forked())
            self.in_on_evict, self.op_body = False, None
        # V24: a lane shares the descriptors the actor opened before the timeline (2026-12-30)
        self.fork_body(a["body"], p + ["body"], scope.child().forked())
        self.timeline = None
        self.timeline_order = None
        self.fed = set()
        self.caches = {}
        self.resources = set()
        self.holds = set()
        self.workers = set()

    def n_acquire(self, a, p, scope):
        """V34: an `acquire` names a resource its timeline declares, `n` an integer."""
        if self.timeline is None:
            self.err(p, "acquire: outside a timeline, where nothing is planned (V34)")
        elif a["resource"] not in self.resources:
            self.err(p, f"acquire: no timeline declares resource `{a['resource']}` around it (V34)")
        self.member_index(a, p, scope)
        self.expr(a["n"], p + ["n"], scope)
        self.typed(a["n"], p + ["n"], scope)

    def n_release(self, a, p, scope):
        """V34: a `release` names a hold an `acquire` or `store` of its timeline takes."""
        if self.timeline is None:
            self.err(p, "release: outside a timeline, where nothing is planned (V34)")
        elif a["hold"] not in self.holds:
            self.err(p, f"release: no `acquire` or `store` of timeline `{self.timeline[0]}` holds `{a['hold']}` (V34)")

    def member_index(self, a, p, scope):
        """A statement's member `index` (contract 0.31): an integer. As the runner's `member_index`."""
        if "index" in a:
            self.expr(a["index"], p + ["index"], scope)
            self.typed(a["index"], p + ["index"], scope)

    def keys_stmt(self, what, a, p, scope):
        """V33 (contract 0.23): a `holds`, `touch`, or `store` names a cache of its timeline (one
        layer since contract 0.29) and acts on a key range: `from` and `count` integers, `key`
        an integer read with the range's `index` in scope, as an `array`'s value is. The
        cache's unit and `full`, when it is declared. As the runner's `keys_stmt`."""
        cache = a["cache"]
        found = self.caches.get(cache)
        if found is None:
            self.err(p, f"{what}: no timeline declares cache `{cache}` around it (V33)")
        self.member_index(a, p, scope)
        keys, kp = a["keys"], p + ["keys"]
        for k in ("from", "count"):
            if k in keys:
                self.expr(keys[k], kp + [k], scope)
                self.typed(keys[k], kp + [k], scope)
        self.at_most(keys["count"], kp + ["count"], MAX_ITEMS,
                     lambda n: f"{what}: count {n}, past the {MAX_ITEMS} a key range may have")
        nonneg = "from" not in keys or self.at_least(keys["from"], 0, scope)
        inner = scope.with_index(keys["index"], nonneg, None)
        self.expr(keys["key"], kp + ["key"], inner)
        self.typed(keys["key"], kp + ["key"], inner)
        return found

    def set_bind(self, what, a, p, scope):
        """The array a `holds` or a `set` binds (contract 0.28): a name no parameter has, an array
        that varies with what the caches hold, as a store's `taken`. As the runner's `set_bind`."""
        bind = a["bind"]
        if bind in self.params:
            self.err(p + ["bind"], f"{what}: `bind` `{bind}` has the name of a parameter, which `elem` and `len` also read (V32)")
        scope.arrays.add(bind)
        scope.taken.add(bind)
        scope.sets.add(bind)

    def n_holds(self, a, p, scope):
        """V33 (contract 0.28): every index of a key range a cache holds. As the runner's `Node::Holds`."""
        self.keys_stmt("holds", a, p, scope)
        self.set_bind("holds", a, p, scope)

    def n_set(self, a, p, scope):
        """V33 (contract 0.28): arrays a `holds` or a `set` bound, combined. As the runner's `Node::Set`."""
        if a["op"] not in ("union", "intersect", "minus"):
            self.err(p, f"set: `op` `{a['op']}` is not `union`, `intersect`, or `minus` (V33)")
        if len(a["of"]) < 2:
            self.err(p, f"set: `of` names {len(a['of'])} array; an operation is over two or more (V33)")
        for name in dict.fromkeys(a["of"]):
            if name not in scope.sets:
                self.err(p, f"set: `{name}` is no array a `holds` or a `set` bound before it (V33)")
        self.set_bind("set", a, p, scope)

    def n_touch(self, a, p, scope):
        self.keys_stmt("touch", a, p, scope)

    def n_store(self, a, p, scope):
        cache = a["cache"]
        touch = a.get("present") == "touch"
        if "taken" in a and a["taken"] in self.params:
            self.err(p + ["taken"], f"store: `taken` `{a['taken']}` has the name of a parameter, which `elem` and `len` also read (V32)")
        found = self.keys_stmt("store", a, p, scope)
        if found is not None:
            unit, full = found
            if unit == "bytes" and "size" not in a:
                self.err(p, f"store: cache `{cache}` counts bytes, so the store needs a `size` (V33)")
            if unit == "entries" and "size" in a:
                self.err(p, f"store: cache `{cache}` counts entries, so the store takes no `size` (V33)")
            if full == "wait" and not touch:
                self.err(p, f"store: cache `{cache}` waits when full, which only a store of `present: touch` decides before it changes anything (V33)")
        if "hold" in a and not touch:
            self.err(p, f"store: `hold` `{a['hold']}` holds what a store of `present: touch` touches and stores, and this one is not (V34)")
        if "size" in a:
            self.expr(a["size"], p + ["size"], scope)
            self.typed(a["size"], p + ["size"], scope)
        if "found" in a:
            scope.bind(a["found"], 0, True, "int")
            scope.unpositional[a["found"]] = "V33"
        if "taken" in a:
            scope.arrays.add(a["taken"])
            scope.taken.add(a["taken"])

    def seq_arg(self, e, what, p, scope):
        """V33: an operand a `seq` is read from is one where the document shows its kind."""
        k = self.kind(e, scope)
        if k is not None and k != "seq":
            self.err(p, f"{what}: expected a seq, got {k} (V33)")

    def in_timeline(self, name, what, p):
        """V30: a `publish`, `published`, or `entry` names the timeline it is in."""
        if self.timeline is not None and self.timeline[0] == name:
            return True
        self.err(p, f"{what}: no timeline `{name}` encloses it (V30)")
        return False

    def n_publish(self, a, p, scope):
        self.in_timeline(a["timeline"], "publish", p)
        if "group" in a:                         # contract 0.17
            self.expr(a["group"], p + ["group"], scope)
            self.typed(a["group"], p + ["group"], scope)
        for k, e in a["values"].items():
            self.expr(e, p + ["values", k], scope)

    def n_count(self, a, p, scope):
        """V44 (contract 0.39): a count of what the run did, a timeline's alone (its judged window
        by the lane's demand clock). As the runner's `Node::Count`; a name that is no identifier
        is the schema's."""
        if self.timeline is None:
            self.err(p, f"count `{a['name']}` outside a timeline: a count is a timeline's, judged by its lanes' demand clock (V44)")
        self.expr(a["n"], p + ["n"], scope)
        self.typed(a["n"], p + ["n"], scope)

    def n_emit(self, a, p, scope):
        """An `emit`'s value is an integer (V27); what clock it may read is V46's, judged over the
        document. As the runner's `Node::Emit`; a name that is no identifier is the schema's."""
        self.expr(a["value"], p + ["value"], scope)
        self.typed(a["value"], p + ["value"], scope)

    def n_demand(self, a, p, scope):
        if self.timeline is None:
            self.err(p, "demand: outside a timeline, where no order follows the run (V37)")
        if self.fed_by:
            self.err(p, f"under a condition, bound, or width that reads {self.fed_by}, which follows the run: a `demand` is the same for every system under test (V37)")
        for k, e in sorted(a["values"].items()):
            self.expr(e, p + ["values", k], scope)
            self.typed(e, p + ["values", k], scope)
            what = fed_read(e, self.fed)
            if what:
                self.err(p + ["values", k], f"reads {what}, which follows the run: a `demand` is the same for every system under test (V37)")

    def n_array(self, a, p, scope):
        name = a["name"]
        if self.loops:
            self.err(p, f"array `{name}` inside a loop: its values are computed once, where it stands, and a loop would compute them again each iteration (V32)")
        if name in self.params:
            self.err(p + ["name"], f"array `{name}` has the name of a parameter, which `elem` and `len` also read (V32)")
        self.expr(a["count"], p + ["count"], scope)
        self.typed(a["count"], p + ["count"], scope)
        self.at_most(a["count"], p + ["count"], MAX_ITEMS,
                     lambda n: f"array `{name}`: count {n}, past the {MAX_ITEMS} an array may have")
        self.expr(a["value"], p + ["value"], scope.with_index(a["index"], True, None))
        scope.arrays.add(name)

    def n_op(self, a, p, scope):
        kind = p[-1]
        for key in ("file", "dir", "from", "to"):
            if key in a:
                self.handle(a[key], p + [key], scope)
        for key in ("len", "offset"):
            if key in a:
                self.expr(a[key], p + [key], scope)
                self.typed(a[key], p + [key], scope)
        rep = a.get("repeat")
        # the one word each takes: a read to the file's end, a readdir to the listing's (RC5: any op's, before)
        if rep is not None and (kind, rep) not in (("read", "until_eof"), ("readdir", "until_end")):
            self.expr(rep, p + ["repeat"], scope)
            self.typed(rep, p + ["repeat"], scope)
        if kind == "write":
            self.note_write(a["file"], scope)
        # V24: a sub-actor shares the descriptors it inherits, and with them the kernel's file
        # position, so an op at that position on one is timing-dependent
        if self.fork_opens is not None:
            if kind == "open":
                self.fork_opens.append(json.dumps(a["file"], sort_keys=True))
            elif (kind in ("read", "write") and "offset" not in a) or kind in ("lseek", "readdir"):
                key = "dir" if kind == "readdir" else "file"
                if json.dumps(a[key], sort_keys=True) not in self.fork_opens:
                    if kind == "readdir":
                        self.err(p + ["dir"], "readdir of a handle this `parallel`, `loader`, or `timeline` body did not open: its sub-actors or lanes share the descriptor and its position, so which of them listed the entries would depend on timing; open the directory in the body (V24)")
                    else:
                        self.err(p + ["file"], f"{kind} that uses the file position of a handle this `parallel`, `loader`, or `timeline` body did not open: its sub-actors or lanes share the descriptor and its position, so the offsets would depend on timing; give an `offset`, or open the handle in the body (V24)")
        if kind == "read" and rep == "until_eof":
            self.check_until_eof(a["file"], p, scope)
        # V50: a mode access(2) takes, F_OK alone or some of the permissions, each once
        if kind == "access":
            mode = a["mode"]
            if not mode:
                self.err(p + ["mode"], "an empty mode: F_OK, or some of R_OK, W_OK, X_OK (V50)")
            elif "F_OK" in mode and len(mode) > 1:
                self.err(p + ["mode"], "F_OK with a permission: F_OK stands alone (V50)")
            for i, m in enumerate(mode):
                if m in mode[:i]:
                    self.err(p + ["mode"], f"duplicate mode {m} (V50)")
        # V29: a mode `fallocate(2)` takes, never one the kernel would refuse at the run
        if kind == "fallocate" and a.get("mode"):
            why = falloc_refused(a["mode"])
            if why:
                self.err(p + ["mode"], f"{why} (V29)")
        # an open's own O_DIRECT, which a mapping cannot carry out, as `cache: direct` is refused under `mmap`
        if kind == "open" and "DIRECT" in a["flags"] and self.ast.get("posix") == "mmap":
            self.err(p + ["flags"], "open with DIRECT under `mmap`: its reads are page faults on a mapping, through the page cache")
        # V12: datasets are read-only
        if kind in MUTATING_OPS or kind in ("rename", "mkdir", "rmdir"):
            for key in ("file", "dir", "from", "to"):
                if key in a and self.dataset_of(a[key], scope):
                    self.err(p + [key], f"{kind} on dataset `{self.dataset_of(a[key], scope)}`: datasets are read-only (V12)")
        if kind == "open" and set(a["flags"]) & WRITE_FLAGS and self.dataset_of(a["file"], scope):
            self.err(p + ["flags"], f"open for writing on dataset `{self.dataset_of(a['file'], scope)}`: datasets are read-only (V12)")
        # V14: input namespaces are read-only
        if kind in MUTATING_OPS or kind in ("rename", "mkdir", "rmdir"):
            for key in ("file", "dir", "from", "to"):
                if key in a:
                    ns = self.input_namespace_of(a[key], scope)
                    if ns:
                        self.err(p + [key], f"{kind} on input namespace `{ns}`: input namespaces are read-only (V14)")
        if kind == "open" and set(a["flags"]) & WRITE_FLAGS and self.input_namespace_of(a["file"], scope):
            self.err(p + ["flags"], f"open for writing on input namespace `{self.input_namespace_of(a['file'], scope)}`: input namespaces are read-only (V14)")
        # V18: an object in an object store is written once, in order from 0, by one upload
        v18 = None
        if kind == "open":
            bad = [f for f in a["flags"] if f in ("APPEND", "RDWR", "EXCL")]
            if bad:
                v18 = ("flags", f"open with {bad[0]}")
            elif "WRONLY" not in a["flags"]:
                # an upload is begun by WRONLY alone: CREAT or TRUNC on a read-only handle
                # would make or empty an object the handle never writes
                bad = [f for f in a["flags"] if f in ("CREAT", "TRUNC")]
                if bad:
                    v18 = ("flags", f"open with {bad[0]} without WRONLY")
        elif kind in ("truncate", "ftruncate", "fallocate"):
            v18 = ("file", kind)
        if v18:
            ns = self.object_store_namespace(a["file"], scope)
            if ns:
                why = "an object is made only by the upload an open with WRONLY begins, and a read-only handle writes none" if v18[1].endswith("without WRONLY") else f"an object is written once, in order from 0, and has no {v18[1]}"
                self.err(p + [v18[0]], f"{v18[1]} on namespace `{ns}`, declared `protocol: s3`: {why} (V18)")

    def object_store_namespace(self, h, scope):
        """Namespace name if the handle is (a binding to) an object of a namespace declared `protocol: s3`."""
        ns = self.object_namespace(h, scope) if isinstance(h, dict) else None
        if ns and self.namespaces.get(ns, {}).get("protocol") == "s3":
            return ns
        return None

    def input_namespace_of(self, h, scope):
        """Namespace name if the handle is (a binding that may be) an object of an `input` namespace."""
        if not isinstance(h, dict) or len(h) != 1:
            return None
        k, a = next(iter(h.items()))
        if k == "ref":
            return scope.reads_of(a)[1]
        if k == "object" and self.namespaces.get(a["namespace"], {}).get("input"):
            return a["namespace"]
        return None

    def dataset_of(self, h, scope):
        """Dataset name if the handle is (a binding that may be) a dataset file, dir, sample,
        region, or chunk."""
        if not isinstance(h, dict) or len(h) != 1:
            return None
        k, a = next(iter(h.items()))
        if k == "ref":
            return scope.reads_of(a)[0]
        if k == "file":
            return a["dataset"] if "dataset" in a else self.dataset_of(a["of"], scope)
        if k in ("dir",):
            return a["dataset"]
        if k in ("consume", "inventory"):
            return a
        if k == "pick":
            return a["dataset"]
        if k in ("unit", "column"):
            return self.dataset_of(a["of"], scope)
        return None

    def may_name(self, v, scope):
        """V12, V14: the dataset and the `input` namespace a `let` value may name, so a write
        through the binding is refused if any handle it may hold is read-only: a handle, an
        alias or an `at` of a binding by what that binding may name, a `cond` by either arm, the
        `then` arm's first (RC1 review: a handle chosen by `cond` from a dataset handle was
        written through unrefused). As the runner's `may_name`."""
        if not isinstance(v, dict) or len(v) != 1:
            return (None, None)
        k, a = next(iter(v.items()))
        if k == "cond":
            t, e = self.may_name(a["then"], scope), self.may_name(a["else"], scope)
            return (t[0] or e[0], t[1] or e[1])
        if k == "table":
            ds = ns = None
            for v in (a.get("values") or []) + ([a["else"]] if "else" in a else []):
                m = self.may_name(v, scope)
                ds, ns = ds or m[0], ns or m[1]
            return (ds, ns)
        if k == "at":
            return (None, None) if a["ref"] in scope.forward else scope.reads_of(a["ref"])
        return (self.dataset_of(v, scope), self.input_namespace_of(v, scope))

    def nameless(self, v, scope, seen):
        """V51: what a value may hold that has no path of its own to test, or None: a handle, a
        binding by what it is bound to (RC2: a directory passed through a `let`), a `cond` or a
        `table` by any arm. `seen` ends a binding made of itself. As the runner's `nameless`."""
        if not isinstance(v, dict) or len(v) != 1:
            return None
        k, a = next(iter(v.items()))
        name = a if k == "ref" else a["ref"] if k == "at" else None
        if name is not None:
            if name in seen:
                return None
            seen.add(name)
            return self.nameless(scope.lookup(name), scope, seen)
        arms = ([a["then"], a["else"]] if k == "cond" else
                (a.get("values") or []) + ([a["else"]] if "else" in a else []) if k == "table" else [])
        for arm in arms:
            bad = self.nameless(arm, scope, seen)
            if bad:
                return bad
        return {"dir": "a directory of a dataset", "inventory": "an inventory", "unit": "a unit", "column": "a column"}.get(k)

    # ---- the as_written rule (ABSTRACTS.md §9.7) ----
    def object_namespace(self, h, scope):
        """Namespace name if the handle is (a binding to) a namespace object, else None."""
        if "ref" in h:
            # what an alias names is bound in its place (`n_let`): a `ref` left is of no binding
            # in scope, itself among them (RC2: `let f = f` then a write of `f` never returned)
            v = scope.lookup(h["ref"])
            return self.object_namespace(v, scope) if isinstance(v, dict) and "ref" not in v else None
        if "object" in h:
            return h["object"]["namespace"]
        return None

    def note_write(self, h, scope):
        if "ref" in h and self.object_namespace(h, scope):
            scope.written.add(h["ref"])

    def check_until_eof(self, h, p, scope):
        ns = self.object_namespace(h, scope)
        # a namespace not declared is refused where the handle is
        if ns and self.namespaces.get(ns, {}).get("size") == "as_written":
            if not ("ref" in h and h["ref"] in scope.written):
                self.err(p, "until_eof on an as_written object needs the handle binding the "
                            "creating writes used (same position)")

    # ---- expressions ----
    def exprlike(self, v, p, scope, dist_ok, binding=None):
        if isinstance(v, dict) and len(v) == 1:
            k = next(iter(v))
            # a `ref` is an expression first, as the runner reads it
            if k in SCHEMA["$defs"]["handle"]["properties"] and k != "ref":
                return self.handle(v, p, scope)
            if k in SCHEMA["$defs"]["dist"]["properties"]:
                return self.dist(v, p, scope)
        self.expr(v, p, scope, binding)

    def dist(self, d, p, scope):
        k, a = next(iter(d.items()))
        if k == "empirical" and len(a["values"]) != len(a["weights"]):
            self.err(p, "empirical: values and weights differ in length")
        elif k == "mixture":
            for i, arm in enumerate(a):
                if arm["dist"] is not None:
                    self.distref(arm["dist"], p + [i, "dist"], scope)
        elif k == "const":
            # before the argument maps below: a `const` of an expression node is that expression
            self.expr(a, p, scope)
        elif isinstance(a, dict):
            for kk, vv in a.items():
                if isinstance(vv, (dict, list)) or kk in ("lo", "hi", "mean", "sd", "median", "min", "max"):
                    self.expr(vv, p + [kk], scope)
                if kk in ("lo", "hi", "mean", "sd", "median", "min", "max"):
                    self.typed(vv, p + [kk], scope, "an integer" if k == "uniform" else "a number")
            if k in ("normal", "lognormal"):
                # clamped to `min` and then to `max`: every draw `max`, and a `min` rule V3 would believe.
                # Compared as the runner clamps, in f64: 2^53 + 1 is not above 2^53 there.
                lo, hi = self.number(a.get("min")), self.number(a.get("max"))
                if lo is not None and hi is not None and float(lo) > float(hi):
                    self.err(p, f"{k}: min {lo} is above max {hi}")

    def distref(self, v, p, scope):
        if isinstance(v, dict) and next(iter(v)) in SCHEMA["$defs"]["dist"]["properties"]:
            self.dist(v, p, scope)
        else:
            self.expr(v, p, scope)

    def expr(self, e, p, scope, binding=None):
        if not isinstance(e, dict):
            return
        k, a = next(iter(e.items()))
        if k == "param":
            if a not in self.params and a not in RESERVED:
                self.err(p, f"unknown param `{a}`")
        elif k == "index":
            if a not in scope.indices and a not in scope.fields:
                self.err(p, f"index `{a}` not in scope")
        elif k == "ref":
            if not scope.bound(a) and a not in scope.fields:
                self.err(p, f"binding `{a}` not in scope")
        elif k == "at":
            self.at(a, p, scope, binding)
        elif k == "draw":
            self.distref(a, p, scope)
        elif k in ("elem",):
            if a["array"] in scope.arrays:
                pass
            elif a["array"] not in self.params:
                self.err(p, f"unknown parameter array `{a['array']}`")
            else:
                self.array(a["array"], "elem", p)
            self.expr(a["index"], p + ["index"], scope)
            self.typed(a["index"], p + ["index"], scope)
        elif k in ("run", "below"):
            # of an array a `holds` or a `set` bound alone (contract 0.28); as the runner's
            if a["array"] not in scope.sets:
                self.err(p, f"{k}: `{a['array']}` is no array a `holds` or a `set` bound before it (V33)")
            key = "from" if k == "run" else "bound"
            self.expr(a[key], p + [key], scope)
            self.typed(a[key], p + [key], scope)
        elif k == "now":
            if self.timeline is None:
                self.err(p, "now: outside a timeline, where nothing is planned (V30)")
        elif k == "clock":
            pass                        # where its value may go is V46's, judged over the document
        elif k == "word":
            self.err(p, "word: outside a namespace's `content` (V48)")
        elif k == "field":
            self.err(p, f"field `{a}`: outside a namespace's `content` (V48)")
        elif k == "demand_now":
            if self.timeline is None:
                self.err(p, "demand_now: outside a timeline, where nothing is planned (V41)")
            elif self.op_body:
                self.err(p, f"demand_now: in {self.op_body[0]}, a lane of ops alone with no demand clock of its own (V41)")
        elif k == "cached":
            if not self.in_order:
                self.err(p, f"cached `{a}`: outside a cache's `order` (V33)")
        elif k in ("used", "entries"):
            # a cache's fill (contract 0.29): on a lane of the timeline that declares it, at the
            # lane's planned instant, or in the cache's own `evict`; as the runner's; by name and
            # member since contract 0.31
            member = isinstance(a, dict)             # `index` is there then, a `null` too
            a, index = (a["cache"], a["index"]) if member else (a, None)
            if self.in_evict is not None:
                if a != self.in_evict:
                    self.err(p, f"{k}: cache `{a}` in the `evict` of cache `{self.in_evict}`, which reads its own alone (V33)")
                elif member:
                    self.err(p, f"{k}: an `index` in the `evict` of cache `{a}`, which reads the member it ticks (V33)")
            else:
                if member:
                    self.expr(index, p + [k, "index"], scope)
                    self.typed(index, p + [k, "index"], scope)
                if a not in self.caches:
                    self.err(p, f"{k}: no timeline declares cache `{a}` around it (V33)")
                self.reads_state(k, p)
        elif k == "victim":
            if not self.in_on_evict:
                self.err(p, "victim: outside a cache's `on_evict` body (V35)")
        elif k == "member":
            if not self.in_on_evict:
                self.err(p, "member: outside a cache's `on_evict` body (V35)")
        elif k == "published":
            self.reads_state("published", p)
            if isinstance(a, dict):              # a timeline and a group (contract 0.17)
                self.in_timeline(a["timeline"], "published", p)
                self.expr(a["group"], p + ["group"], scope)
                self.typed(a["group"], p + ["group"], scope)
            else:
                self.in_timeline(a, "published", p)
        elif k == "entry":
            self.reads_state("entry", p)
            if "group" in a:
                self.expr(a["group"], p + ["group"], scope)
                self.typed(a["group"], p + ["group"], scope)
            if self.in_timeline(a["timeline"], "entry", p) and a["key"] not in self.timeline[1]:
                self.err(p, f"entry: timeline `{a['timeline']}` publishes no `{a['key']}` (V30)")
            self.expr(a["index"], p + ["index"], scope)
            self.typed(a["index"], p + ["index"], scope)
        elif k == "prev":
            name, s, forked = a["ref"], scope, False
            if name not in scope.forward:
                while s is not None and name not in s.bindings:
                    forked = forked or s.fork
                    s = s.parent
            if s is None:
                self.err(p, f"prev: no `let` of `{name}` in scope (V31)")
            elif not s.loop_body:
                self.err(p, f"prev: `{name}` is not bound directly in a loop's body, so it has no previous iteration (V31)")
            elif forked:
                self.err(p, f"prev: `{name}` is bound in a loop outside the `parallel`, `loader`, or `timeline` it is read in, whose sub-actors have not walked that loop; bind the `prev` with a `let` before the fork and read that (V31)")
            if scope.lookup_unpositional(name) == "V33":
                self.err(p, f"prev: `{name}` is bound by a `store`, not a `let` (V31)")
            self.expr(a["init"], p + ["init"], scope)
        elif k == "fresh":
            self.expr(a, p + ["fresh"], scope)
            self.typed(a, p + ["fresh"], scope)
        elif k == "shared":
            for f in ("id", "n"):
                self.expr(a[f], p + [f], scope)
                self.typed(a[f], p + [f], scope)
        elif k == "prefix":
            self.expr(a[0], p + [0], scope)
            self.seq_arg(a[0], "prefix", p + [0], scope)
            self.expr(a[1], p + [1], scope)
            self.typed(a[1], p + [1], scope)
        elif k == "cat":
            for i, x in enumerate(a):
                self.expr(x, p + [i], scope)
                self.seq_arg(x, "cat", p + [i], scope)
        elif k == "seq_len":
            self.expr(a, p, scope)
            self.seq_arg(a, "seq_len", p, scope)
        elif k == "permute":
            # V49: integer operands; a literal `n` below 1 or `at` below 0 refused here, an
            # expression's at the run
            for f in ("n", "seed", "at"):
                self.expr(a[f], p + [f], scope)
                self.typed(a[f], p + [f], scope)
            if isinstance(a["n"], int) and not isinstance(a["n"], bool) and a["n"] < 1:
                self.err(p + ["n"], f"permute: n {a['n']}, not at least 1 (V49)")
            if isinstance(a["at"], int) and not isinstance(a["at"], bool) and a["at"] < 0:
                self.err(p + ["at"], f"permute: at {a['at']}, not at least 0 (V49)")
        elif k == "name_matches":
            # V51 (contract 0.43): a glob that parses, on a handle that names one path
            _, why = glob_parse(a["glob"])
            if why:
                self.err(p + ["glob"], f"name_matches: `{a['glob']}`: {why} (V51)")
            bad = self.nameless(a["of"], scope, set())
            if bad:
                self.err(p + ["of"], f"name_matches: `of` names an object or a file, not {bad} (V51)")
            else:
                self.handle(a["of"], p + ["of"], scope)
        elif k == "table":
            self.check_table(a, p, scope, binding)
        elif k == "chunk_key":
            self.expr(a["seq"], p + ["seq"], scope)
            self.seq_arg(a["seq"], "chunk_key", p + ["seq"], scope)
            for f in ("chunk", "per"):
                self.expr(a[f], p + [f], scope)
                self.typed(a[f], p + [f], scope)
        elif k == "len" and a in scope.arrays:
            pass
        elif k in ("len", "sum"):
            if a not in self.params:
                self.err(p, f"unknown parameter array `{a}`")
            else:
                self.array(a, k, p, numbers=k == "sum")
        elif k in ("size", "offset", "unit_index", "units", "chunks"):
            self.handle(a, p, scope)
        elif k == "count":
            if a not in self.datasets:
                self.err(p, f"unknown dataset `{a}`")
        elif k == "dirs":
            if a not in self.datasets or self.datasets[a]["layout"] == "array":
                self.err(p, f"`dirs` needs a dataset named by ids, not an `array`: got `{a}`")
        elif k == "cond":
            self.expr(a["if"], p + ["if"], scope)
            self.typed(a["if"], p + ["if"], scope, "a condition", self.NOT_CONDITION)
            self.exprlike(a["then"], p + ["then"], scope, dist_ok=True, binding=binding)
            self.exprlike(a["else"], p + ["else"], scope, dist_ok=True, binding=binding)
        elif isinstance(a, list):
            for i, x in enumerate(a):
                self.expr(x, p + [i], scope)
                self.operand(k, x, p + [i], scope)
            if k in self.COMPARISONS and len(a) == 2:
                self.compared(k, a, p, scope)
        elif k in ("neg", "not"):
            self.expr(a, p, scope)
            self.operand(k, a, p, scope)
        elif k == "actor":
            pass
        else:
            self.err(p, f"unhandled expression kind `{k}`")

    ARITHMETIC = {"add", "sub", "mul", "div", "mod", "ceil_div", "min", "max", "neg"}

    def operand(self, k, x, p, scope):
        """V27: an operand of arithmetic is a number, of `and`, `or`, `not` a condition."""
        if k in self.ARITHMETIC:
            self.typed(x, p, scope, "a number", self.NOT_OPERAND)
        elif k in ("and", "or", "not"):
            self.typed(x, p, scope, "a condition", self.NOT_CONDITION)

    COMPARISONS = {"eq", "ne", "lt", "le", "gt", "ge"}

    def compared(self, k, a, p, scope):
        """V27: the runner compares two numbers, two strings, two bools, two handles, or `null`
        with anything (unequal unless both are); any other pair of kinds the document shows is
        refused, as the run would. As the runner's `compared`."""
        x, y = self.kind(a[0], scope), self.kind(a[1], scope)
        if x is None or y is None or "none" in (x, y):
            return
        if {x, y} <= {"int", "float"} or (x == y and x in ("str", "bool", "handle")):
            return
        self.err(p, f"{k}: cannot compare {self.KINDS[x]} with {self.KINDS[y]} (V27)")

    def array(self, name, op, p, numbers=False):
        """V27: the parameter `elem`, `len`, or `sum` reads is an array by its value in effect,
        and for `sum` (`numbers`) of integers and floats only, as the runner reads it."""
        v = self.param_value(name)
        decl = self.ast["params"][name]
        if v is None and "default" not in decl:                 # required, no value yet (contract 0.11)
            if decl.get("kind") != "array":
                self.err(p, f"{op}: parameter `{name}` is not an array (V27)")
            elif numbers and decl.get("items") not in ("int", "float"):
                self.err(p, f"{op}: an element of `{name}` is {self.KINDS[decl.get('items')]} (V27)")
        elif not isinstance(v, list):
            self.err(p, f"{op}: parameter `{name}` is not an array (V27)")
        elif numbers:
            k = next((k for k in map(self.pkind, v) if k not in ("int", "float")), None)
            if k is not None:
                self.err(p, f"{op}: an element of `{name}` is {self.KINDS[k]} (V27)")

    def at(self, a, p, scope, binding):
        name, idx = a["ref"], a["index"]
        if not scope.bound(name) and name not in scope.forward:
            self.err(p, f"`at` names unknown binding `{name}`")
        if not scope.indices:
            self.err(p, "`at` outside any loop")
            return
        loop_index = scope.indices[-1]
        ok = (isinstance(idx, dict) and "sub" in idx and idx["sub"][0] == {"index": loop_index}
              and self.at_least(idx["sub"][1], 1, scope))
        # a binding of the same loop body: the one being defined, or any `let` of this body
        if binding == name or name in scope.forward:
            if not ok:
                self.err(p, f"`{name} @` names a binding of this loop body, so its index must be "
                            f"{{sub: [{{index: {loop_index}}}, e]}} with e provably >= 1")
        rule = scope.lookup_unpositional(name)
        if rule == "V33":
            self.err(p, f"`{name} @`: it is bound by a `store`, whose value is the one the step being walked sees, which `@` cannot recompute at another index (V33)")
        elif rule == "V33r":
            self.err(p, f"`{name} @`: its definition reads `run`, `below`, `used`, or `entries`, what a cache holds as the step being walked sees it, which `@` cannot recompute at another index; carry it with `prev` (V33)")
        elif rule == "V33a":
            self.err(p, f"`{name} @`: its definition reads `elem` or `len` of an array bound in its loop, the one the step being walked sees, which `@` cannot recompute at another index; carry it with `prev` (V33)")
        elif rule:
            self.err(p, f"`{name} @`: its definition reads `published`, `entry`, `now`, or `prev`, whose value is the one the step being walked sees, which `@` cannot recompute at another index; carry it with `prev` ({rule})")
        # of two `let`s of one name in this body, which one an `at` reads is not defined
        if name in scope.twice:
            self.err(p, f"`{name} @` names a binding this body defines more than once, "
                        f"so which one it reads is not defined")
        self.expr(idx, p + ["index"], scope)
        self.typed(idx, p + ["index"], scope)

    def at_least(self, e, k, scope, seen=None):
        """e provably >= k, k in {0, 1} (rule V3): a literal >= k; a ref/param/draw whose
        distribution has min >= k (uniform lo, normal/lognormal min, every empirical value, every
        non-null mixture arm, const); `add` of a term >= k and a term >= 0. For k = 0 also any
        `mod` (Euclidean: the result is in [0, |b|)) and a loop index whose `from` is absent or
        provably >= 0 (steps are positive; `parallel` and `loader` indices start at 0). A required
        parameter with no value given passes (contract 0.13): its value is judged when given.
        `seen` holds each value judged below the first, by identity and k: a sum asks for its terms
        at k and at 0, so judging one anew each time doubled the work with every term, and a
        value met again while it is judged is defined through itself, so proves nothing (RC2)."""
        seen = {} if seen is None else seen
        if isinstance(e, dict):
            if (id(e), k) not in seen:
                seen[id(e), k] = False
                seen[id(e), k] = self.at_least_of(e, k, scope, seen)
            return seen[id(e), k]
        return isinstance(e, (int, float)) and not isinstance(e, bool) and e >= k

    def at_least_of(self, e, k, scope, seen):
        kind, a = next(iter(e.items()))
        if kind == "ref":
            v = scope.lookup(a)
            return v is not None and self.at_least(v, k, scope, seen)
        if kind == "param":
            d = self.param_value(a)
            if d is None and self.required(a):
                return True                   # judged when a value is given (contract 0.13)
            return isinstance(d, dict) and self.at_least(d, k, scope, seen)
        if kind == "draw":
            return self.at_least(a, k, scope, seen)
        if kind == "uniform":
            return isinstance(a["lo"], (int, float)) and a["lo"] >= k
        if kind in ("normal", "lognormal"):
            # the runner clamps to `min` and then to `max`: `min` bounds a draw only when no
            # `max` below it can win (none, or one known and not below it)
            lo = self.number(a.get("min"))
            hi = self.number(a.get("max"))
            return (lo is not None and lo >= k and isinstance(a["min"], (int, float))
                    and ("max" not in a or (hi is not None and float(hi) >= float(lo))))
        if kind == "empirical":
            return all(isinstance(v, (int, float)) and v >= k for v in a["values"])
        if kind == "mixture":
            # a `none` arm draws no number, so at least one arm must draw one
            return (any(arm["dist"] is not None for arm in a)
                    and all(arm["dist"] is None or self.at_least(arm["dist"], k, scope, seen) for arm in a))
        if kind == "const":
            return self.at_least(a, k, scope, seen)
        if kind == "add":
            x, y = a
            return ((self.at_least(x, k, scope, seen) and self.at_least(y, 0, scope, seen))
                    or (self.at_least(x, 0, scope, seen) and self.at_least(y, k, scope, seen)))
        if k == 0:
            if kind in ("mod", "permute"):
                return True
            if kind == "index":
                return a in scope.nonneg_indices
        return False

    def number(self, e):
        """The number `e` is known to be: a literal, or a `param` whose value in effect is a number."""
        if isinstance(e, dict) and set(e) == {"param"}:
            e = self.param_value(e["param"])
        return e if isinstance(e, (int, float)) and not isinstance(e, bool) else None

    # rule V25: the least a dataset's size can be; UNBOUNDED when nothing bounds it below
    UNBOUNDED = "unbounded"

    def size_not_negative(self, size, p):
        """Rule V25: a dataset's `size` (not an `array`'s, which the runner clamps to [0, slot])
        that can be below 0 where the document shows it: a number known below 0 (rounded as the
        runner rounds), or a distribution unbounded below (a `normal` without `min`)."""
        least = self.least(size)
        if least == self.UNBOUNDED:
            self.err(p, "a size below 0: the distribution is unbounded below; give it a `min` of 0 or more (V25)")
        elif least is not None and not math.isfinite(least):
            self.err(p, "a size that is not a finite number (V25)")
        elif least is not None and round_away(least) < 0:
            self.err(p, f"a size below 0: it can be {integral(round_away(least))} (V25)")

    def exact(self, e):
        """The value `e` is known to have: a number, or add/sub/mul/min/max/neg of known values."""
        if not isinstance(e, dict) or set(e) == {"param"}:
            n = self.number(e)
            return None if n is None else float(n)
        kind, a = next(iter(e.items()))
        ops = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y,
               "min": least_of, "max": most_of}
        if kind in ops:
            x, y = self.exact(a[0]), self.exact(a[1])
            return None if x is None or y is None else ops[kind](x, y)
        if kind == "neg":
            x = self.exact(a)
            return None if x is None else -x
        return None

    def least(self, d):
        """The least a size (an expression or a distribution) can be, when the document shows
        it: a float, UNBOUNDED, or None when it does not."""
        if not isinstance(d, dict):
            return self.exact(d)
        kind, a = next(iter(d.items()))
        if kind == "param":
            v = self.param_value(a)
            return self.least(v) if isinstance(v, dict) else self.exact(d)
        if kind == "const":
            return self.least(a)
        if kind == "uniform":
            return self.exact(a["lo"])
        if kind == "uniform64":
            return self.UNBOUNDED
        if kind in ("normal", "lognormal"):
            if kind == "normal":
                sd = self.exact(a["sd"])
                if sd is None:
                    return None
                raw = self.UNBOUNDED if sd != 0 else self.exact(a["mean"])
            else:
                m = self.exact(a["median"])
                raw = None if m is None else self.UNBOUNDED if m < 0 else 0.0
            if raw is None:
                return None
            # the runner clamps to `min` and then to `max`
            if "min" in a:
                m = self.exact(a["min"])
                if m is None:
                    return None
                raw = m if raw == self.UNBOUNDED else most_of(raw, m)
            if "max" in a and raw != self.UNBOUNDED:
                m = self.exact(a["max"])
                if m is None:
                    return None
                raw = least_of(raw, m)
            return raw
        if kind == "empirical":
            vals = a["values"]
            if not vals or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                return None
            return float(min(vals))
        if kind == "mixture":
            # the arms that can be drawn: any one not a finite number is no finite size, whatever
            # the order of the arms; else any one unbounded or below 0 is; else every one known
            least, unknown, unbounded = None, False, False
            for arm in a:
                if not arm["weight"] > 0 or arm["dist"] is None:
                    continue
                x = self.least(arm["dist"])
                if x == self.UNBOUNDED:
                    unbounded = True
                elif x is None:
                    unknown = True
                elif not math.isfinite(x):
                    return math.nan
                else:
                    least = x if least is None else min(least, x)
            if unbounded:
                return self.UNBOUNDED
            return least if least is not None and (round_away(least) < 0 or not unknown) else None
        if kind in ("zipf", "hotset"):
            return None
        return self.exact(d)

    def handle(self, h, p, scope):
        k, a = next(iter(h.items()))
        if k == "ref":
            if not scope.bound(a):
                self.err(p, f"handle binding `{a}` not in scope")
            elif a not in scope.fields and scope.kind_of(a) not in (None, "handle"):
                # V27: a handle position names a binding to a handle (RC1 review: `let x = 1`
                # then a write on `{ref: x}` passed and failed at run)
                self.err(p, f"expected a handle, got {self.KINDS[scope.kind_of(a)]} (V27)")
        elif k == "file":
            if "dataset" in a and a.get("id") is None:
                # a `null` id is no id, as the runner reads it
                self.err(p, "file handle needs either {dataset, id} or {of}")
            elif "dataset" in a:
                if a["dataset"] not in self.datasets:
                    self.err(p, f"unknown dataset `{a['dataset']}`")
                self.expr(a["id"], p + ["id"], scope)
                self.typed(a["id"], p + ["id"], scope)
            else:
                self.handle(a["of"], p + ["of"], scope)
            if "chunk" in a:
                self.expr(a["chunk"], p + ["chunk"], scope)
                self.typed(a["chunk"], p + ["chunk"], scope)
        elif k == "inventory":
            if a not in self.datasets:
                self.err(p, f"unknown dataset `{a}`")
            elif "inventory" not in self.datasets[a]:
                self.err(p, f"`inventory` of `{a}`, which declares none (V22)")
        elif k == "dir":
            if a["dataset"] not in self.datasets or self.datasets[a["dataset"]]["layout"] == "array":
                self.err(p, f"`dir` needs a dataset named by ids, not an `array`: got `{a['dataset']}`")
            self.expr(a["id"], p + ["id"], scope)
            self.typed(a["id"], p + ["id"], scope)
        elif k == "object":
            ns = self.namespaces.get(a["namespace"])
            if ns is None:
                self.err(p, f"unknown namespace `{a['namespace']}`")
            elif set(a["fields"]) != set(ns["fields"]):
                # the names as the runner prints them (`{:?}` of the sorted names: `["j"]`)
                self.err(p, f"object fields {json.dumps(sorted(a['fields']))} != namespace fields {json.dumps(sorted(ns['fields']))}")
            for f, e in a["fields"].items():
                self.expr(e, p + ["fields", f], scope)
                # V27: an `int` field takes an integer or a float, rounded (never a bool); a `str` field a string
                t = ns["fields"].get(f) if ns is not None else None
                if t == "int":
                    self.typed(e, p + ["fields", f], scope, "an integer", self.NOT_OPERAND)
                elif t == "str":
                    self.typed(e, p + ["fields", f], scope, "a string", set(self.KINDS) - {"str"})
        elif k == "consume":
            if a not in self.datasets:
                self.err(p, f"unknown dataset `{a}`")
            elif self.datasets[a]["access"] not in ("map", "stream"):
                self.err(p, f"`consume` from `{a}`, which is `indexed`: its items are looked up by id (`file`, `pick`), never drawn from the shuffle (V21)")
            if not scope.indices:
                self.err(p, "`consume` outside any loop: its position needs an index")
            elif p not in self.consumes.setdefault(a, []):
                self.consumes[a].append(p)
                if scope.count_varies is not None:
                    self.consume_varying[tuple(p)] = scope.count_varies
        elif k == "pick":
            if a["dataset"] not in self.datasets:
                self.err(p, f"unknown dataset `{a['dataset']}`")
            if "dist" in a:
                self.distref(a["dist"], p + ["dist"], scope)
                self.drawn(a["dist"], p + ["dist"], scope)
        elif k in ("unit", "column"):
            self.handle(a["of"], p + ["of"], scope)
            if "index" in a:
                self.expr(a["index"], p + ["index"], scope)
                self.typed(a["index"], p + ["index"], scope)


class Scope:
    def __init__(self, check, parent=None, fields=()):
        self.check, self.parent = check, parent
        self.bindings, self.indices = {}, list(parent.indices) if parent else []
        self.varying = set()  # the bindings here whose value varies (V6)
        self.kinds = {}  # the kind each binding here is known to have, or None (V27)
        self.reads = {}  # a dataset and an `input` namespace each binding here may name (V12, V14)
        # the innermost enclosing frame whose count varies with an enclosing one (V6), or None
        self.count_varies = parent.count_varies if parent else None
        self.nonneg_indices = set(parent.nonneg_indices) if parent else set()
        self.channels = parent.channels if parent else set()
        self.written = parent.written if parent else set()
        self.forward = set()
        self.twice = set()
        self.fields = set(fields) | (parent.fields if parent else set())
        self.loop_body = False   # the body of a `loop` (V31)
        # whether a sub-actor walks this scope and those inside it: the index of a `parallel` or
        # `loader`, and what a `timeline` holds (V31: it has not walked its parent's loop)
        self.fork = False
        self.arrays = set(parent.arrays) if parent else set()   # the `array`s in scope (V32)
        # the arrays a `store`'s `taken` binds, which vary with what the cache holds (V6)
        self.taken = set(parent.taken) if parent else set()
        # the arrays a `holds` or a `set` bound (contract 0.28): what `set`, `run`, `below` take
        self.sets = set(parent.sets) if parent else set()
        # the arrays of any kind bound in the body of the innermost loop or fork, or in one inside
        # it that its loop holds: what `elem` and `len` read of one follows that loop's index, so
        # `@` cannot recompute it (V33)
        self.here = set(parent.here) if parent else set()
        # V30, V31: the bindings whose definition reads the timeline or `prev`, by the rule
        self.unpositional = dict(parent.unpositional) if parent else {}

    def child(self):
        return Scope(self.check, self)

    def with_index(self, name, nonneg=True, count_varies=None):
        s = Scope(self.check, self)
        s.indices.append(name)
        s.here = set()
        if count_varies is not None:
            s.count_varies = count_varies
        if nonneg:
            s.nonneg_indices.add(name)
        else:
            s.nonneg_indices.discard(name)
        return s

    def forked(self):
        """This scope as a sub-actor's."""
        self.fork = True
        return self

    def bind(self, name, value, varies=False, kind=None, reads=(None, None)):
        self.bindings[name] = value
        self.kinds[name] = kind
        self.reads[name] = reads
        if varies:
            self.varying.add(name)
        else:
            self.varying.discard(name)

    def is_varying(self, name):
        s = self
        while s:
            if name in s.bindings:
                return name in s.varying
            s = s.parent
        return False

    def bound(self, name):
        """Whether `name` is a binding in scope: `lookup` of one bound to `null` is None too (RC2)."""
        s = self
        while s and name not in s.bindings:
            s = s.parent
        return s is not None

    def kind_of(self, name):
        s = self
        while s:
            if name in s.bindings:
                return s.kinds[name]
            s = s.parent
        return None

    def reads_of(self, name):
        """The dataset and the `input` namespace the binding `name` may name (V12, V14)."""
        s = self
        while s:
            if name in s.bindings:
                return s.reads[name]
            s = s.parent
        return (None, None)

    def lookup_unpositional(self, name):
        return self.unpositional.get(name)

    def lookup(self, name):
        s = self
        while s:
            if name in s.bindings:
                return s.bindings[name]
            s = s.parent
        return None


def validator():
    """The schema's validator, an `integer` one written as an integer: jsonschema takes `1.0` for
    one, which the runner refuses (2026-12-29)."""
    base = jsonschema.Draft202012Validator
    ints = base.TYPE_CHECKER.redefine("integer", lambda _, x: isinstance(x, int) and not isinstance(x, bool))
    return jsonschema.validators.extend(base, type_checker=ints)(SCHEMA)


def main(argv):
    files = [pathlib.Path(a) for a in argv] or sorted((HERE.parent / "workloads").rglob("*.ast.json"))
    judge = validator()
    failed = 0
    for f in files:
        try:
            ast = loads(f.read_text(encoding="utf-8"))
        except ValueError as e:     # not JSON as the runner reads it: `aeiou check` says the same
            ast, errors = None, [f"{f.name}: not an abstract ({e})"]
        else:
            # the integer range first, as the runner reads it: a seed past 2^64-1 has the same message in both
            errors = [f"{f.name}: {'/'.join(map(str, p))}: {m}" for p, m in int_range(ast)]
        if not errors:
            schema_errors = sorted(judge.iter_errors(ast), key=lambda e: list(e.absolute_path))
            errors = [f"{f.name}: {'/'.join(map(str, e.absolute_path))}: {e.message[:200]}" for e in schema_errors]
        if not errors:
            chk = Check(ast, f.name)
            errors = chk.run()
        if errors:
            failed += 1
            print(f"FAIL {f.name}")
            for e in errors:
                print("  " + e)
            continue
        digest = hashlib.sha256(canonical(ast)).hexdigest()
        ops = " ".join(f"{k}={v}" for k, v in sorted(chk.ops.items()))
        print(f"ok   {f.name}  sha256={digest[:16]}…  ops: {ops}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
