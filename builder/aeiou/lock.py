"""Use cases, benchmark rules, and the lock (`DESIGN_REVIEW.md` §3.78, contract 0.11).

A use case is a case directory under `workloads/` whose `case.toml` lists, for each run, its
abstract and the fragments (`params_version` 2 parameter files) that set the job and the
accelerator. A benchmark's rules file names no parameter: it freezes by state and holds the
constraints a run must meet, over the runner's `fact.` and `result.` names. Resolving a use
case, and a rules file for a benchmark entry, writes the **lock**: every value with its state
and where it came from, the abstract pinned by its path under `workloads/` and its
`ast_sha256`, the freeze and the constraints copied in, the fragments and the rules file as
provenance. The lock is generated and never edited, byte-identical on every site, and it is
the one file `aeiou run --case`/`--case-file` reads; the runner computes its workload id.

Layers only narrow: every value is `locked`, `default`, or `required`; a later layer may
replace a default or require a value, never change one an earlier layer locked; fragments of
one layer combine by agreement (two that set a name differently are refused, both named),
never last-one-wins.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import pathlib
import re
import tomllib

from .emit import record, sha256
from .nodes import BuildError
from . import params as P

LOCK_VERSION = 1
RULES_VERSION = 1
LOCK_FILE = "case.lock.json"
FREEZE = {"defaults": "locked", "scale": "required", "identity_options": "locked"}


# ---------------------------------------------------------------------------- constraints

_TOKEN = re.compile(r"\s*(?:(?P<num>\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][-+]?\d+)?)|(?P<name>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
                    r"|(?P<op>>=|<=|==|!=|[-+*()<>,]))")
_CMP = {">=": "ge", "<=": "le", ">": "gt", "<": "lt", "==": "eq", "!=": "ne"}
_FUNCS = {"min", "max"}
# A phase's name may hold any character (IO500's all have hyphens), so it is read before any other
# token: up to the first of its marks, unless the abstract says otherwise (`_phase_token`).
_PHASE = re.compile(r"\s*(?P<name>result\.phase\.[\w.-]*?\.(?:start_s|end_s|wall_s))(?![\w.])")
# The runner's names (`case.rs`), both held to `schema/constraint-names.json`.
_NAMES = ("fact.replicas", "fact.gpus", "fact.dataset_bytes", "fact.min_samples_per_replica", "fact.hosts", "fact.sum_host_mem", "fact.min_host_mem",
          "fact.max_replicas_per_host", "result.elapsed_s", "result.busy_fraction", "result.min_gpu_busy_fraction")
_GROUP_STATS = ("count", "sum_s", "p50_s", "p90_s", "p99_s", "max_s", "window_p99_s", "late_share", "added_p50_s", "added_p90_s", "added_p99_s", "added_max_s", "open")
_LAG_STATS = ("p50_s", "p99_s", "max_s")
_EMIT_STATS = ("raw", "count", "mean", "p50", "p90", "p99", "max")
_PHASE_MARKS = ("start_s", "end_s", "wall_s")
_ID = r"([A-Za-z_][A-Za-z0-9_]*)"
_GROUP = re.compile(rf"result\.group\.{_ID}\.({'|'.join(_GROUP_STATS)}|p[1-9][0-9]?_c[1-9][0-9]?_s|late_p[1-9][0-9]?_s)")
_COUNT = re.compile(rf"result\.count\.{_ID}(?:\.judged)?")
_EMIT = re.compile(rf"result\.emit\.{_ID}(?:\.({'|'.join(_EMIT_STATS)}))?")
_LAG = re.compile(rf"result\.lag\.(?:{'|'.join(_LAG_STATS)})")
_OF_PHASE = re.compile(rf"result\.phase\.(.*)\.(?:{'|'.join(_PHASE_MARKS)})", re.DOTALL)


def _phase_token(text: str, pos: int, phases):
    """The `result.phase.NAME.MARK` at `pos` and where it ends, or None. A hyphen of a phase's name
    could be a minus: the longest of the phases the abstract declares (`phases`) that fits is the
    one named, and where none does the name ends at the first mark."""
    at = pos + len(text[pos:]) - len(text[pos:].lstrip())
    for name in sorted(phases, key=len, reverse=True):
        m = re.compile(re.escape(f"result.phase.{name}.") + r"(?:start_s|end_s|wall_s)(?![\w.])").match(text, at)
        if m:
            return m.group(), m.end()
    m = _PHASE.match(text, pos)
    return (m.group("name"), m.end()) if m else None


def parse_constraint(text: str, *, params: bool = False, phases=()) -> tuple[dict, list[str]]:
    """A constraint's infix text as the AST's expression form, and the runner names it reads.

    The grammar: `or`, `and`, `not`; one comparison (`>=`, `<=`, `>`, `<`, `==`, `!=`); `+`,
    `-`; `*`, `div`, `mod` (integer division and remainder, as the AST's); unary `-`; numbers;
    `min(a, b)`, `max(a, b)`; parentheses; and the names `fact.NAME` and `result.NAME`, as
    `{"fact": NAME}` and `{"result": NAME}`, a NAME dotted where the runner's is (a timeline
    measured group's `result.group.MEASURE.STAT`). Nothing else is a name: a rules file names no
    parameter (§3.78 point 6). A case's own constraint (`params`, brief item 85, E6) may read its
    parameters too, `param.NAME` as `{"param": NAME}`. The NAME of `result.phase.NAME.wall_s` is
    any phase's, hyphens among it, of `phases` first (`_phase_token`)."""
    toks, pos = [], 0
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        phase = _phase_token(text, pos, phases)
        if phase:
            toks.append(("name", phase[0]))
            pos = phase[1]
            continue
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise BuildError(f"constraint `{text}`: cannot read `{text[pos:].strip()}`")
        kind = m.lastgroup
        toks.append((kind, m.group(kind)))
        pos = m.end()
    names: list[str] = []
    i = 0

    def peek():
        return toks[i] if i < len(toks) else (None, None)

    def take(want=None):
        nonlocal i
        t = peek()
        if t[0] is None or (want is not None and t[1] != want):
            raise BuildError(f"constraint `{text}`: expected {want or 'more'}, got {t[1] or 'the end'}")
        i += 1
        return t

    def word(w):
        return peek() == ("name", w)

    def or_():
        e = and_()
        while word("or"):
            take()
            e = {"or": [e, and_()]}
        return e

    def and_():
        e = not_()
        while word("and"):
            take()
            e = {"and": [e, not_()]}
        return e

    def not_():
        if word("not"):
            take()
            return {"not": not_()}
        return cmp()

    def cmp():
        e = sum_()
        if peek()[0] == "op" and peek()[1] in _CMP:
            op = take()[1]
            e = {_CMP[op]: [e, sum_()]}
            if peek()[0] == "op" and peek()[1] in _CMP:
                raise BuildError(f"constraint `{text}`: one comparison at a time (`a <= b and b <= c`)")
        return e

    def sum_():
        e = term()
        while peek()[0] == "op" and peek()[1] in "+-":
            op = take()[1]
            e = {"add" if op == "+" else "sub": [e, term()]}
        return e

    def term():
        e = unary()
        while (peek()[0] == "op" and peek()[1] == "*") or word("div") or word("mod"):
            op = take()[1]
            e = {{"*": "mul"}.get(op, op): [e, unary()]}
        return e

    def unary():
        if peek() == ("op", "-"):
            take()
            return {"neg": unary()}
        return atom()

    def atom():
        kind, v = take()
        if kind == "num":
            s = v.replace("_", "")
            return float(s) if any(c in s for c in ".eE") else int(s)
        if kind == "op" and v == "(":
            e = or_()
            take(")")
            return e
        if kind == "name" and v in _FUNCS:
            take("(")
            a = sum_()
            take(",")
            b = sum_()
            take(")")
            return {v: [a, b]}
        if kind == "name" and "." in v:
            space, n = v.split(".", 1)
            if space in ("fact", "result") or (params and space == "param" and "." not in n):
                names.append(v)
                return {space: n}
        if params:
            raise BuildError(f"constraint `{text}`: `{v}` is not a number, a `fact.`, `result.`, or `param.` name, or an operator")
        raise BuildError(f"constraint `{text}`: `{v}` is not a number, a `fact.` or `result.` name, or an operator "
                         f"(a rules file names no parameter: DESIGN_REVIEW.md §3.78 point 6)")

    e = or_()
    if i != len(toks):
        raise BuildError(f"constraint `{text}`: unexpected `{toks[i][1]}`")
    return e, sorted(set(names))


# ---------------------------------------------------------------------------- inputs

def load_rules(path, phases=()) -> dict:
    """A benchmark's rules file (`schema/rules.schema.json`): `freeze` by state and
    `constraints` over the runner's names, never a parameter's name; `phases`, those of the
    abstracts it is for, which a constraint may name."""
    path = pathlib.Path(path)
    doc = record(path)
    if doc.get("rules_version") != RULES_VERSION or doc["rules_version"] is True:
        raise BuildError(f"{path.name}: not a rules file (rules_version {RULES_VERSION})")
    for k in doc:
        if k not in ("rules_version", "name", "doc", "freeze", "constraints"):
            raise BuildError(f"{path.name}: unknown key `{k}` (a rules file names no parameter: freeze by state, constraints over fact. and result. names)")
    for k, kind, what in (("name", str, "a text"), ("doc", str, "a text"), ("freeze", dict, "a table"), ("constraints", list, "a list")):
        if k in doc and not isinstance(doc[k], kind):
            raise BuildError(f"{path.name}: `{k}` is not {what}: {json.dumps(doc[k])}")
    freeze = doc.get("freeze", {})
    for k, v in freeze.items():
        if FREEZE.get(k) != v:
            raise BuildError(f"{path.name}: freeze: `{k}: {json.dumps(v)}` is not one of " + ", ".join(f"{a}: {b}" for a, b in FREEZE.items()))
    for c in doc.get("constraints", []):
        if not isinstance(c, dict) or set(c) - {"expr", "doc", "invalid"} or not isinstance(c.get("expr"), str) \
                or not isinstance(c.get("doc", ""), str) or not isinstance(c.get("invalid", False), bool):
            raise BuildError(f"{path.name}: a constraint is {{\"expr\": TEXT, \"doc\": TEXT, \"invalid\": BOOL}}, got {json.dumps(c)}")
        parse_constraint(c["expr"], phases=phases)
    return doc


def read_case(case_dir) -> list[dict]:
    """A case's runs from its `case.toml`: each `{ast, params}`, `params` one fragment or a list
    of them, paths relative to the case directory."""
    case_dir = pathlib.Path(case_dir)
    f = case_dir / "case.toml"
    doc = record(f, tomllib.loads)
    runs = doc.get("run")
    if not isinstance(runs, list) or not all(isinstance(r, dict) for r in runs) or not runs:
        raise BuildError(f"{f}: no [[run]] table: a case names the abstract each run executes")
    out = []
    for r in runs:
        frags = r.get("params", [])
        frags = [frags] if isinstance(frags, str) else frags
        if not isinstance(r.get("ast"), str) or not isinstance(frags, list) or not all(isinstance(x, str) for x in frags):
            raise BuildError(f"{f}: a run is `ast = NAME` and `params = FILE` or a list of files")
        out.append({"ast": r["ast"], "fragments": [case_dir / x for x in frags]})
    return out


def inputs(case_dir) -> list[pathlib.Path]:
    """The files `make_lock` reads for a case, its rules apart: what no `-o` may replace."""
    case_dir = pathlib.Path(case_dir)
    out = [case_dir / "case.toml"]
    for r in read_case(case_dir):
        out += [case_dir.resolve().parent.parent / f"{r['ast']}.ast.json", *r["fragments"]]
    return out


# The curated attributes every result prints beside the GPU shape (brief item 85, E3,
# 2026-12-01), carried by the lock, the one file a run reads; never parameters, so never in the
# workload id.
PRINTED = ("accelerator", "model-architecture")


def read_case_attributes(case_dir) -> dict:
    """The attributes of `PRINTED` a case's `case.toml` states, in that order."""
    f = pathlib.Path(case_dir) / "case.toml"
    doc = record(f, tomllib.loads)
    for k in PRINTED:
        if k in doc and not isinstance(doc[k], str) and not (isinstance(doc[k], list) and all(isinstance(v, str) for v in doc[k])):
            raise BuildError(f"{f}: `{k}` is a text or a list of texts, got {doc[k]!r}")
    return {k: doc[k] for k in PRINTED if k in doc}


def read_case_constraints(case_dir) -> list[dict]:
    """A case's own constraints (brief item 85, E6, 2026-12-01: vLLM's startup check judged at
    resolve), its `case.toml`'s `[[constraint]]` tables, each `expr` and `doc`, and `invalid`
    (contract 0.36's stage, P7 (b)): true when its failure makes the run invalid, not a valid run
    that did not pass (the host's lateness budget)."""
    f = pathlib.Path(case_dir) / "case.toml"
    out = record(f, tomllib.loads).get("constraint", [])
    if not isinstance(out, list) or not all(isinstance(c, dict) and isinstance(c.get("expr"), str) and set(c) <= {"expr", "doc", "invalid"}
                                            and isinstance(c.get("doc", ""), str) and isinstance(c.get("invalid", False), bool) for c in out):
        raise BuildError(f"{f}: a constraint is `expr`, `doc`, and `invalid` ([[constraint]], `expr` its text, `invalid` true or false)")
    return out


def check_case_keys(case_dir) -> None:
    """Refuses what a `case.toml` says where nothing reads it, so that the lock would go without it
    in silence: a `[[run]]`'s key but `ast` and `params`; a list or a table whose name begins with
    `constrain`, or is a slip of `constraint` and has an `expr`; and a `runs` with an `ast` or
    `params`. Any other key of the top level is the case's own (the
    catalog, `aeiou-catalog check`, holds the committed ones to its vocabulary)."""
    f = pathlib.Path(case_dir) / "case.toml"
    for k, v in record(f, tomllib.loads).items():
        tables = [t for t in (v if isinstance(v, list) else [v]) if isinstance(t, dict)]
        like = k.lower().startswith("constrain") or any("expr" in t for t in tables) and difflib.get_close_matches(k.lower(), ["constraint"], cutoff=0.8)
        if k != "constraint" and v and isinstance(v, (list, dict)) and like:
            raise BuildError(f"{f}: `{k}` is read by nothing: a case's constraints are [[constraint]] tables, each `expr`, `doc`, and `invalid`")
        if k.lower() in ("run", "runs") and k != "run" and any("ast" in t or "params" in t for t in tables):
            raise BuildError(f"{f}: `{k}` is read by nothing: a case's runs are [[run]] tables, each `ast` and `params`")
        for extra in sorted({x for t in tables for x in t} - {"ast", "params"}) if k == "run" else []:
            raise BuildError(f"{f}: `{extra}` in a [[run]] is read by nothing: a run is `ast` and `params`, and an attribute of the case "
                             "stands above the first [[run]]")


def _numeric(decl: dict) -> bool:
    if "default" not in decl:
        return decl.get("kind") in ("int", "float")
    d = decl["default"]
    return isinstance(d, (int, float)) and not isinstance(d, bool)


def check_param_names(text: str, names: list, asts: list) -> None:
    """A case constraint's `param.NAME`s: each a number every run's abstract declares, known at
    resolve, or the scale's `tp` and `pp`; never `fact.replicas` and `fact.gpus` or a parameter the storage
    reports, known only at the gate. The runner's `case::check_param_names` holds the same."""
    for v in names:
        if not v.startswith("param."):
            continue
        p = v[len("param."):]
        if p in ("replicas", "gpus"):
            raise BuildError(f"constraint `{text}`: `{v}` is the run's scale, read as fact.{p}")
        for ast in asts:
            decl = ast.get("params", {}).get(p)
            if decl is None:
                if p in ("tp", "pp"):      # the run's scale, 1 where the abstract declares none
                    continue
                raise BuildError(f"constraint `{text}`: the abstract `{ast['name']}` declares no parameter `{p}`")
            if isinstance(decl.get("default"), dict) and "from" in decl["default"]:
                raise BuildError(f"constraint `{text}`: parameter `{p}` is the storage's, known only at the gate")
            if not _numeric(decl):
                raise BuildError(f"constraint `{text}`: parameter `{p}` is not a number")


def _statements(ast: dict):
    """Every statement of the abstract, `(kind, arguments)`, a cache's `on_evict` and an
    `answer`'s op among them."""
    todo = [a["body"] for a in ast.get("actors", {}).values()]
    while todo:
        for node in todo.pop():
            kind, a = next(iter(node.items()))
            yield kind, a
            if not isinstance(a, dict):
                continue
            todo += [a[k] for k in ("body", "then", "else") if isinstance(a.get(k), list)]
            if kind == "answer":
                todo.append([a["op"]])
            todo += [c["on_evict"]["body"] for c in a.get("caches", []) if "on_evict" in c] if kind == "timeline" else []


def _phase_labels(ast: dict) -> tuple[set, bool]:
    """The labels the abstract's phases can have: every name written out, in either arm of a
    `cond` and any of a `table` among them, and whether some phase's name is computed another way,
    so that it can be anything. As the runner's `case::phase_labels`."""
    out, todo, computed = set(), [a["name"] for kind, a in _statements(ast) if kind == "phase"], False
    while todo:
        e = todo.pop()
        if isinstance(e, str):
            out.add(e)
        elif isinstance(e, dict) and "cond" in e:
            todo += [e["cond"]["then"], e["cond"]["else"]]
        elif isinstance(e, dict) and "table" in e and "values" in e["table"]:
            todo += e["table"]["values"] + ([e["table"]["else"]] if "else" in e["table"] else [])
        else:
            computed = True
    return out, computed


def check_names(text: str, names: list, ast: dict) -> None:
    """A constraint's `fact.` and `result.` names: each one the runner defines, and a result one a
    run of the abstract can produce, a measured group, a `count`, an `emit` with the statistic its
    reduction has, or a phase it declares. The runner refuses the same when it reads the lock
    (`case::check_result_names`), which a hand-made one may not have passed."""
    from .validate import _load
    said = list(_statements(ast))
    has = {kind for kind, _ in said}

    def listed(v):
        return ", ".join(sorted(v)) or "none"

    for n in names:
        why = None
        if n.startswith("param.") or n in _NAMES and "busy_fraction" not in n and n != "fact.min_samples_per_replica":
            continue
        if n == "fact.min_samples_per_replica":
            if all(d.get("access") == "indexed" for d in ast.get("datasets", {}).values()):
                why = f"`{n}` is of consumed datasets, and the abstract has none"
        elif n in _NAMES:
            if "take" not in has:
                why = f"`{n}` is of an instance's takes, and the abstract has no `take`"
        elif m := _GROUP.fullmatch(n):
            groups = {a["measure"] for kind, a in said if kind == "group" and "measure" in a}
            if m[1] not in groups:
                why = f"the abstract measures no group `{m[1]}` (its measured groups: {listed(groups)})"
            elif m[2].startswith("added_") and "timeline" not in has:
                why = f"`{n}` is of a timeline's lanes, and the abstract has no timeline"
        elif m := _COUNT.fullmatch(n):
            counts = {a["name"] for kind, a in said if kind == "count"}
            if m[1] not in counts:
                why = f"the abstract counts no `{m[1]}` (its counts: {listed(counts)})"
        elif m := _EMIT.fullmatch(n):
            emits = {a["name"]: a for kind, a in said if kind == "emit"}
            stat = m[2] or ""
            if m[1] not in emits:
                why = f"the abstract emits no `{m[1]}` (its emits: {listed(emits)})"
            elif emits[m[1]]["reduce"] == "hist":
                if stat in ("", "raw"):
                    why = f"the abstract reduces `{m[1]}` by `hist`, read as result.emit.{m[1]}.{{{','.join(_EMIT_STATS[1:])}}}"
            elif stat:
                check = _load()[1]
                instant = check.clock_degree(emits[m[1]]["value"], check.clock_names(ast)) == 1
                if stat != "raw" or not instant:
                    why = f"the abstract reduces `{m[1]}` to one value, read as result.emit.{m[1]}{' or its .raw' if instant else ''}"
        elif m := _OF_PHASE.fullmatch(n):
            phases, computed = _phase_labels(ast)
            if m[1] not in phases and not computed:
                why = f"the abstract has no phase `{m[1]}` (its phases: {listed(phases)})"
        elif _LAG.fullmatch(n):
            orders = [a.get("order") for kind, a in said if kind == "timeline"]
            if not orders:
                why = f"`{n}` is of a timeline's lanes, and the abstract has no timeline"
            elif set(orders) == {"run"}:
                why = (f"no `{n}` is measured of this abstract: every timeline is `order: \"run\"`, whose plan holds the run's "
                       "waits (constrain a measured group's D or added latency)")
        else:
            why = f"`{n}` is not a name of the runner (runner/REFERENCE.md §17 lists them)"
        if why:
            raise BuildError(f"constraint `{text}`: {why}")


def _sha(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _rel(path: pathlib.Path, workloads: pathlib.Path) -> str:
    """A path as a lock records it: relative to `workloads/`, the basename for a file outside
    it (so a lock is byte-identical on every site)."""
    try:
        return path.resolve().relative_to(workloads.resolve()).as_posix()
    except ValueError:
        return path.name


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ---------------------------------------------------------------------------- the lock

def _entry(state: str, value=None) -> dict:
    return {"required": True} if state == "required" else {state: value}


def resolve_run(ast: dict, ast_rel: str, ast_sha: str, fragments: list, workloads: pathlib.Path, freeze: dict) -> dict:
    """One run of the lock: the abstract's declarations, then the use case's fragments by
    agreement, then the rules' freeze, every entry with the file it came from."""
    states: dict[str, tuple[str, object]] = {}
    sources: dict[str, str] = {}
    for k, p in ast.get("params", {}).items():
        states[k] = ("default", p["default"]) if "default" in p else ("required", None)
        sources[k] = "abstract"
    # the use case: its fragments, order-free, by agreement
    given: dict[str, tuple[str, object, str]] = {}
    run_given: dict[str, tuple[str, object, str]] = {}
    for f in fragments:
        pset = P.load(f)
        errors = P.check(ast, pset, ast_sha256=ast_sha, name=f.name, alone=False)
        if errors:
            raise BuildError("\n  ".join(errors))
        rel = _rel(f, workloads)
        for table, into in (("params", given), ("run", run_given)):
            for k, e in pset.get(table, {}).items():
                state, v = P.entry(e)
                if table == "params" and state != "required":
                    v, _ = P.keep_number(k, ast["params"][k], v)
                if k in into and not _same(into[k][:2], (state, v)):
                    raise BuildError(f"{table} `{k}`: {into[k][2]} sets {json.dumps(_entry(*into[k][:2]))}, {rel} sets "
                                     f"{json.dumps(_entry(state, v))}; fragments of one use case agree (DESIGN_REVIEW.md §3.78 point 5)")
                into[k] = (state, v, rel)
    # each value fits its parameter; what holds of several together, of the case's, whose fragments
    # may each give a part (RC4: each was judged with the abstract's defaults for the rest)
    errors = P.given_rules(ast, {k: v for k, (state, v, _) in given.items() if state != "required"},
                           name=" + ".join(sorted({rel for _, _, rel in given.values()})) or ast["name"])
    if errors:
        raise BuildError("\n  ".join(errors))
    for k, (state, v, rel) in given.items():
        states[k], sources[k] = (state, v), rel
    run = {k: (state, v) for k, (state, v, _) in run_given.items()}
    run_sources = {k: rel for k, (_, _, rel) in run_given.items()}
    # the rules: by state, never by name
    if freeze.get("defaults") == "locked":
        for k, (state, v) in states.items():
            if state == "default":
                states[k] = ("locked", v)
    if freeze.get("scale") == "required":
        for k, p in ast.get("params", {}).items():
            if p.get("scale"):
                if k in given and given[k][0] == "locked":
                    raise BuildError(f"params `{k}`: a `scale` parameter, which the rules make required, is locked by {sources[k]}")
                states[k] = ("required", None)
                sources[k] = "rules"
    if freeze.get("identity_options") == "locked":
        for k, (state, v) in run.items():
            if state == "default":
                run[k] = ("locked", v)
    out = {"name": ast["name"], "abstract": ast_rel, "ast_sha256": ast_sha,
           "params": {k: _entry(*states[k]) for k in sorted(states)},
           "sources": {k: sources[k] for k in sorted(sources)}}
    if run:
        out["run"] = {k: _entry(*run[k]) for k in sorted(run)}
        out["run_sources"] = {k: run_sources[k] for k in sorted(run_sources)}
    return out


def make_lock(case_dir, *, workloads, rules=None) -> dict:
    """The lock of the use case at `case_dir` (and of a benchmark entry, with `rules`)."""
    from .emit import load, sha256
    from .validate import validate
    # resolved: the mechanism and the name are read off its path, which `.` or `cases/NAME` do not spell
    case_dir, workloads = pathlib.Path(case_dir).resolve(), pathlib.Path(workloads)
    mechanism = case_dir.parent.parent
    check_case_keys(case_dir)
    asts, found = [], []
    for r in read_case(case_dir):
        ast_path = mechanism / f"{r['ast']}.ast.json"
        if any(p == ast_path for p, _ in found):   # `--case-run` names a run by its abstract
            raise BuildError(f"{case_dir / 'case.toml'}: a second [[run]] of `{r['ast']}` (a lock names each abstract once: another run of one is another case)")
        if not ast_path.exists():
            raise BuildError(f"{case_dir / 'case.toml'}: no abstract `{r['ast']}` in {mechanism} ({ast_path.name})")
        ast = load(ast_path)
        validate(ast, ast_path.name)
        asts.append(ast)
        found.append((ast_path, r["fragments"]))
    phases = set().union(*(_phase_labels(ast)[0] for ast in asts))
    rules_doc = load_rules(rules, phases) if rules else None
    freeze = (rules_doc or {}).get("freeze") or {}
    runs = [resolve_run(ast, _rel(path, workloads), sha256(ast), fragments, workloads, freeze) for ast, (path, fragments) in zip(asts, found)]
    lock = {"lock_version": LOCK_VERSION, "name": f"{mechanism.name}/{case_dir.name}"}
    attributes = read_case_attributes(case_dir)
    if attributes:
        lock["attributes"] = attributes
    if rules_doc and rules_doc.get("doc"):
        lock["doc"] = rules_doc["doc"]
    lock["runs"] = runs
    if freeze:
        lock["freeze"] = {k: freeze[k] for k in FREEZE if k in freeze}
    # the rules' constraints, then the case's own, which may read its parameters
    constraints = [(c, False) for c in (rules_doc or {}).get("constraints", [])] + [(c, True) for c in read_case_constraints(case_dir)]
    if constraints:
        lock["constraints"] = []
        for c, own in constraints:
            expr, names = parse_constraint(c["expr"], params=own, phases=phases)
            for ast in asts:
                check_names(c["expr"], names, ast)
            if own:
                check_param_names(c["expr"], names, asts)
            lock["constraints"].append({"text": c["expr"], "expr": expr, "names": names, **({"doc": c["doc"]} if "doc" in c else {}),
                                        **({"invalid": True} if c.get("invalid") else {})})
    frags = sorted({_rel(f, workloads): f for r in read_case(case_dir) for f in r["fragments"]}.items())
    lock["provenance"] = {
        "tool": "aeiou-params lock",
        # the case's path alone: its case.toml holds the catalog's attributes too, and what of it a
        # lock depends on, the runs' abstracts and fragments, is in the lock itself
        "case": _rel(case_dir / "case.toml", workloads),
        "fragments": [{"path": rel, "sha256": _sha(f)} for rel, f in frags],
        **({"rules": {"path": _rel(pathlib.Path(rules), workloads), "sha256": _sha(rules), "name": rules_doc.get("name")}} if rules_doc else {}),
    }
    return lock


def render(lock: dict) -> str:
    """The lock as its file holds it: indented, one parameter, source, and constraint to a
    line, so a lock's diff, what a reviewer reads (§3.78 point 12), is a line per value."""
    def one(v):
        return json.dumps(v, ensure_ascii=False, allow_nan=False)

    def table(d, ind):
        if not d:
            return "{}"
        pad = " " * ind
        return "{\n" + ",\n".join(f"{pad}  {one(k)}: {one(v)}" for k, v in d.items()) + f"\n{pad}}}"

    out = ["{"]
    items = []
    for k, v in lock.items():
        if k == "runs":
            runs = []
            for r in v:
                fields = []
                for rk, rv in r.items():
                    if rk in ("params", "sources", "run", "run_sources"):
                        fields.append(f'      {one(rk)}: {table(rv, 6)}')
                    else:
                        fields.append(f'      {one(rk)}: {one(rv)}')
                runs.append("    {\n" + ",\n".join(fields) + "\n    }")
            items.append('  "runs": [\n' + ",\n".join(runs) + "\n  ]")
        elif k == "constraints":
            items.append('  "constraints": [\n' + ",\n".join(f"    {one(c)}" for c in v) + "\n  ]")
        elif k == "provenance":
            items.append(f'  "provenance": {table(v, 2)}')
        else:
            items.append(f"  {one(k)}: {one(v)}")
    out.append(",\n".join(items))
    out.append("}")
    text = "\n".join(out) + "\n"
    assert json.loads(text) == lock
    return text


def stale(case_dir, *, workloads) -> str | None:
    """Why the committed lock of a case is not the one its inputs make now, or None. A case's
    committed lock is made without rules (a rules file is a benchmark's, outside the tree)."""
    f = pathlib.Path(case_dir) / LOCK_FILE
    if not f.exists():
        return f"no {LOCK_FILE}: make it with `aeiou-params lock {case_dir}`"
    try:
        want = render(make_lock(case_dir, workloads=workloads))
    except BuildError as e:
        return f"its use case does not resolve: {e}"
    if f.read_bytes() != want.encode("utf-8"):
        return f"{LOCK_FILE} is stale (its abstract, case.toml, or a fragment changed): remake it with `aeiou-params lock {case_dir}`"
    return None


def pins_what_is_there(f, workloads) -> bool:
    """Whether every abstract the lock `f` pins is still the one it was made of."""
    runs = json.loads(pathlib.Path(f).read_text(encoding="utf-8"))["runs"]
    return all((p := pathlib.Path(workloads) / r["abstract"]).is_file() and sha256(json.loads(p.read_text(encoding="utf-8"))) == r["ast_sha256"] for r in runs)


def cases_of(ast_path) -> list[pathlib.Path]:
    """The committed cases of the abstract at `ast_path` that have a lock: what `aeiou-build`
    re-locks after it rebuilt that abstract (§3.78 point 17)."""
    ast_path = pathlib.Path(ast_path)
    name = ast_path.name.removesuffix(".ast.json")
    out = []
    for lock in sorted((ast_path.parent / "cases").glob(f"*/{LOCK_FILE}")):
        try:
            runs = [r["ast"] for r in read_case(lock.parent)]
        except BuildError:
            continue
        if name in runs:
            out.append(lock.parent)
    return out


def workloads_of(path) -> pathlib.Path:
    """The `workloads/` directory above `path`."""
    for p in [pathlib.Path(path).resolve(), *pathlib.Path(path).resolve().parents]:
        if p.name == "workloads":
            return p
    raise BuildError(f"{path}: not under a `workloads/` directory: a lock names its abstract by its path below workloads/ (--workloads DIR)")
