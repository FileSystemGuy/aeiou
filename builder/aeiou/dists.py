"""Distribution constructors. Each returns a `Dist` node; nothing is drawn here."""
from __future__ import annotations

import math

from .nodes import BuildError, Dist, Draw, Cond, Expr, SeqOp, ast_of, lift, distref, Table, Param, _NO_ELSE

none = None   # the `none` outcome of a mixture arm


def _literal(x):
    """The value of a literal number, or None for a node (a parameter or formula, which the
    runner checks when it resolves the draw)."""
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _weight(w, what: str) -> float:
    """A literal weight: a finite, non-negative number."""
    if not isinstance(w, (int, float)) or isinstance(w, bool) or not math.isfinite(w) or w < 0:
        raise BuildError(f"{what} must be a finite non-negative number, got {w!r}")
    return w


def _bounds(kind: str, a: dict) -> None:
    """Literal `min` above literal `max` clamps every draw to a contradiction."""
    lo, hi = _literal(a.get("min")), _literal(a.get("max"))
    if lo is not None and hi is not None and lo > hi:
        raise BuildError(f"{kind}: min {lo} is above max {hi}")


def const(v) -> Dist:
    return Dist("const", lift(v, "const"))


def uniform(lo, hi) -> Dist:
    """Integer in [lo, hi)."""
    lo, hi = lift(lo, "uniform lo"), lift(hi, "uniform hi")
    if _literal(lo) is not None and _literal(hi) is not None and lo >= hi:
        raise BuildError(f"uniform: empty range [{lo}, {hi}): hi must be above lo")
    return Dist("uniform", {"lo": lo, "hi": hi})


def uniform64() -> Dist:
    """A fresh 64-bit identifier."""
    return Dist("uniform64", {})


def normal(mean, sd, *, min=None, max=None) -> Dist:
    a = {"mean": lift(mean, "normal mean"), "sd": lift(sd, "normal sd")}
    if min is not None:
        a["min"] = lift(min, "normal min")
    if max is not None:
        a["max"] = lift(max, "normal max")
    if _literal(a["sd"]) is not None and a["sd"] < 0:
        raise BuildError(f"normal: sd {a['sd']} is negative")
    _bounds("normal", a)
    return Dist("normal", a)


def lognormal(median, sigma, *, min=None, max=None) -> Dist:
    if _literal(sigma) is None or not math.isfinite(sigma) or sigma <= 0:
        raise BuildError(f"lognormal sigma must be a finite positive number, got {sigma!r}")
    a = {"median": lift(median, "lognormal median"), "sigma": float(sigma)}
    if _literal(a["median"]) is not None and a["median"] <= 0:
        raise BuildError(f"lognormal: median {a['median']} is not positive")
    if min is not None:
        a["min"] = lift(min, "lognormal min")
    if max is not None:
        a["max"] = lift(max, "lognormal max")
    _bounds("lognormal", a)
    return Dist("lognormal", a)


def empirical(values, weights=None) -> Dist:
    """Values with relative weights (equal if omitted). `values` may also be a dict
    value -> weight."""
    if isinstance(values, dict):
        values, weights = list(values), list(values.values())
    values = [lift(v, "empirical value") for v in values]
    if any(isinstance(v, Dist) for v in values) or not values:
        raise BuildError("empirical values must be non-empty scalars")
    weights = [1] * len(values) if weights is None else [lift(w, "empirical weight") for w in weights]
    if len(weights) != len(values):
        raise BuildError("empirical: values and weights differ in length")
    if sum(_weight(w, "empirical weight") for w in weights) <= 0:
        raise BuildError("empirical: total weight is zero")
    return Dist("empirical", {"values": values, "weights": weights})


def zipf(s) -> Dist:
    if _literal(s) is None or not math.isfinite(s) or s <= 0:
        raise BuildError(f"zipf s must be a finite positive number, got {s!r}")
    return Dist("zipf", {"s": float(s)})


def hotset(fraction, weight) -> Dist:
    if not (0 < fraction <= 1) or not (0 <= weight <= 1):
        raise BuildError("hotset needs 0 < fraction <= 1 and 0 <= weight <= 1")
    return Dist("hotset", {"fraction": float(fraction), "weight": float(weight)})


def mixture(*arms) -> Dist:
    """mixture((0.55, none), (0.45, lognormal(...)))  or  mixture({0.55: none, 0.45: d})."""
    if len(arms) == 1 and isinstance(arms[0], dict):
        arms = tuple(arms[0].items())
    out = []
    for arm in arms:
        if not (isinstance(arm, (tuple, list)) and len(arm) == 2):
            raise BuildError("each mixture arm is (weight, dist-or-none)")
        w, d = arm
        _weight(w, "mixture weight")
        out.append({"weight": w, "dist": None if d is None else distref(d)})
    if not out:
        raise BuildError("mixture needs at least one arm")
    if sum(a["weight"] for a in out) <= 0:
        raise BuildError("mixture: total weight is zero")
    return Dist("mixture", out)


def draw(dist) -> Draw:
    """A positional draw from a distribution, a parameter holding one, or a `when` that
    selects one."""
    return Draw(dist)


def when(test, then, otherwise) -> Cond:
    """Expression conditional. The arms may be expressions, distributions, or handles."""
    return Cond(test, then, otherwise)


def table(at, *, from_=None, keys=None, values=None, default=_NO_ELSE) -> Expr:
    """A value looked up by what holds `at` (contract 0.43, rule V52; `DESIGN_REVIEW.md` §3.100,
    "String operations and the contract's complex operations"). `from_`, the bands' lower
    bounds, not decreasing: entry i holds `at` when `from_[i] <= at < from_[i+1]`, the last open
    above; or `keys`, increasing: entry i holds `at` when `at == keys[i]`. Either a parameter
    array (`P.edges`) or a list of integers and parameters, fixed before the run. `values`, a
    value an entry, each an expression, a distribution, or a handle, evaluated only when chosen;
    without them the table gives the entry's place (for `from_` the number of bounds at or below
    `at`, 0 to n, never a miss; for `keys` the key's index). `default`, the value of a miss (`at`
    below the first bound, or no key equal): needed where a miss can be, refused where none can.
    A gap between bands is a band of its own, whose value is the default's."""
    if (from_ is None) == (keys is None):
        raise BuildError("table: one of `from_` and `keys` (V52)")
    exact = keys is not None
    bounds = keys if exact else from_
    what = "keys" if exact else "from"
    if isinstance(bounds, Param):
        n = None
    elif isinstance(bounds, (list, tuple)):
        bounds = [lift(x, f"table {what}") for x in bounds]
        for x in bounds:
            if not (isinstance(x, Param) or (isinstance(x, int) and not isinstance(x, bool))):
                raise BuildError(f"table: each of `{what}` is an integer literal or a parameter (V52)")
        lits = [x for x in bounds if not isinstance(x, Param)]
        if len(lits) == len(bounds):
            for x, y in zip(lits, lits[1:]):
                if (x >= y) if exact else (x > y):
                    raise BuildError(f"table: `{what}` not in order, {x} before {y} (V52)")
        n = len(bounds)
    else:
        raise BuildError(f"table: `{what}` is a parameter array or a list of integers and parameters (V52)")
    if values is not None:
        values = [lift(v, "table value") for v in values]
        if n is not None and len(values) != n:
            one, unit = ("key", "keys") if exact else ("bound", "bounds")
            raise BuildError(f"table: `values` holds {len(values)} for {n} {unit}; a value a {one} (V52)")
    misses = exact or values is not None
    if default is _NO_ELSE and misses:
        raise BuildError("table: `else` needed, the value of an `at` in no entry (V52)")
    if default is not _NO_ELSE and not misses:
        raise BuildError("table: a `from` without `values` never misses; no `else` (V52)")
    return Table(lift(at, "table at"), bounds, exact, values, default if default is _NO_ELSE else lift(default, "table else"))


def fresh(n) -> Expr:
    """A `seq` of `n` new blocks, new at every position and the same when `@` recomputes them
    (contract 0.16)."""
    return SeqOp("fresh", lift(n, "fresh"))


def shared(id, n) -> Expr:
    """A `seq` of the first `n` blocks of shared prefix `id`: the same in every lane, actor, and
    run, as a system prompt is every session's (contract 0.16)."""
    return SeqOp("shared", {"id": lift(id, "shared id"), "n": lift(n, "shared n")})


def prefix(seq, k) -> Expr:
    """The first `k` blocks of a `seq` (contract 0.16)."""
    return SeqOp("prefix", (lift(seq, "prefix"), lift(k, "prefix k")))


def cat(a, b) -> Expr:
    """One `seq` after another (contract 0.16)."""
    return SeqOp("cat", (lift(a, "cat"), lift(b, "cat")))


def seq_len(seq) -> Expr:
    """The blocks of a `seq` (contract 0.16)."""
    return SeqOp("seq_len", lift(seq, "seq_len"))


def chunk_key(seq, chunk, per) -> Expr:
    """The key of whole chunk `chunk` of `per` blocks of a `seq`: the chained hash of every
    block to its end, equal for two sequences exactly when they hold the same blocks up to it
    (contract 0.16)."""
    return SeqOp("chunk_key", {"seq": lift(seq, "chunk_key"), "chunk": lift(chunk, "chunk_key chunk"), "per": lift(per, "chunk_key per")})


PERMUTE_GENS = ("ior_lfsr",)


class _Permute(Expr):
    """A `permute` (contract 0.42, rule V49)."""
    __slots__ = ("gen", "args")

    def __init__(self, gen, args):
        self.gen, self.args = gen, args

    def ast(self):
        return {"permute": {"gen": self.gen, **{k: ast_of(v) for k, v in self.args.items()}}}


def permute(gen: str, *, n, seed, at) -> Expr:
    """Value `at` of the generator `gen`'s permutations of `0..n` (contract 0.42, rule V49), an
    integer from 0 to n - 1: `ior_lfsr`, IOR's `u_lfsr_range` over `n` blocks seeded by `seed`, a
    new permutation after every `n`. A pure function of its operands, not a draw."""
    if gen not in PERMUTE_GENS:
        raise BuildError(f"permute: generator {gen!r}, not one of {', '.join(PERMUTE_GENS)} (V49)")
    for k, v in (("n", n), ("at", at)):
        if isinstance(v, int) and not isinstance(v, bool) and v < (1 if k == "n" else 0):
            raise BuildError(f"permute: {k} {v}, not at least {1 if k == 'n' else 0} (V49)")
    return _Permute(gen, {"n": lift(n, "permute n"), "seed": lift(seed, "permute seed"), "at": lift(at, "permute at")})


CACHED = ("stored", "touched", "freed", "hits", "pos", "size")


def cached(attr: str) -> Expr:
    """An attribute of the entry a cache's `order` is computed for (contract 0.18, rule V33):
    `stored`, `touched`, `freed` (the cache's event counts when it was stored, last looked up,
    and last released), `hits`, `pos` (its index in the key range of the statement that last touched
    or stored it), or `size`."""
    from .nodes import Plain
    if attr not in CACHED:
        raise BuildError(f"cached: one of {', '.join(CACHED)}, got {attr!r}")
    return Plain({"cached": attr})


def now() -> Expr:
    """This lane's planned time in nanoseconds (contract 0.18, rule V30): only in a timeline,
    and not positional, so `@` and `prev` may not reach it."""
    from .nodes import Plain
    return Plain({"now": {}})


def demand_now() -> Expr:
    """This lane's demand clock in nanoseconds (contract 0.37, rule V41): its planned time with
    every op and wait taking none and a `compute`'s `recompute` none, a function of the demand;
    a `demand` and a `compute`'s `ns` may read it. Only in a timeline, and not positional."""
    from .nodes import Plain
    return Plain({"demand_now": {}})


def clock() -> Expr:
    """The run's clock in nanoseconds from its start (contract 0.41, rule V46): outside a
    timeline alone, and its value reaches only an `emit`, through `let`s, added and subtracted.
    0 in a dry run."""
    from .nodes import Plain
    return Plain({"clock": {}})


def word() -> Expr:
    """In a namespace's `content` alone (contract 0.41, rule V48): the index of the word made."""
    from .nodes import Plain
    return Plain({"word": {}})


def field(name: str) -> Expr:
    """In a namespace's `content` alone (contract 0.42, rule V48): the value of the written
    object's integer field `name`, so each object carries words of its own name."""
    from .nodes import Plain
    if not isinstance(name, str):
        raise BuildError(f"field: a field name, not {name!r}")
    return Plain({"field": name})


def victim() -> Expr:
    """The key of the entry an `on_evict` body runs for (contract 0.19, rule V35), as
    `chunk_key` gives it."""
    from .nodes import Plain
    return Plain({"victim": {}})


def member() -> Expr:
    """In an `on_evict` body, the member of the cache its victim was evicted from (contract
    0.31, rule V35; 0 for a cache declared without `count`): a server's files named by the
    server."""
    from .nodes import Plain
    return Plain({"member": {}})


def timed(every, when, count) -> dict:
    """A cache's timed eviction (contract 0.19, rule V33), for `cache(evict=...)`: at every
    planned instant k × `every` ns, if `when` holds, the `count` entries least in the cache's
    order that no lane holds are evicted, never at store. `when` and `count` read parameters,
    literals, and the cache's own `used` and `entries`, so `evict` is given as a function of the
    cache, `evict=lambda me: timed(every, me.used * 10 >= cap * 8, me.entries // 5)`; `every`
    reads parameters and literals."""
    return {"every": ast_of(lift(every, "evict every")), "when": ast_of(lift(when, "evict when")),
            "count": ast_of(lift(count, "evict count"))}


def lru() -> list:
    """The order that evicts the entry looked up longest ago first, and of the entries one
    statement touched or stored, which share its event, the one of the least index first:
    `[cached("touched"), cached("pos")]` (`pos` since contract 0.23, when a lookup became one
    event; before, it counted an event a key, in index order)."""
    return [cached("touched"), cached("pos")]


def quantile_at(seg, point, table, at=0, points: int = 1 << 16):
    """The value of a piecewise-linear quantile table at segment `seg` and `point` of `points`
    in it: `table[at + seg]` and the element after it, interpolated in integers. An expression,
    for a segment and a point drawn apart (an array's element); `quantile` draws both."""
    lo = table[at + seg]
    return lo + (table[at + seg + 1] - lo) * point // points


def quantile(c, name: str, table, widths, at=0, points: int = 1 << 16):
    """A draw from a piecewise-linear quantile table, what a fit of a trace produces: `table`
    (an array parameter) holds the values at the edges of `len(widths)` segments from index
    `at` on, a segment is drawn in proportion to its width (the grid's steps in probability)
    and a point uniformly in it, and the value is interpolated in integers. Library, not
    contract (ARCHITECTURE.md 7.1): two draws, `name_s` and `name_f`, and the binding `name`
    on the cursor `c`, over `empirical`, `uniform`, and array reads, nothing floating-point."""
    widths = list(widths)
    if not widths:
        raise BuildError(f"quantile `{name}`: a table has at least one segment")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or x < 0 for x in widths) or not sum(widths) > 0:
        raise BuildError(f"quantile `{name}`: widths are numbers, none below 0 and not all 0")
    if isinstance(points, bool) or not isinstance(points, int) or points < 1:
        raise BuildError(f"quantile `{name}`: points is a whole number of at least 1")
    seg = c.draw(name + "_s", empirical(list(range(len(widths))), widths))
    point = c.draw(name + "_f", uniform(0, points))
    return c.let(name, quantile_at(seg, point, table, at, points))


class Cache:
    """A cache of a timeline (contract 0.16, rule V33), one layer (contract 0.29): made by
    `cache(...)`, declared by `timeline(caches=[...])`, and named by the cursor's `holds`,
    `touch`, `store`, `probe`, and `lookup`. `used` and `entries` are its fill as expressions."""

    def __init__(self, node: dict):
        self.node = node
        self.name = node["name"]

    @property
    def used(self) -> Expr:
        """What the cache holds, its entries' size in its unit, at the lane's planned instant
        (contract 0.29; `used: NAME` in the document): read where it stands, nothing changed, on
        a lane of the timeline that declares the cache; in the cache's own `evict`, its fill at
        the tick. A `let` of it is not reached by `@`; `prev` carries it."""
        from .nodes import Plain
        return Plain({"used": self.name})

    @property
    def entries(self) -> Expr:
        """How many entries the cache holds; where and how `used` is read (contract 0.29)."""
        from .nodes import Plain
        return Plain({"entries": self.name})

    def __getitem__(self, index) -> "Member":
        """Member `index` of a cache declared `count` times (contract 0.31): a cache of its own,
        named so by `holds`, `touch`, `store`, `probe`, and `lookup`, its fill `.used` and
        `.entries`. The cache itself names member 0."""
        return Member(self, index)


class Member:
    """Member `index` of a cache declared `count` times (contract 0.31): `cache[index]`."""

    def __init__(self, cache: Cache, index):
        from .nodes import ast_of, lift
        self.cache = cache
        self.name = cache.name
        self.index = ast_of(lift(index, f"cache {cache.name} index"))

    @property
    def used(self) -> Expr:
        """The member's fill, as `Cache.used` (contract 0.31: `used: {cache, index}`)."""
        from .nodes import Plain
        return Plain({"used": {"cache": self.name, "index": self.index}})

    @property
    def entries(self) -> Expr:
        """How many entries the member holds (contract 0.31)."""
        from .nodes import Plain
        return Plain({"entries": {"cache": self.name, "index": self.index}})


def cache(name: str, order=None, capacity=None, unit: str = "entries", full: str = "skip", evict=None,
          on_evict=None, count=None) -> Cache:
    """A cache of a timeline (contracts 0.16 and 0.18, rule V33; one layer since 0.29, where
    `tier(...)` made a tier of one): at most `capacity` (in entries or bytes) of entries no
    lane holds evicted least `order` first (a list of integer expressions over `cached` and
    parameters, compared in turn; `lru()` for the entry looked up longest ago), never one a lane
    holds. With no `order`, nothing is evicted. `full`, what a store finding no room and no
    victim does: `skip` it, `wait` (the lane waits for a release, first come first), or `fail`.
    `evict` (contract 0.19), `timed(...)` or a function of this cache that returns it
    (`lambda me: timed(every, me.used >= mark, me.entries // 5)`): victims taken at planned
    ticks instead of at store. `on_evict` (contract 0.19, rule V35), `(lanes, fn)`: each victim
    runs the statements `fn(b)` writes on the builder `b` it is given, with `victim()` its key,
    victim i of a batch on eviction lane i mod `lanes`. Two layers of an application are two
    caches; what a lookup over both finds is written from `holds` and the set functions.
    `count` (contract 0.31, parameters and literals): so many members, each a cache of its own
    with this declaration's capacity, order, and rules, named `cache[index]` (one engine's pool
    of a node's several, one server's tier); a timed member ticks by its own fill, its victims on
    eviction lanes of its own. An `on_evict` body of a cache with timed eviction may `b.keep()`
    (contract 0.34, rule V39): the victim stays in its place, to be taken again."""
    from .nodes import check_ident
    check_ident(name, "cache")
    if unit not in ("entries", "bytes"):
        raise BuildError(f"cache {name!r}: unit is `entries` or `bytes`, got {unit!r}")
    if full not in ("skip", "wait", "fail"):
        raise BuildError(f"cache {name!r}: full is `skip`, `wait`, or `fail`, got {full!r}")
    if capacity is None and (order is not None or full != "skip"):
        raise BuildError(f"cache {name!r}: an `order` or a `full` other than `skip` needs a capacity (V33)")
    if order is not None and not order:
        raise BuildError(f"cache {name!r}: an empty `order` (V33)")
    t = {"name": name}
    if order is not None:
        t["order"] = [ast_of(lift(e, f"cache {name} order")) for e in order]
    if capacity is not None:
        t["capacity"] = ast_of(lift(capacity, f"cache {name} capacity"))
    if count is not None:
        t["count"] = ast_of(lift(count, f"cache {name} count"))
    if unit != "entries":
        t["unit"] = unit
    if full != "skip":
        t["full"] = full
    me = Cache(t)
    if evict is not None:
        if capacity is None or order is None:
            raise BuildError(f"cache {name!r}: `evict` needs a capacity and an order (V33)")
        rule = evict(me) if callable(evict) else evict
        if not isinstance(rule, dict) or set(rule) != {"every", "when", "count"}:
            raise BuildError(f"cache {name!r}: `evict` is timed(...), or a function of the cache that returns it")
        t["evict"] = dict(rule)
    if on_evict is not None:
        lanes, fn = on_evict
        if order is None:
            raise BuildError(f"cache {name!r}: `on_evict` with no `order`, so nothing is evicted (V35)")
        if not callable(fn):
            raise BuildError(f"cache {name!r}: `on_evict` is (lanes, fn), fn writing the body")
        t["on_evict"] = {"lanes": ast_of(lift(lanes, f"cache {name} on_evict lanes")), "body": fn}
    return me


def ceil_div(a, b):
    from .nodes import Op
    return Op("ceil_div", (lift(a, "ceil_div"), lift(b, "ceil_div")))


def min_(a, b):
    from .nodes import Op
    return Op("min", (lift(a, "min"), lift(b, "min")))


def max_(a, b):
    from .nodes import Op
    return Op("max", (lift(a, "max"), lift(b, "max")))
