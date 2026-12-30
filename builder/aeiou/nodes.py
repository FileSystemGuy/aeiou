"""Symbolic nodes: expressions, distributions, and handles.

Every value an abstract computes at run time is a node here, never a Python number. Arithmetic
and comparison operators on nodes build more nodes (`Op`), so `step % P.sync_every == 0` is a
formula, not a boolean. A node has no truth value, cannot be iterated, and cannot be converted
to an int or a string: Python control flow over a node is a TypeError that tells the author to use the
cursor's `loop` / `when` instead (GRAMMAR_OPTIONS.md Option D, "the one discipline").

`ast()` on any node returns the externally tagged JSON form of schema/abstract-ast.schema.json.
"""
from __future__ import annotations

import re
from typing import Any

IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")


class BuildError(Exception):
    """A mistake the builder can see at construction time."""


def check_ident(name: str, what: str = "identifier") -> str:
    if not isinstance(name, str) or not IDENT.match(name) or len(name) > 64:
        raise BuildError(f"{what} {name!r} must match [a-z_][a-z0-9_]* (at most 64 chars)")
    return name


# ----------------------------------------------------------------------------------------------
# lifting
# ----------------------------------------------------------------------------------------------

Literal = int | float | bool | str | None

# The contract's integers are 64-bit signed (schema/README.md §1); a Python int is unbounded,
# and one outside this range would parse and hash differently in the runner.
I64_MIN, I64_MAX = -2 ** 63, 2 ** 63 - 1


def lift(x: Any, what: str = "value") -> Any:
    """A JSON scalar stays a scalar (integral floats within the 64-bit range become ints); a
    node stays a node. An int outside the 64-bit signed range is refused."""
    if isinstance(x, Node):
        return x
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, int):
        if not I64_MIN <= x <= I64_MAX:
            raise BuildError(f"{what}: integer {x} is outside the 64-bit signed range of the contract's "
                             f"integers (-2^63 to 2^63-1)")
        return x
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            raise BuildError(f"{what}: non-finite float")
        return int(x) if x.is_integer() and -2.0 ** 63 <= x < 2.0 ** 63 else x
    if callable(x):
        raise BuildError(f"{what}: nodes hold no callables; write the formula with node arithmetic")
    raise BuildError(f"{what}: cannot use {type(x).__name__} in an abstract; expected a number, "
                     f"string, bool, None, or a node")


def ast_of(x: Any) -> Any:
    x = lift(x)
    return x.ast() if isinstance(x, Node) else x


# ----------------------------------------------------------------------------------------------
# base classes
# ----------------------------------------------------------------------------------------------

class Node:
    __slots__ = ()

    def ast(self) -> Any:
        raise NotImplementedError

    # Python control flow over a symbolic value is the error JAX raises for a traced value.
    def __bool__(self):
        raise TypeError(f"{self!r} is symbolic and has no truth value; use cursor.when(...) "
                        f"for a statement conditional or when(c, a, b) for an expression")

    def __iter__(self):
        raise TypeError(f"{self!r} is symbolic and cannot be iterated; use cursor.loop(...)")

    def __int__(self):
        raise TypeError(f"{self!r} is symbolic; it has no value at build time (a loop over it is cursor.loop(name, n), not range(n))")

    __float__ = __index__ = __int__

    # an f-string would hold the node's repr: one literal name for every iteration (RC2)
    def __str__(self):
        raise TypeError(f"{self!r} is symbolic and has no text at build time: in a string it would be one literal for "
                        f"every iteration; give the node itself where the name is made (a namespace's field, a phase's "
                        f"name), or print its repr()")

    def __format__(self, spec):
        return str(self)

    __hash__ = object.__hash__

    def __repr__(self):
        return f"<{type(self).__name__} {self.ast()!r}>"


class Expr(Node):
    """A scalar-valued positional expression."""
    __slots__ = ()

    def _bin(self, kind, other, swap=False):
        a, b = self, lift(other, kind)
        return Op(kind, (b, a) if swap else (a, b))

    def __add__(self, o): return self._bin("add", o)
    def __radd__(self, o): return self._bin("add", o, True)
    def __sub__(self, o): return self._bin("sub", o)
    def __rsub__(self, o): return self._bin("sub", o, True)
    def __mul__(self, o): return self._bin("mul", o)
    def __rmul__(self, o): return self._bin("mul", o, True)
    def __floordiv__(self, o): return self._bin("div", o)
    def __rfloordiv__(self, o): return self._bin("div", o, True)
    def __mod__(self, o): return self._bin("mod", o)
    def __rmod__(self, o): return self._bin("mod", o, True)
    def __neg__(self): return Op("neg", self)

    def __truediv__(self, o):
        raise TypeError("`/` is not defined on symbolic values: use `//` (floor) or ceil_div(a, b)")
    __rtruediv__ = __truediv__

    def __eq__(self, o): return self._bin("eq", o)          # noqa: E301
    def __ne__(self, o): return self._bin("ne", o)
    def __lt__(self, o): return self._bin("lt", o)
    def __le__(self, o): return self._bin("le", o)
    def __gt__(self, o): return self._bin("gt", o)
    def __ge__(self, o): return self._bin("ge", o)
    def __and__(self, o): return self._bin("and", o)
    def __rand__(self, o): return self._bin("and", o, True)
    def __or__(self, o): return self._bin("or", o)
    def __ror__(self, o): return self._bin("or", o, True)
    def __invert__(self): return Op("not", self)
    __hash__ = object.__hash__


class Dist(Node):
    """A distribution literal. `draw(d)` is the positional draw; a distribution is also a
    legal parameter default and a legal `size` of a dataset."""
    __slots__ = ("kind", "args")

    def __init__(self, kind: str, args: Any):
        self.kind, self.args = kind, args

    def ast(self):
        return {self.kind: _ast_dist_args(self.args)}

    def lower_bound(self, number=None) -> float | None:
        """Provable minimum of a draw, or None. Used by the `at` rule (schema/README.md V3).
        `number` gives the number a node is known to be (a parameter's default), or None."""
        a = self.args
        num = lambda e: (e if isinstance(e, (int, float)) and not isinstance(e, bool)
                         else number(e) if number is not None else None)
        if self.kind == "const":
            return a if isinstance(a, (int, float)) and not isinstance(a, bool) else None
        if self.kind == "uniform":
            lo = a["lo"]
            return lo if isinstance(lo, (int, float)) else None
        if self.kind in ("normal", "lognormal"):
            # the runner clamps to `min` and then to `max`: `min` bounds a draw only when no
            # `max` below it can win (none, or one known and not below it)
            lo = a.get("min")
            if not isinstance(lo, (int, float)) or isinstance(lo, bool):
                return None
            if "max" in a:
                hi = num(a["max"])
                if hi is None or hi < lo:
                    return None
            return lo
        if self.kind == "empirical":
            vs = a["values"]
            return min(vs) if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vs) else None
        if self.kind == "mixture":
            los = [arm["dist"] for arm in a if arm["dist"] is not None]
            bounds = [lower_bound_of(d, number) for d in los]
            return min(bounds) if bounds and all(b is not None for b in bounds) else None
        return None


def _ast_dist_args(a):
    if isinstance(a, dict):
        return {k: _ast_dist_args(v) for k, v in a.items()}
    if isinstance(a, list):
        return [_ast_dist_args(v) for v in a]
    return ast_of(a)


def lower_bound_of(d: Any, number=None) -> float | None:
    """Lower bound of a serialized distribution (dict) or Dist."""
    if isinstance(d, Dist):
        return d.lower_bound(number)
    if isinstance(d, dict) and len(d) == 1:
        k, a = next(iter(d.items()))
        return Dist(k, a).lower_bound(number)
    return None


class Handle(Node):
    """A reference to a file, directory, sample, region, chunk object, or namespace object."""
    __slots__ = ()

    @property
    def size(self) -> Expr:
        return Meta("size", self)

    @property
    def offset(self) -> Expr:
        return Meta("offset", self)

    @property
    def unit_index(self) -> Expr:
        """Index, within its file, of the unit (row group, record batch, chunk) holding this
        sample; a unit handle's own index."""
        return Meta("unit_index", self)

    @property
    def units(self) -> Expr:
        """Number of units in this file (of a file, sample, or unit handle)."""
        return Meta("units", self)

    def unit(self, index=None) -> "Handle":
        """Unit `index` of this file; with no index, the unit holding this sample. Its
        `.offset` and `.size` are the unit's extent in the file, framing included."""
        return UnitHandle(self, index)

    def column(self, index) -> "Handle":
        """Column chunk `index` of this unit (or of the unit holding this sample)."""
        return ColumnHandle(self, index)

    @property
    def chunks(self) -> Expr:
        return Meta("chunks", self)

    def chunk(self, k) -> "Handle":
        """Chunk object `k` of a chunk-realized file."""
        return FileOf(self, k)

    @property
    def container(self) -> "Handle":
        """The container file holding this sample (a sample handle used as a file already
        means its container; this spells it out)."""
        return FileOf(self, None)


# ----------------------------------------------------------------------------------------------
# expressions
# ----------------------------------------------------------------------------------------------

class Op(Expr):
    __slots__ = ("kind", "args")
    UNARY = {"neg", "not"}

    def __init__(self, kind: str, args):
        self.kind, self.args = kind, args

    def ast(self):
        if self.kind in self.UNARY:
            return {self.kind: ast_of(self.args)}
        return {self.kind: [ast_of(a) for a in self.args]}


class Param(Expr):
    """A reference to a named parameter. Indexing (`P.xs[t]`) is `elem`; `.len` / `.sum` are
    the array reductions."""
    __slots__ = ("name", "_default")

    def __init__(self, name: str, default: Any = None):
        self.name, self._default = check_ident(name, "parameter"), default

    def ast(self):
        return {"param": self.name}

    def __getitem__(self, i):
        return Elem(self.name, i)

    @property
    def len(self) -> Expr:
        return Reduce("len", self.name)

    @property
    def sum(self) -> Expr:
        return Reduce("sum", self.name)


class Index(Expr):
    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = check_ident(name, "loop index")

    def ast(self):
        return {"index": self.name}


class Ref(Expr, Handle):
    """A let binding. It is an expression or a handle depending on what it bound."""
    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = check_ident(name, "binding")

    def ast(self):
        return {"ref": self.name}

    def at(self, index) -> Expr:
        """The value this binding takes at another index of its enclosing loop (`x @ i`)."""
        return At(self.name, index)

    def prev(self, init) -> Expr:
        """The value this binding, a `let` directly in a loop's body, took in the previous
        iteration of that loop; `init` in its first (contract 0.15, rule V31)."""
        return Prev(self.name, init)

    __hash__ = object.__hash__


class Prev(Expr):
    __slots__ = ("name", "init")

    def __init__(self, name: str, init):
        self.name, self.init = check_ident(name, "binding"), lift(init, "prev init")

    def ast(self):
        return {"prev": {"ref": self.name, "init": ast_of(self.init)}}


class Published(Expr):
    """The entries a timeline holds before this step (contract 0.15, rule V30), in `group`
    (contract 0.17; group 0 when None)."""
    __slots__ = ("timeline", "group")

    def __init__(self, timeline: str, group=None):
        self.timeline = check_ident(timeline, "timeline")
        self.group = None if group is None else lift(group, "published group")

    def ast(self):
        if self.group is None:
            return {"published": self.timeline}
        return {"published": {"timeline": self.timeline, "group": ast_of(self.group)}}


class Entry(Expr):
    """Value `key` of a timeline's entry `index`, in planned order (rule V30)."""
    __slots__ = ("timeline", "index", "key", "group")

    def __init__(self, timeline: str, index, key: str, group=None):
        self.timeline, self.index, self.key = check_ident(timeline, "timeline"), lift(index, "entry index"), check_ident(key, "entry key")
        self.group = None if group is None else lift(group, "entry group")

    def ast(self):
        e = {"timeline": self.timeline}
        if self.group is not None:
            e["group"] = ast_of(self.group)
        e.update(index=ast_of(self.index), key=self.key)
        return {"entry": e}


class SeqOp(Expr):
    """A `seq` expression (contract 0.16): `fresh`, `shared`, `prefix`, `cat`, `seq_len`,
    `chunk_key`."""
    __slots__ = ("kind", "args")

    def __init__(self, kind: str, args):
        self.kind, self.args = kind, args

    def ast(self):
        a = self.args
        if self.kind in ("fresh", "seq_len"):
            return {self.kind: ast_of(a)}
        if isinstance(a, dict):
            return {self.kind: {k: ast_of(v) for k, v in a.items()}}
        return {self.kind: [ast_of(x) for x in a]}


class Plain(Expr):
    """An expression with no operands, as written (contracts 0.18, 0.19, and 0.29): `now`,
    `cached`, `victim`, and a cache's `used` and `entries`."""
    __slots__ = ("node",)

    def __init__(self, node: dict):
        self.node = node

    def ast(self):
        return dict(self.node)


class At(Expr):
    __slots__ = ("name", "index")

    def __init__(self, name: str, index):
        self.name, self.index = name, lift(index, "at index")

    def ast(self):
        return {"at": {"ref": self.name, "index": ast_of(self.index)}}


class Actor(Expr):
    __slots__ = ("which",)

    def __init__(self, which: str):
        self.which = which

    def ast(self):
        return {"actor": self.which}


class Draw(Expr):
    __slots__ = ("dist",)

    def __init__(self, dist):
        self.dist = distref(dist)

    def ast(self):
        return {"draw": ast_of(self.dist)}


class Elem(Expr):
    __slots__ = ("array", "index")

    def __init__(self, array: str, index):
        self.array, self.index = array, lift(index, "elem index")

    def ast(self):
        return {"elem": {"array": self.array, "index": ast_of(self.index)}}


class SetMeasure(Expr):
    """`run` or `below` of an array a `holds` or a `set` bound (contract 0.28)."""
    __slots__ = ("kind", "array", "at")

    def __init__(self, kind: str, array: str, at):
        self.kind, self.array, self.at = kind, array, lift(at, kind)

    def ast(self):
        return {self.kind: {"array": self.array, "from" if self.kind == "run" else "bound": ast_of(self.at)}}


class Reduce(Expr):
    __slots__ = ("kind", "array")

    def __init__(self, kind: str, array: str):
        self.kind, self.array = kind, array

    def ast(self):
        return {self.kind: self.array}


class Meta(Expr):
    """size / offset / unit_index / units / chunks of a handle."""
    __slots__ = ("kind", "handle")

    def __init__(self, kind: str, handle: Handle):
        if not isinstance(handle, Handle):
            raise BuildError(f"{kind}() needs a handle, got {handle!r}")
        self.kind, self.handle = kind, handle

    def ast(self):
        return {self.kind: self.handle.ast()}


class DatasetMeta(Expr):
    """count / dirs of a dataset."""
    __slots__ = ("kind", "dataset")

    def __init__(self, kind: str, dataset: str):
        self.kind, self.dataset = kind, dataset

    def ast(self):
        return {self.kind: self.dataset}


class Cond(Expr):
    """Expression conditional; arms may be expressions, distributions, or handles."""
    __slots__ = ("test", "then", "otherwise")

    def __init__(self, test, then, otherwise):
        self.test = lift(test, "when test")
        self.then = lift(then, "when then")
        self.otherwise = lift(otherwise, "when else")

    def ast(self):
        return {"cond": {"if": ast_of(self.test), "then": ast_of(self.then), "else": ast_of(self.otherwise)}}


class Table(Expr):
    """A `table` (contract 0.43, rule V52): `at` looked up by the band (`from`) or the key
    (`keys`) that holds it; arms may be expressions, distributions, or handles."""
    __slots__ = ("at", "bounds", "exact", "values", "otherwise")

    def __init__(self, at, bounds, exact, values, otherwise):
        self.at, self.bounds, self.exact, self.values, self.otherwise = at, bounds, exact, values, otherwise

    def ast(self):
        b = self.bounds.name if isinstance(self.bounds, Param) else [ast_of(x) for x in self.bounds]
        out = {"at": ast_of(self.at), ("keys" if self.exact else "from"): b}
        if self.values is not None:
            out["values"] = [ast_of(v) for v in self.values]
        if self.otherwise is not _NO_ELSE:
            out["else"] = ast_of(self.otherwise)
        return {"table": out}


class _NoElse:
    def __repr__(self):
        return "<no else>"


_NO_ELSE = _NoElse()


class NameMatches(Expr):
    """A `name_matches` (contract 0.43, rule V51): whether the name `of` ends in matches a glob."""
    __slots__ = ("of", "glob")

    def __init__(self, of, glob):
        self.of, self.glob = of, glob

    def ast(self):
        return {"name_matches": {"of": ast_of(self.of), "glob": self.glob}}


def distref(d) -> Any:
    """A distribution or an expression that evaluates to one (a param, a cond, a table)."""
    if isinstance(d, (Dist, Param, Cond, Table)):
        return d
    raise BuildError(f"expected a distribution, a parameter holding one, or when() or table() "
                     f"selecting one; got {d!r}")


# ----------------------------------------------------------------------------------------------
# handles
# ----------------------------------------------------------------------------------------------

class FileHandle(Handle):
    __slots__ = ("dataset", "id")

    def __init__(self, dataset: str, id):
        self.dataset, self.id = dataset, lift(id, "file id")

    def ast(self):
        return {"file": {"dataset": self.dataset, "id": ast_of(self.id)}}


class FileOf(Handle):
    __slots__ = ("of", "k")

    def __init__(self, of: Handle, k):
        if not isinstance(of, Handle):
            raise BuildError(f"file-of needs a handle, got {of!r}")
        self.of, self.k = of, lift(k, "chunk")

    def ast(self):
        a = {"of": self.of.ast()}
        if self.k is not None:
            a["chunk"] = ast_of(self.k)
        return {"file": a}


class UnitHandle(Handle):
    __slots__ = ("of", "index")

    def __init__(self, of: Handle, index):
        if not isinstance(of, Handle):
            raise BuildError(f"unit() needs a handle, got {of!r}")
        self.of, self.index = of, None if index is None else lift(index, "unit index")

    def ast(self):
        a = {"of": self.of.ast()}
        if self.index is not None:
            a["index"] = ast_of(self.index)
        return {"unit": a}


class ColumnHandle(Handle):
    __slots__ = ("of", "index")

    def __init__(self, of: Handle, index):
        if not isinstance(of, Handle):
            raise BuildError(f"column() needs a handle, got {of!r}")
        self.of, self.index = of, lift(index, "column index")

    def ast(self):
        return {"column": {"of": self.of.ast(), "index": ast_of(self.index)}}


class DirHandle(Handle):
    __slots__ = ("dataset", "id")

    def __init__(self, dataset: str, id):
        self.dataset, self.id = dataset, lift(id, "dir id")

    def ast(self):
        return {"dir": {"dataset": self.dataset, "id": ast_of(self.id)}}


class InventoryHandle(Handle):
    """The inventory of a dataset (contract 0.9): the file list its `inventory` names."""
    __slots__ = ("dataset",)

    def __init__(self, dataset: str):
        self.dataset = dataset

    def ast(self):
        return {"inventory": self.dataset}


class ObjectHandle(Handle):
    __slots__ = ("namespace", "fields")

    def __init__(self, namespace: str, fields: dict):
        self.namespace = namespace
        self.fields = {k: lift(v, f"field {k}") for k, v in fields.items()}

    def ast(self):
        return {"object": {"namespace": self.namespace,
                           "fields": {k: ast_of(v) for k, v in self.fields.items()}}}


class Consume(Handle):
    __slots__ = ("dataset",)

    def __init__(self, dataset: str):
        self.dataset = dataset

    def ast(self):
        return {"consume": self.dataset}


class Pick(Handle):
    __slots__ = ("dataset", "dist")

    def __init__(self, dataset: str, dist=None):
        self.dataset = dataset
        self.dist = None if dist is None else distref(dist)

    def ast(self):
        a = {"dataset": self.dataset}
        if self.dist is not None:
            a["dist"] = ast_of(self.dist)
        return {"pick": a}


# ----------------------------------------------------------------------------------------------
# walking
# ----------------------------------------------------------------------------------------------

def walk(x: Any):
    """Yield every node inside a node or serialized value (depth-first)."""
    if isinstance(x, Node):
        yield x
        for attr in _children(x):
            yield from walk(attr)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from walk(v)
    elif isinstance(x, dict):
        for v in x.values():
            yield from walk(v)


def _children(n: Node):
    for cls in type(n).__mro__:
        for slot in getattr(cls, "__slots__", ()):
            if slot.startswith("_"):
                continue
            v = getattr(n, slot, None)
            if isinstance(v, (Node, list, tuple, dict)):
                yield v
