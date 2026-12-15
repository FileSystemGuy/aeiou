"""The Workload builder: declarations (params, datasets, namespaces, actors) and the Cursor
that appends statements to an actor body.

Python control flow runs at build time and generates structure; cursor control flow (`loop`,
`parallel`, `when`, `every`, `choose`) becomes AST nodes and runs at execution time. The
`with` blocks push a body, hand back a symbolic index or a sub-cursor, and pop on exit.
"""
from __future__ import annotations

import builtins
import contextlib
import math
import re
import sys
import typing
from typing import Any

from .pattern import Pattern
from .nodes import (Actor, At, BuildError, Consume, Cond, DatasetMeta, DirHandle, Dist, Draw, Elem, SetMeasure, Entry,
                    InventoryHandle, Expr, FileHandle, FileOf, Handle, Index, Node, ObjectHandle, Op, Param,
                    Pick, Published, Reduce, Ref, ast_of, check_ident, distref, lift, lower_bound_of, walk)

OPEN_FLAGS = ("RDONLY", "WRONLY", "RDWR", "CREAT", "TRUNC", "EXCL", "APPEND", "CLOEXEC",
              "DIRECTORY", "DIRECT", "SYNC", "DSYNC", "NOATIME", "NOFOLLOW")
IOCTLS = ("TCGETS", "FIONREAD", "BLKGETSIZE64")
ADVICE = ("NORMAL", "RANDOM", "SEQUENTIAL", "WILLNEED", "DONTNEED", "NOREUSE")
FALLOC_FLAGS = ("KEEP_SIZE", "PUNCH_HOLE", "COLLAPSE_RANGE", "ZERO_RANGE", "INSERT_RANGE", "UNSHARE_RANGE",
                "WRITE_ZEROES")


def falloc_refused(mode):
    """Why a `fallocate` mode is not one the kernel takes (`vfs_fallocate`), in the reference
    checker's words (schema/check.py, validate.rs), or None (V29)."""
    ops = [f for f in mode if f != "KEEP_SIZE"]
    keep = "KEEP_SIZE" in mode
    if builtins.len(ops) > 1:
        return f"{ops[0]} and {ops[1]} together: a mode is at most one operation"
    if ops == ["PUNCH_HOLE"] and not keep:
        return "PUNCH_HOLE without KEEP_SIZE: a hole is punched only with KEEP_SIZE"
    if ops and ops[0] in ("COLLAPSE_RANGE", "INSERT_RANGE", "WRITE_ZEROES") and keep:
        return f"{ops[0]} with KEEP_SIZE: it takes no other flag"
    return None
LAYOUTS = ("whole", "chunked", "compound", "array")
ACCESSES = ("map", "stream", "indexed")
FRAMING_KEYS = ("unit", "file_header", "file_header_per_sample", "file_header_per_unit", "file_footer",
               "file_footer_per_sample", "file_footer_per_unit", "file_align", "unit_header",
               "unit_header_per_sample", "unit_footer", "unit_footer_per_sample", "unit_align", "columns", "writer")
COLUMN_KEYS = ("header", "fixed", "weight", "row_header", "row_footer", "row_align", "align")
WHENCE = ("SET", "CUR", "END")
ERRNO = re.compile(r"^E[A-Z0-9]{1,15}$")
RESERVED_PREFIX = ".aeiou"      # V13: the dataset manifest `.aeiou-dataset.json` and future sidecars
WRITE_FLAGS = {"WRONLY", "RDWR", "CREAT", "TRUNC", "APPEND"}
FIELD = re.compile(r"\{([a-z_][a-z0-9_]*)(?:\s+(?:div|mod)\s+(?:\d+|[a-z_][a-z0-9_]*))?(?::[^}]*)?\}")

gpu_id = Actor("id")        # this actor's global id
actor_count = Actor("count")


def _expect(expect):
    if expect is None:
        return None
    if isinstance(expect, str):
        expect = [expect]
    expect = list(expect)
    for e in expect:
        if not isinstance(e, str) or not ERRNO.match(e):
            raise BuildError(f"expect: {e!r} is not an errno name")
    if len(set(expect)) != len(expect):
        raise BuildError("expect: duplicate errno")
    return expect or None


def _flags(flags):
    if isinstance(flags, str):
        flags = [f.strip() for f in flags.replace(",", "|").split("|") if f.strip()]
    flags = list(flags)
    for f in flags:
        if f not in OPEN_FLAGS:
            raise BuildError(f"open: unknown flag {f!r}; known: {', '.join(OPEN_FLAGS)}")
    if len(set(flags)) != len(flags):
        raise BuildError("open: duplicate flag")
    if not flags:
        raise BuildError("open: at least one flag")
    return flags


def _handle(h, what="file") -> Handle:
    if not isinstance(h, Handle):
        raise BuildError(f"{what}: expected a handle (a binding, dataset file/dir, or namespace "
                         f"object), got {h!r}")
    return h


def _reserved(pattern: str, what: str):
    for comp in pattern.split("/"):
        if comp.startswith(RESERVED_PREFIX):
            raise BuildError(f"{what}: path component {comp!r} begins with {RESERVED_PREFIX!r}, which is "
                             f"reserved for the dataset manifest (schema/README.md V13)")


def _protocol(protocol, what: str) -> None:
    """A dataset's or namespace's protocol (contract 0.6; `s3` was `object` until 0.7): `posix`
    (absent) or `s3`."""
    if protocol is not None and protocol not in ("posix", "s3"):
        raise BuildError(f"{what}: protocol must be posix or s3")

def _root(pattern: str) -> str:
    return pattern.split("{", 1)[0].rpartition("/")[0]


def _field_glob(component: str) -> re.Pattern:
    """The names a pattern component can produce: each field one or more of the characters an
    integer field formats to."""
    parts = re.split(r"\{[^}]*\}", component)
    return re.compile("[0-9a-f -]+".join(re.escape(p) for p in parts))


def _inventory(name: str, pattern: str, access: str, inv) -> dict:
    """V22: an inventory of a consumed dataset, a constant file name directly in its root that
    the pattern cannot produce there."""
    if not isinstance(inv, dict) or set(inv) != {"name", "entry"}:
        raise BuildError(f"dataset {name}: inventory is {{'name': file, 'entry': bytes}}")
    n = inv["name"]
    if access not in ("map", "stream"):
        raise BuildError(f"dataset {name}: only a consumed dataset (`map` or `stream`) has an inventory (V22)")
    if not isinstance(n, str) or n in ("", ".", "..") or any(c in n for c in "/{}"):
        raise BuildError(f"dataset {name}: inventory name {n!r} is not a file name: it lies directly in "
                         f"the dataset's root, a constant (V22)")
    if n.startswith(RESERVED_PREFIX):
        raise BuildError(f"dataset {name}: inventory name {n!r} begins with {RESERVED_PREFIX!r}, reserved "
                         f"for the dataset manifest (V13)")
    root = _root(pattern)
    sibling = (pattern[len(root) + 1:] if root else pattern).split("/")[0]
    if _field_glob(sibling).fullmatch(n):
        raise BuildError(f"dataset {name}: inventory name {n!r} is a name the pattern {pattern!r} can "
                         f"produce in the dataset's root (V22)")
    return {"name": n, "entry": lift(inv["entry"], "inventory entry")}


def _strip_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


# ----------------------------------------------------------------------------------------------
# declarations
# ----------------------------------------------------------------------------------------------

class Params:
    """Attribute view of a workload's parameters: `P.steps` is a `Param` node."""

    def __init__(self, wl: "Workload"):
        object.__setattr__(self, "_wl", wl)

    def __getattr__(self, name):
        # the runner's: the replicas and GPUs (contract 0.32), the hosts (`--ranks`) and the
        # instances on host 0 (contract 0.41)
        if name in ("replicas", "gpus", "hosts", "host_ranks"):
            from .nodes import Param
            return Param(name)
        try:
            return self._wl._params[name]
        except KeyError:
            raise AttributeError(f"no parameter {name!r}; declared: {sorted(self._wl._params)}") from None

    def __setattr__(self, name, value):
        raise AttributeError("declare parameters with Workload.param() or Workload.params()")

    def __dir__(self):
        return sorted(self._wl._params)


class Dataset:
    def __init__(self, name: str, layout: str, spec: dict):
        self.name, self.layout, self.spec = name, layout, spec
        #: the format class instance the dataset was declared with (`aeiou.formats`), for its
        #: reader protocol: `ds.format.stream(cursor, shard)`; None without one
        self.format = None

    def ast(self):
        return _strip_none(self.spec)

    @property
    def count(self) -> Expr:
        return DatasetMeta("count", self.name)

    @property
    def dirs(self) -> Expr:
        if self.layout == "array":
            raise BuildError(f"dirs() on array dataset {self.name}: an array is one file")
        return DatasetMeta("dirs", self.name)

    def file(self, id=None) -> Handle:
        """Dataset file by id. An `array` dataset has one file, addressed as id 0."""
        if self.layout == "array":
            if id is not None:
                raise BuildError(f"array dataset {self.name} has one file; call file() with no id")
            return FileHandle(self.name, 0)
        if id is None:
            raise BuildError(f"file() on dataset {self.name} needs an id")
        return FileHandle(self.name, id)

    def dir(self, id) -> Handle:
        if self.layout == "array":
            raise BuildError(f"dir() on array dataset {self.name}: an array is one file")
        return DirHandle(self.name, id)

    def inventory(self) -> Handle:
        """The dataset's inventory (contract 0.9): the file list declared with `inventory=`,
        read in place of a walk (DESIGN_REVIEW.md §3.73)."""
        if not self.spec.get("inventory"):
            raise BuildError(f"inventory() on dataset {self.name}, which declares none: pass "
                             f"inventory={{'name': …, 'entry': …}} to Workload.dataset (V22)")
        return InventoryHandle(self.name)

    def consume(self) -> Handle:
        """Next sample without replacement (positional; must sit inside a loop). Only a `map`
        or `stream` dataset is consumed (V21)."""
        if self.spec.get("access") not in ("map", "stream"):
            raise BuildError(f"consume() on dataset {self.name}, which is `indexed`: look its items up by id "
                             f"(file(), pick()), or declare it `map` or `stream` (V21)")
        return Consume(self.name)

    def pick(self, dist=None) -> Handle:
        """A sample with replacement, uniform unless a distribution over ids is given."""
        return Pick(self.name, dist)


class Namespace:
    def __init__(self, name: str, spec: dict, fields: dict, input: bool = False):
        self.name, self.spec, self.fields, self.input = name, spec, fields, input

    def ast(self):
        return _strip_none(self.spec)

    def object(self, **fields) -> Handle:
        """The object named by filling the pattern's fields."""
        if set(fields) != set(self.fields):
            raise BuildError(f"namespace {self.name} has fields {sorted(self.fields)}, got "
                             f"{sorted(fields)}")
        return ObjectHandle(self.name, {k: fields[k] for k in self.fields})


    def name_contains(self, text: str, **fields):
        """Whether the name of the object `fields` name, the last component of its path as
        `readdir` returns it, holds `text`: find's `-name "*TEXT*"` (brief item 88's A5,
        `IO500_REGISTER.md` G12, decided 2026-12-14). True or False when the build can tell, else
        an expression over the name's integer fields, their decimal digits read by arithmetic
        (the contract has no strings): a field of `w` digits zero-padded, or unpadded with as
        many as its value has, holds a run of digits at digit `k` when `(n div 10^k) mod 10^L`
        is its value, a leading `0` counted only within the printed form. Refused where that
        cannot decide: an empty text, digits mixed with other characters beside an integer
        field, a string field given as an expression, a hexadecimal field, a field's divisor a
        parameter, and a digit (or another field) beside an integer field, where the text could
        run across the edge."""
        if set(fields) != set(self.fields):
            raise BuildError(f"namespace {self.name} has fields {sorted(self.fields)}, got {sorted(fields)}")
        if not text:
            raise BuildError(f"name_contains on {self.name}: an empty text")
        from .pattern import Pattern
        segs = Pattern(self.spec["pattern"]).segments
        # the name: the segments after the pattern's last `/`
        cut = max((i for i, s in enumerate(segs) if s[0] == "lit" and "/" in s[1]), default=None)
        if cut is not None:
            segs = [("lit", segs[cut][1].rsplit("/", 1)[1])] + list(segs[cut + 1:])
        items: list = []                     # ("lit", text) | ("int", expr, width)
        for seg in segs:
            if seg[0] == "lit":
                items.append(("lit", seg[1]))
                continue
            _, name, op, n, zero, width, hexa, _spec = seg
            v = fields[name]
            if self.fields[name] == "str":
                if not isinstance(v, str):
                    raise BuildError(f"name_contains on {self.name}: `{name}` is a string field given as an "
                                     f"expression; its text is not known when built")
                items.append(("lit", v))
                continue
            if hexa:
                raise BuildError(f"name_contains on {self.name}: `{name}` is written hexadecimal")
            if op is not None:
                if not isinstance(n, int):
                    raise BuildError(f"name_contains on {self.name}: `{name}`'s divisor is a parameter")
                v = v // n if op == "div" else v % n
            if isinstance(v, int) and not isinstance(v, bool):
                s = str(v)
                items.append(("lit", s.zfill(width) if zero else s.rjust(width)))
            else:
                items.append(("int", lift(v, "name field"), width if zero else 0))
        merged: list = []
        for it in items:
            if it[0] == "lit" and merged and merged[-1][0] == "lit":
                merged[-1] = ("lit", merged[-1][1] + it[1])
            elif it[0] != "lit" or it[1]:
                merged.append(it)
        if any(it[0] == "lit" and text in it[1] for it in merged):
            return True
        ints = [j for j, it in enumerate(merged) if it[0] == "int"]
        if not ints or not any(c.isdigit() for c in text):
            return False                     # an integer field writes digits alone
        if not text.isdigit():
            raise BuildError(f"name_contains on {self.name}: `{text}` mixes digits and other characters beside "
                             f"an integer field")
        for j in ints:
            for nb, end in ((j - 1, -1), (j + 1, 0)):
                if 0 <= nb < len(merged) and (merged[nb][0] == "int" or merged[nb][1][end].isdigit()):
                    raise BuildError(f"name_contains on {self.name}: a digit beside an integer field in "
                                     f"`{self.spec['pattern']}`: `{text}` could run across the edge")
        out = None
        for j in ints:
            t = _digits_contain(merged[j][1], text, merged[j][2])
            out = t if out is None else out | t
        return out


def _digits_contain(n, text: str, width: int):
    """Whether the decimal form of `n` (zero-padded to `width`) holds the digits `text`, as an
    expression: an `or` over each digit position a run of `len(text)` could start at, up to the
    19 digits of a 64-bit value."""
    size, value = len(text), int(text)
    out = None
    for k in range(0, 19 - size + 1):
        window = (n if k == 0 else n // 10**k) % 10**size
        t = window == value
        if text[0] == "0" and k + size > width:
            t = t & (n >= 10**(k + size - 1))   # its leading 0 a digit of the printed form
        out = t if out is None else out | t
    return out


class Workload:
    """One abstract. Declarations first, then actors; `build()` validates and returns the AST."""

    _registry: list["Workload"] = []
    MAX_CANONICAL_BYTES = 4 * 1024 * 1024

    POSIX_APIS = ("sync", "posix-aio", "libaio", "io_uring", "mmap")
    CACHES = ("per-open", "direct")
    S3_APIS = ("blocking", "async")

    def __init__(self, name: str, doc: str | None = None, *, posix: str | None = None, cache: str | None = None,
                 s3: str | None = None, lint: bool = True):
        """`posix`: the API the traced application issues the I/O of its `posix` names through
        (a runner `--posix` name); a run uses it by default. Leave it out for an application
        that calls read and write (`sync`). `cache`: `direct` for an application that opens
        every regular file `O_DIRECT`; leave it out when the open flags of the ops say what it
        does. `s3`: how its S3 client uses the store for its `s3` names, `blocking` (left out)
        or `async` (contract 0.7, `DESIGN_REVIEW.md` §3.65; V19 relates the three to the
        protocols the workload has names on)."""
        self.name = check_ident(name, "workload name")
        self.doc = doc
        if posix is not None and posix not in self.POSIX_APIS:
            raise BuildError(f"workload {name}: posix must be one of {self.POSIX_APIS}")
        if cache is not None and cache not in self.CACHES:
            raise BuildError(f"workload {name}: cache must be one of {self.CACHES}")
        if s3 is not None and s3 not in self.S3_APIS:
            raise BuildError(f"workload {name}: s3 must be one of {self.S3_APIS}")
        if posix == "mmap" and cache == "direct":
            raise BuildError(f"workload {name}: cache `direct` under posix `mmap`: its reads are page faults on a mapping")
        self.posix = posix
        self.cache = cache
        self.s3 = s3
        self.lint = lint
        self._params: dict[str, Param] = {}
        self._param_specs: dict[str, dict] = {}
        self._datasets: dict[str, Dataset] = {}
        self._namespaces: dict[str, Namespace] = {}
        self._actors: dict[str, dict] = {}
        self._roots: dict[str, str] = {}
        self.P = Params(self)
        # the run's scale (contract 0.32, brief item 85): `tp` and `pp` declared in every abstract,
        # set by a case's fragments alone and so pinned by its lock and in its workload id;
        # `replicas` and `gpus` the runner's, read as `P.replicas` and `P.gpus`
        self._reserved = True
        for n, what in (("tp", "tensor-parallel"), ("pp", "pipeline-parallel")):
            self.param(n, 1, unit="count", cli=False,
                       doc=f"GPUs a replica, {what} (contract 0.32): a case's fragments set it, never a flag; a run's GPUs are replicas × tp × pp")
        self._reserved = False
        frame = sys._getframe(1)
        self.source = frame.f_code.co_filename
        # V38 (contract 0.33): every name a statement binds, and the statement that bound it
        self._bound: dict[str, str] = {}
        self._groups: set[str] = set()      # V40 (contract 0.35): a group's name, once an abstract
        Workload._registry.append(self)

    def _free(self, base: str) -> str:
        """The first of `base`, `base_1`, `base_2`, ... no statement of the abstract binds: a name
        the builder makes itself (V38)."""
        name, n = base, 0
        while name in self._bound:
            n += 1
            name = f"{base}_{n}"
        return name

    # ---- parameters ----
    def param(self, name: str, default=None, *, kind=None, scale: bool = False, unit: str | None = None,
              doc: str | None = None, cli: bool | None = None) -> Param:
        """A parameter: its `default`, or, required (contract 0.11, `DESIGN_REVIEW.md` §3.78),
        no default and its `kind` (`int`, `float`, `bool`, `str`, `Dist`, or `list[int]` and
        the like for an array), which a use case, a submission, or the command line must give.
        `scale=True` marks what a submission sizes per site (`samples`), which a benchmark's
        rules make required. `default=st_blksize(of=…, fallback=…)` is a value the storage
        reports."""
        check_ident(name, "parameter")
        if name in ("replicas", "gpus") or (name in ("tp", "pp") and not getattr(self, "_reserved", False)):
            raise BuildError(f"`{name}` is reserved (contract 0.32): `replicas` the runner sets from --replicas, "
                             "`tp` and `pp` every abstract declares, `gpus` their product")
        if name in ("hosts", "host_ranks"):
            raise BuildError(f"`{name}` is reserved (contract 0.41): `hosts` the runner sets from --ranks, "
                             "`host_ranks` the instances on host 0, ceil(replicas / hosts)")
        if name in self._params:
            raise BuildError(f"parameter {name!r} declared twice")
        if unit is not None and unit not in ("bytes", "ns", "count", "ratio", "tokens", "none"):
            raise BuildError(f"parameter {name}: unknown unit {unit!r}")
        source, items = None, None
        if default is None:
            if kind is None:
                raise BuildError(f"parameter {name}: a default, or, for a required parameter, its kind "
                                 f"(kind=int, float, bool, str, Dist, or list[int] for an array)")
            kind, items = _kind(kind, name)
        else:
            if kind is not None:
                raise BuildError(f"parameter {name}: a parameter with a default takes its kind from it; "
                                 f"`kind` is for a required one")
            if isinstance(default, StBlksize):
                source, default, kind = default, default.fallback, "int"
            else:
                default = _param_value(default, name)
                kind = _kind_of(default)
        spec = {"default": default, "kind": kind, "items": items, "scale": True if scale else None, "unit": unit,
                "doc": doc, "cli": cli, "source": source}
        self._param_specs[name] = spec
        self._params[name] = p = Param(name, default)
        return p

    def params(self, **defaults) -> Params:
        for k, v in defaults.items():
            self.param(k, v)
        return self.P

    def _divisors(self, pattern: str, what: str) -> None:
        """V23 (contract 0.10, DESIGN_REVIEW.md §3.75): a divisor named in a pattern
        (`{id div files_per_directory}`) is a parameter declared before it, of kind `int`."""
        try:
            names = Pattern(pattern).params()
        except ValueError as e:
            raise BuildError(f"{what}: {e}") from None
        for n in names:
            spec = self._param_specs.get(n)
            if spec is None:
                raise BuildError(f"{what}: divisor `{n}` is not a declared parameter (V23)")
            d = spec["default"]
            if spec["kind"] != "int":
                raise BuildError(f"{what}: divisor `{n}` is a parameter whose kind is not an integer (V23)")
            if d is not None and d <= 0:
                raise BuildError(f"{what}: divisor `{n}` is a parameter whose default {d} is not positive (V23)")

    # ---- datasets ----
    def dataset(self, name: str, *, pattern: str, layout: str, access: str, count, size, seed: int,
                samples_per_file=None, chunk=None, slot=None, format: dict | None = None,
                protocol: str | None = None, inventory: dict | None = None, doc: str | None = None) -> Dataset:
        """A dataset (contract 0.8, DESIGN_REVIEW.md §3.72): files or objects named by `pattern`,
        sizes drawn from `seed`. `layout`, how a file holds the items: `whole` (one item),
        `chunked` (part of one: `chunk` bytes a file, a `{k}` field), `compound` (several
        variably sized ones: `samples_per_file`, framed by `format`), `array` (`count` fixed
        `slot`s in one file; a pattern without fields). `access`, how they are found: `map`
        (samples drawn from the shuffle), `stream` (files drawn from the shuffle), `indexed`
        (looked up by id). `protocol`: `s3` for one the application reads from an object store;
        absent, a file system. `inventory`, `{"name": file, "entry": bytes}`: a file list of the
        dataset in its root, `entry` bytes per item of `count`, read in place of a walk (a
        consumed dataset's; contract 0.9, DESIGN_REVIEW.md §3.73, V22)."""
        self._declare(name, "dataset")
        _protocol(protocol, f"dataset {name}")
        if layout not in LAYOUTS:
            raise BuildError(f"dataset {name}: layout must be one of {', '.join(LAYOUTS)}, got {layout!r}")
        if access not in ACCESSES:
            raise BuildError(f"dataset {name}: access must be one of {', '.join(ACCESSES)}, got {access!r}")
        given = {"samples_per_file": samples_per_file, "chunk": chunk, "slot": slot, "format": format}
        need, may = {"whole": ((), ()), "chunked": (("chunk",), ()), "compound": (("samples_per_file",), ("format",)),
                     "array": (("slot",), ())}[layout]
        for k, v in given.items():
            if k in need and v is None:
                raise BuildError(f"dataset {name}: layout `{layout}` needs `{k}` (V20)")
            if v is not None and k not in need and k not in may:
                raise BuildError(f"dataset {name}: layout `{layout}` takes no `{k}` (V20)")
        fields = set(FIELD.findall(pattern))
        if layout == "array":
            if fields:
                raise BuildError(f"dataset {name}: an array is one file: its pattern has no fields, got {sorted(fields)} (V20)")
            if access != "indexed":
                raise BuildError(f"dataset {name}: an array is `indexed`: its slots are looked up by position (V21)")
        else:
            want = {"id", "k"} if layout == "chunked" else {"id"}
            if fields != want:
                raise BuildError(f"dataset {name}: a `{layout}` dataset's pattern fields are {sorted(want)}, "
                                 f"got {sorted(fields)} (V20)")
        if access in ("map", "stream") and re.search(r"\{id mod ", pattern.rpartition("/")[0]):
            raise BuildError(f"dataset {name}: a consumed dataset's directories are `{{id div D}}` or none, never `mod`, "
                             f"so a subset of it is whole directories (V21)")
        fmt_obj = format if hasattr(format, "spec") else None
        if format is not None:
            format = _format_spec(name, format, access, size, {k: v["default"] for k, v in self._param_specs.items()})
        _reserved(pattern, f"dataset {name}")
        self._divisors(pattern, f"dataset {name}")
        if inventory is not None:
            inventory = _inventory(name, pattern, access, inventory)
        self._claim_root(pattern.rpartition("/")[0] if layout == "array" else _root(pattern), name)
        spec = {"pattern": pattern, "layout": layout, "access": access, "count": lift(count, "count"),
                "size": distref(size), "seed": _seed(seed, name), "protocol": protocol,
                "samples_per_file": None if samples_per_file is None else lift(samples_per_file),
                "chunk": None if chunk is None else lift(chunk, "chunk"),
                "slot": None if slot is None else lift(slot, "slot"), "format": format,
                "inventory": inventory, "doc": doc}
        self._datasets[name] = ds = Dataset(name, layout, spec)
        ds.format = fmt_obj
        return ds

    # ---- namespaces ----
    def namespace(self, name: str, *, pattern: str, fields: dict, size, seed: int,
                  input: bool = False, same_run: bool = False, protocol: str | None = None,
                  state: bool = False, content=None, doc: str | None = None) -> Namespace:
        """Workload-created objects. `size` is an expression over the fields and params, or
        "as_written" (the size the writes that create the object leave it, the end of the
        furthest; schema/README.md V4).
        `input=True`: a previous run wrote the objects and this abstract only reads them; the
        runner requires that run's `.aeiou-namespace.json` (schema/README.md V14).
        `same_run=True` (with `input`): the names read are positional draws of the writing run,
        so the runner refuses a run whose seed, instance count, or common parameters differ from
        the writer's (schema/README.md V15).
        `state=True` (contract 0.38): the objects are made before the run by `aeiou datagen`, as the
        history the plan walks before time zero leaves them, and changed in place by the run; never
        with `input`, never on an object store (schema/README.md V42).
        `content=word` (contract 0.41, rule V48): every write to it carries the instance's words,
        word i (8 bytes, little-endian) `word` at `word()` = i, from the write's start, and past
        its last whole word each byte the low byte of its index, in place of the positional
        payload: IOR's buffer, `content=gpu_id * 2**32 + 7 + word()`. `word` reads `word()`,
        the instance, parameters, and literals, and since contract 0.42 `field("r")`, the written
        object's integer field `r` (a content made for each write: md-workbench's words of the rank
        a file's name holds); never with `input`, `state`, or an object store."""
        for bad, why in ((input, "an `input` namespace, which this abstract never writes"),
                         (state, "a `state` namespace, whose files `aeiou datagen` writes, not an instance"),
                         (protocol == "s3", "an object store, whose objects are sent whole at `close`")):
            if content is not None and bad:
                raise BuildError(f"namespace {name}: `content` on {why} (schema/README.md V48)")
        if state and input:
            raise BuildError(f"namespace {name}: `state` with `input`: a state is made before the run and changed "
                             f"by it, an input only read (schema/README.md V42)")
        if state and protocol == "s3":
            raise BuildError(f"namespace {name}: `state` on an object store: a state's files carry their ages in the "
                             f"plan, set with `utimensat`, which an object has no form of (schema/README.md V42)")
        if same_run and not input:
            raise BuildError(f"namespace {name}: `same_run` without `input`: only an input namespace has a writer "
                             f"to compare with (schema/README.md V15)")
        self._declare(name, "namespace")
        fields = {k: ("int" if v in (int, "int") else "str" if v in (str, "str") else v)
                  for k, v in fields.items()}
        for k, v in fields.items():
            check_ident(k, "namespace field")
            if v not in ("int", "str"):
                raise BuildError(f"namespace {name}: field {k} must be int or str")
        pat = set(FIELD.findall(pattern))
        if pat != set(fields):
            raise BuildError(f"namespace {name}: pattern fields {sorted(pat)} != declared {sorted(fields)}")
        _reserved(pattern, f"namespace {name}")
        self._divisors(pattern, f"namespace {name}")
        nroot = _root(pattern)
        for root, dname in self._roots.items():
            if root and (nroot == root or nroot.startswith(root + "/")):
                raise BuildError(f"namespace {name}: root {nroot!r}/ lies inside dataset {dname}'s root "
                                 f"{root!r}/ (schema/README.md V13)")
        if not (isinstance(size, str) and size == "as_written"):
            size = lift(size, "namespace size")
            for n in walk(size):
                if isinstance(n, Ref) and n.name not in fields:
                    raise BuildError(f"namespace {name}: size may reference only its fields and params")
        _protocol(protocol, f"namespace {name}")
        for other in self._namespaces.values():
            if _root(other.spec["pattern"]) == nroot and other.input != bool(input):
                raise BuildError(f"namespace {name}: shares root {nroot!r}/ with namespace {other.name} but "
                                 f"`input` differs; a root has one manifest (schema/README.md V14)")
            if _root(other.spec["pattern"]) == nroot and (other.spec.get("protocol") or "posix") != (protocol or "posix"):
                raise BuildError(f"namespace {name}: shares root {nroot!r}/ with namespace {other.name} but "
                                 f"`protocol` differs; a root is in one place (schema/README.md V17)")
            if _root(other.spec["pattern"]) == nroot and bool(other.spec.get("state")) != bool(state):
                raise BuildError(f"namespace {name}: shares root {nroot!r}/ with namespace {other.name} but "
                                 f"`state` differs; a root has one manifest (schema/README.md V42)")
        spec = {"pattern": pattern, "fields": fields, "size": size, "seed": _seed(seed, name),
                "input": True if input else None, "same_run": True if same_run else None,
                "state": True if state else None, "protocol": protocol, "doc": doc,
                "content": None if content is None else {"word": ast_of(lift(content, f"namespace {name} content"))}}
        self._namespaces[name] = ns = Namespace(name, spec, fields, input=bool(input))
        return ns

    def field(self, name: str) -> Ref:
        """A namespace field, for use in a namespace `size` expression."""
        return Ref(name)

    # ---- actors ----
    @contextlib.contextmanager
    def actor(self, name: str, *, count=None, doc: str | None = None):
        """An actor template. `count` defaults to the reserved `gpus` parameter."""
        self._declare(name, "actor")
        body: list = []
        self._actors[name] = _strip_none({"count": None if count is None else lift(count, "count"),
                                          "body": body, "doc": doc})
        yield Cursor(self, body)

    def _claim_root(self, root: str, name: str):
        if root in self._roots:
            raise BuildError(f"dataset {name}: shares root {root!r}/ with dataset {self._roots[root]}; "
                             f"one manifest per root (schema/README.md V13)")
        for other, owner in self._roots.items():   # a dataset root is emptied, generated and checked as a whole
            inner, outer = (root, other) if len(root) > len(other) else (other, root)
            if outer == "" or inner.startswith(outer + "/"):
                raise BuildError(f"dataset {name}: root {root!r}/ and root {other!r}/ of dataset {owner} are nested; "
                                 f"`aeiou datagen` wants each dataset root to itself (schema/README.md V13)")
        self._roots[root] = name

    def _declare(self, name, what):
        check_ident(name, what)
        for table in (self._datasets, self._namespaces, self._actors):
            if name in table:
                raise BuildError(f"{what} {name!r}: name already used")

    # ---- output ----
    def build(self, validate: bool = True) -> dict:
        """The AST as a plain dict (no provenance). Validates against the schema and the
        semantic rules unless `validate=False`."""
        from .validate import lowest_version, floor_version
        ast = {"ast": floor_version(), "name": self.name}
        if self.doc:
            ast["doc"] = self.doc
        if self.posix:
            ast["posix"] = self.posix
        if self.cache:
            ast["cache"] = self.cache
        if self.s3:
            ast["s3"] = self.s3
        if self._param_specs:
            ast["params"] = {k: _param_ast(k, v, self._datasets, self._namespaces) for k, v in self._param_specs.items()}
        if self._datasets:
            ast["datasets"] = {k: _ast_deep(v.ast()) for k, v in self._datasets.items()}
        if self._namespaces:
            ast["namespaces"] = {k: _ast_deep(v.ast()) for k, v in self._namespaces.items()}
        if not self._actors:
            raise BuildError(f"workload {self.name}: no actors")
        ast["actors"] = {k: _ast_deep(v) for k, v in self._actors.items()}
        # a draw in a body is keyed by the name of the binding that holds it (contract 0.40,
        # brief item 91), so a statement added around it moves nothing; V45 refuses one outside
        if _has_site(ast["actors"]):
            ast = {**{k: v for k, v in ast.items() if k not in ("params", "datasets", "namespaces", "actors")}, "sites": "binding",
                   **{k: ast[k] for k in ("params", "datasets", "namespaces", "actors") if k in ast}}
        # the lowest contract version that holds what the abstract uses (brief item 80), so an
        # addition to the contract changes the hash of no abstract that does not use it
        ast["ast"] = lowest_version(ast)
        if self.lint:
            _lint(ast)
        if validate:
            from .validate import validate as _validate
            _validate(ast)
        return ast

    def canonical(self) -> bytes:
        from .emit import canonical
        return canonical(self.build())

    def sha256(self) -> str:
        from .emit import sha256
        return sha256(self.build())

    def write(self, path=None, *, provenance: bool = True):
        """Validate, then write the AST as JSON to `path` (default `<name>.ast.json`), with a
        provenance block. Returns the path."""
        from .emit import write
        return write(self, path, provenance=provenance)


def _format_spec(name: str, format, access: str, size=None, params: dict | None = None) -> dict:
    """The `format` entry of a dataset: a dict `{class, reader?, version?, framing?}` (a format
    class object of `aeiou.formats` renders to one through `.spec(access, size, params)`)."""
    spec = format.spec(access, size, params) if hasattr(format, "spec") else format
    if not isinstance(spec, dict) or "class" not in spec:
        raise BuildError(f"dataset {name}: format needs a `class`")
    check_ident(spec["class"], "format class")
    for k in spec:
        if k not in ("class", "reader", "version", "framing"):
            raise BuildError(f"dataset {name}: unknown format key {k!r}")
    framing = spec.get("framing")
    if framing is not None:
        if not isinstance(framing, dict):
            raise BuildError(f"dataset {name}: format framing must be a dict")
        for k, v in framing.items():
            if k not in FRAMING_KEYS:
                raise BuildError(f"dataset {name}: unknown framing key {k!r} (one of {FRAMING_KEYS})")
            if k == "columns":
                if not isinstance(v, list) or not v:
                    raise BuildError(f"dataset {name}: framing columns must be a non-empty list")
                weights = []
                for c in v:
                    for ck in c:
                        if ck not in COLUMN_KEYS:
                            raise BuildError(f"dataset {name}: unknown column key {ck!r} (one of {COLUMN_KEYS})")
                    w = c.get("weight", 0)
                    if not isinstance(w, (int, float)) or w < 0:
                        raise BuildError(f"dataset {name}: column weight must be a non-negative number")
                    weights.append(w)
                if abs(sum(weights) - 1) > 1e-9:
                    raise BuildError(f"dataset {name}: column weights sum to {sum(weights)}, not 1")
                framing["columns"] = [{ck: (float(cv) if ck == "weight" else lift(cv, f"column {ck}")) for ck, cv in c.items()} for c in v]
            elif k != "writer":
                framing[k] = lift(v, f"framing {k}")
    return spec


def _seed(seed, name):
    if not isinstance(seed, int) or isinstance(seed, bool) or not (0 <= seed < 2 ** 64):
        raise BuildError(f"{name}: seed must be an integer in [0, 2^64)")
    return seed


class StBlksize:
    """A value the storage reports (contract 0.11): `st_blksize`, by `stat` of the first file of
    dataset `of` at the gate, or (0.12) of namespace `of`: the first object of an input one, a
    probe file in an output one's root; `fallback` where the storage reports none (an object
    store)."""

    def __init__(self, of, fallback: int):
        self.of = of.name if isinstance(of, (Dataset, Namespace)) else of
        check_ident(self.of, "dataset or namespace")
        if not isinstance(fallback, int) or isinstance(fallback, bool) or fallback < 1:
            raise BuildError(f"st_blksize(of={self.of!r}): the fallback is a positive byte count, got {fallback!r} (V28)")
        self.fallback = fallback


def st_blksize(*, of, fallback: int) -> StBlksize:
    """The `st_blksize` the storage of dataset or namespace `of` reports (Python's buffered
    reader and writer ask for it), a parameter's default: `w.param("hdr_read",
    st_blksize(of="train", fallback=1 * MiB))`, `w.param("buf", st_blksize(of="ckpt", …))`."""
    return StBlksize(of, fallback)


_KINDS = {int: "int", float: "float", bool: "bool", str: "str", Dist: "dist",
          "int": "int", "float": "float", "bool": "bool", "str": "str", "dist": "dist"}


def _kind(kind, name):
    """A required parameter's declared kind, and an array's element kind (`list[int]`)."""
    if typing.get_origin(kind) is list:
        args = typing.get_args(kind)
        if len(args) != 1 or args[0] not in _KINDS:
            raise BuildError(f"parameter {name}: an array's kind is list[int], list[float], list[bool], list[str], or list[Dist]")
        return "array", _KINDS[args[0]]
    if kind not in _KINDS:
        raise BuildError(f"parameter {name}: kind is int, float, bool, str, Dist, or list[…] for an array, got {kind!r}")
    return _KINDS[kind], None


def _kind_of(v):
    if isinstance(v, list):
        return "array"
    if isinstance(v, Dist):
        return "dist"
    if isinstance(v, bool):
        return "bool"
    return "int" if isinstance(v, int) else "float" if isinstance(v, float) else "str"


def _param_ast(name, spec, datasets, namespaces):
    """A parameter as the AST holds it (contract 0.11): `default`, or `kind` (and `items`) for a
    required one; a storage-reported default as its source (a dataset's or, 0.12, a namespace's)."""
    src = spec["source"]
    if src is not None:
        if src.of not in datasets and src.of not in namespaces:
            raise BuildError(f"parameter {name}: st_blksize(of={src.of!r}) names no declared dataset or namespace (V28)")
        default = {"from": "st_blksize", "of": src.of, "fallback": src.fallback}
    else:
        default = None if spec["default"] is None else _ast_value(spec["default"])
    out = {"default": default, "unit": spec["unit"], "doc": spec["doc"], "cli": spec["cli"], "scale": spec["scale"]}
    if default is None:
        out["kind"], out["items"] = spec["kind"], spec["items"]
    return _strip_none(out)


def _param_value(v, name):
    if isinstance(v, (list, tuple)):
        return [_param_value(x, name) for x in v]
    if isinstance(v, Dist):
        return v
    v = lift(v, f"parameter {name}")
    if isinstance(v, Node):
        raise BuildError(f"parameter {name}: a default is a scalar, a distribution, or an "
                         f"array of these, not a formula")
    return v


def _ast_value(v):
    if isinstance(v, list):
        return [_ast_value(x) for x in v]
    return ast_of(v)


def _has_site(x, names=False) -> bool:
    """Whether a draw, `pick`, or `fresh` stands anywhere in `x` (the actors' bodies): an object
    of that one key, an object handle's fields and a publish's values being names."""
    if isinstance(x, list):
        return any(_has_site(v) for v in x)
    if isinstance(x, dict):
        if not names and len(x) == 1 and next(iter(x)) in ("draw", "pick", "fresh"):
            return True
        return any(_has_site(v, not names and k in ("fields", "values") and isinstance(v, dict)) for k, v in x.items())
    return False


def _ast_deep(x):
    """Serialize a structure that may contain nodes, node lists, and plain dicts."""
    if isinstance(x, Node):
        return x.ast()
    if isinstance(x, dict):
        return {k: _ast_deep(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_ast_deep(v) for v in x]
    return x


def _lint(ast):
    """Refuse runs of identical sibling statements: hand-unrolled iterations."""
    import json

    def bodies(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("body", "then", "else") and isinstance(v, list):
                    yield v
                yield from bodies(v)
        elif isinstance(x, list):
            for v in x:
                yield from bodies(v)

    for body in bodies(ast["actors"]):
        run, prev = 1, None
        for node in body:
            cur = json.dumps(node, sort_keys=True)
            run = run + 1 if cur == prev else 1
            prev = cur
            if run >= 3:
                kind = next(iter(node))
                raise BuildError(f"three or more identical `{kind}` statements in a row: a "
                                 f"hand-unrolled iteration; use cursor.loop() or repeat=n "
                                 f"(pass lint=False to Workload to allow it)")


# ----------------------------------------------------------------------------------------------
# the cursor
# ----------------------------------------------------------------------------------------------

class _Frame:
    __slots__ = ("body", "indices", "bindings", "channels", "written", "kind", "label")

    def __init__(self, body, indices, bindings, channels, written, kind, label=None):
        self.body, self.indices, self.bindings = body, indices, bindings
        self.channels, self.written, self.kind = channels, written, kind
        # a timeline's (name, worker names); a span's name (contract 0.20)
        self.label = label


# V36 (contract 0.20): what a `submit` body may not hold (it only issues its ops on a worker
# lane), and what a measured group may not (contract 0.36: a fork of the lane; a `compute` and an
# `acquire` it may, and since contract 0.37 a touch that waits), as check.py. A measured group's frame is "span".
SUBMIT_BANS = {"compute", "probe", "used", "holds", "touch", "store", "acquire", "release", "publish", "parallel",
               "loader", "channel", "put", "take", "barrier", "timeline", "trace", "submit", "answered", "span"}
SPAN_BANS_OUTSIDE = {"compute", "barrier", "channel", "put", "take", "loader", "timeline", "trace"}   # outside a timeline (0.24)
SPAN_BANS = {"parallel"}


class Cursor:
    """Appends statements to the current body of one actor. Context managers (`loop`,
    `parallel`, `loader`, `when`, `otherwise`, `every`, `choose`, `phase`, `group`) push a body."""

    def __init__(self, wl: Workload, body: list):
        self.wl = wl
        self._frames = [_Frame(body, (), {}, set(), set(), "actor")]
        self._nonneg_indices: set[str] = set()   # indices provably >= 0 (V3); names are distinct in scope

    # ---- frame plumbing ----
    @property
    def _top(self) -> _Frame:
        return self._frames[-1]

    @property
    def indices(self) -> tuple[Index, ...]:
        """Loop indices in scope, outermost first."""
        return self._top.indices

    @property
    def index(self) -> Index:
        """The innermost index in scope."""
        if not self._top.indices:
            raise BuildError("no loop index in scope")
        return self._top.indices[-1]

    def _emit(self, node: dict):
        kind = next(iter(node))
        if kind == "group" and "measure" in node["group"]:
            kind = "span"
        for f in reversed(self._frames):
            if f.kind == "submit":
                if kind in SUBMIT_BANS:
                    raise BuildError(f"a `{'group' if kind == 'span' else kind}` in a `submit` body, which only issues its ops on a worker lane (V36)")
                break
            if f.kind == "span":
                if self._timeline_frame() is None:
                    if kind in SPAN_BANS_OUTSIDE:
                        raise BuildError(f"a `{kind}` in measured group `{f.label}`: outside a timeline it measures its own ops and a joined "
                                         "`parallel`'s, never compute or a wait on another actor (V36)")
                elif kind in SPAN_BANS:
                    raise BuildError(f"a `{kind}` in measured group `{f.label}`: it measures a lane's own time, never a fork of it (V36)")
                break
            if f.kind in ("timeline", "on_evict"):
                break
        self._claim(next(iter(node)), next(iter(node.values())))
        self._top.body.append(node)

    def _claim(self, kind: str, a: dict):
        """V38 (contract 0.33): the names the statement binds, bound by no statement before it in
        the abstract, in any actor or body; each one recorded with where it was made."""
        where = _where()
        for name, what in _binders(kind, a):
            first = self.wl._bound.get(name)
            if first is not None:
                hint = ("; a key range used again is named again with `.named(...)`" if what.startswith("key range")
                        else "; a helper that binds names takes a prefix from its caller")
                raise BuildError(f"`{name}` is bound already, by the {first}: a name is bound once in an abstract (V38){hint}")
        for name, what in _binders(kind, a):
            self.wl._bound[name] = f"{what} at {where}"

    @contextlib.contextmanager
    def _push(self, body: list, kind: str, index: Index | None = None, label=None):
        top = self._top
        indices = top.indices + ((index,) if index is not None else ())
        # bindings are lexically scoped (V11), a group's its parent's (contract 0.35); channels
        # and the written set are per actor, as in schema/check.py
        self._frames.append(_Frame(body, indices, top.bindings if kind in ("group", "span") else dict(top.bindings), top.channels,
                                   top.written, kind, label))
        try:
            yield
        finally:
            self._frames.pop()

    def _new_index(self, name: str) -> Index:
        check_ident(name, "index")
        if any(i.name == name for i in self._top.indices):
            raise BuildError(f"index {name!r} shadows an enclosing index; loop indices are RNG "
                             f"keys and must be distinct")
        return Index(name)

    def _lookup(self, name):
        return self._top.bindings.get(name)

    # ---- bindings ----
    def let(self, name: str, value) -> Ref:
        """Bind a name to a positional value or a handle for the rest of this body and its
        children. Returns the reference."""
        check_ident(name, "binding")
        if isinstance(value, Dist):
            raise BuildError(f"let {name}: bind draw(dist), not the distribution itself")
        value = lift(value, f"let {name}")
        self._check_at(name, value)
        self._emit({"let": {"name": name, "value": ast_of(value)}})
        self._top.bindings[name] = value
        return Ref(name)

    def draw(self, name: str, dist) -> Ref:
        """`let name = draw(dist)`."""
        return self.let(name, Draw(dist))

    def ref(self, name: str) -> Ref:
        """A reference to a binding, including one defined later in the same loop body
        (for `x @ i` chains). Unresolved references fail validation."""
        return Ref(check_ident(name, "binding"))

    def _check_at(self, binding: str, value):
        """Rule V3 at construction: an `x @ e` on a binding of the same loop body (the one being
        defined, one defined later, or one defined earlier in that body) needs e = i - d with d
        provably >= 1, i the innermost index. A binding of an enclosing body is free."""
        same_body = {n["let"]["name"] for n in self._top.body if "let" in n}
        for n in walk(value):
            if not isinstance(n, At):
                continue
            target = n.name
            if not (target == binding or target in same_body or self._lookup(target) is None):
                continue
            if not self._top.indices:
                raise BuildError(f"let {binding}: `{target} @` outside any loop")
            i = self._top.indices[-1]
            idx = n.index
            ok = (isinstance(idx, Op) and idx.kind == "sub" and isinstance(idx.args[0], Index)
                  and idx.args[0].name == i.name and self._at_least(idx.args[1], 1))
            if not ok:
                raise BuildError(f"let {binding}: `{target} @ e` refers to a binding of this loop "
                                 f"body, so e must be `{i.name} - d` with d provably >= 1 (a "
                                 f"positive literal, a draw from a distribution whose minimum is "
                                 f">= 1, or `add` of such a term and one provably >= 0: a `mod`, "
                                 f"a loop index, a literal, a draw with minimum >= 0); got {ast_of(idx)}")

    def _at_least(self, e, k: int) -> bool:
        """`e` provably >= k, for k in {0, 1} (rule V3). Judged on the defaults; the runner judges
        the same forms again on what it was given. A required parameter has no value to judge yet
        and passes (contract 0.13): its value is judged when one is given."""
        if isinstance(e, bool):
            return False
        if isinstance(e, (int, float)):
            return e >= k
        if isinstance(e, Ref):
            v = self._lookup(e.name)
            return v is not None and self._at_least(v, k)
        if isinstance(e, Param):
            spec = self.wl._param_specs.get(e.name)
            if spec is not None and spec["default"] is None:
                return True
            d = (spec or {}).get("default")
            return isinstance(d, Dist) and self._dist_at_least(d, k)
        if isinstance(e, Draw):
            d = e.dist
            if isinstance(d, Param):
                return self._at_least(d, k)
            return isinstance(d, Dist) and self._dist_at_least(d, k)
        if isinstance(e, Dist):
            return self._dist_at_least(e, k)
        if isinstance(e, Op) and e.kind == "add":
            a, b = e.args
            return ((self._at_least(a, k) and self._at_least(b, 0))
                    or (self._at_least(a, 0) and self._at_least(b, k)))
        if k == 0:
            if isinstance(e, Op) and e.kind == "mod":          # Euclidean in the runner: in [0, |b|)
                return True
            if isinstance(e, Index):                            # steps are positive: index >= from
                return e.name in self._nonneg_indices
        return False

    def _dist_at_least(self, d: Dist, k: int) -> bool:
        lb = d.lower_bound(self._number)
        return lb is not None and lb >= k

    def _number(self, e):
        """The number `e` is known to be: a parameter's default when it is one, else None."""
        if isinstance(e, Param):
            e = self.wl._param_specs.get(e.name, {}).get("default")
        return e if isinstance(e, (int, float)) and not isinstance(e, bool) else None

    # ---- control statements ----
    @contextlib.contextmanager
    def loop(self, index: str, to, *, start=None, step=None):
        """`for index in [start, to) step step`. Yields the symbolic index."""
        idx = self._new_index(index)
        body: list = []
        node = {"index": index}
        self._nonneg_indices.discard(index)
        if start is not None:
            start = lift(start, "loop start")
            node["from"] = ast_of(start)
        if start is None or self._at_least(start, 0):
            self._nonneg_indices.add(index)
        node["to"] = ast_of(lift(to, "loop bound"))
        if step is not None:
            node["step"] = ast_of(lift(step, "loop step"))
        node["body"] = body
        self._emit({"loop": node})
        with self._push(body, "loop", idx):
            yield idx

    @contextlib.contextmanager
    def parallel(self, index: str, width, *, join: bool = True, start=None, step=None):
        """`width` concurrent sub-actors, index 0..width, joined on exit. Yields a sub-cursor
        whose `.index` is the sub-actor index. `join=False`, only inside a `timeline`: the
        parent goes on at once (contract 0.15, rule V30). `start` and `step` (contract 0.31;
        the document's `from` and `step`): the index takes `start + step × k` for k in
        0..width, a draw in the body keyed by that value (a node's sessions by their global
        ids)."""
        idx = self._new_index(index)
        self._nonneg_indices.discard(index)
        body: list = []
        node = {"index": index, "width": ast_of(lift(width, "width"))}
        if start is not None:
            start = lift(start, "parallel start")
            node["from"] = ast_of(start)
        if start is None or self._at_least(start, 0):
            self._nonneg_indices.add(index)
        if step is not None:
            node["step"] = ast_of(lift(step, "parallel step"))
        if not join:
            if not any(f.kind == "timeline" for f in self._frames):
                raise BuildError(f"parallel {index!r}: join=False only inside a timeline (V30)")
            node["join"] = False
        node["body"] = body
        self._emit({"parallel": node})
        with self._push(body, "parallel", idx):
            yield Sub(self, idx)

    @contextlib.contextmanager
    def timeline(self, name: str, caches: list | None = None, resources: dict | None = None,
                 workers: dict | None = None, order: str = "plan", keyed: str = "actor", window: dict | None = None):
        """Lanes planned together (contract 0.15, rule V30): this body's main line and every
        sub-actor of a `parallel` in it, each with a planned clock that `compute` moves; the
        lane planned soonest takes the next step. Yields the timeline, whose `published` and
        `entry(n, key)` read what its lanes published before the step being walked. `caches`
        (contract 0.16, rule V33; one layer each since 0.29) is a list of `cache(...)`, walked
        with the lanes in planned order and named, as those objects, by `holds`, `touch`,
        `store`, `probe`, and `lookup`; `resources` (contract 0.18, rule V34)
        a counted resource's name to its capacity, held by `acquire`; `workers` (contract 0.20,
        rule V36) a workers' name to `(lanes, staging)`, the worker lanes `submit` puts bodies
        on and the bytes a run may hold staged for them, both of parameters and literals.
        `order` (contract 0.30) is whose order the lanes are stepped in: `"plan"`, the default,
        by planned clock, an op taking no time; `"run"`, a lane's clock after an op the time the
        op completed in the run, so what the caches hold when a lane asks follows the run. A
        dry run with no log of a run steps either as the plan. A resource's value may be
        `(capacity, count)` (contract 0.31): so many members, each a queue of its own, named by
        `acquire(..., index=)`. `keyed` (contract 0.31) is what its lanes' draws are keyed by:
        `"actor"`, the default, the actor instance with the site and the loop indices;
        `"lanes"`, the site and the loop indices alone, so a lane's draws, and its demand, are
        the same on every instance."""
        check_ident(name, "timeline")
        if order not in ("plan", "run"):
            raise BuildError(f"timeline {name!r}: order {order!r}, not 'plan' or 'run'")
        if keyed not in ("actor", "lanes"):
            raise BuildError(f"timeline {name!r}: keyed {keyed!r}, not 'actor' or 'lanes'")
        if any(f.kind == "timeline" for f in self._frames):
            raise BuildError(f"timeline {name!r} inside a timeline (V30)")
        body: list = []
        node = {"name": name}
        from .dists import Cache
        caches = list(caches or ())
        for c in caches:
            if not isinstance(c, Cache):
                raise BuildError(f"timeline {name!r}: its caches are a list of cache(...), not {type(c).__name__} (V33)")
            if sum(1 for o in caches if o.name == c.name) > 1:
                raise BuildError(f"cache {c.name!r} declared twice (V33)")
        if caches:
            node["caches"] = [dict(c.node) for c in caches]
        if resources:
            node["resources"] = []
            for r, n in resources.items():
                cap, count = n if isinstance(n, tuple) else (n, None)
                rd = {"name": check_ident(r, "resource"), "capacity": ast_of(lift(cap, f"resource {r} capacity"))}
                if count is not None:
                    rd["count"] = ast_of(lift(count, f"resource {r} count"))
                node["resources"].append(rd)
        if workers:
            node["workers"] = [{"name": check_ident(n, "workers"), "lanes": ast_of(lift(ls, f"workers {n} lanes")),
                                "staging": ast_of(lift(st, f"workers {n} staging"))} for n, (ls, st) in workers.items()]
        if order == "run":
            node["order"] = order
        if keyed == "lanes":
            node["keyed"] = keyed
        if window is not None:
            # contract 0.37 (rule V41): the judged window [W, W + M] and the history from -H,
            # nanoseconds of the demand clock, parameters and literals alone
            bad = set(window) - {"history", "warmup", "measured"}
            if bad or not {"warmup", "measured"} <= set(window):
                raise BuildError(f"timeline {name!r}: window takes `warmup` and `measured`, and `history`, not {sorted(window)}")
            node["window"] = {k: ast_of(lift(window[k], f"timeline {name} window {k}")) for k in ("history", "warmup", "measured") if k in window}
        node["body"] = body
        self._emit({"timeline": node})
        # an eviction body (contract 0.19): its statements written where the timeline stands
        for t in node.get("caches", []):
            if "on_evict" in t:
                fn, ebody = t["on_evict"]["body"], []
                t["on_evict"] = {**{k: v for k, v in t["on_evict"].items() if k != "body"}, "body": ebody}
                with self._push(ebody, "on_evict", label=(name, set(workers or ()), tuple(caches), order)):
                    fn(self)
        with self._push(body, "timeline", label=(name, set(workers or ()), tuple(caches), order)):
            yield Timeline(name)

    def demand(self, **values):
        """What this lane of a timeline asks at this point, integers by name (contract 0.30,
        rule V37): `c.demand(session=s.index, turn=i, len=n)`. Issues nothing. Each statement
        is hashed with its loop position into the walk's demand fingerprint, which the dry
        run prints and a run computes again: under `order="run"` the ops follow the storage
        under test and the demand does not. A value may not read what follows the run: a
        cache's `used` or `entries`, `now`, what a `holds`, a `set`, or a store's `found` or
        `taken` bound, or a `let` computed from one."""
        if self._timeline_frame() is None:
            raise BuildError("demand: outside a timeline, where no order follows the run (V37)")
        if not values:
            raise BuildError("demand: no values (V37)")
        self._emit({"demand": {"values": {check_ident(k, "demand value"): ast_of(lift(v, f"demand {k}")) for k, v in sorted(values.items())}}})

    def count(self, name: str, n=1):
        """Add `n` (a non-negative integer, which may read what follows the run) to the run's
        counter `name` (contract 0.39, rule V44; in a timeline alone): summed from time zero on,
        and apart where this lane's demand clock is in the judged window, reported as
        `result.count.NAME` and `result.count.NAME.judged`. Issues nothing and is in neither
        fingerprint: a count of what the run did (a load skipped for want of room), not of the
        demand."""
        check_ident(name, "count")
        if self._timeline_frame() is None:
            raise BuildError(f"count `{name}` outside a timeline: a count is a timeline's, judged by its lanes' demand clock (V44)")
        self._emit({"count": {"name": name, "n": ast_of(lift(n, f"count {name}"))}})

    def _timeline_frame(self):
        return next((f for f in reversed(self._frames) if f.kind == "timeline"), None)

    @contextlib.contextmanager
    def submit(self, workers: str, *, join: bool = False):
        """A body run on a worker lane of the enclosing timeline's `workers`, at this lane's
        planned instant: worker lane (submission ordinal mod `lanes`) (contract 0.20, rule V36).
        Its ops are those it would issue here, with the same indices, so the fingerprint is the
        body's written inline; in a run they wait on the worker lane, never on this lane. It
        only issues ops: no `compute`, cache or timeline statement, `acquire`, `release`,
        `parallel`, `submit`, or `span`. With `join` (contract 0.26), in a `span`: the span, and
        so this lane, waits for the body, whose reads draw on the staging the span names."""
        tl = self._timeline_frame()
        if tl is None:
            raise BuildError("submit: outside a timeline, where nothing is planned (V36)")
        if workers not in tl.label[1]:
            raise BuildError(f"submit: timeline `{tl.label[0]}` declares no workers `{workers}` (V36)")
        if join and not any(f.kind == "span" for f in self._frames):
            raise BuildError("submit: `join` outside a measured group, which is what waits for the body (V36)")
        body: list = []
        self._emit({"submit": {"workers": workers, **({"join": True} if join else {}), "body": body}})
        with self._push(body, "submit"):
            yield

    def keep(self):
        """In a cache's `on_evict` body (contract 0.34, rule V39): the victim stays in its place, to
        be taken again at a later tick; under `answer` on the storage's answer, under `when` on a
        parameter. The cache has timed eviction."""
        if not any(f.kind == "on_evict" for f in self._frames):
            raise BuildError("keep: outside a cache's `on_evict` body, where there is no victim to keep (V39)")
        self._emit({"keep": {}})

    def _run_ordered(self, what: str):
        """The enclosing timeline, whose order follows the run (V39); an `on_evict` body's, which is
        written where the timeline stands, its own."""
        tl = next((f for f in reversed(self._frames) if f.kind in ("timeline", "on_evict")), None)
        if tl is None:
            raise BuildError(f"{what}: outside a timeline, where nothing is planned (V39)")
        if tl.label[3] != "run":
            raise BuildError(f"{what}: in timeline `{tl.label[0]}`, whose order is the plan's: no run answers it (V39)")
        return tl

    @contextlib.contextmanager
    def answered(self, index: str, count, workers: str, *, bind: str, plan=None, frm=None):
        """The storage's answers for a range of keys (contract 0.34, rule V39; brief item 84's
        stage 2): the block, a body that only issues ops, run once a key with `index` from `frm`
        (0) for `count` keys, each submitted with `join` to the timeline's `workers`; the keys
        whose every answering op (one declaring `expect`) succeeded are bound to `bind`,
        ascending, once every body has ended, where the enclosing span stands. A failed `open`
        skips the ops on its handle. A walk nobody feeds takes a key as present when `plan` (a
        set a `holds`, a set operation, or an `answered` gave) holds it, every key when `plan` is
        None. It stands directly in a `span` of a timeline whose order follows the run. Yields
        `(index, the set)`; read the set after the span."""
        tl = self._run_ordered("answered")
        if workers not in tl.label[1]:
            raise BuildError(f"answered: timeline `{tl.label[0]}` declares no workers `{workers}` (V39)")
        if not any(f.kind == "span" for f in self._frames):
            raise BuildError("answered: outside a measured group, which is what waits for its bodies (V39)")
        if next(f for f in reversed(self._frames) if f.kind != "group").kind != "span":
            raise BuildError(f"answered: in a loop or a condition of measured group `{next(f.label for f in reversed(self._frames) if f.kind == 'span')}`; "
                             "it stands in the group's body, and binds where the group stands (V39)")
        if plan is not None and not isinstance(plan, SetRef):
            raise BuildError(f"answered: `plan` is a set a `holds`, a set operation, or an `answered` gave, not {type(plan).__name__} (V39)")
        check_ident(bind, "binding")
        if bind in self.wl._param_specs:
            raise BuildError(f"answered: `bind` {bind!r} has the name of a parameter (V32)")
        idx = self._new_index(index)
        body: list = []
        node = {"index": index}
        if frm is not None:
            node["from"] = ast_of(lift(frm, "answered from"))
        node.update({"count": ast_of(lift(count, "answered count")), "workers": workers})
        if plan is not None:
            node["plan"] = plan.name
        node.update({"bind": bind, "body": body})
        self._emit({"answered": node})
        with self._push(body, "submit", index=idx):
            yield idx, SetRef(bind)
        if not _expects(body):
            raise BuildError("answered: its body declares no answering op, one with `expect` (V39)")

    @contextlib.contextmanager
    def answer(self, op, *, errno, plan):
        """An op that branches on its answer (contract 0.34, rule V39; the note "an op that
        branches on its answer"): `op`, a callable that writes one op declaring `expect`
        (`lambda: c.stat(f, expect=["ENOENT"])`), issued; the block, ops alone, walked when its
        answer is one of `errno` (each one the op expects), and `otherwise()` directly after it
        when not. A walk nobody feeds takes `plan`, a truth, as whether it matches. In a
        timeline whose order follows the run, on any lane."""
        self._run_ordered("answer")
        errno = [errno] if isinstance(errno, str) else list(errno)
        if not errno:
            raise BuildError("answer: `match` names no error (V39)")
        got: list = []
        with self._push(got, "submit"):
            op()
        if len(got) != 1 or next(iter(got[0])) in CONTROL_KINDS:
            raise BuildError(f"answer: `op` writes {len(got)} statement(s); it writes one op (V39)")
        kind, a = next(iter(got[0].items()))
        if kind in ("read", "write") and "repeat" in a:
            raise BuildError(f"answer: `op` is a `{kind}` of many ops, not one (V39)")
        for e in errno:
            if e not in (a.get("expect") or []):
                raise BuildError(f"answer: `match` names {e}, which its `op` does not expect (V39)")
        then: list = []
        self._emit({"answer": {"op": got[0], "match": {"errno": errno}, "plan": ast_of(lift(plan, "answer plan")), "then": then}})
        with self._push(then, "submit"):
            yield

    def publish(self, timeline, **values):
        """An entry of the enclosing timeline: these values at this lane's planned time; in a
        group when `timeline` is `tl.group(g)` (contract 0.17)."""
        group = timeline.gid if isinstance(timeline, TimelineGroup) else None
        name = timeline.name if isinstance(timeline, (Timeline, TimelineGroup)) else check_ident(timeline, "timeline")
        if not values:
            raise BuildError("publish: no values")
        node = {"timeline": name}
        if group is not None:
            node["group"] = ast_of(group)
        node["values"] = {check_ident(k, "entry key"): ast_of(lift(v, f"publish {k}")) for k, v in values.items()}
        self._emit({"publish": node})

    def _keys(self, what: str, cache, keys) -> dict:
        from .dists import Cache, Member
        index = None
        if isinstance(cache, Member):
            cache, index = cache.cache, cache.index
        if not isinstance(cache, Cache):
            raise BuildError(f"{what}: its cache is one cache(...) made, as its timeline declares it, not {type(cache).__name__} (V33)")
        tl = self._timeline_frame()
        if tl is None:
            raise BuildError(f"{what}: no timeline declares cache {cache.name!r} around it (V33)")
        if not any(c is cache for c in tl.label[2]):
            raise BuildError(f"{what}: cache {cache.name!r} is not one timeline `{tl.label[0]}` declares (V33)")
        if not isinstance(keys, Keys):
            raise BuildError(f"{what}: its keys are a key range, keys(...) or chunk_keys(...), not {type(keys).__name__} (V33)")
        if keys.auto:                            # its caller named no index: numbered (V38)
            keys = keys.named(self.wl._free(keys.node["index"]))
        node = {"cache": cache.name}
        if index is not None:
            node["index"] = index
        node["keys"] = keys.node
        return node

    def probe(self, cache, keys, bind: str) -> Expr:
        """The longest leading run of `keys` (a key range, `keys(...)` or `chunk_keys(...)`) that
        `cache` holds; nothing changed. Library, not contract (ARCHITECTURE.md 7.1; the `probe`
        node of contracts 0.19 to 0.28): one `holds`, whose array is named `bind`, and the
        expression `run` of it from the range's first index, which is returned. One statement,
        as the node was, so no site moved when it went. A `let` of the expression is not
        reached by `@`; `prev` carries it."""
        return self.holds(cache, keys, bind).run(keys.frm)

    def holds(self, cache, keys, bind: str):
        """The indices of `keys` (a key range) whose keys `cache` (a `cache(...)` of the
        enclosing timeline) holds at this lane's
        planned instant, every one, not stopping at the first it lacks, ascending, bound to
        `bind`; nothing changed (contract 0.28, rule V33). Returns its SetRef: an ArrayRef
        (`[k]`, `.len`) with `.run(frm)` and `.below(bound)`, which `union`, `intersect`, and
        `minus` combine. What a lookup is made of, its rules the abstract's own statements."""
        node = self._keys("holds", cache, keys)
        return self._set_bind("holds", {"holds": {**node, "bind": bind}}, bind)

    def _set_bind(self, what: str, node: dict, bind: str):
        check_ident(bind, "binding")
        if bind in self.wl._param_specs:
            raise BuildError(f"{what}: `bind` {bind!r} has the name of a parameter (V32)")
        self._emit(node)
        return SetRef(bind)

    def _set(self, op: str, bind: str, of):
        if any(not isinstance(a, SetRef) for a in of):
            bad = next(a for a in of if not isinstance(a, SetRef))
            raise BuildError(f"set: its arrays are those a `holds` or a set bound, not {type(bad).__name__} (V33)")
        if len(of) < 2:
            raise BuildError(f"set: `of` names {len(of)} array; an operation is over two or more (V33)")
        return self._set_bind("set", {"set": {"bind": bind, "op": op, "of": [a.name for a in of]}}, bind)

    def union(self, bind: str, *of):
        """The indices any of the sets `of` holds (each a `holds`'s or a set's SetRef, two or
        more), ascending, bound to `bind` (contract 0.28, rule V33). Returns its SetRef."""
        return self._set("union", bind, of)

    def intersect(self, bind: str, *of):
        """The indices all of the sets `of` hold, bound to `bind` (contract 0.28)."""
        return self._set("intersect", bind, of)

    def minus(self, bind: str, *of):
        """The indices of the first of `of` that none of the rest holds, bound to `bind`
        (contract 0.28)."""
        return self._set("minus", bind, of)

    def touch(self, cache, keys):
        """Those of `keys` that `cache` holds, touched as one event (contract 0.19, keys 0.23,
        rule V33)."""
        self._emit({"touch": self._keys("touch", cache, keys)})

    def store(self, cache, keys, size=None, *, present: str | None = None, hold: str | None = None,
              found: str | None = None, taken: str | None = None):
        """Those of `keys` that `cache` lacks, stored as one event, `size` each in a cache that
        counts bytes; those it holds left (`present="keep"`, the default) or touched
        (`"touch"`, contract 0.23), before anything is stored. With `hold` (only with
        `present="touch"`, rule V34), what it touched and stored is this lane's until
        `release(hold)`. With `found`, the leading run of the keys held before it changed
        anything; with `taken`, an array of the indices it stored. Returns the Ref of `found`
        and the ArrayRef of `taken`, those given, one alone or a tuple in that order, or None
        (contract 0.19, keys 0.23, rule V33). The run held after it, its `bind` until contract
        0.29, is `probe` after it; `present="renew"` went with 0.29 too."""
        node = self._keys("store", cache, keys)
        if size is not None:
            node["size"] = ast_of(lift(size, "store size"))
        if present is not None:
            if present not in ("keep", "touch"):
                raise BuildError(f"store present: one of keep, touch, not {present!r}")
            node["present"] = present
        if hold is not None:
            if present != "touch":
                raise BuildError(f"store: `hold` {hold!r} holds what a store of present=\"touch\" touches and stores (V34)")
            node["hold"] = check_ident(hold, "hold")
        if found is not None:
            node["found"] = check_ident(found, "binding")
        if taken is not None:
            check_ident(taken, "taken")
            if taken in self.wl._param_specs:
                raise BuildError(f"store: `taken` {taken!r} has the name of a parameter (V32)")
            node["taken"] = taken
        self._emit({"store": node})
        out = []
        if found is not None:
            self._top.bindings[found] = None
            out.append(Ref(found))
        if taken is not None:
            out.append(ArrayRef(taken))
        return None if not out else out[0] if len(out) == 1 else tuple(out)

    def lookup(self, cache, keys, bind: str, size=None, hold: str | None = None) -> Ref:
        """A lookup that stores what it missed: the longest leading run of `keys` held in
        `cache`, bound to `bind`; the keys it holds touched, the others stored, and
        with `hold` all of them this lane's until `release(hold)`. On a cache that waits when
        full it waits, before it changes anything, until all of it fits. Library, not contract
        (ARCHITECTURE.md 7.1; the `lookup` node of contracts 0.16 to 0.22): one `store` of
        `present="touch"` with `found`."""
        return self.store(cache, keys, size, present="touch", hold=hold, found=bind)

    def acquire(self, resource: str, n, hold: str, *, index=None):
        """`n` units of a resource of the enclosing timeline, this lane's under `hold` until
        `release(hold)`; the lane waits in planned time while they are not free, first come
        first (contract 0.18, rule V34). `index` (contract 0.31): the member of a resource
        declared with a count."""
        if not any(f.kind == "timeline" for f in self._frames):
            raise BuildError(f"acquire: no timeline declares resource {resource!r} around it (V34)")
        node = {"resource": check_ident(resource, "resource")}
        if index is not None:
            node["index"] = ast_of(lift(index, "acquire index"))
        node["n"] = ast_of(lift(n, "acquire n"))
        node["hold"] = check_ident(hold, "hold")
        self._emit({"acquire": node})

    def release(self, hold: str):
        """What this lane holds under `hold`, given back (contract 0.18, rule V34)."""
        if not any(f.kind == "timeline" for f in self._frames):
            raise BuildError(f"release: {hold!r} outside a timeline (V34)")
        self._emit({"release": {"hold": check_ident(hold, "hold")}})

    def array(self, name: str, count, index: str, value) -> "ArrayRef":
        """`count` values computed once, here, each with `index` bound as a loop index (so its
        draws are positional): `value` is an expression or a function of the index. Read with
        `[k]` and `.len` (contract 0.15, rule V32)."""
        check_ident(name, "array")
        if any(f.kind == "loop" for f in self._frames):
            raise BuildError(f"array {name!r} inside a loop (V32)")
        if name in self.wl._param_specs:
            raise BuildError(f"array {name!r} has the name of a parameter (V32)")
        idx = self._new_index(index)
        v = value(idx) if callable(value) else value
        self._emit({"array": {"name": name, "count": ast_of(lift(count, "array count")), "index": index,
                              "value": ast_of(lift(v, f"array {name}"))}})
        return ArrayRef(name)

    @contextlib.contextmanager
    def loader(self, name: str, *, workers, prefetch, batches, ordered: bool = True, index: str = "b"):
        """PyTorch-style loader: `workers` sub-actors filling an ordered channel `name` of
        workers x prefetch slots with exactly `batches` batches. Yields the worker cursor
        whose `.index` is the batch index."""
        check_ident(name, "loader")
        idx = self._new_index(index)
        self._nonneg_indices.add(index)
        if name in self._top.channels:
            raise BuildError(f"channel {name!r} already declared")
        self._top.channels.add(name)
        body: list = []
        self._emit({"loader": {"name": name, "index": index,
                               "workers": ast_of(lift(workers, "workers")),
                               "prefetch": ast_of(lift(prefetch, "prefetch")),
                               "batches": ast_of(lift(batches, "batches")),
                               "ordered": bool(ordered), "body": body}})
        with self._push(body, "loader", idx):
            yield Sub(self, idx)

    def channel(self, name: str, capacity, *, ordered: bool = True) -> str:
        check_ident(name, "channel")
        if name in self._top.channels:
            raise BuildError(f"channel {name!r} already declared")
        self._top.channels.add(name)
        self._emit({"channel": {"name": name, "capacity": ast_of(lift(capacity, "capacity")),
                                "ordered": bool(ordered)}})
        return name

    def put(self, channel: str, seq):
        self._need_channel(channel)
        self._emit({"put": {"channel": channel, "seq": ast_of(lift(seq, "seq"))}})

    def take(self, channel: str):
        self._need_channel(channel)
        self._emit({"take": {"channel": channel}})

    def _need_channel(self, name):
        if name not in self._top.channels:
            raise BuildError(f"channel {name!r} not declared in this actor")

    def hook(self, name: str, scope: str = "instance"):
        """A callout here by name (contract 0.41, rule V47): `sync` (sync(2)) or `drop_caches`
        (what `aeiou run --drop-caches` does), each name's generic meaning the runner's and a
        command the person running may bind in its place (`--hook NAME=COMMAND`). `scope`:
        `instance`, each instance where it stands; `host`, once a host, every instance waiting
        for it; `run`, once, on rank 0. Issues no op; never in a timeline."""
        if name not in ("drop_caches", "sync"):
            raise BuildError(f"hook `{name}`: no such hook; this contract's are `drop_caches`, `sync` (V47)")
        if scope not in ("instance", "host", "run"):
            raise BuildError(f"hook `{name}`: scope {scope!r} is not `instance`, `host`, or `run`")
        if self._timeline_frame() is not None:
            raise BuildError("a `hook` inside a timeline: a run issues a lane's ops at their planned times (V47)")
        self._emit({"hook": {"name": name, "scope": scope}})

    def emit(self, name: str, value, reduce: str):
        """Report `value` under `result.emit.NAME`, reduced over every instance on every host
        by `min`, `max`, `sum`, or `hist` (contract 0.41, rule V46). A value read from `clock()`
        is a duration (readings that net to none: `t1 - t0`) or an instant (one net: `t0`), an
        instant reduced by `min` or `max` and put on rank 0's clock. Never in a timeline."""
        check_ident(name, "emit")
        if reduce not in ("min", "max", "sum", "hist"):
            raise BuildError(f"emit `{name}`: reduce {reduce!r} is not `min`, `max`, `sum`, or `hist`")
        if self._timeline_frame() is not None:
            raise BuildError("an `emit` inside a timeline: a run issues a lane's ops at their planned times (V46)")
        self._emit({"emit": {"name": name, "value": ast_of(lift(value, f"emit {name}")), "reduce": reduce}})

    def barrier(self, scope: str = "global"):
        if scope not in ("global", "host"):
            check_ident(scope, "barrier group")
        self._emit({"barrier": {"scope": scope}})

    def compute(self, ns, recompute=None):
        """Emulated compute of `ns` nanoseconds (an expression, or draw(dist)). In a timeline
        `ns` is the demand part, on the lane's demand clock (contract 0.37, rule V41), and
        `recompute`, nanoseconds that may read what the run found (a lookup's prefix), moves the
        planned clock alone: recomputing what storage did not give."""
        if isinstance(ns, Dist):
            ns = Draw(ns)
        elif isinstance(ns, Param) and self.wl._param_specs.get(ns.name, {}).get("kind") == "dist":
            ns = Draw(ns)
        node = {"ns": ast_of(lift(ns, "compute"))}
        if recompute is not None:
            if self._timeline_frame() is None:
                raise BuildError("compute: a recompute outside a timeline, where no clock is the demand's (V41)")
            node["recompute"] = ast_of(lift(recompute, "compute recompute"))
        self._emit({"compute": node})

    @contextlib.contextmanager
    def when(self, test):
        """Statement conditional over indices, parameters, bindings, and the actor id."""
        test = lift(test, "when")
        body: list = []
        self._emit({"cond": {"if": ast_of(test), "then": body}})
        with self._push(body, "then"):
            yield

    @contextlib.contextmanager
    def otherwise(self):
        """The else branch of the immediately preceding `when`, or of an `answer` (contract
        0.34): walked when its op's answer does not match."""
        prev = self._top.body[-1] if self._top.body else None
        if prev and "answer" in prev and "else" not in prev["answer"]:
            body: list = []
            prev["answer"]["else"] = body
            with self._push(body, "submit"):
                yield
            return
        if not (prev and "cond" in prev and "else" not in prev["cond"]):
            raise BuildError("otherwise() must directly follow a when() or an answer() block")
        body = []
        prev["cond"]["else"] = body
        with self._push(body, "else"):
            yield

    @contextlib.contextmanager
    def every(self, n, *, index: Index | None = None):
        """When the innermost (or the given) loop index is a multiple of n."""
        idx = self.index if index is None else index
        with self.when(idx % n == 0):
            yield

    @contextlib.contextmanager
    def choose(self, name: str):
        """Run one arm, chosen positionally by weight: `with c.choose("op") as ch:` and
        `with ch.arm(0.8): ...` an arm. Library, not contract (ARCHITECTURE.md 7.1): a draw of
        the arm's index bound to `name`, an `empirical` over the arms' weights, and a `cond` an
        arm; the contract's `choose` node is not emitted."""
        arm = self.let(name, Draw(Dist("empirical", {"values": [0], "weights": [1]})))
        node = self._top.body[-1]["let"]
        weights: list = []
        yield Chooser(self, arm, weights)
        if not weights:
            raise BuildError("choose() needs at least one arm")
        if sum(weights) <= 0:
            raise BuildError("choose: total weight is zero")
        value = Draw(Dist("empirical", {"values": list(range(len(weights))), "weights": weights}))
        node["value"] = ast_of(value)
        self._top.bindings[name] = value

    @contextlib.contextmanager
    def phase(self, name):
        """Statistics label; no effect on execution or the fingerprint. `name` may be a
        `when` expression choosing between strings."""
        name = lift(name, "phase name")
        if not isinstance(name, (str, Node)):
            raise BuildError("phase name must be a string or an expression")
        body: list = []
        self._emit({"phase": {"name": ast_of(name), "body": body}})
        with self._push(body, "phase"):
            yield

    @contextlib.contextmanager
    def group(self, name: str, measure: str | None = None, staging: str | None = None, key=None, close=None):
        """Statements that are one in their parent (contract 0.35, rule V40): the statements
        after the group keep their sites whatever it holds, and a draw in it is keyed by `name`
        and its path within it, wherever the group stands. Transparent to scope: what it binds
        is read after it. Wrap a helper's statements in one so that writing more or fewer of
        them moves no draw of its caller. `name` is used once in the abstract.

        With `measure` (contract 0.36, in place of 0.20's `span`), also a measured part of this
        lane: a run reports its D under `measure`, which several groups may share
        (`result.group.MEASURE.*`), from its launch (planned time plus the lane's lag on entry)
        to its last op's completion or, when a `compute` ends it, its planned end plus the lag.
        Outside a timeline (contract 0.24): the elapsed time of its body each time it is
        entered, its own ops and a joined `parallel`'s, with no `staging`, no `compute`, and no
        wait on another actor (`barrier`, a channel, a `loader`) in it. Nothing in the plan or
        the fingerprint. Never in a `submit` body; never a `parallel` in it, nor a `store` of
        `present: touch`; measured groups nest. With `staging`, the timeline's workers whose
        staging its reads draw on while in flight, loads into the pool the pending stores hold
        (contract 0.21).

        With `key` and `close` (contract 0.39, rule V43; a measured group in a timeline): the
        instances of `measure` on this lane with one integer `key` are one, from the first's
        launch to the end of the one where `close` holds, judged by the first's start, what
        stands between them in its D (a turn of a session's steps, keyed by its number and
        closed by its last step). Both read where the group begins, and never what follows the
        run; a key nothing closes is not counted, its judged instances reported as
        `result.group.MEASURE.open`."""
        check_ident(name, "group")
        if name in self.wl._groups:
            raise BuildError(f"group `{name}` is named twice in the abstract; a group's name keys the draws in it (V40)")
        if measure is None and staging is not None:
            raise BuildError(f"group `{name}`: a group with no `measure` draws on no staging; `staging` is a measured part's (V36)")
        if measure is not None:
            check_ident(measure, "measure")
            tl = self._timeline_frame()
            if tl is None:
                if staging is not None:
                    raise BuildError(f"measured group `{measure}`: `staging` names a timeline's workers, and no timeline encloses it (V36)")
            elif staging is not None and staging not in tl.label[1]:
                raise BuildError(f"measured group `{measure}`: timeline `{tl.label[0]}` declares no workers `{staging}` (V36)")
        if (key is None) != (close is None):
            raise BuildError(f"group `{name}`: `key` and `close` go together: the instances of one key are one until the one that closes it (V43)")
        if key is not None:
            if measure is None:
                raise BuildError(f"group `{name}`: a group with no `measure` has no instances to make one; `key` and `close` are a measured group's (V43)")
            if self._timeline_frame() is None:
                raise BuildError(f"measured group `{measure}`: `key` and `close` outside a timeline, whose lanes alone make one instance of several (V43)")
        self.wl._groups.add(name)
        body: list = []
        extra = {} if measure is None else {"measure": measure, **({"staging": staging} if staging is not None else {})}
        if key is not None:
            extra.update(key=ast_of(lift(key, "group key")), close=ast_of(lift(close, "group close")))
        self._emit({"group": {"name": name, **extra, "body": body}})
        with self._push(body, "group" if measure is None else "span", label=measure):
            yield

    def trace(self, file: str, sha256: str):
        """A captured trace of a real application, executed literally (schema: the `trace`
        node; its file format is deferred). `file` is relative to the AST document."""
        if not re.match(r"^[0-9a-f]{64}$", sha256):
            raise BuildError("trace sha256 must be 64 hex digits")
        self._emit({"trace": {"file": file, "sha256": sha256}})

    # ---- ops ----
    def _op(self, kind: str, args: dict, repeat=None):
        node = {kind: _strip_none(args)}
        if repeat is None:
            self._emit(node)
        else:
            # integer repeat: a loop with a generated index (schema/README.md §3)
            name = self.wl._free("rep")          # numbered across the abstract (V38)
            with self.loop(name, repeat):
                self._emit(node)

    def _dataset_of(self, h):
        """Dataset name if the handle is (a binding to) a dataset file, dir, sample, region, or chunk."""
        if isinstance(h, Ref):
            return self._dataset_of(self._lookup(h.name))
        if isinstance(h, (FileHandle, DirHandle, Consume, Pick, InventoryHandle)):
            return h.dataset
        if isinstance(h, FileOf):
            return self._dataset_of(h.of)
        return None

    def _read_only(self, h, what):
        ds = self._dataset_of(h)
        if ds:
            raise BuildError(f"{what} on dataset {ds}: datasets are read-only, writes go to namespaces "
                             f"(schema/README.md V12)")
        ns = self._input_namespace_of(h)
        if ns:
            raise BuildError(f"{what} on input namespace {ns}: input namespaces are read-only "
                             f"(schema/README.md V14)")

    def _object_store_namespace(self, h):
        """Namespace name if the handle is (a binding to) an object of a namespace declared
        `protocol: s3`."""
        if isinstance(h, Ref):
            return self._object_store_namespace(self._lookup(h.name))
        if isinstance(h, ObjectHandle) and self.wl._namespaces[h.namespace].spec.get("protocol") == "s3":
            return h.namespace
        return None

    def _once_in_order(self, h, what):
        """V18: an object in an object store is written once, in order from 0, by one upload."""
        ns = self._object_store_namespace(h)
        if ns:   # in the reference checker's words (schema/check.py, validate.rs)
            why = ("an object is made only by the upload an open with WRONLY begins, and a read-only handle writes none"
                   if what.endswith("without WRONLY") else f"an object is written once, in order from 0, and has no {what}")
            raise BuildError(f"{what} on namespace `{ns}`, declared `protocol: s3`: {why} (V18)")

    def _input_namespace_of(self, h):
        if isinstance(h, Ref):
            return self._input_namespace_of(self._lookup(h.name))
        if isinstance(h, ObjectHandle) and self.wl._namespaces[h.namespace].input:
            return h.namespace
        return None

    def open(self, file, flags, *, mode: int | None = None, expect=None):
        flags = _flags(flags)
        if "DIRECT" in flags and self.wl.posix == "mmap":
            # an open's own O_DIRECT, which a mapping cannot carry out (FS_API_SWEEP.md S-24)
            raise BuildError(f"workload {self.wl.name}: open with DIRECT under posix `mmap`: its reads are page faults on a mapping, through the page cache")
        if set(flags) & WRITE_FLAGS:
            self._read_only(file, "open for writing")
        for f in flags:
            if f in ("APPEND", "RDWR", "EXCL"):
                self._once_in_order(file, f"open with {f}")
            # an upload is begun by WRONLY alone (a close missing from the body is the
            # checker's, at build)
            if f in ("CREAT", "TRUNC") and "WRONLY" not in flags:
                self._once_in_order(file, f"open with {f} without WRONLY")
        self._op("open", {"file": _handle(file).ast(), "flags": flags, "mode": mode,
                          "expect": _expect(expect)})

    def _fileop(self, kind, file, expect):
        self._op(kind, {"file": _handle(file).ast(), "expect": _expect(expect)})

    def close(self, file, *, expect=None): self._fileop("close", file, expect)
    def fstat(self, file, *, expect=None): self._fileop("fstat", file, expect)
    def stat(self, file, *, expect=None): self._fileop("stat", file, expect)

    def access(self, file, mode="F_OK", *, expect=None):
        """`access(2)` of a path, open or not (contract 0.42, rule V50): `mode` `"F_OK"`, whether
        it exists, or one or a list of `"R_OK"`, `"W_OK"`, `"X_OK"`. Changes nothing."""
        modes = [mode] if isinstance(mode, str) else list(mode)
        if not modes or any(m not in ("F_OK", "R_OK", "W_OK", "X_OK") for m in modes):
            raise BuildError(f"access mode {mode!r}: F_OK, or some of R_OK, W_OK, X_OK (V50)")
        if "F_OK" in modes and len(modes) > 1:
            raise BuildError("access mode: F_OK stands alone (V50)")
        if len(set(modes)) != len(modes):
            raise BuildError(f"access mode {mode!r}: a mode twice (V50)")
        self._op("access", {"file": _handle(file).ast(), "mode": modes, "expect": _expect(expect)})
    def fsync(self, file, *, expect=None): self._fileop("fsync", file, expect)
    def fdatasync(self, file, *, expect=None): self._fileop("fdatasync", file, expect)
    def unlink(self, file, *, expect=None):
        self._read_only(file, "unlink")
        self._fileop("unlink", file, expect)

    def read(self, file, len, *, offset=None, repeat=None, expect=None):
        """`read(f, len)` sequential from the current position; with `offset`, positioned
        (pread). `repeat="until_eof"` reads until the known size is exhausted; an integer or
        expression repeat is a loop."""
        h = _handle(file)
        args = {"file": h.ast(), "len": ast_of(lift(len, "read len")),
                "offset": None if offset is None else ast_of(lift(offset, "read offset")),
                "expect": _expect(expect)}
        if isinstance(repeat, str) and repeat == "until_eof":
            args["repeat"] = "until_eof"
            self._note_until_eof(h)
            self._op("read", args)
        else:
            if isinstance(repeat, str):
                raise BuildError(f"read repeat must be until_eof, a count, or an expression; got {repeat!r}")
            self._op("read", args, repeat=None if repeat is None else lift(repeat, "repeat"))

    def write(self, file, len, *, offset=None, repeat=None, expect=None):
        h = _handle(file)
        self._read_only(h, "write")
        if isinstance(repeat, str):
            raise BuildError("write has no until_eof; give a count")
        args = {"file": h.ast(), "len": ast_of(lift(len, "write len")),
                "offset": None if offset is None else ast_of(lift(offset, "write offset")),
                "expect": _expect(expect)}
        if isinstance(h, Ref):
            self._top.written.add(h.name)
        self._op("write", args, repeat=None if repeat is None else lift(repeat, "repeat"))

    def _note_until_eof(self, h: Handle):
        """Rule V4 at construction: until_eof on an as_written object needs the binding the
        creating writes used."""
        target = h
        if isinstance(h, Ref):
            target = self._lookup(h.name)
        if isinstance(target, ObjectHandle):
            ns = self.wl._namespaces.get(target.namespace)
            if ns and isinstance(ns.spec["size"], str) and ns.spec["size"] == "as_written":
                if not (isinstance(h, Ref) and h.name in self._top.written):
                    raise BuildError("until_eof on an as_written object needs the handle binding "
                                     "the creating writes used (same position)")

    def lseek(self, file, offset, whence: str = "SET"):
        if whence not in WHENCE:
            raise BuildError(f"lseek whence must be one of {WHENCE}")
        self._op("lseek", {"file": _handle(file).ast(), "offset": ast_of(lift(offset, "lseek offset")),
                           "whence": whence})

    def ioctl(self, file, request: str, *, expect=None):
        if request not in IOCTLS:
            raise BuildError(f"ioctl request must be one of {IOCTLS}")
        self._op("ioctl", {"file": _handle(file).ast(), "request": request, "expect": _expect(expect)})

    def fadvise(self, file, advice: str, *, offset=None, len=None, expect=None):
        """`posix_fadvise(fd, offset, len, advice)` on an open file (`len` 0 or absent: to EOF).
        WILLNEED starts readahead on NFS; pyarrow issues one before every coalesced read."""
        if advice not in ADVICE:
            raise BuildError(f"fadvise advice must be one of {ADVICE}")
        self._op("fadvise", {"file": _handle(file).ast(), "advice": advice,
                             "offset": None if offset is None else ast_of(lift(offset, "fadvise offset")),
                             "len": None if len is None else ast_of(lift(len, "fadvise len")),
                             "expect": _expect(expect)})

    def truncate(self, file, len, *, expect=None):
        """`truncate(2)` of a path, open or not (contract 0.14): a changing op, as `ftruncate`."""
        self._read_only(file, "truncate")
        self._once_in_order(file, "truncate")
        self._op("truncate", {"file": _handle(file).ast(), "len": ast_of(lift(len, "len")),
                              "expect": _expect(expect)})

    def ftruncate(self, file, len, *, expect=None):
        self._read_only(file, "ftruncate")
        self._once_in_order(file, "ftruncate")
        self._op("ftruncate", {"file": _handle(file).ast(), "len": ast_of(lift(len, "len")),
                               "expect": _expect(expect)})

    def fallocate(self, file, len, *, offset=None, mode=(), expect=None):
        """`fallocate(2)`; `mode` its flags by name (contract 0.14: `KEEP_SIZE`, `PUNCH_HOLE`, ...;
        none, mode 0, allocates and extends), a mode the kernel takes (V29)."""
        self._read_only(file, "fallocate")
        self._once_in_order(file, "fallocate")
        mode = list(mode)
        bad = [f for f in mode if f not in FALLOC_FLAGS]
        if bad:
            raise BuildError(f"fallocate mode flag {bad[0]!r}: one of {FALLOC_FLAGS}")
        if builtins.len(set(mode)) != builtins.len(mode):
            raise BuildError(f"fallocate mode {mode}: a flag twice")
        why = falloc_refused(mode)
        if why:
            raise BuildError(f"fallocate mode: {why} (V29)")
        self._op("fallocate", {"file": _handle(file).ast(),
                               "offset": None if offset is None else ast_of(lift(offset, "offset")),
                               "len": ast_of(lift(len, "len")), "mode": mode or None,
                               "expect": _expect(expect)})

    def mkdir(self, dir, *, mode: int | None = None, expect=None):
        self._read_only(dir, "mkdir")
        self._op("mkdir", {"dir": _handle(dir, "dir").ast(), "mode": mode, "expect": _expect(expect)})

    def rmdir(self, dir, *, expect=None):
        self._read_only(dir, "rmdir")
        self._op("rmdir", {"dir": _handle(dir, "dir").ast(), "expect": _expect(expect)})

    def rename(self, src, dst, *, expect=None):
        self._read_only(src, "rename")
        self._read_only(dst, "rename")
        self._op("rename", {"from": _handle(src, "from").ast(), "to": _handle(dst, "to").ast(),
                            "expect": _expect(expect)})

    def readdir(self, dir, *, repeat: str = "until_end", expect=None):
        if repeat != "until_end":
            raise BuildError("readdir repeat is always until_end")
        self._op("readdir", {"dir": _handle(dir, "dir").ast(), "repeat": "until_end",
                             "expect": _expect(expect)})


class Timeline:
    """A `timeline` by name: what its lanes published (contract 0.15)."""

    def __init__(self, name: str):
        self.name = name

    @property
    def published(self) -> Expr:
        return Published(self.name)

    def entry(self, index, key: str) -> Expr:
        return Entry(self.name, index, key)

    def group(self, g) -> "TimelineGroup":
        """The entries of group `g` (contract 0.17): counted and indexed apart from the others,
        and `publish(tl.group(g), ...)` puts one there."""
        return TimelineGroup(self.name, lift(g, "timeline group"))


class TimelineGroup:
    """A group of a timeline's entries (contract 0.17)."""

    def __init__(self, name: str, gid):
        self.name, self.gid = name, gid

    @property
    def published(self) -> Expr:
        return Published(self.name, self.gid)

    def entry(self, index, key: str) -> Expr:
        return Entry(self.name, index, key, self.gid)


CONTROL_KINDS = {"let", "loop", "parallel", "channel", "put", "take", "loader", "barrier", "compute", "cond", "phase", "group",
                 "trace", "timeline", "publish", "demand", "array", "acquire", "release", "holds", "set", "touch",
                 "store", "submit", "answered", "answer", "keep"}


def _expects(nodes) -> bool:
    """Whether a body holds an op that declares `expect` (V39): an answering op."""
    for node in nodes:
        kind, a = next(iter(node.items()))
        if not isinstance(a, dict):
            continue
        if a.get("expect") or (kind == "answer"):
            return True
        if any(isinstance(a.get(k), list) and _expects(a[k]) for k in ("body", "then", "else")):
            return True
    return False


def _binders(kind: str, a: dict):
    """The names a statement binds, each with what binds it (V38, contract 0.33): those an
    expression reads, as `schema/check.py`'s `v38_one_namespace` lists them."""
    if not isinstance(a, dict):
        return []
    out = []
    if kind == "let":
        out.append((a["name"], "let"))
    elif kind in ("loop", "parallel", "loader"):
        out.append((a["index"], kind))
    elif kind == "array":
        out += [(a["index"], "array's index"), (a["name"], "array")]
    elif kind in ("holds", "touch", "store"):
        out.append((a["keys"]["index"], f"key range of the {kind}"))
    elif kind == "answered":
        out.append((a["index"], "answered's index"))
    if kind in ("holds", "set", "answered"):
        out.append((a["bind"], f"{kind}'s bind"))
    if kind == "store":
        out += [(a[k], f"store's {k}") for k in ("found", "taken") if k in a]
    return out


_PACKAGE = __file__.rsplit("/", 1)[0] + "/"
_CONTEXTLIB = contextlib.__file__


def _where() -> str:
    """The script's line a statement was made from: the first frame outside this package (and
    outside `contextlib`, which enters a `with` statement's body for it)."""
    f = sys._getframe(1)
    while f is not None and (f.f_code.co_filename.startswith(_PACKAGE) or f.f_code.co_filename == _CONTEXTLIB):
        f = f.f_back
    if f is None:
        return "an unknown line"
    return f"{f.f_code.co_filename.rsplit('/', 1)[-1]}:{f.f_lineno}"


class Keys:
    """A key range of a `holds`, `touch`, or `store` (contract 0.23): made by `keys` or
    `chunk_keys`."""

    def __init__(self, node: dict, frm=0, remake=None, auto: bool = False):
        self.node = node
        self.frm = frm              # its first index, as written in `from` (0 when left out)
        self._remake = remake       # the range again under another index name
        self.auto = auto            # named by the builder where it is used (V38)

    def named(self, index: str) -> "Keys":
        """The same range under the index name `index`: a name is bound once in an abstract
        (V38, contract 0.33), so a range used by a second statement is named again."""
        check_ident(index, "keys index")
        if self._remake is not None:
            return self._remake(index)
        old = self.node["index"]

        def sub(e):
            if isinstance(e, dict):
                return {"index": index} if e == {"index": old} else {k: sub(v) for k, v in e.items()}
            if isinstance(e, list):
                return [sub(v) for v in e]
            return e
        return Keys(dict(self.node, index=index, key=sub(self.node["key"])), self.frm)


def keys(index: str, count, key, frm=0) -> Keys:
    """The key range of `count` keys from index `frm`: `key`, a function of the index (or an
    expression that reads `Index(index)`), computed at each. The cache knows a key as an
    integer; an entry's `pos` is its index (contract 0.23, rule V33)."""
    idx = Index(check_ident(index, "keys index"))
    k = key(idx) if callable(key) else key
    node = {"index": index}
    if not (isinstance(frm, int) and not isinstance(frm, bool) and frm == 0):
        node["from"] = ast_of(lift(frm, "keys from"))
    node["count"] = ast_of(lift(count, "keys count"))
    node["key"] = ast_of(lift(k, "keys key"))
    remake = (lambda name: keys(name, count, key, frm)) if callable(key) else None
    return Keys(node, frm, remake)


def chunk_keys(seq, per, frm=0, count=None, *, chunks=None, index: str | None = None, clip: bool = True) -> Keys:
    """The keys of whole chunks of `per` blocks of the sequence `seq`, a binding: chunks `frm`
    to `frm + count` (to the sequence's end with no `count`), cut at the sequence's end unless
    `clip=False`, each one's `pos` its chunk index; or the chunks whose indices the array
    `chunks` holds (an `array`'s or a `taken`'s ArrayRef, or a parameter array's name), in its
    order, each one's `pos` its index in the array, all of them or with `count` the first that
    many. Library over `keys` and `chunk_key`. With no `index`, the range is named where it is
    used, `j` or the first `j_N` the abstract has not bound (V38, contract 0.33)."""
    if index is None:
        made = chunk_keys(seq, per, frm, count, chunks=chunks, index="j", clip=clip)
        made.auto = True
        return made
    from .dists import chunk_key, seq_len, min_, max_
    if not isinstance(seq, Ref):
        raise BuildError("chunk_keys: the sequence is a binding (let it first): written in the key, its expression "
                         "would be computed again at every index")
    if chunks is not None:
        if not (isinstance(frm, int) and frm == 0):
            raise BuildError("chunk_keys: `chunks` in place of `frm`, not beside it")
        arr = chunks if isinstance(chunks, ArrayRef) else ArrayRef(check_ident(chunks, "chunks"))
        return keys(index, arr.len if count is None else count, lambda j: chunk_key(seq, arr[j], per))
    n = seq_len(seq) // per
    zero = isinstance(frm, int) and not isinstance(frm, bool) and frm == 0
    if clip and not zero:
        frm = min_(frm, n)
    if count is None:
        count = n if zero else max_(0, n - frm)
    elif clip:
        count = max_(0, min_(count, n if zero else n - frm))
    return keys(index, count, lambda j: chunk_key(seq, j, per), frm=frm)


class ArrayRef:
    """An `array` by name: `[k]` is `elem`, `.len` is `len`."""

    def __init__(self, name: str):
        self.name = name

    def __getitem__(self, i) -> Expr:
        return Elem(self.name, i)

    @property
    def len(self) -> Expr:
        return Reduce("len", self.name)


class SetRef(ArrayRef):
    """The array a `holds` or a set operation bound (contract 0.28): ascending, distinct indices."""

    def run(self, frm) -> Expr:
        """How many consecutive indices `frm`, `frm + 1`, ... it holds: its leading run from there."""
        return SetMeasure("run", self.name, frm)

    def below(self, bound) -> Expr:
        """How many of its elements are less than `bound`: its first that many."""
        return SetMeasure("below", self.name, bound)


class Sub:
    """A view of a cursor inside `parallel` or `loader`, carrying that construct's index."""

    def __init__(self, cursor: Cursor, index: Index):
        object.__setattr__(self, "_cursor", cursor)
        object.__setattr__(self, "index", index)

    def __getattr__(self, name):
        return getattr(self._cursor, name)


class Chooser:
    def __init__(self, cursor: Cursor, arm: Ref, weights: list):
        self._cursor, self._arm, self._weights = cursor, arm, weights

    @contextlib.contextmanager
    def arm(self, weight):
        if (not isinstance(weight, (int, float)) or isinstance(weight, bool)
                or not math.isfinite(weight) or weight < 0):
            raise BuildError(f"arm weight must be a finite non-negative number, got {weight!r}")
        self._weights.append(weight)
        with self._cursor.when(self._arm == len(self._weights) - 1):
            yield
