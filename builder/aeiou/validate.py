"""Validation against the published schema and the semantic rules of schema/README.md.

The schema and the reference checker live in `schema/` at the repository root; the builder
loads them from there, or from $AEIOU_SCHEMA_DIR. They are the runner's contract and the
repository holds no second copy: the wheel carries them inside the package, copied when it is
built (pyproject.toml), and `schema_dir` finds them there first.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import pathlib

from .nodes import BuildError


def schema_dir() -> pathlib.Path:
    env = os.environ.get("AEIOU_SCHEMA_DIR")
    if env:
        return pathlib.Path(env)
    here = pathlib.Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "schema" / "abstract-ast.schema.json"
        if cand.exists():
            return cand.parent
    raise BuildError("cannot find schema/abstract-ast.schema.json; set AEIOU_SCHEMA_DIR")


@functools.lru_cache(maxsize=1)
def _load():
    d = schema_dir()
    schema = json.loads((d / "abstract-ast.schema.json").read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("aeiou_schema_check", d / "check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return schema, mod


# the op counts of every document this process has found valid, by the hash of its JSON: a build
# judges an abstract as it is built, prints its counts, and locks each of its cases (RC4)
_VALID: dict[str, dict] = {}


def _key(ast) -> str | None:
    try:
        return hashlib.sha256(json.dumps(ast, sort_keys=True).encode()).hexdigest()
    except (TypeError, ValueError):     # no JSON: the checkers say so, each time
        return None


def validate(ast: dict, name: str | None = None) -> None:
    """Raise BuildError listing every schema and semantic error. A document this process has
    found valid is not judged again; a refused one is, its errors naming what `name` says."""
    key = _key(ast)
    if key in _VALID:
        return
    _, check = _load()
    name = name or ast.get("name", "ast")
    # the integer range first, as check.py and the runner judge it
    errors = [f"{name}: {'/'.join(map(str, p))}: {m}" for p, m in check.int_range(ast)]
    errors = errors or [f"{name}: {'/'.join(map(str, e.absolute_path))}: {e.message[:300]}"
                        for e in sorted(check.validator().iter_errors(ast), key=lambda e: list(e.absolute_path))]
    chk = None
    if not errors:
        chk = check.Check(ast, name)
        errors = chk.run()
    if errors:
        raise BuildError("AST rejected:\n  " + "\n  ".join(errors))
    if key:
        _VALID[key] = dict(sorted(chk.ops.items()))


def floor_version() -> str:
    """The lowest contract version the checkers read."""
    return _load()[1].FLOOR


def lowest_version(ast: dict) -> str:
    """The lowest contract version that holds what the document uses (brief item 80)."""
    return _load()[1].lowest(ast)[0]


def op_counts(ast: dict) -> dict:
    known = _VALID.get(_key(ast))
    if known is not None:
        return dict(known)
    _, check = _load()
    chk = check.Check(ast, ast.get("name", "ast"))
    chk.run()
    return dict(sorted(chk.ops.items()))
