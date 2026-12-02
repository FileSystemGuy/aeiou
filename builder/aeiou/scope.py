"""A script's own names, bound once across its scopes (brief item 86; `DESIGN_REVIEW.md` §3.100,
the note "One namespace: a name is bound once in a document").

Rule V38 holds an abstract's names to one namespace, but an authoring script's Python names are
the host language's, which no rule of the contract sees: stage B's `E`, rebound inside a
function over the module's step kind, moved the demand with no error. `aeiou-build` reads the
script with this before running it and refuses a function, lambda, or class body that binds a
name an enclosing scope binds. Rebinding a name in its own scope is left alone (a loop's
variable, a value updated), and so are comprehension variables, which live in the
comprehension, and `_`. A star import is refused (2026-12-02, the user's "Add the restriction on
"import *""): a script imports the names it reads, so a name it reads and never binds is a
`NameError` at build time, never one a star import brought in (`aeiou`'s `s`, seconds, or `ns`);
~~such an import's names counted as the module's~~.

Read with `ast`, not `symtable`: since Python 3.12 (PEP 709) `symtable` folds a list
comprehension's variable into the function around it.
"""
from __future__ import annotations

import ast

EXEMPT = {"_"}
COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _label(node) -> str:
    if isinstance(node, ast.Lambda):
        return "a lambda"
    if isinstance(node, ast.ClassDef):
        return f"class {node.name}"
    return f"{node.name}()"


def _targets(t, out):
    """The names an assignment target binds, with their lines."""
    if isinstance(t, ast.Name):
        out.append((t.id, t.lineno))
    elif isinstance(t, (ast.Tuple, ast.List)):
        for e in t.elts:
            _targets(e, out)
    elif isinstance(t, ast.Starred):
        _targets(t.value, out)


def _bindings(scope) -> tuple[list, list]:
    """The names `scope` (a module, function, lambda, or class) binds, in source order with
    their lines, and the nested scopes it holds. A `global` or `nonlocal` name is the outer
    scope's, so not bound here."""
    out, nested, declared = [], [], set()
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        a = scope.args
        for arg in a.posonlyargs + a.args + a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x]:
            out.append((arg.arg, arg.lineno))
    body = [scope.body] if isinstance(scope, ast.Lambda) else scope.body

    def visit(node):
        if isinstance(node, SCOPES):
            if not isinstance(node, ast.Lambda):
                out.append((node.name, node.lineno))
            # what is evaluated where it is defined belongs to this scope
            if isinstance(node, ast.ClassDef):
                outside = node.bases + [k.value for k in node.keywords]
            else:
                outside = node.args.defaults + [d for d in node.args.kw_defaults if d is not None]
            for d in getattr(node, "decorator_list", []) + outside:
                visit(d)
            nested.append(node)
            return
        if isinstance(node, COMPREHENSIONS):
            # its variables are its own; a walrus in it binds in this scope
            for sub in ast.walk(node):
                if isinstance(sub, ast.NamedExpr):
                    _targets(sub.target, out)
                elif isinstance(sub, SCOPES):
                    nested.append(sub)
            return
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            declared.update(node.names)
        elif isinstance(node, (ast.Assign,)):
            for t in node.targets:
                _targets(t, out)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            _targets(node.target, out)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _targets(node.target, out)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            _targets(node.optional_vars, out)
        elif isinstance(node, ast.NamedExpr):
            _targets(node.target, out)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            out.append((node.name, node.lineno))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for al in node.names:
                if al.name != "*":
                    out.append(((al.asname or al.name).split(".")[0], node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in body:
        visit(stmt)
    return [(n, line) for n, line in out if n not in declared], nested


def shadowed(source: str, filename: str) -> list[str]:
    """Where the script imports with `*`, or binds, in an inner scope, a name an enclosing scope
    binds: one line each."""
    tree = ast.parse(source, filename)
    errors = [f"line {n.lineno}: `from {'.' * n.level}{n.module or ''} import *`: a script imports the names it reads, so a name it "
              "never binds is an error, never one a star import brought in (V38)"
              for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)]

    def check(scope, label, enclosing):
        names, nested = _bindings(scope)
        mine = {}
        for name, line in names:
            if name in EXEMPT or name in mine:
                continue
            first = enclosing.get(name)
            if first is not None:
                where = f" in {label}" if label else ""
                errors.append(f"line {line}: `{name}`{where} is bound already, {first}: a name is bound once in a script (V38)")
            mine[name] = f"at line {line}"
        # a class's names are not in scope in the functions it holds (Python's rule)
        inner = enclosing if isinstance(scope, ast.ClassDef) else {**enclosing, **mine}
        for n in nested:
            check(n, _label(n), inner)

    check(tree, None, {})
    return errors
