"""`aeiou-build`: run an authoring script and write its workloads as AST JSON.

Default: run each script in this process and write `<name>.ast.json` per Workload into DIR
(default: the script's directory) with a provenance block.

--hermetic   Run each script in a fresh, isolated child (`python -s -B`, scrubbed environment,
             audit hooks, stubbed clocks and entropy; see hermetic.py). The child returns the
             AST on stdout; this process validates it again and writes the file.
--twice      Build in two children with different PYTHONHASHSEED values and refuse to write
             unless the canonical hashes agree; records built_twice_identical in provenance.
--check      Do not write; compare the canonical hash with the existing file's and exit 1 on a
             difference (CI drift check).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import runpy
import subprocess
import sys
import traceback

from . import __version__, checkout, usage
from .nodes import BuildError


def _run_script(script: pathlib.Path) -> list:
    from .builder import Workload
    from . import scope
    # V38's rule for the script's own names (brief item 86), read before it runs, and for its
    # class's shared modules (A5, G16), which it may import
    lib = class_lib(script)
    sources = [script, *(sorted(lib.glob("*.py")) if lib else [])]
    bad = [e if src == script else f"{src.name}: {e}"
           for src in sources for e in scope.shadowed(src.read_text(encoding="utf-8"), str(src))]
    if bad:
        raise BuildError("its names:\n  " + "\n  ".join(bad))
    before = len(Workload._registry)
    try:
        with _importing_from(lib):
            runpy.run_path(str(script), run_name="__abstract__")
    except SystemExit as e:   # never the tool's own: the scripts after this one are still to build
        code = "" if e.code is None else f": {e.code}"
        raise BuildError(_at_line(e, script) + f"the script exited (sys.exit{code}), so nothing it made is written") from None
    except BuildError as e:
        raise BuildError(_at_line(e, script) + str(e)) from e
    except Exception as e:
        at = _authors_line(e, script)
        raise BuildError(f"{type(e).__name__}{f' at {at}' if at else ''}: {e}") from e
    made = Workload._registry[before:]
    if not made:
        raise BuildError(f"{script}: no Workload was constructed")
    seen = set()
    for wl in made:   # an AST is named for its file: two of one name would write one file, one lost
        if wl.name in seen:
            raise BuildError(f"two Workloads named {wl.name!r}; each writes "
                             f"{wl.name}.ast.json, so every Workload a script constructs needs its own name")
        seen.add(wl.name)
    return made


def _authors_line(e: BaseException, script: pathlib.Path) -> str:
    """The author's line `e` came from: `line N` of the script, `line N of MODULE, called from line M`
    in its class's shared modules, or nothing when it passed through neither."""
    lib = class_lib(script)
    own, last = 0, ""
    for frame, n in traceback.walk_tb(e.__traceback__):
        f = pathlib.Path(frame.f_code.co_filename)
        if f == script:
            own, last = n, f"line {n}"
        elif lib and lib in f.parents:
            last = f"line {n} of {f.name}, called from line {own}"
    return last


def _at_line(e: BaseException, script: pathlib.Path) -> str:
    at = _authors_line(e, script)
    return f"{at}: " if at else ""


@contextlib.contextmanager
def _importing_from(lib):
    """`lib` (None: nothing) at the front of the import path for one script, and the modules it brought
    in from there forgotten after it: the next script's class may have one of the same name."""
    path = list(sys.path)
    if lib:
        sys.path.insert(0, str(lib))
    try:
        yield
    finally:
        sys.path[:] = path
        for name, m in list(sys.modules.items()):
            of = [getattr(m, "__file__", None) or "", *(getattr(m, "__path__", None) or [])]
            if lib and any(p and lib in pathlib.Path(str(p)).parents for p in of):
                del sys.modules[name]


def class_lib(script) -> pathlib.Path | None:
    """A class's shared module (brief item 88's A5, G16, decided 2026-12-14): `lib/` beside the
    mechanisms of a class, `CLASS/lib/` for a script at `CLASS/MECHANISM/SCRIPT.py`, on the
    script's import path and readable under --hermetic; None when there is none."""
    lib = pathlib.Path(script).resolve().parent.parent / "lib"
    return lib if lib.is_dir() else None


def _child_main(argv=None):
    """Entry point of the isolated child: build, validate, print JSON, or with status 1 why not, as
    `{"error": REASON}`; standard error is the script's own."""
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--hermetic", action="store_true")
    ap.add_argument("--schema-dir")
    a = ap.parse_args(argv)
    script = pathlib.Path(a.script).resolve()
    if a.schema_dir:
        os.environ["AEIOU_SCHEMA_DIR"] = a.schema_dir
    if a.hermetic:
        from . import hermetic
        roots = [a.schema_dir] if a.schema_dir else []
        lib = class_lib(script)
        hermetic.install(script, extra_read_roots=roots + ([lib] if lib else []))
    # the abstracts alone go to the parent: whatever the script prints is standard error's
    to_parent = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    out = {}
    try:
        try:
            made = _run_script(script)
            for wl in made:
                out[wl.name] = wl.build()
        finally:
            sys.stdout.flush()
    except Exception as e:
        to_parent.write(json.dumps({"error": str(e) if isinstance(e, BuildError) else f"{type(e).__name__}: {e}"}))
        to_parent.close()
        sys.exit(1)
    to_parent.write(json.dumps(out, allow_nan=False))   # insertion order kept for the on-disk rendering
    to_parent.close()


def _spawn_child(script: pathlib.Path, hermetic: bool, hashseed: int) -> dict:
    from .validate import schema_dir
    pkg_root = str(pathlib.Path(__file__).resolve().parent.parent)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": str(hashseed),
           "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
    boot = (f"import sys; sys.path.insert(0, {pkg_root!r}); "
            f"from aeiou.cli import _child_main; _child_main()")
    cmd = [sys.executable, "-s", "-B", "-c", boot, str(script), "--schema-dir", str(schema_dir())]
    if hermetic:
        cmd.append("--hermetic")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(script.parent))
    if r.returncode and r.stdout.startswith('{"error"'):
        sys.stderr.write(r.stderr)   # what the script printed, which may say why
        again = "" if hashseed == 1 else f" (in the second of two builds, PYTHONHASHSEED={hashseed})"
        raise BuildError(json.loads(r.stdout)["error"] + again)
    if r.returncode:
        tail = r.stderr.strip().splitlines()[-12:]
        raise BuildError(f"child build failed (PYTHONHASHSEED={hashseed}):\n  "
                         + "\n  ".join(tail))
    if not r.stdout:
        raise BuildError("the script ended the process it is built in, and nothing it made is written")
    from .emit import loads
    return loads(r.stdout)


def parser() -> usage.Parser:
    ap = usage.Parser(prog="aeiou-build", description="Run a builder script and write the abstracts it authors (`<name>.ast.json`, one per Workload) next to it or under -o",
                      usage="aeiou-build [OPTIONS] <SCRIPTS>...")
    ap.add_argument("scripts", nargs="*", type=pathlib.Path, metavar="SCRIPTS", help="Builder scripts (`.py`), each constructing one or more Workloads")
    ap.add_argument("-o", "--out", type=pathlib.Path, metavar="DIR", help="Output directory (default: the script's)")
    ap.add_argument("--hermetic", action="store_true", help="Build each script in a fresh, isolated child (scrubbed environment, audit hooks, stubbed clocks and entropy)")
    ap.add_argument("--twice", action="store_true", help="Build in two children with different PYTHONHASHSEED values and refuse to write unless the canonical hashes agree")
    ap.add_argument("--check", action="store_true", help="Do not write; compare the canonical hash with the existing file's and exit 1 on a difference")
    ap.add_argument("--no-provenance", action="store_true", help="Write the abstract without its provenance block")
    ap.version(f"aeiou-build {__version__}")
    return ap


@usage.tool
def main(argv=None) -> int:
    ap = parser()
    checkout.warn(ap.prog)
    try:
        a = ap.parse_args(argv)
        missing = usage.Missing(ap)
        missing.want(a.scripts, "<SCRIPTS>...", "builder scripts (`.py`), each constructing one or more Workloads")
        missing.check()
    except usage.UsageError as e:
        return usage.fail(e, ap)

    from . import emit
    status = 0
    written = {}   # output path -> the script that authors it: two scripts of one name would overwrite each other
    for script in a.scripts:
        script = script.resolve()
        if script.suffix == ".json":
            print(f"FAIL {script.name}: an abstract, not a builder script; aeiou-build takes the `.py` that authors it (`aeiou check` validates an abstract)", file=sys.stderr)
            status = 1
            continue
        if not script.is_file():   # said here: the error runpy raises would blame a frame of its own
            print(f"FAIL {script.name}: {'not a file' if script.exists() else 'no such file'} ({script}); "
                  "aeiou-build takes builder scripts (`.py`)", file=sys.stderr)
            status = 1
            continue
        try:
            asts = _build_one(script, a, emit)
        except BuildError as e:
            print(f"FAIL {script.name}: {e}", file=sys.stderr)
            status = 1
            continue
        except Exception as e:  # not in the script's own code (`_run_script`): a script that does not parse
            print(f"FAIL {script.name}: {type(e).__name__}: {e}", file=sys.stderr)
            status = 1
            continue
        out_dir = a.out or script.parent
        clash = [(n, written[p]) for n in asts
                 if written.get(p := (out_dir / f"{n}.ast.json").resolve(), script) != script]
        if clash:
            for name, other in clash:
                print(f"FAIL {script.name}: Workload {name!r} is also authored by {other}; both would "
                      f"write {out_dir / f'{name}.ast.json'}, and an abstract's name is its file's", file=sys.stderr)
            status = 1
            continue
        try:   # their names are known once the script ran, so not before it
            lib = class_lib(script)
            usage.apart([(f"Workload {n!r}:", out_dir / f"{n}.ast.json") for n in asts],
                        [("the script", s) for s in a.scripts] + [("its class's module", m) for m in (sorted(lib.glob("*.py")) if lib else [])])
        except usage.UsageError as e:
            print(f"FAIL {script.name}: {e}", file=sys.stderr)
            status = 1
            continue
        for name in asts:
            written[(out_dir / f"{name}.ast.json").resolve()] = script
        for name, (ast, prov) in asts.items():
            path = out_dir / f"{name}.ast.json"
            digest = emit.sha256(ast)
            if a.check:
                if not path.exists():
                    print(f"MISSING {path}")
                    status = 1
                    continue
                try:
                    old = emit.sha256(emit.load(path))
                except usage.UsageError as e:   # the committed file is broken: that script's failure, not the tool's
                    print(f"FAIL {script.name}: {e}", file=sys.stderr)
                    status = 1
                    continue
                if old != digest:
                    print(f"DRIFT {path.name}: committed {old[:16]}… rebuilt {digest[:16]}…")
                    status = 1
                else:
                    print(f"ok   {path.name}  sha256={digest[:16]}…")
                continue
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(emit.render(ast, prov), encoding="utf-8")
            except OSError as e:
                print(f"FAIL {script.name}: {path}: {e.strerror}", file=sys.stderr)
                status = 1
                continue
            from .validate import op_counts
            ops = " ".join(f"{k}={v}" for k, v in op_counts(ast).items())
            print(f"wrote {path}  sha256={digest[:16]}…  ops: {ops}")
        if not a.check:
            status = max(status, _relock([p for n in asts if (p := out_dir / f"{n}.ast.json").is_file()]))
    return status


def _rules_of(f):
    """The rules file a lock says it was made with (`aeiou-params lock --rules`), or None."""
    try:
        rules = json.loads(f.read_text(encoding="utf-8"))["provenance"]["rules"]
        return rules["path"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _relock(paths) -> int:
    """The last step of a build (DESIGN_REVIEW.md §3.78 point 17): every committed case of an
    abstract just written that has a lock is locked again, since the abstract's hash, which every
    lock built on it pins, has changed. A case without a lock is its author's to lock."""
    from . import lock
    status = 0
    cases = sorted({c for p in paths for c in lock.cases_of(p)})
    for case in cases:
        f = case / lock.LOCK_FILE
        rules = _rules_of(f)
        if rules is not None and lock.pins_what_is_there(f, lock.workloads_of(case)):
            continue
        if rules is not None:                       # made again without them it would hold none of its freeze and constraints
            print(f"FAIL {f}: the abstract was written, the lock of its case is not: it was made with the rules {rules}; "
                  f"make it again with aeiou-params lock {case} --rules FILE", file=sys.stderr)
            status = 1
            continue
        try:
            workloads = lock.workloads_of(case)
            text = lock.render(lock.make_lock(case, workloads=workloads))
        except BuildError as e:
            print(f"FAIL {case / lock.LOCK_FILE}: the abstract was written, the lock of its case is not: {e}", file=sys.stderr)
            status = 1
            continue
        try:
            if f.read_bytes() == text.encode("utf-8"):
                continue
            f.write_text(text, encoding="utf-8")
        except OSError as e:
            print(f"FAIL {f}: the abstract was written, the lock of its case is not: {e.strerror}", file=sys.stderr)
            status = 1
            continue
        print(f"relocked {f}")
    return status


def _build_one(script, a, emit) -> dict:
    """name -> (ast, provenance)."""
    pre = {"script_sha256": emit.file_sha256(script), "git": emit.git_describe(script)}
    lp = emit.find_lock(script.parent)
    pre["lock"] = {"file": lp.name, "sha256": emit.file_sha256(lp)} if lp else None
    emit.PRECOMPUTED[str(script)] = pre
    built_twice = None
    if a.hermetic or a.twice:
        first = _spawn_child(script, a.hermetic, 1)
        if a.twice:
            second = _spawn_child(script, a.hermetic, 4242)
            if set(first) != set(second):          # each build's own names: the loop below reads the first's (RC2)
                raise BuildError(f"{script}: not reproducible: one of two builds (two processes, PYTHONHASHSEED 1 and "
                                 f"4242) made the workloads {sorted(first)}, the other {sorted(second)}: something in "
                                 f"the script chooses them that differs between runs")
            for name, ast in first.items():
                h1, h2 = emit.sha256(ast), emit.sha256(second[name])
                if h1 != h2:
                    raise BuildError(f"{name}: not reproducible: {h1[:16]}… vs {h2[:16]}… from two "
                                     f"builds (two processes, PYTHONHASHSEED 1 and 4242): something in "
                                     f"the script differs between runs: the pid, a clock or entropy read "
                                     f"(--hermetic refuses most), set iteration order, id()-based "
                                     f"ordering, or an unseeded draw")
            built_twice = True
        from .validate import validate
        asts = {}
        for name, ast in first.items():
            validate(ast, name)
            asts[name] = ast
    else:
        asts = {wl.name: wl.build() for wl in _run_script(script)}
    return {name: (ast, None if a.no_provenance else emit.provenance(script, ast, built_twice=built_twice))
            for name, ast in asts.items()}


if __name__ == "__main__":
    sys.exit(main())
