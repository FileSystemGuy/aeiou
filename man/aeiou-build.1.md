# aeiou-build(1)

## NAME

aeiou-build - run builder scripts and write the abstracts they author

## SYNOPSIS

```
aeiou-build [-o DIR] [--hermetic] [--twice] [--check] [--no-provenance] SCRIPTS...
aeiou-build --help | --version
```

## DESCRIPTION

**aeiou-build** runs each Python *builder script* once and writes the abstract it constructs
as `<name>.ast.json`, one file per `Workload` the script creates, next to the script or under
`-o`. A builder script imports the `aeiou` package and declares a workload: parameters,
datasets, namespaces, actors, and a body of operations on cursors. The calls that look like
I/O are declarations; Python runs at build time and generates *structure*, the runner
(**aeiou**(1)) runs the result and generates *iterations*. Nothing a script does runs on a
client node.

Each emitted document is validated against the published schema and the semantic rules of
**aeiou-abstract**(7) before it is written, and carries a `provenance` block: the script's
file name and SHA-256, the git revision (`-dirty` when the script has uncommitted changes), the
builder and Python versions, the lock file's hash when one is present, whether the build
was done twice identically, and the document's canonical hash. The canonical hash, the
identity of the abstract, is the SHA-256 of the JSON with keys sorted, no whitespace, and the
`provenance` block removed; it is what an author publishes.

After a script's abstracts are written, the build re-locks every committed use case of each
of them that has a lock (`cases/<case>/case.lock.json`, **aeiou-params**(1) `lock`): the
abstract's hash, which the lock pins, has changed. It prints `relocked <file>` for a lock
that changed, and fails, after writing the abstract, when a case no longer resolves against
it. A case with no lock is left to its author, and so is a lock made with
`aeiou-params lock --rules`, which the build names and exits 1 for; `--check` writes nothing and re-locks nothing.

The builder enforces one discipline: a symbolic value has no truth value, cannot be
iterated, and cannot be converted to an int. `for j in P.batch`, `if step % 500 == 0`, and
`range(P.steps)` raise a `TypeError` naming `cursor.loop` or `cursor.when`. A lint refuses
three or more identical statements in a row (a hand-unrolled iteration);
`Workload(..., lint=False)` allows it. `/` on nodes is refused: say `//` or `ceil_div`.

A name is bound once (contract 0.33, rule V38 of **aeiou-abstract**(7)): a second binding of
a name anywhere in the abstract is refused where it is made, naming the line of the first,
and the names the builder makes itself (an integer repeat's `rep`, a key range's `j`) take the
first number free. Before it runs a script, the build reads it and refuses one in which a
function, lambda, or class body binds a name an enclosing scope binds, comprehension
variables and `_` exempt, and one with a star import (`from aeiou import *`): a script
imports the names it reads, so one it never binds is an error, never one of `aeiou`'s (`s`
and `ns` are units).

## OPTIONS

- *SCRIPTS...*

  Builder scripts (`.py`), each constructing one or more `Workload`s.
- **-o**, **--out** *DIR*

  Output directory. Default: the script's own directory.
- **--hermetic**

  Build each script in a fresh, isolated child: `python -s -B` with a scrubbed environment
  (`PATH`, `PYTHONHASHSEED`, and `LANG` and `LC_ALL` set to `C.UTF-8`, only) and audit hooks that deny sockets, subprocesses,
  every write, and reads, listings, and looks (`stat`) outside the interpreter, its packages,
  the schema, and the script's directory. The host's CPUs, memory, load, and name, clocks, entropy, and the unseeded `random` and `numpy.random` entry points
  raise `HermeticViolation`. The child returns the document on stdout; the parent validates
  it again and writes it.
- **--twice**

  Build in two children with different `PYTHONHASHSEED` values and refuse to write unless the
  canonical hashes agree. This catches set-iteration order, `id()`-based ordering, and the pid
  without anticipating them.
- **--check**

  Do not write. Rebuild, compare the canonical hash with the existing file's, print `ok`,
  `DRIFT` (both hashes' prefixes), or `MISSING` (no committed file) per workload on standard
  output, and exit 1 on any but `ok`. CI runs it on every push so the
  committed abstracts cannot drift from their scripts.
- **--no-provenance**

  Write the abstract without its `provenance` block.
- **-h**, **--help**

  Print the help.
- **-V**, **--version**

  Print the version.

## ENVIRONMENT

- **AEIOU_SCHEMA_DIR**

  The directory holding `abstract-ast.schema.json`, `params.schema.json`, and `check.py`, in
  place of the one the package finds: the repository's, or in a release's wheel its own.

## FILES

- `<name>.ast.json`

  The written abstract, pretty-printed with two-space indentation in the builder's key
  order; **aeiou-abstract**(7).
- `cases/<case>/case.lock.json`

  A use case's lock, remade when the abstract it pins is rebuilt.
- `schema/abstract-ast.schema.json`, `schema/check.py`

  The schema and the reference validator the builder loads; it keeps no second copy of the
  rules.

## EXIT STATUS

- **0**

  Every script built and every file was written, or, with `--check`, every hash matched.
- **1**

  A script failed to build, a hermetic violation, two builds whose hashes differ under
  `--twice`, two scripts authoring a `Workload` of one name, an abstract (`.ast.json`) given
  as a script, a committed case of a rebuilt abstract whose lock no longer resolves, or, under `--check`, a hash that differs from the committed file or no
  committed file. Each failure to build is one line on standard error,
  `FAIL <script>: <reason>`, and the other scripts are still built: the reason is the builder's error after the script's line it came from (`line 12:`, or `line 3 of MODULE, called from line 12:` in a class's shared module), the validator's rule and JSON pointer, or, for
  an exception the script raised, its type, the script's line it came from, and its
  message (no traceback); a script that exits (`sys.exit`, whatever its status) has failed too, and a script that does not exist is `no such file`.
- **2**

  A usage error, in the frame every tool of the suite shares.

## EXAMPLES

Build every committed abstract hermetically, twice, each beside its script:

```
cd builder
aeiou-build --hermetic --twice $(find ../workloads -name '*.py' -not -path '*/kit/*' -not -path '*/lib/*')
```

The drift check CI runs:

```
aeiou-build --hermetic --twice --check $(find ../workloads -name '*.py' -not -path '*/kit/*' -not -path '*/lib/*')
```

A minimal script:

```python
from aeiou import KiB, Workload, lognormal

w = Workload("tiny", doc="one file per step")
P = w.P
w.param("steps", 100)
data = w.dataset("data", pattern="data/{id:06}.bin", layout="whole", access="map",
                 count=10_000, size=lognormal(median=110 * KiB, sigma=0.45), seed=0x5eed)
with w.actor("gpu") as gpu:
    with gpu.loop("step", P.steps):
        f = gpu.let("f", data.consume())
        gpu.open(f, "RDONLY|CLOEXEC")
        gpu.read(f, 128 * KiB, repeat="until_eof")
        gpu.close(f)

if __name__ == "__main__":
    w.write()
```

## SEE ALSO

**aeiou**(1), **aeiou-params**(1), **aeiou-datagen**(1), **aeiou-trace**(1),
**aeiou-abstract**(7).

The documents named here and above by a path are in the repository, <https://github.com/FileSystemGuy/aeiou>, and not
in the release tarball. The reference: `builder/REFERENCE.md` (writing an abstract, §1; the discipline, §2; what
fails where, §3; reproducible builds, §4). The committed scripts: `workloads/**/*.py`, outside the `kit/` directories.
