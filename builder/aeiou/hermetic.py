"""Hermetic generation: what `aeiou-build --hermetic` installs in the child process before
it runs the author's script (GRAMMAR_OPTIONS.md Option D, technique 6).

- PEP 578 audit hooks deny sockets, subprocesses, and file opens outside the interpreter, the
  installed packages, the schema, and the script's own directory. Writes are denied
  altogether: the child returns the AST on stdout and the parent writes the file.
- Audit hooks do not see clock reads, so the clocks (every `time` clock, `clock_gettime`
  included, `os.times`, `resource.getrusage`, and `datetime`'s now/today), `os.urandom`, `uuid`,
  and the unseeded `random` / `numpy.random` entry points are replaced with functions that raise.
- The pid is not denied (a format class names a probe file with it); a default derived from
  it differs between two children, so `--twice` refuses it.

The build-twice check (`--twice`) is what proves this worked; the hooks only make the failure
immediate and named.
"""
from __future__ import annotations

import os
import pathlib
import sys


class HermeticViolation(RuntimeError):
    pass


_DENIED_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork",
                  "os.forkpty", "os.spawn", "os.startfile", "os.putenv", "os.unsetenv",
                  "os.kill", "os.killpg", "os.truncate", "os.remove", "os.rename", "os.mkdir",
                  "os.rmdir", "os.link", "os.symlink", "os.chmod", "os.chown", "shutil.rmtree",
                  "shutil.move", "shutil.copyfile", "shutil.copymode", "shutil.copystat",
                  "shutil.chown", "shutil.make_archive", "shutil.unpack_archive", "tempfile.mkstemp",
                  "tempfile.mkdtemp", "webbrowser.open", "ctypes.dlopen", "ctypes.call_function",
                  "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname",
                  "socket.gethostbyaddr", "socket.gethostname", "socket.sendto", "socket.sendmsg",
                  "socket.getnameinfo", "socket.__new__")

_WRITE_MODES = set("wax+")
_ALLOWED_ENV = {"OPENBLAS_MAIN_FREE", "GOTOBLAS_MAIN_FREE"}
_PREIMPORT = ("numpy.random", "pyarrow", "pyarrow.parquet", "h5py", "crc32c")


def _deny(what):
    def f(*a, **k):
        raise HermeticViolation(f"{what} is not available under --hermetic: an abstract must "
                                f"not depend on time, entropy, the environment, or the network")
    f.__name__ = f"denied_{what.replace('.', '_')}"
    return f


def _under(path: pathlib.Path, roots) -> bool:
    return any(path == r or r in path.parents for r in roots)


def install(script: os.PathLike | str, extra_read_roots=()):
    """Install the hooks. Call once, in the child, before running the script."""
    hook = _audit_hook(script, extra_read_roots)
    # The format classes' libraries do things at import that an abstract may not do (numpy
    # seeds its global RandomState from /dev/urandom, h5py asks `uname` through `platform`,
    # pyarrow loads shared objects); none of it can reach an AST, and their module-level
    # draws are denied below, so they are imported before the hooks go in.
    for mod in _PREIMPORT:
        try:
            __import__(mod)
        except ImportError:
            pass
    sys.addaudithook(hook)
    _stub_entropy_and_clocks()


def _audit_hook(script, extra_read_roots=()):
    """The audit hook `install` adds, for a script at `script`."""
    script = pathlib.Path(script).resolve()
    roots = {pathlib.Path(p).resolve() for p in (sys.prefix, sys.base_prefix, sys.exec_prefix,
                                                 *[p for p in sys.path if p])}
    roots.update(pathlib.Path(p) for p in ("/usr/lib", "/usr/share/zoneinfo", "/proc/self"))
    # the interpreter's trees may link out of themselves (a package a cache holds, `/proc/self`), so a
    # path in one is judged as written, its `..` worked out; the author's own by the file it reaches
    own = roots | {script.parent} | {pathlib.Path(p).resolve() for p in extra_read_roots}

    def hook(event, args):
        if event in ("os.putenv", "os.unsetenv") and args:
            # numpy's import guards its BLAS with these two; they cannot reach an AST
            key = os.fsdecode(args[0]) if isinstance(args[0], bytes) else str(args[0])
            if key in _ALLOWED_ENV:
                return
        if event == "ctypes.dlopen" and args:
            # numpy, pyarrow, and h5py load their own shared objects (and the interpreter,
            # `PyDLL(None)`) at import; a library named without a path comes from the loader's
            # search path, one named with a path must be under the read roots
            name = args[0]
            if name is None:
                return
            name = os.fsdecode(name) if isinstance(name, bytes) else str(name)
            if "/" not in name or _under(pathlib.Path(name).resolve(), own):
                return
        if event.startswith("socket.") or event in _DENIED_EVENTS:
            raise HermeticViolation(f"{event} is denied under --hermetic")
        if event == "open":
            path, mode, flags = args
            if isinstance(path, int):
                return
            if isinstance(path, bytes):
                path = os.fsdecode(path)
            path = pathlib.Path(path)
            writing = (mode is not None and bool(set(mode) & _WRITE_MODES)) or \
                      (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writing:
                raise HermeticViolation(f"write to {path} is denied under --hermetic; the harness "
                                        f"writes the AST")
            written, path = pathlib.Path(os.path.abspath(path)), path.resolve()
            if not (_under(written, roots) or _under(path, own)):
                raise HermeticViolation(f"read of {path} is denied under --hermetic (not the "
                                        f"interpreter, its packages, or the script's directory)")
    return hook


def _stub_entropy_and_clocks():
    import datetime
    import random
    import resource
    import time
    import uuid

    try:
        import numpy.random as npr          # already imported by install(), before the hooks
    except ImportError:
        npr = None

    # every clock `time` reads: `clock_gettime(CLOCK_REALTIME)` is `time.time()` by another name
    for name in ("time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns",
                 "process_time", "process_time_ns", "thread_time", "thread_time_ns", "clock_gettime",
                 "clock_gettime_ns", "localtime", "gmtime", "ctime", "asctime", "strftime"):
        if hasattr(time, name):
            setattr(time, name, _deny(f"time.{name}"))
    os.times = _deny("os.times")                       # its `elapsed` is a clock
    resource.getrusage = _deny("resource.getrusage")   # CPU time
    os.urandom = _deny("os.urandom")
    os.getrandom = _deny("os.getrandom")
    random._urandom = _deny("os.urandom")              # `random`'s own name for it, which `secrets.randbits` calls
    uuid.uuid1 = _deny("uuid.uuid1")
    uuid.uuid4 = _deny("uuid.uuid4")

    class _Datetime(datetime.datetime):
        now = classmethod(_deny("datetime.now"))
        utcnow = classmethod(_deny("datetime.utcnow"))
        today = classmethod(_deny("datetime.today"))

    class _Date(datetime.date):
        today = classmethod(_deny("date.today"))

    datetime.datetime = _Datetime
    datetime.date = _Date

    for name in ("random", "randint", "randrange", "choice", "choices", "shuffle", "sample", "uniform",
                 "gauss", "getrandbits", "seed", "betavariate", "expovariate", "gammavariate",
                 "lognormvariate", "normalvariate", "paretovariate", "triangular", "vonmisesvariate",
                 "weibullvariate", "randbytes", "binomialvariate", "getstate"):
        if hasattr(random, name):
            setattr(random, name, _deny(f"random.{name} (module-level, unseeded)"))
    # `secrets` (imported by numpy.random) constructs a SystemRandom at import: let it exist,
    # deny every draw
    random.SystemRandom.__init__ = lambda self, x=None: None
    for name in ("random", "getrandbits", "randbytes"):
        setattr(random.SystemRandom, name, _deny(f"random.SystemRandom.{name}"))
    orig_init = random.Random.__init__

    def seeded_init(self, x=None):
        if x is None:
            raise HermeticViolation("random.Random() without a seed is not available under --hermetic")
        orig_init(self, x)
    random.Random.__init__ = seeded_init

    if npr is None:
        return
    # every function of the module is a method of its one RandomState, seeded from entropy, or an
    # alias of one (`ranf`, `sample`): found by that, not from a list, which had left
    # `exponential` and most others open (RC2)
    for mod in (npr, npr.mtrand):
        for name in dir(mod):
            if name in ("ranf", "sample") or not name.startswith("_") and callable(getattr(npr.RandomState, name, None)):
                setattr(mod, name, _deny(f"numpy.random.{name} (module-level, unseeded)"))
    unseeded_state = npr.RandomState

    class RandomState(unseeded_state):
        """Of a seed alone. The base makes its generator unseeded and then seeds it, which the
        denial below refuses, so it is given one to seed: the same state."""
        def __init__(self, seed=None):
            if seed is None:
                raise HermeticViolation("numpy.random.RandomState() without a seed is not available under --hermetic")
            made = hasattr(seed, "capsule")            # a bit generator, seeded where it was made
            super().__init__(seed if made else npr.MT19937(0))
            if not made:
                self.seed(seed)
    npr.RandomState = npr.mtrand.RandomState = RandomState
    # where every generator made without a seed (`PCG64()`, `SeedSequence()`) gets one
    npr.bit_generator.randbits = _deny("numpy.random's seed from entropy (a generator made without a seed)")
    orig_rng = npr.default_rng

    def default_rng(seed=None, *a, **k):
        if seed is None:
            raise HermeticViolation("numpy.random.default_rng() without a seed is not available under --hermetic")
        return orig_rng(seed, *a, **k)
    npr.default_rng = default_rng
