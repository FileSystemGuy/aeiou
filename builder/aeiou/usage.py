"""Usage errors: the command line is wrong, and nothing has run (`runner/REFERENCE.md` §15,
`DESIGN_REVIEW.md` §3.61; the definition is `runner/aeiou/src/usage.rs`, this is its mirror
for the Python tools). Every tool of the suite prints them in one frame, so a new user meets
the same message whichever tool spoke:

    aeiou-datagen: the following required arguments were not provided:
      <ABSTRACT_PATH>  the abstract (`.ast.json`, written by aeiou-build from a builder script)
      --root <DIR>     directory the abstract's paths are relative to
                       (also $AEIOU_ROOT, or `root` in the [datagen] table of the config file)

    Usage: aeiou-datagen [OPTIONS] --root <DIR> <ABSTRACT_PATH>

    For more information, try 'aeiou-datagen --help'.

The first line names the command as typed, then the message; the usage line; the pointer to
the help. The exit status is 2 (the parsers' own convention), a failure during the work is 1.
A missing requirement is never reported alone: the command collects every argument it still
lacks, from any layer, and lists them together (`Missing`), so the next attempt is the last
one. `Parser` is argparse in the runner's clothes: the same section titles, `<METAVAR>`
spelling, usage prefix, and help wording as the Rust binary, and its own errors raised as
`UsageError` so the frame is the same whether argparse or the tool found the mistake.
"""
from __future__ import annotations

import argparse
import functools
import io
import math
import os
import shutil
import stat
import sys
import textwrap

from .nodes import BuildError

MISSING = "the following required arguments were not provided:"
# the abstract every tool but aeiou-build takes, and --root, as `Missing` lists them (the
# same words as usage.rs, so `aeiou datagen` and `aeiou-datagen` print the same list)
ABSTRACT = ("<ABSTRACT_PATH>", "the abstract (`.ast.json`, written by aeiou-build from a builder script)")
WHAT_AN_ABSTRACT = "an abstract is the `.ast.json` file aeiou-build writes from a builder script"


def root(sub: str) -> tuple[str, str, str]:
    return ("--root <DIR>", "directory the abstract's paths are relative to", f"also $AEIOU_ROOT, or `root` in the [{sub}] table of the config file")


class UsageError(BuildError):
    """The command line is wrong. `parser` is the one whose usage the frame shows, when the
    error knows it (argparse's own, a `Missing` list); else the caller's default."""

    def __init__(self, message: str, parser: Parser | None = None):
        super().__init__(message)
        self.parser = parser


def render(prog: str, message: str, usage: str) -> str:
    """The frame: `prog` the command as typed, `usage` its usage text beginning `Usage: `."""
    return f"{prog}: {message}\n\n{usage.rstrip()}\n\nFor more information, try '{prog} --help'.\n"


def fail(e: UsageError, default: Parser) -> int:
    """Print a usage error in the frame to stderr; the exit status to return."""
    p = e.parser or default
    sys.stderr.write(render(p.prog, str(e), p.format_usage()))
    return 2


def _at(path):
    """What two names of a file are compared by (`saved.rs` `at`): a regular file's device and
    inode, so a link of either kind is the file it leads to; one still to be made, its directory's
    and its name there; None for a device, a pipe, or a directory, which no write replaces."""
    path = os.fspath(path)
    for _ in range(40):
        try:
            m = os.stat(path)
            return (m.st_dev, m.st_ino) if stat.S_ISREG(m.st_mode) else None
        except OSError:
            pass
        folder = os.path.dirname(path) or "."
        try:   # a link to a file not made yet: the write makes the one it leads to
            path = os.path.join(folder, os.readlink(path))
        except OSError:
            try:
                m = os.stat(folder)
            except OSError:
                return None
            return (m.st_dev, m.st_ino, os.path.basename(path))
    return None


def apart(outputs: list, inputs: list) -> None:
    """A usage error where a file a command is to write (`outputs`, `(option, path)`) is one it
    reads (`inputs`, `(what, path)`) or another it writes; asked before any is written
    (`saved.rs` `apart`, the runner's; RC5 review: `aeiou-params safetensors ... -o SHARD` left a
    parameter file where a model's shard had been)."""
    seen = []
    for flag, out in outputs:
        at = _at(out)
        for what, p in inputs:
            if at is not None and at == _at(p):
                raise UsageError(f"{flag} {out}: the same file as {what} {p}, which this command reads and would replace; name another file")
        for other, p in seen:
            if at is not None and at == _at(p):
                raise UsageError(f"{flag} {out}: the same file as {other} {p}, and one would replace the other; name another file")
        seen.append((flag, out))


def console() -> None:
    """Make the console tolerate a locale that cannot spell the tools' messages (`…`, `×`
    under `LC_ALL=C` without UTF-8 mode): a character the terminal's encoding lacks is
    printed as its escape instead of failing the tool after its work is done. Files are
    written in UTF-8 whatever the locale; this is the terminal only. And a reader that goes
    away is no failure: standard output and error, when they are the process's own, drop
    what a closed pipe refuses (`_Gone`), so the work goes on to its end and `tool` exits 141."""
    # a stream the shell closed (`>&-`) is None: what is printed there goes nowhere (RC5 review)
    sys.stdout, sys.stderr = (s if s is not None else open(os.devnull, "w", encoding="utf-8") for s in (sys.stdout, sys.stderr))
    sys.stdout, sys.stderr = _guarded(sys.stdout, sys.__stdout__), _guarded(sys.stderr, sys.__stderr__)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):  # replaced by a non-TextIOWrapper, or closed
            pass


EXIT_PIPE = 141   # 128 + SIGPIPE, the runner's (`main.rs`), what the shell shows for a tool that signal stopped


class _Gone(io.RawIOBase):
    """A standard stream's file descriptor that, once its pipe refuses a write (EPIPE: the
    reader went away, `aeiou-params check ... | head -1`), drops that write and every later
    one and says nothing (runner/REFERENCE.md §15, "A reader that goes away"). Any other refusal
    (a full disk) ends the output too and is kept in `error`, for `tool` to say."""

    def __init__(self, fd: int):
        super().__init__()
        self.fd = fd
        self.gone = False
        self.error: OSError | None = None

    def writable(self) -> bool:
        return True

    def fileno(self) -> int:
        return self.fd

    def isatty(self) -> bool:
        return os.isatty(self.fd)

    def write(self, b) -> int:
        n = len(b)
        if not self.gone and self.error is None:
            try:
                return os.write(self.fd, b)
            except BrokenPipeError:
                self.gone = True
            except OSError as e:
                self.error = e
        return n


def _guarded(stream, own):
    """`stream` rebuilt over a `_Gone` of its descriptor, when it is the process's own
    (`sys.__stdout__`; a test's capture, and a stream already guarded, are left alone)."""
    if stream is None or stream is not own:
        return stream
    try:
        fd = stream.fileno()
        stream.flush()
    except (AttributeError, OSError, ValueError):
        return stream
    return io.TextIOWrapper(_Buffered(_Gone(fd)), encoding=stream.encoding, errors=stream.errors,
                            line_buffering=stream.line_buffering, write_through=getattr(stream, "write_through", False))


class _Buffered(io.BufferedWriter):
    """The buffer over a `_Gone`, told apart from any other so a stream is guarded once."""


def _ended(prog: str, status):
    """`status`, but of a success whose output was not all written: 141 where the reader went away,
    1 and the reason where the stream refused it otherwise. Everything buffered is written first."""
    gone, error = False, None
    for stream in (sys.stdout, sys.stderr):
        buffer = getattr(stream, "buffer", None)
        if isinstance(buffer, _Buffered):
            try:
                stream.flush()
            except (OSError, ValueError):
                pass
            gone, error = gone or buffer.raw.gone, error or buffer.raw.error
    if status not in (None, 0):
        return status
    if error is not None:
        return failed(prog, f"{error.strerror} (os error {error.errno})")
    return EXIT_PIPE if gone else status


def tool(main):
    """A tool's `main`: the console made ready (`console`), and the exit status 141 when the work
    succeeded but a reader went away before the output was all written, as the runner's. A
    failure's status and message stand; nothing is printed about the pipe. Output refused for
    another reason, a full disk, is a failure of the work (RC5 review: a traceback, exit 120)."""
    name = os.path.splitext(os.path.basename(main.__code__.co_filename))[0]
    prog = "aeiou-" + {"cli": "build"}.get(name, name)

    @functools.wraps(main)
    def run(argv=None) -> int:
        console()
        try:
            status = main(argv)
        except SystemExit as e:   # argparse's --help and --version
            status = _ended(prog, e.code)
            if status in (None, 0) or e.code not in (None, 0):
                raise
            return status
        return _ended(prog, status)
    return run


def failed(prog: str, e: BaseException | str) -> int:
    """Print a failure during the work (`prog: message`) to stderr; the exit status to return."""
    print(f"{prog}: {e}", file=sys.stderr)
    return 1


def non_negative(text: str) -> float:
    """An argument type: a finite number at least 0. A `nan` would pass every comparison and an
    `inf` or a negative bound none, so they are refused in the parser's wording (`argument
    --max-distance: invalid non-negative number value: 'nan'`)."""
    x = float(text)
    if not math.isfinite(x) or x < 0:
        raise ValueError(text)
    return x


non_negative.__name__ = "non-negative number"


class Formatter(argparse.RawDescriptionHelpFormatter):
    """At most 120 columns (clap's `max_term_width`), the description kept as written, an
    option's names before its one value (`-o, --out <FILE>`, as clap prints them)."""

    def __init__(self, prog, indent_increment=2, max_help_position=30, width=None):
        if width is None:
            width = min(120, shutil.get_terminal_size().columns - 2)
        super().__init__(prog, indent_increment, max_help_position, width)

    def _split_lines(self, text, width):
        """A help text wrapped at spaces only, as clap wraps it: a word longer than the column
        (a command line, `trace=%file,...`) runs past it whole, and `dry-run` stays one word."""
        text = self._whitespace_matcher.sub(" ", text).strip()
        return textwrap.wrap(text, width, break_long_words=False, break_on_hyphens=False)

    def _format_action_invocation(self, action):
        if not action.option_strings or action.nargs == 0:
            return super()._format_action_invocation(action)
        return ", ".join(action.option_strings) + " " + self._format_args(action, self._get_default_metavar_for_optional(action))


class Parser(argparse.ArgumentParser):
    """argparse with the runner's look: `Usage:`, `Arguments:` and `Options:`, `<METAVAR>`,
    `-h, --help  Print help`, the description above the usage, and every error raised as a
    `UsageError` (nothing exits from inside the parser but `--help` and `--version`).
    Subcommands made with `add_subparsers` are `Parser`s too, named `prog sub`."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("formatter_class", Formatter)
        kwargs["add_help"] = False
        super().__init__(*args, **kwargs)
        self._positionals.title = "Arguments"
        self._optionals.title = "Options"
        self._version_text: str | None = None
        self._tail_added = False

    def add_argument(self, *names, **kwargs):
        action = kwargs.get("action", "store")
        if action in ("store", "append", "extend") and kwargs.get("nargs") != 0:
            metavar = kwargs.get("metavar")
            if metavar is None:
                dest = kwargs.get("dest") or (names[0] if not names[0].startswith("-") else names[-1].lstrip("-").replace("-", "_"))
                metavar = dest.upper()
            if not metavar.startswith("<"):
                metavar = f"<{metavar}>"
            kwargs["metavar"] = metavar
        return super().add_argument(*names, **kwargs)

    def add_subparsers(self, **kwargs):
        """Subcommands named `prog sub`, listed under `<COMMAND>`; a subcommand's one-line
        `help` is also its `--help`'s description (as clap's `about` is both)."""
        kwargs.setdefault("prog", self.prog)
        kwargs.setdefault("metavar", "<COMMAND>")
        action = super().add_subparsers(**kwargs)
        add_parser = action.add_parser

        def add_parser_described(name, **kw):
            if "help" in kw:
                kw.setdefault("description", kw["help"].replace("%%", "%"))
            return add_parser(name, **kw)

        action.add_parser = add_parser_described
        return action

    def version(self, version: str) -> None:
        """`-V, --version` prints this, as clap's does; shown after `--help`, last."""
        self._version_text = version

    def _tail(self) -> None:
        """`-h, --help` and `-V, --version` as the last rows of the options, as clap shows them."""
        if not self._tail_added:
            self._tail_added = True
            super().add_argument("-h", "--help", action="help", help="Print help")
            if self._version_text is not None:
                super().add_argument("-V", "--version", action="version", version=self._version_text, help="Print version")

    def parse_known_args(self, args=None, namespace=None):
        self._tail()
        for action in self._subparsers._group_actions if self._subparsers else ():
            for sub in getattr(action, "choices", {}).values():
                if isinstance(sub, Parser):
                    sub._tail()
        return super().parse_known_args(args, namespace)

    def error(self, message):
        raise UsageError(message, self)

    def format_usage(self):
        self._tail()
        f = self._get_formatter()
        f.add_usage(self.usage, self._actions, self._mutually_exclusive_groups, prefix="Usage: ")
        return f.format_help()

    def format_help(self):
        self._tail()
        f = self._get_formatter()
        f.add_text(self.description)
        f.add_usage(self.usage, self._actions, self._mutually_exclusive_groups, prefix="Usage: ")
        for group in self._action_groups:
            f.start_section(group.title)
            f.add_text(group.description)
            f.add_arguments(group._group_actions)
            f.end_section()
        f.add_text(self.epilog)
        return f.format_help()


class Missing:
    """The requirements a command still lacks, collected before anything is done so that one
    message lists them all; `parser` is the (sub)command whose usage the frame shows."""

    def __init__(self, parser: Parser):
        self.parser = parser
        self.items: list[tuple[str, str, str | None]] = []

    def want(self, value, shown: str, what: str, also: str | None = None):
        """A value that must be present: records it when None (or an empty list), hands it back."""
        if value is None or value == []:
            self.need(False, shown, what, also)
        return value

    def need(self, present: bool, shown: str, what: str, also: str | None = None) -> None:
        """A requirement stated as a condition: records it when `present` is false."""
        if not present:
            self.items.append((shown, what, also))

    def message(self) -> str:
        width = max((len(s) for s, _, _ in self.items), default=0)
        lines = [MISSING]
        for shown, what, also in self.items:
            lines.append(f"  {shown:<{width}}  {what}")
            if also:
                lines.append(f"  {'':<{width}}  ({also})")
        return "\n".join(lines)

    def check(self) -> None:
        if self.items:
            raise UsageError(self.message(), self.parser)
