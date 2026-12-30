"""The parameters of IO500's IOR, mdtest, and md-workbench phases from the result directory of a real IO500
run (`IO500_REGISTER.md` F5 and G6): the counts are the clock's, so a case is sized from a run.

    io500_counts.py RESULTS_DIR -o OUT_DIR

writes `ior_easy.params.json`, `ior_hard.params.json`, `mdtest_easy.params.json`, and
`mdtest_hard.params.json`, `md_workbench.params.json`, a find's (`find_easy`, `find_hard`,
`find`), `ior_easy_rnd4k.params.json`, and the suite's (`suite`, `suite_extended`) into OUT_DIR, each phase's whose result file is there, and prints the
`--replicas` the run had. Every rank goes on to the largest count any reached (stonewalling's
wear-out), so a count is the largest:

- IOR: the write phase's `stonewalling pairs accessed min: A max: B` (`ior.c` 1932), B a rank's
  transfers (ior-easy) or segments (ior-hard); ior-easy's transfer size from the `-t`
  of its command line (its `xfersize` line is rounded to two decimals when it is no multiple of 1 MiB);
- mdtest: a phase's CSV (`--saveRankPerformanceDetails`), its row `all,ITEMS` the count the phase
  ran (`mdtest.c` 1478): a later phase's first, the count the stat, read, and delete phases take
  from the status file, else the write's, the largest after the wear-out (1228); the ranks from
  the text file's `N tasks, M files` (2668), printed at mdtest's start with the configured count,
  so never its M;
- md-workbench (G15): its `Args:` line (`md-workbench.c`), `-P` and `-I` the counts IO500 passed
  (from mdtest-easy-write's rate unless its configuration sets them; md-workbench is never
  stonewalled, `-t=0.0`), `-G` the signature its timestamp words carry, the same in all three
  phases; the ranks from `Nodemap:`, a character a rank. A later phase's file is read first.
  More items a round than objects precreated are refused (no order makes them there to read);
- a find (pfind's CSV, `find-easy.csv`, `find-hard.csv`, `find.csv`): the counts of the writes
  whose tree it walks, mdtest-easy's, mdtest-hard's, or all four's;
- ior-rnd4K-easy-read (`ior_easy_rnd4k`, G11): ior-easy's counts, whose files it reads, and as
  `reads` its own `stonewalling pairs accessed` max, every rank's after the wear-out;
- the whole run (`../suite`): `suite` when every phase of IO500's standard mode ran, its four
  writes' counts and the random reads', and `suite_extended` when the extended mode's did too,
  with md-workbench's counts. The signature is left at the suite's default: IO500 gives each
  phase its own, the suite one for all.

IO500's status files (`*.stonewall`) are not read: its cleanup removes them.
"""
import argparse
import configparser
import json
import pathlib
import re
import sys

UNITS = {"bytes": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30, "TiB": 1 << 40}


MDW_ORDER = ("an item past those precreated is one another rank creates in the same round, in no order with its read, so aeiou's "
             "run stops at the first that is not there; filesPerProc must be at most precreatePerSet")


class Refused(Exception):
    pass


# IO500's own patterns (ini-parse.c, 81c4196): a section, an option, and a line of nothing, each to its line's end
_SECTION = re.compile(r"^\s*\[\s*([0-9a-zA-Z_-]+)\s*\]\s*(\s[#;].*)?$", re.A)
_OPTION = re.compile(r"^\s*([0-9a-zA-Z_.-]+)\s*=\s*([^#;]*)\s*(\s[#;].*)?$", re.A)
_NOTHING = re.compile(r"^\s*([#;].*)?$", re.A)


def read_ini(path):
    """An IO500 configuration as IO500's own parser reads it (`u_parse_ini`), which is not `configparser`'s way:
    section and option names in any case (every name here lower but the one section IO500 spells with a capital;
    the parser returned looks options up in any case), the last of two, an option with an empty value left out
    (IO500 keeps its default), and an indented line an option of its own."""
    c = configparser.ConfigParser(interpolation=None)
    try:
        text = pathlib.Path(path).read_text()
    except (OSError, UnicodeDecodeError) as e:
        raise Refused(f"{path}: cannot be read: {e}") from None
    section = None
    for n, line in enumerate(text.split("\n"), 1):
        if m := _SECTION.match(line):
            section = m.group(1).lower().replace("rnd4k", "rnd4K")
            if not c.has_section(section):
                c.add_section(section)
        elif m := _OPTION.match(line):
            value = m.group(2).rstrip()
            if value:
                if section is None:
                    raise Refused(f"{path}:{n}: `{m.group(1)}` outside a section: IO500 stops at it")
                c[section][m.group(1)] = value
        elif not _NOTHING.match(line):
            raise Refused(f"{path}:{n}: not a line IO500 reads: `{line.strip()}`")
    return c


def _text(res, name):
    p = res / name
    return p.read_text(errors="replace") if p.is_file() else None


def _one(text, pattern, where, what):
    m = re.search(pattern, text, re.M)
    if not m:
        raise Refused(f"{where}: no {what} line")
    return m


def ior(res, phase):
    """(ranks, {param: value}) of an IOR phase's write, or None when it did not run."""
    name = f"{phase}-write.txt"
    t = _text(res, name)
    if t is None:
        return None
    ranks = int(_one(t, r"^tasks\s*:\s*(\d+)", name, "'tasks'").group(1))
    pairs = int(_one(t, r"stonewalling pairs accessed min: \d+ max: (\d+)", name, "'stonewalling pairs accessed'").group(1))
    if phase == "ior-hard":
        return ranks, {"segments": pairs}
    return ranks, {"transfers": pairs, "xfer": _xfer(t, name)}


def _xfer(t, name):
    """The transfer size of an IOR result file, in bytes: the `-t` of its command line, which must be the size its
    `xfersize` line says; without a command line that line's own, unless IOR rounded it (`HumanReadable`: two
    decimals above 1 MiB when it is no multiple of the unit)."""
    printed, unit = _one(t, r"^xfersize\s*:\s*([\d.]+) (\w+)", name, "'xfersize'").groups()
    m = re.search(r"^Command line\s*:.*\s-t[ =](\d+)([kKmMgG]?)(?=\s|$)", t, re.M)
    if m:
        size = int(m.group(1)) << {"": 0, "k": 10, "m": 20, "g": 30}[m.group(2).lower()]
        if f"{size / UNITS[unit]:.2f}" != f"{float(printed):.2f}":
            raise Refused(f"{name}: its command line's -t {m.group(1)}{m.group(2)} is not its xfersize {printed} {unit}")
        return size
    if "." in printed:
        raise Refused(f"{name}: xfersize {printed} {unit} is rounded, and no `Command line` with a -t gives the size in bytes")
    return int(printed) * UNITS[unit]


def mdtest(res, phase):
    """(ranks, {"items": n}) of an mdtest phase, or None when it did not run."""
    for stage in ("stat", "read", "delete", "write"):
        t = _text(res, f"{phase}-{stage}.txt")
        if t is not None:
            ranks = int(_one(t, r"^(\d+) tasks, \d+ files", f"{phase}-{stage}.txt", "'N tasks, M files'").group(1))
            name = f"{phase}-{stage}.csv"
            items = int(_one(_text(res, name) or "", r"^all,(\d+)", name, "'all,ITEMS'").group(1))
            return ranks, {"items": items}
    return None


def mdworkbench(res):
    """(ranks, {precreate, per_round, signature}) of md-workbench, or None when it did not run."""
    for stage in ("delete", "bench", "create"):
        name = f"mdworkbench-{stage}.txt"
        t = _text(res, name)
        if t is not None:
            args = _one(t, r"^Args: (.*)$", name, "'Args:'").group(1)
            flag = lambda f: int(_one(args, rf'"-{f}=(\d+)"', name, f"-{f} in its 'Args:'").group(1))
            ranks = len(_one(t, r"^Nodemap: (\S+)", name, "'Nodemap:'").group(1))
            return ranks, {"precreate": flag("P"), "per_round": flag("I"), "signature": flag("G")}
    return None


# a find's parameters: the writes whose tree it walks, by the abstract they come from (find.py)
FINDS = (("find-easy.csv", "find_easy", ("mdtest_easy",)), ("find-hard.csv", "find_hard", ("mdtest_hard",)),
         ("find.csv", "find", ("ior_easy", "ior_hard", "mdtest_easy", "mdtest_hard")))
FIND_NAMES = {"ior_easy": (("transfers", "transfers"), ("xfer", "xfer")), "ior_hard": (("segments", "segments"),),
              "mdtest_easy": (("easy_items", "items"),), "mdtest_hard": (("hard_items", "items"),)}


# the phases a suite's counts come from, {the abstract whose counts they are: the phase as IO500 names it}
STANDARD = {"ior_easy": "ior-easy", "ior_hard": "ior-hard", "mdtest_easy": "mdtest-easy", "mdtest_hard": "mdtest-hard",
            "find": "find", "ior_easy_rnd4k": "ior-rnd4K-easy-read"}
SUITES = {"suite": STANDARD, "suite_extended": {**STANDARD, "md_workbench": "mdworkbench", "find_easy": "find-easy", "find_hard": "find-hard"}}


def writes(res):
    """{abstract: values} and {phase: ranks} of the phases that write, those that ran."""
    got, ranks = {}, {}
    for phase, read in (("ior-easy", ior), ("ior-hard", ior), ("mdtest-easy", mdtest), ("mdtest-hard", mdtest),
                        ("md-workbench", lambda res, _: mdworkbench(res))):
        r = read(res, phase)
        if r is not None:
            ranks[phase], got[phase.replace("-", "_")] = r
    return got, ranks


def counts(res):
    """{abstract: values} and the ranks, over the phases that ran."""
    got, ranks = writes(res)
    if not got:
        raise Refused(f"{res}: no ior-easy, ior-hard, mdtest-easy, mdtest-hard, or mdworkbench result file")
    mdw = got.get("md_workbench")
    if mdw and mdw["per_round"] > mdw["precreate"]:
        raise Refused(f"{res}: md-workbench ran {mdw['per_round']} items a set a round (-I) of {mdw['precreate']} precreated (-P): {MDW_ORDER}")
    for csv, ast, needs in FINDS:
        if (res / csv).is_file():
            lacking = [k.replace("_", "-") for k in needs if k not in got]
            if lacking:
                raise Refused(f"{res / csv}: find ran, but not {', '.join(lacking)}, whose tree it walks")
            got[ast] = {name: got[k][src] for k in needs for name, src in FIND_NAMES[k]}
    t = _text(res, "ior-rnd4K-easy-read.txt")
    if t is not None:
        if "ior_easy" not in got:
            raise Refused(f"{res / 'ior-rnd4K-easy-read.txt'}: it ran, but not ior-easy, whose files it reads")
        name = "ior-rnd4K-easy-read.txt"
        ranks["ior-rnd4K-easy-read"] = int(_one(t, r"^tasks\s*:\s*(\d+)", name, "'tasks'").group(1))
        reads = int(_one(t, r"stonewalling pairs accessed min: \d+ max: (\d+)", name, "'stonewalling pairs accessed'").group(1))
        got["ior_easy_rnd4k"] = {**got["ior_easy"], "reads": reads}
    if all(k in got for k in STANDARD):
        got["suite"] = {**got["find"], "reads": got["ior_easy_rnd4k"]["reads"]}
        if all(k in got for k in SUITES["suite_extended"]):
            got["suite_extended"] = {**got["suite"], "precreate": mdw["precreate"], "per_round": mdw["per_round"]}
    if len(set(ranks.values())) > 1:
        a, b = sorted(set(ranks.values()))[:2]
        raise Refused(f"{res}: the phases ran on {a} and {b} ranks ({', '.join(f'{k} {v}' for k, v in ranks.items())})")
    return got, next(iter(ranks.values()))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="io500_counts.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("results", type=pathlib.Path, help="IO500's result directory (its resultdir)")
    ap.add_argument("-o", "--out", type=pathlib.Path, required=True, help="the directory the parameter files go in")
    a = ap.parse_args(argv)
    if not a.results.is_dir():
        ap.error(f"{a.results}: no such directory")
    try:
        got, ranks = counts(a.results)
    except Refused as e:
        print(f"io500_counts.py: {e}", file=sys.stderr)
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    for ast, values in got.items():
        doc = f"IO500's counts from the result files in {a.results}, on {ranks} ranks (io500_counts.py)"
        p = {"params_version": 2, "abstract": ast, "doc": doc, "params": {k: {"default": v} for k, v in values.items()}}
        (a.out / f"{ast}.params.json").write_text(json.dumps(p, indent=1) + "\n")
        print(f"{ast}: {', '.join(f'{k} {v}' for k, v in values.items())}")
    print(f"run each with --replicas {ranks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
