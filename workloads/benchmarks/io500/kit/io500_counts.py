"""The parameters of IO500's IOR, mdtest, and md-workbench phases from the result directory of a real IO500
run (`IO500_REGISTER.md` F5 and G6): the counts are the clock's, so a case is sized from a run.

    io500_counts.py RESULTS_DIR -o OUT_DIR

writes `ior_easy.params.json`, `ior_hard.params.json`, `mdtest_easy.params.json`, and
`mdtest_hard.params.json`, and `md_workbench.params.json` into OUT_DIR, each phase's whose result file is there, and prints the
`--replicas` the run had. Every rank goes on to the largest count any reached (stonewalling's
wear-out), so a count is the largest:

- IOR: the write phase's `stonewalling pairs accessed min: A max: B` (`ior.c` 1932), B a rank's
  transfers (ior-easy) or segments (ior-hard); ior-easy's transfer size from its `xfersize`;
- mdtest: a phase's CSV (`--saveRankPerformanceDetails`), its row `all,ITEMS` the count the phase
  ran (`mdtest.c` 1478): a later phase's first, the count the stat, read, and delete phases take
  from the status file, else the write's, the largest after the wear-out (1228); the ranks from
  the text file's `N tasks, M files` (2668), printed at mdtest's start with the configured count,
  so never its M;
- md-workbench (G15): its `Args:` line (`md-workbench.c`), `-P` and `-I` the counts IO500 passed
  (from mdtest-easy-write's rate unless its configuration sets them; md-workbench is never
  stonewalled, `-t=0.0`), `-G` the signature its timestamp words carry, the same in all three
  phases; the ranks from `Nodemap:`, a character a rank. A later phase's file is read first.

IO500's status files (`*.stonewall`) are not read: its cleanup removes them.
"""
import argparse
import json
import pathlib
import re
import sys

UNITS = {"bytes": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}


class Refused(Exception):
    pass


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
    x = _one(t, r"^xfersize\s*:\s*([\d.]+) (\w+)", name, "'xfersize'")
    return ranks, {"transfers": pairs, "xfer": int(float(x.group(1)) * UNITS[x.group(2)])}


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


def counts(res):
    """{abstract: values} and the ranks, over the phases that ran."""
    got, ranks = {}, {}
    for phase, read in (("ior-easy", ior), ("ior-hard", ior), ("mdtest-easy", mdtest), ("mdtest-hard", mdtest),
                        ("md-workbench", lambda res, _: mdworkbench(res))):
        r = read(res, phase)
        if r is not None:
            ranks[phase], got[phase.replace("-", "_")] = r
    if not got:
        raise Refused(f"{res}: no ior-easy, ior-hard, mdtest-easy, mdtest-hard, or mdworkbench result file")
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
