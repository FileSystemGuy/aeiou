"""IO500 against aeiou on the same clients and storage: a contest of load generation (brief item 88,
stage A6; `DESIGN_REVIEW.md` §3.100, "Stage A6").

    contest.py --io500 IO500_DIR --config IO500.ini --aeiou AEIOU --ranks-per-host N -o OUT
               [--hosts HOST,HOST...] [--rounds 3] [--mode standard|extended]

Three arms, each round in a rotated order, every phase reported with its spread over the rounds:

- `io500`: IO500 as the configuration says, stonewalled; its counts (the first round's) size the
  other two arms, so all three do the same work;
- `io500-unverified`: IO500 rebuilt in OUT with its four verifying flags removed (IOR's `-R` on
  ior-easy-read and ior-hard-read, mdtest's and md-workbench's `-X`), run at the first round's
  counts (each set in the configuration and the stonewall past reach) with ior-rnd4K-easy-read
  off: IOR and mdtest doing what aeiou does, which never verifies (recommendation 4);
- `aeiou`: `aeiou run` of `suite` or `suite_extended` at the same counts, ranks as threads, one
  process a host (`--ranks`, `--rank`, `--coordinator` over ssh), under the API it declares (`sync`).

Each phase is scored as IO500 scores it (GiB/s for IOR's, kIOPS for the rest), and each arm's
phases by IO500's formula (the geometric mean of each group, the square root of their product):
"the IO500 formula over aeiou's phases", never an IO500 score (D8). The client's CPU, user and
system, is the difference of `/proc/stat` on every host around each arm, the same measure for
every arm; aeiou's report adds each phase's. Writes OUT/contest.json and OUT/contest.md after every round,
over the rounds finished, so a failure in a later one leaves them.

Every invocation checks first, and asks nothing: ssh to each host in batch mode, the binaries on
each, the data directory empty and the same directory on every host, OUT apart from it and, on
several hosts, shared; the launcher starting every rank asked; and, with the aeiou arm in the contest, every setting of the configuration
that arm cannot follow (an `API` with options, a shared ior-easy file, ...), which is refused: a
comparison of different work is worse than none (2026-12-29); so is anything else that arm would
stop at after IO500's hours: `DATADIR.results` not empty, a drop of the caches that fails (2026-12-30). Python's standard library only.
"""
import argparse
import configparser
import datetime
import errno
import hashlib
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import io500_counts  # noqa: E402

ARMS = ("io500", "io500-unverified", "aeiou")
GIB = 1 << 30
MDW_SETS = 10
# IO500's verifying flags (phase_ior_easy_read.c 35, phase_ior_hard_read.c 37, phase_mdtest_hard_read.c 28,
# phase_mdworkbench_bench.c 28): each line removed exactly once
VERIFY = {"src/phase_ior_easy_read.c": 'u_argv_push(argv, "-R");', "src/phase_ior_hard_read.c": 'u_argv_push(argv, "-R");',
          "src/phase_mdtest_hard_read.c": 'u_argv_push(argv, "-X");',
          "src/phase_mdworkbench_bench.c": 'u_argv_push(argv, "-X");'}
UNREACHED = 1000000          # the unverified arm's stonewall, in seconds: never reached, so the counts set run whole
# IO500's phases by mode, its order (phase-definitions.h); the group each is scored in (main.c calc_score)
PHASES = [("ior-easy-write", "bw", False), ("mdtest-easy-write", "md", False), ("mdworkbench-create", None, True),
          ("find-easy", "md", True), ("ior-hard-write", "bw", False), ("mdtest-hard-write", "md", False),
          ("find", "md", False), ("find-hard", "md", True), ("mdworkbench-bench", "md", True),
          ("ior-easy-read", "bw", False), ("mdtest-easy-stat", "md", False), ("ior-hard-read", "bw", False),
          ("mdtest-hard-stat", "md", False), ("mdworkbench-delete", None, True), ("mdtest-easy-delete", "md", False),
          ("mdtest-hard-read", "md", False), ("mdtest-hard-delete", "md", False), ("ior-rnd4K-easy-read", None, False)]
# aeiou's emits a phase (suite.py's tags): IOR's bytes over its time, mdtest's items over its timer, pfind's
# entries over its time, md-workbench's operations over the slowest rank's time
IOR = {"ior-easy-write": "ewrite", "ior-easy-read": "eread", "ior-hard-write": "hwrite", "ior-hard-read": "hread",
       "ior-rnd4K-easy-read": "rnd4k_read"}
MDTEST = {"mdtest-easy-write": "mewrite", "mdtest-easy-stat": "mestat", "mdtest-easy-delete": "medelete",
          "mdtest-hard-write": "mhwrite", "mdtest-hard-stat": "mhstat", "mdtest-hard-read": "mhread",
          "mdtest-hard-delete": "mhdelete"}
FIND = {"find": "fwfind", "find-easy": "fefind", "find-hard": "fhfind"}


class Refused(Exception):
    pass


class Stopped(BaseException):
    """A signal took the contest: raised where it stands, so that each `finally` ends and removes what it started."""


STOPS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
STARTED = []                 # every program started, for a stop that comes where no caller holds it
STOP_S = 60                  # from TERM to KILL: aeiou stops its ranks on every host and writes its report


def stop_on(signum, _frame):
    for s in STOPS:
        signal.signal(s, signal.SIG_IGN)          # one stop is enough: a second must not break the ending
    raise Stopped(signum)


def start(argv, cwd, log):
    """`argv` in a session of its own: a terminal's Ctrl-C reaches the contest alone, which ends it (`end`). A stop that comes
    as it starts waits until it is in STARTED, which `main` ends whatever the caller had in hand."""
    came = []
    held = [s for s in STOPS if signal.getsignal(s) is stop_on]
    for s in held:
        signal.signal(s, lambda signum, _frame: came.append(signum))
    try:
        STARTED.append(subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
    finally:
        for s in held:
            signal.signal(s, stop_on)
        if came:
            stop_on(came[0], None)
    return STARTED[-1]


def end(procs):
    """Ends those of `procs` that still run, each with what it started here: TERM, and KILL after STOP_S. (`mpirun` ends its
    ranks on the other hosts, and rank 0's aeiou the others'.)"""
    procs = [p for p in procs if p.poll() is None]
    until = time.monotonic() + STOP_S
    for p in procs:
        os.killpg(p.pid, signal.SIGTERM)
    for p in procs:
        try:
            p.wait(max(0, until - time.monotonic()))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


# ---- IO500's side -----------------------------------------------------------------------------

read_ini = io500_counts.read_ini          # as IO500's parser reads it: names in any case, an empty value the default


def ini_text(c):
    return "".join(f"[{s}]\n" + "".join(f"{k} = {v}\n" for k, v in c[s].items()) for s in c.sections())


def datadir_of(c):
    """The configuration's data directory, made absolute against the directory IO500 runs in."""
    d = c.get("global", "datadir", fallback="./datafiles")
    return d


def truthy(v):
    """IO500's bool (ini-parse.c): `true` in any case, or 1; it stops at a word of another kind."""
    return str(v).strip().upper() in ("TRUE", "1")


def drop_hook(cfg):
    """`aeiou run`'s hook that drops the caches as IO500 does, or nothing: the configuration's command,
    else IO500's default (phase_opt.c 12)."""
    if not truthy(cfg.get("global", "drop-caches", fallback="FALSE")):
        return []
    cmd = cfg.get("global", "drop-caches-cmd", fallback='sudo -n bash -c "echo 3 > /proc/sys/vm/drop_caches"')
    return ["--hook", f"drop_caches={cmd}"]


def io500_config(base, resultdir, *, counts=None):
    """The configuration an IO500 arm runs: the engineer's, its result directory OUT's and neither
    directory suffixed by a time; with `counts` (the unverified arm) each count set, the stonewall
    past reach, and ior-rnd4K-easy-read off (it would read every block of ior-easy's files)."""
    c = configparser.ConfigParser(interpolation=None)     # an option looked up in any case, as IO500 does
    c.read_dict({s: dict(base[s]) for s in base.sections()})
    for s in ("global", "debug", "ior-easy", "ior-hard", "mdtest-easy", "mdtest-hard", "mdworkbench", "ior-rnd4K-easy-read"):
        if not c.has_section(s):
            c.add_section(s)
    c["global"]["resultdir"] = str(resultdir)
    c["global"]["timestamp-resultdir"] = "FALSE"
    c["global"]["timestamp-datadir"] = "FALSE"
    if counts is not None:
        c["debug"]["stonewall-time"] = str(UNREACHED)
        if "transfers" in counts:                 # a phase the configuration switches off has no count (arm_counts)
            c["ior-easy"]["blockSize"] = str(counts["transfers"] * counts["xfer"])
            c["ior-easy"]["transferSize"] = str(counts["xfer"])
        for section, key, name in (("ior-hard", "segmentCount", "segments"), ("mdtest-easy", "n", "easy_items"), ("mdtest-hard", "n", "hard_items")):
            if name in counts:
                c[section][key] = str(counts[name])
        if "precreate" in counts:
            c["mdworkbench"]["precreatePerSet"] = str(counts["precreate"])
            c["mdworkbench"]["filesPerProc"] = str(counts["per_round"])
        c["ior-rnd4K-easy-read"]["run"] = "FALSE"
    return c


def arm_counts(results, extended, aeiou):
    """The counts the other arms run, from the result files of IO500's first round. aeiou's suite needs every
    phase of the mode; without its arm, the counts of the phases that ran, a phase switched off being off in both."""
    if aeiou:
        name = "suite_extended" if extended else "suite"
        got, _ = io500_counts.counts(results)
        if name not in got:
            lacking = [phase for k, phase in io500_counts.SUITES[name].items() if k not in got]
            raise Refused(f"{results}: no result file of {', '.join(lacking)}: the aeiou arm's {name} needs every phase's")
        return got[name]
    got, _ = io500_counts.writes(results)
    counts = {name: got[k][src] for k, names in io500_counts.FIND_NAMES.items() if k in got for name, src in names}
    if extended and "md_workbench" in got:
        counts.update({k: got["md_workbench"][k] for k in ("precreate", "per_round")})
    return counts


def parse_summary(text):
    """IO500's `result_summary.txt`: {phase: (score, unit, seconds)} and the two formulas."""
    phases, scores = {}, {}
    for m in re.finditer(r"^\[(?:RESULT|\s*)\]\s+(\S+)\s+([\d.]+) (GiB/s|kIOPS) : time ([-\d.]+) seconds", text, re.M):
        if m.group(1) != "timestamp" and (float(m.group(2)), float(m.group(4))) != (0.0, 0.0):    # a phase not run: 0 and 0
            phases[m.group(1)] = (float(m.group(2)), m.group(3), float(m.group(4)))
    for m in re.finditer(r"^\[(SCOREX?)\s*\] Bandwidth ([\d.]+) GiB/s : IOPS ([\d.]+) kiops : TOTAL ([\d.]+)", text, re.M):
        scores["extended" if m.group(1) == "SCOREX" else "standard"] = {
            "bw": float(m.group(2)), "md": float(m.group(3)), "total": float(m.group(4))}
    return phases, scores


def patch_io500(src, dst, make="make"):
    """IO500 copied to `dst` with each verifying flag's line removed (VERIFY) and rebuilt. Kept
    between invocations when the patched sources hash the same."""
    h = hashlib.sha256()
    for rel, line in sorted(VERIFY.items()):
        text = (src / rel).read_text()
        if text.count(line) != 1:
            raise Refused(f"{src / rel}: `{line}` found {text.count(line)} times, not once: an IO500 other than 81c4196's")
        h.update(text.replace(line, "").encode())
    stamp = dst / ".aeiou-contest-patch"
    if stamp.is_file() and stamp.read_text() == h.hexdigest() and (dst / "io500").is_file():
        return dst / "io500"
    if dst.exists():
        shutil.rmtree(dst)
    # an output directory inside the IO500 one is not copied into itself
    into = dst.resolve()
    shutil.copytree(src, dst, symlinks=True,
                    ignore=lambda d, _: [into.name] if pathlib.Path(d).resolve() == into.parent else [])
    for rel, line in VERIFY.items():
        p = dst / rel
        p.write_text(p.read_text().replace(line, ""))
    p = start([make], dst, subprocess.PIPE)
    try:
        said = p.communicate()[0].decode(errors="replace")
    finally:
        end([p])
    if p.returncode != 0 or not (dst / "io500").is_file():
        raise Refused(f"building the unverified IO500 in {dst} failed ({make}):\n{said[-4000:]}")
    stamp.write_text(h.hexdigest())
    return dst / "io500"


# ---- aeiou's side -----------------------------------------------------------------------------

def emits(report):
    """{name: value} of a report's `result.emit.NAME`, nanoseconds and counts as the run wrote them."""
    return {k[len("emit."):]: v for k, v in (report.get("result", {}).get("results") or {}).items()
            if k.startswith("emit.") and not k.endswith(".raw")}


def aeiou_scores(e, ranks, extended):
    """{phase: (score, unit, seconds)} from a suite's emits, each as IO500 scores the phase."""
    out = {}

    def span(tag, a="start", b="end"):
        return (e[f"{tag}_{b}"] - e[f"{tag}_{a}"]) / 1e9

    for phase, tag in IOR.items():
        if f"{tag}_bytes" in e:
            t = span(tag)
            out[phase] = (e[f"{tag}_bytes"] / t / GIB if t > 0 else 0.0, "GiB/s", t)
    for phase, tag in MDTEST.items():
        if f"{tag}_items" in e:
            t = span(tag)
            out[phase] = (e[f"{tag}_items"] / t / 1000 if t > 0 else 0.0, "kIOPS", t)
    for phase, tag in FIND.items():
        if f"{tag}_entries" in e:
            t = e[f"{tag}_ns"] / 1e9
            out[phase] = (e[f"{tag}_entries"] / t / 1000 if t > 0 else 0.0, "kIOPS", t)
    if extended:
        # md-workbench.c 262-300: create (sets + objects), the second round's objects × 4 (stat, read,
        # delete, create), and delete (objects + sets), each over the slowest rank's time
        for phase, tag, ops in (("mdworkbench-create", "wmwcreate", lambda n: n + MDW_SETS * ranks),
                                ("mdworkbench-bench", "wmwbench1", lambda n: 4 * n),
                                ("mdworkbench-delete", "wmwdelete", lambda n: n + MDW_SETS * ranks)):
            if f"{tag}_items" in e:
                t = e[f"{tag}_ns"] / 1e9
                out[phase] = (ops(e[f"{tag}_items"]) / t / 1000 if t > 0 else 0.0, "kIOPS", t)
    return out


def formula(scores, extended):
    """IO500's formula (main.c calc_score) over these phases: each group's geometric mean of its
    positive scores, the optional phases only in the extended mode, and the square root of the
    groups' product."""
    groups = {}
    for phase, group, optional in PHASES:
        if group and (extended or not optional) and phase in scores and scores[phase][0] > 0:
            groups.setdefault(group, []).append(scores[phase][0])
    g = {k: math.prod(v) ** (1 / len(v)) if v else 0.0 for k, v in ((k, groups.get(k, [])) for k in ("bw", "md"))}
    return {"bw": g["bw"], "md": g["md"], "total": math.sqrt(g["bw"] * g["md"])}


def suite_params(counts, extended, drop):
    """The suite's parameter file at the contest's counts."""
    keys = ["transfers", "xfer", "segments", "easy_items", "hard_items", "reads"] + (["precreate", "per_round"] if extended else [])
    values = {k: counts[k] for k in keys}
    values["drop_caches"] = 1 if drop else 0
    return {"params_version": 2, "abstract": "suite_extended" if extended else "suite",
            "doc": "the contest's counts, IO500's first round's (contest.py)",
            "params": {k: {"default": v} for k, v in values.items()}}


# ---- the hosts --------------------------------------------------------------------------------

def is_local(host):
    return host in ("localhost", "127.0.0.1", socket.gethostname(), socket.getfqdn())


# no prompt, ever; a host that is not there said in seconds, and one lost in an arm within five minutes, not waited for
SSH = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=10")


def on(host, argv):
    """`argv` to run on `host`: itself here, else under ssh in batch mode."""
    if is_local(host):
        return list(argv)
    return ["ssh", *SSH, host, " ".join(shlex.quote(a) for a in argv)]


def cpu_seconds(host):
    """The host's CPU time so far, user and system, every CPU (`/proc/stat`'s first line)."""
    r = subprocess.run(on(host, ["cat", "/proc/stat"]), capture_output=True, text=True)
    if r.returncode != 0:
        raise Refused(f"{host}: its CPU time cannot be read: {r.stderr.strip()}")
    f = r.stdout.splitlines()[0].split()
    user, nice, system, irq, softirq = (int(f[i]) for i in (1, 2, 3, 6, 7))
    tick = os.sysconf("SC_CLK_TCK")
    return {"user": (user + nice) / tick, "system": (system + irq + softirq) / tick}


def mpirun(args, hosts, per_host, argv):
    hostlist = ",".join(f"{h}:{per_host}" for h in hosts)
    return [args.mpirun, "-np", str(len(hosts) * per_host), "--host", hostlist, *shlex.split(args.mpi_args), *argv]


def aeiou_commands(args, hosts, ast, params, root, results, hooks):
    """Each host's `aeiou run`, rank 0 on the first host, which runs the coordinator."""
    base = [args.aeiou, "run", str(ast), "--params-file", str(params), "--replicas", str(len(hosts) * args.ranks_per_host),
            "--root", str(root), "--endpoint", f"io500_results={results_of(root)}", "--results", str(results), "--no-drop-caches", *hooks]
    if len(hosts) == 1:
        return [on(hosts[0], base)]
    coord = f"{hosts[0]}:{args.coordinator_port}"
    return [on(h, base + ["--ranks", str(len(hosts)), "--rank", str(i), "--coordinator", coord]) for i, h in enumerate(hosts)]


# ---- the checks before anything runs ----------------------------------------------------------

def same_file_system(out, datadir):
    """Why OUT is on DATADIR's file system, or None when it is apart: the probe aeiou's results
    check makes (`runner/aeiou/src/results.rs`, `probe_apart`), a hard link from OUT into the data
    directory, or its nearest existing ancestor when it is not made yet; EXDEV is apart, another
    error with one device the same, any other error not known and so refused."""
    out.mkdir(parents=True, exist_ok=True)
    at = next(p for p in (datadir, *datadir.parents) if p.exists())
    name = f".aeiou-contest-probe-{os.getpid()}-{os.urandom(4).hex()}"
    src, dst = out / name, at / name
    src.write_text("")
    try:
        os.link(src, dst)
    except OSError as e:
        if e.errno == errno.EXDEV:
            return None
        if os.stat(out).st_dev == os.stat(at).st_dev:
            return f"one device ({os.stat(at).st_dev:#x})"
        return f"cannot verify, link(): {e}"
    else:
        dst.unlink()
        return f"a link from it into {at} was made"
    finally:
        src.unlink()


def unfollowed(cfg, extended, ranks):
    """The configuration's settings that change IO500's work and not the suite's, each in a line: what the aeiou
    arm does is the abstract's (its script's docstring and `IO500_REGISTER.md`), so with one of these the arms do
    different work. Only the sections of the phases this mode runs count; the counts, `transferSize`, the data
    directory, and the caches' drop are followed, and a setting that changes only how pfind balances its walk is let be
    (the finds' rates differ by design, D2). The names and the defaults are IO500 81c4196's (`phase_*.c`)."""
    phases = [p for p, _, optional in PHASES if extended or not optional]
    parents = [p for p in ("ior-easy", "ior-hard", "mdtest-easy", "mdtest-hard", "mdworkbench") if any(x.startswith(p) for x in phases)]
    out = []

    def check(section, key, follows, does):
        v = cfg.get(section, key, fallback=None)
        try:
            followed = v is None or follows(v)
        except ValueError:                        # no number where IO500 wants one: it stops at it
            followed = False
        if not followed:
            out.append(f"[{section}] {key} = {v}: the aeiou arm cannot follow it: {does}")

    def off(v):
        return not truthy(v)

    for s in ["global", *parents, *phases]:
        check(s, "api" if s == "global" else "API", lambda v: v.upper() == "POSIX",
              "it runs POSIX with none of its options, buffered, under the API the suite declares (`sync`)")
    for s in (*parents, *phases):
        check(s, "run", truthy, "the suite runs every phase")
    check("global", "io-buffers-on-gpu", off, "its buffers are the host's memory")
    check("global", "dataPacketType", lambda v: v == "timestamp", "it writes IOR's `timestamp` words")
    check("ior-easy", "filePerProc", truthy, "it writes a file a rank")
    check("ior-easy", "uniqueDir", off, "it writes every rank's file in one directory")
    for s in ("ior-hard", "ior-hard-read"):
        check(s, "collective", off, "each rank issues its own transfers")
    check("mdtest-hard", "files-per-dir", lambda v: int(v) == 0, "it makes every item in one directory")
    if "mdworkbench" in parents:
        check("mdworkbench", "waitingTime", lambda v: float(v) == 0, "it never waits between operations")
        check("mdworkbench", "filesPerProc", lambda v: int(v) <= int(cfg.get("mdworkbench", "precreatePerSet", fallback=v)),
              io500_counts.MDW_ORDER)
    for s in (p for p in phases if p in FIND):
        check(s, "external-script", lambda v: False, "it walks as pfind does, and is sized from pfind's result file")
        check(s, "nproc", lambda v: int(v) == ranks, f"every one of its ranks walks, {ranks} here")
        check(s, "pfind-parallelize-single-dir-access-using-hashing", off, "one rank reads a directory")
    return out


def aeiou_needs(args, hosts, datadir, cfg, extended):
    """What aeiou's arm would stop at, found before IO500's arms have run their hours: its results directory
    must start empty and be on the data directory's file system, its suite and one version of it be on every host, the caches' drop work on every host, and
    the coordinator's port be free. A host ssh does not reach is `preflight`'s to say."""
    problems, versions = [], {}
    results = pathlib.Path(results_of(datadir))
    if results.exists() and (left := sorted(p.name for p in results.iterdir())):
        problems.append(f"{results}: not empty ({', '.join(left[:10])}): the aeiou arm writes IO500's timestamp file there, and an aeiou arm "
                        "that failed leaves its files; move them away")
    device = lambda p: os.stat(next(q for q in (p, *p.parents) if q.exists())).st_dev
    if device(datadir) != device(results):
        problems.append(f"{results}: on another file system than {datadir} (a mount point, or a link to one): the aeiou arm writes IO500's "
                        "timestamp file there, on the storage under test; give a datadir below the mount point")
    ast = args.suite / f"{'suite_extended' if extended else 'suite'}.ast.json"
    drop = [h.split("=", 1)[1] for h in drop_hook(cfg)[1:]]
    for h in hosts:
        if not is_local(h) and subprocess.run(on(h, ["true"]), capture_output=True).returncode != 0:
            continue
        if subprocess.run(on(h, ["test", "-r", str(ast)]), capture_output=True).returncode != 0:
            problems.append(f"{h}: {ast}: not there or not readable")
        try:
            r = subprocess.run(on(h, [args.aeiou, "--version"]), capture_output=True, text=True, errors="replace")
            versions.setdefault(r.stdout.strip(), []).append(h)
        except OSError:
            pass                                  # `preflight` names a binary not there
        for cmd in drop:
            r = subprocess.run(on(h, ["sh", "-c", cmd]), stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", cwd=args.workdir)
            if r.returncode != 0:
                problems.append(f"{h}: the configuration's drop of the caches, `{cmd}`, exited {r.returncode}: {r.stderr.strip()[-500:]}")
    if len(versions) > 1:
        problems.append("the hosts have different aeiou: " + "; ".join(f"{v or 'no version'} on {', '.join(h)}" for v, h in versions.items()))
    if len(hosts) > 1 and is_local(hosts[0]):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("", args.coordinator_port))
            except OSError as e:
                problems.append(f"{hosts[0]}: --coordinator-port {args.coordinator_port}: {e.strerror}")
    return problems


def preflight(args, hosts, datadir, out, problems=()):
    """Every check before an arm starts, over `problems` already found; all of them in one refusal."""
    problems = list(problems)
    # the unverified build is kept in it from one contest to the next, never an arm's results beside another's
    earlier = sorted(p.name for p in out.glob("round-*"))
    if earlier:
        problems.append(f"{out}: holds an earlier contest ({', '.join(earlier)}): move those directories away, or give -o another")
    for h in hosts:
        if not is_local(h):
            r = subprocess.run(on(h, ["true"]), capture_output=True, text=True)
            if r.returncode != 0:
                problems.append(f"{h}: ssh in batch mode failed: {r.stderr.strip()}")
                continue
        for what, path in (("aeiou", args.aeiou), ("io500", str(args.io500 / "io500"))):
            if subprocess.run(on(h, ["test", "-x", path]), capture_output=True).returncode != 0:
                problems.append(f"{h}: {what} {path}: not there or not executable")
    if datadir.exists() and any(datadir.iterdir()):
        problems.append(f"{datadir}: the data directory is not empty")
    for d in (out, out.resolve()):
        if datadir.resolve() == d or datadir.resolve() in d.parents:
            problems.append(f"{out}: inside the data directory {datadir}")
            break
    else:
        same = same_file_system(out, datadir)
        if same:
            problems.append(f"{out}: on the data directory's file system ({datadir}): {same}; aeiou's results "
                            "check would refuse its arm at the gate, so put -o on other storage (/dev/shm)")
    if not problems and len(hosts) > 1:
        for path in (datadir, out):
            path.mkdir(parents=True, exist_ok=True)
            mark = path / f".aeiou-contest-{os.getpid()}"
            mark.write_text("")
            try:
                for h in hosts[1:]:
                    if subprocess.run(on(h, ["test", "-e", str(mark)]), capture_output=True).returncode != 0:
                        problems.append(f"{h}: {path} is not the same directory as on {hosts[0]} (every host must see it)")
            finally:
                mark.unlink()
    if problems:
        raise Refused("\n".join(problems))


PROBE_S = 120                # how long the launcher has to start a word on every host


def launches(args, hosts):
    """Why the launcher does not start the ranks asked, or None: a word said by each process of the command an IO500
    arm is started by. (It cannot tell an `mpirun` of another MPI than IO500's, whose ranks each run alone: `check_ranks`.)"""
    asked, word = len(hosts) * args.ranks_per_host, "aeiou-contest-rank"
    argv = mpirun(args, hosts, args.ranks_per_host, ["sh", "-c", f"echo {word}"])
    try:
        r = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=PROBE_S)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"{shlex.join(argv)}: {e}"
    if r.returncode != 0:
        return f"{shlex.join(argv)} exited {r.returncode}: {r.stderr.strip()[-2000:]}"
    n = r.stdout.count(word)
    if n != asked:
        return (f"{shlex.join(argv)} started {n} process(es), not {asked} ({len(hosts)} host(s) × --ranks-per-host "
                f"{args.ranks_per_host}): is there an -np in --mpi-args?")
    return None


# ---- the rounds -------------------------------------------------------------------------------

def results_of(datadir):
    """The aeiou arm's IO500 result directory (the suite's `io500_results`, where the timestamp file
    is written): beside the data directory, never in it, as IO500 keeps its resultdir apart (G31),
    and on the data's storage, which the run requires apart from its report."""
    return f"{datadir}.results"


def leftovers(datadir, made):
    """Removes what an aeiou arm leaves in the data directory it ran in and beside it: each namespace's
    manifest, the timestamp file, and the result directory when this contest `made` it. Anything else stops the contest."""
    results = pathlib.Path(results_of(datadir))
    for p in (datadir / ".aeiou-namespace.json", results / ".aeiou-namespace.json", results / "timestampfile"):
        if p.exists():
            p.unlink()
    if made:
        results.rmdir()
    if datadir.exists() and any(datadir.iterdir()):
        raise Refused(f"{datadir}: not empty after an arm: {sorted(p.name for p in datadir.iterdir())[:10]}")


POLL_S = 5                   # between two looks at what a running IO500 has said


def check_ranks(arm, results, asked):
    """Refuses an IO500 arm whose files name another number of ranks than `asked`, what aeiou's arm runs on: IOR's
    `tasks : N`, mdtest's `N tasks, M files`, and IO500's own `procs = N`, written as it starts. An `mpirun` of
    another MPI than IO500's starts every rank as a job of one, and exits 0 (RC5)."""
    for p in sorted(results.glob("*.txt")):
        m = re.search(r"^(?:tasks\s*:\s*(\d+)|(\d+) tasks, \d+ files|procs\s*=\s*(\d+))[ \t]*\n", p.read_text(errors="replace"), re.M)
        if m and int(m.group(m.lastindex)) != asked:
            raise Refused(f"{arm}: IO500 ran on {m.group(m.lastindex)} rank(s), not the {asked} asked (hosts × --ranks-per-host), "
                          f"says {p}: the arms would not be compared at one load. Is --mpirun the MPI's that IO500 was built with?")


def run_arm(args, arm, hosts, rdir, cfg, extended, counts, datadir, binaries):
    rdir.mkdir(parents=True, exist_ok=True)
    mode = ["--mode=extended"] if extended else []
    asked = len(hosts) * args.ranks_per_host
    before = {h: cpu_seconds(h) for h in hosts}
    t0 = time.monotonic()
    if arm in ("io500", "io500-unverified"):
        c = io500_config(cfg, rdir / "results", counts=counts if arm == "io500-unverified" else None)
        (rdir / "config.ini").write_text(ini_text(c))
        argv = mpirun(args, hosts, args.ranks_per_host, [str(binaries[arm]), str(rdir / "config.ini"), *mode])
        with open(rdir / "stdout.txt", "w") as log:
            p = start(argv, args.workdir, log)
            try:
                while p.poll() is None:
                    check_ranks(arm, rdir / "results", asked)      # in its first seconds, not after its hours
                    try:
                        p.wait(POLL_S)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                end([p])
        if p.returncode != 0:
            raise Refused(f"{arm}: {' '.join(argv)} exited {p.returncode} (its output: {rdir / 'stdout.txt'})")
        check_ranks(arm, rdir / "results", asked)
        said = rdir / "results" / "result_summary.txt"
        if not said.is_file():
            raise Refused(f"{arm}: exited 0 and left no {said} (its output: {rdir / 'stdout.txt'})")
        phases, formulas = parse_summary(said.read_text())
        result = {"phases": phases, "formula": formulas}
    else:
        hooks = drop_hook(cfg)
        params = rdir / f"{'suite_extended' if extended else 'suite'}.params.json"
        params.write_text(json.dumps(suite_params(counts, extended, bool(hooks)), indent=1) + "\n")
        datadir.mkdir(parents=True, exist_ok=True)
        made = not os.path.isdir(results_of(datadir))
        pathlib.Path(results_of(datadir)).mkdir(exist_ok=True)
        cmds = aeiou_commands(args, hosts, args.suite / f"{'suite_extended' if extended else 'suite'}.ast.json", params,
                              datadir, rdir / "run", hooks)
        procs = []
        try:
            for i, argv in enumerate(cmds):
                with open(rdir / f"rank-{i}.log", "w") as log:
                    procs.append(start(argv, args.workdir, log))
            codes = [p.wait() for p in procs]
        finally:
            end(procs)
        if any(codes):
            raise Refused(f"aeiou: exited {codes} (its output: {rdir}/rank-*.log)")
        report = json.loads(next(rdir.glob("run-*/report.json")).read_text())
        scores = aeiou_scores(emits(report), len(hosts) * args.ranks_per_host, extended)
        result = {"phases": scores, "formula": {m: formula(scores, m == "extended") for m in
                                                (("standard", "extended") if extended else ("standard",))},
                  "phase_cpu_s": {k: (v.get("cpu_user_ns", 0) + v.get("cpu_sys_ns", 0)) / 1e9
                                  for k, v in (report["result"].get("phases") or {}).items()},
                  "fingerprint": report["verdict"]["fingerprint"]}
        leftovers(datadir, made)
    result["wall_s"] = time.monotonic() - t0
    after = {h: cpu_seconds(h) for h in hosts}
    result["cpu_s"] = {h: {k: after[h][k] - before[h][k] for k in ("user", "system")} for h in hosts}
    if datadir.exists() and any(datadir.iterdir()):
        raise Refused(f"{datadir}: not empty after {arm}")
    return result


def spread(values):
    return {"min": min(values), "median": statistics.median(values), "max": max(values), "n": len(values)}


def summarize(rounds, extended):
    """Each phase, formula, and the client's CPU, by arm, over the rounds."""
    out = {}
    for arm in ARMS:
        got = [r[arm] for r in rounds if arm in r]
        if not got:
            continue
        phases = {}
        for phase, _, _ in PHASES:
            vals = [g["phases"][phase] for g in got if phase in g["phases"]]
            if vals:
                phases[phase] = {"unit": vals[0][1], "score": spread([v[0] for v in vals]), "seconds": spread([v[2] for v in vals])}
        mode = "extended" if extended else "standard"
        tot = [g["formula"][mode]["total"] for g in got if mode in g["formula"]]
        cpu = [sum(c["user"] + c["system"] for c in g["cpu_s"].values()) for g in got]
        out[arm] = {"phases": phases, "formula": spread(tot) if tot else None, "cpu_s": spread(cpu),
                    "wall_s": spread([g["wall_s"] for g in got])}
    return out


def markdown(summary, meta):
    lines = [f"# IO500 against aeiou, {meta['mode']} mode, {meta['ranks']} ranks on {len(meta['hosts'])} host(s)", "",
             f"{meta['rounds']} {'round(s)' if meta['rounds'] == meta['rounds_asked'] else 'of the %d round(s) asked' % meta['rounds_asked']}, each arm's median and [min, max]. The counts every arm but `io500` ran: "
             + ", ".join(f"{k} {v}" for k, v in meta["counts"].items()) + ". "
             "A formula row is IO500's formula over that arm's phases: an IO500 score only for the `io500` arm. "
             "The finds' rates differ by design (pfind steals work, aeiou's walk is a fixed partition, D2): compare them apart. "
             "ior-rnd4K-easy-read is off in `io500-unverified` (it would read every block); aeiou's reads are `io500`'s count. "
             "An IO500 arm's wall time holds its start and mdtest's second of sleep a phase.", "",
             "| phase | unit | " + " | ".join(a for a in ARMS if a in summary) + " |",
             "|---|---|" + "---|" * len([a for a in ARMS if a in summary])]

    def cell(s):
        return f"{s['median']:.4g} [{s['min']:.4g}, {s['max']:.4g}]" if s else "–"

    for phase, _, _ in PHASES:
        row = [summary[a]["phases"].get(phase) for a in ARMS if a in summary]
        if any(row):
            unit = next(r["unit"] for r in row if r)
            lines.append(f"| {phase} | {unit} | " + " | ".join(cell(r["score"]) if r else "–" for r in row) + " |")
    lines.append("| formula | | " + " | ".join(cell(summary[a]["formula"]) for a in ARMS if a in summary) + " |")
    lines.append("| client CPU, every host | s | " + " | ".join(cell(summary[a]["cpu_s"]) for a in ARMS if a in summary) + " |")
    lines.append("| wall time of the arm | s | " + " | ".join(cell(summary[a]["wall_s"]) for a in ARMS if a in summary) + " |")
    return "\n".join(lines) + "\n"


def write_report(out, meta, rounds, extended):
    """contest.json and contest.md over the rounds finished, each whole or not there: after every round, so that
    a later one's failure costs that round and no other."""
    summary = summarize(rounds, extended)
    for name, text in (("contest.json", json.dumps({"meta": meta, "rounds": rounds, "summary": summary}, indent=1) + "\n"),
                       ("contest.md", markdown(summary, meta))):
        part = out / f"{name}.part"
        part.write_text(text)
        part.replace(out / name)


def stands(rounds, at, out, datadir):
    """What a contest that ends at `at` (round, arm) leaves, for the person who starts the next."""
    said = f"in round {at[0]}, {at[1]}; "
    said += (f"round{'s 1 to' if rounds > 1 else ''} {rounds} stand{'' if rounds > 1 else 's'}: {out / 'contest.md'}" if rounds
             else "no round was finished: nothing to compare")
    for d in (datadir, pathlib.Path(results_of(datadir))):
        if d.is_dir() and (left := sorted(p.name for p in d.iterdir())):
            said += f"\n{d}: holds what the arm left ({', '.join(left[:10])}): empty it before another contest"
    return said


def main(argv=None):
    ap = argparse.ArgumentParser(prog="contest.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--io500", type=pathlib.Path, required=True, help="IO500's directory, built (its prepare.sh run): io500 and src/")
    ap.add_argument("--config", type=pathlib.Path, required=True, help="the IO500 configuration (.ini) every IO500 arm starts from")
    ap.add_argument("--aeiou", required=True, help="the aeiou binary, the same path on every host")
    ap.add_argument("--suite", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent / "suite",
                    help="the directory of suite.ast.json and suite_extended.ast.json [default: beside this kit]")
    ap.add_argument("--ranks-per-host", type=int, required=True, help="IO500's ranks a host, and aeiou's")
    ap.add_argument("--hosts", default=socket.gethostname(), help="the client hosts, comma-separated, the first running rank 0 [default: this host]")
    ap.add_argument("--rounds", type=int, default=3, help="rounds of every arm, each in a rotated order [default: 3]")
    ap.add_argument("--mode", choices=("standard", "extended"), default="standard", help="IO500's mode [default: standard]")
    ap.add_argument("--arms", default=",".join(ARMS), help=f"the arms to run, comma-separated, io500 first in round 1 however given [default: {','.join(ARMS)}]")
    ap.add_argument("--mpirun", default="mpirun", help="the MPI launcher [default: mpirun]")
    ap.add_argument("--mpi-args", default="", help="more arguments for the launcher, one string")
    ap.add_argument("--coordinator-port", type=int, default=7744, help="aeiou's coordinator port on the first host [default: 7744]")
    ap.add_argument("--make", default="make", help="the make that rebuilds the unverified IO500 [default: make]")
    ap.add_argument("-o", "--out", type=pathlib.Path, required=True, help="the contest's directory, on another file system than the data directory")
    a = ap.parse_args(argv)
    arms = [x for x in a.arms.split(",") if x]
    bad = [x for x in arms if x not in ARMS]
    if bad or "io500" not in arms:
        ap.error(f"--arms: {', '.join(bad) or 'io500 missing'}: the arms are {', '.join(ARMS)}, io500 among them (it sizes the others)")
    arms.sort(key=lambda x: x != "io500")         # round 1's first: its counts size the other arms
    if a.ranks_per_host < 1 or a.rounds < 1:
        ap.error("--ranks-per-host and --rounds are at least 1")
    # the arms run in IO500's directory: a path given relative to the caller's is made absolute (a bare name is PATH's)
    a.io500, a.suite, a.aeiou = a.io500.resolve(), a.suite.resolve(), os.path.abspath(a.aeiou)
    a.make, a.mpirun = (os.path.abspath(x) if "/" in x else x for x in (a.make, a.mpirun))
    a.workdir = a.io500                           # IO500 runs where its build is, as its own guide does
    hosts = [h for h in a.hosts.split(",") if h]
    extended = a.mode == "extended"
    rounds, at, datadir = [], None, None
    before = {}
    if threading.current_thread() is threading.main_thread():
        before = {s: signal.signal(s, stop_on) for s in STOPS if signal.getsignal(s) is not signal.SIG_IGN}     # nohup's stays ignored
    try:
        cfg = read_ini(a.config)
        datadir = pathlib.Path(datadir_of(cfg))
        datadir = datadir if datadir.is_absolute() else (a.workdir / datadir)
        a.out.mkdir(parents=True, exist_ok=True)
        a.out = a.out.resolve()
        cannot = unfollowed(cfg, extended, len(hosts) * a.ranks_per_host) if "aeiou" in arms else []
        if cannot:
            cannot.append(f"{a.config}: with the settings above the arms would do different work, a comparison of nothing: "
                          "take them out, or leave the aeiou arm out (--arms io500,io500-unverified)")
        if "aeiou" in arms:
            cannot += aeiou_needs(a, hosts, datadir, cfg, extended)
        preflight(a, hosts, datadir.resolve(), a.out, cannot)
        if short := launches(a, hosts):
            raise Refused(short)
        binaries = {"io500": a.io500 / "io500"}
        if "io500-unverified" in arms:
            binaries["io500-unverified"] = patch_io500(a.io500, a.out / "io500-unverified", a.make)
        counts = None
        for k in range(a.rounds):
            order = arms[k % len(arms):] + arms[:k % len(arms)] if k else arms
            got = {}
            for arm in order:
                print(f"round {k + 1}: {arm}", flush=True)
                at = (k + 1, arm)
                got[arm] = run_arm(a, arm, hosts, a.out / f"round-{k + 1}" / arm, cfg, extended, counts, datadir, binaries)
                if counts is None and arm == "io500":
                    counts = arm_counts(a.out / f"round-{k + 1}" / arm / "results", extended, "aeiou" in arms)
            rounds.append(got)
            write_report(a.out, {"mode": a.mode, "hosts": hosts, "ranks": len(hosts) * a.ranks_per_host, "rounds": len(rounds), "rounds_asked": a.rounds,
                                 "counts": counts, "finished": datetime.datetime.now(datetime.timezone.utc).isoformat()}, rounds, extended)
        print((a.out / "contest.md").read_text())
        return 0
    except (Refused, io500_counts.Refused, OSError) as e:
        print(f"contest.py: {e}", file=sys.stderr)
        if at:
            print(f"contest.py: {stands(len(rounds), at, a.out, datadir)}", file=sys.stderr)
        return 1
    except Stopped as e:
        print(f"contest.py: stopped by {signal.Signals(e.args[0]).name}", file=sys.stderr)
        if at:
            print(f"contest.py: {stands(len(rounds), at, a.out, datadir)}", file=sys.stderr)
        return 128 + e.args[0]
    finally:
        end(STARTED)
        STARTED.clear()
        for s, h in before.items():
            signal.signal(s, h)


if __name__ == "__main__":
    sys.exit(main())
