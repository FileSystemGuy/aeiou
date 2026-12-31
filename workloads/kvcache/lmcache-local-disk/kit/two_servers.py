"""Two LMCache servers on one shared directory (serve_two.sh): the requests of the capture, and the
two traces merged into one timeline (DESIGN_REVIEW.md §3.100, the note "Two servers on one
directory"; brief item 84).

  python two_servers.py scenario 1|2      send the run's requests to the engines on ports 8000 (A) and 8001 (B)
  python two_servers.py merge DIR NAME... DIR/cap-a/trace.txt and DIR/cap-b/trace.txt (aeiou-trace capture's)
                                          and DIR/scenario.log into DIR/merged.txt: the calls on the
                                          directories named NAME (their last path component)

Run 1, the shared directory each server's only adapter: P1 to A; P2 to both at once; P1 to B;
fillers to A, then to B, until each evicts; P1 and P2 to B again, P1 to A again.
Run 2, a private directory before the shared one, B's shared capacity the small one: P1 to A; P2 to
both at once; P1 to B; fillers to B (it evicts what it counts, files A wrote among them); P2 to B
again; fillers to A; P1 to B again (held nowhere by then); P2 to A again.
"""
import collections
import json
import pathlib
import random
import re
import sys
import threading
import time
import urllib.request

A, B = "http://localhost:8000", "http://localhost:8001"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
WORDS = ["river", "stone", "amber", "kite", "lantern", "orbit", "maple", "quartz", "harbor", "velvet"]


def prompt(tag, words=500):
    """A prompt of its own for each tag, the same in every run: about 2,450 tokens, nine chunks of 256."""
    r = random.Random(tag)
    return " ".join(r.choice(WORDS) + str(r.randrange(10000)) for _ in range(words))


def send(base, tag, note):
    body = json.dumps({"model": MODEL, "prompt": prompt(tag), "max_tokens": 1, "temperature": 0}).encode()
    t = time.time()
    with urllib.request.urlopen(urllib.request.Request(base + "/v1/completions", body, {"Content-Type": "application/json"}), timeout=600) as f:
        u = json.load(f)["usage"]
    print("%.3f %s %s -> %s prompt %d cached %s %.2fs" % (t, note, tag, base[-4:], u["prompt_tokens"],
                                                      (u.get("prompt_tokens_details") or {}).get("cached_tokens"), time.time() - t), flush=True)


def step(name):
    print("%.3f STEP %s" % (time.time(), name), flush=True)
    time.sleep(4)


def both(tag):
    failed = []

    def one(base):
        try:
            send(base, tag, "both")
        except Exception as e:                       # the thread's end alone is nobody's: the scenario ends (2026-12-30)
            failed.append("%s to %s: %s" % (tag, base, e))
    ts = [threading.Thread(target=one, args=(x,)) for x in (A, B)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if failed:
        sys.exit("two_servers.py: " + "; ".join(failed))


def fill(base, who, n, gap):
    for i in range(n):
        send(base, "F%s%d" % (who, i), "fill")
        time.sleep(gap)
    time.sleep(6)


def scenario(run):
    step("1 P1 to A"), send(A, "P1", "store")
    step("2 P2 to A and B at once"), both("P2")
    step("3 P1 to B (a chunk A stored)"), send(B, "P1", "foreign")
    if run == 1:
        step("4 fillers to A"), fill(A, "A", 8, 0)
        step("5 fillers to B"), fill(B, "B", 10, 0)
        step("6 P1 to B again"), send(B, "P1", "again")
        step("7 P2 to B again"), send(B, "P2", "again")
        step("8 P1 to A again"), send(A, "P1", "again")
    else:
        step("4 fillers to B"), fill(B, "B", 10, 0.5)
        step("5 P2 to B again"), send(B, "P2", "again"), time.sleep(4)
        step("6 fillers to A"), fill(A, "A", 12, 0.5)
        step("7 P1 to B again"), send(B, "P1", "again"), time.sleep(4)
        step("8 P2 to A again"), send(A, "P2", "again")
    time.sleep(6)
    step("end")


# strace pads a process id to five columns: a container's small ones stand before several spaces
CALL = re.compile(r"(\d+) +(\d+\.\d+) (\w+)\((.*)\) = (-?\d+)(?: (\w+))?")
BEGUN = re.compile(r"(\d+) +(\d+\.\d+) (\w+)\((.*) <unfinished \.\.\.>")
RESUMED = re.compile(r"(\d+) +(\d+\.\d+) <\.\.\. (\w+) resumed>(.*)\) = (-?\d+)(?: (\w+))?")


def merge(run_dir, names):
    """Write run_dir/merged.txt and return the counts by (directory, step, server, call, outcome)."""
    run_dir = pathlib.Path(run_dir)
    under = re.compile(r"/(%s)/([^\">,)]+)" % "|".join(map(re.escape, names)))
    ev = []
    for s in "ab":
        begun, trace, line, calls = {}, run_dir / ("cap-%s" % s) / "trace.txt", "", False
        with open(trace, errors="replace") as f:
            for line in f:
                calls = calls or bool(BEGUN.match(line) or RESUMED.match(line) or CALL.match(line))
                m = BEGUN.match(line)
                if m:
                    if under.search(line):
                        begun[m.group(1)] = (float(m.group(2)), m.group(3), m.group(4))
                    continue
                m = RESUMED.match(line)
                if m:
                    b = begun.pop(m.group(1), None)
                    if b is None:
                        continue
                    t, call, args, ret, err = b[0], b[1], b[2] + m.group(4), m.group(5), m.group(6)
                else:
                    m = under.search(line) and CALL.match(line)
                    if not m:
                        continue
                    t, call, args, ret, err = float(m.group(2)), m.group(3), m.group(4), m.group(5), m.group(6)
                if call != "close":
                    ev.append((t, s.upper(), call, under.findall(args), err or ret, args))
        if line and not calls:
            sys.exit("two_servers.py: %s: no line of it is a call as `strace -f -ttt` writes one" % trace)
    if not ev:
        sys.exit("two_servers.py: %s: no call on a directory named %s in either trace" % (run_dir, " or ".join(names)))
    for line in open(run_dir / "scenario.log"):
        p = line.split(None, 2)
        if len(p) > 2 and p[1] == "STEP":
            ev.append((float(p[0]), "-", "STEP", [], p[2].strip(), ""))
    ev.sort(key=lambda e: e[0])
    ids, counts, cur, out = {}, collections.Counter(), "0", []

    def short(d, n):
        k = ids.setdefault(n.split("@")[-1].replace(".data", "").replace(".tmp", ""), "k%02d" % len(ids))
        return "%s/%s%s" % (d, k, ".tmp" if n.endswith(".tmp") else "")
    for t, s, call, found, res, args in ev:
        if call == "STEP":
            out.append("%.3f ---- %s" % (t, res))
            cur = res.split()[0]
            continue
        seen = []
        for d, n in found:                           # strace -y repeats a descriptor's path
            if short(d, n) not in seen:
                seen.append(short(d, n))
        flags = " " + re.search(r"O_\w+(?:\|O_\w+)*", args).group(0) if call == "openat" else ""
        out.append("%.3f %s %-10s %s%s = %s" % (t, s, call, " ".join(seen), flags, res))
        kind = call + ((":w" if "WRONLY" in flags else ":r") if call == "openat" else "")
        counts[(found[0][0], cur, s, kind, "ENOENT" if res == "ENOENT" else "ok")] += 1
    (run_dir / "merged.txt").write_text("\n".join(out) + "\n")
    return counts


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "scenario" and sys.argv[2] in ("1", "2"):
        scenario(int(sys.argv[2]))
    elif len(sys.argv) > 3 and sys.argv[1] == "merge":
        for k, n in sorted(merge(sys.argv[2], sys.argv[3:]).items()):
            print(*k, n)
    else:
        sys.exit("usage: two_servers.py scenario 1|2 | merge DIR NAME...")
