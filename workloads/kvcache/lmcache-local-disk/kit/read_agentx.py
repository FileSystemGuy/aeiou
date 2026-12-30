"""Reads the AgentX corpus (`semianalysisai/cc-traces-062126`'s `traces.jsonl`, a session a line, its sub-agents
nested among the main agent's requests) and writes the common prompt trace (`prompt_trace.py`):

  python3 read_agentx.py traces.jsonl -o trace.jsonl

The only file of the kit's new path that knows the corpus's fields (brief items 74 and 96). It writes the nodes the
corpus records, the main agent 0 and each sub-agent in the order met, a sub-agent inside another its child; a side
request of the framework's is not marked in the corpus, so it stays its agent's here (`trees.py` finds those).
"""
import argparse
import json
import pathlib

import prompt_trace


def requests(items, node=0, parent=None, count=None):
    """(node, parent, request) of every model request under `items`, unsorted."""
    count = count if count is not None else [0]
    for r in items:
        if r.get("type") == "subagent":
            count[0] += 1
            yield from requests(r["requests"], count[0], node, count)
        else:
            yield node, parent, r


def convert(path, out):
    """Writes `out`, whole or not at all: OUT.part until the last session is read. (sessions, requests)."""
    part = pathlib.Path(str(out) + ".part")
    try:
        got = _convert(path, part)
        part.replace(out)
        return got
    finally:
        part.unlink(missing_ok=True)


def _sessions(f, path):
    for i, line in enumerate(f):
        try:
            s = json.loads(line)
            s["hash_id_scope"], s["block_size"], s["requests"]
        except (ValueError, KeyError, TypeError) as e:
            raise SystemExit("read_agentx.py: %s:%d: not a session of the corpus (%s: %s): is the file whole?" % (path, i + 1, type(e).__name__, e))
        yield i, s


def _convert(path, out):
    sessions = total = 0
    head = None
    with open(path) as f, open(out, "w") as o:
        for i, s in _sessions(f, path):
            scope = {"local": "session", "global": "trace"}[s["hash_id_scope"]]
            h = prompt_trace.header({"file": pathlib.Path(path).name, "reader": "read_agentx.py"}, s["block_size"], scope)
            if head is None:
                head = h
                o.write(json.dumps(h) + "\n")
            elif h != head:
                raise SystemExit("read_agentx.py: session %s: its block size or scope is not the first session's" % s.get("id", i))
            for node, parent, r in sorted(requests(s["requests"]), key=lambda x: x[2]["t"]):
                total += 1
                o.write(json.dumps({"session": s.get("id", str(i)), "node": node, "parent": parent, "start_s": r["t"],
                                    "service_s": r.get("api_time"), "in_tokens": r.get("in"), "out_tokens": r.get("out"),
                                    "model": r.get("model"), "blocks": r.get("hash_ids")}, separators=(",", ":")) + "\n")
            sessions += 1
    if not sessions:
        raise SystemExit("read_agentx.py: %s: no session in it" % path)
    return sessions, total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("traces")
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()
    print("%d sessions, %d requests" % convert(a.traces, a.out))


if __name__ == "__main__":
    main()
