"""The timing of an agentic coding session from the tool's own transcripts: the human's think time,
each tool's time, the model requests a human turn takes, and a turn's length (DESIGN_REVIEW.md
§3.100, the note "Load points and the SLA, under debate"; 2026-12-03). For the KV generator's
session, turn, and step distributions: the AgentX corpus has the gaps between a session's requests
but not which of them a human made, and these transcripts mark it.

    python cc_timing.py [PATH]... -o cc.timing.json

PATH is a transcript (`*.jsonl`) or a directory searched for them, Claude Code's
`~/.claude/projects` when none is given. What it reads of each line: its type, timestamp, and
whether it is a sub-agent's; a message's id and stop reason, the types of its blocks, a tool call's
id and name, a tool result's id; a human input's `promptSource` and `turnOrigin`, and whether it is a compaction's summary; a turn's
`durationMs`. It never reads the text of a message, a tool's input, or a tool's output.

What it writes: counts, and for each quantity its number, quantiles, and a histogram in quarter
decades of seconds; tool times by tool name, every MCP server's tools as `mcp` (their names say
what services a user has). No text, no path, no date, no session id. Review the file before
sharing it.

The quantities, on the main agent's lines (a sub-agent's are skipped, and a file without a message of a
main agent's is no session):
  think_s          a typed input's time after the agent's answer (`end_turn`); an input queued
                   while the agent worked has none, nor a second typed before any reply
  tool_s           a tool call's time, from the call to its result; AskUserQuestion apart, as
  human_in_turn_s  the human's time inside a turn, answering the agent
  steps_per_turn   the model requests from a human input to the next input of any kind; a compaction's
                   summary, inside a turn, is none
  turn_s           the tool's own `turn_duration`, from an input to the answer
  request_s        a model request, from the line before it to its last line
"""
import argparse
import datetime
import json
import math
import pathlib
import sys

QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)
HUMAN = ("typed", "suggestion_accepted", "queued")
ASKS = ("AskUserQuestion",)


def transcripts(paths):
    """Every `*.jsonl` file under the paths, in order."""
    out = []
    for p in map(pathlib.Path, paths):
        out += sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
    return out


def _seconds(stamp):
    return datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def _lines(path):
    """The main agent's lines of one transcript that carry a time, in time order."""
    out = []
    with open(path) as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict) and not d.get("isSidechain") and "timestamp" in d:
                out.append((_seconds(d["timestamp"]), d))
    out.sort(key=lambda e: e[0])
    return out


def _blocks(d):
    m = d.get("message")
    c = m.get("content") if isinstance(m, dict) else None
    return [b for b in c if isinstance(b, dict)] if isinstance(c, list) else []


def measure(paths):
    m = {"sessions": 0, "human_inputs": 0, "queued": 0, "think_s": [], "tool_s_by_tool": {},
         "human_in_turn_s": [], "steps_per_turn": [], "turn_s": [], "request_s": []}
    for path in paths:
        lines = _lines(path)
        if not any(d.get("type") in ("user", "assistant") for _, d in lines):      # a sub-agent's file has lines of other types unmarked
            continue
        m["sessions"] += 1
        calls, starts, ends = {}, {}, {}
        answered, prev, steps = None, None, None
        for t, d in lines:
            kind = d.get("type")
            if kind == "system" and d.get("subtype") == "turn_duration" and d.get("durationMs") is not None:
                m["turn_s"].append(d["durationMs"] / 1000)
            elif kind == "assistant":
                mid = (d.get("message") or {}).get("id")
                if mid not in starts:
                    starts[mid] = prev
                    if steps is not None:
                        steps += 1
                ends[mid] = t
                for b in _blocks(d):
                    if b.get("type") == "tool_use":
                        calls[b.get("id")] = (t, b.get("name") or "")
                answered = t if (d.get("message") or {}).get("stop_reason") == "end_turn" else None
            elif kind == "user":
                if d.get("turnOrigin") is not None and not d.get("isCompactSummary"):   # a summary may repeat its turn's origin
                    if steps is not None:
                        m["steps_per_turn"].append(steps)
                    steps = None
                    if d.get("turnOrigin") == "human" and d.get("promptSource") in HUMAN:
                        m["human_inputs"] += 1
                        steps = 0
                        if d.get("promptSource") == "queued":
                            m["queued"] += 1
                        elif answered is not None:
                            m["think_s"].append(t - answered)
                        answered = None                # answered: the next input's think time is after the next answer
                for b in _blocks(d):
                    if b.get("type") == "tool_result" and b.get("tool_use_id") in calls:
                        t0, name = calls.pop(b.get("tool_use_id"))
                        if name in ASKS:
                            m["human_in_turn_s"].append(t - t0)
                        else:
                            name = "mcp" if name.startswith("mcp__") else name
                            m["tool_s_by_tool"].setdefault(name, []).append(t - t0)
                prev = t
        if steps is not None:
            m["steps_per_turn"].append(steps)
        m["request_s"] += [ends[k] - s for k, s in starts.items() if s is not None]
    return m


def _summary(values):
    v = sorted(values)
    hist = {}
    for x in v:
        key = "<=0" if x <= 0 else "%.3g" % 10 ** (math.floor(math.log10(x) * 4) / 4)
        hist[key] = hist.get(key, 0) + 1
    return {"n": len(v), "quantiles": {str(q): round(v[int(q * (len(v) - 1))], 3) for q in QUANTILES} if v else {},
            "log_hist": hist}


def report(m):
    tools = [x for v in m["tool_s_by_tool"].values() for x in v]
    return {"cc_timing": 1, "sessions": m["sessions"], "human_inputs": m["human_inputs"], "queued": m["queued"],
            "think_s": _summary(m["think_s"]), "tool_s": _summary(tools),
            "tool_s_by_tool": {k: _summary(v) for k, v in sorted(m["tool_s_by_tool"].items())},
            "human_in_turn_s": _summary(m["human_in_turn_s"]), "steps_per_turn": _summary(m["steps_per_turn"]),
            "turn_s": _summary(m["turn_s"]), "request_s": _summary(m["request_s"])}


def main():
    ap = argparse.ArgumentParser(prog="cc_timing.py", description="Timings of agentic coding sessions from their transcripts.")
    ap.add_argument("paths", nargs="*", help="transcripts or directories (default ~/.claude/projects)")
    ap.add_argument("-o", dest="out", required=True, help="the JSON file written")
    a = ap.parse_args()
    paths = a.paths or [pathlib.Path.home() / ".claude" / "projects"]
    for p in paths:
        if not pathlib.Path(p).exists():
            ap.exit(2, "cc_timing.py: %s: no such file or directory\n" % p)
    r = report(measure(transcripts(paths)))
    pathlib.Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    print("%d sessions, %d human inputs, %d tool calls: %s" % (r["sessions"], r["human_inputs"], r["tool_s"]["n"], a.out))


if __name__ == "__main__":
    main()
