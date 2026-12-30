"""The common prompt trace, version 1 (brief items 74 and 96; DESIGN_REVIEW.md §3.100, "Item 74: a session drawn as
a tree of the corpus"): what an agent framework sent its LLM, request by request, whatever recorded it.

A reader (`read_agentx.py` is the first), one a source's format, knows that source's fields, clock, and units and
writes this; what reads it (`trees.py`) knows no source. JSON Lines. The first line is the header:

  aeiou_prompt_trace  1
  source              what the trace is of, the reader's to fill
  block_tokens        the tokens a prompt block holds (the last block of a prompt may hold fewer)
  blocks, clock       `session` or `trace`: where a block id, and a time, mean the same thing

then a line a request, a session's together and in time order:

  session             the session's name
  node, parent        the agent's: 0 the main session, its parent null; a sub-agent's number and its parent's
  start_s, service_s  when the request was sent, and how long until its answer was whole
  in_tokens, out_tokens, model
  blocks              the prompt's block ids: two prompts share their leading blocks as far as their ids agree

A key is always there. What a source does not record is null (`session`, `node`, and `start_s` cannot be), never a
reader's guess; a request a reader could not place is the reader's to refuse.
"""
import json

VERSION = 1
KEYS = ("session", "node", "parent", "start_s", "service_s", "in_tokens", "out_tokens", "model", "blocks")


def header(source, block_tokens, blocks="session", clock="session"):
    return {"aeiou_prompt_trace": VERSION, "source": source, "block_tokens": block_tokens, "blocks": blocks, "clock": clock}


def _head(line):
    h = json.loads(line or "null")
    if not isinstance(h, dict) or h.get("aeiou_prompt_trace") != VERSION:
        raise ValueError("line 1: not an aeiou_prompt_trace of version %d" % VERSION)
    for k in ("blocks", "clock"):
        if h.get(k) not in ("session", "trace"):
            raise ValueError("line 1: %s is %r, not 'session' or 'trace'" % (k, h.get(k)))
    return h


def _check(n, q, rows):
    """Refuses request `q`, of line `n`, unless it follows its session's `rows`."""
    for what, keys in (("lacks", [k for k in KEYS if k not in q]), ("does not know", [k for k in q if k not in KEYS])):
        if keys:
            raise ValueError("line %d: %s %s" % (n, what, ", ".join(keys)))
    for k in ("session", "node", "start_s"):         # what the format says cannot be null
        if q[k] is None:
            raise ValueError("line %d: %s is null" % (n, k))
    node, parent = q["node"], q["parent"]
    if rows and q["start_s"] < rows[-1]["start_s"]:
        raise ValueError("line %d: starts before the request above it" % n)
    if node == 0 and parent is not None:
        raise ValueError("line %d: node 0 has a parent" % n)
    if node != 0 and parent is None:
        raise ValueError("line %d: node %d has no parent" % (n, node))
    if node != 0 and not any(r["node"] == parent for r in rows):
        raise ValueError("line %d: node %d's parent %d has no request before it" % (n, node, parent))


def scan(path):
    """Each session of the trace as (its name, its first line's offset, its requests), every line checked."""
    with open(path, "rb") as f:
        line = f.readline()
        _head(line)
        at, n, seen, rows, begin = len(line), 1, set(), [], 0
        for line in f:
            n += 1
            q = json.loads(line)
            if rows and q.get("session") != rows[0]["session"]:
                yield rows[0]["session"], begin, rows
                rows = []
            _check(n, q, rows)
            if not rows:
                if q["session"] in seen:
                    raise ValueError("line %d: session %s again, its requests not together" % (n, q["session"]))
                seen.add(q["session"])
                begin = at
            rows.append(q)
            at += len(line)
        if rows:
            yield rows[0]["session"], begin, rows


def read(path):
    """The header, and each session as (its name, its requests)."""
    with open(path, "rb") as f:
        h = _head(f.readline())
    return h, ((s, rows) for s, _, rows in scan(path))


def session(path, at):
    """The requests of the session that begins at offset `at` (`scan`'s)."""
    rows = []
    with open(path, "rb") as f:
        f.seek(at)
        for line in f:
            q = json.loads(line)
            if rows and q["session"] != rows[0]["session"]:
                break
            rows.append(q)
    return rows
