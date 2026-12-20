"""The KV kit's two steps from a prompt trace to its session trees (brief item 74): a reader a format, writing the
common prompt trace, and the fit, which reads only that."""
from __future__ import annotations

import importlib
import json
import math
import pathlib
import subprocess
import sys

import pytest

KIT = pathlib.Path(__file__).resolve().parent.parent.parent / "workloads" / "kvcache" / "lmcache-local-disk" / "kit"


@pytest.fixture
def kit(monkeypatch):
    monkeypatch.syspath_prepend(str(KIT))
    return importlib.import_module


def _run(script, *args):
    return subprocess.run([sys.executable, str(KIT / script), *map(str, args)], capture_output=True, text=True)


def _q(t, ids, out, dur=2.0, model="m"):
    return {"t": t, "model": model, "in": 64 * len(ids), "out": out, "hash_ids": ids, "api_time": dur, "type": "s"}


def _agentx(tmp_path, sessions):
    p = tmp_path / "traces.jsonl"
    p.write_text("".join(json.dumps({"id": "s%d" % i, "block_size": 64, "hash_id_scope": "local", "requests": r}) + "\n"
                         for i, r in enumerate(sessions)))
    return p


PRE = list(range(10))


def _session(k=0):
    """A main agent of eight requests, a pair of helpers after its second, a sub-agent waited for after its third with a
    helper of its own, a cut, and a sub-agent nobody waits for."""
    own = list(range(100, 160))
    main = [_q(0, PRE + own[:5], 10), _q(10, PRE + own[:10], 20), _q(20, PRE + own[:14], 30)]
    pair = [_q(12.0, [900, 901, 902], 40, 3.0), _q(12.1, [910, 911], 41, 4.0)]
    sub = [_q(23, PRE[:4] + [200, 201], 5, 1.0), _q(25, PRE[:4] + [200, 201, 202], 6, 1.0),
           _q(26.5, [920], 7, 1.0), _q(28, PRE[:4] + [200, 201, 202, 203], 8, 1.0)]
    late = [_q(45, PRE[:4] + [300], 9, 100.0)]
    more = [_q(30, PRE + own[:16], 11), _q(40, PRE + own[:20], 12), _q(50, PRE + [400, 401], 13),
            _q(60, PRE + [400, 401, 402], 14), _q(70, PRE + [400, 401, 402, 403], 15)]
    return main[:2] + pair + main[2:] + [{"type": "subagent", "requests": sub}] + more[:2] + [{"type": "subagent", "requests": late}] + more[2:]


def test_the_agentx_reader_writes_the_common_prompt_trace(tmp_path, kit):
    """One header and a line a request, a session's together and in time order; the nodes the source records, 0 the
    main session's, and no helper found: that is the fit's."""
    out = tmp_path / "trace.jsonl"
    r = _run("read_agentx.py", _agentx(tmp_path, [_session(), [_q(5, [1, 2], 3), _q(1, [1], 2)]]), "-o", out)
    assert r.returncode == 0, r.stderr
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert lines[0]["aeiou_prompt_trace"] == 1 and lines[0]["block_tokens"] == 64
    assert (lines[0]["blocks"], lines[0]["clock"]) == ("session", "session") and lines[0]["source"]["file"] == "traces.jsonl"
    assert lines[3] == {"session": "s0", "node": 0, "parent": None, "start_s": 12.0, "service_s": 3.0, "in_tokens": 192,
                        "out_tokens": 40, "model": "m", "blocks": [900, 901, 902]}
    assert {(x["node"], x["parent"]) for x in lines[1:]} == {(0, None), (1, 0), (2, 0)}
    assert [x["start_s"] for x in lines[1:] if x["session"] == "s1"] == [1, 5]
    head, sessions = kit("prompt_trace").read(out)
    assert head == lines[0] and [(s, len(q)) for s, q in sessions] == [("s0", 15), ("s1", 2)]


def test_the_agentx_reader_keeps_a_nested_sub_agent_s_parent_and_leaves_what_is_not_recorded_null(tmp_path):
    q = _q(0, [1], 2)
    del q["api_time"]
    deep = [q, {"type": "subagent", "requests": [_q(1, [2], 2), {"type": "subagent", "requests": [_q(2, [3], 2)]}]}]
    out = tmp_path / "t.jsonl"
    assert _run("read_agentx.py", _agentx(tmp_path, [deep]), "-o", out).returncode == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()[1:]]
    assert [(x["node"], x["parent"], x["service_s"]) for x in rows] == [(0, None, None), (1, 0, 2.0), (2, 1, 2.0)]


ROW = {"session": "a", "node": 0, "parent": None, "start_s": 0.0, "service_s": 1.0, "in_tokens": 64, "out_tokens": 1, "model": None, "blocks": [1]}
HEAD = {"aeiou_prompt_trace": 1, "source": {}, "block_tokens": 64, "blocks": "session", "clock": "session"}


@pytest.mark.parametrize("head, rows, what", [
    (dict(HEAD, aeiou_prompt_trace=2), [ROW], "line 1: not an aeiou_prompt_trace of version 1"),
    (dict(HEAD, blocks="world"), [ROW], "line 1: blocks is 'world'"),
    (HEAD, [{k: v for k, v in ROW.items() if k != "model"}], "line 2: lacks model"),
    (HEAD, [dict(ROW, extra=1)], "line 2: does not know extra"),
    (HEAD, [dict(ROW, start_s=5.0), ROW], "line 3: starts before the request above it"),
    (HEAD, [ROW, dict(ROW, session="b"), ROW], "line 4: session a again"),
    (HEAD, [dict(ROW, node=1, parent=0)], "line 2: node 1's parent 0 has no request before it"),
    (HEAD, [ROW, dict(ROW, node=1)], "line 3: node 1 has no parent"),
    (HEAD, [dict(ROW, parent=3)], "line 2: node 0 has a parent"),
])
def test_a_prompt_trace_that_breaks_the_format_is_refused_with_its_line(tmp_path, kit, head, rows, what):
    p = tmp_path / "t.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in [head] + rows))
    with pytest.raises(ValueError, match="line") as e:
        list(kit("prompt_trace").read(p)[1])
    assert what in str(e.value)


def _fit(tmp_path, sessions, *more):
    t, out = tmp_path / "trace.jsonl", tmp_path / "trees.json"
    r = _run("read_agentx.py", _agentx(tmp_path, sessions), "-o", t)
    assert r.returncode == 0, r.stderr
    r = _run("trees.py", "fit", t, "-o", out, *more)
    return r, json.loads(out.read_text()) if out.exists() else None


def test_the_fit_keeps_each_tree_s_branches_and_makes_its_detours_helpers(tmp_path):
    """A detour is a child of the node it interrupts; a branch keeps where it starts and which request waits for it."""
    r, f = _fit(tmp_path, [_session(), _session()])
    assert r.returncode == 0, r.stderr
    assert f["aeiou_session_trees"] == 1 and f["main_prefix"] == 10 and len(f["trees"]) == 2
    t = f["trees"][0]
    m, (a, b) = t["main"], t["subs"]
    assert t["id"] == "s0" and t["shared"] == 4
    assert (m["requests"], m["first"], m["kept"]) == (8, 15, 10)              # the pair is no request of the main agent's
    assert (a["requests"], a["first"], a["kept"], a["at"], a["join"], a["delay"]) == (3, 6, 4, 2, 3, 1.0)
    assert (b["requests"], b["at"], b["join"]) == (1, 4, None)               # it ends long after the next request
    assert (m["helpers"], a["helpers"], b["helpers"]) == (1, 1, 0)           # groups: the pair is one
    pair = next(g for g in f["helpers"]["main"] if len(g) == 2)
    assert [(h["requests"], h["first"], h["join"]) for h in pair] == [(1, 3, True), (1, 2, True)]
    assert [h["delay"] for h in pair] == [0.0, pytest.approx(0.1)]


def test_the_fit_keeps_a_node_s_irregular_steps_and_its_traits(tmp_path):
    """The cut at the sixth request keeps the main agent's prefix; the plain steps leave their growth alone."""
    _, f = _fit(tmp_path, [_session(), _session()])
    m = f["trees"][0]["main"]
    assert m["units"] == [[["a", 1, 0.333, 2]]]                               # 10 of its 30 blocks kept, 2 new
    assert m["second"] == [1]                                                 # one plain step
    assert m["growth"] == pytest.approx((5 + 4 + 2 + 4 + 1 + 1) / 6, abs=1e-3)
    mean, sd, lo, hi = m["reply"]
    assert lo <= mean <= hi and sd > 0
    assert math.exp(m["reply0"] + f["opening"]["main"]["reply"][0]) == pytest.approx(10, rel=0.01)   # the first reply, at its place
    assert set(f["shapes"]) == {"main", "sub", "helper"} and f["pos_edges"][0] == 1


def test_the_fit_takes_a_half_and_refuses_what_it_cannot_fit(tmp_path):
    r, f = _fit(tmp_path, [_session(), _session(), _session()], "--half", "odd")
    assert r.returncode == 0 and [t["id"] for t in f["trees"]] == ["s1"]
    (tmp_path / "trees.json").unlink()
    bad = _session()
    del bad[0]["api_time"]
    r, f = _fit(tmp_path, [bad])
    assert r.returncode != 0 and f is None and "session s0: a request without service_s" in r.stderr
    deep = [_q(0, [1], 2), {"type": "subagent", "requests": [_q(1, [2], 2), {"type": "subagent", "requests": [_q(2, [3], 2)]}]}]
    r, f = _fit(tmp_path, [deep])
    assert r.returncode != 0 and "session s0: node 2 is a sub-agent's sub-agent" in r.stderr


def test_the_fit_says_how_large_it_is(tmp_path):
    r, f = _fit(tmp_path, [_session()])
    assert "1 trees, 2 sub-agents, 2 helper groups" in r.stdout and "numbers" in r.stdout


def test_a_table_of_shares_keeps_the_growth_s_mean(kit):
    """The shares are each its middle value; a long tail's mean is put back, since a context's length is its growth's sum."""
    trees = kit("trees")
    v = [1.0] * 990 + [100.0] * 10
    assert len(trees.shares(v)) == 101 and trees.shares([3, 1, 2]) == [1, 2, 3]
    assert sum(trees.level(trees.shares(v), v)) / 101 == pytest.approx(sum(v) / len(v))
    assert trees.level([0.0], [0.0]) == [0.0]


def test_a_unit_s_plain_steps_are_a_count(kit):
    """Inside a unit too: their growth is drawn, so their own is not kept."""
    e = ["e", 1, 0, 7]
    assert kit("trees").counted([["a", 1, 0.5, 3], e, e, ["e", 3, 0, 2], e]) == [["a", 1, 0.5, 3], 2, ["e", 3, 0, 2], 1]


def test_a_prompt_that_starts_over_from_the_shared_prefix_is_a_step_of_its_own(kit):
    """`s`: more of the shared prefix than of anything sent; a return two requests back keeps the step between in its unit."""
    steps = kit("trees").steps
    assert steps([[1, 2, 9], PRE + [50]], PRE) == [[["s", 1, 10, 1]]]
    a = [1, 2, 3, 4, 5]
    assert steps([a, a[:1] + [8, 9], a + [6, 7]], []) == [[["a", 1, 0.2, 2], ["e", 2, 0, 2]]]


def test_lanes_make_the_next_request_wait_for_a_helper_it_did_not_overlap(kit):
    """The corpus side of the comparison: the pair's two lanes wait on the request before them, the next on it and both."""
    trees = kit("trees")
    flat = [(0, q) for q in _session() if q["type"] == "s"]
    fl, parent = trees.tree_lanes([(-1, dict(q)) for _, q in flat], [], PRE)
    h = sorted(parent)
    assert [parent[g] for g in h] == [-1, -1] and [g for g, _ in fl[:5]] == [-1, -1, h[0], h[1], -1]
    assert [q["after"] for _, q in fl[2:5]] == [[(1, 0.0)], [(1, pytest.approx(0.1))], [(1, 8.0), (2, 5.0), (3, pytest.approx(3.9))]]
    assert [q["kept"] for _, q in fl[2:5]] == [0, 0, 20]
