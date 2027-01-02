"""The KV kit's two steps from a prompt trace to its session trees (brief item 74): a reader a format, writing the
common prompt trace, and the fit, which reads only that."""
from __future__ import annotations

import importlib
import json
import math
import os
import pathlib
import shlex
import shutil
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


@pytest.mark.parametrize("tail, said", [('{"id": "s2", "requests": [{"t"', "traces.jsonl:3: "), ('{"id": "s2", "requests": []}\n', "traces.jsonl:3: "),
                                        (None, "traces.jsonl: no session")])
def test_the_agentx_reader_stopped_part_way_leaves_no_trace_to_fit(tmp_path, tail, said):
    """A download cut short left the sessions before the cut under the output's name, which `trees.py fit` took for the
    corpus (RC5): the file is there whole or not at all, one of before kept, and the line that does not read is named."""
    corpus, out = _agentx(tmp_path, [_session(), _session()] if tail else []), tmp_path / "trace.jsonl"
    with open(corpus, "a") as f:
        f.write(tail or "")
    out.write_text("before")
    r = _run("read_agentx.py", corpus, "-o", out)
    assert r.returncode == 1 and said in r.stderr and "Traceback" not in r.stderr, r.stderr
    assert out.read_text() == "before" and sorted(p.name for p in tmp_path.iterdir()) == ["trace.jsonl", "traces.jsonl"]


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
    (HEAD, [dict(ROW, start_s=None)], "line 2: start_s is null"),
    (HEAD, [ROW, dict(ROW, node=None)], "line 3: node is null"),
    (HEAD, [dict(ROW, session=None)], "line 2: session is null"),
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
    r = _run("trees.py", "fit", t, "-o", out, *(() if "--main-prefix" in more else ("--main-prefix", len(PRE))), *more)
    return r, json.loads(out.read_text()) if out.exists() else None


@pytest.mark.parametrize("tokens", [16, 256, None])
def test_a_fit_of_blocks_other_than_64_tokens_is_refused(tmp_path, tokens):
    """The abstracts make a chunk of four blocks whatever a block holds, so a fit of 256-token blocks planned a quarter of the
    writes and none of the reads, with no word (RC9): refused where the fit is made, and the fit of before kept."""
    t, out = tmp_path / "trace.jsonl", tmp_path / "trees.json"
    t.write_text("".join(json.dumps(x) + "\n" for x in [dict(HEAD, block_tokens=tokens), ROW]))
    out.write_text("before")
    r = _run("trees.py", "fit", t, "-o", out)
    assert r.returncode == 1 and r.stderr == f"trees.py: {t}: its blocks are of {tokens} tokens, and the kit replays blocks of 64\n", r.stderr
    assert out.read_text() == "before"


def test_a_trace_whose_block_ids_hold_over_all_its_sessions_is_refused(tmp_path):
    """Ids that mean one thing in every session say what the sessions share, and the kit keys a block by its session: a system prompt
    they all begin with, that no agent went back to, was planned stored once a session, and the check agreed (RC10). `session` is fitted as before."""
    t, out, params = tmp_path / "t.jsonl", tmp_path / "trees.json", KIT.parent / "cases" / "agentx-tiered" / "params.json"
    rows = [dict(ROW, session=s, blocks=[1, 2]) for s in "ab"]
    t.write_text("".join(json.dumps(x) + "\n" for x in [dict(HEAD, blocks="trace"), *rows]))
    out.write_text("before")
    for r in (_run("trees.py", "fit", t, "-o", out), _run("heldout.py", "point", "--trace", t, "--params", params, "--seed", 1)):
        assert r.returncode == 1 and f"{t}: its block ids hold over the whole trace" in r.stderr and 'blocks "session"' in r.stderr, r.stderr
    assert out.read_text() == "before"
    t.write_text("".join(json.dumps(x) + "\n" for x in [HEAD, *rows]))
    r = _run("trees.py", "fit", t, "-o", out, "--main-prefix", 1)
    assert r.returncode == 0 and "2 trees" in r.stdout, r.stderr
    raw = _agentx(tmp_path, [_session(), _session()])                     # the scripts that read the corpus's own file
    how = (("agentx.py", "fit"), ("agentx.py", "reference"), ("agentx.py", "sessions"))
    of = lambda h: (*h, raw, "-o", tmp_path / "o.json", "--main-prefix", 10)
    for h in how:
        r = _run(*of(h))
        assert "block ids" not in r.stderr and (r.returncode == 0 or "no request" in r.stderr), (h, r.stderr)
    within = _run("prefix_source.py", raw)
    raw.write_text(raw.read_text().replace('"local"', '"global"'))
    for h in how:
        r = _run(*of(h))
        assert r.returncode == 1 and r.stderr.startswith(f"{raw}: its block ids hold over the whole trace") and "Traceback" not in r.stderr, (h, r.stderr)
    r = _run("prefix_source.py", raw)                                     # it looks within a session only: the scope is nothing to it
    assert r.returncode == 0 and r.stdout == within.stdout and "sessions 2" in r.stdout, r.stderr


def _cutting(k, *kept):
    """A main agent over a document of 40 blocks of its own after PRE, 5 blocks a prompt, cut to each length of `kept` in turn."""
    own, h, v = iter(range(10000 * k, 10000 * k + 10000)), PRE, []
    for n in (None,) + kept:
        h = h[:n] if n else h
        h = h + [next(own) for _ in range(45 if len(h) < 50 else 5)]
        v.append(_q(10 * len(v), h, 10))
    return v


def _asked(r, command):
    """The rows of the list with which the run `r` of `command` stopped to ask for `--main-prefix`, the command to give in its place last."""
    assert r.returncode == 2 and r.stdout == "" and "error: --main-prefix BLOCKS is needed" in r.stderr and "Traceback" not in r.stderr, r.stderr
    rows = [line.split() for line in r.stderr.split("sessions\n", 1)[-1].split("\n\n")[0].splitlines()] if "Likeliest" in r.stderr else []
    assert r.stderr.splitlines()[-1] == "  " + shlex.join([sys.executable, str(KIT / command[0]), *map(str, command[1:]), "--main-prefix", "N"]), r.stderr
    return rows


@pytest.mark.parametrize("sessions, rows, none", [
    ([_cutting(1, 10, 52)] + [_cutting(k, 10) for k in range(2, 6)], [["10", "640", "5", "5"], ["52", "3328", "1", "1"]], False),
    ([_cutting(k, 10) for k in range(1, 9)], [["10", "640", "8", "8"]], False),       # shown as plainly as can be, and asked all the same
    ([_cutting(1, 10)], [["10", "640", "1", "1"]], False),                             # one session: the generator draws many of it
    ([_cutting(1), _cutting(2)], [], True),
])
def test_every_command_without_the_main_prefix_stops_and_asks(tmp_path, sessions, rows, none):
    """The length was guessed by a rule changed four times, each change a bug (RC11, RC12), since no trace of ids that are each session's own
    tells it: a command that uses it and is not given it stops before any output, says why, lists the likeliest, and gives the command to run."""
    raw, t, out, pf = _agentx(tmp_path, sessions), tmp_path / "trace.jsonl", tmp_path / "o ut.json", tmp_path / "p.json"
    assert _run("read_agentx.py", raw, "-o", t).returncode == 0
    pf.write_text(json.dumps({"params": {k: {"default": v} for k, v in POINT.items()}}))
    before = sorted(tmp_path.iterdir())
    for command in (("trees.py", "fit", t, "-o", out), ("agentx.py", "fit", raw, "-o", out), ("agentx.py", "sessions", raw, "-o", out),
                    ("agentx.py", "holds", raw, "--replay", "no.log", "no.serve", "-o", out), ("replay_agentx.py", raw, "--url", "http://127.0.0.1:1"),
                    ("heldout.py", "replay", t, "--whole", "--seed", 1), ("heldout.py", "replay", t, "--half", "odd", "--seed", 1),
                    ("heldout.py", "point", "--trace", t, "--params", pf, "--seed", 1),
                    ("b200_load.py", "run", "--trace", t, "--params", pf, "--seed", 1, "-o", out)):
        r = _run(*command)
        assert _asked(r, command) == rows and ("No main agent in this trace cut a prompt short" in r.stderr) == none, (command, r.stderr)
        assert sorted(tmp_path.iterdir()) == before, command


def test_a_trace_with_no_main_agent_is_not_asked_about(tmp_path):
    """No session has a prompt a shared one could start: no length changes anything, and what the trace lacks is said as before."""
    raw = _agentx(tmp_path, [[{"type": "subagent", "requests": [_q(0, [1, 2], 3), _q(5, [1, 2, 3], 3)]}]])
    r = _run("agentx.py", "fit", raw, "-o", tmp_path / "o.json")
    assert "--main-prefix" not in r.stderr and "main prefix 0 blocks" in r.stderr, r.stderr


def test_heldout_takes_the_length_its_fits_record(tmp_path):
    """`replay --fit` and `check`: the fits state it, when they agree."""
    sessions = [_cutting(k, 10, 52) for k in range(1, 5)]
    _, f = _fit(tmp_path, sessions, "--main-prefix", 12)
    t, a, b, out = tmp_path / "trace.jsonl", tmp_path / "trees.json", tmp_path / "b.json", tmp_path / "rows.jsonl"
    small = ("--streams", 2, "--slots", 1)
    r = _run("heldout.py", "replay", t, "--fit", a, "--seed", 1, *small)
    assert r.returncode == 0 and r.stderr == "heldout.py: main prefix 12 blocks, the fit's: shared by every session with a prompt that long\n", r.stderr
    assert r.stdout == _run("heldout.py", "replay", t, "--fit", a, "--seed", 1, *small, "--main-prefix", 12).stdout
    b.write_text(json.dumps(dict(f, main_prefix=0)))
    check = lambda odd, *more: _run("heldout.py", "check", t, "--even", a, "--odd", odd, "--seeds", 1, "--jobs", 1, *small, "-o", out, *more)
    r = check(b)
    assert r.returncode == 2 and "made with main prefixes of 0 and 12 blocks" in r.stderr and not out.exists(), r.stderr
    assert check(b, "--main-prefix", 12).returncode == 0
    r = check(a)
    assert r.returncode == 0 and "main prefix 12 blocks, the fit's" in r.stderr, r.stderr


def _cut_to(*lengths, first=60, pad=0):
    """A session's main-agent prompts, each keeping a length of `lengths` of the one before it and ending in blocks of its own; `first`, the
    first prompt's blocks; `pad`, 1 for a first request of another kind (a title's), of 5 blocks."""
    own = iter(range(10**6)); new = lambda n: [next(own) for _ in range(n)]
    h, v = new(first), [new(5)] * pad
    v.append(h)
    for n in lengths:
        h = h + new(max(0, n + 2 - len(h)))             # what the conversation grew by before the cut
        v += [h, h[:n] + new(20)]
        h = v[-1]
    return [(-1, {"hash_ids": h, "model": "m"}) for h in v]


def _rag(prefix, turns, docs=20, pad=0):
    """A chat whose every prompt is the system prompt (`prefix` blocks), the history (`turns`, each turn's blocks), and this turn's documents, which
    the next prompt does not keep; the documents' blocks end each prompt."""
    own = iter(range(10**6)); new = lambda n: [next(own) for _ in range(n)]
    h, v = new(prefix), [new(5)] * pad
    for n in turns:
        v.append(h + new(docs))
        h = h + new(n)
    return [(-1, {"hash_ids": h, "model": "m"}) for h in v]


_SHORT = [_rag(46, (2 + i % 2, 2, 3)) for i in range(12)]                     # 46 in all 12, then 48 or 49 in 6 each
_EDITS = [_cut_to(70 + 3 * i, 90 + 5 * i) for i in range(20)]                 # an edited message keeps a length of its own


@pytest.mark.parametrize("shared, shown, sessions", [
    # a system prompt, its blocks known, that the cuts show
    (46, True, _SHORT),                                                         # RC12: 0 until then, as 48 had half the sessions of 46
    (46, True, [_rag(46, (2,) * 6) for _ in range(12)]),                        # lengths all alike: 46, 48, 50, 52, and 54 in all 12
    (46, True, _SHORT + _EDITS),                                                # in 12 of 32 sessions, among chats with edits
    (46, True, [_rag(46, (2 + i % 2, 2, 3), docs=4) for i in range(12)]),       # documents shorter than the history becomes
    (46, True, [_rag(46, (2 + i % 2, 2, 3), pad=1) for i in range(12)]),        # a title asked first
    (46, True, [_rag(46, (4 + i, 9)) for i in range(12)]),                      # answers of many lengths: v0.10.8 had it
    (10, True, [_cut_to(10)] * 8),                                              # v0.10.7 had it, RC11's first rule not
    (10, True, [_cut_to(10)] * 8 + _EDITS),
    (10, True, [_cut_to(10, pad=1)] * 8),
    (10, True, [_cut_to(10)] * 8 + [_cut_to(*[52] * 15)]),                      # one user's retries beside it
    (500, True, [_cut_to(500, first=560)] * 9 + [_cut_to(*[620] * 60, first=625), _cut_to(620, first=625)]),         # a project's own 120 after it, in 2 sessions
    (511, True, [_cut_to(*[511] * 133, *[590] * 18, first=620), _cut_to(511, 50, 50, first=620)]                     # the corpus's: 134 cuts in 2 sessions
     + [_cut_to(n, first=700) for n in [682, 82] * 5 + [451, 537, 577] * 4] + [_cut_to(701 + i, first=700) for i in range(291)]),
    (46, True, [_cut_to(46)] * 7 + [_cut_to(*[n for n in (59, 72, 86, 101, 117) for _ in range(10)], 46)]),      # one session's retries at five places, each more cuts than the prompt's 8
    (46, True, [_cut_to(46)] * 11 + [_cut_to(*[n for n in (59, 72, 86, 101, 117, 130) for _ in range(15)], 46)]),
    # nothing shared, or few cuts that show it
    (0, False, _EDITS), (0, False, _EDITS + [_cut_to(*[52] * 15)]), (0, False, [_cut_to()] * 20),
    (0, False, [_rag(0, (16,) * n) for n in range(2, 9)]),                        # no system prompt, turns all of one length: their own first turn is no prefix
    (0, False, [_cut_to((500, 200)[i % 2], first=560) for i in range(20)]),       # two prompts, half and half
    (10, True, [_cut_to(10)] * 3),                                               # under 4 sessions
    (10, True, [_cut_to(10 + i, first=60) for i in range(20)]),                  # a compaction that keeps some of the conversation too
    (46, False, [(lambda v: v[:1] + [(-1, {"hash_ids": [10**7 + i], "model": "m"})] + v[1:])(_rag(46, (2 + i % 2, 2, 3))) for i in range(12)]),  # a title asked after turn 1: no cut to 46 left
    # what the trace shows wrongly, or not at all: why the length is asked for and not taken from the list
    (0, False, [_cut_to(500, 500, first=520)] * 20),                            # a document of one size a session, asked about again and again
    (46, False, [_rag(56, (2 + i % 2, 2, 3)) for i in range(12)]),               # 10 blocks of a user's own after the 46, in every session
    (500, True, [_cut_to(620, first=640)] * 9 + [_cut_to(500, first=560)] * 3),      # most sessions one project's
    (300, True, [_cut_to(40, 300, first=320)] * 20),                            # every session's tools change once at 40, and it goes back to the new 300: 40 is shared, and short
    (8, False, [_cut_to(72)] * 4 + [_cut_to()] * 60),                            # one edited session resumed under 4 ids
])
def test_the_likeliest_lengths_hold_the_true_one_of_every_shape_known(kit, shared, shown, sessions):
    """The shapes of two rounds' reviews, `shared` the truth of each and `shown` whether a cut keeps it: the rule that chose one length was
    changed four times and had some of these wrong each time, so the kit lists the likeliest and asks. In each of these a true length that a cut shows is listed, which
    no order promises of every trace: by cuts alone one session's retries filled the list."""
    agentx, kept = kit("agentx"), {}
    for s in sessions:
        agentx.cuts(s, kept)
    assert (shared in kept) == shown
    assert not shown or shared in [x[0] for x in agentx.likely(kept)[:agentx.LISTED]], agentx.likely(kept)


def test_a_main_prefix_given_is_the_fit_s_and_the_trace_s(tmp_path, kit):
    """`--main-prefix`: the prompt the sessions share is stated, kept in the fit, and given to `heldout.py --trace` the same."""
    r, f = _fit(tmp_path, [_cutting(1, 10), _cutting(2)], "--main-prefix", 10)
    assert r.returncode == 0 and "main prefix 10 blocks, given: shared by every session" in r.stdout and f["main_prefix"] == 10 == f["trees"][1]["main"]["kept"]
    assert _fit(tmp_path, [_cutting(1, 10), _cutting(2)], "--main-prefix", 0)[1]["main_prefix"] == 0
    assert _fit(tmp_path, [_cutting(1)], "--main-prefix", -1)[0].returncode == 2
    r = _fit(tmp_path, [_cutting(1)], "--main-prefix", "x")[0]
    assert r.returncode == 2 and "argument --main-prefix: 'x' is not a count of blocks, 0 or more" in r.stderr
    r = _fit(tmp_path, [_cutting(1)], "--main-prefix", 100000)[0]                                # tokens for blocks
    assert r.returncode == 0 and "100000 blocks, given, is longer than every prompt (the longest 55)" in r.stdout and "shared" not in r.stdout
    pf = tmp_path / "p.json"
    pf.write_text(json.dumps({"params": {k: {"default": v} for k, v in dict(POINT, g1_bytes=200 * 64 * 4, g2_bytes=1000, warmup_s=1).items()}}))
    point = lambda *a: _run("heldout.py", "point", *a, "--params", pf, "--seed", 1)
    _fit(tmp_path, [_cutting(k) for k in range(1, 7)])
    own, given = (point("--trace", tmp_path / "trace.jsonl", *a) for a in (("--main-prefix", 0), ("--main-prefix", 10)))
    assert own.returncode == given.returncode == 0 and "main prefix 0 blocks, given" in own.stderr and "main prefix 10 blocks, given" in given.stderr, given.stderr
    assert json.loads(given.stdout)["g3_stores"] < json.loads(own.stdout)["g3_stores"]           # the shared blocks stored once
    r = point("--fit", tmp_path / "trees.json", "--main-prefix", 10)
    assert r.returncode == 2 and "a fit holds its own" in r.stderr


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
    g = (5 + 4 + 2 + 4 + 1 + 1) / 6                                           # its plain steps' mean, at requests 1, 2, 3, 4, 6, 7
    assert m["growth"] == pytest.approx(g / (18 / (7 * g)), abs=2e-3)          # less its bands' mean over requests 1 to 7
    mean, sd, lo, hi = m["reply"]
    assert lo <= mean <= hi and sd > 0
    assert math.exp(m["reply0"] + f["opening"]["main"]["reply"][0]) == pytest.approx(10, rel=0.01)   # the first reply, at its place
    assert set(f["shapes"]) == {"main", "sub", "helper"} and f["pos_edges"][0] == 1


def _turns(waits=(5, 50, 6, 7, 120, 5, 6, 300, 5)):
    """A main agent alone, the wait before each request after its first as given: three a human's (50, 120, 300 s)."""
    t, qs = 0.0, []
    for k in range(len(waits) + 1):
        qs.append(_q(t, PRE + list(range(100, 102 + 2 * k)), 10))
        t += 2.0 + (waits[k] if k < len(waits) else 0)
    return qs


def test_the_fit_keeps_a_main_agent_s_turns_and_its_waits_in_two_modes(tmp_path, kit):
    """A main agent's waits after its first split at `gaps.py`'s boundary (10^1.5 s): where a human's fall, exactly
    (`turns`, the position of the request each comes before), and each mode's own distribution, opening, and shape."""
    th = kit("trees").HUMAN_S
    gaps = json.loads((KIT / "gaps.json").read_text())
    assert th == pytest.approx(10 ** (min(int(b) for b, y in gaps["bins"].items() if y == "human") / 2))
    _, f = _fit(tmp_path, [_turns(), _session()])
    m = f["trees"][0]["main"]
    assert m["turns"] == [3, 6, 9] and f["trees"][1]["main"]["turns"] == []
    assert "turns" not in f["trees"][1]["subs"][0] and "human" not in f["trees"][1]["subs"][0]
    op = f["opening"]["main"]
    band = kit("trees").band
    hum = [math.log(y) - op["human"][band(p)] for p, y in ((3, 50), (6, 120), (9, 300))]
    tool = [math.log(y) - op["wait"][band(p)] for p, y in ((4, 6), (5, 7), (7, 5), (8, 6), (10, 5))]
    assert m["human"][0] == pytest.approx(sum(hum) / 3, abs=2e-3) and m["human"][2:] == [pytest.approx(min(hum), abs=2e-3), pytest.approx(max(hum), abs=2e-3)]
    assert m["wait"][0] == pytest.approx(sum(tool) / 5, abs=2e-3) and m["wait"][3] == pytest.approx(max(tool), abs=2e-3)
    assert math.exp(m["wait0"] + op["wait"][band(2)]) == pytest.approx(5, rel=0.01)
    assert set(f["opening"]["sub"]) == {"wait", "reply", "human"} and set(f["shapes"]["main"]) == {"wait", "reply", "growth", "human"}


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


def test_the_fit_keeps_how_growth_goes_by_a_request_s_index_and_the_longest_prompt(tmp_path):
    """The main agent's plain steps by the band of their request's index (brief item 74, 2026-12-28; ~~by the tenth of
    its session~~), each band's growth against its node's mean, the first prompt's band 1 and a band with none 1."""
    _, f = _fit(tmp_path, [_session(), _session()])
    assert f["longest"] == 30 and "longest" not in f["trees"][0] and "growth_tenths" not in f
    g = 17 / 6                                                                # requests 1, 2, 3, 4, 6, 7 of 8 grew by 5, 4, 2, 4, 1, 1
    assert f["growth_edges"] == [0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
    assert f["growth_bands"] == [pytest.approx(x, abs=1e-3) for x in [1, 5 / g, 4 / g, 3 / g, 1 / g] + [1] * 7]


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


def _generated(kit, f, n=40):
    return [kit("trees").generate(f, seed) for seed in range(n)]


def test_a_generated_session_is_one_tree_whole_with_its_events_drawn(tmp_path, kit):
    """Every session of the generator has a tree's branches, its requests, and its helpers; no two their timing."""
    _, f = _fit(tmp_path, [_session()])
    t = f["trees"][0]
    out = _generated(kit, f)
    assert kit("trees").generate(f, 3) == out[3] and len({q["in"] for fl, _, _ in out for _, q in fl}) > 3
    for fl, sp, pre in out:
        by = {}
        for g, q in fl:
            by.setdefault(g, []).append(q)
        assert len(sp) == 4 and len(pre) == 10
        assert [len(by[g]) for g in (-1, 0, 1)] == [8, 3, 1]
        assert [q["t"] for _, q in fl] == sorted(q["t"] for _, q in fl)
        assert by[-1][0]["hash_ids"][:10] == pre and by[-1][0]["kept"] == 10 and len(by[-1][0]["hash_ids"]) == 15
        assert by[0][0]["hash_ids"][:4] == sp and by[0][0]["kept"] == 4
        at = {q["id"]: (g, i) for g, v in by.items() for i, q in enumerate(v)}
        waits = lambda q: sorted(at[j] for j, _ in q["after"])
        assert waits(by[0][0]) == [(-1, 2)] and waits(by[1][0]) == [(-1, 4)]          # where the branches start
        assert [g for g in (0, 1) for q in by[-1] if (g, len(by[g]) - 1) in waits(q)] == [0]    # and the one waited for
        assert (0, 2) in waits(by[-1][3])
        helpers = [g for g in by if g >= kit("trees").HELPER]
        assert 2 <= len(helpers) <= 3
        for g in helpers:
            assert by[g][0]["kept"] == 0 and not set(by[g][0]["hash_ids"]) & {b for h, q in fl if h != g for b in q["hash_ids"]}
        for g, q in fl:
            assert q["in"] == 64 * len(q["hash_ids"]) and q["out"] >= 1 and 0 <= q["kept"] <= len(q["hash_ids"])
            assert q["t"] == pytest.approx(max((by[at[j][0]][at[j][1]]["t"] + by[at[j][0]][at[j][1]]["api_time"] + d for j, d in q["after"]), default=0.0))


def test_a_generated_node_has_its_irregular_steps_in_order_at_random_places(tmp_path, kit):
    _, f = _fit(tmp_path, [_session()])
    f["longest"] = 1000
    f["trees"][0]["main"].update(requests=12, units=[[["a", 1, 0.5, 3]], [["a", 1, 0.25, 1], 1, ["e", 3, 0, 2]], [["s", 1, 10, 6]]])
    places = set()
    for fl, sp, pre in _generated(kit, f):
        kinds = "".join(q["kind"] or "-" for g, q in fl if g == -1)
        assert kinds[:2] == "-e" and len(kinds) == 12
        assert kinds.replace("e", "") == "-aas"
        assert "ae" in kinds
        places.add(kinds)
        h = [q for g, q in fl if g == -1]
        s = kinds.index("s")
        assert h[s]["hash_ids"][:10] == pre and len(h[s]["hash_ids"]) == 16
        b = [i for i, k in enumerate(kinds) if k == "a"][1]                    # its unit: the cut, a plain step, the return
        assert h[b + 2]["kept"] == len(h[b - 1]["hash_ids"]) and h[b + 2]["hash_ids"][:-2] == h[b - 1]["hash_ids"]
    assert len(places) > 5


def test_a_generated_wait_and_reply_stay_in_the_node_s_own_range(tmp_path, kit):
    """Their logs are the node's mean and deviation over the class's shape, half a deviation past its own extremes at most."""
    _, f = _fit(tmp_path, [_session()])
    m = f["trees"][0]["main"]
    m.update(wait=[2.0, 0.5, 1.0, 2.5], reply=[5.0, 1.0, 4.0, 6.0])
    f["opening"]["main"] = {"wait": [0.0] * 8, "reply": [0.0] * 8}
    for fl, _, _ in _generated(kit, f):
        q = [q for g, q in fl if g == -1]
        assert all(math.exp(0.75) - 1e-6 <= min(d for _, d in x["after"]) <= math.exp(2.75) + 1e-6 for x in q[2:])
        assert all(int(math.exp(3.5)) <= x["out"] <= math.exp(6.5) for x in q[1:])


def test_a_generated_main_agent_s_turns_are_its_tree_s(tmp_path, kit):
    """A wait at one of the node's `turns` is drawn from its human mode and held at or past the boundary, any other
    from its tool mode and held below it; so every draw has the tree's turns."""
    _, f = _fit(tmp_path, [_turns()])
    th = kit("trees").HUMAN_S
    m = f["trees"][0]["main"]
    m["human"][1] = m["wait"][1] = 3.0                                         # spread wide: only the boundary holds them
    for fl, _, _ in _generated(kit, f):
        q = [q for g, q in fl if g == -1]
        w = {p: min(d for _, d in q[p - 1]["after"]) for p in range(3, len(q) + 1)}
        assert sorted(p for p, d in w.items() if d >= th) == [3, 6, 9]


def _siblings():
    """`_session` with its late sub-agent opening as the first one did, two blocks past the shared prefix."""
    s = _session()
    s[-4]["requests"][0]["hash_ids"] = PRE[:4] + [200, 201, 300]
    return s


def test_the_fit_keeps_what_a_sub_agent_s_first_prompt_repeats_of_its_sibling_s(tmp_path):
    """`open`: the blocks past what it keeps that its first prompt shares with the sub-agent before it in the tree;
    0 for the first sub-agent and for one that shares nothing more (brief item 74, 2026-12-28)."""
    _, f = _fit(tmp_path, [_session(), _siblings()])
    assert [b["open"] for b in f["trees"][0]["subs"]] == [0, 0]
    assert [b["open"] for b in f["trees"][1]["subs"]] == [0, 2]
    assert "open" not in f["trees"][1]["main"]


def test_a_generated_main_agent_grows_by_its_request_s_band(tmp_path, kit):
    """A main agent's plain step adds its node's growth times its shape times its request's band, so its prompts follow
    the bands; a sub-agent's growth has no band."""
    _, f = _fit(tmp_path, [_session()])
    f["longest"] = 1000
    f["shapes"]["main"]["growth"] = f["shapes"]["sub"]["growth"] = [1.0]
    f["growth_bands"] = [1, 1, 3, 1, 0.5, 2, 1, 1, 1, 1, 1, 1]
    f["trees"][0]["main"].update(requests=12, units=[], second=[], growth=2.0)
    for fl, _, _ in _generated(kit, f, 5):
        h = [len(q["hash_ids"]) for g, q in fl if g == -1]
        assert [b - a for a, b in zip(h, h[1:])] == [2, 6, 2, 2, 1, 1, 1, 1, 1, 4, 4]


def test_a_generated_sub_agent_opens_as_its_sibling_did(tmp_path, kit):
    """A sub-agent with `open` takes the sibling before it's first prompt to its kept plus `open`, the rest new; the
    first sub-agent, and one with `open` 0, as before."""
    _, f = _fit(tmp_path, [_siblings()])
    a, b = f["trees"][0]["subs"]
    b.update(first=9)
    for fl, sp, _ in _generated(kit, f, 5):
        fa = next(q for g, q in fl if g == 0)["hash_ids"]
        fb = next(q for g, q in fl if g == 1)
        assert fb["kept"] == 4 and fb["hash_ids"][:6] == fa[:6] and len(fb["hash_ids"]) == 9
        assert not set(fb["hash_ids"][6:]) & {x for g, q in fl if g != 1 for x in q["hash_ids"]}
    b["open"] = 0
    for fl, sp, _ in _generated(kit, f, 5):
        fb = next(q for g, q in fl if g == 1)["hash_ids"]
        assert fb[:4] == sp and not set(fb[4:]) & {x for g, q in fl if g != 1 for x in q["hash_ids"]}


def test_a_sub_agent_s_first_prompt_from_the_main_agent_s_context(tmp_path, kit):
    """`context` past the shared prefix: the longest main prompt sent by then, as far as the corpus's sub-agent held it."""
    _, f = _fit(tmp_path, [_session()])
    f["trees"][0]["subs"][0].update(context=12, first=20)
    for fl, _, _ in _generated(kit, f, 5):
        sent = [q["hash_ids"] for g, q in fl if g == -1][:3]
        first = next(q for g, q in fl if g == 0)
        assert first["kept"] == 12 and first["hash_ids"][:12] == max(sent, key=len)[:12] and len(first["hash_ids"]) == 20


POINT = dict(sessions_copy=4, life_s=300, warmup_s=300, measured_s=600, slots=4, prefill_a_ns=1_000_000, prefill_b_ns=1000, prefill_c_fs=0,
             decode_ns=1_000_000, g1_bytes=40 * 64 * 4, g1_token_bytes=4, g1_window_bytes=0, chunk_bytes=1, g2_bytes=8, g3_bytes=1 << 20)


def test_the_point_takes_the_trees_and_the_common_trace_whole_or_a_half(tmp_path, kit):
    """`heldout.py point`: `--fit` a trees file, `--trace` the corpus as the common trace, its helpers in lanes of their
    own; `--half` one half of its sessions, for a fit judged on the other."""
    _, f = _fit(tmp_path, [_session(), _session()])
    pf = tmp_path / "p.json"
    pf.write_text(json.dumps({"params": {k: {"default": v} for k, v in POINT.items()}}))
    rows = {}
    for name, how in (("gen", ("--fit", tmp_path / "trees.json")), ("all", ("--trace", tmp_path / "trace.jsonl", "--main-prefix", 10)),
                      ("odd", ("--trace", tmp_path / "trace.jsonl", "--main-prefix", 10, "--half", "odd"))):
        r = _run("heldout.py", "point", *how, "--params", pf, "--seed", 1, "--detail")
        assert r.returncode == 0, r.stderr
        rows[name] = json.loads(r.stdout)
        assert rows[name]["requests"] > 0 and len(rows[name]["per"]) == rows[name]["requests"]
    assert (rows["gen"]["form"], rows["all"]["form"], rows["odd"]["form"]) == ("point", "point.corpus", "point.corpus.odd")
    r = _run("heldout.py", "point", "--fit", tmp_path / "trees.json", "--half", "odd", "--params", pf, "--seed", 1)
    assert r.returncode == 2 and "--half is of a --trace" in r.stderr


def test_the_abstract_s_sessions_are_drawn_as_the_runner_draws_them(kit):
    """`heldout.abstract_sessions`: each session's arrival and tree as the KV abstract's `arrive` and `tree` draw them, the
    runner's key over its lanes (`LANE_KEYED`) and the session's index. Goldens from `aeiou dry-run --case
    agentx-scout-b200 --replicas 1 --seed 1 --instances --instance-let row` (2026-12-21): sessions 0, 2, and 3 begin at
    2,158.81, 3,077.362, and 2,053.03 s, of trees 270, 204, and 381 (rows 1,476, 1,232, and 2,064)."""
    got = kit("heldout").abstract_sessions(1, 4, 3600, 393)
    assert [got[s] for s in (0, 2, 3)] == [(2158.81, 270), (3077.362, 204), (2053.03, 381)]
    assert len(got) == 4 and kit("heldout").abstract_sessions(7, 6, 3600, 393)[5][1] == 385


def test_a_generated_session_takes_the_tree_it_is_given(tmp_path, kit):
    """`trees.generate(..., tree=k)` takes tree k and draws the rest as before (a session matched to the abstract's)."""
    _, f = _fit(tmp_path, [_session(), [_q(0, [1, 2], 3), _q(5, [1, 2, 3], 4)]])
    g = kit("trees").generate
    assert {len(g(f, s, tree=1)[0]) for s in range(20)} == {2}
    assert {len(g(f, s, tree=0)[0]) for s in range(20)} == {len(g(f, 0, tree=0)[0])} != {2}
    s = next(s for s in range(50) if len(g(f, s)[0]) == 2)
    assert g(f, s, tree=1) == g(f, s)


def test_the_point_matches_the_abstract_s_sessions(tmp_path, kit):
    """`heldout.py point --match`: the generator's sessions arrive when the abstract's do and take its trees, their
    events drawn; the corpus's, its sessions of the same places (tree k is session k), as recorded; refused with
    --half, whose sessions are a half's, and with a fit of no trees."""
    _, f = _fit(tmp_path, [_session(), _session()])
    pf = tmp_path / "p.json"
    pf.write_text(json.dumps({"params": {k: {"default": v} for k, v in POINT.items()}}))
    r = _run("heldout.py", "point", "--fit", tmp_path / "trees.json", "--match", "--params", pf, "--seed", 1, "--detail")
    assert r.returncode == 0, r.stderr
    row = json.loads(r.stdout)
    assert row["form"] == "point.match" and row["requests"] > 0
    ho = kit("heldout")
    D = json.loads((tmp_path / "trees.json").read_text())
    assert row == ho.point(D, 1, detail=True, match=True, **POINT)
    assert row != ho.point(D, 1, detail=True, **POINT)
    # with H (2026-12-27): the abstract's sessions arrive over [-H, W + M], so a history is a longer warm-up, the clock later
    warm, long = (ho.point(D, 1, detail=True, match=True, **dict(POINT, **kw)) for kw in (dict(history_s=1800), dict(warmup_s=2100)))
    assert warm["requests"] > 0 and {**warm, "window": 0, "per": 0} == {**long, "window": 0, "per": 0}
    assert [x[:5] + [x[5] - 1800] for x in long["per"]] == warm["per"] and warm["window"] == [300, 900]
    r = _run("heldout.py", "point", "--trace", tmp_path / "trace.jsonl", "--main-prefix", 10, "--match", "--params", pf, "--seed", 1, "--detail")
    assert r.returncode == 0, r.stderr
    cor = json.loads(r.stdout)
    assert cor["form"] == "point.corpus.match" and cor["requests"] > 0
    assert cor == ho.point(None, 1, corpus=ho.Corpus(str(tmp_path / "trace.jsonl"), 10), detail=True, match=True, **POINT)
    r = _run("heldout.py", "point", "--trace", tmp_path / "trace.jsonl", "--half", "odd", "--match", "--params", pf, "--seed", 1)
    assert r.returncode == 2 and "--match takes every session" in r.stderr
    old = tmp_path / "sessions.json"
    old.write_text(json.dumps({"glob": {}}))
    r = _run("heldout.py", "point", "--fit", old, "--match", "--params", pf, "--seed", 1)
    assert r.returncode == 2 and "--match needs a fit of trees" in r.stderr


def test_the_corpus_is_read_from_the_common_trace_by_place(tmp_path, kit):
    _fit(tmp_path, [_session(), [_q(0, [1, 2], 3)], _session()])
    ho = kit("heldout")
    c = ho.Corpus(str(tmp_path / "trace.jsonl"), 10)
    assert len(c.off) == 3 and c.mb == 10
    fl, sp = c.session(1)
    assert [g for g, _ in fl] == [-1] and fl[0][1]["hash_ids"] == [1, 2] and sp == []
    import random
    assert {c.pick(random.Random(i), "even") for i in range(30)} == {0, 2} and {c.pick(random.Random(i), "odd") for i in range(9)} == {1}
    assert {c.pick(random.Random(i)) for i in range(40)} == {0, 1, 2}


# --- the fit read by the abstract's script (README, "The cache hierarchy on a timeline") -----------

RUNNER = pathlib.Path(os.environ.get("AEIOU_RUNNER", KIT.parents[3] / "runner" / "target" / "release" / "aeiou"))
needs_runner = pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")


def _build(tmp_path, gaps=None):
    """`aeiou-build` of the KV abstract's script over the fit `_fit` left, and the kit's `gaps.json` or `gaps`."""
    d = tmp_path / "mechanism"
    (d / "kit").mkdir(parents=True)
    shutil.copy(KIT.parent / "lmcache_local_disk_tiered.py", d)
    shutil.copy(tmp_path / "trees.json", d / "kit" / "trees.fit.json")
    (d / "kit" / "gaps.json").write_text(json.dumps(gaps) if gaps else (KIT / "gaps.json").read_text())
    r = subprocess.run([sys.executable, "-m", "aeiou.cli", str(d / "lmcache_local_disk_tiered.py")], capture_output=True, text=True)
    return r, d / "lmcache_local_disk_tiered.ast.json"


def _dry(tmp_path, ast):
    """The abstract's dry run at a small load point, seed 1."""
    p = json.loads((KIT.parent / "cases" / "agentx-tiered" / "params.json").read_text())
    p["params"].update({k: {"default": v} for k, v in POINT.items()})
    (tmp_path / "point.json").write_text(json.dumps(p))
    return subprocess.run([str(RUNNER), "dry-run", str(ast), "--params-file", str(tmp_path / "point.json"), "--replicas", "1", "--seed", "1"],
                          capture_output=True, text=True)


def _alone(n):
    """A main agent of n requests, no side call and no sub-agent, a wait of 5 s before each."""
    return [_q(7.0 * k, PRE + list(range(100, 102 + 2 * k)), 10) for k in range(n)]


@needs_runner
@pytest.mark.parametrize("sessions, groups", [
    ([_alone(5), _alone(3)], (0, 0)),                                          # one agent alone
    ([_alone(1)], (0, 0)),                                                     # and one request
    ([[x for x in _session() if x.get("type") != "subagent"]], (1, 0)),         # a main agent's side calls, no sub-agent
    ([_session()[:2] + _session()[4:]], (0, 1))])                              # a sub-agent's alone
def test_a_fit_without_side_calls_plans(tmp_path, sessions, groups):
    """A class with no helper group in the pool drew one from an empty range, for a node that sets off none, and every
    dry run was refused (RC8)."""
    r, f = _fit(tmp_path, sessions)
    assert r.returncode == 0 and tuple(len(f["helpers"][c]) for c in ("main", "sub")) == groups, r.stderr
    r, ast = _build(tmp_path)
    assert r.returncode == 0, r.stderr
    r = _dry(tmp_path, ast)
    assert r.returncode == 0, r.stderr
    assert int(r.stdout.split("count requests: ")[1].split()[0]) > 0


@needs_runner
def test_a_fit_of_few_human_waits_builds_and_plans(tmp_path):
    """A main agent's two modes of wait share one draw of their shapes, of one length: a mode of under 101 waits kept as
    many as it had, and `aeiou-build` stopped in a bare AssertionError (RC8)."""
    waits = [5, 50, 6, 7, 120, 5, 6, 300, 5, 40, 60, 8, 90, 200]               # 7 of a human's
    r, f = _fit(tmp_path, [_turns(waits), _session()])
    shapes = f["shapes"]["main"]
    assert len(shapes["wait"]) == len(shapes["human"]) == 101
    assert sorted(shapes["human"]) == shapes["human"] and {shapes["human"].count(x) for x in shapes["human"]} == {14, 15}
    r, ast = _build(tmp_path)
    assert r.returncode == 0, r.stderr
    r = _dry(tmp_path, ast)
    assert r.returncode == 0, r.stderr


def test_the_fit_takes_sub_agents_in_the_order_they_start(tmp_path):
    """Sub-agents the source lists out of the order they start in stopped `aeiou-build` in a bare AssertionError (RC8)."""
    s = _session()
    a, b = [i for i, x in enumerate(s) if x.get("type") == "subagent"]
    (tmp_path / "0").mkdir(), (tmp_path / "1").mkdir()
    _, f = _fit(tmp_path / "0", [s])
    s[a], s[b] = s[b], s[a]
    _, g = _fit(tmp_path / "1", [s])
    assert [x["at"] for x in f["trees"][0]["subs"]] == [2, 4] and g == f
    r, _ = _build(tmp_path / "1")
    assert r.returncode == 0, r.stderr


def test_a_fit_whose_request_sets_off_too_many_side_calls_is_refused_by_name(tmp_path):
    """Eight side calls of one request overrun the timeline groups a request has: a bare AssertionError (RC8)."""
    side = [_q(12.0 + k / 10, [900 + 10 * k, 901 + 10 * k], 40, 3.0) for k in range(8)]
    for n in (7, 8):
        s = tmp_path / str(n)
        s.mkdir()
        r, f = _fit(s, [_alone(2) + [dict(q, t=q["t"] + 30) for q in _alone(5)[2:]] + side[:n]])
        assert r.returncode == 0 and max(map(len, f["helpers"]["main"])) == n, r.stderr
        r, ast = _build(s)
        assert (r.returncode == 0) == (n == 7), r.stderr
    assert "AssertionError" not in r.stderr and "sets off 8 side calls" in r.stderr and "at most 7" in r.stderr


@pytest.mark.parametrize("bins, said", [({"1": "tool", "2": "human", "3": "human"}, "from 10 s"), ({"3": "tool", "4": "human"}, "from 100 s"),
                                        ({"None": "human", "3": "tool"}, "at no length")])
def test_a_classifier_of_another_boundary_is_refused(tmp_path, bins, said):
    """`gaps.json` moved where a turn ends and left the fit's two modes split at 31.6 s, with no word (RC8)."""
    _fit(tmp_path, [_session()])
    r, ast = _build(tmp_path, {"bins": bins})
    assert r.returncode != 0 and not ast.exists()
    assert said in r.stderr and "31.623 s" in r.stderr and "HUMAN_S" in r.stderr and "Traceback" not in r.stderr, r.stderr
