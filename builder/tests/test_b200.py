"""The B200 kit (brief item 99): `b200_load.py`, the KV case's load on a real engine, against a stand-in vLLM that
streams, and `b200.sh`, the driver of the runs, its checks and plan without a GPU."""
from __future__ import annotations

import collections
import http.server
import importlib
import json
import os
import pathlib
import re
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
KV = ROOT / "workloads" / "kvcache" / "lmcache-local-disk" / "kit"
CASE = KV.parent / "cases" / "agentx-scout-b200"
PARAMS = [CASE / "llama4-scout.params.json", CASE / "b200x8.params.json"]


@pytest.fixture
def load(monkeypatch):
    monkeypatch.syspath_prepend(str(KV))
    return importlib.import_module("b200_load")


class _Stream(http.server.BaseHTTPRequestHandler):
    """vLLM's streamed completions as `b200_load` reads them: a prompt of token ids, `max_tokens` streamed tokens
    (three at most), then the usage; `/metrics` a line of text. `srv.delay` seconds before the first token, `srv.hold`
    seconds after it before the next."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"# HELP x\nvllm:num_requests_running 1\n")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        srv = self.server
        with srv.lock:
            srv.seen.append((time.monotonic(), body))
        if srv.fail(body):
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error": "no"}')
            return
        srv.ended.wait(srv.delay(body))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        n = min(3, body["max_tokens"])
        for i in range(n):
            self.wfile.write(b'data: {"choices": [{"text": "a"}]}\n\n')
            if not i:
                self.wfile.flush()
                srv.ended.wait(srv.hold(body))
        usage = {"prompt_tokens": len(body["prompt"]), "completion_tokens": n, "prompt_tokens_details": {"cached_tokens": 0}}
        self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def engine():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Stream)
    srv.seen, srv.lock = [], threading.Lock()
    srv.delay, srv.hold, srv.fail, srv.ended = (lambda body: 0.0), (lambda body: 0.0), (lambda body: False), threading.Event()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    srv.url = "http://127.0.0.1:%d" % srv.server_address[1]
    yield srv
    srv.ended.set()
    srv.shutdown()


def test_a_block_s_tokens_are_its_key_s_and_a_prompt_is_cut_to_its_tokens(load):
    a, b = load.frag(1, 7, 5000), load.frag(1, 7, 5000)
    assert a == b and len(a.split(",")) == 64 and all(1000 <= int(x) < 5000 for x in a.split(","))
    assert load.frag(2, 7, 5000) != a and load.frag(1, -7, 5000) != a      # the salt and the sign both count
    two = [a, load.frag(1, 8, 5000)]
    assert json.loads(load.prompt_json(two, 128)) == [int(x) for x in ",".join(two).split(",")]
    assert json.loads(load.prompt_json(two, 70)) == [int(x) for x in ",".join(two).split(",")][:70]
    assert json.loads(load.prompt_json(two, 64)) == [int(x) for x in a.split(",")]
    assert json.loads(load.prompt_json(two, 500)) == json.loads(load.prompt_json(two, 128))
    assert load.prompt_json([], 5) == "[]"


def test_stats_bound_the_p99_and_judge_it_against_the_sla_and_the_floor(load):
    v = [i / 100 for i in range(1, 1001)]
    s = load.stats(v, 4.0, 0.5)
    assert (s["n"], s["p50_s"], s["p90_s"], s["p99_s"]) == (1000, 5.0, 9.0, 9.9)
    assert s["p99_c95_s"] > s["p99_s"] and s["meets_sla"] is False and s["floor_s"] == 2.0
    few = load.stats([1.0, 2.0])
    assert few["p99_c95_s"] is None and "sla_s" not in few
    assert load.stats([])["p50_s"] is None
    assert load.overrides(["a=1", "b=2.5"]) == {"a": 1, "b": 2.5}
    with pytest.raises(SystemExit, match="NAME=VALUE"):
        load.overrides(["a"])


def test_the_prefill_fit_recovers_the_case_s_form_and_a_singular_system_is_none(load):
    a, b, c = 0.03, 2.4e-6, 1.7e-11
    pts = [(n, k, a + b * n + c * n * (k + n / 2)) for n in (1024, 16384, 131072) for k in (0, 65536)]
    got = load.fit_prefill(pts)
    assert got[0] == pytest.approx(a, rel=1e-6) and got[1] == pytest.approx(b, rel=1e-6) and got[2] == pytest.approx(c, rel=1e-6)
    assert load.fit_prefill(pts[:2]) is None
    assert load.solve3([[1, 1, 1], [1, 1, 1], [1, 1, 1]], [1, 2, 3]) is None


def _params(tmp_path, **over):
    vals = dict(sessions_copy=1, life_s=3, warmup_s=1, measured_s=2, slots=8, prefill_a_ns=1, prefill_b_ns=1, prefill_c_fs=1,
                decode_ns=1, g1_bytes=10 ** 9, g2_bytes=10 ** 9, g3_bytes=10 ** 9, chunk_bytes=1 << 20, g1_token_bytes=1000,
                g1_window_bytes=10 ** 6)
    vals.update(over)
    p = tmp_path / "case.params.json"
    p.write_text(json.dumps({"params": {k: {"default": v} for k, v in vals.items()}}))
    return p


def _session(monkeypatch, load):
    """One session at 0 s of three requests: the main agent's first, its second 1.5 s after the first ends (judged in
    [1, 3)), and a sub-agent's 2.5 s after the second ends (due past 3 s, never sent)."""
    r0 = dict(id=0, hash_ids=[0, 1], **{"in": 100}, out=2, after=[])
    r1 = dict(id=1, hash_ids=[0, 1, 2], **{"in": 150}, out=5, after=[(0, 1.5)])
    r2 = dict(id=2, hash_ids=[0, 3], **{"in": 128}, out=1, after=[(1, 2.5)])
    monkeypatch.setattr(load.heldout, "abstract_sessions", lambda seed, n, hwm, trees_n: [(0.0, 0)] * n)
    monkeypatch.setattr(load.heldout, "point_session", lambda D, seed, s, hwm, same, corpus=None, half=None:
                        (0.0, [(0, r0), (0, r1), (1, r2)], [], [0]))


def test_a_run_sends_each_request_when_its_waits_are_over_and_judges_the_window(load, engine, monkeypatch, tmp_path):
    _session(monkeypatch, load)
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps({"trees": [0]}))
    out = tmp_path / "run.jsonl"
    rc = load.main(["run", "--params", str(_params(tmp_path)), "--seed", "1", "--fit", str(fit), "--url", engine.url,
                    "--model", "m", "--vocab", "5000", "--metrics-every", "0.3", "--metrics-url", engine.url + "/nowhere-x",
                    "-o", str(out)])
    assert rc == 0
    took = time.monotonic() - engine.seen[0][0]
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    head, reqs, summ = rows[0], rows[1:-1], rows[-1]
    assert head["b200_load"] == 1 and head["sessions"] == 1 and head["window_s"] == [1, 3] and head["source"] == "fit"
    assert [(r["id"], r["judged"], r["sent_prompt"], r["got"]) for r in reqs] == [(0, False, 100, 2), (1, True, 150, 3)]
    assert reqs[1]["issue"] >= reqs[0]["end"] + 1.5 and all(r["err"] is None and r["ttft"] is not None for r in reqs)
    # the last answer ends the run: a request due past W + M is never sent, so its time is not waited for (2.5 s more)
    assert took < reqs[1]["end"] + 1.5
    assert summ["summary"] == dict(sessions=1, issued=2, not_sent=1, errors=0, unfinished=0, judged_without_ttft=0,
                                   late_max_s=max(r["late"] for r in reqs)) and summ["ttft"]["n"] == 1
    p0, p1 = (b["prompt"] for _, b in engine.seen)
    assert p1[:100] == p0 and len(p0) == 100 and len(p1) == 150     # the shared blocks send the same tokens
    assert all(b["stream"] and b["ignore_eos"] and b["model"] == "m" for _, b in engine.seen)
    m = (tmp_path / "run.jsonl.metrics").read_text()
    assert "vllm:num_requests_running 1" in m and "# t=" in m and "# HELP" not in m
    s = subprocess.run([sys.executable, str(KV / "b200_load.py"), "summary", str(out), str(out)], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=str(ROOT / "builder")))
    assert s.returncode == 0, s.stderr
    got = json.loads(s.stdout)
    assert got["pooled"]["n"] == 2 and got["files"][0]["seed"] == 1 and got["files"][0]["errors"] == 0


def test_a_failed_request_is_recorded_and_the_run_says_so(load, engine, monkeypatch, tmp_path):
    _session(monkeypatch, load)
    engine.fail = lambda body: len(body["prompt"]) == 150
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps({"trees": [0]}))
    out = tmp_path / "run.jsonl"
    rc = load.main(["run", "--params", str(_params(tmp_path)), "--seed", "1", "--fit", str(fit), "--url", engine.url,
                    "--vocab", "5000", "--metrics-every", "0", "-o", str(out)])
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rc == 1 and rows[-1]["summary"]["errors"] == 1 and rows[2]["err"].startswith("HTTP 500")
    assert not (tmp_path / "run.jsonl.metrics").exists()
    (tmp_path / "run.jsonl.metrics").write_text("an earlier run's\n")
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    load.sample_metrics([engine.url + "/metrics"], 0.1, str(tmp_path / "run.jsonl.metrics"), stop, time.monotonic())
    assert "earlier" not in (tmp_path / "run.jsonl.metrics").read_text()


@pytest.mark.parametrize("how, why", [("told", "the engine: EngineCore encountered an issue"), ("cut", "cut short"), ("first", "the engine: EngineCore encountered an issue")])
def test_a_reply_the_engine_breaks_off_is_an_error_with_its_reason(load, monkeypatch, tmp_path, how, why):
    """vLLM 0.30.0 answers 200 and ends a reply that fails with an event `error` and then `[DONE]`; one whose connection
    closes just stops. Past the first token neither was noticed: a whole reply, `errors` 0, the floor done."""
    event = b'data: {"error": {"message": "EngineCore encountered an issue", "type": "InternalServerError", "param": null, "code": 500}}\n\n'

    class Breaks(_Stream):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            said = [] if how == "first" else [b'data: {"choices": [{"text": " \\"error\\""}]}\n\n'] * 2
            said += [] if how == "cut" else [event, b"data: [DONE]\n\n", b""]
            for x in said:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(x), x))
            self.close_connection = True
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Breaks)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d" % srv.server_address[1]
    _session(monkeypatch, load)
    fit, out = tmp_path / "fit.json", tmp_path / "run.jsonl"
    fit.write_text(json.dumps({"trees": [0]}))
    try:
        rc = load.main(["run", "--params", str(_params(tmp_path)), "--seed", "1", "--fit", str(fit), "--url", url, "--vocab", "5000",
                        "--metrics-every", "0", "-o", str(out)])
        points = []
        assert why in load.stream(url, "m", "[1]", 5, points=points)[3] and len(points) == (0 if how == "first" else 2)
    finally:
        srv.shutdown()
    head, *rows, summ = [json.loads(x) for x in out.read_text().splitlines()]
    assert rc == 1 and summ["summary"]["errors"] == len(rows) == 2 and all(why in r["err"] for r in rows), rows
    assert all((r["ttft"] is None) == (how == "first") for r in rows)


def test_a_request_the_run_no_longer_waits_for_has_one_row_and_it_says_unfinished(load, monkeypatch):
    """The run is over between a request's last token and its row: the run has written the row, with the first token
    that had come, so another would count it twice, and the file may be closed already."""
    import array
    import io
    import types
    d = object.__new__(load.Load)
    d.a, d.out = types.SimpleNamespace(url="", model="", timeout=1, drain_s=0, seed=1, vocab=5000), io.StringIO()
    d.W, d.HWM, d.mine, d.heap = 0, 0.2, [], []
    d.cv, d.wlock = threading.Condition(), threading.Lock()
    d.over, d.left, d.frags, d.shared = False, {0: 3}, {0: {}}, {}
    d.counts = dict(sessions=1, issued=3, not_sent=0, errors=0, judged_without_ttft=0, late_max_s=0)
    one = dict(s=0, g=0, tok=1, out=1, succ=[], need=0, ready=0)
    d.rec = {(0, i): dict(one, id=i, keys=array.array("q", [1])) for i in range(4)}
    d.inflight = {(0, 0): [0.05, 0.1], (0, 1): [0.06, None], (0, 2): [0.3, None], (0, 3): [None, None]}     # not judged; not sent yet
    monkeypatch.setattr(load, "stream", lambda *a, **k: (0.1, 0.1, None, None))
    counts = d.run(time.monotonic())
    assert (counts["unfinished"], counts["judged_without_ttft"], counts["errors"], counts["not_sent"]) == (3, 1, 0, 1)
    rows = [json.loads(x) for x in d.out.getvalue().splitlines()]
    assert [(r["id"], r["issue"], r["ttft"], r["end"], r["judged"], r["unfinished"], r["err"]) for r in rows] == \
        [(0, 0.05, 0.1, None, True, True, None), (1, 0.06, None, None, True, True, None), (2, 0.3, None, None, False, True, None)]
    d.send((0, 3), 0.05)
    assert len(d.out.getvalue().splitlines()) == 3


def test_the_sessions_in_several_processes_send_the_same_requests_and_write_the_same_rows(load, engine, tmp_path):
    """One process and three over the case's own sessions, a small load: a session's requests are the same, in the same
    order where one waits for another, with the same prompts, and the summary counts them alike."""
    got = []
    for procs in (1, 3):
        engine.seen.clear()
        out = tmp_path / ("run%d.jsonl" % procs)
        r = subprocess.run([sys.executable, str(KV / "b200_load.py"), "run", "--params", *map(str, PARAMS), "--seed", "3", "--url", engine.url,
                            "--set", "warmup_s=1", "--set", "measured_s=5", "--set", "sessions_copy=2000", "--vocab", "5000", "--drain-s", "20",
                            "--metrics-every", "0.5", "--procs", str(procs), "-o", str(out)],
                           capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONPATH=str(ROOT / "builder")))
        assert r.returncode == 0, r.stdout + r.stderr
        head, *rows, summ = [json.loads(x) for x in out.read_text().splitlines()]
        assert head["sessions"] >= 6 and summ["summary"]["sessions"] == head["sessions"]
        assert summ["summary"]["issued"] == len(rows) and summ == json.loads(r.stdout)
        assert summ["ttft"]["n"] == sum(q["judged"] for q in rows)
        assert "# t=" in (tmp_path / (out.name + ".metrics")).read_text()
        prompts = collections.Counter(json.dumps(b["prompt"]) for _, b in engine.seen)
        got.append(({(q["s"], q["id"]): q for q in rows}, prompts))
    D, P = json.loads((KV / "trees.fit.json").read_text()), head["params"]
    hwm = P["warmup_s"] + P["measured_s"]
    waits = {(s, q["id"]): q["after"] for s, _, fl, _, _ in load.heldout.point_sessions(D, 3, head["sessions"], hwm, match=True) for _, q in fl}
    (one, sent1), (many, sent3) = got
    for a, b in ((one, many), (many, one)):
        assert len(a) > 10
        for k in set(a) - set(b):                                                                 # only one not due in b's window
            assert waits[k] and (any((k[0], j) not in b for j, _ in waits[k]) or max(b[k[0], j]["end"] + d for j, d in waits[k]) > hwm - 0.5), k
        for k, q in a.items():
            assert all(q["issue"] >= a[k[0], j]["end"] + d - 0.01 for j, d in waits[k])           # after what it waits for
            assert k not in b or [q[x] for x in ("g", "prompt", "out", "sent_prompt")] == [b[k][x] for x in ("g", "prompt", "out", "sent_prompt")]
    assert sum(((sent1 - sent3) + (sent3 - sent1)).values()) == len(set(one) ^ set(many))         # the same tokens


def test_the_summary_counts_the_requests_without_a_time_and_calls_its_p99_a_lower_bound(load, tmp_path, capsys):
    """The requests a run left unfinished, and those that failed before a token, are the slowest and are in no
    percentile: said, by file and pooled, and the p99 then meets no SLA."""
    row = dict(judged=True, err=None)
    good = [json.dumps(dict(row, ttft=0.1 + i / 1e4)) for i in range(500)]
    a, b, c = (tmp_path / n for n in ("a.jsonl", "b.jsonl", "c.jsonl"))
    a.write_text("\n".join(good + [json.dumps(dict(summary=dict(errors=0, unfinished=3, judged_without_ttft=2)))]) + "\n")
    b.write_text("\n".join(good + [json.dumps(dict(row, ttft=None, err="HTTP 500")), json.dumps(dict(summary=dict(errors=1, unfinished=0, judged_without_ttft=1)))]) + "\n")
    c.write_text("\n".join(good) + '\n{"s": 1, "ttf')                         # cut short: no summary line, its last row in part
    assert load.main(["summary", str(a), str(b), str(c)]) == 0
    r = capsys.readouterr()
    got = json.loads(r.out)
    assert [(f["errors"], f["unfinished"], f["judged_without_ttft"]) for f in got["files"]] == [(0, 3, 2), (1, 0, 1), (0, None, None)]
    assert got["pooled"]["judged_without_ttft"] is None and got["pooled"]["p99_is_a_lower_bound"] is True
    assert got["pooled"]["n"] == 1500 and got["pooled"]["meets_sla"] is None and got["pooled"]["within_floor"] is None
    assert "a.jsonl: 2 judged requests" in r.err and "c.jsonl" in r.err
    load.main(["summary", str(c)])
    assert json.loads(capsys.readouterr().out)["pooled"]["p99_is_a_lower_bound"] is True


@pytest.mark.parametrize("procs", [1, 2])
def test_a_judged_request_unfinished_at_the_end_is_missing_only_without_its_first_token(load, engine, monkeypatch, tmp_path, procs):
    """A reply may outlast the drain (59,874 tokens at 30 ms are half an hour) and its time to first token be known: it
    is in the percentiles, and the run is whole. Without its first token it is missing, and the run says so."""
    _session(monkeypatch, load)
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps({"trees": [0]}))
    for name, first, rc in (("hold", 0.0, 0), ("delay", None, 1)):
        engine.delay = engine.hold = lambda body: 0.0
        setattr(engine, name, lambda body: 60 if len(body["prompt"]) == 150 else 0)
        out = tmp_path / (name + ".jsonl")
        assert load.main(["run", "--params", str(_params(tmp_path, sessions_copy=2 if procs == 2 else 1)), "--seed", "1", "--fit", str(fit), "--url", engine.url,
                          "--vocab", "5000", "--metrics-every", "0", "--drain-s", "4", "--procs", str(procs), "-o", str(out)]) == rc
        rows = [json.loads(x) for x in out.read_text().splitlines()]
        n, summ, open_ = rows[0]["sessions"], rows[-1], [r for r in rows if r.get("unfinished")]
        assert summ["summary"]["errors"] == 0 and summ["summary"]["unfinished"] == len(open_) == n == procs
        assert all(r["judged"] and r["end"] is None and (r["ttft"] is None) == (first is None) for r in open_)
        assert summ["summary"]["judged_without_ttft"] == (0 if first is not None else n)
        assert summ["ttft"]["n"] == (n if first is not None else 0) and ("p99_is_a_lower_bound" in summ["ttft"]) == (first is None)
        r = subprocess.run([sys.executable, str(KV / "b200_load.py"), "summary", str(out)], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONPATH=str(ROOT / "builder")))
        got = json.loads(r.stdout)
        assert got["pooled"]["judged_without_ttft"] == summ["summary"]["judged_without_ttft"] and got["pooled"]["n"] == summ["ttft"]["n"]
        assert ("no time to first token" in r.stderr) == (first is None)


@pytest.mark.parametrize("procs", [1, 2])
def test_every_session_is_drawn_before_the_clock_starts(load, engine, monkeypatch, tmp_path, procs):
    """A session of the corpus takes up to a minute to draw: its first request is not late by it, no reply is timed
    beside it, and the run says how late its latest request was."""
    _session(monkeypatch, load)
    quick = load.heldout.point_session
    monkeypatch.setattr(load.heldout, "point_session", lambda *a, **k: (time.sleep(4), quick(*a, **k))[1])
    fit, out = tmp_path / "fit.json", tmp_path / "run.jsonl"
    fit.write_text(json.dumps({"trees": [0]}))
    t0 = time.monotonic()
    assert load.main(["run", "--params", str(_params(tmp_path, sessions_copy=procs)), "--seed", "1", "--fit", str(fit), "--url", engine.url,
                      "--vocab", "5000", "--metrics-every", "0.2", "--procs", str(procs), "-o", str(out)]) == 0
    head, *rows, summ = [json.loads(x) for x in out.read_text().splitlines()]
    assert head["sessions"] == procs and engine.seen[0][0] - t0 >= 4
    assert all(r["issue"] < 3 for r in rows if r["id"] == 0)         # due at 0 s
    assert summ["summary"]["late_max_s"] == max(r["late"] for r in rows) and all(r["late"] >= 0 for r in rows)
    first = float(re.search(r"# t=([\d.]+)", (tmp_path / "run.jsonl.metrics").read_text()).group(1))
    assert first < 3                                                # the samples are on the run's clock
    assert load.main(["summary", str(out)]) == 0


def test_a_process_that_dies_drawing_its_sessions_ends_the_load_before_anything_is_sent(load, engine, monkeypatch, tmp_path):
    _session(monkeypatch, load)
    me = os.getpid()
    monkeypatch.setattr(load.Load, "draw", lambda self: os._exit(1) if 1 in self.mine and os.getpid() != me else time.sleep(0))
    fit, out = tmp_path / "fit.json", tmp_path / "run.jsonl"
    fit.write_text(json.dumps({"trees": [0]}))
    with pytest.raises(SystemExit, match="ended as it drew"):
        load.main(["run", "--params", str(_params(tmp_path, sessions_copy=2)), "--seed", "1", "--fit", str(fit), "--url", engine.url,
                   "--vocab", "5000", "--metrics-every", "0", "--procs", "2", "-o", str(out)])
    assert not engine.seen and load.rows_of(out) == []


def test_a_process_of_the_load_that_dies_leaves_the_count_of_missing_requests_unknown(load, engine, monkeypatch, tmp_path):
    """Its requests in flight are in no row: the p99 is then a lower bound, not one that meets the SLA."""
    _session(monkeypatch, load)
    run, me = load.Load.run, os.getpid()
    monkeypatch.setattr(load.Load, "run", lambda self, t0: os._exit(1) if 1 in self.mine and os.getpid() != me else run(self, t0))
    fit, out = tmp_path / "fit.json", tmp_path / "run.jsonl"
    fit.write_text(json.dumps({"trees": [0]}))
    assert load.main(["run", "--params", str(_params(tmp_path, sessions_copy=2)), "--seed", "1", "--fit", str(fit), "--url", engine.url,
                      "--vocab", "5000", "--metrics-every", "0", "--drain-s", "20", "--procs", "2", "-o", str(out)]) == 1
    summ = json.loads(out.read_text().splitlines()[-1])
    assert summ["summary"]["errors"] == 1 and summ["summary"]["judged_without_ttft"] is None and summ["ttft"]["p99_is_a_lower_bound"] is True


def test_a_run_refuses_a_history_and_a_dead_engine_is_an_error_a_request(load, monkeypatch, tmp_path):
    _session(monkeypatch, load)
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps({"trees": [0]}))
    with pytest.raises(SystemExit, match="history"):
        load.main(["run", "--params", str(_params(tmp_path, history_s=60)), "--seed", "1", "--fit", str(fit), "-o", str(tmp_path / "x")])
    first, took, usage, err = load.stream("http://127.0.0.1:9", "m", "[1]", 1, timeout=2)
    assert first is None and usage is None and err.startswith(("ConnectionRefusedError", "OSError", "TimeoutError"))


def test_compute_measures_the_prefill_and_the_decode_and_shows_the_case_s(load, engine, tmp_path):
    engine.delay = lambda body: 1e-7 * len(body["prompt"])
    out = tmp_path / "compute.json"
    rc = load.main(["compute", "--url", engine.url, "--vocab", "5000", "--lengths", "64,1024,4096", "--contexts", "1024",
                    "--news", "64", "--batches", "1,3", "--repeats", "1", "--params", *map(str, PARAMS), "-o", str(out)])
    got = json.loads(out.read_text())
    assert rc == 0 and got["what"] == "compute" and set(got["fit"]) == {"prefill_a_ns", "prefill_b_ns", "prefill_c_fs"}
    three = got["decode"]["3"]                          # the stand-in's replies are three tokens, whatever is asked for
    assert (three["requests"], three["ok"], three["median_ns"]) == (3, 3, None) and "ended at 3 tokens of the 259" in three["why"]
    assert got["case"]["prefill_b_ns"] == 2431 and got["case"]["decode_ns"] == 30_000_000
    held = [p for p in got["points"] if p.get("held")]
    assert held and held[0]["held"] == 1024 and held[0]["cached"] == 0
    # the context and the prompt after it share their first 1,024 tokens
    ctx, after = (b["prompt"] for _, b in engine.seen[3:5])
    assert after[:1024] == ctx and len(after) == 1024 + 64


def _points(starts, tokens, step, joined=1):
    """The points of requests that begin at `starts` (in steps) and stream `tokens` each from one engine, whose step
    takes `step(n)` seconds with `n` of them streaming; `joined` tokens an event."""
    got, t, k = [[] for _ in starts], 0.0, 0
    while any(not p or p[-1][1] < tokens for p in got):
        on = [i for i, s in enumerate(starts) if s <= k < s + tokens]
        t += step(len(on))
        for i in on:
            n = k - starts[i] + 1
            if n == 1 or n == tokens or n % joined == 0:
                got[i].append((t, n))
        k += 1
    return got


@pytest.mark.parametrize("joined", [1, 7])
def test_a_batch_s_decode_is_timed_only_while_all_of_it_streams(load, joined):
    """The engine's step grows with the streams it holds, and they begin one after another: the time a token is the full
    batch's, not the few streams' that ran before and after; with no such time there is none, and the reason."""
    step = lambda n: 0.010 + 0.020 * n / 8
    got, longer = load.full_batch([(p, None) for p in _points(range(0, 160, 20), 264, step, joined)], 264)
    assert got["median_ns"] == pytest.approx(30e6, rel=1e-6) and got["open_at_once"] == 8 and not longer and got["full_s"] > 1
    got, longer = load.full_batch([(p, None) for p in _points(range(0, 480, 60), 264, step, joined)], 264)
    assert got["median_ns"] is None and longer and got["open_at_once"] == 5 and "5 of 8 at once" in got["why"]
    got, longer = load.full_batch([(p, None) for p in _points([0] * 7, 264, step)] + [([], "HTTP 500: no")], 264)
    assert got["median_ns"] is None and not longer and got["ok"] == 7 and "1 of 8 requests failed: HTTP 500" in got["why"]
    got, longer = load.full_batch([(p, None) for p in _points([0] * 8, 20, step)], 264)
    assert got["median_ns"] is None and not longer and "ended at 20 tokens" in got["why"]


def test_compute_s_decode_is_the_full_batch_s_as_the_engine_steps_it(load, tmp_path):
    """Against an engine that gives every stream a token a step, its step longer the more it holds, and begins the
    `k`-th request 40 k steps in, so the first reply of 264 tokens ends before the eighth begins: the replies are asked
    for again, longer, and the decode is what the engine's own steps took with all eight."""
    engine = _Stepper(8, 40)
    out = tmp_path / "compute.json"
    try:
        load.main(["compute", "--url", engine.url, "--vocab", "5000", "--lengths", "", "--contexts", "", "--batches", "8", "-o", str(out)])
    finally:
        engine.stop()
    got = json.loads(out.read_text())["decode"]["8"]
    assert got["open_at_once"] == 8 and got["reply_tokens"] == 528 and got["ok"] == 8
    assert got["median_ns"] / 1e9 == pytest.approx(engine.full_step(), rel=0.2)
    few = sum(engine.steps[1]) / len(engine.steps[1])
    assert got["median_ns"] / 1e9 > 1.5 * few                       # and not a stream's alone


class _Stepper:
    """An engine of one step at a time, `n` requests a batch: see the test above. Its events say the tokens so far, as
    vLLM's do when asked to, and join two steps' tokens now and then."""

    def __init__(self, n, apart):
        self.n, self.apart, self.lock, self.streams, self.steps, self.over = n, apart, threading.Lock(), [], collections.defaultdict(list), False
        me = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert body["stream_options"]["continuous_usage_stats"] is True
                self.send_response(200)
                self.end_headers()
                s = dict(out=self.wfile, want=body["max_tokens"], sent=0, done=threading.Event())
                with me.lock:
                    s["place"] = len(me.streams)
                    me.streams.append(s)
                s["done"].wait()
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]
        for f in (self.srv.serve_forever, self.engine):
            threading.Thread(target=f, daemon=True).start()

    def engine(self):
        k = 0
        while not self.over:
            with self.lock:
                batch = [s for s in self.streams[-(len(self.streams) % self.n or self.n):] if s["sent"] < s["want"]] if self.streams else []
            on = [s for s in batch if k >= s["place"] % self.n * self.apart]
            t0 = time.monotonic()
            time.sleep(0.001 + 0.002 * len(on))
            for s in on:
                s["sent"] += 1
                if s["sent"] % 5 != 3 or s["sent"] == s["want"]:
                    usage = {"prompt_tokens": 1, "completion_tokens": s["sent"]}
                    s["out"].write(b"data: " + json.dumps({"choices": [{"text": "a"}], "usage": usage}).encode() + b"\n\n")
                    if s["sent"] == s["want"]:
                        s["out"].write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\ndata: [DONE]\n\n")
                        s["done"].set()
            if on:
                self.steps[len(on)].append(time.monotonic() - t0)
            k = k + 1 if batch else 0

    def full_step(self):
        return sum(self.steps[self.n]) / len(self.steps[self.n])

    def stop(self):
        self.over = True
        self.srv.shutdown()


@pytest.mark.parametrize("args, fail, what", [
    ("--lengths 64,128,256,512 --contexts 128 --batches 1", lambda b: len(b["prompt"]) == 512, "the prefill of 512 tokens after 0 held"),
    ("--lengths 64,128,256 --contexts 128 --batches 1,2", lambda b: b["max_tokens"] == 258, "the decode of a batch of 2")])
def test_compute_with_a_length_or_a_batch_that_never_worked_has_failed(load, engine, tmp_path, capsys, args, fail, what):
    """The constants were fitted from the prompts that worked, the decode left null, and the phase was done for good."""
    engine.fail = fail
    out = tmp_path / "compute.json"
    base = ["compute", "--url", engine.url, "--vocab", "5000", "--news", "64", "--repeats", "2", "-o", str(out)] + args.split()
    assert load.main(base) == 1
    got = json.loads(out.read_text())
    assert got["failed"] == [what] and got["fit"] is not None and what + ": " in capsys.readouterr().err
    n, was = [0], engine.fail                               # one try of several: said, and the rest stands
    engine.fail = lambda b: was(b) and "decode" not in what and n.__setitem__(0, n[0] + 1) is None and n[0] == 1
    assert load.main(base) == 0
    assert json.loads(out.read_text())["failed"] == [] and ("1 of 2 failed" in capsys.readouterr().err) == ("prefill" in what)


def test_the_fit_takes_the_held_tokens_the_engine_reports(load, monkeypatch, tmp_path, capsys):
    """An engine that holds nothing of a context prefills all of it: fitted as if held, the constants were wrong (101 ms
    for 30) and nothing said so."""
    a, b, c, says = 0.03, 2.4e-6, 1.7e-11, {}
    for holds in (True, False):
        seen = {}

        def answer(url, model, prompt, max_tokens, *rest, **more):
            toks = prompt.count(",") + 1
            key = prompt[:200]
            k, seen[key] = (seen.get(key, 0) if holds else 0), toks
            n = toks - k
            return a + b * n + c * n * (k + n / 2), 1.0, dict(prompt_tokens=toks, prompt_tokens_details=dict(cached_tokens=k)), None
        monkeypatch.setattr(load, "stream", answer)
        out = tmp_path / "compute.json"
        assert load.main(["compute", "--lengths", "1024,16384,131072", "--contexts", "65536", "--news", "1024,16384", "--batches", "", "--repeats", "1", "-o", str(out)]) == 0
        f, says[holds] = json.loads(out.read_text())["fit"], capsys.readouterr().err
        assert [f[x] for x in ("prefill_a_ns", "prefill_b_ns", "prefill_c_fs")] == pytest.approx([a * 1e9, b * 1e9, c * 1e15], rel=1e-3), (holds, f)
    assert "held less" not in says[True] and "0 of 65536 tokens" in says[False]


def test_compute_with_no_answer_fits_nothing(load, tmp_path):
    out = tmp_path / "compute.json"
    rc = load.main(["compute", "--url", "http://127.0.0.1:9", "--timeout", "2", "--lengths", "64", "--contexts", "", "--batches", "1",
                    "--repeats", "1", "-o", str(out)])
    got = json.loads(out.read_text())
    assert rc == 1 and got["fit"] is None and "case" not in got and got["decode"]["1"]["median_ns"] is None


def test_g1_reads_vllm_s_kv_cache_against_the_case_s(load, tmp_path, capsys):
    log = tmp_path / "vllm.log"
    log.write_text("INFO GPU KV cache size: 1,000 tokens\nINFO GPU KV cache size: 26,939,184 tokens\n")
    assert load.main(["g1", str(log), "--params", *map(str, PARAMS)]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["vllm_tokens"] == 26_939_184 and got["case_tokens"] == (1325357880320 - 1207959552) // 49152
    log.write_text("nothing\n")
    assert load.main(["g1", str(log), "--params", *map(str, PARAMS)]) == 1


# ---------------------------------------------------------------- b200.sh

SH = KV / "b200.sh"
FAKE_VLLM = r'''#!PYTHON
"""A stand-in for `vllm serve`: its log's KV cache line, and the endpoints b200_load.py uses."""
import http.server, json, os, signal, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
print("INFO GPU KV cache size: 1,000 tokens", flush=True)
print("ARGS " + " ".join(sys.argv[1:]), flush=True)
import resource
print("NOFILE %d" % resource.getrlimit(resource.RLIMIT_NOFILE)[0], flush=True)
print("HF_HOME %s hf_token=%s" % (os.environ.get("HF_HOME"), os.environ.get("HF_TOKEN")), flush=True)
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if os.environ.get("FAKE_MUTE"):
            __import__("time").sleep(1000)
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"data": []}\n')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if os.environ.get("FAKE_DIES"):
            print("CUDA error", flush=True); os._exit(1)
        self.send_response(200); self.end_headers()
        n = min(2, body["max_tokens"])
        for _ in range(n):
            self.wfile.write(b'data: {"choices": [{"text": "a"}]}\n\n')
        u = {"prompt_tokens": len(body["prompt"]), "completion_tokens": n}
        self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": u}).encode() + b"\n\ndata: [DONE]\n\n")
if os.environ.get("FAKE_WORKER"):                       # a GPU worker that outlives the server, as after a kill -9
    import subprocess
    subprocess.Popen(["sh", "-c", "trap '' TERM; while :; do sleep 1; done", sys.argv[0]])
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''
FAKE_TRACE = r'''#!PYTHON
# a stand-in for aeiou-trace, as strict as it is: `capture` refuses a directory that is not empty, a missing --root,
# an OUT under one, and a second capture on the host; it stays the command's parent, passes a TERM on to it alone, and
# ends once every process it left has ended, `$FAKE_CONVERT_S` seconds later; `metrics` needs the trace
import ctypes, os, signal, sys, time
args = sys.argv[1:]
if args == ["--version"]:
    print("aeiou-trace 0.0.0"); sys.exit(0)
command = []
if "--" in args:
    command = args[args.index("--") + 1:]; args = args[:args.index("--")]
what, out = args[0], args[args.index("-o") + 1]
roots = [args[i + 1] for i, a in enumerate(args) if a == "--root"]
here = os.path.dirname(os.path.abspath(__file__))
def refuse(why):
    print("aeiou-trace %s: %s" % (what, why), file=sys.stderr); sys.exit(1)
if what == "metrics":
    if not os.path.isfile(args[-1]):
        refuse("%s: No such file or directory" % args[-1])
    open(os.path.join(here, "calls"), "a").write("%s %s\n" % (what, out))
    open(out, "w").write(open(args[-1]).read().splitlines()[-1] + "\n"); sys.exit(0)     # the trace's last line
if os.path.isdir(out) and os.listdir(out):
    refuse("%s: is not empty: a capture directory is new or empty" % out)
for r in roots:
    if not os.path.isdir(r):
        refuse("root: %s: not a directory" % r)
    if (out + "/").startswith(r + "/"):
        refuse("output-outside-roots: %s is under --root %s" % (out, r))
held = os.path.join(here, "capturing")
if os.path.exists(held) and os.path.isdir("/proc/" + open(held).read()):
    refuse("alone: another capture runs on this host (pid %s)" % open(held).read())
open(held, "w").write(str(os.getpid()))
open(os.path.join(here, "calls"), "a").write("%s %s\n" % (what, out))
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "syscalls.bin"), "w").write("raw\n")
ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)                                 # PR_SET_CHILD_SUBREAPER
pid = os.fork()
if not pid:
    os.execvp(command[0], command)
signal.signal(signal.SIGTERM, lambda n, f: os.kill(pid, n))
status = 0
while True:
    try:
        p, st = os.wait()
    except ChildProcessError:
        break
    if p == pid:
        status = st
if os.environ.get("FAKE_NO_ROOM") and command[0] != "true":
    os.unlink(held); refuse("writing trace.txt: No space left on device (os error 28)")
with open(os.path.join(out, "trace.txt"), "w") as f:
    end = time.time() + float(os.environ.get("FAKE_CONVERT_S", "0"))
    while time.time() < end:
        f.write("a line\n"); f.flush(); time.sleep(0.1)
    f.write("trace\n")
open(os.path.join(out, "capture.json"), "w").write(os.environ.get("FAKE_RECORD") or '{"complete": true}\n')
os.unlink(held)
sys.exit(os.waitstatus_to_exitcode(status) % 256)
'''
FAKE_LMCACHE = r'''#!PYTHON
# a stand-in for `lmcache server`: a chunk's file under each adapter's base_path, as the real one leaves them
import json, os, signal, sys
import http.server, threading
print("lmcache " + " ".join(sys.argv[1:]), flush=True)
opt = lambda name, default: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
class H(http.server.BaseHTTPRequestHandler):            # its metrics are here, and on no --prometheus-port (0.5.5)
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"# HELP x\nlmcache_mp_active_prefetch_jobs 0.0\n")
try:
    srv = http.server.ThreadingHTTPServer((opt("--http-host", "0.0.0.0"), int(opt("--http-port", "8080"))), H)
except OSError as e:
    print("ERROR: %s" % e, flush=True); sys.exit(1)
threading.Thread(target=srv.serve_forever, daemon=True).start()
for i, a in enumerate(sys.argv):
    if a == "--l2-adapter":
        d = json.loads(sys.argv[i + 1])["base_path"]
        os.makedirs(d, exist_ok=True); open(os.path.join(d, "chunk"), "w").write("x")
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
while True:
    signal.pause()
'''
FAKE_AEIOU = r'''#!/bin/sh
# a stand-in for aeiou: `datagen` and `run` leave files under --root; `run`'s results directory is $results-<time>/
[ "$1" = --version ] && { echo "aeiou 0.0.0"; exit 0; }
echo "$*" >> "$(dirname "$0")/calls"
what=$1; root=; results=
while [ $# -gt 0 ]; do case "$1" in --root) root=$2; shift 2 ;; --results) results=$2; shift 2 ;; *) shift ;; esac; done
[ "$what" = dry-run ] && echo "demand 5b3806ddaa4308e9"
[ -n "$root" ] && { echo x > "$root/$what.kv" || exit 1; }
[ -n "$results" ] && { mkdir -p "$results-20260101T000000Z" && echo '{}' > "$results-20260101T000000Z/report.json"; }
exit "${FAKE_AEIOU_RC:-0}"
'''


FAKE_DF = r'''#!/bin/sh
# df, the free space `df -P -B1000000000 DIR` asks for: $FAKE_FREE_GB (GB of 10^9), or $FAKE_FREE_G3, _G4, _HF under those
[ "$1 $2" = "-P -B1000000000" ] || exec /usr/bin/df "$@"
case "$(readlink -f "$3")" in */g3*) FAKE_FREE_GB=${FAKE_FREE_G3:-$FAKE_FREE_GB} ;; */g4*) FAKE_FREE_GB=${FAKE_FREE_G4:-$FAKE_FREE_GB} ;; */out*) ;; *) FAKE_FREE_GB=$FAKE_FREE_HF ;; esac
echo "Filesystem 1000000000-blocks Used Available Capacity Mounted on"
echo "/dev/fake 99999 1 ${FAKE_FREE_GB:-20000} 1% /"
'''


FAKE_CURL = r'''#!/bin/sh
# curl, Hugging Face's answer $FAKE_HF (its HTTP status); the token, from standard input, kept for the test to read
case "$*" in *huggingface.co*/config.json*) cat > "$(dirname "$0")/curl.in"; echo "$*" > "$(dirname "$0")/curl.args"; printf '%s' "${FAKE_HF:-200}"; exit ;; esac
exec /usr/bin/curl "$@"
'''
FAKE_LN = r'''#!/bin/sh
# ln between two file systems (OUT and the tiers, which a test keeps on one), unless $FAKE_ONE_FS names a part of the target
last=; for a in "$@"; do last=$a; done
case "$last" in *"${FAKE_ONE_FS:-no such path}"*) exec /usr/bin/ln "$@" ;; esac
echo "ln: failed to create hard link: Invalid cross-device link" >&2; exit 1
'''


FAKE_LAUNCH = r'''#!/bin/sh
# aeiou-launch itself when its ssh is replaced, which starts nothing; else the command once, here, its hosts kept
case "${AEIOU_RSH:-} $*" in echo\ *|*" --version"*) false ;; esac || exec sh "LAUNCH" "$@"
hosts=; while [ "$1" != -- ]; do hosts="$hosts $1"; shift; done; shift; echo "$hosts" >> "$(dirname "$0")/launched"; exec "$@"
'''.replace("LAUNCH", str(ROOT / "runner" / "aeiou-launch"))


FAKE_SSH = r'''#!/bin/sh
# ssh to a node: its options kept, the command run here; $FAKE_DOWN does not answer, $FAKE_HANGS never ends, $FAKE_OLD has
# another release, $FAKE_BARE none
echo "$*" >> "$(dirname "$0")/ssh.args"
while :; do case "$1" in -o) shift 2 ;; *) break ;; esac; done
case "$1" in
    "${FAKE_DOWN:-}") echo "ssh: connect to host $1 port 22: Connection timed out" >&2; exit 255 ;;
    "${FAKE_HANGS:-}") exec sleep 100 ;;
    "${FAKE_OLD:-}") echo "aeiou 0.0.1"; exit ;;
    "${FAKE_BARE:-}") echo "sh: 1: /opt/aeiou/bin/aeiou: not found" >&2; exit 127 ;;
esac
shift; exec sh -c "$*"
'''


PORTS = iter(())


def _free_port():
    """A port nothing listens on by IPv4 or IPv6: the kit's check looks at both, and an NFS client's helpers listen by
    IPv6 alone on ports an IPv4 bind still gets. Each is given once, from numbers of this test process alone, below
    those the kernel gives to whoever asks for any: of three of these, two were now and then the same, which the kit refuses."""
    import socket
    global PORTS
    low = int(pathlib.Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
    six = socket.has_dualstack_ipv6()
    while True:
        port = next(PORTS, None)
        if port is None:
            span = max((min(low, 32768) - 12000) // 16, 1)
            first = 12000 + span * (int(re.sub(r"\D", "", os.environ.get("PYTEST_XDIST_WORKER", "0")) or 0) % 16)
            PORTS = iter(range(first, first + span))
            continue
        with socket.socket(socket.AF_INET6 if six else socket.AF_INET) as s:
            if six:
                s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            try:
                s.bind(("::" if six else "127.0.0.1", port))
            except OSError:
                continue
            return port


@pytest.fixture
def node(tmp_path):
    """A node of stand-ins: `vllm`, `lmcache`, root, eight B200s, and the release's tools, and the settings b200.sh reads."""
    bin_, rel, mods = tmp_path / "path", tmp_path / "aeiou", tmp_path / "mods"
    for d in (bin_, rel / "bin", mods, tmp_path / "g3", tmp_path / "g4"):
        d.mkdir(parents=True)
    (rel / "workloads").symlink_to(ROOT / "workloads")
    for f, text in ((bin_ / "vllm", FAKE_VLLM), (bin_ / "lmcache", FAKE_LMCACHE),
                    (bin_ / "id", '#!/bin/sh\n[ "$1" = -u ] && { echo 0; exit; }\nexec /usr/bin/id "$@"\n'),
                    (bin_ / "nvidia-smi", '#!/bin/sh\nfor i in 1 2 3 4 5 6 7 8; do echo "NVIDIA B200"; done\n'),
                    (bin_ / "df", FAKE_DF), (bin_ / "ln", FAKE_LN), (bin_ / "ssh", FAKE_SSH), (bin_ / "curl", FAKE_CURL), (rel / "bin" / "aeiou-trace", FAKE_TRACE), (rel / "bin" / "aeiou", FAKE_AEIOU),
                    (rel / "bin" / "aeiou-launch", FAKE_LAUNCH)):
        f.write_text(text.replace("PYTHON", sys.executable))
        f.chmod(0o755)
    (mods / "vllm.py").write_text('__version__ = "0.30.0"\n')
    (mods / "lmcache.py").write_text('__version__ = "0.5.5"\n')
    env = dict(os.environ, PATH="%s:%s" % (bin_, os.environ["PATH"]), AEIOU=str(rel), OUT=str(tmp_path / "out"), PY=sys.executable,
               PYTHONPATH="%s:%s" % (ROOT / "builder", mods), G3_DIR=str(tmp_path / "g3"), G4_DIR=str(tmp_path / "g4"), PORT=str(_free_port()),
               SPORT=str(_free_port()), PROM=str(_free_port()), POLL_S="1", READY_S="60", B200_ENV=str(tmp_path / "none.env"),
               COMPUTE_ARGS="--lengths 64,128,256 --contexts 128 --news 64 --batches 1,2 --repeats 1 --vocab 5000",
               LOAD_ARGS="--set warmup_s=1 --set measured_s=2 --set sessions_copy=1 --drain-s 5 --metrics-every 0 --vocab 5000")
    env.pop("HF_TOKEN", None)
    (tmp_path / "temp").mkdir()
    env["TMPDIR"] = str(tmp_path / "temp")
    env["MEM_ROOT"] = str(tmp_path / "mem")
    _memory(tmp_path / "mem", 2000)
    return tmp_path, env


def _memory(root, available, cgroup="0::/\n", **limits):
    """What the kernel says of the host's memory, `available` in 2^30 bytes, and of a container's: each limit a file's."""
    for f, text in {"proc/meminfo": "MemTotal: %d kB\nMemAvailable:   %d kB\n" % (2300 << 20, available << 20),
                    "proc/self/cgroup": cgroup, **{"sys/fs/cgroup/" + k: v for k, v in limits.items()}}.items():
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text(text)


def _sh(env, *args, cwd=None):
    return subprocess.run(["sh", str(SH), *args], env=env, capture_output=True, text=True, cwd=cwd, timeout=300)


def test_the_plan_runs_every_phase_in_order_of_value_and_nothing_else(node):
    tmp, env = node
    env.update(HOSTS="n1 n2", SEEDS="7 8")
    assert _sh(dict(env, G3_DIR=""), "plan").returncode == 1
    r = _sh(env, "plan")
    assert r.returncode == 0, r.stderr
    order = [line.split(": ")[1] for line in r.stderr.splitlines() if line.endswith("start (about 0.2 h)") or "start (about" in line]
    assert order == ["corpus", "compute", "floor-7", "floor-corpus-7", "floor-g4-7", "suite", "floor-8"]
    assert "HOSTS without RESULTS_SHARED" in r.stderr and "aeiou-launch n1" not in r.stderr and "check:" not in r.stderr
    assert "--root %s/g3/aeiou-b200-g3 --root %s/g4/aeiou-b200-g4-" % (tmp, tmp) in r.stderr
    assert not (tmp / "out").exists()                   # the plan writes nothing of OUT's
    env.update(RESULTS_SHARED="/shared", CORPUS="0")
    r = _sh(env, "plan")
    assert "aeiou-launch n1 n2 -- " in r.stderr and "--replicas 2" in r.stderr and "/shared/aeiou-b200-run2" in r.stderr
    assert "corpus" not in r.stderr.replace("cc-traces", "")
    # a state is its seed's: each datagen is given the seed of the run after it, or that run is refused (2026-12-29)
    made = [line for line in r.stderr.splitlines() if "aeiou datagen " in line]
    assert len(made) == 2 and all("--seed 1 " in line for line in made), made


def test_hosts_are_counted_as_aeiou_launch_expands_them(node):
    """`n[1-4]` is four nodes to aeiou-launch: four replicas and four times the room, whatever files lie about."""
    tmp, env = node
    shared = tmp / "shared"
    shared.mkdir()
    env.update(HOSTS="n[1-3] r1", RESULTS_SHARED=str(shared), SEEDS="1", CORPUS="0")
    (tmp / "n1").write_text("")
    r = _sh(env, "plan", cwd=tmp)
    ran = [line for line in r.stderr.splitlines() if "aeiou-launch" in line]
    assert len(ran) == 2 and all("aeiou-launch n1 n2 n3 r1 -- " in x and "--replicas 4 " in x for x in ran), r.stderr
    r = _sh(env, "check", cwd=tmp)
    assert r.returncode == 0 and "HOSTS is 4 nodes: n1 n2 n3 r1" in r.stderr, r.stderr
    r = _sh(dict(env, FAKE_FREE_G4="20000"), "suite", cwd=tmp)          # 25.6 TB needed
    assert "25600 GB free the run across 4 nodes needs" in (tmp / "out" / "suite" / "phase.log").read_text(), r.stderr
    r = _sh(dict(env, HOSTS="n[1-"), "check")
    assert r.returncode == 1 and "HOSTS" in r.stderr and "unbalanced bracket" in r.stderr, r.stderr


def test_the_check_tries_every_node_of_hosts_as_aeiou_launch_reaches_it(node):
    """A node that does not answer was found when the suite's run across nodes began, at the end of the day."""
    tmp, env = node
    shared, log = tmp / "shared", tmp / "path" / "ssh.args"
    shared.mkdir()
    r = _sh(env, "check")
    assert r.returncode == 0 and not log.exists()               # no HOSTS: no ssh
    env.update(HOSTS="n[1-4]", RESULTS_SHARED=str(shared), HOSTS_S="8")
    r = _sh(env, "check")
    assert r.returncode == 0 and "all 4 answer, with aeiou 0.0.0" in r.stderr, r.stderr
    tried = log.read_text().splitlines()
    assert len(tried) == 4 and all("BatchMode=yes" in x and "ConnectTimeout" in x for x in tried)       # no prompt, no long wait
    t0 = time.monotonic()
    bad = dict(env, FAKE_DOWN="n1", FAKE_HANGS="n2", FAKE_OLD="n3", FAKE_BARE="n4")
    r = _sh(bad, "check")
    assert r.returncode == 1 and time.monotonic() - t0 < 60 and not _left(tmp), (r.stderr, _left(tmp))
    for why in ("n1 does not answer.*Connection timed out", "n2 does not answer", "n3 has aeiou 0.0.1, this node aeiou 0.0.0", "n4 does not answer.*not found"):
        assert re.search("check: HOSTS: " + why, r.stderr), (why, r.stderr)
    assert list((tmp / "temp").iterdir()) == []                 # aeiou-launch's own, which its time ran out on (RC4)
    r = _sh(bad, "suite")
    assert r.returncode == 1 and "nothing started" in r.stderr and not (tmp / "out" / "suite").exists(), r.stderr
    log.unlink()
    r = _sh(bad, "compute")                                     # no phase of this node's alone waits for the others
    assert "compute: done" in r.stderr and not log.exists()
    r = _sh(dict(bad, SUITE="0"), "check")
    assert r.returncode == 0 and not log.exists()


def test_what_only_a_done_phase_needs_does_not_stop_the_others(node, tmp_path):
    """A node of HOSTS that is down, or a host short of G2's memory, stops `all` only while a phase that needs it is to come."""
    tmp, env = node
    shared = tmp / "shared"
    shared.mkdir()
    env.update(HOSTS="n[1-2]", HOSTS_S="8", FAKE_DOWN="n2", CORPUS="0", SEEDS="1 2")
    r = _sh(env, "check")                                       # the run across nodes is left out: nobody is asked
    assert r.returncode == 0 and "does not answer" not in r.stderr and "HOSTS without RESULTS_SHARED" in r.stderr, r.stderr
    env.update(RESULTS_SHARED=str(shared))
    r = _sh(env, "check")
    assert r.returncode == 1 and "n2 does not answer" in r.stderr, r.stderr
    done = lambda p: ((tmp / "out" / p).mkdir(parents=True, exist_ok=True), (tmp / "out" / p / "DONE").write_text("x"))
    done("suite")
    r = _sh(env, "check")
    assert r.returncode == 0 and "does not answer" not in r.stderr, r.stderr
    _memory(tmp / "mem", 100)
    r = _sh(env, "check")
    assert r.returncode == 1 and "GB of memory may be used here" in r.stderr, r.stderr
    for p in ("floor-1", "floor-g4-1", "floor-2"):
        done(p)
    r = _sh(env, "check")
    assert r.returncode == 0 and "of memory may be used here" not in r.stderr, r.stderr


def test_seeds_are_words_whatever_blanks_are_about_them(node):
    tmp, env = node
    r = _sh(dict(env, SEEDS="  7   8 "), "plan")
    assert r.returncode == 0 and "floor-g4-7" in r.stderr + r.stdout and "floor-8" in r.stderr + r.stdout, r.stderr
    assert "floor- " not in r.stderr and "floor-g4- " not in r.stderr and "floor-:" not in r.stderr, r.stderr
    r = _sh(dict(env, SEEDS="  "), "check")
    assert r.returncode == 1 and "SEEDS names no seed" in r.stderr, r.stderr


def test_a_phase_runs_once_and_one_past_the_budget_is_skipped(node):
    tmp, env = node
    out = tmp / "out"
    out.mkdir()
    (out / "started").write_text(str(int(time.time()) - 3 * 3600))
    env.update(BUDGET_H="4.5", BUDGET_FROM="first")                         # room for the compute phase on a slow machine, not for a floor
    r = _sh(dict(env, DRY="1"), "compute")              # a dry run marks nothing done
    assert r.returncode == 0 and "compute: done" in r.stderr and not (out / "compute").exists(), r.stderr
    r = _sh(env, "compute")
    assert r.returncode == 0 and (out / "compute" / "DONE").exists(), r.stderr
    assert "done before" in _sh(env, "compute").stderr
    r = _sh(env, "floor-3")
    assert "skipped" in r.stderr and "budget: 3.0" in (out / "floor-3" / "SKIPPED").read_text()
    assert "*" not in _sh(dict(env, OUT=str(tmp / "nothing yet")), "status").stderr
    s = _sh(env, "status")
    assert "compute            done" in s.stderr and "floor-3            skipped" in s.stderr
    assert [p.name for p in (out / "pack").glob("b200-results-*.tar.gz")]


def test_the_budget_counts_from_the_all_at_work_not_one_that_never_began(node):
    """An `all` refused by its checks, or one of another day, left the hour it was typed: the next skipped every phase."""
    tmp, env = node
    env.update(SEEDS="1", CORPUS="0", SUITE="0", BUDGET_H="12")
    r = _sh(dict(env, FAKE_FREE_G3="5"), "all")
    assert r.returncode == 1 and "nothing started" in r.stderr and not (tmp / "out" / "started").exists(), r.stderr
    (tmp / "out" / "started").write_text(str(int(time.time()) - 13 * 3600))
    r = _sh(dict(env, BUDGET_FROM="first"), "all")
    assert r.returncode == 3 and "compute: skipped, budget: 13.0" in r.stderr, r.stderr
    r = _sh(env, "compute")                                 # a phase alone: its own hours
    assert "compute: done" in r.stderr, r.stderr
    r = _sh(env, "all")
    assert r.returncode == 0 and "floor-1: done" in r.stderr and "floor-g4-1: done" in r.stderr and "status after 0.0" in r.stderr, r.stderr
    assert "BUDGET_FROM" in _sh(dict(env, BUDGET_FROM="yesterday"), "check").stderr


@pytest.mark.parametrize("phase", ["floor-abc", "floor-", "floor-corpus-", "floor-corpus-1x", "floor-g4-one", "floor-corpus", "floor-g4"])
def test_a_phase_with_no_seed_starts_nothing(node, phase):
    """It loaded the engine, minutes of eight GPUs, before the load client refused the seed."""
    tmp, env = node
    r = _sh(env, phase)
    assert r.returncode == 2 and "whole number" in r.stderr and phase in r.stderr, r.stderr
    assert not (tmp / "out").exists()
    r = _sh(dict(env, SEEDS="1 2,3"), "check")
    assert r.returncode == 1 and "SEEDS" in r.stderr and "2,3" in r.stderr, r.stderr


@pytest.mark.parametrize("name, args, why", [
    ("LOAD_ARGS", "--mesured 5", "--mesured"), ("LOAD_ARGS", "--set measured_s", "NAME=VALUE"), ("LOAD_ARGS", "--set measured_s=5m", "measured_s=5m"),
    ("LOAD_ARGS", "--set mesured_s=5", "mesured_s"), ("LOAD_ARGS", "--fit /none.json", "/none.json"), ("LOAD_ARGS", "--set history_s=5", "history"),
    ("LOAD_ARGS", "--fit %s" % (KV / "trees.fit.json"), "--trace"),      # the corpus's run gives its own
    ("COMPUTE_ARGS", "--batch-sizes 1", "--batch-sizes"), ("COMPUTE_ARGS", "--batches 1,x", "--batches"), ("COMPUTE_ARGS", "--repeats two", "--repeats")])
def test_a_mistyped_flag_of_the_load_is_refused_before_an_engine_starts(node, name, args, why):
    """It was the load client's to refuse, once the engine had loaded; a misspelled --set was never refused at all, and
    ran the case's own hour. The client's own parser says so, to `check` and before every phase."""
    tmp, env = node
    env[name] = args
    for cmd in ("check", "compute", "floor-1"):
        r = _sh(env, cmd)
        assert r.returncode == 1 and name in r.stderr and why in r.stderr and "Traceback" not in r.stderr, r.stderr
        assert not (tmp / "out" / "compute").exists() and not (tmp / "out" / "floor-1").exists()


@pytest.mark.parametrize("name, value", [
    ("READY_S", "60m"), ("READY_S", "0"), ("TRACE_GB", "75GB"), ("TRACE_GB", "08"), ("G2_GB", "490GB"), ("G3_GB", "7TB"), ("G4_GB", "x"), ("G3_GB", "0"),
    ("PORT", "abc"), ("PORT", "99999"), ("PROM", "metrics"), ("SPORT", None), ("CORPUS", "yes"), ("SUITE", "no"), ("BUDGET_H", "17h"), ("BUDGET_H", "abc")])
def test_a_setting_of_the_wrong_kind_is_refused_by_name(node, name, value):
    """`READY_S=60m` was an error at each look and no limit, `BUDGET_H=abc` no budget, `G3_GB=7TB` broke LMCache's own
    JSON after an hour, and `SUITE=no` ran the suite: the check passed for each."""
    tmp, env = node
    env[name] = env["PORT"] if value is None else value
    for cmd in ("check", "compute", "plan"):
        r = _sh(env, cmd)
        assert r.returncode == 1 and re.search(r"check: .*\b%s\b" % name, r.stderr) and "Illegal" not in r.stderr, r.stderr
        assert "start (" not in r.stderr and not (tmp / "out" / "compute").exists()
    assert _sh(dict(env, DRY="yes"), "compute").returncode == 2


def test_the_kinds_a_setting_may_have_are_taken(node):
    tmp, env = node
    r = _sh(dict(env, G2_GB="100.5", G3_GB="1000", BUDGET_H="0.0", TRACE_GB="0", CORPUS="0", SEEDS="1"), "plan")
    assert r.returncode == 0 and "floor-1: start" in r.stderr, r.stderr
    assert _sh(dict(env, BUDGET_H="20.5"), "check").returncode == 0


def test_a_line_of_b200_env_that_the_shell_takes_for_a_command_stops_the_check(node):
    """`HOSTS=n1 n2` runs `n2` with HOSTS set for it alone: the run across nodes was left out, and the check passed."""
    tmp, env = node
    for k in ("SEEDS", "HOSTS"):
        env.pop(k, None)
    f = tmp / "b200.env"
    env["B200_ENV"] = str(f)
    for text, why in (("HOSTS=n1 n2\n", "n2: not found"), ("SEEDS=1 2 3\n", "2: not found"), ("G3_GB = 5\n", "G3_GB: not found")):
        f.write_text(text + "CORPUS=0\n")
        for cmd in ("check", "compute", "plan"):
            r = _sh(env, cmd)
            assert r.returncode == 1 and "check: %s: " % f in r.stderr and why + ": a value of several words needs quotes" in r.stderr, r.stderr
    f.write_text("HOSTS=\"n1 n2\"\nexport SEEDS='1 2'\nBUGDET_H=9\nHF_ENDPOINT=http://127.0.0.1:9\nCORPUS=0\n[ -d /nowhere ] && SUITE=0\n")
    r = _sh(env, "check")
    assert r.returncode == 0 and "HOSTS is 2 nodes" in r.stderr and "sets BUGDET_H, no setting" in r.stderr and "HF_ENDPOINT" not in r.stderr, r.stderr


def test_a_failed_phase_is_marked_and_the_next_still_runs(node):
    tmp, env = node
    env.update(CORPUS_URL="file://%s/nowhere.jsonl" % tmp, CORPUS_PREFIX="0")
    r = _sh(env, "corpus")
    assert r.returncode == 1 and "corpus: FAILED" in r.stderr
    assert (tmp / "out" / "corpus" / "FAILED").read_text().strip() != "0"
    (tmp / "src.jsonl").write_text('{"hash_id_scope": "local", "block_size": 64, "requests": []}\n')       # none is refused (RC5)
    env.update(CORPUS_URL="file://%s/src.jsonl" % tmp)
    r = _sh(env, "corpus")
    assert "corpus: done" in r.stderr and not (tmp / "out" / "corpus" / "FAILED").exists()


def test_the_check_names_every_problem_and_starts_nothing(node):
    tmp, env = node
    env.update(G3_DIR=str(tmp / "missing"), OUT=str(tmp / "g4" / "out"))
    for f in (tmp / "path" / "id", tmp / "aeiou" / "bin" / "aeiou", tmp / "aeiou" / "bin" / "aeiou-launch"):
        f.unlink()
    r = _sh(env, "all")
    assert r.returncode == 1 and "nothing started" in r.stderr
    for why in ("G3_DIR is not a directory", "OUT is under", "aeiou not found", "aeiou-launch not found"):
        assert why in r.stderr, why
    assert ("run as root" in r.stderr) == (os.geteuid() != 0)
    assert not (tmp / "g4" / "out" / "compute").exists()
    r = _sh(env, "bogus")
    assert r.returncode == 2 and "sh b200.sh check" in r.stderr


def test_compute_and_a_floor_start_the_engine_measure_and_stop_it(node):
    tmp, env = node
    r = _sh(env, "compute")
    out = tmp / "out"
    assert "compute: done" in r.stderr, r.stderr + (out / "compute" / "phase.log").read_text()
    assert json.loads((out / "compute" / "compute.json").read_text())["fit"] is not None
    assert json.loads((out / "compute" / "g1.json").read_text())["vllm_tokens"] == 1000
    assert "--kv-transfer-config" not in (out / "compute" / "vllm.log").read_text()     # vLLM alone
    (tmp / "g3" / "aeiou-b200-g3").mkdir()
    (tmp / "g3" / "aeiou-b200-g3" / "old").write_text("x")
    r = _sh(env, "floor-g4-1")
    log = (out / "floor-g4-1" / "phase.log").read_text()
    assert "floor-g4-1: done" in r.stderr, r.stderr + log
    assert not (tmp / "g3" / "aeiou-b200-g3" / "old").exists()                       # G3 starts empty
    rows = [json.loads(x) for x in (out / "floor-g4-1" / "run.jsonl").read_text().splitlines()]
    assert rows[0]["sessions"] == 1 and "summary" in rows[-1]
    server = (out / "floor-g4-1" / "server.log").read_text()
    # the case's tiers: LMCache's capacities are in 2^30 bytes (`fs_native`'s and L1's, 0.5.5's source)
    vals = {k: v["default"] for f in PARAMS for k, v in json.loads(f.read_text())["params"].items()}
    assert 490 << 30 == vals["g2_bytes"]
    gb = [json.loads(x)["max_capacity_gb"] for x in re.findall(r"--l2-adapter (\{.*?\}\})", server)]
    assert len(gb) == 2 and all(0 <= vals["g3_bytes"] - (g << 30) < 1 << 30 for g in gb), gb
    assert "aeiou-b200-g3" in server and "aeiou-b200-g4-" in server and "--l1-size-gb 490" in server
    assert "LMCacheMPConnector" in (out / "floor-g4-1" / "vllm.log").read_text()
    calls = (tmp / "aeiou" / "bin" / "calls").read_text().split("\n")
    assert calls[0] == "capture %s/floor-g4-1/cap" % out and calls[1] == "metrics %s/floor-g4-1/metrics.json" % out
    for d in ("compute", "floor-g4-1"):                 # every process the phase started has ended
        assert not list((out / d).glob("*.pid"))
    r = _sh(env, "pack")
    packed = sorted(p.name for p in (out / "pack").iterdir())
    assert any(p.startswith("b200-traces-") for p in packed) and any(p.startswith("SHA256SUMS-") for p in packed)


def test_a_check_and_then_all_runs_every_phase(node):
    """B200.md's order, `check` and then `all`: the checks taken again capture into a directory of their own."""
    tmp, env = node
    env.update(CORPUS="0", SEEDS="1")
    r = _sh(env, "check")
    assert r.returncode == 0 and "check: passed" in r.stderr, r.stderr
    r = _sh(env, "all")
    assert r.returncode == 0, r.stderr
    for name in ("check", "compute", "floor-1", "floor-g4-1", "suite"):
        assert (tmp / "out" / name / "DONE").exists(), r.stderr
    # each phase's files on G3 and G4 are gone when it ends, or the suite's 6 TB would not fit beside a floor's
    assert not list((tmp / "g3").glob("*/*")) and not list((tmp / "g4").glob("*/*"))


def test_a_failed_phase_run_again_keeps_the_first_try_and_ends_done(node):
    """A floor run that failed is tried again from nothing, its first try kept beside it under a number; its trace goes,
    and the log says so, when OUT has no room for it and the traces still to come."""
    tmp, env = node
    out, bad = tmp / "out", dict(env, LOAD_ARGS=env["LOAD_ARGS"] + " --url http://127.0.0.1:9")
    r = _sh(bad, "floor-1")
    assert "floor-1: FAILED" in r.stderr and (out / "floor-1" / "cap" / "trace.txt").exists(), r.stderr
    _sh(bad, "floor-1")
    assert (out / "try-1-floor-1" / "cap" / "trace.txt").exists() and (out / "try-1-floor-1" / "FAILED").exists()
    r = _sh(dict(env, FAKE_FREE_GB="100", FAKE_FREE_G3="9000"), "floor-1")
    assert "floor-1: done" in r.stderr, r.stderr + (out / "floor-1" / "phase.log").read_text()
    assert not list((tmp / "g3").glob("*/*"))           # emptied when it failed, too
    assert (out / "try-2-floor-1" / "phase.log").exists() and not (out / "try-2-floor-1" / "cap" / "trace.txt").exists()
    assert (out / "try-2-floor-1" / "cap" / "capture.json").exists() and "try-2-floor-1: its trace removed" in r.stderr
    assert "127.0.0.1:9 " not in (out / "floor-1" / "phase.log").read_text()
    # the files B200.md pools are the floors' own, not a failed try's, nor another load's
    glob = re.search(r"summary OUT/(\S+)`", (KV / "B200.md").read_text()).group(1)
    for other in ("floor-corpus-1", "floor-g4-1"):
        (out / other).mkdir()
        (out / other / "run.jsonl").write_text("")
    assert (out / "try-1-floor-1" / "run.jsonl").exists() or (out / "try-1-floor-1" / "vllm.log").exists()
    assert [p.parent.name for p in out.glob(glob)] == ["floor-1"]
    s = _sh(env, "status").stderr
    assert "floor-1            done" in s and "try-1-floor-1      an earlier try: FAILED (1)" in s


def test_the_check_and_each_phase_hold_the_free_space_to_what_the_phase_needs(node):
    """G3 and G4 need LMCache's capacity as far as it fills it, the suite the case's own G3, OUT the traces: `check`
    fails on a tier too small and says what to set, and a phase without its room is skipped with the reason."""
    tmp, env = node
    env.update(CORPUS="0", SEEDS="1", ROOM_S="1")
    shape = json.loads((CASE / "shape.json").read_text())["runs"][0]
    live = shape["bytes_written"] - shape["counts"]["unlink"] * shape["attributes"]["run_length_write"]["value"]
    g3 = json.loads(PARAMS[1].read_text())["params"]["g3_bytes"]["default"]
    suite_gb = int(re.search(r"^SUITE_GB=(\d+)", SH.read_text(), re.M).group(1))
    assert max(live, 0.8 * g3) < suite_gb * 10 ** 9 < g3        # LMCache's trigger, 0.8 of the capacity, and some over
    r = _sh(dict(env, FAKE_FREE_G3="5000", FAKE_FREE_G4="100"), "check")
    assert r.returncode == 1 and "G3_DIR has 5000 GB free" in r.stderr and "G4_DIR has 100 GB free" in r.stderr, r.stderr
    small = dict(env, G3_GB="1000", G4_GB="50", FAKE_FREE_G3="5000", FAKE_FREE_G4="100")
    r = _sh(small, "check")
    assert r.returncode == 0 and "the suite needs %d GB" % suite_gb in r.stderr, r.stderr
    r = _sh(small, "suite")
    assert "suite: skipped" in r.stderr and "5000 GB free" in (tmp / "out" / "suite" / "SKIPPED").read_text()
    r = _sh(dict(env, FAKE_FREE_GB="20", FAKE_FREE_G3="9000"), "floor-1")
    assert "floor-1: skipped" in r.stderr and "OUT has 20 GB free" in r.stderr
    assert not (tmp / "out" / "floor-1" / "vllm.log").exists()


def test_g4_filled_since_its_phase_was_done_stops_no_other(node):
    """The shared file system is others' too: full after floor-g4, it refused the floors on G3 still to come."""
    tmp, env = node
    env.update(CORPUS="0", SEEDS="1 2")
    for p in ("compute", "floor-1", "floor-g4-1", "suite"):
        (tmp / "out" / p).mkdir(parents=True)
        (tmp / "out" / p / "DONE").write_text("x")
    r = _sh(dict(env, FAKE_FREE_G4="5"), "all")
    assert r.returncode == 0 and "floor-2: done" in r.stderr, r.stderr
    r = _sh(dict(env, FAKE_FREE_G3="5", SEEDS="1 2 3"), "check")
    assert r.returncode == 1 and "G3_DIR has 5 GB free, floor-3 needs" in r.stderr, r.stderr


@pytest.mark.parametrize("tool, when, phase, says", [
    ("nvidia-smi", "*", "check", "0 GPUs"),
    ("df", "*/g3*", "check", "G3_DIR has 0 GB free"),
    ("aeiou", "datagen*", "suite", "FAILED (1)"),
    ("tar", "*b200-results*", "compute", "packing the results failed")])
def test_a_command_that_never_ends_is_ended_and_named(node, tool, when, phase, says):
    """Only the engine's silence had an end: a `df` of a file system that no longer answers, or an `nvidia-smi` of a
    wedged driver, held the check, or `all` in the middle of its night, for ever."""
    tmp, env = node
    where = tmp / "aeiou" / "bin" / tool if tool == "aeiou" else tmp / "path" / tool
    was = where.read_text() if where.exists() else '#!/bin/sh\nexec /usr/bin/%s "$@"\n' % tool
    head, _, rest = was.partition("\n")
    where.write_text("%s\ncase \"$*\" in %s) [ ${0##*/} != df ] || trap '' TERM; sleep 100; sleep 100 ;; esac\n%s" % (head, when, rest) if head == "#!/bin/sh" else was)
    where.chmod(0o755)
    assert where.read_text() != was
    r = _sh(dict(env, HANG_S="3", SEEDS="1", CORPUS="0"), phase)
    log = r.stderr + "".join(f.read_text() for f in (tmp / "out").glob("*/phase.log"))
    assert r.returncode == 1 and says in log and re.search(r"%s\S* has not ended.* in 3 s: it is taken for hung" % tool, log), log
    assert not _left(tmp), _left(tmp)


def test_a_run_ended_for_hanging_leaves_the_run_across_nodes_to_go_on(node):
    """Ending it overwrote the suite's own variable: the next step was refused, `refusing to empty KILL`."""
    tmp, env = node
    (tmp / "shared").mkdir()
    env.update(HOSTS="n1 n2", RESULTS_SHARED=str(tmp / "shared"), HANG_S="4")
    tool = tmp / "aeiou" / "bin" / "aeiou"
    tool.write_text(FAKE_AEIOU.replace("what=$1;", 'case "$1 $*" in "run "*"--replicas 1 "*) exec sleep 100 ;; esac; what=$1;'))
    r = _sh(env, "suite")
    log = (tmp / "out" / "suite" / "phase.log").read_text()
    assert r.returncode == 1 and "suite: FAILED (124)" in r.stderr and "refusing" not in log, log
    assert list((tmp / "out" / "suite").glob("aeiou-b200-run2-*/report.json")), log


@pytest.mark.parametrize("tool, when, says", [("py", "*", "cannot import vllm, lmcache, and aeiou"), ("cat", "refs/main", "hf/hub, does not answer: set HF_HOME")])
def test_the_check_waits_once_for_an_environment_or_a_cache_that_hangs(node, tool, when, says):
    """The first import had an end, and the next, of the same environment, had none; nor had the look into HF_HOME."""
    tmp, env = node
    p = tmp / "path" / tool
    p.write_text('#!/bin/sh\ncase "$*" in %s) exec sleep 40 ;; esac\nexec /usr/bin/%s "$@"\n' % (when, tool))
    p.chmod(0o755)
    (tmp / "hf" / "hub" / "models--RedHatAI--Llama-4-Scout-17B-16E-Instruct-FP8-dynamic").mkdir(parents=True)
    env.update({"PY": str(p)} if tool == "py" else {"HF_HOME": str(tmp / "hf")})
    t0 = time.monotonic()
    r = _sh(dict(env, HANG_S="3"), "check")
    assert r.returncode == 1 and says in r.stderr, r.stderr
    assert time.monotonic() - t0 < 35 and not _left(tmp), r.stderr


def test_a_directory_that_cannot_be_emptied_is_waited_for_once(node):
    """The removal ended for hanging was read as an ordinary failure, by the status of the command before it, and tried
    twice more, each for its two hours."""
    tmp, env = node
    p = tmp / "path" / "rm"
    p.write_text('#!/bin/sh\ncase "$*" in "-rf "*aeiou-b200-*) sleep 100 ;; esac\nexec /usr/bin/rm "$@"\n')
    p.chmod(0o755)
    (tmp / "out" / "compute").mkdir(parents=True)
    (tmp / "out" / "compute" / "DONE").write_text("x")
    r = _sh(dict(env, HANG_S="2", SEEDS="1", CORPUS="0"), "floor-1")
    log = r.stderr + (tmp / "out" / "floor-1" / "phase.log").read_text()
    hung = re.findall(r"rm has not ended.*\(rm -rf (\S+)\)", log)
    assert r.returncode == 1 and hung and len(hung) == len(set(hung)), log
    assert "its file system does not answer" in log, log


def test_a_shared_file_system_that_stops_answering_costs_its_own_phase_alone(node):
    """G4 gone in the night: the phases on G3 that come after it do not need it."""
    tmp, env = node
    env.update(SEEDS="1 2", CORPUS="0", SUITE="0", HANG_S="4", FAKE_DF_G4="")
    p = tmp / "path" / "test"
    p.write_text('#!/bin/sh\ncase "$*" in *aeiou-b200-g4*) [ ! -d %s/out/floor-1 ] || sleep 100 ;; esac\nexec /usr/bin/test "$@"\n' % tmp)
    p.chmod(0o755)
    r = _sh(env, "all")
    assert "taken for hung, and ended (env test -d" in r.stderr
    assert "floor-g4-1: FAILED: not emptied" in r.stderr and "floor-2: done" in r.stderr and r.returncode == 1, r.stderr


def test_a_slow_command_that_still_writes_is_waited_for(node):
    """The traces' packing takes hours: it is ended for writing nothing, not for its length."""
    tmp, env = node
    (tmp / "out" / "floor-1" / "cap").mkdir(parents=True)
    (tmp / "out" / "floor-1" / "cap" / "trace.txt").write_text("x")
    for z in ("zstd", "gzip"):
        (tmp / "path" / z).write_text("#!/bin/sh\ncat > /dev/null; for i in 1 2 3 4 5 6 7; do echo $i; sleep 1; done\n")
        (tmp / "path" / z).chmod(0o755)
    r = _sh(dict(env, HANG_S="4"), "pack")
    assert "traces packed" in r.stderr, r.stderr


def test_the_check_holds_the_host_s_memory_to_g2(node, tmp_path):
    """LMCache is first started with its G2 over an hour in: a node without it, or a container that may not have it, is said
    before anything runs. A limit is a cgroup's own or one above it, v2's or v1's."""
    tmp, env = node
    r = _sh(env, "check")
    assert r.returncode == 0 and "memory" not in r.stderr, r.stderr
    v2, v1 = "0::/a.slice/b.scope\n", "12:cpu,cpuacct:/x\n4:memory:/docker/abc\n0::/docker/abc\n"
    none = "9223372036854771712\n"
    for i, (gb, cgroup, files, may) in enumerate([
            (400, v2, {}, 400), (2000, v2, {"memory.max": "max\n", "a.slice/memory.max": "%d\n" % (256 << 30), "a.slice/b.scope/memory.max": "max\n"}, 256),
            (2000, v1, {"memory/memory.limit_in_bytes": none, "memory/docker/abc/memory.limit_in_bytes": "%d\n" % (128 << 30)}, 128),
            (2000, "4:memory:/docker/abc\n", {"memory/memory.limit_in_bytes": "%d\n" % (64 << 30)}, 64),       # the container's own at the root
            (2000, v1, {"memory/memory.limit_in_bytes": none, "memory.max": "max\n"}, 2000)]):
        root = tmp / ("mem%d" % i)
        _memory(root, gb, cgroup, **files)
        r = _sh(dict(env, MEM_ROOT=str(root)), "check")
        assert r.returncode == (may < 490) and ("%d GB of memory" % may in r.stderr) == (may < 490), (i, r.stderr)
    _memory(tmp / "mem", 520)
    r = _sh(env, "check")
    assert r.returncode == 0 and "warning" in r.stderr and "520 GB of memory" in r.stderr, r.stderr
    r = _sh(dict(env, G2_GB="100"), "check")
    assert r.returncode == 0 and "memory" not in r.stderr


def test_what_b200_env_sets_reaches_vllm_and_a_token_is_in_no_result(node):
    """HF_HOME and HF_TOKEN set in b200.env (B200.md, step 4) are vLLM's; the token's value, were a tool to log it, is
    taken out of the results before they are packed."""
    tmp, env = node
    for k in ("HF_HOME", "HF_TOKEN"):
        env.pop(k, None)
    (tmp / "b200.env").write_text("HF_HOME=%s/hf\nHF_TOKEN=hf_SecretSecret1   # the token\n" % tmp)
    env.pop("B200_ENV")
    r = _sh(env, "compute", cwd=tmp)
    log = (tmp / "out" / "compute" / "vllm.log").read_text()
    assert "compute: done" in r.stderr and "HF_HOME %s/hf hf_token=<redacted>" % tmp in log, log
    assert "hf_Secret" not in r.stderr
    (tar,) = (tmp / "out" / "pack").glob("b200-results-*.tar.gz")
    assert "hf_Secret" not in subprocess.run(["tar", "xzOf", str(tar)], capture_output=True, text=True).stdout


def test_the_environment_wins_over_b200_env_and_the_file_over_the_defaults(node):
    """B200.md's short try gives another OUT on the command line, with the real one in b200.env."""
    tmp, env = node
    (tmp / "b200.env").write_text("OUT='%s/real'\nCORPUS=0\nSEEDS='3 4'\nLOAD_ARGS=--file\nPATH=%s/more:$PATH\n" % (tmp, tmp))
    env.pop("B200_ENV")
    env.update(OUT=str(tmp / "a try"), SEEDS="1", LOAD_ARGS="--set 'x'=1")
    r = _sh(env, "status", cwd=tmp)
    assert (tmp / "a try").is_dir() and not (tmp / "real").exists(), r.stderr
    r = _sh(dict(env, B200_ENV="b200.env"), "plan", cwd=tmp)
    assert "floor-1:" in r.stderr and "floor-3:" not in r.stderr and "corpus" not in r.stderr
    assert "--set 'x'=1" in r.stderr and "--file" not in r.stderr


@pytest.mark.parametrize("phase", ["corpus", "compute", "floor-1", "floor-corpus-1", "floor-g4-1", "suite"])
def test_a_single_phase_takes_the_checks_first(node, phase):
    """Without its settings a phase ran as root on G3_DIR's default, nothing: it emptied and filled /aeiou-b200-g3."""
    tmp, env = node
    r = _sh(dict(env, G3_DIR="", G4_DIR=str(tmp / "none"), DRY="1"), phase)
    assert r.returncode == 1 and "G3_DIR is not a directory" in r.stderr and "G4_DIR is not a directory" in r.stderr, r.stderr
    assert "run: " not in r.stderr and " /aeiou-b200-" not in r.stderr and "nothing started" in r.stderr
    assert not (tmp / "out" / phase).exists()


def _left(tmp):
    """The processes the stand-in node still runs: `vllm`, `lmcache`, the capture, the load."""
    got = []
    for p in pathlib.Path("/proc").glob("[0-9]*/cmdline"):
        try:
            line = p.read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if str(tmp) in line:
            got.append(line)
    return got


LONG = "--set warmup_s=1 --set measured_s=60 --set sessions_copy=600 --drain-s 5 --metrics-every 0 --vocab 5000"


def _started(tmp, env, phase, sign):
    """`all` in the background, once `sign` says that its `phase` is at work."""
    p = subprocess.Popen(["sh", str(SH), "all"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    log = tmp / "out" / phase / "phase.log"
    for _ in range(600):
        if log.exists() and sign in log.read_text():
            return p
        assert p.poll() is None
        time.sleep(0.1)
    p.kill()
    raise AssertionError("%s never said %r" % (phase, sign))


@pytest.mark.parametrize("phase, sign, how", [("corpus", "run: curl", "TERM"), ("compute", "engine answers", "TERM"),
                                              ("floor-1", "b200_load.py run", "TERM"), ("floor-1", "b200_load.py run", "KILL"),
                                              ("floor-1", "in the background", "TERM"), ("suite", "aeiou run", "TERM")])
def test_all_interrupted_in_any_phase_leaves_nothing_running_and_goes_on_when_run_again(node, phase, sign, how):
    """B200.md: kill `all`, then `stop`; the next `all` starts the phase cut short again and runs the rest. Killed
    outright (-9), the load, the engine, and its workers are ended by `stop`, or by the next `all`."""
    tmp, env = node
    (tmp / "corpus.jsonl").write_text("")
    env.update(SEEDS="1", CORPUS="0", FAKE_WORKER="1")
    slow = dict(env, LOAD_ARGS=LONG, COMPUTE_ARGS=env["COMPUTE_ARGS"] + " --contexts " + ",".join(["64"] * 20000))
    if phase == "corpus":
        slow["CORPUS"] = "1"
        curl = tmp / "path" / "curl"
        curl.write_text('#!/bin/sh\ncase "$*" in *traces.jsonl*) sleep 100 ;; esac\nexec /usr/bin/curl "$@"\n')
        curl.chmod(0o755)
    if phase != "compute":
        slow["COMPUTE_ARGS"] = env["COMPUTE_ARGS"]
    if phase == "suite":
        slow["LOAD_ARGS"] = env["LOAD_ARGS"]
        aeiou = tmp / "aeiou" / "bin" / "aeiou"
        aeiou.write_text(FAKE_AEIOU.replace("what=$1;", 'what=$1; [ "$1" = run ] && [ -n "$FAKE_SLOW" ] && { '
                                                  'trap \'echo termed > "$0.termed"; exit 1\' TERM; '
                                                  'sh -c \'trap "echo early > \\"$0.early\\"; exit" TERM; sleep 100 & wait\' "$0" & wait; };'))
        slow["FAKE_SLOW"] = "1"
    p = _started(tmp, slow, phase, sign)
    p.send_signal(getattr(signal, "SIG" + how))
    p.wait(timeout=60)
    if phase == "suite":                                # asked to end first: aeiou-launch and `aeiou run` end other hosts' then
        assert (tmp / "aeiou" / "bin" / "aeiou.termed").exists()
        assert not (tmp / "aeiou" / "bin" / "aeiou.early").exists()     # nor before that what it runs, ssh to the other hosts
    again = how == "KILL"
    if not again:
        r = _sh(slow, "stop")
        assert r.returncode == 0 and not _left(tmp), (r.stderr, _left(tmp))
        assert not list((tmp / "g3").glob("*/*"))
        s = _sh(env, "status").stderr
        assert re.search(r"%s +not finished" % phase, s), s
    r = _sh(env, "all")
    assert r.returncode == 0 and (phase == "corpus" or (tmp / "out" / phase / "DONE").exists()), r.stderr
    assert (tmp / "out" / "suite" / "DONE").exists() and not _left(tmp), (r.stderr, _left(tmp))


@pytest.mark.parametrize("how", ["HUP", "QUIT"])
def test_a_key_or_a_closed_terminal_ends_what_all_started(node, how):
    r"""Ctrl-\ ended `b200.sh` alone, and the engine kept the GPUs."""
    tmp, env = node
    p = _started(tmp, dict(env, SEEDS="1", CORPUS="0", LOAD_ARGS=LONG, FAKE_WORKER="1"), "floor-1", "b200_load.py run")
    os.killpg(p.pid, getattr(signal, "SIG" + how))         # as the terminal does it, to all of them
    try:
        assert p.wait(timeout=60) == 143 and not _left(tmp), _left(tmp)
    finally:
        _sh(env, "stop")


@pytest.mark.parametrize("sh", [x for x in ("dash", "bash") if shutil.which(x)])
@pytest.mark.parametrize("tool, cmd", [("nvidia-smi", "check"), ("df", "check"), ("tar", "pack")])
def test_ctrl_c_ends_the_command_that_is_looked_at_and_b200_sh_at_once(node, sh, tool, cmd):
    """Started in the background to be given a time, a command ignores Ctrl-C: a hung `nvidia-smi` kept the check waiting
    for its output for ever, its limit gone with the shell that kept it, and `pack` left its tar at work, alone."""
    tmp, env = node
    (tmp / "out").mkdir()
    (tmp / "path" / tool).write_text('#!/bin/sh\necho $$ > %s/hung\nexec sleep 45\n' % tmp)
    (tmp / "path" / tool).chmod(0o755)
    p = subprocess.Popen([sh, str(SH), cmd], env=env, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    end = time.monotonic() + 60
    while not (tmp / "hung").exists() or not (tmp / "hung").read_text():
        assert p.poll() is None and time.monotonic() < end
        time.sleep(0.05)
    time.sleep(0.5)
    pid = int((tmp / "hung").read_text())
    (tmp / "path" / tool).write_text("#!/bin/sh\nexec /usr/bin/%s \"$@\"\n" % tool)      # the packing after it is well
    t0 = time.monotonic()
    os.killpg(p.pid, signal.SIGINT)
    assert p.wait(timeout=100) == 143
    took = time.monotonic() - t0
    while os.path.exists("/proc/%d" % pid) and time.monotonic() - t0 < took + 5:      # killed, the kernel takes a moment to end it; left alone it sleeps on for 45 s
        time.sleep(0.01)
    assert not os.path.exists("/proc/%d" % pid) and took < 30, took


def test_a_command_the_phase_starts_as_it_is_interrupted_is_ended_too(node):
    """`halt` lists the phase's processes and then signals them; what the phase started in between was on no list and
    ran on, its parent gone. Here the download ends and the next command begins just after the list is made."""
    tmp, env = node
    (tmp / "corpus.jsonl").write_text("")
    snap = tmp / "snap"
    for name, text in (("curl", 'case "$*" in *traces.jsonl*) while [ ! -f "%s" ]; do sleep 0.05; done; exit 0 ;; esac\nexec /usr/bin/curl "$@"' % snap),
                       ("awk", '/usr/bin/awk "$@"; rc=$?\ncase "$*" in *"kids["*) : > "%s"; sleep 1 ;; esac\nexit $rc' % snap),
                       ("py", 'case "$*" in *read_agentx.py*) sleep 100; exit 0 ;; esac\nexec "%s" "$@"' % sys.executable)):
        (tmp / "path" / name).write_text("#!/bin/sh\n%s\n" % text)
        (tmp / "path" / name).chmod(0o755)
    env.update(PY=str(tmp / "path" / "py"), SEEDS="1")
    p = _started(tmp, env, "corpus", "run: curl")
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=60)
    assert snap.exists() and not _left(tmp), _left(tmp)


def test_a_phase_that_ends_well_leaves_no_worker_of_the_engine(node):
    """A GPU worker left behind would hold its memory against the next phase's engine, and the capture open."""
    tmp, env = node
    r = _sh(dict(env, FAKE_WORKER="1", STALL_S="20"), "floor-1")
    assert "floor-1: done" in r.stderr and not _left(tmp), r.stderr


@pytest.mark.parametrize("phase", ["compute", "floor-1"])
def test_an_engine_that_dies_under_its_load_ends_the_phase(node, phase):
    """Not the rest of the hour spent on refused connections: the load is ended with the engine, and the phase failed."""
    tmp, env = node
    t0 = time.monotonic()
    r = _sh(dict(env, FAKE_DIES="1", LOAD_ARGS=LONG, COMPUTE_ARGS=env["COMPUTE_ARGS"] + " --contexts " + ",".join(["64"] * 20000)), phase)
    log = (tmp / "out" / phase / "phase.log").read_text()
    assert time.monotonic() - t0 < 40 and phase + ": FAILED" in r.stderr and "vllm ended under the load" in log, log[-2000:]
    assert not _left(tmp)


def test_relative_paths_and_trailing_slashes_are_the_directories_they_name(node):
    """`pack` runs elsewhere than the caller, and the traced calls name the paths without a doubled slash."""
    tmp, env = node
    env.update(OUT="here/", G3_DIR="g3/", G4_DIR=str(tmp / "g4") + "//", AEIOU="aeiou/")
    r = _sh(env, "floor-g4-1", cwd=tmp)
    out = tmp / "here"
    assert "floor-g4-1: done" in r.stderr and list((out / "pack").glob("b200-results-*.tar.gz")), r.stderr
    server = (out / "floor-g4-1" / "server.log").read_text()
    assert '"base_path":"%s/g3/aeiou-b200-g3"' % tmp in server and '"base_path":"%s/g4/aeiou-b200-g4-' % tmp in server, server
    (tmp / "g 3").mkdir()
    r = _sh(dict(env, G3_DIR=str(tmp / "g 3")), "check", cwd=tmp)
    assert r.returncode == 1 and "white space" in r.stderr


def test_a_pack_that_fails_says_so_and_a_file_that_grows_does_not_fail_it(node):
    tmp, env = node
    d = tmp / "out" / "floor-1"
    (d / "cap").mkdir(parents=True)
    (d / "cap" / "trace.txt").write_text("trace\n")
    tar = tmp / "path" / "tar"
    tar.write_text('#!/bin/sh\n/usr/bin/env -i /bin/tar "$@"\nexit ${FAKE_TAR:-1}\n')     # GNU tar's 1: a file changed as it was read
    tar.chmod(0o755)
    r = _sh(env, "pack")
    assert r.returncode == 0 and "results packed" in r.stderr and "traces packed" in r.stderr, r.stderr
    sums = next((tmp / "out" / "pack").glob("SHA256SUMS-*")).read_text()
    assert len(sums.splitlines()) == 2 and ".part" not in sums
    r = _sh(dict(env, FAKE_TAR="2"), "pack")
    assert r.returncode == 1 and "packing the results failed" in r.stderr and "packing the traces failed" in r.stderr, r.stderr
    assert not list((tmp / "out" / "pack").glob("*.part*")) and next((tmp / "out" / "pack").glob("SHA256SUMS-*")).read_text() == sums


def test_a_day_whose_results_were_never_packed_does_not_end_well(node):
    """What is sent back was not there, and `all` ended with 0."""
    tmp, env = node
    env.update(SEEDS="1", CORPUS="0", SUITE="0")
    tar = tmp / "path" / "tar"
    tar.write_text('#!/bin/sh\ncase "$*" in *b200-results*) [ -f %s/ok ] || exit 2 ;; esac\nexec /usr/bin/tar "$@"\n' % tmp)
    tar.chmod(0o755)
    r = _sh(env, "all")
    assert r.returncode == 1 and "floor-g4-1: done" in r.stderr and "packing the results failed" in r.stderr, r.stderr
    (tmp / "ok").write_text("")
    assert _sh(env, "floor-2").returncode == 0              # the last packing holds the earlier phases' too


def test_the_corpus_of_an_earlier_try_is_not_packed_and_no_run_is_left_out_for_out_s_name(node):
    """Gigabytes in the small tarball after each phase; and an OUT whose own name ends in `corpus` lost every run.jsonl."""
    tmp, env = node
    env["OUT"] = str(tmp / "my-corpus")
    for d, f in (("corpus", "traces.jsonl"), ("try-1-corpus", "traces.jsonl"), ("try-1-corpus", "trace.jsonl"), ("try-2-corpus", "trace.jsonl.part"), ("floor-1", "run.jsonl"), ("floor-corpus-1", "run.jsonl")):
        (tmp / "my-corpus" / d).mkdir(parents=True, exist_ok=True)
        (tmp / "my-corpus" / d / f).write_text("x")
    (tmp / "my-corpus" / "run.jsonl").write_text("x")
    _sh(env, "pack")
    (tar,) = (tmp / "my-corpus" / "pack").glob("b200-results-*.tar.gz")
    held = subprocess.run(["tar", "tzf", str(tar)], capture_output=True, text=True).stdout
    assert "trace" not in held and held.count("run.jsonl") == 2, held       # the one at OUT's top is no phase's


def test_results_on_the_storage_under_test_are_said_before_anything_runs(node):
    """`aeiou run` refuses to write its report on the file system it measures: the suite, skipped with the reason, and
    not failed at its gate hours later; the check says so at once."""
    tmp, env = node
    r = _sh(dict(env, FAKE_ONE_FS="/g3/"), "check")
    assert r.returncode == 0 and "OUT is on G3_DIR's file system" in r.stderr, r.stderr
    assert not list((tmp / "g3").glob("aeiou-b200-probe*")) and not list((tmp / "out").glob(".probe*"))
    r = _sh(dict(env, FAKE_ONE_FS="/g3/"), "suite")
    assert "suite: skipped" in r.stderr and "G3_DIR's file system" in (tmp / "out" / "suite" / "SKIPPED").read_text()
    shared = tmp / "shared"
    shared.mkdir()
    r = _sh(dict(env, FAKE_ONE_FS="/g4/", HOSTS="n1 n2", RESULTS_SHARED=str(shared)), "suite")
    log = (tmp / "out" / "suite" / "phase.log").read_text()
    assert "suite: done" in r.stderr and "RESULTS_SHARED is on G4_DIR's file system" in log and "aeiou-launch" not in log
    r = _sh(dict(env, HOSTS="n1 n2", RESULTS_SHARED=str(tmp / "none")), "check")
    assert r.returncode == 1 and "RESULTS_SHARED is not a directory" in r.stderr


def test_the_short_try_of_b200_md_is_short_and_its_hours_are_the_script_s(node):
    """B200.md's short try leaves the suite out, a run of an hour whatever LOAD_ARGS says, and the hours it gives for
    the whole are the phases' own."""
    tmp, env = node
    text = (KV / "B200.md").read_text()
    line = re.search(r"^sudo -E (env [^\n]*? OUT=\S+-try .*?) sh /opt/\S+/b200\.sh all", text, re.M | re.S).group(1).replace("\\\n", " ")
    said = subprocess.run(["sh", "-c", line], capture_output=True, text=True, env={"PATH": os.environ["PATH"]}).stdout
    short = dict(x.split("=", 1) for x in said.splitlines() if x.split("=")[0] in ("LOAD_ARGS", "SEEDS", "CORPUS", "SUITE", "TRACE_GB"))
    for k in ("COMPUTE_ARGS", "LOAD_ARGS"):
        env.pop(k)
    phases = lambda r: [(m[0], float(m[1])) for m in re.findall(r"b200: (\S+): start \(about ([\d.]+) h\)", r.stderr)]
    r = _sh(dict(env, **short), "plan")
    assert [p for p, _ in phases(r)] == ["compute", "floor-1", "floor-g4-1"] and "measured_s=300" in r.stderr
    total = sum(h for _, h in phases(_sh(env, "plan")))
    given = {int(x) for x in re.findall(r"[Aa]bout (\d+) hours", text)}
    assert given == {round(total)}, (given, total)


def test_every_command_b200_md_gives_runs_as_it_is_typed(node):
    """The short try had no sudo and no path, and the check's own advice lost the environment's PATH: each was refused,
    or looked for vllm in root's PATH."""
    tmp, env = node
    text = (KV / "B200.md").read_text()
    lines = [x.replace("\\\n", " ") for b in re.findall(r"```\n(.*?)```", text, re.S) for x in re.findall(r"(?:[^\n]*\\\n)*[^\n]+", b) if "b200.sh" in x]
    assert len(lines) >= 3 and all(re.match(r'sudo -E env PATH="\$PATH" .*sh /opt/aeiou/workloads/\S+/b200.sh \w+', x) for x in lines), lines
    (tmp / "path" / "id").write_text("#!/bin/sh\necho 1000\n")
    advice = re.search(r"as they are: (.*)", _sh(env, "check").stderr).group(1)
    (tmp / "path" / "id").write_text("#!/bin/sh\necho 0\n")
    sudo = tmp / "path" / "sudo"                            # -E, and root's own PATH in place of the caller's
    sudo.write_text('#!/bin/sh\n[ "$1" = -E ] && shift; PATH=/usr/bin:/bin exec "$@"\n')
    sudo.chmod(0o755)
    r = subprocess.run(["sh", "-c", advice], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "check: passed" in r.stderr, (advice, r.stderr)


def test_a_model_the_node_may_not_read_is_found_by_the_check(node):
    """A model may ask for a token: without access every engine fails as it starts, on a node already rented."""
    tmp, env = node
    env["HF_HOME"] = str(tmp / "hf")
    r = _sh(dict(env, FAKE_HF="401"), "check")
    assert r.returncode == 1 and "HF_TOKEN" in r.stderr and "Llama-4-Scout" in r.stderr, r.stderr
    r = _sh(dict(env, HF_TOKEN="hf_Secret2"), "check")
    assert r.returncode == 0 and "hf_Secret2" in (tmp / "path" / "curl.in").read_text(), r.stderr
    assert "hf_Secret2" not in (tmp / "path" / "curl.args").read_text() + r.stderr
    r = _sh(dict(env, FAKE_HF="000"), "check")
    assert r.returncode == 0 and "warning" in r.stderr and "not reached" in r.stderr
    _model(tmp / "hf" / "hub")
    r = _sh(dict(env, FAKE_HF="401"), "check")          # already there: not asked for
    assert r.returncode == 0, r.stderr


def test_the_open_files_a_login_shell_allows_do_not_limit_the_engine_or_the_load(node):
    """1,024, a shell's usual soft limit, is the compute sweep's largest batch: each request holds a socket."""
    tmp, env = node
    r = subprocess.run(["sh", "-c", 'ulimit -Sn 1024; exec sh "$0" compute', str(SH)], env=env, capture_output=True, text=True, timeout=120)
    had = int(re.search(r"NOFILE (\d+)", (tmp / "out" / "compute" / "vllm.log").read_text()).group(1))
    assert "compute: done" in r.stderr and had == min(65536, resource.getrlimit(resource.RLIMIT_NOFILE)[1]), had


def test_a_second_b200_sh_on_the_same_results_starts_nothing(node):
    tmp, env = node
    p = _started(tmp, dict(env, SEEDS="1", CORPUS="0", LOAD_ARGS=LONG), "floor-1", "b200_load.py run")
    try:
        for cmd in ("all", "floor-1", "check"):
            r = _sh(env, cmd)
            assert r.returncode == 1 and "is running" in r.stderr and "%d" % p.pid in r.stderr, r.stderr
        r = _sh(dict(env, OUT=str(tmp / "out2")), "compute")            # another OUT, the same port: not that engine's to answer
        assert "compute: FAILED" in r.stderr and "already answers" in (tmp / "out2" / "compute" / "phase.log").read_text()
        assert p.poll() is None and "nonsense" not in _sh(env, "status").stderr
    finally:
        _sh(env, "stop")
    assert p.wait(timeout=30) and not _left(tmp)


def test_stop_ends_no_process_but_its_own(node):
    """A process id outlives its process and is given to another: `stop`, as root, looks at when the process began."""
    tmp, env = node
    d = tmp / "out" / "floor-1"
    d.mkdir(parents=True)
    other = subprocess.Popen(["sleep", "60"])
    try:
        for was in ("%d\n", "%d 1\n"):
            for name in ("vllm", "server", "stack"):
                (d / (name + ".pid")).write_text(was % other.pid)
            r = _sh(env, "stop")
            assert r.returncode == 0 and other.poll() is None, r.stderr
            assert not list(d.glob("*.pid"))
    finally:
        other.kill()
        other.wait()


def test_stop_says_when_it_ends_nothing_and_asks_for_root(node):
    """Typed in another directory it ended nothing in silence, exit 0, `all` running on; and as another user it waited
    for ever for a process it had not been able to end."""
    tmp, env = node
    p = _started(tmp, dict(env, SEEDS="1", CORPUS="0", LOAD_ARGS=LONG), "floor-1", "b200_load.py run")
    try:
        r = _sh(dict(env, OUT=str(tmp / "elsewhere")), "stop")
        assert r.returncode == 0 and "nothing ended" in r.stderr and str(tmp / "elsewhere") in r.stderr and p.poll() is None, r.stderr
        assert not (tmp / "elsewhere").exists()
        who = tmp / "path" / "id"
        who.write_text("#!/bin/sh\necho 1000\n")
        r = _sh(env, "stop")
        assert r.returncode == 1 and "run as root" in r.stderr and p.poll() is None, r.stderr
        who.write_text("#!/bin/sh\necho 0\n")
    finally:
        r = _sh(env, "stop")
    assert r.returncode == 0 and "ending process %d" % p.pid in r.stderr and p.wait(timeout=60) == 143 and not _left(tmp)


def test_a_capture_is_waited_for_while_it_writes_its_trace_and_ended_when_it_hangs(node):
    """The trace is written after the engine has ended, tens of gigabytes: no fixed time, only one without progress."""
    tmp, env = node
    r = _sh(dict(env, FAKE_CONVERT_S="8", STALL_S="3"), "floor-1")
    log = (tmp / "out" / "floor-1" / "phase.log").read_text()
    assert "floor-1: done" in r.stderr and (tmp / "out" / "floor-1" / "metrics.json").read_text() == "trace\n", log
    hung = (tmp / "aeiou" / "bin" / "aeiou-trace").read_text().replace('f.write("a line\\n"); f.flush(); ', "")
    (tmp / "aeiou" / "bin" / "aeiou-trace").write_text(hung)
    r = _sh(dict(env, FAKE_CONVERT_S="60", STALL_S="3"), "floor-2")
    log = (tmp / "out" / "floor-2" / "phase.log").read_text()
    assert "floor-2: FAILED" in r.stderr and "its raw record kept" in log and not _left(tmp), log


@pytest.mark.parametrize("which", ["vllm", "lmcache"])
def test_an_engine_that_dies_as_it_starts_is_noticed_at_once(node, which):
    """vLLM's (or LMCache's server's) end at its start ends the phase, not READY_S, with the other process stopped."""
    tmp, env = node
    (tmp / "path" / which).write_text("#!/bin/sh\necho no GPU\nexit 1\n")
    t0 = time.monotonic()
    r = _sh(env, "floor-1")
    assert time.monotonic() - t0 < 30
    log = (tmp / "out" / "floor-1" / "phase.log").read_text()
    assert "floor-1: FAILED" in r.stderr and "ended before the engine answered" in log, log
    assert not _left(tmp) and not list((tmp / "out" / "floor-1").glob("*.pid"))


def test_the_release_tarball_carries_the_b200_kit_and_every_module_it_imports():
    """The release workflow's file filter ships `b200.sh`, its recipe, the fit it reads, and every module of the kit
    that `b200_load.py` and `read_agentx.py` import, transitively, so the kit runs from the unpacked tarball."""
    import ast
    m = re.search(r"git ls-files workloads \| grep -E '([^']+)'", (ROOT / ".github/workflows/release.yml").read_text())
    keep = re.compile(m.group(1))
    files = subprocess.run(["git", "ls-files", "workloads"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    shipped = {f for f in files if keep.search(f)}
    kit = "workloads/kvcache/lmcache-local-disk/kit/"
    for f in ("b200.sh", "b200_load.py", "read_agentx.py", "trees.fit.json"):
        assert kit + f in shipped, f
    seen, todo = set(), ["b200_load", "read_agentx"]
    while todo:
        mod = todo.pop()
        if mod in seen or not (KV / (mod + ".py")).exists():
            continue                                    # the standard library's, or the aeiou wheel's
        seen.add(mod)
        assert kit + mod + ".py" in shipped, mod
        for node in ast.walk(ast.parse((KV / (mod + ".py")).read_text())):
            if isinstance(node, ast.Import):
                todo += [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                todo.append(node.module.split(".")[0])
    assert {"heldout", "trees", "agentx", "prompt_trace", "fit", "gaps"} <= seen


@pytest.mark.parametrize("counts, unseen, rc", [
    (dict(issued=5000, errors=0, judged_without_ttft=0), [], 0),
    (dict(issued=5000, errors=5, judged_without_ttft=0), [], 3),            # one in 1,000, and no more
    (dict(issued=5000, errors=6, judged_without_ttft=0), [], 1),
    (dict(issued=999, errors=1, judged_without_ttft=0), [], 1),
    (dict(issued=5000, errors=1, judged_without_ttft=1), [], 1),            # one of those the floor is judged by
    (dict(issued=5000, errors=0, judged_without_ttft=1), [], 1),
    (dict(issued=5000, errors=1, judged_without_ttft=None), [], 1),         # a process of the load lost
    (dict(issued=5000, errors=1, judged_without_ttft=0), ["u"], 1)])        # a server never sampled
def test_a_run_with_a_few_failed_requests_is_told_from_a_failed_one(load, counts, unseen, rc):
    """Decided 2026-12-30: vLLM fails a request whose chunk went between its lookup and its load, on a sound engine."""
    assert load.run_status(counts, unseen) == rc


FEW = '''#!PYTHON
import json, os, subprocess, sys
rc = subprocess.run([sys.executable, *sys.argv[1:]]).returncode
if rc == 0 and "run" in sys.argv and "-o" in sys.argv and "--check" not in sys.argv:
    out = sys.argv[sys.argv.index("-o") + 1]
    lines = open(out).read().splitlines()
    end = json.loads(lines[-1])
    end["summary"].update(issued=7000, errors=2)
    open(out, "w").write("\\n".join(lines[:-1] + [json.dumps(end)]) + "\\n")
    if os.environ.get("FEW_DIES"):
        os.kill(int(open(os.path.join(os.path.dirname(out), "vllm.pid")).read().split()[0]), 9)
    rc = 3
sys.exit(rc)
'''


@pytest.mark.parametrize("bad", [None, "metrics", "engine"])
def test_a_floor_with_a_few_failed_requests_is_done_and_says_so(node, bad):
    """One failed request in thousands cost the whole phase, and its hours again; nothing else that fails is let by with it."""
    tmp, env = node
    py = tmp / "path" / "few"
    py.write_text(FEW.replace("PYTHON", sys.executable))
    py.chmod(0o755)
    env.update(PY=str(py))
    if bad == "metrics":
        t = tmp / "aeiou" / "bin" / "aeiou-trace"
        head, _, rest = t.read_text().partition("\n")
        t.write_text(head + "\n" + ("case \"$1\" in metrics) exit 1 ;; esac\n" if head.endswith("sh") else "import sys\nif sys.argv[1] == 'metrics': sys.exit(1)\n") + rest)
    r = _sh(dict(env, FEW_DIES="1") if bad == "engine" else env, "floor-1")
    d = tmp / "out" / "floor-1"
    assert (d / "phase.log").exists(), r.stderr
    log = (d / "phase.log").read_text()
    if bad:
        assert r.returncode == 1 and "floor-1: FAILED" in r.stderr and not (d / "DONE").exists(), r.stderr + log
        return
    assert r.returncode == 3 and "floor-1: done" in r.stderr, r.stderr + log
    assert re.search(r"floor-1 +done, but: 2 of 7000 requests failed", _sh(env, "status").stderr)


def test_a_floor_whose_capture_is_not_whole_has_failed_and_runs_again(node):
    """The trace is what a floor run is for: one never written, or that its own record calls incomplete, left the phase
    done, and no later `all` made it again."""
    tmp, env = node
    out = tmp / "out" / "floor-1"
    for bad, why in ((dict(FAKE_NO_ROOM="1"), "no whole trace"), (dict(FAKE_RECORD='{"complete": false, "incomplete_because": ["7 events lost"]}'), "7 events lost")):
        r = _sh(dict(env, **bad), "floor-1")
        assert "floor-1: FAILED" in r.stderr and why in (out / "phase.log").read_text(), r.stderr + (out / "phase.log").read_text()
        assert not (out / "DONE").exists() and (out / "run.jsonl").exists()
    r = _sh(env, "floor-1")
    assert "floor-1: done" in r.stderr and (out / "metrics.json").exists(), r.stderr


def test_the_metrics_of_both_servers_are_sampled_and_one_with_none_fails_the_run(node, load, engine, monkeypatch, tmp_path):
    """LMCache serves its metrics on its HTTP server alone: the kit asked --prometheus-port, where nothing listened, and
    left the refusal out of the file, so a day's runs would have come back without them and without a word."""
    tmp, env = node
    r = _sh(dict(env, LOAD_ARGS=env["LOAD_ARGS"].replace("--metrics-every 0", "--metrics-every 1")), "floor-1")
    d = tmp / "out" / "floor-1"
    assert "floor-1: done" in r.stderr, r.stderr + (d / "phase.log").read_text()
    seen = (d / "run.jsonl.metrics").read_text()
    assert "lmcache_mp_active_prefetch_jobs 0.0" in seen and "# error" not in seen, seen
    counts = json.loads((d / "run.jsonl").read_text().splitlines()[-1])["metrics"]
    assert len(counts) == 2 and all(n > 0 for n in counts.values()), counts
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")  # a node that reaches Hugging Face through a proxy
    monkeypatch.delenv("no_proxy", raising=False)
    stop, got = threading.Event(), {}
    stop.set()                                              # over before its first sample: the last one is still taken
    out = tmp_path / "m"
    load.sample_metrics([engine.url + "/metrics", "http://127.0.0.1:9/metrics"], 60, str(out), stop, time.monotonic(), got)
    assert [n for n, _ in got.values()] == [1, 0] and "Connection refused" in got["http://127.0.0.1:9/metrics"][1], got
    assert re.search(r"# t=\S+ http://127.0.0.1:9/metrics\n# error URLError: .*refused", out.read_text())
    bad = env["LOAD_ARGS"].replace("--metrics-every 0", "--metrics-every 1 --metrics-url http://127.0.0.1:9/metrics")
    r = _sh(dict(env, LOAD_ARGS=bad), "floor-2")
    assert "floor-2: FAILED" in r.stderr and "no sample of the metrics at http://127.0.0.1:9/metrics" in (tmp / "out" / "floor-2" / "phase.log").read_text()


@pytest.mark.parametrize("name", ["PORT", "SPORT", "PROM"])
def test_a_port_the_engine_needs_and_another_holds_is_said_by_the_check(node, name):
    """LMCache's HTTP server ends at its start when its port is taken: each floor failed, after the hour of compute."""
    import socket
    tmp, env = node
    env.update(SEEDS="1", CORPUS="0")
    with socket.socket() as s:
        s.bind(("127.0.0.1", int(env[name])))
        s.listen(5)
        r = _sh(dict(env, PROBE_S="1"), "check")
        assert r.returncode == 1 and "already listens on port %s," % env[name] in r.stderr and name in r.stderr, r.stderr
        if name != "PORT":
            r = _sh(env, "floor-1")
            log = (tmp / "out" / "floor-1" / "phase.log").read_text()
            assert "floor-1: FAILED" in r.stderr and "already listens on port " + env[name] in log and "in the background" not in log.split("already")[1], log
            for p in ("floor-1", "floor-g4-1"):             # what only a done phase needs stops nothing
                (tmp / "out" / p).mkdir(exist_ok=True)
                (tmp / "out" / p / "DONE").write_text("x")
            assert _sh(env, "check").returncode == 0
    assert _sh(env, "check").returncode == 0


def test_an_engine_that_accepts_and_never_answers_fails_its_phase_within_ready_s(node):
    """The wait for the engine was inside a `curl` with no limit of its own, so READY_S never came to be looked at."""
    tmp, env = node
    t0 = time.monotonic()
    r = _sh(dict(env, FAKE_MUTE="1", READY_S="3", PROBE_S="2"), "compute")
    log = (tmp / "out" / "compute" / "phase.log").read_text()
    assert time.monotonic() - t0 < 40 and "compute: FAILED" in r.stderr and "did not answer in 3 s" in log, log
    assert not _left(tmp)


def test_a_port_another_server_holds_in_silence_is_not_the_phase_s(node):
    import socket
    tmp, env = node
    with socket.socket() as s:
        s.bind(("127.0.0.1", int(env["PORT"])))
        s.listen(5)
        r = _sh(dict(env, PROBE_S="1"), "compute")
    assert "compute: FAILED" in r.stderr and "already answers" in (tmp / "out" / "compute" / "phase.log").read_text(), r.stderr


def test_compute_stops_at_the_first_request_the_engine_leaves_unanswered(load, engine, tmp_path):
    """Its some 45 requests are sent one after another: an engine that hangs held the node for each one's limit in turn."""
    for args, n in ((["--lengths", "64,128", "--contexts", "128"], 1), (["--lengths", "", "--contexts", "128"], 1), (["--lengths", "", "--contexts", "", "--batches", "2,4"], 2)):
        engine.seen.clear()
        engine.delay = lambda body: 60
        out = tmp_path / "compute.json"
        assert load.main(["compute", "--url", engine.url, "--vocab", "5000", "--timeout", "1", *args, "-o", str(out)]) == 1
        got = json.loads(out.read_text())
        assert len(engine.seen) == n and "no answer in 1 s" in got["stopped"] and got["fit"] is None, got


def test_a_report_of_the_run_across_nodes_that_is_not_copied_fails_the_suite(node):
    """It is not in the tarball then, and the suite was done: nobody would have known, nor run it again."""
    tmp, env = node
    shared, cp, tool = tmp / "shared", tmp / "path" / "cp", tmp / "aeiou" / "bin" / "aeiou"
    shared.mkdir()
    env.update(HOSTS="n1 n2", RESULTS_SHARED=str(shared))
    cp.write_text('#!/bin/sh\necho "cp: No space left on device" >&2; exit 1\n')
    cp.chmod(0o755)
    r = _sh(env, "suite")
    log = (tmp / "out" / "suite" / "phase.log").read_text()
    assert r.returncode == 1 and "suite: FAILED" in r.stderr and "it is in %s, aeiou-b200-run2-" % shared in log, log
    cp.unlink()
    was = tool.read_text()
    tool.write_text(was.replace("exit 0; }\n", "exit 0; }\ncase \"$*\" in *\"--results %s\"*) exit 0 ;; esac\n" % shared, 1))
    r = _sh(env, "suite")
    assert r.returncode == 1 and "left no report in %s" % shared in (tmp / "out" / "suite" / "phase.log").read_text(), r.stderr
    tool.write_text(was)
    r = _sh(env, "suite")
    assert r.returncode == 0 and len(list((tmp / "out" / "suite").glob("*/report.json"))) == 2, r.stderr


def test_the_run_across_nodes_gives_up_on_one_that_has_gone(node):
    """ssh alone waits for a node that has gone for as long as TCP does, and asks a person for a password."""
    tmp, env = node
    shared, launch = tmp / "shared", tmp / "aeiou" / "bin" / "aeiou-launch"
    shared.mkdir()
    launch.write_text(launch.read_text().replace("hosts=; while", 'echo "$AEIOU_RSH" >> "$(dirname "$0")/rsh"; hosts=; while'))
    r = _sh(dict(env, HOSTS="n1 n2", RESULTS_SHARED=str(shared)), "suite")
    said = (tmp / "aeiou" / "bin" / "rsh").read_text().splitlines()
    assert "suite: done" in r.stderr and len(said) == 2, r.stderr
    assert all(x.startswith("ssh ") and all(o in x for o in ("BatchMode=yes", "ConnectTimeout=", "ServerAliveInterval=")) for x in said), said


def test_a_download_that_stalls_fails_its_phase(node):
    """curl's --retry acts on a transfer that has ended: one that stands still held the first phase, and the day."""
    import socket
    tmp, env = node
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(20)
        kept = []

        def serve():
            while True:
                try:
                    c, _ = s.accept()
                except OSError:
                    return
                kept.append(c)
                c.recv(4096)
                c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\nabc")
        threading.Thread(target=serve, daemon=True).start()
        env.update(CORPUS_URL="http://127.0.0.1:%d/t.jsonl" % s.getsockname()[1], CORPUS_PREFIX="0", NET_S="1", no_proxy="127.0.0.1")
        t0 = time.monotonic()
        r = subprocess.run(["timeout", "60", "sh", str(SH), "corpus"], env=env, capture_output=True, text=True)
        assert "corpus: FAILED" in r.stderr and time.monotonic() - t0 < 50, r.stderr
        assert len(kept) > 1                            # tried again before it was given up
        for c in kept:
            c.close()


@pytest.mark.parametrize("phase, dies", [("compute", "load"), ("floor-1", "load"), ("compute", "start")])
def test_the_workers_of_an_engine_already_dead_are_ended_too(node, phase, dies):
    """vLLM's main process gone, its workers were on no list and kept the GPUs' memory against every later phase."""
    tmp, env = node
    env.update(FAKE_WORKER="1", STALL_S="20")
    if dies == "load":
        env["FAKE_DIES"] = "1"
    else:
        vllm = tmp / "path" / "vllm"
        vllm.write_text(vllm.read_text().replace("http.server.ThreadingHTTPServer((", "__import__('time').sleep(4); os._exit(1)\nhttp.server.ThreadingHTTPServer(("))
    r = _sh(env, phase)
    assert phase + ": FAILED" in r.stderr and not _left(tmp), (r.stderr, _left(tmp))
    assert not list((tmp / "out" / phase).glob("*.tree"))


def test_a_tier_that_cannot_be_emptied_fails_the_phases_that_use_it_and_no_other(node):
    """NFS's `Directory not empty`: every phase was passed over without a word, and `all` ended with 0."""
    tmp, env = node
    env.update(SEEDS="1", CORPUS="0")
    rm = tmp / "path" / "rm"
    rm.write_text('#!/bin/sh\ncase "$*" in "-rf "*aeiou-b200-g4*) echo "rm: cannot remove: Directory not empty" >&2; exit 1 ;; esac\nexec /usr/bin/rm "$@"\n')
    rm.chmod(0o755)
    host = subprocess.run("hostname -s 2>/dev/null || hostname", shell=True, capture_output=True, text=True).stdout.strip()
    (tmp / "g4" / ("aeiou-b200-g4-" + host)).mkdir()
    r = _sh(env, "all")
    assert r.returncode == 1 and "Directory not empty" in r.stderr, r.stderr
    s = _sh(env, "status").stderr
    for name in ("compute", "floor-1", "suite"):
        assert re.search(r"%s +done" % name, s), s
    assert re.search(r"floor-g4-1 +FAILED \(.*aeiou-b200-g4-", s), s
    rm.unlink()
    r = _sh(env, "all")
    assert r.returncode == 0 and (tmp / "out" / "floor-g4-1" / "DONE").exists(), r.stderr


@pytest.mark.parametrize("tier, name", [("g3", "G3_DIR"), ("g4", "G4_DIR")])
def test_a_tier_root_may_not_write_in_is_named_by_the_check(node, tier, name):
    """An NFS export makes root nobody (root_squash) by default: the check passed, and floor-g4 failed hours later."""
    tmp, env = node
    (tmp / tier).chmod(0o555)
    try:
        r = _sh(env, "check")
    finally:
        (tmp / tier).chmod(0o755)
    assert r.returncode == 1 and "cannot make a directory in " + name in r.stderr, r.stderr
    assert ("root_squash" in r.stderr) == (tier == "g4")
    assert _sh(env, "check").returncode == 0 and not list((tmp / tier).glob("*probe*"))


def test_a_cache_with_no_room_for_the_model_is_named_by_the_check(node):
    """The model is fetched by the first engine start: a full or read-only HF_HOME passed the check, and every phase failed."""
    tmp, env = node
    hub = tmp / "disk"
    hub.mkdir()
    env["HF_HOME"] = str(hub / "hf")
    r = _sh(dict(env, FAKE_FREE_HF="50"), "check")
    assert r.returncode == 1 and "50 GB free" in r.stderr and "HF_HOME" in r.stderr, r.stderr
    hub.chmod(0o555)
    r = _sh(env, "check")
    hub.chmod(0o755)
    assert r.returncode == 1 and "HF_HOME" in r.stderr and "written" in r.stderr, r.stderr
    assert _sh(env, "check").returncode == 0
    _model(hub / "hf" / "hub")
    assert _sh(dict(env, FAKE_FREE_HF="50"), "check").returncode == 0           # held already
    # Hugging Face's other setting names the models' place alone, and `hub` may be a link to a disk with the room
    small = dict(env, FAKE_FREE_HF="50", HF_HOME=str(tmp / "small"))
    assert _sh(dict(small, HF_HUB_CACHE=str(hub / "hf" / "hub")), "check").returncode == 0
    assert _sh(small, "check").returncode == 1
    (tmp / "small").mkdir()
    (tmp / "small" / "hub").symlink_to(tmp / "out")                              # df's stand-in gives `out` room
    (tmp / "out").mkdir(exist_ok=True)
    r = _sh(small, "check")
    assert r.returncode == 0, r.stderr


def test_a_g1_that_vllm_s_log_did_not_give_is_in_the_status(node):
    """G1's real size is one of the things a floor is for; without it the phase was done, with a line in its own log."""
    tmp, env = node
    v = tmp / "path" / "vllm"
    was = v.read_text()
    assert "KV cache size" in was
    v.write_text(was.replace("KV cache size", "KV cache memory"))
    r = _sh(env, "compute")
    assert r.returncode == 3 and "compute: done" in r.stderr, r.stderr
    assert re.search(r"compute +done, but: vLLM's log gives no KV cache size", _sh(env, "status").stderr)


def test_the_exit_status_and_status_say_what_was_skipped_failed_or_left_out(node):
    tmp, env = node
    env.update(SEEDS="1", CORPUS="0", ROOM_S="0")
    r = _sh(dict(env, FAKE_FREE_G4="1"), "floor-g4-1")
    assert r.returncode == 3 and "floor-g4-1: skipped" in r.stderr, r.stderr
    r = _sh(dict(env, SUITE="0", CORPUS="1", CORPUS_URL="file:///nowhere", CORPUS_PREFIX="0", TRACE_GB="0", FAKE_FREE_G3="1"), "corpus")
    assert r.returncode == 1
    r = _sh(dict(env, HOSTS="n1 n2"), "suite")          # no RESULTS_SHARED: its own node's run alone
    assert r.returncode == 3 and "suite: done" in r.stderr, r.stderr
    s = _sh(env, "status").stderr
    assert re.search(r"suite +done, but: .*HOSTS without RESULTS_SHARED", s) and re.search(r"floor-g4-1 +skipped: .*G4_DIR has 1 GB", s), s


def test_the_checksums_are_the_tarballs_own_after_a_later_phase(node):
    """`all` wrote them and a later phase packed the results again: whoever received the files was told they were damaged."""
    tmp, env = node
    env.update(SEEDS="1", CORPUS="0", SUITE="0")
    pack = tmp / "out" / "pack"
    ok = lambda: subprocess.run("sha256sum -c SHA256SUMS-*", shell=True, cwd=pack, capture_output=True, text=True)
    assert _sh(env, "all").returncode == 0 and ok().returncode == 0
    r = _sh(env, "compute")                                 # done before: nothing packed
    (tmp / "out" / "note.txt").write_text("more\n")
    r = _sh(env, "floor-2")
    got = ok()
    assert "floor-2: done" in r.stderr and got.returncode == 0 and got.stdout.count(": OK") == 2, got.stdout + got.stderr


def test_a_pack_cut_short_leaves_no_part_of_a_tarball(node):
    """As large as the traces, it took their room for good and lay among the files to send."""
    tmp, env = node
    pack = tmp / "out" / "pack"
    pack.mkdir(parents=True)
    host = subprocess.run("hostname -s 2>/dev/null || hostname", shell=True, capture_output=True, text=True).stdout.strip()
    (pack / ("b200-traces-%s.tar.zst.part999999999" % host)).write_text("killed outright, the node restarted since")
    other = pack / ("b200-results-%s.tar.gz.part%d" % (host, os.getpid()))
    other.write_text("being written by a process that runs")
    env.update(SEEDS="1", CORPUS="0", SUITE="0")
    for z in ("zstd", "gzip"):
        (tmp / "path" / z).write_text('#!/bin/sh\n[ -f %s/go ] && exec cat\ntouch %s/packing; echo part; exec sleep 60\n' % (tmp, tmp))
        (tmp / "path" / z).chmod(0o755)
    tar = tmp / "path" / "tar"                              # the results' own gzip is not the stand-in's
    tar.write_text('#!/bin/sh\nPATH=/usr/bin:/bin exec tar "$@"\n')
    tar.chmod(0o755)
    p = subprocess.Popen(["sh", str(SH), "all"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    while not (tmp / "packing").exists():
        assert p.poll() is None
        time.sleep(0.1)
    assert _sh(env, "stop").returncode == 0 and p.wait(timeout=60) == 143
    assert [x.name for x in pack.glob("*.part*")] == [other.name]


@pytest.mark.parametrize("name", ["stack.pid", "vllm.pid", "server.pid"])
def test_an_engine_whose_process_id_cannot_be_kept_is_ended(node, name):
    """OUT full as an engine starts: with no file of its id nothing stopped it, the phase was done, `stop` did not find
    it, and every later phase met its port and the GPUs' memory taken."""
    tmp, env = node
    mv = tmp / "path" / "mv"
    mv.write_text('#!/bin/sh\ncase "$2" in */%s) echo "mv: No space left on device" >&2; exit 1 ;; esac\nexec /usr/bin/mv "$@"\n' % name)
    mv.chmod(0o755)
    r = _sh(dict(env, FAKE_WORKER="1", STALL_S="20"), "floor-1")
    log = "".join((tmp / "out" / "floor-1" / f).read_text() for f in ("phase.log", "stack.log"))
    assert "floor-1: FAILED" in r.stderr and "could not be written in" in log and not _left(tmp), (r.stderr, _left(tmp))


def test_no_phase_starts_on_a_results_directory_without_room(node):
    tmp, env = node
    env.update(ROOM_S="0", CORPUS="0")
    r = _sh(dict(env, FAKE_FREE_GB="0", FAKE_FREE_G3="9000", FAKE_FREE_G4="9000"), "compute")
    assert r.returncode == 3 and "OUT has 0 GB free, compute needs 1" in r.stderr and not (tmp / "out" / "compute" / "vllm.log").exists(), r.stderr
    r = _sh(dict(env, FAKE_FREE_GB="0", FAKE_FREE_G3="9000", FAKE_FREE_G4="9000"), "check")
    assert r.returncode == 1 and "OUT has 0 GB free, compute needs 1" in r.stderr, r.stderr


def test_a_model_s_directory_is_traced_and_one_with_a_blank_refused_by_the_check(node):
    """HF_HOME with a blank passed the check and failed every traced phase; a MODEL given as a directory was no root."""
    tmp, env = node
    (tmp / "my hf" / "hub").mkdir(parents=True)
    r = _sh(dict(env, HF_HOME=str(tmp / "my hf")), "check")
    assert r.returncode == 1 and "white space in" in r.stderr and "HF_HOME" in r.stderr, r.stderr
    (tmp / "a model").mkdir()
    r = _sh(dict(env, MODEL=str(tmp / "a model")), "check")
    assert r.returncode == 1 and "white space in" in r.stderr, r.stderr
    (tmp / "scout").mkdir()
    (tmp / "hf" / "hub").mkdir(parents=True)
    r = _sh(dict(env, MODEL="scout", HF_HOME="hf"), "floor-1", cwd=tmp)
    log = (tmp / "out" / "floor-1" / "phase.log").read_text()
    assert "floor-1: done" in r.stderr and "--root %s/scout " % tmp in log and "--root %s/hf/hub " % tmp in log, r.stderr + log


def _packed(tmp, out="out"):
    """The results tarball's names, and what its files hold."""
    (tar,) = (tmp / out / "pack").glob("b200-results-*.tar.gz")
    held = subprocess.run(["tar", "tzf", str(tar)], capture_output=True, text=True).stdout.split()
    return held, subprocess.run(["tar", "xzOf", str(tar)], capture_output=True).stdout.decode(errors="replace")


def test_results_on_a_linked_directory_are_packed_and_not_the_link(node):
    """OUT a link to a bigger disk: the tarball held the link alone, "results packed", its checksum OK."""
    tmp, env = node
    (tmp / "disk").mkdir()
    (tmp / "out").symlink_to("disk")
    r = _sh(env, "compute")
    held, _ = _packed(tmp)
    assert r.returncode == 0 and "disk/compute/compute.json" in held and "disk/b200.log" in held, (held, r.stderr)


def test_only_what_the_script_made_is_packed_or_changed(node):
    """With HF_HOME and b200.env in OUT, the model and its token went into the tarball to send, and the token's value was
    taken out of b200.env itself, which the shell then refused: every later engine, `status`, and `stop` failed."""
    tmp, env = node
    out = tmp / "out"
    mine = {"b200.env": "HF_TOKEN=hf_SecretSecret1\nSUITE=0\nCORPUS=0\nSEEDS=1\n", "hf/token": "hf_SecretSecret1", "hf/hub/weights": "weights",
            ".netrc": "hf_SecretSecret1", "floor-plans/a": "hf_SecretSecret1", "other/cap/trace.txt": "not a phase's", "..x": "two dots"}
    for f, text in mine.items():
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        (out / f).write_text(text)
    env.update(B200_ENV=str(out / "b200.env"), HF_HOME=str(out / "hf"), SUITE="0", CORPUS="0", SEEDS="1")
    r = _sh(env, "all")
    assert r.returncode == 0 and "floor-g4-1: done" in r.stderr, r.stderr
    assert {f: (out / f).read_text() for f in mine} == mine
    held, text = _packed(tmp)
    for d in ("compute/compute.json", "floor-1/run.jsonl", "floor-g4-1/g1.json", "check/node.txt", "b200.log", "started"):
        assert "out/" + d in held, held
    assert "hf_Secret" not in text and not [x for x in held if re.match(r"out/(hf|b200.env|\.netrc|floor-plans|other|pack)", x)], held
    assert "hf_token=<redacted>" in text                                     # what the script made is still cleaned
    said = re.search(r"not packed, being none of this script's: (.*)", r.stderr).group(1).split()
    assert sorted(said) == ["..x", ".netrc", "b200.env", "floor-plans", "hf", "other"], said
    (traces,) = (out / "pack").glob("b200-traces-*.tar.*")
    assert "other" not in subprocess.run(["tar", "tf", str(traces)], capture_output=True, text=True).stdout
    r = _sh(env, "status")                                                   # and lists the phases alone
    assert r.returncode == 0 and "floor-1 " in r.stderr and not re.search(r"^  (hf|other|floor-plans) ", r.stderr, re.M), r.stderr
    assert "none of this script" not in (out / "b200.log").read_text()       # which is sent


def _model(hub, files=("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"), commit="abc", index=True):
    """The kit's model in Hugging Face's cache at `hub` as huggingface_hub lays it out, two weight files, those of `files` whole."""
    repo = hub / "models--RedHatAI--Llama-4-Scout-17B-16E-Instruct-FP8-dynamic"
    snap = repo / "snapshots" / commit
    for d in (snap, repo / "blobs", repo / "refs"):
        d.mkdir(parents=True, exist_ok=True)
    (repo / "refs" / "main").write_text(commit)
    names = ["model-0000%d-of-00002.safetensors" % i for i in (1, 2)]
    texts = {"config.json": "{}", **({"model.safetensors.index.json": json.dumps({"metadata": {}, "weight_map": {"layer.%d.weight" % i: n for i, n in enumerate(names)}})} if index else {})}
    for f in [*texts, *names]:
        blob = repo / "blobs" / (commit + f)
        if f in texts or f in files:
            blob.write_text(texts.get(f, "w"))
            if not (snap / f).is_symlink():
                (snap / f).symlink_to(os.path.relpath(blob, snap))
        else:
            (repo / "blobs" / (commit + f + ".incomplete")).write_text("")


def test_a_model_whose_download_was_cut_short_is_not_held(node):
    """`hf download` ended by a full disk leaves a snapshot with the files done so far: the check took it for the model,
    and asked for neither the room nor the right to fetch the rest."""
    tmp, env = node
    env.update(HF_HOME=str(tmp / "hf"), FAKE_FREE_HF="50", FAKE_HF="401", CORPUS="0")
    one = ("model-00001-of-00002.safetensors",)
    for kw in (dict(files=one), dict(files=one, index=False)):
        _model(tmp / "hf" / "hub", **kw)
        r = _sh(env, "check")
        assert r.returncode == 1 and "50 GB free" in r.stderr and "answers 401" in r.stderr, (kw, r.stderr)
        shutil.rmtree(tmp / "hf")
    _model(tmp / "hf" / "hub")
    assert _sh(env, "check").returncode == 0
    _model(tmp / "hf" / "hub", files=one, commit="def")                      # a newer one begun, refs/main its own
    assert _sh(env, "check").returncode == 1
    (tmp / "scout").mkdir()                                                  # a plain directory is the person's own
    assert _sh(dict(env, MODEL=str(tmp / "scout")), "check").returncode == 0
    repo = tmp / "one" / "hub" / "models--a--b" / "snapshots" / "x"          # a small model: one file, no index
    repo.mkdir(parents=True)
    (repo / "config.json").write_text("{}")
    small = dict(env, MODEL="a/b", HF_HOME=str(tmp / "one"))
    assert _sh(small, "check").returncode == 1
    (repo / "model.safetensors").write_text("w")
    assert _sh(small, "check").returncode == 0


def test_a_trace_or_a_fit_of_other_blocks_is_refused_and_not_sent_as_shorter_prompts(load, node, tmp_path):
    """A corpus in blocks of 128 tokens: each block sent as 64, half of every prompt, with no word."""
    def corpus(size):
        q = dict(type="n", t=0.0, api_time=1.0, out=2, hash_ids=[1, 2], model="m", **{"in": 2 * size})
        (tmp_path / "traces.jsonl").write_text(json.dumps(dict(id="a", hash_id_scope="local", block_size=size, requests=[q])) + "\n")
        importlib.import_module("read_agentx").convert(tmp_path / "traces.jsonl", tmp_path / "trace.jsonl")
        return ["run", "--params", *map(str, PARAMS), "--seed", "1", "--url", "http://127.0.0.1:1", "--set", "warmup_s=1",
                "--set", "measured_s=1", "--drain-s", "1", "-o", str(tmp_path / "run.jsonl")]
    args = corpus(128)
    with pytest.raises(SystemExit, match="blocks are of 128 tokens.* 64"):
        load.main(args + ["--trace", str(tmp_path / "trace.jsonl"), "--main-prefix", "0"])
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps(dict(json.loads((KV / "trees.fit.json").read_text()), block_tokens=128)))
    with pytest.raises(SystemExit, match="blocks are of 128 tokens.* 64"):
        load.main(args + ["--fit", str(fit)])
    _, env = node
    env.update(CORPUS_URL="file://%s" % (tmp_path / "traces.jsonl"), CORPUS_PREFIX="0")
    r = _sh(env, "corpus")
    assert r.returncode == 1 and "blocks are of 128 tokens" in (tmp_path / "out" / "corpus" / "phase.log").read_text(), r.stderr
    corpus(64)
    assert _sh(env, "corpus").returncode == 0 and load.heldout.Corpus(str(tmp_path / "trace.jsonl"), 0).off


def test_a_run_of_a_trace_asks_for_its_main_prefix_and_says_it(load, tmp_path, monkeypatch, capsys):
    """A trace's sessions were sent sharing a prompt, or not, with no word of which (RC11), and then one guessed from it: it is asked for, by
    `--check` too, with the trace there or not."""
    q = lambda t, ids: dict(type="n", t=t, api_time=1.0, out=2, hash_ids=ids, model="m", **{"in": 64 * len(ids)})
    (tmp_path / "raw.jsonl").write_text("".join(json.dumps(dict(id="s%d" % i, hash_id_scope="local", block_size=64, requests=[
        q(0.0, [1, 2, 3, 4, 5]), q(5.0, [1, 2, 3, 6])])) + "\n" for i in range(4)))
    importlib.import_module("read_agentx").convert(tmp_path / "raw.jsonl", tmp_path / "trace.jsonl")
    monkeypatch.setattr(load, "Load", lambda *a: sys.exit("as far as the load"))
    args = ["run", "--params", *map(str, PARAMS), "--seed", "1", "-o", str(tmp_path / "run.jsonl"), "--trace"]
    for more, listed in (((str(tmp_path / "trace.jsonl"),), True), ((str(tmp_path / "trace.jsonl"), "--check"), True), ((str(tmp_path / "none"), "--check"), False)):
        with pytest.raises(SystemExit) as e:
            load.main(args + list(more))
        err = capsys.readouterr().err
        assert e.value.code == 2 and "--main-prefix BLOCKS is needed" in err and ("         3       192       4         4" in err) == listed, err
        assert err.endswith(" ".join(args[-1:] + list(more)) + " --main-prefix N\n") and not (tmp_path / "run.jsonl").exists(), err
    with pytest.raises(SystemExit, match="as far as the load"):
        load.main(args + [str(tmp_path / "trace.jsonl"), "--main-prefix", "3"])
    assert "b200_load.py: main prefix 3 blocks, given: shared by every session" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        load.main(args[:-1] + ["--main-prefix", "3"])
    assert "a fit holds its own" in capsys.readouterr().err


def test_a_corpus_of_one_s_own_needs_its_main_prefix(node):
    """b200.sh knows the AgentX corpus's, 511 blocks; another's is asked for by the check, before any phase."""
    tmp, env = node
    env.update(CORPUS="1", DRY="1")
    assert "corpus/trace.jsonl --main-prefix 511 " in _sh(env, "floor-corpus-1").stderr
    env["CORPUS_URL"] = "file:///mine.jsonl"
    for cmd in ("check", "corpus", "floor-1"):
        r = _sh(env, cmd)
        assert r.returncode == 1 and "set CORPUS_PREFIX to the length of the system prompt" in r.stderr and "LOAD_ARGS" not in r.stderr and "start (" not in r.stderr, r.stderr
    assert "CORPUS_PREFIX" in _sh(dict(env, CORPUS_PREFIX="x"), "check").stderr
    assert "CORPUS_PREFIX" not in _sh(dict(env, CORPUS="0"), "check").stderr
    r = _sh(dict(env, CORPUS="0"), "floor-corpus-1")                          # by its name, whatever CORPUS says
    assert r.returncode == 1 and "set CORPUS_PREFIX" in r.stderr, r.stderr
    assert "trace.jsonl --main-prefix 7 " in _sh(dict(env, CORPUS_PREFIX="7"), "floor-corpus-1").stderr


def test_a_phase_or_a_capture_moved_to_another_disk_and_linked_is_packed(node):
    """OUT filled and floor-1, or a cap of 75 GB, was moved and linked: each tarball held the link, "results packed"."""
    tmp, env = node
    out, big = tmp / "out", tmp / "big"
    for f, text in (("floor-1/run.jsonl", "{}"), ("floor-1/vllm.log", "hf_SecretSecret1"), ("floor-1/cap/trace.txt", "calls one"),
                    ("cap/trace.txt", "calls two"), ("cap/capture.json", "hf_SecretSecret1"), ("b200.log", "said before\n"), ("mine", "hf_SecretSecret1")):
        (big / f).parent.mkdir(parents=True, exist_ok=True)
        (big / f).write_text(text)
    for d in ("compute", "floor-g4-1", "suite"):
        (out / d).mkdir(parents=True)
        (out / d / "phase.log").write_text("log")
    (out / "floor-1").symlink_to(big / "floor-1")
    (out / "floor-g4-1" / "cap").symlink_to(big / "cap")
    (out / "b200.log").symlink_to(big / "b200.log")
    (out / "compute" / "aside").symlink_to(big / "mine")                     # no link of ours: named, not followed
    (out / "suite" / "cap").symlink_to(tmp)                                  # and one that holds OUT itself
    (out / "floor-2").symlink_to(out)
    (out / "check").symlink_to(tmp / "gone")
    env["HF_TOKEN"] = "hf_SecretSecret1"
    r = _sh(env, "pack")
    assert r.returncode == 0, r.stderr
    held, text = _packed(tmp)
    want = ["b200.log", "compute/", "compute/phase.log", "floor-1/", "floor-1/cap/", "floor-1/run.jsonl", "floor-1/vllm.log", "floor-g4-1/",
            "floor-g4-1/cap/", "floor-g4-1/cap/capture.json", "floor-g4-1/phase.log", "suite/", "suite/phase.log"]
    assert sorted(held) == ["out/" + x for x in want] and "said before" in text and "hf_Secret" not in text, (held, text)
    assert (out / "b200.log").is_symlink() and (big / "mine").read_text() == "hf_SecretSecret1"
    (traces,) = (out / "pack").glob("b200-traces-*.tar.*")
    ls = subprocess.run(["tar", "tf", str(traces)], capture_output=True, text=True).stdout.split()
    assert sorted(ls) == ["floor-1/cap/", "floor-1/cap/trace.txt", "floor-g4-1/cap/", "floor-g4-1/cap/capture.json", "floor-g4-1/cap/trace.txt"], ls
    assert sorted(re.search(r"not followed, and what they lead to not packed: (.*)", r.stderr).group(1).split()) == ["check", "compute/aside", "floor-2", "suite/cap"], r.stderr


def test_a_token_in_a_log_with_a_nul_byte_is_taken_out(node):
    """grep -I took such a log for no text and passed over it: the token was in the tarball, with no word."""
    tmp, env = node
    (tmp / "out" / "compute").mkdir(parents=True)
    log = tmp / "out" / "compute" / "vllm.log"
    log.write_bytes(b"INFO \0 \xff x\nhf_token=hf_SecretSecret1 \0\n")
    r = _sh(dict(env, HF_TOKEN="hf_SecretSecret1"), "pack")
    assert r.returncode == 0 and "taken out" in r.stderr, r.stderr
    assert log.read_bytes() == b"INFO \0 \xff x\nhf_token=<redacted> \0\n" and "hf_Secret" not in _packed(tmp)[1]


def test_a_part_that_cannot_be_listed_is_no_pack(node):
    tmp, env = node
    (tmp / "out" / "compute").mkdir(parents=True)
    f = tmp / "path" / "find"
    f.write_text('#!/bin/sh\n/usr/bin/find "$@"\nexit 1\n')
    f.chmod(0o755)
    r = _sh(env, "pack")
    assert r.returncode == 1 and "packing the results failed" in r.stderr and not list((tmp / "out" / "pack").glob("*")), r.stderr


def test_the_rest_of_a_model_needs_the_room_of_the_rest(node):
    """An engine's own download ended by READY_S: the check then asked for the room of the whole model beside what is there."""
    tmp, env = node
    env.update(HF_HOME=str(tmp / "hf"), CORPUS="0")
    _model(tmp / "hf" / "hub", files=("model-00001-of-00002.safetensors",))
    blobs = tmp / "hf" / "hub" / "models--RedHatAI--Llama-4-Scout-17B-16E-Instruct-FP8-dynamic" / "blobs"
    os.truncate(blobs / "abcmodel-00001-of-00002.safetensors", 70 * 10**9)
    for free, rc, says in (("46", 0, None), ("44", 1, "44 GB free and 70 GB of it")):
        r = _sh(dict(env, FAKE_FREE_HF=free), "check")
        assert r.returncode == rc and (says or "check: passed") in r.stderr and "begun" not in r.stderr, r.stderr
    os.truncate(blobs / "abcmodel-00002-of-00002.safetensors.incomplete", 30 * 10**9)    # gone on with by some versions
    r = _sh(dict(env, FAKE_FREE_HF="15"), "check")
    assert r.returncode == 0 and "70 GB whole and 30 GB begun" in r.stderr, r.stderr
    assert _sh(dict(env, FAKE_FREE_HF="9"), "check").returncode == 1


def test_the_snapshot_that_vllm_is_told_to_read_is_the_one_looked_at(node):
    """A revision held whole and pinned was refused for refs/main's, another that is not; and one pinned that is not, let by."""
    tmp, env = node
    env.update(HF_HOME=str(tmp / "hf"), CORPUS="0", FAKE_FREE_HF="40")
    hub = tmp / "hf" / "hub"
    _model(hub)
    _model(hub, files=(), commit="def")
    (hub / "models--RedHatAI--Llama-4-Scout-17B-16E-Instruct-FP8-dynamic" / "refs" / "v1").write_text("abc")
    for args, rc in (("", 1), ("--revision abc", 0), ("--seed 1 --revision=v1", 0), ("--revision def", 1), ("--revision v2", 1)):
        r = _sh(dict(env, VLLM_ARGS=args), "check")
        assert r.returncode == rc, (args, r.stderr)


@pytest.mark.parametrize("names, held", [(("consolidated.00.pth",), 1), (("q-00001-of-00002.gguf", "q-00002-of-00002.gguf"), 1),
                                         (("m-00001-of-00002.safetensors", "training_args.bin"), 0), (("tokenizer.json",), 0)])
def test_weights_without_an_index_are_held_as_their_names_say(node, names, held):
    tmp, env = node
    snap = tmp / "hf" / "hub" / "models--a--b" / "snapshots" / "x"
    snap.mkdir(parents=True)
    for n in names:
        (snap / n).write_text("w")
    r = _sh(dict(env, MODEL="a/b", HF_HOME=str(tmp / "hf"), FAKE_HF="401"), "check")
    assert r.returncode == 1 - held, r.stderr


def test_a_corpus_or_a_fit_of_other_blocks_stops_the_check(load, node):
    """The check passed, and each floor failed once its engine had loaded."""
    tmp, env = node
    fit, trace = tmp / "f.json", tmp / "out" / "corpus" / "trace.jsonl"
    fit.write_text(json.dumps(dict(json.loads((KV / "trees.fit.json").read_text()), block_tokens=128)))
    r = _sh(dict(env, CORPUS="0", LOAD_ARGS=env.get("LOAD_ARGS", "") + " --fit %s" % fit), "check")
    assert r.returncode == 1 and "blocks are of 128 tokens" in r.stderr, r.stderr
    trace.parent.mkdir(parents=True)
    trace.write_text('{"aeiou_prompt_trace": 1, "source": {}, "block_tokens": 128, "blocks": "session", "clock": "session"}\n')
    env["CORPUS"] = "1"
    assert _sh(env, "check").returncode == 0                                 # a corpus phase that failed, to be run again
    (trace.parent / "DONE").write_text("")                                   # v0.10.3's, which looked at no block
    r = _sh(env, "check")
    assert r.returncode == 1 and "blocks are of 128 tokens" in r.stderr and "CORPUS=0" in r.stderr, r.stderr
    assert _sh(env, "compute").returncode == 0 and _sh(dict(env, CORPUS="0"), "check").returncode == 0


@pytest.mark.parametrize("args", [["replay", "T", "--fit", "F", "--seed", "1"], ["check", "T", "--even", "F", "--odd", "F", "--jobs", "1", "-o", "O"], ["tail", "T", "--fit", "F"],
                                  ["point", "--fit", "F", "--seed", "1", "--params", *map(str, PARAMS)]], ids=lambda a: a[0])
def test_every_command_of_heldout_refuses_a_fit_of_other_blocks(load, tmp_path, args, monkeypatch):
    def went_on(*a, **kw):
        raise AssertionError("not refused")
    for f in ("replay", "point", "generate"):
        monkeypatch.setattr(load.heldout, f, went_on)
    q = dict(type="n", t=0.0, api_time=1.0, out=2, hash_ids=[1, 2], model="m", **{"in": 128})
    (tmp_path / "raw.jsonl").write_text(json.dumps(dict(id="a", hash_id_scope="local", block_size=64, requests=[q])) + "\n")
    importlib.import_module("read_agentx").convert(tmp_path / "raw.jsonl", tmp_path / "t.jsonl")
    fit = tmp_path / "f.json"
    fit.write_text(json.dumps(dict(json.loads((KV / "trees.fit.json").read_text()), block_tokens=128)))
    with pytest.raises(ValueError, match="blocks are of 128 tokens"):
        load.heldout.main([{"T": str(tmp_path / "t.jsonl"), "F": str(fit), "O": str(tmp_path / "o")}.get(a, a) for a in args])


@pytest.mark.parametrize("how", ["TERM", "TERM twice", "INT to all"])
@pytest.mark.parametrize("shell", ["sh", "bash"])
def test_an_interrupt_before_the_phase_s_process_is_noted_ends_it_too(node, shell, how):
    """`work` starts the phase and then writes its process in work.pid: a signal in between found no phase to end, and it
    ran on with nothing above it, unknown to `stop`. Here born's awk, that note's, takes 3 s."""
    tmp, env = node
    (tmp / "corpus.jsonl").write_text("")
    held = tmp / "held"
    if shell == "bash":
        (tmp / "path" / "sh").symlink_to(shutil.which("bash"))
    for name, text in (("curl", 'case "$*" in *traces.jsonl*) for i in $(seq 300); do sleep 0.1; done; exit 0 ;; esac\nexec /usr/bin/curl "$@"'),
                       ("awk", 'case "$*" in *"print \\$20"*) [ ! -f "%s/out/corpus/phase.log" ] || ! mkdir "%s" 2>/dev/null || sleep 3 ;; esac\nexec /usr/bin/awk "$@"' % (tmp, held)),
                       # the phase says nothing until that awk is held: on a busy host the one held was now and then the phase's own
                       ("tee", 'while [ -f "%s/out/corpus/phase.log" ] && [ ! -d "%s/held" ]; do sleep 0.05; done\nexec /usr/bin/tee "$@"' % (tmp, tmp))):
        (tmp / "path" / name).write_text("#!/bin/sh\n%s\n" % text)
        (tmp / "path" / name).chmod(0o755)
    env.update(SEEDS="1", CORPUS="1")
    p = _started(tmp, env, "corpus", "run: curl")
    assert held.exists() and not (tmp / "out" / "work.pid").exists()
    for _ in range(2 if how == "TERM twice" else 1):
        p.send_signal(signal.SIGTERM) if how != "INT to all" else os.killpg(p.pid, signal.SIGINT)
        time.sleep(0.3)
    p.wait(timeout=60)
    log = (tmp / "out" / "b200.log").read_text()
    assert not _left(tmp) and p.returncode == 143 and log.count("interrupted: stopping") == 1, (_left(tmp), p.returncode, log)
    assert not list((tmp / "out").glob("*.pid"))


@pytest.mark.parametrize("shell", ["sh", "bash"])
def test_an_interrupt_as_a_phase_ends_by_itself_still_stops_and_packs(node, shell):
    """The phase was over, by itself or by the same Ctrl-C, before its process was noted, so there was none to ask to end: `halt` read a name it had not set, and
    the shell ended there with status 1 (dash 2), the engine not stopped and nothing packed (CI, 2027-01-01)."""
    tmp, env = node
    (tmp / "corpus.jsonl").write_text("")
    if shell == "bash":
        (tmp / "path" / "sh").symlink_to(shutil.which("bash"))
    for name, text in (("curl", 'case "$*" in *traces.jsonl*) touch "%s/ended"; exit 0 ;; esac\nexec /usr/bin/curl "$@"' % tmp),
                       ("awk", 'case "$*" in *"print \\$20"*) [ ! -f "%s/out/corpus/phase.log" ] || ! mkdir "%s/held" 2>/dev/null || while [ ! -f "%s/go" ]; do sleep 0.05; done ;; esac\nexec /usr/bin/awk "$@"' % (tmp, tmp, tmp)),
                       ("tee", 'while [ -f "%s/out/corpus/phase.log" ] && [ ! -d "%s/held" ]; do sleep 0.05; done\nexec /usr/bin/tee "$@"' % (tmp, tmp))):
        (tmp / "path" / name).write_text("#!/bin/sh\n%s\n" % text)
        (tmp / "path" / name).chmod(0o755)
    env.update(SEEDS="1", CORPUS="1")
    p = _started(tmp, env, "corpus", "run: curl")
    for _ in range(600):
        if (tmp / "ended").exists():
            break
        time.sleep(0.05)
    time.sleep(1)                                                           # the phase has ended, and its note is still held
    assert (tmp / "held").exists() and not (tmp / "out" / "work.pid").exists()
    p.send_signal(signal.SIGTERM)
    (tmp / "go").touch()
    p.wait(timeout=60)
    log = (tmp / "out" / "b200.log").read_text()
    assert not _left(tmp) and p.returncode == 143 and "results packed" in log, (_left(tmp), p.returncode, log)


def test_a_file_whose_name_is_no_text_is_packed(node):
    """grep in the caller's UTF-8 took the list of files for binary there, and left the file out."""
    tmp, env = node
    phase = tmp / "out" / "compute"
    phase.mkdir(parents=True)
    (phase / "phase.log").write_text("x\n")
    odd = os.fsencode(phase) + b"/caf\xe9.log"
    with open(odd, "w") as f:
        f.write("kept\n")
    r = _sh(dict(env, LC_ALL="C.UTF-8"), "pack")
    assert r.returncode == 0, r.stderr
    tar, = [p for p in (tmp / "out" / "pack").glob("*results*") if "sha" not in p.name]
    names = subprocess.run(["tar", "--quoting-style=literal", "-tf", tar], capture_output=True, check=True).stdout
    assert b"/caf\xe9.log" in names, names


def test_a_file_that_goes_while_it_is_packed_is_named_and_the_rest_is_packed(node):
    """`pack` by hand beside `all`, which moves an earlier try aside: tar's list named what was no longer there."""
    tmp, env = node
    out = tmp / "out"
    def files():
        for f in ("compute/phase.log", "compute/gone.log", "floor-1/cap/trace.txt", "floor-1/cap/gone.txt", "suite/phase.log"):
            (out / f).parent.mkdir(parents=True, exist_ok=True)
            (out / f).write_text("kept")
    files()
    tar, find = tmp / "path" / "tar", tmp / "path" / "find"
    tar.write_text('#!/bin/sh\nl=$(mktemp -p "%s")\ncat > "$l"\ncase "$*" in *results*) rm -f "%s"/*/gone.log ;; *) rm -f "%s"/*/cap/gone.txt ;; esac\n/usr/bin/tar "$@" < "$l"\n' % (tmp, out, out))
    find.write_text('#!/bin/sh\nrm -rf "%s/suite"\nexec /usr/bin/find "$@"\n' % out)
    for f in (tar, find):
        f.chmod(0o755)
    r = _sh(env, "pack")
    held, _ = _packed(tmp)
    assert r.returncode == 0 and "out/compute/phase.log" in held and not [x for x in held if "gone.log" in x or "suite" in x], (held, r.stderr)
    said = [x for x in r.stderr.splitlines() if "gone while" in x]
    assert [x.split(": ")[-1].split() for x in said] == [["out/suite"], ["out/compute/gone.log"], ["floor-1/cap/gone.txt"]], r.stderr
    (traces,) = (out / "pack").glob("b200-traces-*.tar.*")
    assert "floor-1/cap/trace.txt" in subprocess.run(["tar", "tf", str(traces)], capture_output=True, text=True).stdout
    assert not list((out / "pack").glob("*.part*"))
    # but a file it could not read, beside one that is gone, is no pack; and the last one packed stays
    files()
    before = {f: f.read_bytes() for f in (out / "pack").iterdir()}
    tar.write_text(tar.read_text() + 'echo "/usr/bin/tar: out/x: Read error at byte 0, while reading 9 bytes: Input/output error" >&2\nexit 2\n')
    r = _sh(env, "pack")
    assert r.returncode == 1 and "packing the results failed" in r.stderr, r.stderr
    assert {f: f.read_bytes() for f in (out / "pack").iterdir()} == before
