"""The KV case's load on a real engine (brief item 99, 2026-12-29): the sessions the KV abstract issues at a load point,
sent to a vLLM server as requests, each request's time to first token measured, so a case's floor, its compute
constants, and its G1 can be judged against a real engine rather than the roofline and the model the case states.

    python b200_load.py run --params CASE.params.json... --seed S [--fit trees.fit.json | --trace CORPUS --main-prefix BLOCKS]
                            [--url http://127.0.0.1:8000] [--model NAME] [--set NAME=VALUE]... [--vocab 200000]
                            [--metrics-every 10] [--metrics-url URL]... [--drain-s 900] [--procs 8] -o OUT.jsonl
    python b200_load.py compute [--url ...] [--model NAME] [--lengths 1024,...] [--contexts 65536,...]
                                [--news 1024,16384] [--batches 1,64,256,1024] [--repeats 3] [--procs 16]
                                [--params ...] -o OUT.json
    python b200_load.py summary OUT.jsonl... [--sla 4.0] [--alpha 0.5]
    python b200_load.py g1 VLLM.log --params CASE.params.json...

`run`: the sessions are `heldout.point`'s with `--match` (`heldout.point_sessions`), the abstract's own at `--seed`
(their arrivals and trees from the runner's keys), the generator's events drawn from `--fit` (the kit's
`trees.fit.json`), or the corpus's own sessions with `--trace` (`read_agentx.py`'s common prompt trace) and
`--main-prefix`, the blocks they all start with (511 for the AgentX corpus; without it the command stops and lists the likeliest). ARR =
sessions_copy × (W + M) ÷ life_s sessions arrive over [0, W + M) of the run's clock, real seconds from its start, as the
abstract's do on its demand clock; the case's history must be 0 (an engine starts empty). A request is sent when every
request it waits for (`after`) has ended and its delay has passed, on the run's clock: the loop is closed by the engine,
as an agent's is, where the abstract's demand clock is not, so a slow engine sends later. A request whose time comes at
or after W + M is not sent, and neither is any that waits for it; the requests sent before then are waited for up to
`--drain-s` past it, and one still replying then has a row all the same, with its first token's time when that has come.

A prompt is the request's blocks of 64 tokens, each block's tokens drawn from its key (the session's own blocks keyed by
the session, the two shared prefixes by their place, as `point` keys them), cut to the request's tokens, so two requests
that share blocks send the same tokens and vLLM's prefix cache and LMCache see the session's reuse. A reply is asked for
with `max_tokens` the request's `out` and `ignore_eos`, streamed: the time to first token is from the request's send to
the first streamed token. A request is judged when it is sent in [W, W + M). One JSON line a request sent, after a
header line, and a summary line last; a request still replying when the run ended has `unfinished` true and no `end`;
with `--metrics-every`, `/metrics` of the server (and of each `--metrics-url`) is written every so many seconds, and at
the end, beside OUT, `OUT.metrics`; the summary counts each one's samples (`metrics`), and one that never gave any fails the run. The sessions are shared among `--procs` processes on one clock, each session whole in one (no
request waits for another session's): in one Python process the reading of the other requests' streams added 0.1 to 0.2
s to a first token at p99 at the case's 170 streams (2026-12-29). Every session is drawn before the clock starts (the
corpus's largest takes most of a minute, and its first request was late by it, in the process that times the others'
tokens), for the corpus's sessions at the Scout case a few minutes, about 3 GB of block keys over the processes, and at
most some 2 GB in each as it draws. A request's `late` is how long after its time it was sent, the summary's
`late_max_s` the most.

`compute`: vLLM alone (no LMCache), its prefix cache on, one request at a time: each length's prefill (a prompt of new
tokens, one output token), each context's prefill of new tokens after it (the context sent first and held in G1), and
each batch's decode; the prefill fitted as the case states it, a + b·n + c·n·(k + n/2) for n new tokens after k held (k what the
engine says it found cached, when it says), by least squares, and the decode's time a token by batch, beside the case's own values when `--params` is given. A batch's
requests are shared among `--procs` processes (one Python process cannot read 1,024 streams as fast as they come, and
had 226 of them open at most, 2026-12-29) and the decode is timed only while every one of them streams, from the last
first token to the first last one: each request's tokens in that time, counted by the server's own running usage (vLLM
joins tokens into one event for a reader that lags), and the median over the requests of the time a token. The replies
are 256 tokens and one more a request of the batch, and are asked for again twice and four times as long when that left
fewer than 32 tokens of the full batch; when it still did, or a request failed, `median_ns` is null and `why` says so.
`open_at_once` is the most requests that streamed together.

`summary`: each file's and the files' pooled judged time to first token, p50, p90, p99, and the p99's 95 % upper bound
(`aeiou.catalog.bound_rank`, the runner's), against the SLA and alpha × SLA, the floor's share. A judged request with no
time, failed or without its first token when the run ended, is in no percentile: they are counted
(`judged_without_ttft`; null for a run cut short, which has no summary line, or that lost a process), and with any the p99 is a lower bound,
said so, that may show the SLA missed but never met.

`g1`: vLLM's KV cache as it started (its log's `GPU KV cache size`) against the case's G1 in tokens.
"""
import argparse
import array
import ctypes
import gc
import heapq
import http.client
import itertools
import json
import math
import multiprocessing
import os
import random
import re
import signal
import sys
import threading
import time
import urllib.parse
import urllib.request

import heldout
from aeiou.catalog import bound_rank

BL = heldout.BL
LO = 1000                                           # the lowest token id drawn: past every special token


def frag(salt, key, vocab):
    """A block's 64 tokens as JSON text, drawn from (`salt`, `key`): the same in every process."""
    r = random.Random('%s:%d' % (salt, key))
    return ','.join(str(r.randrange(LO, vocab)) for _ in range(BL))


def prompt_json(frags, tokens):
    """The prompt's token ids as a JSON list, `frags` its blocks' fragments, cut to `tokens` tokens."""
    whole = len(frags) * BL
    if tokens >= whole or not frags:
        return '[' + ','.join(frags) + ']'
    full, part = divmod(tokens, BL)
    head = frags[:full]
    if part:
        head = head + [','.join(frags[full].split(',')[:part])]
    return '[' + ','.join(head) + ']'


COUNT = re.compile(rb'"completion_tokens":\s*(\d+)')
NO_CHOICE = re.compile(rb'"choices":\s*\[\s*\]')


def told(line):
    """What a stream's line without a choice says went wrong: vLLM answers 200, and then an event `{"error": {...}}`."""
    e = json.loads(line[6:]).get('error')
    return None if e is None else 'the engine: %s' % (e.get('message') if isinstance(e, dict) else e)


TIMED_OUT = 'TimeoutError: '                        # how `stream`'s error begins when the engine is silent for `timeout`


def stream(url, model, prompt, max_tokens, timeout=3600.0, began=None, points=None):
    """One streamed completion: (seconds to the first token, seconds to the end, usage, error), timed from the send;
    `began` is called with the first as it comes. `points`, a list, is given (`time.monotonic()`, the tokens so far)
    for each event that brings any, as the server counts them, else one an event. A reply the engine ends with an error,
    or that stops before its `[DONE]`, has an error, its first token's time kept."""
    u = urllib.parse.urlsplit(url)
    body = '{"model":%s,"prompt":%s,"max_tokens":%d,"ignore_eos":true,"temperature":0,"stream":true,' \
           '"stream_options":{"include_usage":true%s}}' % (json.dumps(model), prompt, max(1, max_tokens),
                                                             '' if points is None else ',"continuous_usage_stats":true')
    t0 = time.monotonic()
    first, usage, err, done = None, None, None, False
    try:
        c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
        c.request('POST', '/v1/completions', body.encode(), {'Content-Type': 'application/json'})
        r = c.getresponse()
        if r.status != 200:
            return None, time.monotonic() - t0, None, 'HTTP %d: %s' % (r.status, r.read(400).decode(errors='replace'))
        for line in r:
            if not line.startswith(b'data: '):
                continue
            if b'"error"' in line and b'"choices"' not in line:
                err = told(line)
                if err:
                    break
            if points is not None and b'[DONE]' not in line:
                m, last = COUNT.search(line), points[-1][1] if points else 0
                n = int(m.group(1)) if m else last + 1
                if n > last:
                    points.append((time.monotonic(), n))
                if first is not None and not NO_CHOICE.search(line):
                    continue
            if first is not None and b'"completion_tokens"' not in line and b'[DONE]' not in line:
                continue                                # a later token: neither the first nor the usage, so not parsed
            data = line[6:].strip()
            if data == b'[DONE]':
                done = True
                break
            j = json.loads(data)
            if first is None and j.get('choices'):
                first = time.monotonic() - t0
                if began:
                    began(first)
            if j.get('usage'):
                usage = j['usage']
        c.close()
    except (OSError, http.client.HTTPException, ValueError) as e:
        return first, time.monotonic() - t0, usage, '%s: %s' % (type(e).__name__, e)
    if not err and first is None:
        err = 'no token streamed'
    elif not err and not done:                      # http.client ends a body cut short as it ends a whole one
        err = 'the reply was cut short, the connection closed before its end'
    return first, time.monotonic() - t0, usage, err


def stats(values, sla=None, alpha=None, missing=0):
    """Count, p50, p90, p99, and the p99's 95 % upper bound of `values` (seconds), nearest rank, and against the SLA;
    `missing` the judged requests that have no time (None: not known), with any of which nothing is met for certain."""
    v = sorted(values)
    out = dict(n=len(v))
    for p in (50, 90, 99):
        out['p%d_s' % p] = round(v[math.ceil(p / 100 * len(v)) - 1], 4) if v else None
    r = bound_rank(len(v), 0.99, 0.95) if v else None
    out['p99_c95_s'] = round(v[r - 1], 4) if r else None
    if sla is not None and out['p99_c95_s'] is not None:
        out['sla_s'], out['meets_sla'] = sla, out['p99_c95_s'] <= sla
        if alpha is not None:
            out['floor_s'], out['within_floor'] = alpha * sla, out['p99_c95_s'] <= alpha * sla
    if missing != 0:
        out['p99_is_a_lower_bound'] = True
        out.update({k: None for k in ('meets_sla', 'within_floor') if out.get(k)})
    return out


def overrides(sets, known=None):
    """`--set NAME=VALUE`s as numbers, each name one of `known` when given."""
    out = {}
    for x in sets:
        k, eq, v = x.partition('=')
        if not eq:
            raise SystemExit('b200_load.py: --set %s: give NAME=VALUE' % x)
        if known is not None and k not in known:
            raise SystemExit('b200_load.py: --set %s: no such parameter; there are %s' % (x, ', '.join(sorted(known))))
        try:
            out[k] = float(v) if '.' in v else int(v)
        except ValueError:
            raise SystemExit('b200_load.py: --set %s: its value is not a number' % x) from None
    return out


class Load:
    """One run's requests: the sessions drawn (`draw`), then on the run's clock each request sent when its waits are
    over, its successors released when it ends."""

    def __init__(self, a, P, D, corpus, out):
        self.a, self.P, self.D, self.corpus, self.out = a, P, D, corpus, out
        self.W, self.HWM = P['warmup_s'], P['warmup_s'] + P['measured_s']
        self.ARR = max(1, (P['sessions_copy'] * self.HWM + P['life_s'] // 2) // P['life_s'])
        n = len(D['trees']) if corpus is None else len(corpus.off)
        self.same = heldout.abstract_sessions(a.seed, self.ARR, self.HWM, n)
        self.mine = sorted(range(self.ARR), key=lambda s: self.same[s][0])     # this process's sessions, by arrival
        self.cv, self.heap, self.seq = threading.Condition(), [], itertools.count()
        self.rec, self.frags, self.shared, self.left = {}, {}, {}, {}
        self.inflight, self.t0 = {}, None           # in flight: [sent (None: not yet), seconds to the first token]
        self.over = False                           # the run has written what is in flight as unfinished
        self.counts = dict(sessions=0, issued=0, not_sent=0, errors=0, judged_without_ttft=0, late_max_s=0.0)
        self.wlock = threading.Lock()

    def now(self):
        return time.monotonic() - self.t0

    def write(self, row):
        with self.wlock:
            self.out.write(json.dumps(row) + '\n')
            self.out.flush()

    def draw(self):
        """This process's sessions, whole, before the clock starts: a draw holds the interpreter that times replies."""
        for s in self.mine:
            arrive, fl, sp, pre = heldout.point_session(self.D, self.a.seed, s, self.HWM, self.same, self.corpus)
            at = {b: -(1 << 40) - p for p, b in enumerate(sp)}
            at.update({b: -1 - p for p, b in enumerate(pre)})
            self.counts['sessions'] += 1
            self.frags[s], self.left[s] = {}, len(fl)
            for g, q in fl:
                self.rec[(s, q['id'])] = dict(s=s, id=q['id'], g=g, keys=array.array('q', [at.get(b, s << 32 | b) for b in q['hash_ids']]),
                                              tok=q['in'], out=q['out'], succ=[], need=len(q['after']), ready=arrive)
            for g, q in fl:
                for j, d in q['after']:
                    self.rec[(s, j)]['succ'].append(((s, q['id']), d))
                if not q['after']:
                    heapq.heappush(self.heap, (arrive, next(self.seq), (s, q['id'])))
        gc.collect()
        gc.freeze()                                 # no later collection walks what was drawn while tokens are timed

    def body(self, r):
        cache = self.frags[r['s']]
        fs = []
        for k in r['keys']:
            c = self.shared if k < 0 else cache
            f = c.get(k)
            if f is None:
                f = c[k] = frag(self.a.seed, k, self.a.vocab)
            fs.append(f)
        return prompt_json(fs, r['tok'])

    def row(self, key, issue, ttft, **more):
        r = self.rec[key]
        return dict(s=r['s'], id=r['id'], g=r['g'], issue=round(issue, 4), ttft=None if ttft is None else round(ttft, 4),
                    prompt=r['tok'], out=r['out'], judged=self.W <= issue < self.HWM, **more)

    def sent(self, row):
        """A request's one row, and its count when it is judged and has no time to first token."""
        self.write(row)
        self.counts['judged_without_ttft'] += row['judged'] and row['ttft'] is None

    def send(self, key, due):
        r = self.rec[key]
        prompt = self.body(r)
        with self.cv:
            if self.over:
                return
            issue = self.now()
            self.inflight[key][0] = issue
            self.counts['issued'] += 1
            self.counts['late_max_s'] = max(self.counts['late_max_s'], round(issue - due, 4))

        def began(ttft):
            self.inflight[key][1] = ttft
        first, took, usage, err = stream(self.a.url, self.a.model, prompt, r['out'], self.a.timeout, began=began)
        u = usage or {}
        row = self.row(key, issue, first, late=round(issue - due, 4), end=round(issue + took, 4), sent_prompt=u.get('prompt_tokens'),
                       cached=(u.get('prompt_tokens_details') or {}).get('cached_tokens'), got=u.get('completion_tokens'), err=err)
        with self.cv:
            if self.over:                           # written as unfinished already: a second row would count it twice
                return
            self.sent(row)
            del self.inflight[key]
            self.counts['errors'] += err is not None
            for j, d in r['succ']:
                q = self.rec[j]
                q['need'] -= 1
                q['ready'] = max(q['ready'], self.now() + d)
                if not q['need']:
                    heapq.heappush(self.heap, (q['ready'], next(self.seq), j))
            self.left[r['s']] -= 1
            if not self.left[r['s']]:
                self.frags.pop(r['s'], None)
            r['keys'] = None
            self.cv.notify_all()

    def run(self, t0):
        self.t0 = t0
        stop = self.HWM + self.a.drain_s
        with self.cv:
            while True:
                if not self.heap and not self.inflight:
                    break
                if self.now() >= stop:
                    break
                if self.heap and self.heap[0][0] >= self.HWM:           # the earliest is past the window: none is ever sent
                    self.counts['not_sent'] += len(self.heap)
                    self.heap.clear()
                    continue
                if self.heap and self.heap[0][0] <= self.now():
                    due, _, key = heapq.heappop(self.heap)
                    self.inflight[key] = [None, None]
                    threading.Thread(target=self.send, args=(key, due), daemon=True).start()
                    continue
                wait = 1.0 if not self.heap else min(1.0, self.heap[0][0] - self.now())
                self.cv.wait(max(0.001, wait))
            self.over = True
            sent = {k: v for k, v in self.inflight.items() if v[0] is not None}
            for key, (issue, ttft) in sent.items():
                self.sent(self.row(key, issue, ttft, end=None, unfinished=True, err=None))
            self.counts.update(unfinished=len(sent))
            self.counts['not_sent'] += len(self.inflight) - len(sent)
        return self.counts


def child(work, i, pipe, parent, ready):
    """Process `i`: what `work(i)` returns sent to its parent; ended with it."""
    ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)     # PR_SET_PDEATHSIG
    if os.getppid() != parent:
        os._exit(1)
    if ready:
        ready(i)
        pipe.send(None)
        pipe.send(work(i, pipe.recv()))
    else:
        pipe.send(work(i))


def in_processes(procs, work, ready=None, begun=None):
    """What `work(i)` returns in each of `procs` forked processes, None for one that ended without it. With `ready`,
    each calls `ready(i)` first, and `work(i, x)` once all have, x what `begun()` returns, called here then (it may
    start threads, which a fork must not copy); one that ends before that ends the program."""
    ctx, parts, got = multiprocessing.get_context('fork'), [], []
    for i in range(procs):
        end, theirs = ctx.Pipe()
        p = ctx.Process(target=child, args=(work, i, theirs, os.getpid(), ready))
        p.start()
        theirs.close()
        parts.append((p, end))
    if ready:
        for p, end in parts:
            try:
                end.recv()
            except EOFError:
                for q, _ in parts:
                    q.kill()
                raise SystemExit('b200_load.py: a process of the load ended as it drew its sessions (out of memory?): nothing sent') from None
        x = begun()
        for p, end in parts:
            end.send(x)
    for p, end in parts:
        try:
            got.append(end.recv())
        except EOFError:
            got.append(None)
        p.join()
    return got


def run_parts(load, procs, begun):
    """The run in `procs` processes, every `procs`-th session by arrival in each, on the clock `begun()` starts and
    returns once all are drawn: their counts summed; a process that ended without its counts is an error."""
    def draw(i):
        load.mine = load.mine[i::procs]
        load.draw()
    counts, whole = dict(load.counts, unfinished=0), True
    for got in in_processes(procs, lambda i, t0: load.run(t0), draw, begun):
        if got is None:
            counts['errors'] += 1
            whole = False
            print('b200_load.py: a process of the load ended before its sessions did', file=sys.stderr)
            continue
        for k, n in got.items():
            counts[k] = max(counts[k], n) if k == 'late_max_s' else counts[k] + n
    if not whole:
        counts['judged_without_ttft'] = None        # what it had in flight has no row
    return counts


def sample_metrics(urls, every, path, stop, t0, got=None):
    """Every `every` seconds, and once more at the end, each URL's text, its comment lines dropped, under a line naming
    the time (from `t0`, the run's clock) and the URL; one that gave none, a line `# error` and why. `got`, a dict, is
    given each URL's samples and the last reason for none."""
    got = {} if got is None else got
    got.update({u: [0, None] for u in urls})
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))     # the node's own servers, whatever http_proxy says
    with open(path, 'w') as f:
        over = False
        while not over:
            over = stop.wait(every)
            for u in urls:
                try:
                    with direct.open(u, timeout=10) as r:
                        lines = [x for x in r.read().decode(errors='replace').splitlines() if x and not x.startswith('#')]
                    err = None if lines else 'no metric in its answer'
                except (OSError, http.client.HTTPException) as e:
                    lines, err = [], '%s: %s' % (type(e).__name__, e)
                f.write('# t=%.1f %s\n' % (time.monotonic() - t0, u))
                f.writelines(line + '\n' for line in (lines or ['# error ' + err.replace('\n', ' ')]))
                got[u] = [got[u][0] + (err is None), err or got[u][1]]
            f.flush()


FEW = 1000                                          # one failed request in so many leaves a run standing


def run_status(counts, unseen):
    """How `run` ends: 0; 3 where requests failed, no more than one in FEW, and the run stands (vLLM fails a request whose
    chunk is evicted between its lookup and its load, on a sound engine); else 1. A judged request with no first token, a
    lost process of the load, or a server that never gave its metrics (`unseen`) is never let by. A reply the run's end
    cut short past its first token is no failure."""
    if counts['judged_without_ttft'] != 0 or unseen:
        return 1
    return 0 if not counts['errors'] else 3 if counts['errors'] * FEW <= counts['issued'] else 1


def run(a, parser, argv=None):
    P = heldout.case_params(a.params)
    P.update(overrides(a.set, P))
    if P['history_s']:
        raise SystemExit('b200_load.py: the case starts at a history of %s s; a real engine starts empty, give --set history_s=0' % P['history_s'])
    if not a.trace and not os.path.isfile(a.fit):
        raise SystemExit('b200_load.py: --fit %s: no such file' % a.fit)
    if a.main_prefix is not None and not a.trace:
        parser.error("--main-prefix is of a --trace's sessions; a fit holds its own")
    try:
        if a.trace and a.main_prefix is None:
            a.main_prefix = heldout.agentx.unstated(parser, heldout.sessions_of(a.trace) if os.path.isfile(a.trace) or not a.check else None, argv)
        D = None if a.trace else heldout.load_fit(a.fit)
        if a.check:                                 # a trace may not be there yet
            if a.trace and os.path.isfile(a.trace):
                heldout.of_blocks(heldout.prompt_trace.read(a.trace)[0], a.trace)
            return 0
        corpus = heldout.Corpus(a.trace, a.main_prefix) if a.trace else None
    except ValueError as e:
        raise SystemExit('b200_load.py: %s' % e) from None
    if corpus:
        print('b200_load.py: ' + corpus.said, file=sys.stderr)
    with open(a.out, 'w') as out:
        load = Load(a, P, D, corpus, out)
        stop, sampled, sampler = threading.Event(), {}, []

        def begun():
            t0 = time.monotonic()
            load.write(dict(b200_load=1, what='run', seed=a.seed, sessions=load.ARR, window_s=[load.W, load.HWM],
                            source='trace' if a.trace else 'fit', url=a.url, model=a.model, params=P,
                            started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
            if a.metrics_every:
                urls = [a.url.rstrip('/') + '/metrics'] + list(a.metrics_url)
                sampler.append(threading.Thread(target=sample_metrics, args=(urls, a.metrics_every, a.out + '.metrics', stop, t0, sampled), daemon=True))
                sampler[0].start()
            return t0
        procs = min(max(1, a.procs), load.ARR, os.cpu_count() or 1)
        if procs == 1:
            load.draw()
            counts = load.run(begun())
        else:
            counts = run_parts(load, procs, begun)
        stop.set()
        for t in sampler:
            t.join(60)
    rows = [json.loads(line) for line in open(a.out)][1:]
    lost = counts['judged_without_ttft']
    summ = dict(summary=counts, ttft=stats([r['ttft'] for r in rows if r['judged'] and r['ttft'] is not None], a.sla, a.alpha, lost))
    if a.metrics_every:
        summ['metrics'] = {u: n for u, (n, _) in sampled.items()}
    with open(a.out, 'a') as out:
        out.write(json.dumps(summ) + '\n')
    print(json.dumps(summ))
    unseen = [(u, why) for u, (n, why) in sampled.items() if not n]
    for u, why in unseen:
        print('b200_load.py: no sample of the metrics at %s: %s' % (u, why), file=sys.stderr)
    rc = run_status(counts, unseen)
    if rc == 3:
        print('b200_load.py: %d of %d requests failed, no more than one in %d, and every judged one has its first token: the run stands'
              % (counts['errors'], counts['issued'], FEW), file=sys.stderr)
    return rc


def rows_of(path):
    """A run's lines; the last left out when the run was cut short as it wrote it."""
    lines = open(path).read().splitlines()
    out = [json.loads(x) for x in lines[:-1]]
    try:
        return out + [json.loads(x) for x in lines[-1:]]
    except ValueError:
        return out


def summary(a):
    pooled, per, missing = [], [], 0
    for path in a.rows:
        rows = rows_of(path)
        t = [r['ttft'] for r in rows if r.get('judged') and r.get('ttft') is not None]
        ended = next((r['summary'] for r in rows if 'summary' in r), {})
        lost = ended.get('judged_without_ttft')             # None: the run was cut short, how many is not known
        missing = None if lost is None or missing is None else missing + lost
        if lost != 0:
            print('b200_load.py: %s: %s have no time to first token and are in no percentile: its p99 is a lower bound'
                  % (path, 'cut short, so judged requests' if lost is None else '%d judged requests' % lost), file=sys.stderr)
        pooled += t
        head = rows[0] if rows and 'b200_load' in rows[0] else {}
        per.append(dict(file=path, seed=head.get('seed'), errors=sum(1 for r in rows if r.get('err')), unfinished=ended.get('unfinished'),
                        judged_without_ttft=lost, late_max_s=ended.get('late_max_s'), ttft=stats(t, a.sla, a.alpha, lost)))
    out = dict(files=per, pooled=dict(stats(pooled, a.sla, a.alpha, missing), judged_without_ttft=missing))
    print(json.dumps(out, indent=1))
    return 0


def solve3(m, v):
    """The 3 × 3 system m·x = v by Gaussian elimination with partial pivoting; None when singular."""
    m = [row[:] + [b] for row, b in zip(m, v)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-300:
            return None
        m[c], m[p] = m[p], m[c]
        for r in range(3):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][3] / m[i][i] for i in range(3)]


def fit_prefill(points):
    """a, b, c of t = a + b·n + c·n·(k + n/2) over (n, k, t) points, least squares; None with fewer than three."""
    if len(points) < 3:
        return None
    xs = [(1.0, n, n * (k + n / 2)) for n, k, _ in points]
    m = [[sum(x[i] * x[j] for x in xs) for j in range(3)] for i in range(3)]
    v = [sum(x[i] * t for x, (_, _, t) in zip(xs, points)) for i in range(3)]
    return solve3(m, v)


def ints(text):
    return [int(x) for x in text.split(',') if x]


STEPS = 32                                          # the tokens a request must bring while the whole batch streams


def full_batch(streams, asked):
    """A batch's decode from its requests' (`stream`'s points, error), `asked` tokens each: the time a token while all
    of them streamed, or None and why not (`longer` true when longer replies may do it)."""
    n, good = len(streams), [p for p, err in streams if err is None and p]
    ev, now, peak = sorted([(p[0][0], 1) for p in good] + [(p[-1][0], -1) for p in good]), 0, 0
    for _, d in ev:
        now += d
        peak = max(peak, now)
    out = dict(requests=n, ok=len(good), reply_tokens=asked, open_at_once=peak, full_s=None, median_ns=None)
    if len(good) < n:
        err = next((e for _, e in streams if e), 'no token streamed')
        return dict(out, why='%d of %d requests failed: %s' % (n - len(good), n, err)), False
    a, z, each = max(p[0][0] for p in good), min(p[-1][0] for p in good), []
    for p in good:
        q = [x for x in p if a <= x[0] <= z]
        if len(q) < 2 or q[-1][1] - q[0][1] < STEPS:
            short = min(p[-1][1] for p in good)
            why = 'the replies ended at %d tokens of the %d asked for' % (short, asked) if short < asked else \
                'the whole batch streamed together for fewer than %d tokens: %d of %d at once at most' % (STEPS, peak, n)
            return dict(out, why=why), short >= asked
        each.append((q[-1][0] - q[0][0]) / (q[-1][1] - q[0][1]))
    return dict(out, full_s=round(z - a, 3), median_ns=round(sorted(each)[n // 2] * 1e9)), False


def decode_of(a, b, body):
    """The decode of `b` requests at once, each `body()`'s prompt, their replies made longer until all stream together."""
    procs = min(max(1, a.procs), b, os.cpu_count() or 1)
    for tokens in (256 + b, 2 * (256 + b), 4 * (256 + b)):
        bodies = [body() for _ in range(b)]

        def part(i):
            got = []

            def one(prompt):
                points = []
                err = stream(a.url, a.model, prompt, tokens, a.timeout, points=points)[3]
                got.append((points, err))
            ts = [threading.Thread(target=one, args=(x,)) for x in bodies[i::procs]]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            return got
        streams = []
        for i, got in enumerate(in_processes(procs, part)):
            streams += got if got is not None else [([], 'its process of the load ended')] * len(bodies[i::procs])
        out, longer = full_batch(streams, tokens)
        if not longer:
            break
    if out['median_ns'] is None:
        print('b200_load.py: no decode at batch %d: %s' % (b, out['why']), file=sys.stderr)
    return out


class Hung(Exception):
    """A request the engine left unanswered for --timeout seconds."""


def compute(a):
    P = heldout.case_params(a.params) if a.params else None
    if a.check:
        return 0
    salt = 'compute.%d' % time.time_ns()
    serial = itertools.count()

    def prompt(n, base=None):
        """`n` new tokens' prompt, after the blocks of `base` when given: (its fragments, the prompt's JSON)."""
        fs = list(base or [])
        fs += [frag(salt, next(serial), a.vocab) for _ in range(-(-n // BL))]
        return fs, prompt_json(fs, len(base or []) * BL + n)

    def one(body):
        got = stream(a.url, a.model, body, 1, a.timeout)
        heard(got[3], 'a prefill')
        return got

    def heard(err, what):
        if err and TIMED_OUT in err:                # the next would wait as long: the engine hangs
            raise Hung('%s had no answer in %g s' % (what, a.timeout))
    pts, rows, decode, stopped, failed = [], [], {}, None, []
    try:
        sweep(a, prompt, one, heard, pts, rows, decode)
    except Hung as e:
        stopped = str(e)
        print('b200_load.py: compute stopped: %s' % stopped, file=sys.stderr)
    tried = {}
    for r in rows:
        what = 'the decode of a batch of %d' % r['batch'] if r['what'] == 'decode' else 'the prefill of %d tokens after %d held' % (r['new'], r['held'])
        tried.setdefault(what, []).append(r['err'])
    for what, errs in tried.items():
        bad = [e for e in errs if e]
        if bad:
            print('b200_load.py: %s: %d of %d failed: %s' % (what, len(bad), len(errs), bad[0]), file=sys.stderr)
        if len(bad) == len(errs):
            failed.append(what)
    short = [r for r in rows if r.get('cached') is not None and r['cached'] < 0.9 * r['held']]
    if short:
        print('b200_load.py: the engine held less of the context than was sent before it in %d prefills (%d of %d tokens in one): '
              'fitted as it says, but a cost after held tokens is then hardly measured' % (len(short), short[0]['cached'], short[0]['held']), file=sys.stderr)
    f = fit_prefill(pts)
    out = dict(b200_load=1, what='compute', url=a.url, model=a.model, stopped=stopped, failed=failed, points=rows, decode=decode,
               fit=dict(prefill_a_ns=round(f[0] * 1e9), prefill_b_ns=round(f[1] * 1e9, 3), prefill_c_fs=round(f[2] * 1e15, 3)) if f else None)
    if P:
        out['case'] = {k: P[k] for k in ('prefill_a_ns', 'prefill_b_ns', 'prefill_c_fs', 'decode_ns')}
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(dict(fit=out['fit'], decode=decode, case=out.get('case'))))
    return 0 if f and not stopped and not failed else 1


def sweep(a, prompt, one, heard, pts, rows, decode):
    """`compute`'s requests, one after another, then its batches: into `pts`, `rows`, and `decode`."""
    for n in a.lengths:
        for _ in range(a.repeats):
            first, _, usage, err = one(prompt(n)[1])
            rows.append(dict(what='prefill', new=n, held=0, ttft=first, err=err))
            if err is None:
                pts.append((n, 0, first))
    for k in a.contexts:
        for n in a.news:
            for _ in range(a.repeats):
                base, body = prompt(k)
                one(body)                                                    # the context, held in G1 after
                k_held = len(base) * BL
                first, _, usage, err = one(prompt(n, base)[1])
                rows.append(dict(what='prefill', new=n, held=k_held, ttft=first, err=err,
                                 cached=((usage or {}).get('prompt_tokens_details') or {}).get('cached_tokens')))
                if err is None:                     # held is what the engine says it found, where it says
                    c = rows[-1]['cached']
                    c = k_held if c is None else c
                    pts.append((k_held + n - c, c, first))
    for b in a.batches:
        decode[str(b)] = decode_of(a, b, lambda: prompt(1024)[1])
        d = decode[str(b)]                          # no median for want of a whole batch is a result, with its reason; failed requests are none
        rows.append(dict(what='decode', batch=b, ok=d['ok'], err=d['why'] if d['ok'] < d['requests'] else None))
        heard(decode[str(b)].get('why'), 'a decode batch of %d' % b)


G1_RE = re.compile(r'GPU KV cache size:\s*([\d,]+)\s*tokens')


def g1(a):
    P = heldout.case_params(a.params)
    found = G1_RE.findall(open(a.log, errors='replace').read())
    tokens = int(found[-1].replace(',', '')) if found else None
    tb = P['g1_token_bytes']
    case_tokens = (P['g1_bytes'] - P['g1_window_bytes']) // tb if tb else None
    out = dict(b200_load=1, what='g1', vllm_tokens=tokens, case_tokens=case_tokens,
               ratio=round(tokens / case_tokens, 4) if tokens and case_tokens else None)
    print(json.dumps(out))
    return 0 if tokens else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='what', required=True)
    r = sub.add_parser('run', help="the case's sessions sent to the engine")
    c = sub.add_parser('compute', help="the engine's prefill and decode measured")
    for p in (r, c):
        p.add_argument('--url', default='http://127.0.0.1:8000')
        p.add_argument('--model', default='RedHatAI/Llama-4-Scout-17B-16E-Instruct-FP8-dynamic')
        p.add_argument('--vocab', type=int, default=200000, help='token ids drawn below this')
        p.add_argument('--timeout', type=float, default=3600.0 if p is r else 600.0, help="seconds without a byte before a request is failed (`compute` stops there)")
        p.add_argument('--check', action='store_true', help='read the arguments, send nothing, write nothing')
        p.add_argument('-o', '--out', required=True)
    r.add_argument('--params', nargs='+', required=True, help="the case's parameter files")
    r.add_argument('--seed', type=int, required=True)
    src = r.add_mutually_exclusive_group()
    src.add_argument('--fit', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trees.fit.json'),
                     help="the generator's fit (default the kit's trees.fit.json)")
    src.add_argument('--trace', help="the corpus's common prompt trace: its own sessions in place of the generator's")
    r.add_argument('--main-prefix', type=heldout.agentx.count_of_blocks, metavar='BLOCKS',
                   help="required with --trace: the blocks of 64 tokens every session's first prompt shares, its system prompt and tool definitions, "
                        "0 for none (511 for the AgentX corpus); without it the command stops and lists the likeliest")
    r.add_argument('--set', action='append', default=[], metavar='NAME=VALUE', help="a load point's value in place of the case's")
    r.add_argument('--metrics-every', type=float, default=10.0, help='seconds between samples of /metrics (0: none)')
    r.add_argument('--metrics-url', action='append', default=[], help="another server's metrics to sample")
    r.add_argument('--drain-s', type=float, default=900.0, help='seconds past W + M to wait for the requests sent')
    r.add_argument('--procs', type=int, default=8, help='processes the sessions are shared among')
    c.add_argument('--lengths', type=ints, default='1024,4096,16384,65536,131072,262144,524288')
    c.add_argument('--contexts', type=ints, default='65536,262144')
    c.add_argument('--news', type=ints, default='1024,16384')
    c.add_argument('--batches', type=ints, default='1,64,256,1024')
    c.add_argument('--repeats', type=int, default=3)
    c.add_argument('--procs', type=int, default=16, help="processes a batch's requests are shared among")
    c.add_argument('--params', nargs='*', default=[], help="the case's parameter files, its constants shown beside")
    s = sub.add_parser('summary', help='the judged time to first token of runs')
    s.add_argument('rows', nargs='+')
    for p in (r, s):
        p.add_argument('--sla', type=float, default=4.0, help="the SLA's threshold in seconds")
        p.add_argument('--alpha', type=float, default=0.5, help="the floor's share of it")
    g = sub.add_parser('g1', help="vLLM's KV cache against the case's G1")
    g.add_argument('log')
    g.add_argument('--params', nargs='+', required=True)
    a = ap.parse_args(argv)
    return run(a, r, argv) if a.what == 'run' else dict(compute=compute, summary=summary, g1=g1)[a.what](a)


if __name__ == '__main__':
    sys.exit(main())
