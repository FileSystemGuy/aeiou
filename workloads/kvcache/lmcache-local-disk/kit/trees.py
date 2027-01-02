"""A corpus's sessions as trees, for a generator that takes one whole (brief item 74; DESIGN_REVIEW.md §3.100,
"Item 74: a session drawn as a tree of the corpus"):

  python3 read_agentx.py traces.jsonl -o trace.jsonl
  python3 trees.py fit trace.jsonl -o trees.fit.json --main-prefix BLOCKS [--half even|odd] [--jobs N]

It reads the common prompt trace (`prompt_trace.py`) and knows no source's format. A session is a tree of nodes of
three classes over one structure: the **main** session, its **sub**-agents, and the **helpers** of either, requests
that share no block with their agent's context, which goes on after them (`split`). The fit keeps of each tree what is
its own, and never an event:

  main, subs[]     `requests`; `first`, the first prompt's blocks, and `kept`, those of its kind's shared prefix;
                   `units`, its irregular steps in their order, a unit the steps a return ends; `growth`, the mean new
                   blocks of a plain step (a main agent's with its bands' mean over its requests divided out); `wait` and `reply`, [mean, deviation, least, greatest] of their logs less the
                   opening's (a main agent's `wait` its tool waits'); `helpers`, how many groups of them
  main             `second`, its second request's unit, where a framework's side call gives way to the conversation;
                   `wait0` and `reply0`, its first wait and reply, apart from the rest; `turns`, the positions (of the
                   request each comes before, from 1) of its human waits, those from HUMAN_S on, and `human`, their
                   [mean, deviation, least, greatest] as `wait` (2026-12-21: a main agent's waits in two modes)
  subs[]           `context`, the first prompt's blocks of the main agent's prompts before it; `at`, the main request it
                   follows, `delay` seconds after its end; `join`, the main request that waits for it, or null; `open`,
                   the blocks past what it keeps its first prompt shares with the sub-agent's before it (2026-12-28)
  shared           the sub-agents' shared prefix, in blocks

and of all of them `main_prefix`, the blocks every session's first prompt shares, its system prompt and tool definitions: `--main-prefix`,
511 for the AgentX corpus, 0 for none; without it the fit stops and lists the likeliest (`agentx.unstated`); `longest`, the longest prompt, in blocks; ~~`growth_tenths`, the main agent's plain steps
by the tenth of its requests they fall in, over all of theirs;~~ `growth_edges` and `growth_bands`, a main agent's plain
steps' growth by their request's index (each band's first, from 0) against their node's (2026-12-28); `helpers`, the groups one request sets off, drawn whole, at most 300 a class;
`shapes`, a class's standardized waits and replies and its growth over its mean, 101 equal shares each or every value of
fewer, and a main agent's human waits apart (`human`), as many as its `wait`; and `opening`, the mean log by position (`pos_edges`) against the node's own, of
each mode.

A step is `[kind, lag, share, new]`: `e` goes on from the prompt `lag` requests back, whole; `a` cuts it to `share` of
its blocks; `s` starts over from `share` blocks, a count, of the shared prefix. `e` at lag 1 is a plain step, its
growth drawn from `growth` and the shape, a main agent's times its request's band; a run of them in a unit is written as its length, and those
outside the units are what is left of `requests`.

`generate` is the reference generator the KV abstracts are held to: one tree, drawn uniformly, whole, its events drawn.
"""
import argparse
import bisect
import collections
import itertools
import json
import math
import multiprocessing
import os
import random
import statistics

import agentx
import prompt_trace

PER = 4                                          # blocks a chunk, the shared prefix's grain (`agentx.shared_prefix`)
HELPER = 1000000                                 # a helper's group ids begin here; a sub-agent's are below
LONGEST = 10                                     # a helper's most requests
POS = (1, 2, 3, 6, 11, 21, 41, 81)               # the opening's positions, each band's first request
GROWTH = (0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000)   # a main agent's growth's bands: each one's first request index, from 0
ENOUGH = 6                                       # the fewest values a node's own spread is taken from
HUMAN_S = 10 ** 1.5                              # `gaps.py`'s boundary: a main agent's wait from here on is a human's
SHARES, POOL = 101, 300
CLASSES = ("main", "sub", "helper")
PLAIN = ("e", 1)


def chained(h):
    """Each leading run of blocks as one number."""
    out, x = [], None
    for b in h:
        x = hash((x, b))
        out.append(x)
    return out


def held(ch, *sets):
    """How many leading runs of `ch` the sets hold, all before the first none does."""
    n = 0
    while n < len(ch) and any(ch[n] in z for z in sets):
        n += 1
    return n


def band(k):
    return bisect.bisect_right(POS, k) - 1


def growth_band(i, edges=GROWTH):
    """The band of a main agent's request index `i` (from 0) its growth is fitted and drawn by."""
    return bisect.bisect_right(edges, i) - 1


def log_wait(x):
    return math.log(max(0.05, x))


def lanes(fl, sp, pre):
    """A corpus session (`agentx.flatten`'s, in time order) in the KV abstract's terms, for `point`
    (brief item 74, step 3, 2026-12-07): each request's `id` (its place), `kept`, and `after`, as
    `generate` gives them. The corpus records each request's agent but not what it waited for, so the
    waits are inferred as `agentx.py sessions` infers batches: a request waits on its agent's previous
    one, the gap between them its delay; a sub-agent's first on the main agent's request last started
    before it; the main agent's first request after a synchronous batch (sub-agents whose spans overlap,
    no main request inside it) also on each member's last. A delay is the time from that request's end
    (`t` + `api_time`) to this one's start, 0 when they overlap. `kept` is the longest prefix its own
    agent sent before; a sub-agent's first, of the main agent's prompts but its first or the
    sub-agents' shared prefix `sp`; the main agent's, of its own and its shared prefix `pre` (a short
    first prompt is a side call sharing nothing, the second starts with `pre`). Returns how many delays
    were clamped at 0."""
    end = [q['t'] + q.get('api_time', 0.0) for _, q in fl]
    clamped = [0]

    def wait(j, t):
        d = t - end[j]
        clamped[0] += d < 0
        return (j, max(0.0, d))
    grp = collections.defaultdict(list)
    for n, (g, q) in enumerate(fl):
        grp[g].append(n)
    joins = collections.defaultdict(list)          # a main request's id: the members' last requests it waits on
    main = grp.get(-1, [])
    S = sorted((fl[v[0]][1]['t'], max(end[i] for i in v), g) for g, v in grp.items() if g >= 0)
    i = 0
    while i < len(S):
        j, e = i, S[i][1]
        while j + 1 < len(S) and S[j + 1][0] < e:
            j += 1
            e = max(e, S[j][1])
        if not any(S[i][0] + 1 < fl[m][1]['t'] < e for m in main):
            nxt = next((m for m in main if fl[m][1]['t'] >= e), None)
            if nxt is not None:
                joins[nxt] += [grp[g][-1] for _, _, g in S[i:j + 1]]
        i = j + 1
    own = collections.defaultdict(set)              # a group's prompts sent, by their chained prefixes
    pub, shared = set(), (set(chained(pre)), set(chained(sp)))
    last, mains = {}, []
    for n, (g, q) in enumerate(fl):
        h, t = q['hash_ids'], q['t']
        ch = chained(h)
        if g not in last:
            q['kept'] = held(ch, shared[0]) if g < 0 else held(ch, shared[1], pub)
            q['after'] = [] if g < 0 else [wait(mains[-1], t)] if mains else []
        else:
            q['kept'] = held(ch, own[g], shared[0]) if g < 0 else held(ch, own[g])
            q['after'] = [wait(last[g], t)] + [wait(m, t) for m in joins.get(n, ())]
        q['id'] = n
        q.setdefault('kind', '')
        own[g].update(ch)
        if g < 0:
            if g in last:
                pub.update(ch)
            mains.append(n)
        last[g] = n
    return clamped[0]


def split(fl, shared):
    """A session's helpers made groups of their own: `fl` with their requests relabelled, and each helper's agent. An
    agent's prompt that has no leading block in common with any before it, its shared prefixes (`shared`) among them,
    opens a thread; one that extends or cuts a thread is of it. A thread is a helper when it is not the first, has at
    most `LONGEST` requests, and an older one goes on after it began."""
    by = collections.defaultdict(list)
    for n, (g, _) in enumerate(fl):
        by[g].append(n)
    base = {x for s in shared for x in chained(s)[:1]}
    new, parent, ids = [g for g, _ in fl], {}, itertools.count(HELPER)
    for g, v in by.items():
        seen, of, threads = {}, [], []
        for i, n in enumerate(v):
            ch = chained(fl[n][1]["hash_ids"])
            b = held(ch, seen)
            t = seen[ch[b - 1]] if b else 0 if i and ch[:1] and ch[0] in base else len(threads)
            if t == len(threads):
                threads.append([])
            threads[t].append(i)
            of.append(t)
            seen.update(dict.fromkeys(ch, t))
        for t, own in enumerate(threads):
            if t and len(own) <= LONGEST and any(o < t for o in of[own[0] + 1:]):
                h = next(ids)
                parent[h] = g
                for i in own:
                    new[v[i]] = h
    return [(g, q) for g, (_, q) in zip(new, fl)], parent


def tree_lanes(fl, sp, pre):
    """`lanes` with the helpers in lanes of their own. A helper's first request waits on its agent's last one started
    before it; the agent's next waits on the helper too, unless it started within a second of it or before its end.
    Returns the relabelled requests, in `fl`'s order, and each helper's agent."""
    fl, parent = split(fl, [pre, sp])
    core = [x for x in fl if x[0] < HELPER]
    lanes(core, sp, pre)
    place = {id(q): n for n, (_, q) in enumerate(fl)}
    ids = [place[id(q)] for _, q in core]
    for _, q in core:
        q["after"] = [(ids[j], d) for j, d in q["after"]]
    end = [q["t"] + q["api_time"] for _, q in fl]
    by = collections.defaultdict(list)
    for n, (g, _) in enumerate(fl):
        by[g].append(n)
    for h, g in parent.items():
        v, own = by[h], set()
        began = fl[v[0]][1]["t"]
        before = [n for n in by[g] if n < v[0]][-1]
        after = next((n for n in by[g] if n > v[0]), None)
        for i, n in enumerate(v):
            q, j = fl[n][1], v[i - 1] if i else before
            ch = chained(q["hash_ids"])
            q.update(kept=held(ch, own), kind="", after=[(j, max(0.0, q["t"] - end[j]))])
            own.update(ch)
        if after is not None and after > v[-1]:
            q = fl[after][1]
            if q["t"] - began >= 1 and end[v[-1]] <= q["t"] + 1:
                q["after"].append((v[-1], max(0.0, q["t"] - end[v[-1]])))
    for n, (_, q) in enumerate(fl):
        q["id"] = n
    return fl, parent


def steps(prompts, shared):
    """An agent's prompts after its first as units of steps (the module doc), in order."""
    seen, out, returns = {}, [], {}
    for i, p in enumerate(prompts):
        ch = chained(p)
        if i:
            b = held(ch, seen)
            j = seen[ch[b - 1]] if b else i - 1
            c, n = agentx.common(shared, p), len(prompts[j])
            if c > b:
                out.append(["s", 1, c, len(p) - c])
            else:
                out.append(["e", i - j, 0, len(p) - n] if b >= n - 1 else ["a", i - j, round(b / n, 3), len(p) - b])
                if j < i - 1:
                    returns[max(1, j + 1)] = i           # the steps from j + 1 stay with the one that goes back past them
        seen.update(dict.fromkeys(ch, i))
    units, i = [], 1
    while i < len(prompts):
        k = last = i
        while k <= last:
            last = max(last, returns.get(k, 0))
            k += 1
        units.append(out[i - 1:last])
        i = last + 1
    return units


def rows_of(requests):
    """A session of the common trace as the kit's (group, request) pairs: the main session's group −1, its sub-agents
    from 0. Refuses, by name, a session the fit cannot read."""
    name = requests[0]["session"]
    for q in requests:
        for k in ("service_s", "out_tokens", "blocks"):
            if q[k] is None:
                raise ValueError("session %s: a request without %s" % (name, k))
        if q["parent"]:
            raise ValueError("session %s: node %d is a sub-agent's sub-agent, which the trees do not hold" % (name, q["node"]))
    return [(q["node"] - 1, {"t": q["start_s"], "api_time": q["service_s"], "in": q["in_tokens"], "out": q["out_tokens"],
                             "model": q["model"], "hash_ids": q["blocks"]}) for q in requests]


def tree(requests, main_prefix):
    """One session's tree, its waits and replies still its own values."""
    fl = rows_of(requests)
    sp, pre = agentx.shared_prefix(fl, PER), agentx.main_prefix(fl, main_prefix)
    fl, parent = tree_lanes(fl, sp, pre)
    by = collections.defaultdict(list)
    for n, (g, _) in enumerate(fl):
        by[g].append(n)
    end = [q["t"] + q["api_time"] for _, q in fl]
    q_ = lambda n: fl[n][1]

    def node(g, shared):
        v = by[g]
        prompts = [q_(n)["hash_ids"] for n in v]
        return {"requests": len(v), "first": len(prompts[0]), "kept": agentx.common(shared, prompts[0]), "units": steps(prompts, shared),
                "wait": [max(0.0, q_(n)["t"] - max(end[j] for j, _ in q_(n)["after"])) for n in v[1:]],
                "reply": [max(1, q_(n)["out"]) for n in v], "helpers": [], "longest": max(map(len, prompts))}
    subs = sorted((g for g in by if 0 <= g < HELPER), key=lambda g: by[g][0])        # as they start, whatever order the source lists
    nodes = {g: node(g, pre if g < 0 else sp) for g in [-1] + subs}
    place, last = {n: i for i, n in enumerate(by[-1])}, {by[g][-1]: g for g in subs}
    sent, upto = set(), 0                        # the main agent's prompts sent, as far as the sub-agents have asked
    for g in subs:
        q = q_(by[g][0])
        at = place[q["after"][0][0]]
        while upto <= at:
            sent.update(chained(q_(by[-1][upto])["hash_ids"]))
            upto += 1
        nodes[g].update(context=held(chained(q["hash_ids"]), sent), at=at, delay=round(q["after"][0][1], 3), join=None)
    for n, i in place.items():
        for j, _ in q_(n)["after"]:
            if j in last:
                nodes[last[j]]["join"] = i
    before = None                                # the sub-agent before it in the tree: what its first prompt repeats past what it keeps
    for g in subs:
        x, h = nodes[g], q_(by[g][0])["hash_ids"]
        keep = min(max(x["context"], x["kept"]), x["first"])
        x["open"] = max(0, agentx.common(before, h) - keep) if before is not None else 0
        before = h
    for h, g in sorted(parent.items()):
        first, v = q_(by[h][0]), by[g]
        a, d = first["after"][0]
        i = v.index(a)
        helper = node(h, [])
        del helper["helpers"], helper["kept"]
        helper.update(at=i, delay=round(d, 3), join=i + 1 < len(v) and any(j == by[h][-1] for j, _ in q_(v[i + 1])["after"]))
        nodes[g]["helpers"].append(helper)
    return {"id": requests[0]["session"], "shared": len(sp), "main": nodes[-1], "subs": [nodes[g] for g in subs]}


def _tree(a):
    path, at, main_prefix = a
    return tree(prompt_trace.session(path, at), main_prefix)


def every(trees):
    """Each node of the trees with its class and its tree."""
    for t in trees:
        agents = [("main", t["main"])] + [("sub", b) for b in t["subs"]]
        yield from ((c, x, t) for c, x in agents)
        yield from (("helper", h, t) for _, x in agents for h in x["helpers"])


def shares(values):
    """The values' `SHARES` equal shares, each its middle value; all of them when they are no more."""
    v = sorted(values)
    return [v[int((i + 0.5) * len(v) / SHARES)] for i in range(SHARES)] if len(v) > SHARES else v


def level(table, values):
    """The table scaled to the values' mean, which its middles miss under a long tail."""
    m = statistics.mean(table)
    return [x * statistics.mean(values) / m for x in table] if m else table


def counted(unit):
    """A unit with each run of plain steps as its length: their growth is drawn, never read."""
    out = []
    for plain, run in itertools.groupby(unit, lambda s: tuple(s[:2]) == PLAIN):
        run = list(run)
        out += [len(run)] if plain else run
    return out


def thin(values, key):
    v = sorted(values, key=key)
    return [v[int((i + 0.5) * len(v) / POOL)] for i in range(POOL)] if len(v) > POOL else v


def traits(trees):
    """Puts each node's distributions in place of its values, and returns the classes' `opening` and `shapes`."""
    first = {"wait": 2, "reply": 1, "human": 2}  # the position of a node's first wait, and of its first reply
    log = {"wait": log_wait, "reply": math.log, "human": log_wait}
    nodes = list(every(trees))

    def modes(c, x):
        """The node's values of each kind as (position, value): a main agent's waits after its first a tool's or a human's."""
        out = {k: [(i + first[k], y) for i, y in enumerate(x[k])] for k in ("wait", "reply")}
        if c == "main":
            w = out["wait"]
            out["wait"] = w[:1] + [(p, y) for p, y in w[1:] if y < HUMAN_S]
            out["human"] = [(p, y) for p, y in w[1:] if y >= HUMAN_S]
            x["turns"] = [p for p, _ in out["human"]]
        return out
    split = {id(x): modes(c, x) for c, x, _ in nodes}
    off = {(c, k): [[] for _ in POS] for c in CLASSES for k in first}
    for c, x, _ in nodes:
        for k, pv in split[id(x)].items() if x["requests"] >= ENOUGH else ():
            if len(pv) < 2 and k == "human":
                continue
            v = [log[k](y) for _, y in pv]
            m = statistics.mean(v)
            for (p, _), y in zip(pv, v):
                off[c, k][band(p)].append(y - m)
    opening = {c: {k: [round(statistics.mean(v), 3) if v else 0.0 for v in off[c, k]] for k in first} for c in CLASSES}
    spread, shape = collections.defaultdict(list), collections.defaultdict(list)
    for c, x, _ in nodes:
        for k, pv in split[id(x)].items():
            v = [log[k](y) - opening[c][k][band(p)] for p, y in pv]
            if c == "main" and k != "human":
                x[k + "0"], v = round(v[0], 3) if v else 0.0, v[1:] or (v if k == "reply" else [])
            x[k] = v
            if len(v) >= ENOUGH:
                m, s = statistics.mean(v), statistics.pstdev(v)
                spread[c, k].append(s)
                shape[c, k] += [(y - m) / s for y in v] if s > 0 else []
        inner = [s[3] for u in x["units"] for s in u if tuple(s[:2]) == PLAIN]
        x["growth"] = round(statistics.mean(inner), 3) if inner else None
        if len(inner) >= 3 and x["growth"] > 0:
            shape[c, "growth"] += [y / x["growth"] for y in inner]
    own = {(id(x), k): statistics.pstdev(x[k]) for _, x, _ in nodes for k in first if k in x and len(x[k]) >= ENOUGH}
    for c, x, t in nodes:                        # a node of few values takes its siblings' deviation, or its class's
        for k in first if c == "main" else ("wait", "reply"):
            kin = [own[id(b), k] for b in t["subs"] if (id(b), k) in own] if c == "sub" else []
            s, v = own.get((id(x), k)), x[k]
            s = statistics.median(kin or spread[c, k] or [0.3]) if s is None else s
            x[k] = [round(y, 3) for y in (statistics.mean(v), s, min(v), max(v))] if v else [0.0] * 4

    def table(c, k):
        v = shape[c, k] or ([1.0] if k == "growth" else [-1.0, 0.0, 1.0])
        return [round(y, 3) for y in (level(shares(v), v) if k == "growth" else shares(v))]
    shapes = {c: {k: table(c, k) for k in ("wait", "reply", "growth", "human")} for c in CLASSES}
    wait, human = shapes["main"]["wait"], shapes["main"]["human"]
    if len(wait) != len(human):                  # the abstract draws one place in either: both of `SHARES`, a short one's values repeated
        for k, v in (("wait", wait), ("human", human)):
            shapes["main"][k] = [v[int((i + 0.5) * len(v) / SHARES)] for i in range(SHARES)]
    return opening, shapes


def growth_bands(trees):
    """The main agents' plain steps by the band of their request's index (`GROWTH`), each band's sum over their
    nodes' means there, a ratio estimator (brief item 74, 2026-12-28; ~~by the tenth of the requests~~): the corpus
    adds most in a session's first ten or so requests, whatever its length. The first prompt's band, and a band with
    none, 1."""
    num, den = [0.0] * len(GROWTH), [0.0] * len(GROWTH)
    for t in trees:
        m = t["main"]
        plain = [(i, s[3]) for i, s in enumerate((s for u in m["units"] for s in u), 1) if tuple(s[:2]) == PLAIN]
        if not plain:
            continue
        mean = statistics.mean(v for _, v in plain)
        for i, v in plain:
            num[growth_band(i)] += v
            den[growth_band(i)] += mean
    return [1.0 if b == 0 or not den[b] else round(num[b] / den[b], 3) for b in range(len(GROWTH))]


def band_mean(bands, requests, edges=GROWTH):
    """The bands' mean over a main agent's requests 1 to `requests` - 1, where its plain steps may fall; 1 for none."""
    v = [bands[growth_band(i, edges)] for i in range(1, requests)]
    return statistics.mean(v) if v and statistics.mean(v) > 0 else 1.0


def pools(trees):
    """The helpers taken out of the trees, a count a node left, as each class's pool of groups."""
    groups = {"main": [], "sub": []}
    for t in trees:
        for c, x in [("main", t["main"])] + [("sub", b) for b in t["subs"]]:
            by = collections.defaultdict(list)
            for h in x["helpers"]:
                by[h.pop("at")].append(h)
                h["units"] = [u for u in map(counted, h["units"]) if u != [1]]
            groups[c] += by.values()
            x["helpers"] = len(by)
            units = [counted(u) for u in x["units"]]
            if c == "main":
                x["second"], units = units[0] if units else [], units[1:]
            x["units"] = [u for u in units if u != [1]]
    return {c: thin(g, lambda g: (len(g), sum(h["first"] for h in g), sum(h["reply"][0] for h in g))) for c, g in groups.items()}


def count(x):
    """The numbers a document holds."""
    return sum(map(count, x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list)) else int(isinstance(x, (int, float)))


def header(path):
    """The header of the trace at `path`, when the kit can fit it."""
    head, _ = prompt_trace.read(path)
    if head.get("block_tokens") != agentx.BLOCK:    # a chunk is PER blocks here and in the abstracts: one of other blocks planned the wrong I/O
        raise ValueError("its blocks are of %s tokens, and the kit replays blocks of %d" % (head.get("block_tokens"), agentx.BLOCK))
    if head["blocks"] == "trace":                   # a session's ids are its own here and in the abstracts
        raise ValueError(agentx.WHOLE)
    return head


def sessions_of(path):
    """Each session of the trace at `path`, flattened."""
    header(path)
    for _, _, requests in prompt_trace.scan(path):
        yield rows_of(requests)


def fit(path, main_prefix, half=None, jobs=1):
    """The trees of the trace at `path` (`half` of them, by place), their sessions sharing `main_prefix` blocks; and the line that says so."""
    head, at, longest = header(path), [], 0
    for _, a, requests in prompt_trace.scan(path):
        longest = max(longest, agentx.longest_main(rows_of(requests)))
        at.append(a)
    said = agentx.prefix_said(main_prefix, longest)
    work = [(path, a, main_prefix) for i, a in enumerate(at) if half is None or i % 2 == ("even", "odd").index(half)]
    if jobs > 1 and len(work) > 1:
        with multiprocessing.Pool(jobs) as p:
            trees = p.map(_tree, work, chunksize=1)
    else:
        trees = list(map(_tree, work))
    longest = max((x.pop("longest") for _, x, _ in every(trees)), default=0)
    bands = growth_bands(trees)
    opening, shapes = traits(trees)
    for t in trees:                              # a main agent's growth with its bands' mean over its requests taken out
        m = t["main"]
        if m["growth"] is not None:
            m["growth"] = round(m["growth"] / band_mean(bands, m["requests"]), 3)
    return {"aeiou_session_trees": 1, "source": head["source"], "half": half, "block_tokens": head["block_tokens"], "main_prefix": main_prefix,
            "longest": longest, "growth_edges": list(GROWTH), "growth_bands": bands, "pos_edges": list(POS), "opening": opening, "shapes": shapes, "helpers": pools(trees), "trees": trees}, said


AGAIN = 0.2                                      # the deviation of the log of what a tree gives once: a delay, a first wait
PLANNED_S, PLANNED_TOKEN_S = 1.0, 0.03           # a request's service where nothing serves it: the order drawn, no more
MOST = {"wait": 12.0, "reply": 11.0}
LOG_HUMAN = round(math.log(HUMAN_S), 3)          # HUMAN_S's log, as the abstract holds it, in thousandths             # the greatest log drawn, whatever the opening adds


def generate(f, seed, tree=None):
    """One session of the trees `f` at `seed`, as `heldout.point` takes it: (its [(group, request)] in planned time order, the
    sub-agents' shared prefix, the main agent's), a request with its `kept` blocks, its step's `kind`, its `id`, and
    `after`, the (id, delay) pairs it waits for. A tree is taken whole: its branches, its requests a node, the order of
    each node's irregular steps. Drawn: their places among the plain ones, the growth of those, every wait and reply,
    the helpers (a node's count of groups of the pool, each after a request of its own), and the delays. `tree`, when
    given, is the tree taken in place of the one drawn, the rest drawn as before (`heldout.point --match`)."""
    r = random.Random(seed)
    drawn = r.randrange(len(f["trees"]))
    t = f["trees"][drawn if tree is None else tree]
    ids, size = itertools.count(), f["block_tokens"]

    def fresh(n):
        return [next(ids) for _ in range(max(0, n))]
    pre, sp, fl = fresh(f["main_prefix"]), fresh(t["shared"]), []

    def value(x, c, k, position):
        """A wait or a reply (`k`) of node `x`, of class `c`, at its request's position, from 1; a main agent's wait at
        one of its `turns` from its human mode and held at or past HUMAN_S, any other of its waits held below it."""
        if c == "main" and position == {"wait": 2, "reply": 1}[k]:
            return math.exp(x[k + "0"] + f["opening"][c][k][band(position)] + r.gauss(0, AGAIN))
        mode = "human" if k == "wait" and c == "main" and position in x["turns"] else k
        mean, sd, least, greatest = x[mode]
        v = min(greatest + sd / 2, max(least - sd / 2, mean + sd * r.choice(f["shapes"][c][mode])))
        v = min(MOST[k], v + f["opening"][c][mode][band(position)])
        if c == "main" and k == "wait":
            v = max(v, LOG_HUMAN) if mode == "human" else min(v, LOG_HUMAN - 0.001)
        return math.exp(v)

    def placed(x, c):
        """The node's steps after its first, plain ones as None."""
        second = x["second"] if c == "main" else []
        flat = lambda u: [y for s in u for y in ([None] * s if isinstance(s, int) else [s])]
        left = x["requests"] - 1 - len(flat(second)) - sum(len(flat(u)) for u in x["units"])
        n = left + len(x["units"])
        at, units = set(r.sample(range(n), len(x["units"]))), iter(x["units"])
        return flat(second) + [s for i in range(n) for s in (flat(next(units)) if i in at else [None])]

    def prompts(x, c, first, kept, shared):
        """The node's prompts, (prompt, blocks kept, kind), each drawn as its time comes."""
        sent = [first]
        yield first, kept, ""
        for s in placed(x, c):
            i = len(sent)
            kind, lag, share, new = s or ("e", 1, 0, None)
            if kind == "s":
                kept = min(share, len(shared))
                h = shared[:kept] + fresh(max(1, new))
            else:
                q = sent[max(0, i - lag)]
                if kind == "e":
                    if new is None:
                        new = round(x["growth"] * r.choice(f["shapes"][c]["growth"]) * (f["growth_bands"][growth_band(i, f["growth_edges"])] if c == "main" else 1)) if x["growth"] is not None else 1
                    kept = max(1, min(len(q), f["longest"] - 1)) if q else 0
                    new = max(1, new)
                else:
                    kept = min(len(q), round(share * len(q)))
                    new = max(0 if kept else 1, new)
                h = q[:kept] + fresh(min(new, f["longest"] - kept))
            sent.append(h)
            yield h, kept, kind

    def emit(g, prompt, start, reply, after):
        h, kept, kind = prompt
        out, i = max(1, int(reply)), len(fl)
        service = PLANNED_S + PLANNED_TOKEN_S * out
        fl.append((g, {"t": start, "in": len(h) * size, "out": out, "hash_ids": h, "api_time": service, "model": "m", "type": "n",
                       "kept": kept, "kind": kind, "id": i, "after": after}))
        return i, start + service
    numbers, drawn = itertools.count(HELPER), {}

    def helpers(x, c, i, parent):
        """The helpers request `i` of node `x` sets off, sent; those the node's next request waits for."""
        if id(x) not in drawn:
            places = range(max(1, x["requests"] - 1))
            at = r.sample(places, min(x["helpers"], len(places)))
            drawn[id(x)] = [(a, h) for a in at for h in r.choice(f["helpers"][c])]
        waited = []
        for a, h in drawn[id(x)]:
            if a != i:
                continue
            g, last, wait = next(numbers), parent, h["delay"] * math.exp(r.gauss(0, AGAIN))
            for k, p in enumerate(prompts(h, "helper", fresh(h["first"]), 0, []), 1):
                wait = wait if k == 1 else value(h, "helper", "wait", k)
                last = emit(g, p, last[1] + wait, value(h, "helper", "reply", k), [(last[0], wait)])
            if h["join"]:
                waited.append(last)
        return waited

    def node(x, c, g, first, kept, shared, begun=None, joins=lambda i: [], each=lambda i, last, prompt: None):
        """A node's requests, sent: `begun`, what its first waits for and how long; `joins`, what else request i does."""
        last, waited = None, []
        for i, p in enumerate(prompts(x, c, first, kept, shared)):
            if last is None:
                on, wait = ([begun[0]], begun[1]) if begun else ([], 0.0)
            else:
                wait = value(x, c, "wait", i + 1)
                on = [last] + waited + joins(i)
            last = emit(g, p, max((e for _, e in on), default=0.0) + wait, value(x, c, "reply", i + 1), [(j, wait) for j, _ in on])
            waited = helpers(x, c, i, last)
            each(i, last, p[0])
        return last
    sent, done, opened = [], {}, []              # the main agent's prompts; each sub-agent's last request; their first prompts

    def spawn(i, last, prompt):
        sent.append(prompt)
        for g, b in enumerate(t["subs"]):
            if b["at"] != i:
                continue
            own = max(sent, key=len) if b["context"] > b["kept"] else sp
            kept = min(max(b["context"], b["kept"]), len(own), b["first"])
            # its sibling's opening (brief item 74, 2026-12-28): the sub-agent before it, to its kept plus `open`
            to = min(kept + b.get("open", 0), len(opened[-1]), b["first"]) if opened else 0
            first = opened[-1][:to] + fresh(b["first"] - to) if to > kept else own[:kept] + fresh(b["first"] - kept)
            opened.append(first)
            done[g] = node(b, "sub", g, first, kept, sp, (last, b["delay"] * math.exp(r.gauss(0, AGAIN))))
    m = t["main"]
    kept = min(m["kept"], len(pre))
    node(m, "main", -1, pre[:kept] + fresh(m["first"] - kept), kept, pre,
         joins=lambda i: [done[g] for g, b in enumerate(t["subs"]) if b["join"] == i and g in done], each=spawn)
    fl.sort(key=lambda x: (x[1]["t"], x[1]["id"]))
    return fl, sp, pre


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True).add_parser("fit", help="write the trees of a common prompt trace")
    s.add_argument("trace")
    s.add_argument("-o", "--out", required=True)
    s.add_argument("--half", choices=("even", "odd"), help="the sessions of even or odd place only, for a held-out check")
    s.add_argument("--main-prefix", type=agentx.count_of_blocks, metavar="BLOCKS",
                   help="required: the blocks of 64 tokens every session's first prompt shares, its system prompt and tool definitions, 0 for none (511 for the "
                        "AgentX corpus); without it the fit stops and lists the likeliest; give `heldout.py --trace` the same")
    s.add_argument("--jobs", type=int, default=len(os.sched_getaffinity(0)), help="processes (default: this host's CPUs)")
    a = p.parse_args()
    try:
        if a.main_prefix is None:
            a.main_prefix = agentx.unstated(s, sessions_of(a.trace))
        f, said = fit(a.trace, a.main_prefix, a.half, a.jobs)
    except ValueError as e:
        raise SystemExit("trees.py: %s: %s" % (a.trace, e))
    with open(a.out, "w") as o:                    # a tree a line, so that a diff names the tree it moved
        top = {k: v for k, v in f.items() if k != "trees"}
        o.write(json.dumps(top)[:-1] + ', "trees": [\n' + ",\n".join(json.dumps(t) for t in f["trees"]) + "\n]}\n")
    print("%d trees, %d sub-agents, %d helper groups; %d numbers, %d bytes" % (
        len(f["trees"]), sum(len(t["subs"]) for t in f["trees"]), sum(x["helpers"] for c, x, _ in every_agent(f["trees"])),
        count(f), os.path.getsize(a.out)))
    print(said)


def every_agent(trees):
    for t in trees:
        yield "main", t["main"], t
        yield from (("sub", b, t) for b in t["subs"])


if __name__ == "__main__":
    main()
