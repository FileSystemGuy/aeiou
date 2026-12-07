"""Brief item 71's held-out check: does the session generator, fitted to half of the AgentX corpus,
reproduce the other half's chunk reads and writes under the pool model (`agentx.simulate`,
`agentx.lmcache_accesses`)? Committed 2026-12-05 from the scratch of the rerun of 2026-12-04
(`DESIGN_REVIEW.md` §3.100, "Brief item 71's held-out check rerun, and a table's top point"):
`gen7` as `generate`, `sim5h.py`'s tree order as `replay`, and its summary as `summary`, each
giving the numbers that rerun recorded.

`generate(fit, seed)` is the Python reference generator `lmcache_local_disk_tiered.py` follows
(`gen6`, brief item 71: `agentx.py sessions`'s tables drawn in planned-time order, so the pool a
reused prompt is drawn from holds only prompts already sent) with stage 4's timing: a sub-agent's
gap a tool's time; the main agent's ~~a tool's within a turn and a human's think time at its end,
a turn's steps drawn anew~~ a human's think time or a tool's, drawn from the tables of the band of
the prompt before it, a human's with that band's share, and a class's per-session draws from its
values (item 83 (e), 2026-12-05), ~~the pool a fresh prompt's start is drawn from the session's~~
each agent's own pool (the abstract's since 2026-11-29, ported 2026-12-07: a sub-agent's first
prompt from the main agent's as they stood when it was spawned). It returns a session as
`agentx.flatten` does, (group, request), and the sub-agents' shared prefix; a request also
carries its step's `kind`, its `kept` blocks as the abstract counts them, its `id`, and `after`,
what the abstract's lanes make it wait for (2026-12-07, for `point`).

`replay` plays sessions on an engine: STREAMS streams, each a sequence of sessions (seeded, with
replacement: the corpus's, or one half's, or the generator's), on SLOTS slots, FCFS by ready time,
a request's service 40 us a new prompt token (past the common prefix with its context's previous
prompt) and 12 ms an output token. A request is ready by its real trigger: if some earlier request
of its session had ended by its start, the latest to end plus the idle between them; else the
latest started plus the offset. Steady (ramp 0): the streams start within a minute, inside their
first session at a uniform request (the earlier ones stored before the run, untimed), counted over
[1 h, 3 h]. Ramp K: people arrive on a logistic curve (5 % to 95 % in 30 minutes, centre 25),
each reviving K streams over 5 minutes, counted from 0 to 90 minutes. Per pool (tokens; `none`, -1 in
the row, the engine holding nothing) the chunk reads and writes LMCache makes in the counted window.

    heldout.py replay CORPUS (--fit FIT | --half even|odd) --seed S [--streams 64 --slots 16
        --pools none,6291456,12582912 --ramp 0]          one JSON line
    heldout.py check CORPUS --even FIT --odd FIT [--whole FIT] [--seeds 8 --whole-seeds 12 --jobs N] -o OUT.jsonl
        the rerun's grid: each half's fit judged on the other half's table (held out) and its own
        (in sample), at ramp 0 (pools 6M, 12M) and ramp 3 (6M), and the whole fit on the whole table
    heldout.py summary OUT.jsonl...                     the generator against the table, per case
    heldout.py point --fit FIT --params CASE.params.json... --seed S       one JSON line
        brief item 74's reference (2026-12-07): the generator's sessions at the case's load point on
        one engine, as the KV abstract states it, written apart from it (`point`, `G1`, `Lmc`): the
        counts `aeiou dry-run` reports of the judged window, `requests`, `recompute_tokens`,
        `g2_no_room`, `g3_loads`, and `g3_stores`

The fits are `agentx.py sessions CORPUS --half even|odd -o FIT` and `agentx.py sessions CORPUS -o FIT`.
"""
import argparse, array, bisect, collections, heapq, itertools, json, math, multiprocessing, os, random, statistics, sys

import agentx

BL, CT = agentx.BLOCK, 256
PER = CT // BL
PF_S, DEC_S = 40000e-9, 12e-3           # a new prompt token's prefill, an output token's decode
MID, SC, SPREAD, WIN = 1500.0, 1800.0 / 5.889, 300.0, 300.0


def generate(D, seed):
    """One session of the fit `D` (`agentx.py sessions`'s document) at `seed`: (flat [(group,
    request)] in time order, the sub-agents' shared prefix as hash ids)."""
    G = D['glob']
    GR = G['grid']
    r = random.Random(seed)

    def inv(t):
        u = r.random()
        if isinstance(t, dict):         # a class's per-session values, one drawn uniformly
            v = t['values']
            return v[min(len(v) - 1, int(u * len(v)))]
        i = min(bisect.bisect_right(GR, u) - 1, len(GR) - 2)
        a = (u - GR[i]) / (GR[i + 1] - GR[i])
        return t[i] + a * (t[i + 1] - t[i])

    def kind(m):
        return r.choices(list(m), list(m.values()))[0]
    P = r.choices(D['classes'], [c['weight'] for c in D['classes']])[0]
    ids = itertools.count()

    def fresh(n):
        return [next(ids) for _ in range(max(1, n))]
    now = [0.0]                     # the planned time of the step being drawn

    def reused(n, table, pool):
        """A fresh prompt: the longest of 8 drawn from `pool`, one agent's own prompts (the abstract's
        since 2026-11-29), its start re-sent. Returns (prompt, its blocks kept from the pool)."""
        new = int(inv(table)) // BL
        n = max(n, new)
        keep = n - new
        if keep and pool:
            q = max((p for _, p in [r.choice(pool) for _ in range(8)]), key=len)
            return q[:min(keep, len(q))] + fresh(new), min(keep, len(q))
        return fresh(new if pool else n), 0

    def chain(who, n, first, W, pool):
        """The prompts of one context, one a step, each drawn when the scheduler reaches its planned time:
        (prompt, kept, kind), `kept` its leading blocks stored before as the abstract counts them (an
        earlier prompt's of this context or of the pool, or a shared prefix), `first` (prompt, kept).
        Each prompt but the first joins `pool`, the agent's own."""
        first, kept0 = first
        rm = len(first) * BL
        rate = inv(W['rate'])
        pri, last = first, ''
        at_size = inv(P['dfrom']) if who == 'main' and r.random() >= P['p_nodeep'] else float('inf')
        yield first, kept0, ''
        for i in range(1, n):
            if who == 'main' and i == 1:
                new2 = int(inv(G['t2_new'])) // BL
                n2 = max(int(inv(P['t2'])) // BL, new2)
                pri = first[:min(n2 - new2, len(first))] + fresh(new2)
                rm = max(rm, len(pri) * BL)
                last = 'Fb'
                pool.append((now[0], pri))
                yield pri, min(n2 - new2, len(first)), '2'
                continue
            if last in ('Fs', 'Fb'):
                k = kind(G['afterF'][who + last])
            elif who == 'main':
                k = kind({a: b for a, b in W['steps'].items() if a != 'D'})
                if k != 'F' and len(pri) * BL < .5 * rm and r.random() < W['p_D_small']:
                    k = 'D'
            else:
                k = kind(W['steps'])
            if len(pri) * BL >= at_size and k != 'F':
                k = 'C'
                at_size = inv(P['dfrom'])
            if k == 'F':
                h, kept = reused(int(inv(W['fresh'])) // BL, G['fnew_' + who], pool)
            else:
                p = pri
                if len(p) * BL >= G['cap'] and k in 'EO':
                    k = 'C' if who == 'main' else 'D'
                if k in 'EO':
                    d = max(BL, rate * inv(G['z_' + who]) * (G['prof'][i * 10 // n] if who == 'main' else 1.0))
                    kept = len(p) if r.random() < G['p_ext_full'] else len(p) - 1
                    h = p[:kept] + fresh(int(d) // BL)
                else:
                    keep = G['mb'] if k == 'M' else max(1, int(len(p) * inv(W['keepC' if k == 'C' else 'keepT' if k == 'T' else 'keepD'])))
                    kept = min(keep, len(p))
                    h = p[:kept] + fresh(int(inv(W['cutnewC' if k == 'C' else 'cutnewT' if k == 'T' else 'cutnew'])) // BL)
            last = ('Fs' if len(pri) > len(h) else 'Fb') if k == 'F' else k
            if k in 'EOTC' or len(h) >= len(pri) / 2:
                pri = h
            pool.append((now[0], h))
            if who == 'main':
                rm = max(rm, len(h) * BL)
            yield h, kept, k

    def times(who, n=0):
        x = dict(out=max(1, int(inv(G['out_' + who]))), api=inv(G['api_' + who]))
        if who == 'sub':
            x['idle'] = inv(G['tool_sub'])
            return x
        k = bisect.bisect_right(G['band_edges'], n)    # the main agent's gap by the band of the prompt before it
        x['idle'] = inv(G['think_band'][k]) if r.random() < G['p_human_band'][k] else inv(G['tool_band'][k])
        return x

    nm = max(1, round(inv(P['n_main'])))
    sp, batches = [], {}
    if r.random() < P['p_sub']:
        sp = fresh(int(round(inv(P['sp']))))
        for _ in range(max(1, round(inv(P['n_batch'])))):
            at = min(nm - 1, int(inv(G['spawn']) * nm))
            batches.setdefault(at, []).append((max(1, round(inv(G['batch']))), r.random() < G['p_sync']))
    fl, gids, seq = [], itertools.count(), itertools.count()

    def emit(gid, hk, t0, x, L):
        """A request; `id` its place in the order drawn, `after` what the KV abstract makes it wait for:
        (id, delay) pairs, its start the latest of their ends plus their delays (a lane's previous
        request and its gap; a sub-agent's first, the request that spawned it; the main agent's after a
        synchronous batch, also each member's last request, its gap and then the main agent's)."""
        h, kept, k = hk
        fl.append((gid, {'t': t0, 'in': len(h) * BL, 'out': x['out'], 'hash_ids': h, 'api_time': x['api'], 'model': 'm', 'type': 'n',
                         'kept': kept, 'kind': k, 'id': len(fl), 'after': L['after']}))
        L['after'] = [(len(fl) - 1, x['idle'])]
    heap = []                       # the lanes, main and a sub-agent per batch member: (planned time, order, lane)

    def push(t, lane):
        heapq.heappush(heap, (t, next(seq), lane))
    first_main = fresh(int(inv(G['first_main'])) // BL)
    pool = []                       # (planned time, prompt): the main agent's prompts already sent
    push(0.0, dict(who='main', it=chain('main', nm, (first_main, min(len(first_main), G['mb'])), P['main'], pool), m=0, wait=0, be=0.0, x=None,
                   after=[]))
    while heap:
        t, _, L = heapq.heappop(heap)
        now[0] = t
        if L['who'] == 'sub' and L.get('it') is None:               # its first prompt, drawn at its start
            # its first prompt from the main agent's pool as it stood at the spawn; then its own pool
            first = (sp + fresh(int(inv(G['sub_past'])) // BL), len(sp)) if r.random() < G['p_has_sp'] else \
                reused(int(inv(G['sub_first'])) // BL, G['first_new'], L['mpub'])
            L['it'] = chain('sub', max(1, round(inv(P['sub']['turns']))), first, P['sub'], [])
        h = next(L['it'], None)
        if L['who'] == 'main':
            x = times('main', len(h[0]) * BL)
            emit(-1, h, t, x, L)
            end = t + x['api']
            L['x'] = x
            m = L['m']
            L['m'] += 1
            L['be'] = end
            L['wait'] = 0
            for size, sync in batches.get(m, ()):
                for _ in range(size):
                    if sync:
                        L['wait'] += 1
                    u = r.uniform(0.0, 1.0)
                    push(end + u, dict(who='sub', gid=next(gids), it=None, sync=sync, parent=L, mpub=list(pool), after=[(len(fl) - 1, u)]))
            if L['m'] < nm and not L['wait']:
                push(end + x['idle'], L)
        elif h is None:                                             # the sub-agent's chain is done: a sync batch's member releases main
            if L['sync']:
                M = L['parent']
                M['be'] = max(M['be'], t)
                M['wait'] -= 1
                M['after'] += [(i, d + M['x']['idle']) for i, d in L['after']]
                if not M['wait'] and M['m'] < nm:
                    push(M['be'] + M['x']['idle'], M)
        else:
            y = times('sub')
            emit(L['gid'], h, t, y, L)
            push(t + y['api'] + y['idle'], L)
    fl.sort(key=lambda gr: gr[1]['t'])
    return fl, sp


class Corpus:
    """The corpus read in place: each session's offset, and the main agent's cut (`agentx.main_blocks`)."""

    def __init__(self, path):
        self.path, self.off, pos = path, [], 0
        with open(path, 'rb') as f:
            for line in f:
                self.off.append(pos)
                pos += len(line)
        self.mb = agentx.main_blocks(path)

    def session(self, ti):
        with open(self.path) as f:
            f.seek(self.off[ti])
            fl = []
            agentx.flatten(json.loads(f.readline())['requests'], fl)
        return fl, agentx.shared_prefix(fl, PER)


def replay(corpus, seed, streams=64, slots=16, pools=(-1, 6291456, 12582912), ramp=0, fit=None, half=None, form=None):
    """The engine over `streams` streams of sessions: the generator's at `fit`, else the corpus's
    (one `half`'s when given). Returns the run's numbers and, per pool, the chunk reads and writes."""
    K = ramp
    T0, T1 = (0.0, 5400.0) if K else (3600.0, 10800.0)
    NS = len(corpus.off)
    HALF = [t for t in range(NS) if t % 2 == {'even': 0, 'odd': 1}[half]] if half else None
    raw, at_ = {}, {}

    def session(ti):
        """A session's requests in time order: (group, t, api, in, out, hash ids); the block keys of
        its shared prefixes, made common to every session as `agentx.holds` does, in at_[ti]."""
        if ti not in raw:
            fl, sp = generate(fit, ti) if fit else corpus.session(ti)
            at = {b: 'sub %d' % p for p, b in enumerate(sp)}
            at.update({b: 'main %d' % p for p, b in enumerate(agentx.main_prefix(fl, corpus.mb))})
            at_[ti] = at
            raw[ti] = [(g, q['t'], q.get('api_time', 0.0), q['in'], q['out'], array.array('q', q['hash_ids'])) for g, q in fl]
        return raw[ti]
    R = {}

    def keys(i):
        q = R[i]
        if 'keys' not in q:
            at, tag = at_[q['src']], q['inst']
            q['keys'] = [at[b] if b in at else (tag, b) for b in q['h']]
        return q['keys']
    rng = random.Random(seed * 7919 + streams * 31 + slots * 3)

    def pick(s, k):                 # a stream's sessions and skip
        return random.Random('%d.%d.%d' % (seed, s, k))
    nid = [0]

    def add(inst, g, t, api, inn, out, h, src):
        i = nid[0]
        nid[0] += 1
        R[i] = dict(inst=inst, g=g, t=t, api=api, inn=inn, out=out, h=h, src=src, ctx=(inst, g), preds=[], succ=[], need=0, ready=0.0)
        return i

    def link(p, i, mode, delta):
        R[i]['preds'].append((p, mode, delta))
        R[i]['need'] += 1
        R[p]['succ'].append((i, mode, delta))

    def instance(stream, k, ti, skip_frac=None):
        """A session instance's requests and their triggers: (all ids, ids skipped)."""
        tag = (stream, k)
        ids = [add(tag, g, t, api, inn, out, h, ti) for g, t, api, inn, out, h in session(ti)]
        ends = [(R[i]['t'] + R[i]['api'], i) for i in ids]
        for n, i in enumerate(ids[1:], 1):
            t = R[i]['t']
            done = [(e, j) for e, j in ends[:n] if e <= t]
            if done:
                e, j = max(done)
                link(j, i, 'end', t - e)
            else:
                j = ids[n - 1]
                link(j, i, 'start', t - R[j]['t'])
        skipped = []
        if skip_frac is not None:
            cut = R[ids[0]]['t'] + skip_frac * (max(R[i]['t'] for i in ids) - R[ids[0]]['t'])
            skipped = [i for i in ids if R[i]['t'] < cut]
        return ids, skipped
    ev, seq = [], [0]

    def push(t, kind, i):
        heapq.heappush(ev, (t, seq[0], kind, i))
        seq[0] += 1
    waitq, free = [], slots
    sched, pre_order, live = {}, [], {}

    def start_instance(s, k, at, skip=False):
        pr = pick(s, k)
        ti = pr.randrange(1 << 40) if fit else pr.choice(HALF) if HALF else pr.randrange(NS)
        ids, skipped = instance(s, k, ti, pr.random() if skip else None)
        sk = set(skipped)
        prev = {}
        for i in ids:
            c = R[i]['ctx']
            p = prev.get(c)
            R[i]['com'] = agentx.common(R[p]['h'], R[i]['h']) if p is not None else 0
            R[i]['_new'] = max(0, R[i]['inn'] - BL * R[i]['com'])
            prev[c] = i
        for i in ids:
            if i in sk:
                pre_order.append(i)
                continue
            R[i]['need'] = sum(1 for p, _, _ in R[i]['preds'] if p not in sk)
            if R[i]['need'] == 0:
                R[i]['ready'] = at + (max([0.0] + [d for p, m, d in R[i]['preds']]) if R[i]['preds'] and not skip else 0.0)
                push(R[i]['ready'], 'ready', i)
        live[s] = (k, set(i for i in ids if i not in sk))
    if K:
        people = (streams + K - 1) // K
        po = list(range(people))
        random.Random('%d.people' % seed).shuffle(po)
        arr = {p: MID + SC * math.log((n + 0.5) / (people - n - 0.5)) for n, p in enumerate(po)}
    for s in range(streams):
        at = max(0.0, arr[s // K] + random.Random('%d.%d.spread' % (seed, s)).uniform(0, SPREAD)) if K else rng.uniform(0, 60.0)
        start_instance(s, 0, at, skip=True)
    while ev:
        now, _, kind, i = heapq.heappop(ev)
        if now > T1:
            break
        if kind == 'ready':
            heapq.heappush(waitq, (R[i]['ready'], i))
        else:
            free += 1
            for j, mode, d in R[i]['succ']:
                if mode == 'end' and 'start' not in R[j]:
                    R[j]['ready'] = max(R[j]['ready'], now + d)
                    R[j]['need'] -= 1
                    if R[j]['need'] == 0:
                        push(R[j]['ready'], 'ready', j)
            s = R[i]['inst'][0]
            k, rem = live[s]
            rem.discard(i)
            if not rem:
                start_instance(s, k + 1, now + 10.0)
        while free and waitq:
            _, j = heapq.heappop(waitq)
            free -= 1
            en = now + max(R[j]['_new'] * PF_S + R[j]['out'] * DEC_S, 1e-9)   # a request of no new tokens and no output still starts before it ends
            R[j]['start'] = now
            sched[j] = (R[j]['ready'], now, en)
            push(en, 'done', j)
            for m, mode, d in R[j]['succ']:
                if mode == 'start':
                    R[m]['ready'] = max(R[m]['ready'], now + d)
                    R[m]['need'] -= 1
                    if R[m]['need'] == 0:
                        push(R[m]['ready'], 'ready', m)
    run = sorted(sched, key=lambda j: sched[j][1])
    blocks = {j: keys(j) for j in run}
    replies = {j: R[j]['out'] for j in run}
    evs = sorted([(sched[j][1], 1, j) for j in run] + [(sched[j][2], 0, j) for j in run], key=lambda e: (e[0], e[1]))
    M = {j for j in run if T0 <= sched[j][1] <= T1}
    W = T1 - T0
    busy = sum(min(e, T1) - max(s, T0) for _, s, e in sched.values() if e > T0 and s < T1)
    chunks = {j: agentx.chunk_ids(keys(j), R[j]['inn'], PER, CT) for j in pre_order + run}
    res = []
    for pool in pools:
        held, pre = ({}, 0) if pool < 0 else agentx.simulate(evs, blocks, replies, pool // BL)
        h = {j: min(held.get(j, 0) * BL, max(0, R[j]['inn'] - 1)) for j in run}
        h.update({j: 0 for j in pre_order})
        rd = wr = 0
        for j, (a, b) in zip(pre_order + run, agentx.lmcache_accesses(pre_order + run, chunks, h, CT)):
            if j in M:
                rd += len(a)
                wr += len(b)
        res.append(dict(pool=pool, reads=rd, writes=wr, preempted=pre))
    return dict(form=form, seed=seed, streams=streams, slots=slots, K=K, window=W, measured=len(M), req_per_s=len(M) / W,
                util=busy / (slots * W), mean_prompt=sum(R[j]['inn'] for j in M) / max(1, len(M)), pools=res)


class Lmc:
    """LMCache 0.5.5's multi-process server as the KV abstract states it (`lookup_load3`, `stores3`,
    the caches of `node`), written apart from it as brief item 74's reference: G2 and one L2 adapter,
    G3, each a key's (touched, place in its batch), capacities in chunks. A cache drops, every second at
    0.8 of its capacity, a fifth of its keys (at least one), least recently touched first, a batch's
    tail first."""

    def __init__(self, g2, g3):
        self.cap = {'g2': g2, 'g3': g3}
        self.g2, self.g3 = {}, {}
        self.next_tick = 1.0
        self.loaded = []

    def lookup(self, ch):
        """G2's leading run, then the run past it G2 or G3 holds; the chunks of it G2 lacks loaded
        from G3 when G2 has the room for all of them, none when it has not. Returns (hit, loaded,
        wanted); the keys loaded in `self.loaded`."""
        h2 = 0
        while h2 < len(ch) and ch[h2] in self.g2:
            h2 += 1
        h3 = 0
        while h2 + h3 < len(ch) and (ch[h2 + h3] in self.g2 or ch[h2 + h3] in self.g3):
            h3 += 1
        want = [c for c in ch[h2:h2 + h3] if c not in self.g2]
        fits = len(want) <= self.cap['g2'] - len(self.g2)
        self.loaded = want if fits else []
        return (h2 + h3 if fits else h2), len(self.loaded), len(want)

    def store(self, ch, hit, now):
        """The chunks past the hit G2 lacks, in G2 while it has room; those G2 took, in G3 when it
        lacks them and has room. Returns (G2 took, G3 took)."""
        t2 = []
        for c in ch[hit:]:
            if c not in self.g2 and len(self.g2) < self.cap['g2']:
                self.g2[c] = (now, len(t2))
                t2.append(c)
        t3 = 0
        for c in t2:
            if c not in self.g3 and len(self.g3) < self.cap['g3']:
                self.g3[c] = (now, t3)
                t3 += 1
        return len(t2), t3

    def touch(self, ch, now, tier='g2'):
        d = getattr(self, tier)
        for i, c in enumerate(ch):
            if c in d:
                d[c] = (now, i)

    def tick(self, now):
        while self.next_tick <= now:
            for t in ('g2', 'g3'):
                d, cap = getattr(self, t), self.cap[t]
                if d and len(d) * 10 >= cap * 8:
                    for c in heapq.nsmallest(max(1, len(d) * 2 // 10), d, key=lambda c: (d[c][0], -d[c][1])):
                        del d[c]
            self.next_tick += 1.0


class G1:
    """vLLM's pool as the KV abstract states it (`admit`, `finish`, the cache `g1` with `full="wait"`):
    a block in use counted by the requests using it, a freed one queued least recently freed first, a
    request's tail first; a request takes its prompt's blocks, its reply's, and its window's, evicting
    from the queue's head, and waits while the queue has not enough to give."""

    def __init__(self, cap):
        self.cap, self.ref, self.queue, self.serial = cap, collections.Counter(), collections.OrderedDict(), 0

    def admit(self, blocks, fresh):
        """(the leading blocks of the prompt held, the blocks taken), or None to wait."""
        h = 0
        while h < len(blocks) and (blocks[h] in self.queue or blocks[h] in self.ref):
            h += 1
        mine = list(dict.fromkeys(blocks))
        hits = sum(1 for b in mine if b in self.queue)
        new = sum(1 for b in mine if b not in self.queue and b not in self.ref) + fresh
        over = len(self.ref) + len(self.queue) + new - self.cap
        if len(mine) + fresh > self.cap:
            raise ValueError('a request of %d blocks can never fit G1 of %d' % (len(mine) + fresh, self.cap))
        if over > len(self.queue) - hits:
            return None
        for b in mine:
            self.queue.pop(b, None)
        while over > 0:
            self.queue.popitem(last=False)
            over -= 1
        mine += [-(1 << 50) - self.serial - j for j in range(fresh)]     # fresh blocks: no prompt's key
        self.serial += fresh
        for b in mine:
            self.ref[b] += 1
        return h, mine

    def free(self, mine):
        for b in reversed(mine):
            self.ref[b] -= 1
            if not self.ref[b]:
                del self.ref[b]
                self.queue[b] = True


# a load point's parameters, the KV abstract's names; those with a default are the abstract's
POINT = dict(history_s=0, per=4, g1_token_bytes=0, g1_window_bytes=0)
POINT_NEEDS = ('sessions_copy', 'life_s', 'warmup_s', 'measured_s', 'slots', 'prefill_a_ns', 'prefill_b_ns', 'prefill_c_fs',
               'decode_ns', 'g1_bytes', 'chunk_bytes', 'g2_bytes', 'g3_bytes')


def point(D, seed, **case):
    """The generator's sessions at a load point on one engine, as the KV abstract states it, written
    apart from it (brief item 74, the abstract's own counts against this): ARR sessions arriving
    uniformly over [0, W + M] (H 0); a request's demand-clock start the latest of its `after`'s ends
    plus their delays (the abstract's lanes, not `replay`'s trigger rule for the corpus: 2026-12-07,
    that rule may make a request wait on another lane's), on a clock where every request takes its
    demand's prefill and its decode, and a request issued when that start is before W + M; the main
    agent's shared prefix the first `mb` blocks of its first prompt, as the abstract's `f0s`; on the engine, a slot, then G1 (waiting in order), then LMCache's
    lookup, then the prefill, one at a time, of its new tokens and of the stored ones found nowhere
    (P3), then the stores, the decode, and the touches. Counts, of the requests whose demand-clock
    start is in [W, W + M): the requests, the tokens recomputed, the loads skipped for G2's room, and
    G3's chunks loaded and stored."""
    P = dict(POINT, **case)
    if P['history_s']:
        raise ValueError('point: H > 0 is not modelled')
    W, HWM = P['warmup_s'], P['warmup_s'] + P['measured_s']
    ARR = max(1, (P['sessions_copy'] * HWM + P['life_s'] // 2) // P['life_s'])
    unit = P['g1_token_bytes'] * BL if P['g1_token_bytes'] > 0 else P['chunk_bytes'] // P['per']
    win = -(-P['g1_window_bytes'] // unit)
    ct = P['per'] * BL
    g1, lm = G1(P['g1_bytes'] // unit), Lmc(P['g2_bytes'] // P['chunk_bytes'], P['g3_bytes'] // P['chunk_bytes'])
    a_s, b_s, c_s, dec_s = P['prefill_a_ns'] * 1e-9, P['prefill_b_ns'] * 1e-9, P['prefill_c_fs'] * 1e-15, P['decode_ns'] * 1e-9
    R, mb = [], D['glob']['mb']
    for s in range(ARR):
        pr = random.Random('%d.%d.point' % (seed, s))
        arrive = pr.uniform(0, HWM)
        fl, sp = generate(D, pr.randrange(1 << 40))
        at = {b: -(1 << 40) - p for p, b in enumerate(sp)}             # keys as ints, packed: the shared prefixes
        at.update({b: -1 - p for p, b in enumerate(fl[0][1]['hash_ids'][:mb])})   # negative, a session's own s << 32 | id
        base = len(R)
        idx = {q['id']: base + n for n, (_, q) in enumerate(fl)}
        for n, (g, q) in enumerate(fl):
            keys = array.array('q', [at.get(b, s << 32 | b) for b in q['hash_ids']])
            kept = q['kept']                        # the generator's, as the abstract counts it
            nt = q['in'] - kept * BL
            r = dict(keys=keys, ch=array.array('q', agentx.chunk_ids(keys, q['in'], P['per'], ct)), out=q['out'], kept=kept * BL,
                     dem=a_s + b_s * nt + c_s * nt * (kept * BL + nt // 2), succ=[], need=len(q['after']), ready=0.0)
            i = len(R)
            R.append(r)
            r['dstart'] = max((R[idx[j]]['dend'] + d for j, d in q['after']), default=arrive)
            for j, d in q['after']:
                R[idx[j]]['succ'].append((i, d))
            r['dend'] = r['dstart'] + r['dem'] + r['out'] * dec_s
            if r['dstart'] >= HWM:                  # never issued: its keys not kept
                r['keys'] = r['ch'] = None
    ev, seq = [], itertools.count()

    def push(t, kind, i):
        heapq.heappush(ev, (t, next(seq), kind, i))
    for i, r in enumerate(R):
        if not r['need']:
            push(r['dstart'], 'ready', i)
    slotq, g1q, pfq = collections.deque(), collections.deque(), collections.deque()
    free, busy = P['slots'], [False]
    out = dict(form='point', seed=seed, sessions=ARR, window=[W, HWM], issued=0, requests=0, recompute_tokens=0,
               g2_no_room=0, g3_loads=0, g3_stores=0)

    def fire(i, now):
        for j, d in R[i]['succ']:
            q = R[j]
            q['need'] -= 1
            q['ready'] = max(q['ready'], now + d)
            if not q['need'] and q['dstart'] < HWM:
                push(q['ready'], 'ready', j)
    while ev:
        now, _, kind, i = heapq.heappop(ev)
        lm.tick(now)
        r = R[i]
        if kind == 'ready':
            if r['dstart'] >= HWM:
                continue
            out['issued'] += 1
            slotq.append(i)
        elif kind == 'ft':
            busy[0] = False
            t2, t3 = lm.store(r['ch'], r['hit'], now)
            lm.touch(r['loadedk'], now, 'g3')
            if W <= r['dstart'] < HWM:
                out['g3_stores'] += t3
            push(now + r['out'] * dec_s, 'done', i)
        else:                                       # done: LMCache touches every chunk, G1 and the slot freed
            lm.touch(r['ch'], now)
            g1.free(r.pop('mine'))
            r['keys'] = r['ch'] = r['loadedk'] = None
            free += 1
            fire(i, now)
        while free and slotq:
            free -= 1
            g1q.append(slotq.popleft())
        while g1q:
            j = g1q[0]
            q = R[j]
            got = g1.admit(q['keys'], -(-q['out'] // BL) + win)
            if got is None:
                break
            g1q.popleft()
            gh, q['mine'] = got
            q['hit'], loaded, want = lm.lookup(q['ch'])
            q['loadedk'] = lm.loaded
            found = max(gh * BL, q['hit'] * ct)
            rc = max(0, q['kept'] - found)
            q['pf'] = q['dem'] + b_s * rc + c_s * rc * (found + rc // 2)
            if W <= q['dstart'] < HWM:
                out['requests'] += 1
                out['recompute_tokens'] += rc
                out['g2_no_room'] += int(loaded == 0 and want > 0)
                out['g3_loads'] += loaded
            pfq.append(j)
        if not busy[0] and pfq:
            busy[0] = True
            j = pfq.popleft()
            push(now + R[j]['pf'], 'ft', j)
    return out


def _job(a):
    corpus, kw = a
    fit = kw.pop('fit', None)
    return replay(Corpus(corpus), fit=json.load(open(fit)) if fit else None, **kw)


def check(a):
    """The rerun's grid, each case a line of `a.out` as it finishes."""
    steady, ramp = dict(ramp=0, pools=(-1, 6291456, 12582912)), dict(ramp=3, pools=(-1, 6291456))
    base = dict(streams=a.streams, slots=a.slots)
    jobs = []
    for s in range(1, a.seeds + 1):
        for g in (steady, ramp):
            for h in ('even', 'odd'):
                jobs.append(dict(fit=getattr(a, h), form='gen.' + h, seed=s, **base, **g))
                jobs.append(dict(half=h, form='table.' + h, seed=s, **base, **g))
    if a.whole:
        for s in range(1, a.whole_seeds + 1):
            for g in (steady, ramp):
                jobs.append(dict(fit=a.whole, form='gen.all', seed=s, **base, **g))
                jobs.append(dict(form='table.all', seed=s, **base, **g))
    with open(a.out, 'w') as out, multiprocessing.Pool(a.jobs) as p:
        for row in p.imap_unordered(_job, [(a.corpus, j) for j in jobs]):
            out.write(json.dumps(row) + '\n')
            out.flush()
    summary([a.out])


def summary(paths):
    """Per case, (ramp, streams, pool): the generator fitted on one half against each half's table
    (held out and in sample) and the whole fit against the whole table, as the ratio less one in
    per cent with its standard error, of the request rate, chunk reads, and chunk writes."""
    R = collections.defaultdict(list)
    for path in paths:
        for line in open(path):
            d = json.loads(line)
            for p in d['pools']:
                if p['pool'] >= 0:
                    R[d['K'], d['streams'], p['pool'], d['form']].append(
                        dict(r=p['reads'] / d['window'], w=p['writes'] / d['window'], rps=d['req_per_s']))

    def m(v, k):
        return statistics.mean(x[k] for x in v)

    def se(v, k):
        return statistics.stdev(x[k] for x in v) / math.sqrt(len(v)) if len(v) > 1 else 0.0

    def ratio(a, b, k):
        if not m(a, k) or not m(b, k):
            return float('nan'), float('nan')
        q = m(a, k) / m(b, k)
        return 100 * (q - 1), 100 * q * math.sqrt((se(a, k) / m(a, k)) ** 2 + (se(b, k) / m(b, k)) ** 2)
    print('%-32s | %5s | %-22s | %-24s | %-24s' % ('case', 'n', 'req/s', 'reads', 'writes'))
    for k in sorted({k[:3] for k in R}):
        for gf, h in (('even', 'odd'), ('odd', 'even'), ('even', 'even'), ('odd', 'odd'), ('all', 'all')):
            g, ref = R[k + ('gen.' + gf,)], R[k + ('table.' + h,)]
            if not g or not ref:
                continue
            cells = []
            for c in ('rps', 'r', 'w'):
                d, e = ratio(g, ref, c)
                cells.append('%7.2f vs %7.2f %+4.0f%% +-%2.0f' % (m(g, c), m(ref, c), d, e) if c != 'rps' else '%.2f vs %.2f %+3.0f%%' % (m(g, c), m(ref, c), d))
            tag = 'held' if gf != h else 'in' if gf != 'all' else 'whole'
            print('K%d %2d %2dM fit %-4s on %-4s %-5s | %2d %2d | %s' % (k[0], k[1], k[2] >> 20, gf, h, tag, len(g), len(ref), ' | '.join(cells)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='what', required=True)
    r = sub.add_parser('replay')
    r.add_argument('corpus')
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument('--fit', help="the generator's fit, `agentx.py sessions`'s file")
    src.add_argument('--half', choices=['even', 'odd'], help="the corpus's own sessions, one half's")
    src.add_argument('--whole', action='store_true', help="the corpus's own sessions, every one")
    r.add_argument('--seed', type=int, required=True)
    for p in (r, c := sub.add_parser('check')):
        p.add_argument('--streams', type=int, default=64)
        p.add_argument('--slots', type=int, default=16)
    r.add_argument('--pools', default='none,6291456,12582912', help='tokens, comma separated; none, the engine holding nothing')
    r.add_argument('--ramp', type=int, default=0, help='K, streams a person revives; 0 steady')
    c.add_argument('corpus')
    c.add_argument('--even', required=True)
    c.add_argument('--odd', required=True)
    c.add_argument('--whole')
    c.add_argument('--seeds', type=int, default=8)
    c.add_argument('--whole-seeds', type=int, default=12)
    c.add_argument('--jobs', type=int, default=len(os.sched_getaffinity(0)))
    c.add_argument('-o', '--out', required=True)
    pt = sub.add_parser('point')
    pt.add_argument('--fit', required=True, help="the generator's fit, `agentx.py sessions`'s file")
    pt.add_argument('--params', nargs='+', required=True, help="the case's parameter files, the load point's values")
    pt.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('summary')
    s.add_argument('rows', nargs='+')
    a = ap.parse_args(argv)
    if a.what == 'summary':
        return summary(a.rows)
    if a.what == 'check':
        return check(a)
    if a.what == 'point':
        case = {}
        for f in a.params:
            case.update({k: v['default'] for k, v in json.load(open(f))['params'].items() if k in POINT or k in POINT_NEEDS})
        miss = [k for k in POINT_NEEDS if k not in case]
        if miss:
            ap.error('point: the parameter files give no %s' % ', '.join(miss))
        return print(json.dumps(point(json.load(open(a.fit)), a.seed, **case)))
    fit = json.load(open(a.fit)) if a.fit else None
    form = 'gen.' + os.path.basename(a.fit) if a.fit else 'table.' + (a.half or 'all')
    row = replay(Corpus(a.corpus), a.seed, a.streams, a.slots, [-1 if x == 'none' else int(x) for x in a.pools.split(',')], a.ramp, fit, a.half, form)
    print(json.dumps(row))


if __name__ == '__main__':
    sys.exit(main())
