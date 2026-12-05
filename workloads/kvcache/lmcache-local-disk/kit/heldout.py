"""Brief item 71's held-out check: does the session generator, fitted to half of the AgentX corpus,
reproduce the other half's chunk reads and writes under the pool model (`agentx.simulate`,
`agentx.lmcache_accesses`)? Committed 2026-12-05 from the scratch of the rerun of 2026-12-04
(`DESIGN_REVIEW.md` §3.100, "Brief item 71's held-out check rerun, and a table's top point"):
`gen7` as `generate`, `sim5h.py`'s tree order as `replay`, and its summary as `summary`, each
giving the numbers that rerun recorded.

`generate(fit, seed)` is the Python reference generator `lmcache_local_disk_tiered.py` follows
(`gen6`, brief item 71: `agentx.py sessions`'s tables drawn in planned-time order, so the pool a
reused prompt is drawn from holds only prompts already sent) with stage 4's timing: a sub-agent's
gap a tool's time; the main agent's a tool's within a turn and a human's think time at its end,
a turn's steps drawn anew. It returns a session as `agentx.flatten` does, (group, request), and the
sub-agents' shared prefix.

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
    heldout.py bands CORPUS --fit FIT [--half even|odd --edges 50000,...] -o OUT
        item 83 (e)'s prototype: the fit with the main agent's gap by the band of the prompt before it

The fits are `agentx.py sessions CORPUS --half even|odd -o FIT` and `agentx.py sessions CORPUS -o FIT`.
"""
import argparse, array, bisect, collections, heapq, itertools, json, math, multiprocessing, os, random, statistics, sys

import agentx
import gaps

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
        i = min(bisect.bisect_right(GR, u) - 1, len(GR) - 2)
        a = (u - GR[i]) / (GR[i + 1] - GR[i])
        return t[i] + a * (t[i + 1] - t[i])

    def kind(m):
        return r.choices(list(m), list(m.values()))[0]
    P = r.choices(D['classes'], [c['weight'] for c in D['classes']])[0]
    ids = itertools.count()

    def fresh(n):
        return [next(ids) for _ in range(max(1, n))]
    pool = []                       # (planned time, prompt): the session's prompts already sent
    now = [0.0]                     # the planned time of the step being drawn

    def reused(n, table):
        new = int(inv(table)) // BL
        n = max(n, new)
        keep = n - new
        if keep and pool:
            q = max((p for _, p in [r.choice(pool) for _ in range(8)]), key=len)
            return q[:min(keep, len(q))] + fresh(new)
        return fresh(new if pool else n)

    def chain(who, n, first, W):
        """The prompts of one context, one a step, each drawn when the scheduler reaches its planned time."""
        rm = len(first) * BL
        rate = inv(W['rate'])
        pri, last = first, ''
        at_size = inv(P['dfrom']) if who == 'main' and r.random() >= P['p_nodeep'] else float('inf')
        yield first
        for i in range(1, n):
            if who == 'main' and i == 1:
                new2 = int(inv(G['t2_new'])) // BL
                n2 = max(int(inv(P['t2'])) // BL, new2)
                pri = first[:min(n2 - new2, len(first))] + fresh(new2)
                rm = max(rm, len(pri) * BL)
                last = 'Fb'
                pool.append((now[0], pri))
                yield pri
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
                h = reused(int(inv(W['fresh'])) // BL, G['fnew_' + who])
            else:
                p = pri
                if len(p) * BL >= G['cap'] and k in 'EO':
                    k = 'C' if who == 'main' else 'D'
                if k in 'EO':
                    d = max(BL, rate * inv(G['z_' + who]) * (G['prof'][i * 10 // n] if who == 'main' else 1.0))
                    h = (p if r.random() < G['p_ext_full'] else p[:-1]) + fresh(int(d) // BL)
                else:
                    keep = G['mb'] if k == 'M' else max(1, int(len(p) * inv(W['keepC' if k == 'C' else 'keepT' if k == 'T' else 'keepD'])))
                    h = p[:keep] + fresh(int(inv(W['cutnewC' if k == 'C' else 'cutnewT' if k == 'T' else 'cutnew'])) // BL)
            last = ('Fs' if len(pri) > len(h) else 'Fb') if k == 'F' else k
            if k in 'EOTC' or len(h) >= len(pri) / 2:
                pri = h
            pool.append((now[0], h))
            if who == 'main':
                rm = max(rm, len(h) * BL)
            yield h

    def times(who, st8, n=0):
        x = dict(out=max(1, int(inv(G['out_' + who]))), api=inv(G['api_' + who]))
        if who == 'sub':
            x['idle'] = inv(G['tool_sub'])
            return x
        if 'band_edges' in G:           # item 83 (e)'s prototype: the gap after a prompt of n tokens, by its band
            k = bisect.bisect_right(G['band_edges'], n)
            x['idle'] = inv(G['think_band'][k]) if r.random() < G['p_human_band'][k] else inv(G['tool_band'][k])
            return x
        left = st8['left']
        human = left <= 1
        think, tool = inv(G['think_main']), inv(G['tool_main'])
        st8['left'] = max(1, round(inv(G['turn_steps']))) if human else left - 1
        x['idle'] = think if human else tool
        return x

    def new_state(who):
        return dict(left=max(1, round(inv(G['turn_steps'])))) if who == 'main' and 'band_edges' not in G else {}
    nm = max(1, round(inv(P['n_main'])))
    sp, batches = [], {}
    if r.random() < P['p_sub']:
        sp = fresh(int(round(inv(P['sp']))))
        for _ in range(max(1, round(inv(P['n_batch'])))):
            at = min(nm - 1, int(inv(G['spawn']) * nm))
            batches.setdefault(at, []).append((max(1, round(inv(G['batch']))), r.random() < G['p_sync']))
    fl, gids, seq = [], itertools.count(), itertools.count()

    def emit(gid, h, t0, x):
        fl.append((gid, {'t': t0, 'in': len(h) * BL, 'out': x['out'], 'hash_ids': h, 'api_time': x['api'], 'model': 'm', 'type': 'n'}))
    heap = []                       # the lanes, main and a sub-agent per batch member: (planned time, order, lane)

    def push(t, lane):
        heapq.heappush(heap, (t, next(seq), lane))
    first_main = fresh(int(inv(G['first_main'])) // BL)
    push(0.0, dict(who='main', it=chain('main', nm, first_main, P['main']), st8=new_state('main'), m=0, wait=0, be=0.0, x=None))
    while heap:
        t, _, L = heapq.heappop(heap)
        now[0] = t
        if L['who'] == 'sub' and L.get('it') is None:               # its first prompt, drawn at its start
            first = sp + fresh(int(inv(G['sub_past'])) // BL) if r.random() < G['p_has_sp'] else reused(int(inv(G['sub_first'])) // BL, G['first_new'])
            L['it'] = chain('sub', max(1, round(inv(P['sub']['turns']))), first, P['sub'])
            L['st8'] = new_state('sub')
        h = next(L['it'], None)
        if L['who'] == 'main':
            x = times('main', L['st8'], len(h) * BL)
            emit(-1, h, t, x)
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
                    push(end + r.uniform(0.0, 1.0), dict(who='sub', gid=next(gids), it=None, sync=sync, parent=L))
            if L['m'] < nm and not L['wait']:
                push(end + x['idle'], L)
        elif h is None:                                             # the sub-agent's chain is done: a sync batch's member releases main
            if L['sync']:
                M = L['parent']
                M['be'] = max(M['be'], t)
                M['wait'] -= 1
                if not M['wait'] and M['m'] < nm:
                    push(M['be'] + M['x']['idle'], M)
        else:
            y = times('sub', L['st8'])
            emit(L['gid'], h, t, y)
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


def bands(path, D, half=None, edges=(50000, 100000, 200000, 400000)):
    """Item 83 (e)'s prototype (2026-12-05): the fit `D` with the main agent's gap by the prompt
    before it, its tokens in bands split at `edges`: per band the tables of a human's gap and a
    tool's (labelled by the fit's own classifier, `gaps`) and the share that is a human's.
    `generate` draws from them in place of a turn's steps. Returns the fit and each band's count."""
    G = D['glob']
    hum, tool = [[] for _ in range(len(edges) + 1)], [[] for _ in range(len(edges) + 1)]
    sub = {'even': 0, 'odd': 1}.get(half)
    with open(path) as f:
        for ti, line in enumerate(f):
            if sub is not None and ti % 2 != sub:
                continue
            fl = []
            agentx.flatten(json.loads(line)['requests'], fl)
            m = [r for g, r in fl if g < 0]
            for a, b in zip(m, m[1:]):
                x = max(0.0, b['t'] - a['t'] - a.get('api_time', 0.0))
                k = bisect.bisect_right(edges, a['in'])
                (hum if gaps.classify(G['gaps'], x) == 'human' else tool)[k].append(x)
    G['band_edges'] = list(edges)
    G['think_band'] = [agentx.table(v, G['grid']) for v in hum]
    G['tool_band'] = [agentx.table(v, G['grid']) for v in tool]
    G['p_human_band'] = [len(h) / max(1, len(h) + len(t)) for h, t in zip(hum, tool)]
    return D, [len(h) + len(t) for h, t in zip(hum, tool)]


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
    b = sub.add_parser('bands')
    b.add_argument('corpus')
    b.add_argument('--fit', required=True, help="the generator's fit, `agentx.py sessions`'s file")
    b.add_argument('--half', choices=['even', 'odd'], help='the gaps of one half, as the fit was')
    b.add_argument('--edges', default='50000,100000,200000,400000', help="the bands' edges, prompt tokens")
    b.add_argument('-o', '--out', required=True)
    s = sub.add_parser('summary')
    s.add_argument('rows', nargs='+')
    a = ap.parse_args(argv)
    if a.what == 'summary':
        return summary(a.rows)
    if a.what == 'check':
        return check(a)
    if a.what == 'bands':
        D, n = bands(a.corpus, json.load(open(a.fit)), a.half, [int(x) for x in a.edges.split(',')])
        with open(a.out, 'w') as f:
            json.dump(D, f)
        for k, (c, p) in enumerate(zip(n, D['glob']['p_human_band'])):
            print('band %d  gaps %6d  a human\'s %.3f' % (k, c, p))
        return 0
    fit = json.load(open(a.fit)) if a.fit else None
    form = 'gen.' + os.path.basename(a.fit) if a.fit else 'table.' + (a.half or 'all')
    row = replay(Corpus(a.corpus), a.seed, a.streams, a.slots, [-1 if x == 'none' else int(x) for x in a.pools.split(',')], a.ramp, fit, a.half, form)
    print(json.dumps(row))


if __name__ == '__main__':
    sys.exit(main())
