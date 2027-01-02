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

    heldout.py replay CORPUS (--fit FIT | (--half even|odd | --whole) --main-prefix BLOCKS) --seed S [--streams 64 --slots 16
        --pools none,6291456,12582912 --ramp 0]          one JSON line
    heldout.py check CORPUS --even FIT --odd FIT [--whole FIT] [--seeds 8 --whole-seeds 12 --jobs N] -o OUT.jsonl
        the rerun's grid: each half's fit judged on the other half's table (held out) and its own
        (in sample), at ramp 0 (pools 6M, 12M) and ramp 3 (6M), and the whole fit on the whole table
    heldout.py summary OUT.jsonl...                     the generator against the table, per case
    heldout.py point (--fit FIT | --trace CORPUS --main-prefix BLOCKS [--half even|odd]) --params CASE.params.json... --seed S [--match] [--detail]
        brief item 74's reference (2026-12-07): the generator's sessions (or the corpus's own, their
        waits inferred by `trees.tree_lanes`) at the case's load point on one engine, as the KV abstract
        states it, written apart from it (`point`, `G1`, `Lmc`): the counts `aeiou dry-run`
        reports of the judged window, `requests`, `recompute_tokens`, `g2_no_room`, `g3_loads`,
        and `g3_stores`, one JSON line; with --detail each judged request's numbers too; with --match
        (2026-12-21) the KV abstract's sessions at S, each its arrival and tree (the corpus's session of
        that place), so a verdict's three sides hold the same sessions
    heldout.py abstract-row --dry OUT --instances INST --seed S --window W,W+M [--per 4]
        a dry run's counts and its `ttft` instances as the same row
    heldout.py judge TOLERANCES --side NAME=ROWS... [--boots 1000] [-o VERDICT]
        the tolerance file's links judged on the sides' rows (exit 1 when one is outside), with
        the Hurst exponents reported
    heldout.py tail CORPUS --fit FIT [--sessions 2000]
        the tail index of session lengths, the corpus's and the generator's (Clauset, Shalizi,
        and Newman), reported

--main-prefix is the one `trees.py fit` was given, the blocks every session's first prompt shares (511 for the AgentX
corpus). The corpus's own sessions need it (replay --half or --whole, point --trace): without it the command stops and
lists the likeliest. With --fit, and for check, it is by default the one the fits record.
CORPUS is the common prompt trace `read_agentx.py` writes. A FIT is `trees.py fit CORPUS --main-prefix BLOCKS [--half even|odd] -o FIT`'s, or,
until the KV abstracts draw from the trees (brief item 74), `agentx.py sessions`'s, which reads the corpus's own file.
"""
import argparse, array, bisect, collections, heapq, itertools, json, math, multiprocessing, os, random, re, statistics, sys

import agentx
import prompt_trace
import trees
from trees import lanes
from aeiou import rng

BL, CT = agentx.BLOCK, 256
PER = CT // BL
PF_S, DEC_S = 40000e-9, 12e-3           # a new prompt token's prefill, an output token's decode
MID, SC, SPREAD, WIN = 1500.0, 1800.0 / 5.889, 300.0, 300.0


def generate(D, seed):
    """One session of the fit `D` (`agentx.py sessions`'s document) at `seed`: (flat [(group,
    request)] in time order, the sub-agents' shared prefix, the main agent's shared prefix of `mb`
    blocks, both as hash ids). The main agent's is every session's (its tools and system prompt): a
    first prompt that long starts with it, a shorter one is a side call sharing nothing, and a second
    prompt that long after it starts with it (2026-12-07, as the corpus), a shorter one is the prefix's
    start; a second prompt after a long first is the whole first, extended (2026-12-09). From its third prompt the
    main agent breaks its prefix as the fit's `brk` says (2026-12-08), ~~compacts at a threshold drawn
    from `dfrom`, drawn again after each~~: by the band of the prompt before, a cut (a summary), a
    re-send (the context again), or a grow, at a depth drawn, every block past it new; a prompt at
    `cap` is cut when nothing else breaks it. A session's traits and pace are one of its class's sessions'
    (2026-12-09), the main agent's opening by position. A document of trees (`trees.py fit`, 2026-12-19) is
    `trees.generate`'s, which takes this one's place when the KV abstracts draw from it (brief item 74)."""
    if 'aeiou_session_trees' in D:
        return trees.generate(D, seed)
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
    # one of the class's sessions, its traits together (2026-12-09): its main requests, whether it has
    # sub-agents, its batches, their shared prefix, and its pace, `fo` and `fg`
    nm, has_sub, nbat, sp0, FO, FG = P['sess'][min(len(P['sess']) - 1, int(r.random() * len(P['sess'])))]
    PE = G['pos_edges']

    def opening(prof, k):                       # the main agent's opening at its request's position k, from 1
        return prof[bisect.bisect_right(PE, k) - 1]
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

    def chain(who, n, first, W, pool, pre=None):
        """The prompts of one context, one a step, each drawn when the scheduler reaches its planned time:
        (prompt, kept, kind), `kept` its leading blocks stored before as the abstract counts them (an
        earlier prompt's of this context or of the pool, or a shared prefix), `first` (prompt, kept).
        Each prompt but the first joins `pool`, the agent's own."""
        first, kept0 = first
        rm = len(first) * BL
        rate = inv(W['rate'])
        pri, last = first, ''
        yield first, kept0, ''
        for i in range(1, n):
            if who == 'main' and i == 1:
                # by the first's length (2026-12-09): after a first as long as the shared prefix, the whole
                # first and `t2_ext` new (82 of 82 in the corpus); after a side call, `t2` alone (~~the
                # larger of it and `t2_new`~~), the shared prefix then its own, or within the prefix
                if len(first) >= len(pre):
                    pri, k2 = first + fresh(int(inv(G['t2_ext'])) // BL), len(first)
                else:
                    n2 = max(1, int(inv(P['t2'])) // BL)
                    pri, k2 = (pre + fresh(n2 - len(pre)), len(pre)) if n2 >= len(pre) else (pre[:n2], n2)
                rm = max(rm, len(pri) * BL)
                last = 'Fb'
                pool.append((now[0], pri))
                yield pri, k2, '2'
                continue
            if who == 'main':                           # a prefix break (2026-12-08), by the band of the prompt before
                B = G['brk']
                bd, u, t = bisect.bisect_right(B['edges'], len(pri) * BL), r.random(), None
                for tt in ('cut', 'resend', 'grow'):
                    u -= B['h_' + tt][bd]
                    if u < 0:
                        t = tt
                        break
                if t is None and len(pri) * BL >= G['cap']:
                    t = 'cut'
                if t:
                    kept = min(int(inv(B['depth_' + t])) // BL, len(pri))
                    nn = (int(inv(B['cut_new'])) // BL if t == 'cut' else int(len(pri) * inv(B['resend'])) - kept if t == 'resend'
                          else int(inv(B['grow_to'])) // BL - kept)
                    pri = pri[:kept] + fresh(max(1, nn))
                    last = 'C'
                    pool.append((now[0], pri))
                    rm = max(rm, len(pri) * BL)
                    yield pri, kept, 'C'
                    continue
            if last in ('Fs', 'Fb'):
                k = kind(G['afterF'].get(who + last, {'E': 1.0}))      # none seen in the fit: an extension, as `agentx.py sessions`'s `mix` gives
            elif who == 'main':
                k = kind({a: b for a, b in W['steps'].items() if a != 'D'})
                if k != 'F' and len(pri) * BL < .5 * rm and r.random() < W['p_D_small']:
                    k = 'D'
            else:
                k = kind(W['steps'])
            if k == 'F':
                h, kept = reused(int(inv(W['fresh'])) // BL, G['fnew_' + who], pool)
            else:
                p = pri
                if who == 'sub' and len(p) * BL >= G['cap'] and k in 'EO':     # the main agent's is a break's
                    k = 'D'
                if k in 'EO':
                    d = max(BL, rate * inv(G['z_' + who]) * (G['prof'][i * 10 // n] if who == 'main' else 1.0))
                    kept = len(p) if r.random() < G['p_ext_full'] else len(p) - 1
                    h = p[:kept] + fresh(int(d) // BL)
                else:
                    keep = G['mb'] if k == 'M' else max(1, int(len(p) * inv(W['keepT' if k == 'T' else 'keepD'])))
                    kept = min(keep, len(p))
                    h = p[:kept] + fresh(int(inv(W['cutnewT' if k == 'T' else 'cutnew'])) // BL)
            last = ('Fs' if len(pri) > len(h) else 'Fb') if k == 'F' else k
            if k in 'EOTC' or len(h) >= len(pri) / 2:
                pri = h
            pool.append((now[0], h))
            if who == 'main':
                rm = max(rm, len(h) * BL)
            yield h, kept, k

    def times(who, n=0, k=0):
        """A request's reply, service time, and the gap after it: the reply the session's `fo` × the table's,
        the main agent's × its opening at its position `k`; the gap the session's `fg` × the table's, the
        main agent's × the opening of the request after it (2026-12-09)."""
        x = dict(out=max(1, int(FO * (opening(G['prof_out'], k) if who == 'main' else 1.0) * inv(G['out_' + who]))), api=inv(G['api_' + who]))
        if who == 'sub':
            x['idle'] = FG * inv(G['tool_sub'])
            return x
        b = bisect.bisect_right(G['band_edges'], n)    # the main agent's gap by the band of the prompt before it
        x['idle'] = FG * opening(G['prof_gap'], k + 1) * (inv(G['think_band'][b]) if r.random() < G['p_human_band'][b] else inv(G['tool_band'][b]))
        return x

    nm = max(1, int(nm))
    sp, batches = [], {}
    if has_sub:
        sp = fresh(int(sp0 or round(inv(P['sp']))))    # a single sub-agent's 0: the class's
        for _ in range(max(1, int(nbat))):
            at = min(nm - 1, int(inv(G['spawn']) * nm))
            size = max(1, round(inv(G['batch'])))
            batches.setdefault(at, []).append((size, r.random() < G['p_sync_size'][min(size, 6) - 1]))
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
    # the shared prefix, the session's tools and system prompt (the same in every session): a first
    # prompt that long starts with it; a shorter one is a side call sharing nothing (2026-12-07)
    mb = G['mb']
    pre = first_main[:mb] if len(first_main) >= mb else fresh(mb) if mb else []
    pool = []                       # (planned time, prompt): the main agent's prompts already sent
    push(0.0, dict(who='main', it=chain('main', nm, (first_main, mb if len(first_main) >= mb else 0), P['main'], pool, pre), m=0, wait=0,
                   be=0.0, x=None, after=[]))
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
            x = times('main', len(h[0]) * BL, L['m'] + 1)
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
    return fl, sp, pre


def of_blocks(doc, path):
    """`doc`, a common prompt trace's header or a fit, when its blocks are of `BL` tokens and its block ids each session's own:
    everything here counts a block as so many, and keys it by its session."""
    if doc.get('block_tokens', BL) != BL:
        raise ValueError('%s: its blocks are of %s tokens, and the kit replays blocks of %d' % (path, doc['block_tokens'], BL))
    if doc.get('blocks') == 'trace':
        raise ValueError('%s: %s' % (path, agentx.WHOLE))
    return doc


def load_fit(path):
    with open(path) as f:
        return of_blocks(json.load(f), path)


def fit_prefix(D):
    """The main prefix the fit `D` records, in blocks: `trees.py fit`'s or `agentx.py sessions`'s."""
    return D['main_prefix'] if 'main_prefix' in D else D['glob']['mb']


class Corpus:
    """The corpus read in place from its common prompt trace (`prompt_trace.py`; ~~`agentx`'s own file~~ until
    2026-12-19): each session's offset, and `main_prefix`, the blocks they share, `whose` it is."""

    def __init__(self, path, main_prefix, whose='given'):
        of_blocks(prompt_trace.read(path)[0], path)
        self.path, self.off, longest = path, [], 0
        for _, at, requests in prompt_trace.scan(path):
            self.off.append(at)
            longest = max(longest, agentx.longest_main(trees.rows_of(requests)))
        self.mb, self.said = main_prefix, agentx.prefix_said(main_prefix, longest, whose)

    def session(self, ti):
        fl = trees.rows_of(prompt_trace.session(self.path, self.off[ti]))
        return fl, agentx.shared_prefix(fl, PER)

    def pick(self, rng, half=None):
        """A session's place, drawn uniformly, of one `half` when given."""
        n = len(self.off)
        if half is None:
            return rng.randrange(n)
        odd = half == 'odd'
        return 2 * rng.randrange((n + (not odd)) // 2) + odd


def sessions_of(path):
    """Each session of the trace at `path`, flattened."""
    of_blocks(prompt_trace.read(path)[0], path)
    for _, _, requests in prompt_trace.scan(path):
        yield trees.rows_of(requests)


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
            fl, sp = generate(fit, ti)[:2] if fit else corpus.session(ti)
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


def abstract_sessions(seed, n, hwm_s, trees_n):
    """The KV abstract's sessions 0 to n-1 at `seed` on one copy (`--replicas 1`), each (arrival in seconds, tree), as
    its `arrive` and `tree` draw them (`sites: "binding"`): the runner's key over a timeline keyed by its lanes (the
    actor `LANE_KEYED`, 0) and the session's index, the only loop around them; `hwm_s` H + W + M, the
    arrival in seconds from -H (~~H is 0, as `point` requires~~ 2026-12-27)."""
    at, tr = rng.site_hash('/binding/arrive/value'), rng.site_hash('/binding/tree/value')
    return [(rng.Words(rng.position_key(seed, 0, at, [s])).next_range(0, hwm_s * 1000) / 1000,
             rng.Words(rng.position_key(seed, 0, tr, [s])).next_range(0, trees_n)) for s in range(n)]


def point_sessions(D, seed, n, hwm_s, corpus=None, half=None, match=False):
    """`point`'s sessions 0 to n-1 at `seed`, each (index, arrival in seconds from -H, its [(group, request)] in planned
    time order, the sub-agents' shared prefix, the main agent's): the generator's from the fit `D`, or the corpus's own
    (`corpus`, one `half`'s when given), each at the abstract's place with `match`. `point` and the load of a real
    engine (`b200_load.py`, brief item 99) read the same sessions from here."""
    same = abstract_sessions(seed, n, hwm_s, len(D['trees']) if corpus is None else len(corpus.off)) if match else None
    for s in range(n):
        yield (s,) + point_session(D, seed, s, hwm_s, same, corpus, half)


def point_session(D, seed, s, hwm_s, same=None, corpus=None, half=None):
    """`point_sessions`' session `s` alone, (arrival, requests, shared prefix, main prefix); `same` is
    `abstract_sessions`' list when matched, else None."""
    pr = random.Random('%d.%d.point' % (seed, s))
    arrive = pr.uniform(0, hwm_s)
    if same and corpus is not None:
        arrive = same[s][0]
        fl, sp = corpus.session(same[s][1])
        pre = agentx.main_prefix(fl, corpus.mb)
        fl, _ = trees.tree_lanes(fl, sp, pre)
    elif same:
        arrive = same[s][0]
        fl, sp, pre = trees.generate(D, pr.randrange(1 << 40), tree=same[s][1])
    elif corpus is None:
        fl, sp, pre = generate(D, pr.randrange(1 << 40))
    else:
        fl, sp = corpus.session(corpus.pick(pr, half))
        pre = agentx.main_prefix(fl, corpus.mb)
        fl, _ = trees.tree_lanes(fl, sp, pre)
    return arrive, fl, sp, pre


def case_params(files):
    """The load point's values from a case's parameter files (their defaults, the later file's over the earlier's), with
    `POINT`'s for those they leave out; raises ValueError naming any of `POINT_NEEDS` none gives."""
    case = {}
    for f in files:
        case.update({k: v['default'] for k, v in json.load(open(f))['params'].items() if k in POINT or k in POINT_NEEDS})
    miss = [k for k in POINT_NEEDS if k not in case]
    if miss:
        raise ValueError('the parameter files give no %s' % ', '.join(miss))
    return dict(POINT, **case)


def point(D, seed, corpus=None, detail=False, half=None, match=False, **case):
    """The generator's sessions at a load point on one engine, as the KV abstract states it, written
    apart from it (brief item 74, the abstract's own counts against this): ARR sessions arriving
    uniformly over [-H, W + M] (~~H 0~~ since 2026-12-27, brief item 97 (b), any H, the history walked in full:
    the reference the abstract's steady-state start, `history_cache_s` and `history_full_s`, is judged against,
    so those two are not read here), ARR = sessions_copy × (H + W + M) ÷ life_s as the abstract's; a request's demand-clock start the latest of its `after`'s ends
    plus their delays (the abstract's lanes, not `replay`'s trigger rule for the corpus: 2026-12-07,
    that rule may make a request wait on another lane's), on a clock where every request takes its
    demand's prefill and its decode, and a request issued when that start is before W + M; the main
    agent's shared prefix the first `mb` blocks of its first prompt, as the abstract's `f0s`; on the engine, a slot, then G1 (waiting in order), then LMCache's
    lookup, then the prefill, one at a time, of its new tokens and of the stored ones found nowhere
    (P3), then the stores, the decode, and the touches. Counts, of the requests whose demand-clock
    start is in [W, W + M): the requests, the tokens recomputed, the loads skipped for G2's room, and
    G3's chunks loaded and stored. With `corpus` (a `Corpus`; brief item 74, step 3), the corpus's
    own sessions (one `half`'s, when given), drawn with replacement and read by ~~`lanes`~~ `trees.tree_lanes`
    (2026-12-19: the helpers in lanes of their own), in place of the generator's (`D` unused); with `detail`, the judged requests' prompt and new chunks, and `per`, a list a request:
    its session, G3 loads, prompt chunks, new chunks, G3 stores, and lookup time. With `match` (brief item 74,
    2026-12-21), each session arrives when the abstract's of its index does at `seed` and takes its tree
    (`abstract_sessions`): the generator's events drawn here, the corpus's its session of that place (the fit's tree
    k is the corpus's session k) as recorded, so the abstract, the generator, and the corpus are judged on the same
    sessions."""
    P = dict(POINT, **case)
    H = P['history_s']                              # the walk's clock starts at -H: W and HWM on it, H + W and H + W + M
    W, HWM = H + P['warmup_s'], H + P['warmup_s'] + P['measured_s']
    ARR = max(1, (P['sessions_copy'] * HWM + P['life_s'] // 2) // P['life_s'])
    unit = P['g1_token_bytes'] * BL if P['g1_token_bytes'] > 0 else P['chunk_bytes'] // P['per']
    win = -(-P['g1_window_bytes'] // unit)
    ct = P['per'] * BL
    g1, lm = G1(P['g1_bytes'] // unit), Lmc(P['g2_bytes'] // P['chunk_bytes'], P['g3_bytes'] // P['chunk_bytes'])
    a_s, b_s, c_s, dec_s = P['prefill_a_ns'] * 1e-9, P['prefill_b_ns'] * 1e-9, P['prefill_c_fs'] * 1e-15, P['decode_ns'] * 1e-9
    R = []
    for s, arrive, fl, sp, pre in point_sessions(D, seed, ARR, HWM, corpus, half, match):
        at = {b: -(1 << 40) - p for p, b in enumerate(sp)}             # keys as ints, packed: the shared prefixes
        at.update({b: -1 - p for p, b in enumerate(pre)})              # negative, a session's own s << 32 | id
        base = len(R)
        idx = {q['id']: base + n for n, (_, q) in enumerate(fl)}
        for n, (g, q) in enumerate(fl):
            keys = array.array('q', [at.get(b, s << 32 | b) for b in q['hash_ids']])
            kept = q['kept']                        # the generator's, as the abstract counts it
            nt = q['in'] - kept * BL
            r = dict(keys=keys, ch=array.array('q', agentx.chunk_ids(keys, q['in'], P['per'], ct)), out=q['out'], kept=kept * BL, s=s,
                     tok=q['in'],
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
    out = dict(form=('point' if corpus is None else 'point.corpus' + ('.' + half if half else '')) + ('.match' if match else ''), seed=seed, sessions=ARR, window=[W - H, HWM - H], issued=0, requests=0, recompute_tokens=0,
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
                r['t3'] = t3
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
                q['seen'] = (len(q['ch']), loaded, now)
                out['requests'] += 1
                out['recompute_tokens'] += rc
                out['g2_no_room'] += int(loaded == 0 and want > 0)
                out['g3_loads'] += loaded
            pfq.append(j)
        if not busy[0] and pfq:
            busy[0] = True
            j = pfq.popleft()
            push(now + R[j]['pf'], 'ft', j)
    if detail:
        per = [[r['s'], r['seen'][1], r['seen'][0], (r['tok'] - r['kept']) / ct, r['t3'], r['seen'][2] - H]
               for r in R if 'seen' in r]
        out.update(prompt_chunks=sum(x[2] for x in per), new_chunks=sum(x[3] for x in per), per=per)
    return out


def w1(a, b):
    """The Wasserstein (earth mover's) distance between two samples' distributions, ∫ |F_a − F_b|."""
    a, b = sorted(a), sorted(b)
    i = j = 0
    d, x = 0.0, None
    while i < len(a) or j < len(b):
        y = min(a[i] if i < len(a) else math.inf, b[j] if j < len(b) else math.inf)
        if x is not None:
            d += abs(i / len(a) - j / len(b)) * (y - x)
        while i < len(a) and a[i] == y:
            i += 1
        while j < len(b) and b[j] == y:
            j += 1
        x = y
    return d


def ks(a, b):
    """The two-sample Kolmogorov–Smirnov statistic D = sup |F_a − F_b| and its asymptotic p-value
    (Numerical Recipes' series). With tens of thousands of requests a side, p rejects differences
    too small to matter, so the tolerance file judges D itself and reports p."""
    a, b = sorted(a), sorted(b)
    i = j = 0
    D = 0.0
    while i < len(a) and j < len(b):
        y = min(a[i], b[j])
        while i < len(a) and a[i] == y:
            i += 1
        while j < len(b) and b[j] == y:
            j += 1
        D = max(D, abs(i / len(a) - j / len(b)))
    D = max(D, abs(i / len(a) - j / len(b)))
    if D == 0:
        return 0.0, 1.0
    en = math.sqrt(len(a) * len(b) / (len(a) + len(b)))
    lam = (en + 0.12 + 0.11 / en) * D
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return D, min(1.0, max(0.0, p))


def _detrend(x):
    n = len(x)
    mt, mx = (n - 1) / 2, sum(x) / n
    v = sum((t - mt) ** 2 for t in range(n))
    k = sum((t - mt) * (y - mx) for t, y in enumerate(x)) / v if v else 0.0
    return [y - mx - k * (t - mt) for t, y in enumerate(x)]


def _slope(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def hurst_av(series):
    """The Hurst exponent by aggregated variance: each series detrended (a load point's window is a
    fill, not a steady state, and a trend fakes long memory), the variance of its means over blocks of
    m falling as m^(2H − 2), m from 1 to a tenth of its length, the series' normalized variances
    averaged. None when no series varies."""
    xs = [_detrend(x) for x in series if len(x) >= 20]
    xs = [x for x in xs if any(x)]
    if not xs:
        return None
    n = min(len(x) for x in xs)
    ms = sorted({max(1, int(round(1.25 ** k))) for k in range(60) if 1.25 ** k <= n / 10})
    lm, lv = [], []
    for m in ms:
        v = 0.0
        for x in xs:
            b = [sum(x[i:i + m]) / m for i in range(0, len(x) - m + 1, m)]
            mu = sum(b) / len(b)
            v += sum((y - mu) ** 2 for y in b) / len(b) / (sum(y * y for y in x) / len(x))
        lm.append(math.log(m))
        lv.append(math.log(v / len(xs)))
    return 1 + _slope(lm, lv) / 2 if len(lm) > 1 else None


def hurst_wavelet(series):
    """The Hurst exponent by Haar wavelets (Abry and Veitch's log-scale diagram): each series
    detrended, the mean square of its detail coefficients at octave j growing as 2^(j(2H − 1)),
    pooled over the series, the octaves with 16 or more coefficients."""
    xs = [_detrend(x) for x in series if len(x) >= 20]
    xs = [x for x in xs if any(x)]
    if not xs:
        return None
    acc = collections.defaultdict(lambda: [0.0, 0])
    for a in xs:
        j = 0
        while len(a) >= 2:
            j += 1
            d = [(a[2 * k] - a[2 * k + 1]) / math.sqrt(2) for k in range(len(a) // 2)]
            a = [(a[2 * k] + a[2 * k + 1]) / math.sqrt(2) for k in range(len(a) // 2)]
            acc[j][0] += sum(v * v for v in d)
            acc[j][1] += len(d)
    js = [j for j in sorted(acc) if acc[j][1] >= 16 and acc[j][0] > 0]
    if len(js) < 2:
        return None
    return (_slope(js, [math.log2(acc[j][0] / acc[j][1]) for j in js]) + 1) / 2


def _lognormal_tail(x, xmin):
    """The lognormal truncated below at xmin fitted by maximum likelihood (a pattern search on the
    sums of ln x and its square, at most 20,000 steps: on a power law's tail the fit runs off towards
    a very wide lognormal): each point's log-likelihood at the fit."""
    lx = [math.log(v) for v in x]
    n, s1, s2, lmin = len(lx), sum(lx), sum(v * v for v in lx), math.log(xmin)

    def ll(mu, sg):
        if sg <= 0:
            return -math.inf
        tail = 0.5 * math.erfc((lmin - mu) / (sg * math.sqrt(2)))
        if tail <= 0:
            return -math.inf
        return -s1 - n * math.log(sg) - 0.5 * n * math.log(2 * math.pi) - (s2 - 2 * mu * s1 + n * mu * mu) / (2 * sg * sg) - n * math.log(tail)
    mu = s1 / n
    sg = max(1e-3, math.sqrt(max(0.0, s2 / n - mu * mu)))
    best, step = ll(mu, sg), [1.0, 0.5]
    for _ in range(20000):
        if step[0] <= 1e-4:
            break
        for dm, ds in ((step[0], 0), (-step[0], 0), (0, step[1]), (0, -step[1])):
            v = ll(mu + dm, sg + ds)
            if v > best:
                best, mu, sg = v, mu + dm, sg + ds
                break
        else:
            step = [step[0] / 2, step[1] / 2]
    tail = 0.5 * math.erfc((lmin - mu) / (sg * math.sqrt(2)))
    return [-v - math.log(sg) - 0.5 * math.log(2 * math.pi) - (v - mu) ** 2 / (2 * sg * sg) - math.log(tail) for v in lx]


def tail_index(xs):
    """A power law's tail fitted by Clauset, Shalizi, and Newman's method (SIAM Review 2009): for each
    candidate x_min (at most 200, spread over the values with 10 or more above them), α = 1 + n /
    Σ ln(x / x_min) by maximum likelihood, the x_min whose KS distance to the fit is least; against a
    lognormal truncated at the same x_min by Vuong's test (`lognormal_r` > 0 favours the power law,
    `lognormal_p` its significance). `alpha` is the density's exponent; the on/off sources' Hurst
    exponent it implies, H = (3 − (α − 1)) / 2 (Willinger et al. 1997, whose α is the survival
    function's), is given when 2 < α < 3."""
    x = sorted(v for v in xs if v > 0)
    cands = sorted(set(x[:max(1, len(x) - 10)]))
    if len(cands) > 200:
        cands = [cands[int(i * (len(cands) - 1) / 199)] for i in range(200)]
    best = None
    for xm in cands:
        t = x[bisect.bisect_left(x, xm):]
        sl = sum(math.log(v / xm) for v in t)
        if sl <= 0:
            continue
        a = 1 + len(t) / sl
        D = max(max(abs(i / len(t) - (1 - (v / xm) ** (1 - a))), abs((i + 1) / len(t) - (1 - (v / xm) ** (1 - a))))
                for i, v in enumerate(t))
        if best is None or D < best[0]:
            best = (D, xm, a, t)
    if best is None:
        return None
    D, xm, a, t = best
    lp = [math.log(a - 1) - math.log(xm) - a * math.log(v / xm) for v in t]
    diff = [p - q for p, q in zip(lp, _lognormal_tail(t, xm))]
    R = sum(diff)
    mu = R / len(diff)
    sd = math.sqrt(sum((d - mu) ** 2 for d in diff) / len(diff))
    p = math.erfc(abs(R) / (sd * math.sqrt(2 * len(diff)))) if sd > 0 else 1.0
    return dict(alpha=a, xmin=xm, ks_d=D, n_tail=len(t), n=len(x), lognormal_r=R, lognormal_p=p,
                h_on_off=(4 - a) / 2 if 2 < a < 3 else None)


def _boot(pairs, B, rng):
    """B bootstrap ratios Σ num / Σ den over `pairs` (num, den) drawn with replacement, sorted."""
    out = []
    for _ in range(B):
        num = den = 0.0
        for _ in range(len(pairs)):
            u, v = pairs[rng.randrange(len(pairs))]
            num += u
            den += v
        out.append(num / den if den else math.nan)
    return sorted(out)


def boot_ratio(pairs, B, rng):
    """The bootstrap's 95 % interval of Σ num / Σ den over sessions."""
    r = _boot(pairs, B, rng)
    return r[int(0.025 * (B - 1))], r[int(0.975 * (B - 1))]


COUNTS = ('requests', 'recompute_tokens', 'g2_no_room', 'g3_loads', 'g3_stores')
PER_FIELD = dict(loads=1, prompt_chunks=2, new_chunks=3, stores=4, g3_loads=1, g3_stores=4)


def abstract_row(dry, instances, seed, per, window):
    """`aeiou dry-run`'s judged counts (its output `dry`) and its `ttft` instances (`--instances`
    with `--instance-let` of `len`, `kept`, and `l3` under each lane's prefix, `m_`, `ys_`, ...) as a row of `point
    --detail`'s shape: a request's session, G3 loads, prompt chunks, new chunks, G3 stores (not in
    an instance: None), and its start."""
    t = open(dry).read()
    row = dict(form='abstract', seed=seed, window=list(window))
    for k in COUNTS:
        m = re.search(r'^count %s: \d+ from time zero, (\d+) in the judged window' % k, t, re.M)
        if not m:
            raise ValueError('%s: no count %s in the judged window' % (dry, k))
        row[k] = int(m.group(1))
    rows = []
    for line in open(instances):
        d = json.loads(line)
        if d['measure'] != 'ttft':
            continue
        v = d['values']
        # a lane's instance holds the values of the lanes it is nested in too; its own have the longest prefix
        p = max((k[:-3] for k, x in v.items() if k.endswith('len') and x is not None), key=len)
        rows.append([d['indices']['sess'], v[p + 'l3'], v[p + 'len'] // per, (v[p + 'len'] - v[p + 'kept']) / per, None,
                     d['start_ns'] / 1e9])
    row.update(prompt_chunks=sum(x[2] for x in rows), new_chunks=sum(x[3] for x in rows), per=rows)
    return row


def _series(row, field):
    W, HWM = row['window']
    x = [0.0] * int(HWM - W)
    for r in row['per']:
        if r[field] is None:
            return None
        k = int(r[5] - W)
        if 0 <= k < len(x):
            x[k] += r[field]
    return x


def none_of(link, m, has):
    """The verdict's words on a reference that has none of `m`; `has`, whether the side judged by it has any."""
    verb = {'loads': 'loads', 'stores': 'stores'}.get(m.removeprefix('g3_'))
    none = '%s nothing%s' % (verb, ' from G3' if verb == 'loads' else ' in G3') if verb else 'has no %s' % m
    return '%s %s, and %s %s' % (link['b'], none, link['a'], 'does' if has else '%s nothing' % verb if verb else 'has none')


def judge(tol, sides, boots=1000):
    """The tolerance file `tol` (`aeiou_point_tolerances: 1`) over each side's rows (`point --detail`'s
    or `abstract_row`'s, one a seed). A link compares side `a` with its reference `b`: a count by its
    mean per seed, divided by the demand it names (`per`: `prompt_chunks`, `new_chunks`, or none), within
    `band`, `sd` k (k standard deviations of the reference's seeds, brief item 74's reads) or `pct`
    (brief item 74's writes); beside it two standard errors of the difference and the bootstrap's 95 %
    interval over sessions, of that same number. A per-request distribution (`loads`, `stores`), pooled over the seeds,
    within `w1_rel` (the Wasserstein distance over the reference's mean) and `ks_d` (the KS statistic;
    p is reported, too eager at these sample sizes to judge by). Reported, not judged: the Hurst
    exponent of each side's chunk loads and stores a second in the window. A reference that has none of a number (it
    loads nothing from G3) has no ratio to judge by: the side is ok when it has none either and OUTSIDE when it has any,
    whatever the band, and the verdict's `note` says so; a reference some of whose bootstrap draws have none has no
    interval. A side holding a seed twice is
    refused, and so are the two of a link whose windows differ in length, or whose seeds do when both hold the
    abstract's sessions (`point --match`, `abstract_row`) (2026-12-30)."""
    for name, rows in sides.items():
        seeds = collections.Counter(r['seed'] for r in rows)
        twice = [s for s, n in seeds.items() if n > 1]
        if twice:
            raise ValueError('side %s holds seed %s more than once' % (name, twice[0]))
        if len(seeds) < tol['seeds']:
            raise ValueError('side %s has %d seeds, the tolerance file asks for %d or more' % (name, len(seeds), tol['seeds']))
    matched = lambda rows: all(r['form'] == 'abstract' or r['form'].endswith('.match') for r in rows)
    for L in tol['links']:
        A, B = sides[L['a']], sides[L['b']]
        if len({r['window'][1] - r['window'][0] for r in A + B}) > 1:
            raise ValueError('%s: the rows of %s and %s do not have one length of judged window' % (L['name'], L['a'], L['b']))
        if matched(A + B) and {r['seed'] for r in A} != {r['seed'] for r in B}:
            raise ValueError('%s: %s and %s hold the same sessions at a seed, and not the same seeds' % (L['name'], L['a'], L['b']))
    rng = random.Random(74)
    out = dict(case=tol['case'], claim=tol['claim'], limit=tol['limit'], links=[], ok=True)
    for L in tol['links']:
        A, B = sides[L['a']], sides[L['b']]
        lk = dict(name=L['name'], a=L['a'], b=L['b'], counts={}, per_request={}, ok=True)
        for m, spec in L.get('counts', {}).items():
            den = spec.get('per')
            va = [r[m] / r[den] if den else r[m] for r in A]
            vb = [r[m] / r[den] if den else r[m] for r in B]
            ma, mb, sd = statistics.mean(va), statistics.mean(vb), statistics.stdev(vb)
            rel = (ma - mb) / mb if mb else None
            band = spec['band']
            ok = not ma if not mb else abs(ma - mb) <= band['sd'] * sd if 'sd' in band else abs(rel) <= band['pct'] / 100
            c = dict(a=ma, b=mb, sd_b=sd, rel=rel, two_se=2 * math.sqrt(statistics.variance(va) / len(va) + statistics.variance(vb) / len(vb)),
                     band=band, ok=ok, boot=None)
            if not mb:
                c['note'] = none_of(L, m, ma)
            f = PER_FIELD[m] if m in PER_FIELD else None
            if f is not None and all(x[f] is not None for r in A + B for x in r['per']):
                def pairs(rows):
                    acc = collections.defaultdict(lambda: [0.0, 0.0])
                    for r in rows:
                        for x in r['per']:
                            k = acc[r['seed'], x[0]]
                            k[0] += x[f]
                            k[1] += x[PER_FIELD[den]] if den else 0.0
                    # a count by no demand is judged by its mean a seed, so each draw is divided by the seeds, not by
                    # its sessions (until 2026-12-30: a side of more, smaller sessions read low)
                    return [(u, v if den else len(rows) / len(acc)) for u, v in acc.values()]
                ba, bb = _boot(pairs(A), boots, rng), _boot(pairs(B), boots, rng)
                if 0 not in bb:
                    rr = sorted(x / y - 1 for x, y in zip(ba, rng.sample(bb, len(bb))))
                    c['boot'] = [rr[int(0.025 * (boots - 1))], rr[int(0.975 * (boots - 1))]]
                elif mb:
                    c['note'] = 'no bootstrap interval: a draw of the reference has none'
            lk['counts'][m] = c
            lk['ok'] &= ok
        for m, spec in L.get('per_request', {}).items():
            f = PER_FIELD[m]
            xa = [x[f] for r in A for x in r['per']]
            xb = [x[f] for r in B for x in r['per']]
            if any(v is None for v in xa + xb):
                raise ValueError('%s: %s is not a per-request field of both sides' % (L['name'], m))
            d = w1(xa, xb)
            mb = statistics.mean(xb)
            D, p = ks(xa, xb)
            rel = d / mb if mb else None if d else 0.0
            ok = rel is not None and rel <= spec['w1_rel'] and D <= spec['ks_d']
            lk['per_request'][m] = dict(w1=d, w1_rel=rel, ks_d=D, ks_p=p, spec=spec, ok=ok)
            if not mb:
                lk['per_request'][m]['note'] = none_of(L, m, d)
            lk['ok'] &= ok
        out['links'].append(lk)
        out['ok'] &= lk['ok']
    out['hurst'] = {}
    for name, rows in sides.items():
        h = {}
        for m, f in (('loads', 1), ('stores', 4)):
            ss = [_series(r, f) for r in rows]
            if all(x is not None for x in ss):
                h[m] = dict(av=hurst_av(ss), wavelet=hurst_wavelet(ss))
        out['hurst'][name] = h
    return out


def report(v):
    """`judge`'s verdict as text."""
    f = lambda x: 'n/a' if x is None else '%.3f' % x
    lines = ['%s: %s' % (v['case'], 'ok' if v['ok'] else 'OUTSIDE'), 'claim: ' + v['claim'], 'limit: ' + v['limit']]
    for lk in v['links']:
        lines.append('%s (%s against %s): %s' % (lk['name'], lk['a'], lk['b'], 'ok' if lk['ok'] else 'OUTSIDE'))
        for m, c in lk['counts'].items():
            if not c['b']:
                lines.append('  %-16s %.6g against 0: %s: %s' % (m, c['a'], c['note'], 'ok' if c['ok'] else 'OUTSIDE'))
                continue
            band = '%g sd' % c['band']['sd'] if 'sd' in c['band'] else '%g %%' % c['band']['pct']
            boot = ', ' + c['note'] if 'note' in c else '' if c['boot'] is None else ', bootstrap [%+.1f %%, %+.1f %%]' % (100 * c['boot'][0], 100 * c['boot'][1])
            lines.append('  %-16s %.6g against %.6g (sd %.3g): %+.1f %% +- %.1f %%%s; band %s: %s' % (
                m, c['a'], c['b'], c['sd_b'], 100 * c['rel'], 100 * c['two_se'] / c['b'] if c['b'] else math.nan, boot, band,
                'ok' if c['ok'] else 'OUTSIDE'))
        for m, c in lk['per_request'].items():
            if 'note' in c:
                lines.append('  %-16s W1 %.4g: %s: %s' % (m + ' a request', c['w1'], c['note'], 'ok' if c['ok'] else 'OUTSIDE'))
                continue
            lines.append('  %-16s W1 %.4g (%.1f %% of the mean, at most %g %%), KS D %.4f (at most %g, p %.2g): %s' % (
                m + ' a request', c['w1'], 100 * c['w1_rel'], 100 * c['spec']['w1_rel'], c['ks_d'], c['spec']['ks_d'], c['ks_p'],
                'ok' if c['ok'] else 'OUTSIDE'))
    for name, h in v['hurst'].items():
        lines.append('Hurst (reported), %s: %s' % (name, '; '.join('%s av %s wavelet %s' % (m, f(x['av']), f(x['wavelet'])) for m, x in h.items())))
    return '\n'.join(lines)


def session_lengths(fl):
    """A session's length, from its first request to its last's end."""
    return max(q['t'] + q.get('api_time', 0.0) for _, q in fl) - min(q['t'] for _, q in fl)


def _job(a):
    corpus, main_prefix, kw = a
    fit = kw.pop('fit', None)
    return replay(Corpus(corpus, main_prefix), fit=load_fit(fit) if fit else None, **kw)


def check(a, whose):
    """The rerun's grid, each case a line of `a.out` as it finishes; `whose` the main prefix is."""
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
    print('heldout.py: ' + Corpus(a.corpus, a.main_prefix, whose).said, file=sys.stderr)
    with open(a.out, 'w') as out, multiprocessing.Pool(a.jobs) as p:
        for row in p.imap_unordered(_job, [(a.corpus, a.main_prefix, j) for j in jobs]):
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
    who = pt.add_mutually_exclusive_group(required=True)
    who.add_argument('--fit', help="the generator's fit, `trees.py fit`'s file or `agentx.py sessions`'s")
    who.add_argument('--trace', help="the corpus's common prompt trace, its own sessions read by `trees.tree_lanes`")
    pt.add_argument('--half', choices=['even', 'odd'], help="one half of the trace's sessions")
    pt.add_argument('--params', nargs='+', required=True, help="the case's parameter files, the load point's values")
    pt.add_argument('--match', action='store_true', help="the KV abstract's sessions at --seed, each its arrival and tree (the corpus's session of that place)")
    pt.add_argument('--seed', type=int, required=True)
    pt.add_argument('--detail', action='store_true', help="each judged request's numbers, for `judge`")
    for p in (r, c, pt):
        p.add_argument('--main-prefix', type=agentx.count_of_blocks, metavar='BLOCKS', help="the blocks of 64 tokens every session's first prompt shares, 0 for none (511 for the AgentX corpus), as `trees.py fit` was given; "
                       "required for the corpus's own sessions, else the fit's")
    ar = sub.add_parser('abstract-row')
    ar.add_argument('--dry', required=True, help="`aeiou dry-run`'s output")
    ar.add_argument('--instances', required=True, help="its --instances file, with --instance-let of each lane's len, kept, l3 (m_len, ys_len, ...)")
    ar.add_argument('--seed', type=int, required=True)
    ar.add_argument('--per', type=int, default=4, help='blocks a chunk')
    ar.add_argument('--window', required=True, help='W,W+M in seconds')
    jg = sub.add_parser('judge')
    jg.add_argument('tolerances', help='the tolerance file, aeiou_point_tolerances: 1')
    jg.add_argument('--side', action='append', required=True, metavar='NAME=ROWS', help="a side's rows, one a seed (JSON lines)")
    jg.add_argument('--boots', type=int, default=1000)
    jg.add_argument('-o', '--out', help='the verdict as JSON')
    tl = sub.add_parser('tail')
    tl.add_argument('corpus')
    tl.add_argument('--fit', required=True)
    tl.add_argument('--sessions', type=int, default=2000, help="the generator's sessions")
    s = sub.add_parser('summary')
    s.add_argument('rows', nargs='+')
    a = ap.parse_args(argv)
    if a.what == 'summary':
        return summary(a.rows)
    whose = 'given'
    if a.what in ('replay', 'check') and a.main_prefix is None:
        made = sorted({fit_prefix(load_fit(f)) for f in ([a.fit] if a.what == 'replay' else [a.even, a.odd, a.whole]) if f})
        if len(made) > 1:
            c.error('the fits were made with main prefixes of %s blocks: fit them again with one --main-prefix' % ' and '.join(map(str, made)))
        elif made:
            a.main_prefix, whose = made[0], "the fit's"
        else:
            a.main_prefix = agentx.unstated(r, sessions_of(a.corpus), argv)
    if a.what == 'check':
        return check(a, whose)
    if a.what == 'abstract-row':
        return print(json.dumps(abstract_row(a.dry, a.instances, a.seed, a.per, [float(x) for x in a.window.split(',')])))
    if a.what == 'judge':
        sides = {}
        for x in a.side:
            name, _, path = x.partition('=')
            sides[name] = [json.loads(line) for line in open(path)]
        try:
            v = judge(json.load(open(a.tolerances)), sides, a.boots)
        except ValueError as e:
            ap.error('judge: %s' % e)
        if a.out:
            json.dump(v, open(a.out, 'w'), indent=1)
        print(report(v))
        return 0 if v['ok'] else 1
    if a.what == 'tail':
        c = Corpus(a.corpus, 0)                          # lengths in time: no block is looked at
        fit = load_fit(a.fit)
        lc = [session_lengths(c.session(i)[0]) for i in range(len(c.off))]
        lg = [session_lengths(generate(fit, s)[0]) for s in range(a.sessions)]
        return print(json.dumps(dict(corpus=tail_index(lc), generator=tail_index(lg))))
    if a.what == 'point':
        try:
            case = case_params(a.params)
        except ValueError as e:
            ap.error('point: %s' % e)
        if a.half and not a.trace:
            ap.error("point: --half is of a --trace's sessions")
        if a.match and a.half:
            ap.error("point: --match takes every session, the abstract's places, not a --half")
        if a.main_prefix is not None and not a.trace:
            ap.error("point: --main-prefix is of a --trace's sessions; a fit holds its own")
        if a.trace:
            corpus = Corpus(a.trace, agentx.unstated(pt, sessions_of(a.trace), argv) if a.main_prefix is None else a.main_prefix)
            print('heldout.py: ' + corpus.said, file=sys.stderr)
            return print(json.dumps(point(None, a.seed, corpus=corpus, detail=a.detail, half=a.half, match=a.match, **case)))
        fit = load_fit(a.fit)
        if a.match and 'aeiou_session_trees' not in fit:
            ap.error("point: --match needs a fit of trees (`trees.py fit`), its tree k the corpus's session k")
        return print(json.dumps(point(fit, a.seed, detail=a.detail, match=a.match, **case)))
    fit = load_fit(a.fit) if a.fit else None
    form = 'gen.' + os.path.basename(a.fit) if a.fit else 'table.' + (a.half or 'all')
    corpus = Corpus(a.corpus, a.main_prefix, whose)
    print('heldout.py: ' + corpus.said, file=sys.stderr)
    row = replay(corpus, a.seed, a.streams, a.slots, [-1 if x == 'none' else int(x) for x in a.pools.split(',')], a.ramp, fit, a.half, form)
    print(json.dumps(row))


if __name__ == '__main__':
    sys.exit(main())
