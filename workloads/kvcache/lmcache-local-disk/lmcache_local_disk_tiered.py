"""ABSTRACTS.md §8: KV-cache serving, the cache hierarchy modelled (contract 0.20; brief items 71, 72,
75; DESIGN_REVIEW.md §3.99, the notes "Tier names", "Contract 0.19 proposed" and its addendum "Built",
"The run side of timelines").

One engine (vLLM with LMCache 0.5.5) serving agentic-coding sessions, each a timeline lane of its
main agent and its sub-agents, from the session generator fitted to the AgentX corpus
(`kit/agentx.py sessions`, `kit/sessions.fit.json`, the scratch's `gen6`: planned-time order).
Every request takes one of `slots` (first come first, waiting in planned time), then holds its
prompt and its reply's blocks, and its window of the local layers, in G1, vLLM's KV pool in HBM (a held tier, freed least recently first
and a request's tail first, `full: wait`). LMCache's multi-process server then looks the prompt up
in G2 (host DRAM) from its start and, past G2's hit, in its L2 adapter G3 (node-local NVMe, the
directory under test); the hit is the leading run G2 or G3 holds, and every chunk of it G2 lacks
is loaded from G3, whatever the GPU holds, all of them when G2 has room and none when it has not;
the chunks past the hit are stored in G2 (a planned drop when G2 is full), and in G3 those G2
newly took that G3 lacks, a file written for each on one of the adapter's `store_lanes` workers
(contract 0.20's `submit`; the unfinished writes' bytes held in G2, the workers' staging); at a
request's end every chunk of its prompt is touched in G2. G2 and G3 evict as LMCache 0.5.5 does:
every second, at 0.8 of the capacity, 20 % of the keys (at least one), least recently touched
first and a request's tail first; a G3 victim's file is unlinked on `evict_lanes` eviction lanes.

The calls on a chunk file are those of the server's `fs_native` adapter, the mechanism's target
(brief item 70), captured 2026-11-22 with two adapters (item 74, `kit/captures/agentx-mp/`): a
store is `NAME.tmp` opened `O_WRONLY|O_CREAT|O_TRUNC`, one write, close, and a `rename` to
`NAME.data`, never of a chunk the adapter holds; a load is open, one read, close; a lookup is a
`stat` of every key past G2's hit, in the request's span `lookup`, and a store stats each chunk
first. The lookup's stats and the loads are on the adapter's workers, the request's spans waiting
for them (contract 0.26's joined `submit`), the loads in a span `load` of their own, submitted
only once the lookup has answered (the server's load phase, its source read 2026-11-23); its
unlinks stay on eviction lanes of their own, where a run times each batch. The lookup is written
from sets (contract 0.28), and each of G1 to G4 is a cache of its own, one layer, G2's room the
expression `used` of it (contract 0.29; one cache `lm` with G2 to G4 its tiers, and another for
G1, until then: the same plan, the fingerprints unchanged). The second abstract, `_g4`, is the same with a second adapter, G4, on
shared storage: one code path, the list of adapters the difference.

An instance of the actor is a node (brief items 84 and 85, 2026-12-01; DESIGN_REVIEW.md §3.100, the
notes "Item 84's contract: designed and approved", "Item 85: replicas, designed and approved", and
"Item 85's stage B: the nodes and the rank files built"): the copies of the model are the replicas,
an engine `tp × pp` GPUs, `max(1, gpus_node div (tp × pp))` engines a node, contiguous, and the
nodes as many as they fill; copy c serves sessions `c × sessions_copy` to its next `sessions_copy
− 1`, each keyed by its global id, so a session's demand is the same however the copies are spread.
A node holds its engines (G1, slots) and its `servers_node` LMCache servers (G2, a G3 directory of
its own, the books of G4); an engine larger than a node is one instance, a server on each node it
spans. A chunk is a file a KV rank, `tp × pp` of them (`pp` alone under `mla`), `chunk_bytes`
divided among them, named by the rank, every call on a chunk issued for each; a chunk's rank files
are counted, stored, and evicted together, a stated assumption.

Until 2026-11-23 this abstract had the in-process connector's calls (Python's `open` around one
`read` or `write`, or the `O_DIRECT` path, traced 2026-10-02 and 2026-11-05, the captures in
`kit/captures/`), read G3's hits from the chunk the GPU held on, on the request's lane, and
rewrote a chunk G3 held; in that form its tiers were held request by request and unlink by
unlink to LMCache's own `LRUEvictionPolicy` (DESIGN_REVIEW.md §3.99, addendum "Built", seven
configurations), which is the in-process policy and is not held again for this form. A server
with one adapter has not been captured: the adapter's calls are the captured ones, that one
adapter behaves as each of two is read from the source. No `direct` parameter: `fs_native`'s own
`O_DIRECT` option is not traced.

`aeiou run` runs it since brief item 72 (7) (2026-11-13/14); its case is `unsettled`.

A load point (brief item 83 (i)'s stage 4, contract 0.37; DESIGN_REVIEW.md §3.100, the note "Load
points and the SLA, under debate", P1 to P7, and "Stage 4's points"): the timeline's `window`, W
(`warmup_s`) and M (`measured_s`) on the demand clock, and H (`history_s`; the state at time zero,
each tier's files as the history leaves them, made by `aeiou datagen` since stage 5, the cases at 0
until H is chosen); sessions arrive uniformly over [-H, W + M], `sessions_copy × (H + W + M) ÷
life_s` a copy, so that about `sessions_copy` are alive at W (`life_s` the mean of min(L, H + W) of a
session's length L, `kit/agentx.py life`); no step whose demand-clock start is at or past W + M is
issued (a `cond` on `demand_now`). A session is turns of steps: a step one model request and the gap
after it, a tool's time, or at a turn's end the human's think time, ~~the steps a turn drawn when a
turn starts~~ which of them and how long drawn by the band of the step's prompt (item 83 (e),
2026-12-05; `kit/gaps.py`'s classifier on the corpus's gaps). A request's compute (P3): prefill of
the tokens it adds, a + b·n + c·n·(p + n/2) at their position p, and decode of its reply, `out ×
decode_ns`, the demand; prefill of its stored tokens that neither G1 nor LMCache found, past the
longest prefix found, the `recompute`, which follows the run; one prefill at a time an engine (its
`prefill` resource, 2026-12-04). Its time to first token is the measured
group `ttft` (and `ttft_main` or `ttft_sub` within it): the slot and G1's wait (`admit`), the lookup,
the loads, and the prefill with its wait for the engine; LMCache's touches and stores follow it, the decode after them. The
constants are interim (`compute_interim`), from a roofline until a capture calibrates them.
"""
import functools
import json
import pathlib

from aeiou import (
    cache, cached, cat, ceil_div, chunk_key, chunk_keys, demand_now, draw, empirical, fresh, gpu_id, max_,
    member, min_, prefix, quantile, quantile_at, seq_len, shared, timed, uniform, victim, when,
    Workload,
)
from aeiou.builder import ArrayRef

HERE = pathlib.Path(__file__).resolve().parent
FIT = json.loads((HERE / "kit" / "sessions.fit.json").read_text())
G, CL = FIT['glob'], FIT['classes']
NC, NG = len(CL), len(G['grid'])
S = 1_000_000                                   # fixed point
BL = 64                                         # the corpus's block of tokens
FR = 1 << 16                                    # the uniform point inside a segment
widths = [G['grid'][i + 1] - G['grid'][i] for i in range(NG - 1)]
LANES, MEMBERS = 1 << 32, 1 << 12                 # a lane's timeline group: session, then batch + 1, then member
E, O, F, T, Dk, C, M, FS, FB, NONE = range(10)  # step kinds (agentx.py sessions), then after a fresh prompt (smaller, bigger)
KC = dict(E=E, O=O, F=F, T=T, D=Dk, C=C, M=M)

def _tables():
    """The fit's quantile tables, one row a table on the fit's grid, and each table's offset; the
    main agent's gap tables a row a band of the prompt before it (`b.think`, `b.tool`)."""
    rows_all, at = [], {}

    def put(table, rows):
        at[table] = len(rows_all)
        for row in rows:
            assert len(row) == NG
            rows_all.extend(round(x * S) for x in row)
    for gk, gv in G.items():
        if isinstance(gv, list) and len(gv) == NG and gk != 'grid':
            put('g.' + gk, [gv])
    put('b.think', G['think_band'])
    put('b.tool', G['tool_band'])
    for agent in ('main', 'sub'):
        for ak, av in CL[0][agent].items():
            if isinstance(av, list):
                put('%s.%s' % (agent, ak), [c[agent][ak] for c in CL])
    return rows_all, at


tab, off = _tables()
# a class's per-session draws as its values, one drawn uniformly (item 83 (e), 2026-12-05): `vals`
# holds them, fixed point, and table t of class c starts at vo[t × NC + c] and has vn[t × NC + c]
VK = ('sp', 't2')         # ~~'dfrom'~~: a compaction's threshold retired for the prefix breaks, 2026-12-08; ~~'n_main', 'n_batch'~~ a session's row's, 2026-12-09
vals, vo, vn = [], [], []
for _k in VK:
    for _c in CL:
        vo.append(len(vals))
        vn.append(len(_c[_k]['values']))
        vals.extend(round(x * S) for x in _c[_k]['values'])
# a class's sessions, one drawn whole (brief item 74, 2026-12-09; `agentx.py sessions`' `sess`): a row of
# SW, [n_main, has_sub, n_batch, sp, fo, fg], its pace `fo` (a reply's tokens) and `fg` (a gap's seconds)
# fixed point × SV; class c's rows start at row so[c] and are sn[c]
SW, SV = 6, 1000
sv, so, sn = [], [], []
for _c in CL:
    so.append(len(sv) // SW)
    sn.append(len(_c['sess']))
    for _r in _c['sess']:
        sv.extend([int(_r[0]), int(_r[1]), int(_r[2]), int(_r[3]), round(_r[4] * SV), round(_r[5] * SV)])
# the main agent's prefix breaks (brief item 74, 2026-12-08; `agentx.py sessions`' `brk`): their values,
# the corpus's, one drawn uniformly, fixed point; table t starts at bo[t] and has bn[t]
BRK = G['brk']
BK = ('depth_cut', 'depth_resend', 'depth_grow', 'cut_new', 'resend', 'grow_to')
bv, bo, bn = [], [], []
for _k in BK:
    bo.append(len(bv))
    bn.append(len(BRK[_k]['values']))
    bv.extend(round(x * S) for x in BRK[_k]['values'])

def shape(name, doc, g4):
    w = Workload(name, doc=doc)
    P = w.P
    # A case gives the values with no default (DESIGN_REVIEW.md §3.78): the model's (chunk_bytes), the
    # WG's tier sizes (g1_bytes, g2_bytes, g3_bytes; §3.99 note "Tier names"), and the load's (sessions,
    # warmup_s, measured_s, slots) and the accelerator × model compute constants. The fit's tables are the generator's defaults (agentx.py sessions on the AgentX corpus).
    w.param("sessions_copy", kind=int, unit="count", doc="sessions a copy (an engine, a replica) serves; copy c serves sessions "
            "c × sessions_copy to its next sessions_copy − 1, so the run's are sessions_copy × replicas [load]")
    # a node's timeline (brief item 84, DESIGN_REVIEW.md §3.100, the notes "A node's timeline, the tiers' scope
    # by naming, and what an engine is" and "Item 84's contract: designed and approved"): an instance of the actor
    # is a node, its engines (copies of the model) and its LMCache servers; since brief item 85's stage B (the note
    # "Item 85: replicas, designed and approved", E4) the copies are the replicas, max(1, gpus_node div (tp × pp))
    # of them a node, contiguous, and the nodes as many as they fill, the last perhaps short
    w.param("gpus_node", kind=int, unit="count", doc="GPUs a node, the accelerator fragment's (8 for HGX) [system]")
    w.param("servers_node", 1, unit="count", doc="LMCache servers a node when an engine fits a node, each with its G2, its G3 "
            "directory, and its books of G4; engine e on server e mod servers_node; an engine larger than a node has a "
            "server on each node it spans [WG]")
    # a chunk is a file a KV rank (E5; LMCache 0.5.5 keys an object by its kv_rank): tp × pp ranks, pp alone under MLA,
    # whose KV is not split by head; a chunk's rank files counted, stored, and evicted together, a stated assumption
    w.param("mla", 0, unit="count", doc="1 when the model's attention is MLA, its KV split by pp alone [model]")
    # a load point (stage 4, points (5) and (6)): the window on the demand clock, and the arrivals that keep
    # about sessions_copy sessions alive at W
    w.param("history_s", 0, unit="count", doc="seconds: H, the history the lanes start at -H for; G3's and G4's files at "
            "time zero are what it leaves, made by `aeiou datagen` (brief item 59; item 83 (i), stage 5) [WG]")
    w.param("warmup_s", kind=int, unit="count", doc="seconds: W, the warm-up on the demand clock before the judged window [WG]")
    w.param("measured_s", kind=int, unit="count", doc="seconds: M, the judged window [W, W + M] on the demand clock; no step "
            "whose demand-clock start is at or past W + M is issued [WG]")
    w.param("life_s", kind=int, unit="count", doc="seconds: E[min(L, H + W)], L a session's length on the demand clock "
            "(kit/agentx.py life); a copy's sessions are sessions_copy × (H + W + M) ÷ life_s [load, fitted]")
    # a request's compute (P3): prefill a + b·n + c·n·(p + n/2) of n tokens at position p, decode a fixed time a token
    w.param("prefill_a_ns", kind=int, unit="ns", doc="prefill's fixed time a request, a [accelerator × model]")
    w.param("prefill_b_ns", kind=int, unit="ns", doc="prefill's time a token, b [accelerator × model]")
    w.param("prefill_c_fs", kind=int, unit="count", doc="femtoseconds: prefill's attention time a token per token of context, c "
            "[accelerator × model]")
    w.param("decode_ns", kind=int, unit="ns", doc="decode's time a token at the design batch, every slot busy [accelerator × model]")
    w.param("compute_interim", kind=int, unit="count", doc="1 when the compute constants are interim (a roofline, not a capture) "
            "[accelerator × model]")
    w.param("slots", kind=int, unit="count", doc="an engine's request slots (vLLM's max_num_seqs) [config: engine]")
    w.param("chunk_bytes", kind=int, unit="bytes",
            doc="the model's KV bytes per token × 256, LMCache's chunk; a file is exactly this, no header (traced)")
    w.param("per", 4, unit="count", doc="the corpus's 64-token blocks a chunk (LMCache's chunk_size 256)")
    w.param("g1_bytes", kind=int, unit="bytes", doc="G1: vLLM's KV pool in HBM, the engine's GPUs' memory less the model's weights [WG]")
    # G1 under vLLM's hybrid allocator (E6, the user's "Hybrid, in tokens", 2026-12-01): a model with windowed layers
    # keeps every token only of its full-attention layers, and of the others a window a running request
    w.param("g1_token_bytes", 0, unit="bytes", doc="the KV bytes a token G1 keeps for every token of a request, its "
            "full-attention layers'; 0 when every layer is, chunk_bytes / (per × 64) [model]")
    w.param("max_model_len", 0, unit="tokens", doc="vLLM's max_model_len, the longest request an engine takes; read by a "
            "case's startup check, G1 holding one such request, and by its check that `cap` is within it; 0 when unstated [model]")
    w.param("g1_window_bytes", 0, unit="bytes", doc="the KV bytes a running request holds in G1 of its windowed layers "
            "(the window's tokens × those layers' bytes a token), set aside for each slot [model]")
    w.param("g2_bytes", kind=int, unit="bytes", doc="G2: LMCache's L1 in host DRAM (--l1-size-gb) [WG]")
    w.param("g3_bytes", kind=int, unit="bytes", doc="G3: LMCache's L2 on node-local NVMe, the directory under test [WG]")
    if g4:
        w.param("g4_bytes", kind=int, unit="bytes", doc="G4: LMCache's second L2, on shared storage, a directory under test of its own [WG]")
        w.param("unlink_retry", 1, unit="count", doc="1 when an evicted G4 chunk whose unlink found its file gone stays counted and "
                "is unlinked again at every pass, as LMCache 0.5.5 does on a shared directory; 0 for a version that mends it [WG]")
    w.param("evict_lanes", 4, unit="count", doc="LMCache's delete workers (the connector's num_workers, 4 in 0.5.5)")
    w.param("store_lanes", 4, unit="count", doc="LMCache's store workers: a chunk's write queued to them, the forward step waiting only "
            "for its copy to host memory (0.5.5's local-disk path, read 2026-11-09, DESIGN_REVIEW.md §3.99 item 13 (4))")
    w.param("tab", tab, doc="[load, fitted] the fit's quantile tables, fixed point × 1e6, one row a table on the fit's grid")
    w.param("vals", vals, doc="[load, fitted] a class's per-session draws, its values, fixed point × 1e6")
    w.param("vo", vo, doc="[load, fitted] where table t of class c starts in vals, at t × classes + c")
    w.param("vn", vn, doc="[load, fitted] how many values table t of class c has, at t × classes + c")
    w.param("band_edges", G['band_edges'], unit="tokens", doc="[load, fitted] the bands of the prompt before a main-agent gap")
    w.param("p_human", [round(x * S) for x in G['p_human_band']], doc="[load, fitted] a main-agent gap is a human's, by band")
    w.param("prof", [round(x * S) for x in G['prof']], doc="[load, fitted] the main agent's growth by tenth of its session")
    w.param("sv", sv, doc="[load, fitted] a class's sessions, a row of 6 each: main requests, has sub-agents, batches, their shared "
            "prefix in blocks (0: drawn from `sp`), and its pace, a reply's mean tokens and a gap's geometric mean in seconds, × 1000")
    w.param("so", so, doc="[load, fitted] the row class c's sessions start at in sv")
    w.param("sn", sn, doc="[load, fitted] how many sessions class c has in sv")
    w.param("pos_edges", G['pos_edges'], unit="count", doc="[load, fitted] the main agent's request positions, from 1, its opening is fitted by")
    w.param("prof_out", [round(x * S) for x in G['prof_out']], doc="[load, fitted] a main reply against its session's mean, by position")
    w.param("prof_gap", [round(x * S) for x in G['prof_gap']], doc="[load, fitted] a main gap against its session's, by the position of the request after it")
    w.param("p_sync_size", [round(x * S) for x in G['p_sync_size']], doc="[load, fitted] a batch is synchronous, by its size 1 to 6 and more")
    w.param("brk_edges", BRK['edges'], unit="tokens", doc="[load, fitted] the bands of the prompt before a main-agent prefix break")
    for bk in ('cut', 'resend', 'grow'):
        w.param("brk_" + bk, [round(x * S) for x in BRK['h_' + bk]],
                doc="[load, fitted] a main-agent request from the third breaks its prefix as a %s, by band" % {'cut': 'cut (a summary)', 'resend': 're-send (the context again)', 'grow': 'grow'}[bk])
    w.param("bv", bv, doc="[load, fitted] the prefix breaks' values, fixed point × 1e6: depths, a cut's new tokens, a re-send's ratio, a grow's size")
    w.param("bo", bo, doc="[load, fitted] where break table t starts in bv: " + ", ".join(BK))
    w.param("bn", bn, doc="[load, fitted] how many values break table t has")
    w.param("p_d_small", [round(c['main']['p_D_small'] * S) for c in CL], doc="[load, fitted] a deep cut of a small tip, by class")
    for pname in ('p_has_sp', 'p_ext_full'):
        w.param(pname, round(G[pname] * S), doc="[load, fitted]")
    w.param("cap", G['cap'], unit="tokens", doc="[load, fitted] the longest prompt: the main agent's context at it is cut when nothing else breaks it, a sub-agent's cut deep")
    w.param("mb", G['mb'], unit="count", doc="[load, fitted] the main agent's shared prefix in blocks")
    w.param("cls", empirical(list(range(NC)), [c['weight'] for c in CL]), doc="[load, fitted] a session's class")
    for agent in ('main', 'sub'):
        for ci, cl in enumerate(CL):
            steps = {sk: sv for sk, sv in cl[agent]['steps'].items() if not (agent == 'main' and sk == 'D')}
            w.param("k_%s%d" % (agent, ci), empirical([KC[sk] for sk in steps], list(steps.values())), doc="[load, fitted] step kinds")
    for after, kinds in G['afterF'].items():
        w.param("k_" + after.lower(), empirical([KC[x] for x in kinds], list(kinds.values())), doc="[load, fitted] step kinds after a fresh prompt")

    # the capacities, in the tiers' units: G1 in blocks, G2 and G3 in chunks
    # the engine's shape (E4, E5): its GPUs, its KV ranks, the copies a node, the nodes, the nodes an engine spans
    # (1 when it fits one), and a node's servers; each server holds its nodes' ranks' share of a chunk, 1/SPAN
    EG = P.tp * P.pp
    KVW = when(P.mla != 0, P.pp, EG)
    CPN = max_(1, P.gpus_node // EG)
    NODES = ceil_div(P.replicas, CPN)
    SPAN = ceil_div(EG, P.gpus_node)
    SRV = when(SPAN > 1, SPAN, P.servers_node)
    RB = P.chunk_bytes // KVW
    G1_UNIT = when(P.g1_token_bytes > 0, P.g1_token_bytes * BL, P.chunk_bytes // P.per)   # a G1 block's bytes
    # ~~G1 less a window of the local layers for every slot~~ (2026-12-04: vLLM's hybrid allocator gives a running
    # request its window's blocks as it runs, so each request holds its own, `admit`, and G1 is its bytes whole)
    G1_BLOCKS = P.g1_bytes // G1_UNIT
    WIN_BLOCKS = ceil_div(P.g1_window_bytes, G1_UNIT)   # a running request's window of the local layers, in G1's blocks
    G2_CHUNKS = P.g2_bytes * SPAN // P.chunk_bytes
    G3_CHUNKS = P.g3_bytes * SPAN // P.chunk_bytes

    # fs_native: `NAME.tmp` renamed to `NAME.data`, one flat directory an adapter (traced 2026-11-22); G3's a
    # directory of its server's, `kv/SERVER`, made at the node's start (the operator's `base_path` a server, as
    # kit/serve_two.sh makes them; fs_native only `stat`s it at its start, traced 2026-11-29), so a G3 is private
    # by its names on every system under test; G4's names the same on every server (decided 2026-12-01)
    # each tier's files a state (contract 0.38, brief item 59): made by `aeiou datagen` as the history before time
    # zero leaves them, changed by the run, and reset by datagen from the run's order log
    kv = w.namespace("kv", pattern="kv/{srv}/{rank}@{key:016x}.{ext}", fields={"srv": int, "rank": int, "key": int, "ext": str},
                     size=RB, seed=0x5eed_da85, state=True)
    kvdir = w.namespace("kvdir", pattern="kv/{srv}", fields={"srv": int}, size=0, seed=0x5eed_da87, state=True)
    def chunk_file(nsp, key, ext, srv, rank):
        """A rank's file of a chunk: in its server's directory in G3, by its rank and key alone in G4."""
        return nsp.object(srv=srv, rank=rank, key=key, ext=ext) if nsp is kv else nsp.object(rank=rank, key=key, ext=ext)
    gsrv = lambda m: gpu_id * SRV + m                                  # noqa: E731  server m of this node, by its global index
    rsrv = lambda r: gsrv(IX["srv"] + r * SPAN // KVW)                 # noqa: E731  the server of rank r of the session's engine
    final = lambda nsp, key, r: chunk_file(nsp, key, "data", rsrv(r), r)   # noqa: E731
    IX = {}                                           # the session's engine and its server on the node, expressions of its index
    LAYER = {}                                        # the timeline's caches by name, one a layer: g1, g2, g3, and g4 when it is on
    ADAPTERS = [("g3", kv, "store")]                # each L2 adapter: its cache, its namespace, its workers
    if g4:                                          # G4's directory a namespace of its own, so `--endpoint kv4=DIR` places it on the shared system
        G4_CHUNKS = P.g4_bytes * SPAN // P.chunk_bytes
        kv4 = w.namespace("kv4", pattern="kv4/{rank}@{key:016x}.{ext}", fields={"rank": int, "key": int, "ext": str}, size=RB,
                          seed=0x5eed_da86, state=True)
        ADAPTERS.append(("g4", kv4, "store4"))


    def inv(c, bind, table, cls=None):
        """The fit's inverse CDF, × 1e6: the library's `quantile` over the table's rows in `tab`, a
        segment by the grid's widths, then a point in it. `bind` is its binding's name, the draws' site
        (contract 0.40, brief item 91): named for its purpose and its caller's tag, never by a count of
        the calls before it, so a call added elsewhere moves no other draw."""
        b = off[table] + (0 if cls is None else cls * NG)
        return quantile(c, bind, P.tab, widths, at=b, points=FR)

    def vinv(c, bind, key, cls):
        """A class's per-session draw, × 1e6: one of its values, uniformly (`vals`). `bind` as inv's."""
        i = VK.index(key) * NC + cls
        u = c.draw(bind + "_u", uniform(0, S))
        return c.let(bind, P.vals[P.vo[i] + u * P.vn[i] // S])

    def inv_at(seg, frac, table):
        """inv() as one expression of a segment and a fraction drawn apart (an array's element)."""
        return quantile_at(seg, frac, P.tab, at=off[table], points=FR)

    def blocks(x):                                  # a fixed-point token count in whole blocks
        return x // (S * BL)

    def chance(c, bind, p):                         # true with probability p, p × 1e6; `bind` as inv's
        return c.draw(bind, uniform(0, S)) < p

    def pick(c, who, last, cls):
        ks = getattr(P, "k_%s0" % who)
        for i in range(1, NC):
            ks = when(cls == i, getattr(P, "k_%s%d" % (who, i)), ks)
        return draw(when(last == FS, getattr(P, "k_%sfs" % who), when(last == FB, getattr(P, "k_%sfb" % who), ks)))


    def reused(c, tl, tag, n, nw, pub=None):
        """A fresh prompt of n blocks writing nw: the longest of 8 prompts drawn from one agent's own
        pool (the prompts that agent already sent, the entries of its timeline group `tl`), its start
        re-sent. `pub`: the pool's first entries to draw from, when the pool is another lane's (a
        sub-agent's first prompt, from its main agent's as they stood when it was spawned); the
        pool's own count when absent. A prompt is never built from a lane running beside it, so
        what a session asks for does not follow the order its lanes ran in (DESIGN_REVIEW.md §3.100,
        the note "The generator's pool narrowed to the agent's own prompts"). Returns (len, seq,
        the blocks of it kept from the pool)."""
        pub = c.let(tag + 'pub', tl.published if pub is None else pub)
        nn = c.let(tag + 'nn', max_(n, nw))
        best_len, best_i = None, None
        for t in range(8):
            u = c.draw(tag + 'pu%d' % t, uniform(0, max_(pub, 1)))
            ln = c.let(tag + 'pl%d' % t, when(pub > 0, tl.entry(u, 'len'), 0))
            if best_len is None:
                best_len, best_i = ln, u
            else:
                better = ln > best_len
                best_len = c.let(tag + 'bl%d' % t, when(better, ln, best_len))
                best_i = c.let(tag + 'bi%d' % t, when(better, u, best_i))
        hit = c.let(tag + 'hit', (nn - nw > 0) & (pub > 0))
        keep = c.let(tag + 'keep', when(hit, min_(nn - nw, best_len), 0))
        ln = c.let(tag + 'len', when(hit, keep + max_(1, nw), max_(1, when(pub > 0, nw, nn))))
        sq = c.let(tag + 'seq', when(hit, cat(prefix(tl.entry(best_i, 'seq'), keep), fresh(ln - keep)), fresh(ln)))
        return ln, sq, keep


    def chain(c, tl, i, who, n, first, cls, extra, tag):
        """One context's prompt at index i of its loop; `first` = (len, seq, kept) of prompt 0. The lane's
        state (its current prompt, last kind, largest prompt, ~~compaction size~~) is carried by `prev`. Its
        names begin with `tag` (V38). Returns (len, out tokens, kept, seq), lengths in blocks, `kept`
        the prompt's leading blocks stored before (an earlier prompt's, or a shared prefix). The main
        agent breaks its prefix from its third prompt (brief item 74, 2026-12-08, ~~a compaction at a
        threshold drawn from `dfrom`, drawn again after each~~): by the band of the prompt before, a cut
        (a summary), a re-send (the context again after a change near its start), or a grow, each kept
        to a depth drawn and every block past it new, a block's hash covering every token before it; a
        prompt at `cap` is cut when nothing else breaks it."""
        W = who
        N = lambda x: tag + x
        prev = lambda var, init: c.ref(N(var)).prev(init)
        rate = extra['rate']
        plen = prev('plen', 0)
        pseq = prev('pseq', shared(9, 0))
        last = prev('last', NONE)
        rm = prev('rm', first[0] * BL)
        k0 = c.let(N('k0'), pick(c, W, last, cls))
        if W == 'main':
            dsmall = chance(c, N('dsmall_u'), P.p_d_small[cls])
            k0 = c.let(N('k0b'), when((last != FS) & (last != FB) & (k0 != F) & (plen * BL * 2 < rm) & dsmall, Dk, k0))
        if W == 'main':                             # a prefix break, by the band of the prompt before (2026-12-08)
            bband = 0
            for j in range(len(BRK['edges'])):
                bband = when(plen * BL >= P.brk_edges[j], j + 1, bband)
            bband = c.let(N('bband'), bband)
            bu = c.draw(N('brk_u'), uniform(0, S))
            hc = P.brk_cut[bband]
            hr = hc + P.brk_resend[bband]
            hg = hr + P.brk_grow[bband]
            # 1 a cut, 2 a re-send, 3 a grow, 0 none; a prompt before at the cap is cut when nothing else breaks it
            bt = c.let(N('bt'), when(i >= 2, when(bu < hc, 1, when(bu < hr, 2, when(bu < hg, 3, when(plen * BL >= P.cap, 1, 0)))), 0))
            du = c.draw(N('bdep_u'), uniform(0, S))
            dk = c.let(N('bdk'), max_(0, bt - 1))
            bdep = c.let(N('bdep'), P.bv[P.bo[dk] + du * P.bn[dk] // S])
            zu = c.draw(N('bsz_u'), uniform(0, S))
            zk = c.let(N('bzk'), max_(1, bt) + 2)         # cut_new, resend, grow_to
            bsz = c.let(N('bsz'), P.bv[P.bo[zk] + zu * P.bn[zk] // S])
            bkept = c.let(N('bkept'), min_(blocks(bdep), plen))
            bnew = when(bt == 1, blocks(bsz), when(bt == 2, plen * bsz // S - bkept, blocks(bsz) - bkept))
            blen = c.let(N('blen'), bkept + max_(1, bnew))
            k = c.let(N('k'), when(bt > 0, C, k0))
        else:
            k = c.let(N('k'), when((k0 != F) & (plen * BL >= P.cap) & ((k0 == E) | (k0 == O)), Dk, k0))
        # F: a fresh prompt, its start perhaps an earlier prompt's
        nf = blocks(inv(c, N('fresh_q'), W + '.fresh', cls))
        nw = c.let(N('nw'), blocks(inv(c, N('fnew'), 'g.fnew_' + W)))
        flen, fseq, fkeep = reused(c, tl, tag + 'f', nf, nw)
        # E / O: extend the tip
        pf = (P.prof[(i * 10) // n] if W == 'main' else S)
        d = max_(BL, rate * inv(c, N('ext'), 'g.z_' + W) // S * pf // S // S)
        full = chance(c, N('full_u'), P.p_ext_full)
        # T, D, M: a cut, then new blocks; C, the main agent's prefix break
        kf = when(k == T, inv(c, N('keep_t'), W + '.keepT', cls), inv(c, N('keep_d'), W + '.keepD', cls))
        cn = when(k == T, inv(c, N('cutnew_t'), W + '.cutnewT', cls), inv(c, N('cutnew_d'), W + '.cutnew', cls))
        ck = min_(when(k == M, P.mb, max_(1, plen * kf // S)), plen)
        cl_ = ck + max_(1, blocks(cn))
        if W == 'main':
            ck, cl_ = when(k == C, bkept, ck), when(k == C, blen, cl_)
        keep = when(k == F, fkeep, when((k == E) | (k == O), when(full, plen, plen - 1), ck))
        ln = when(k == F, flen, when((k == E) | (k == O), when(full, plen, plen - 1) + max_(1, d // BL), cl_))
        sq = when(k == F, fseq, cat(prefix(pseq, keep), fresh(ln - keep)))
        if W == 'main':                             # the second prompt, the session's real start
            # by the first's length (2026-12-09): after a first as long as the shared prefix, the whole
            # first, kept, and `t2_ext` new (in the corpus 82 of 82); after a side call shorter than the
            # prefix, `t2` alone (~~the larger of it and `t2_new`, kept of the first~~), a second prompt
            # that long opening with all of the prefix, kept, and going on fresh (2026-12-07: 276 of 276),
            # a shorter one the prefix's start, all of it kept (17 of 17 write nothing)
            ext2 = max_(1, blocks(inv(c, N('t2ext'), 'g.t2_ext')))
            n2 = max_(1, blocks(vinv(c, N('t2len'), 't2', cls)))
            side = c.let(N('side2'), first[0] < P.mb)
            keep2 = when(side, min_(n2, P.mb), first[0])
            ln = when(i == 1, when(side, n2, first[0] + ext2), ln)
            sq = when(i == 1, when(side, cat(shared(0, keep2), fresh(n2 - keep2)), cat(prefix(pseq, first[0]), fresh(ext2))), sq)
            keep = when(i == 1, keep2, keep)
        kept = c.let(N('kept'), when(i == 0, first[2], keep))
        ln = c.let(N('len'), when(i == 0, first[0], ln))
        sq = c.let(N('seq'), when(i == 0, first[1], sq))
        kind = c.let(N('kind'), when(i == 0, NONE, when((W == 'main') & (i == 1), FB, when(k == F, when(plen > ln, FS, FB), k))))
        c.let(N('last'), kind)
        adv = (i <= 1) | (k == E) | (k == O) | (k == T) | (k == C) | (ln * 2 >= plen)
        c.let(N('plen'), when(adv, ln, plen))
        c.let(N('pseq'), when(adv, sq, pseq))
        c.let(N('rm'), max_(rm, ln * BL) if W == 'main' else rm)
        # sent: the agent's own pool holds every prompt of it but the first
        with c.when(i >= 1):
            c.publish(tl, len=ln, seq=sq)
        # the reply: the session's pace × the table's, the main agent's × its opening at its position (2026-12-09)
        fo = extra['fo']
        if W == 'main':
            pb = 0
            for j in range(1, len(G['pos_edges'])):
                pb = when(i + 1 >= P.pos_edges[j], j, pb)
            pb = c.let(N('pos'), pb)
            out = c.let(N('out'), max_(1, inv(c, N('out_q'), 'g.out_' + W) * fo // SV * P.prof_out[pb] // S // S))
        else:
            out = c.let(N('out'), max_(1, inv(c, N('out_q'), 'g.out_' + W) * fo // SV // S))
        return ln, out, kept, sq


    def gap(c, tag, who, fg, ln=None, i=None):
        """The gap after a step, in milliseconds (stage 4, point (2)): a sub-agent's a tool's time; the
        main agent's a human's think time, a turn's end, or a tool's time (`kit/gaps.py`'s labels),
        ~~the steps a turn drawn when a turn starts~~ drawn from the tables of the band of the step's
        prompt of `ln` blocks, a human's with that band's share (item 83 (e), 2026-12-05: the corpus's
        gap grows with the context, which a turn's steps drawn apart from it missed). Since 2026-12-09
        × the session's pace `fg`, the main agent's × the opening of the request after it, at `i` + 2."""
        if who == 'sub':
            return c.let(tag + 'gap', inv(c, tag + 'tool', 'g.tool_sub') * fg // SV // 1000)
        band = 0
        for j in range(len(G['band_edges'])):
            band = when(ln * BL >= P.band_edges[j], j + 1, band)
        band = c.let(tag + 'band', band)
        human = c.let(tag + 'human', chance(c, tag + 'human_u', P.p_human[band]))
        think, tool = inv(c, tag + 'think', 'b.think', band), inv(c, tag + 'tool', 'b.tool', band)
        gb = 0
        for j in range(1, len(G['pos_edges'])):
            gb = when(i + 2 >= P.pos_edges[j], j, gb)
        gb = c.let(tag + 'gpos', gb)
        return c.let(tag + 'gap', when(human, think, tool) * fg // SV // 1000 * P.prof_gap[gb] // S)


    def prefill_ns(c, tag, ln, kept):
        """The demand part of a request's prefill (P3 (a)): its new tokens at their position past the
        stored prefix, a + b·n + c·n·(p + n/2)."""
        n = c.let(tag + 'new', (ln - kept) * BL)
        return c.let(tag + 'dem', P.prefill_a_ns + P.prefill_b_ns * n + P.prefill_c_fs * n * (kept * BL + n // 2) // 1_000_000)


    def demand(c, ln, kept, out, gp, sq):
        """The demand of one prompt (contract 0.30): what its agent asks, whatever order the run takes the
        lanes in. The key of the prompt's last whole chunk is the chained hash of every block to its end, so
        it names them. Stated last in its loop's body: a draw's site is its place in the document, and a
        statement before one would move it."""
        c.demand(len=ln, kept=kept, out=out, gap=gp,
                 last=when(ln >= P.per, chunk_key(sq, ln // P.per - 1, P.per), 0))


    WM = (P.warmup_s + P.measured_s) * 1_000_000_000                # the cut, W + M, on the demand clock

    def step(c, tag, who, ln, kept, out, gp, sq, dem, then=None, turn=None):
        """One step (stage 4, points (3) to (5)), issued when its demand-clock start is before W + M:
        the request to its first token (`ttft`), LMCache's touches and stores, the decode, `then` (the
        main agent's sub-agents), and the gap after it. With `turn`, whether this step ends its turn,
        the request is a part of the measured group `turn` (contract 0.39): a human's turn, from its
        first request to its last one's first token, the decodes, sub-agents, and tools between in it,
        the think time after it not; one the cut at W + M leaves open is reported, not counted. Its
        key is 0: a turn's parts are one until the step that ends it, and the next turn begins anew.
        The group stands for the request's own group, one statement for one, so no draw moves."""
        with c.when(demand_now() < WM):
            if turn is None:
                chunk_ops(c, tag, who, sq, out, kept, dem)
            else:
                with c.group(tag + "turn", measure="turn", key=0, close=turn):
                    chunk_ops(c, tag, who, sq, out, kept, dem)
            c.compute(out * P.decode_ns)
            finish(c, sq)
            if then is not None:
                then()
            c.compute(gp * 1_000_000)


    def admit(c, tag, sq, out):  # the slot and G1
        """A slot, then the prompt and its reply's blocks held in G1, and the request's window of the
        local layers (2026-12-04: as vLLM's hybrid allocator gives a running request its window's
        blocks, its whole window of `g1_window_bytes`, most requests being longer than it; fresh blocks
        after the prompt's, so they change no hit); the blocks G1 already held."""
        c.acquire("slots", 1, "slot", index=IX["eng"])
        gs = c.let(tag + "gs", cat(sq, fresh(ceil_div(out, BL))))
        gw = c.let(tag + "gw", cat(gs, fresh(WIN_BLOCKS)))
        return c.lookup(LAYER["g1"][IX["eng"]], chunk_keys(gw, 1), tag + "gh", hold="kv")


    def finish(c, sq):
        c.touch(LAYER["g2"][IX["srv"]], chunk_keys(sq, P.per))           # LMCache touches every chunk at a request's end
        c.release("kv")
        c.release("slot")


    L = lambda t: LAYER[t][IX["srv"]]                                  # noqa: E731  a cache of the session's server

    def lookup_load4(c, tag, sq):
        """`chunk_ops3` with G3 and G4 together, G4 shared (brief item 84's stage 2; DESIGN_REVIEW.md
        §3.100, the notes "The books and the gate of a shared cache: the rules", "Item 84's stage 2:
        D3 and D4 over a file a KV rank, decided", and "an op that branches on its answer"): on the
        shared adapter the storage's answers steer, as LMCache has it (0.5.5's source and the two-server
        capture of 2026-11-29): G4's lookup is the `stat` of every rank's file of every key past G2's
        hit (`answered`, a key present when every rank's file is), a load whose `open` finds a file gone
        trims the hit to the leading run that loaded, the rest computed and stored again, and a store's
        `stat` of a rank's file decides that rank's write (`answer`). A walk nobody feeds answers by
        G4's books, the plan `lookup_load3` makes; G3, a server's own directory, goes by its books as there.
        Returns (the hit in chunks, what follows the first token: the touches and the stores)."""
        n = c.let(tag + "nch", seq_len(sq) // P.per)
        h2 = c.probe(L("g2"), chunk_keys(sq, P.per), tag + "h2")
        past = chunk_keys(sq, P.per, h2)
        s2 = c.holds(L("g2"), past, tag + "s2")
        s3 = c.holds(L("g3"), past, tag + "s3")
        b4 = c.holds(L("g4"), past, tag + "b4")                        # G4's books: the plan's answers
        u2 = c.let(tag + "u2", L("g2").used)
        with c.group(tag + "lookup", measure="lookup"):
            with c.loop(tag + "q3", min_(P.store_lanes, n - h2)) as q:
                with c.submit("store", join=True):
                    with c.loop(tag + "q3i", ceil_div(n - h2 - q, P.store_lanes)) as i:
                        with c.loop(tag + "q3k", KVW) as r:
                            c.stat(final(kv, chunk_key(sq, h2 + q + i * P.store_lanes, P.per), r), expect=["ENOENT"])
            # every key past G2's hit statted, each rank's file, on G4's workers, key k on lane k mod store_lanes
            with c.answered(tag + "q4", n - h2, "store4", bind=tag + "s4", plan=b4, frm=h2) as (k4, s4):
                with c.loop(tag + "q4k", KVW) as r:
                    c.stat(final(kv4, chunk_key(sq, k4, P.per), r), expect=["ENOENT"])
        h3 = c.let(tag + "h3", c.union(tag + "any", s2, s3, s4).run(h2))
        a3 = c.minus(tag + "a3", s3, s2)
        a4 = c.minus(tag + "a4", s4, s2, s3)
        n3 = c.let(tag + "n3", a3.below(h2 + h3))
        n4 = c.let(tag + "n4", a4.below(h2 + h3))
        fits = c.let(tag + "fits", n3 + n4 <= G2_CHUNKS - u2)
        # the load is all or nothing: when G2 has not the room, no chunk is loaded (the counts 0)
        l3 = c.let(tag + "l3", when(fits, n3, 0))
        l4 = c.let(tag + "l4", when(fits, n4, 0))
        with c.group(tag + "load", measure="load", staging="store"):
            with c.loop(tag + "r3", min_(P.store_lanes, l3)) as q:
                with c.submit("store", join=True):
                    with c.loop(tag + "r3i", ceil_div(l3 - q, P.store_lanes)) as i:
                        with c.loop(tag + "r3k", KVW) as r:
                            native_read(c, c.let(tag + "r3f", final(kv, chunk_key(sq, a3[q + i * P.store_lanes], P.per), r)))
            # a load's `open` answers too: a rank's file another server unlinked since the lookup is gone
            with c.answered(tag + "r4", l4, "store4", bind=tag + "ok4") as (j4, ok4):
                with c.loop(tag + "r4k", KVW) as r:
                    native_read(c, c.let(tag + "r4f", final(kv4, chunk_key(sq, a4[j4], P.per), r)), expect=["ENOENT"])
        # the hit, to the first G4 load that failed (`prefetch_controller.py`: the leading run that loaded)
        f4 = c.let(tag + "f4", ok4.run(0))
        hit = c.let(tag + "hit", when(fits, when(f4 < l4, min_(h2 + h3, a4[f4]), h2 + h3), h2))

        def post4():
            c.touch(L("g3"), chunk_keys(sq, P.per, chunks=a3, count=l3))
            c.touch(L("g4"), chunk_keys(sq, P.per, chunks=a4, count=l4))
            t3, t4 = stores4(c, tag + "y", sq, n, hit)
            return dict(g3_loads=l3, g4_loads=l4, g3_stores=t3.len, g4_stores=t4.len)
        return hit, post4, fits, n3 + n4

    def stores4(c, tag, sq, n, hit):
        """What a request stores past its hit, with G4 shared: G2 every chunk it lacks, then each adapter
        those G2 newly took; G3 by its books, a `stat` and the write of what it lacked; G4 a `stat` of
        each rank's file and that rank's write when it answers ENOENT, every chunk counted in its books,
        written or found (the two-server capture: a server whose `stat` finds the file writes nothing and
        counts it)."""
        hit = c.let(tag + "hit", hit)
        t2 = c.store(L("g2"), chunk_keys(sq, P.per, hit, n - hit), taken=tag + "t2")
        with c.loop(tag + "c3", t2.len) as j:
            with c.submit("store"):
                with c.loop(tag + "c3k", KVW) as r:
                    c.stat(final(kv, chunk_key(sq, t2[j], P.per), r), expect=["ENOENT"])
        t3 = c.store(L("g3"), chunk_keys(sq, P.per, chunks=t2), taken=tag + "t3")
        with c.loop(tag + "w3", t3.len) as j:
            with c.submit("store"):
                with c.loop(tag + "w3k", KVW) as r:
                    native_write(c, tag + "wf3", kv, chunk_key(sq, t2[t3[j]], P.per), r)
        k4 = c.holds(L("g4"), chunk_keys(sq, P.per, chunks=t2), tag + "k4")       # the plan: what the books hold
        t4 = c.store(L("g4"), chunk_keys(sq, P.per, chunks=t2), taken=tag + "t4")  # what the books newly took, the plan's writes
        with c.loop(tag + "c4", t2.len) as j:
            with c.submit("store4"):
                with c.loop(tag + "c4k", KVW) as r:
                    with c.answer(lambda: c.stat(final(kv4, chunk_key(sq, t2[j], P.per), r), expect=["ENOENT"]),
                                  errno="ENOENT", plan=k4.run(j) == 0):
                        native_write(c, tag + "wf4", kv4, chunk_key(sq, t2[j], P.per), r)
        return t3, t4

    def chunk_ops(c, tag, who, sq, out, kept, dem):
        """A request through the engine and the server to its first token, then what follows it, one
        `group` in the caller's body (contract 0.35, brief item 87): a draw is keyed by its statement's
        place, and the group is one statement whatever the path writes, so the G3 path and the G4 path,
        which write different statements, leave the caller's draws (the sessions, and the demand) the
        same in both abstracts. The time to first token (stage 4, point (4)) is the measured group
        `ttft`, and `ttft_main` or `ttft_sub` over the same: the slot and G1's wait, the lookup, the
        loads, and the prefill, its recompute the stored tokens past the longest prefix found, G1's or
        LMCache's (P3 (b)); a touch may not stand in a measured group (V36), so LMCache's touches and
        stores follow it."""
        with c.group(tag + "chunk"):
            with c.group(tag + "ttft", measure="ttft"):
                with c.group(tag + "ttftw", measure="ttft_" + who):
                    with c.group(tag + "admit", measure="admit"):
                        gh = admit(c, tag, sq, out)
                    hit, post, fits, want = (lookup_load4 if g4 else lookup_load3)(c, tag, sq)
                    found = c.let(tag + "found", max_(gh * BL, hit * P.per * BL))
                    r = c.let(tag + "rc", max_(0, kept * BL - found))
                    with c.group(tag + "prefill", measure="prefill"):
                        # the engine's compute, one prefill at a time (2026-12-04): vLLM's chunked prefill when
                        # the engine is prefill-bound, so the floor rises as its prefill saturates
                        c.acquire("prefill", 1, "pf", index=IX["eng"])
                        c.compute(dem, recompute=P.prefill_b_ns * r + P.prefill_c_fs * r * (found + r // 2) // 1_000_000)
                        c.release("pf")
            tiers = post()
            # what the run did (contract 0.39), last in the group so no draw moves: the request, the
            # tokens it recomputed, and a load skipped whole because G2 had not the room (WGRulesToDo 25)
            c.count("requests", 1)
            c.count("recompute_tokens", r)
            c.count("g2_no_room", when(~fits & (want > 0), 1, 0))
            # each adapter's chunks loaded and stored, a chunk its tp × pp rank files (brief item 74: the
            # abstract's own counts in the judged window, against the pool model's), as planned; on a
            # shared adapter a run's answers may load fewer and write fewer than its books took
            for cname in sorted(tiers):
                c.count(cname, tiers[cname])

    def lookup_load3(c, tag, sq):
        """LMCache 0.5.5's multi-process server over G2 and its L2 adapters, G3 alone or G3 and G4
        (its `distributed` controllers, read 2026-11-22: `store_policy.py`, `prefetch_policy.py`,
        `prefetch_controller.py`): the leading chunks in G2, then the chunks past them looked up in
        every adapter; the leading run G2 or some adapter holds is the hit, and each of its chunks G2
        lacks, whatever the GPU holds, is loaded by the first adapter that holds it, G3 before G4,
        which alone is touched for it, all of them when G2 has room for them and none when it has
        not; every chunk G2 newly took is stored in each adapter that lacks it, each adapter's write
        on its own workers. The calls on a chunk file are `fs_native`'s, traced 2026-11-22 with two
        adapters (brief item 74); with one, the same adapter's code, read and not traced (item 70).
        Returns (the hit in chunks, what follows the first token: the touches and the stores)."""
        n = c.let(tag + "nch", seq_len(sq) // P.per)
        h2 = c.probe(L("g2"), chunk_keys(sq, P.per), tag + "h2")
        # every chunk of that run is loaded, the ones the GPU holds too: the connector's lookup is the
        # whole prompt and carries no GPU hit, and the server's prefetch loads the run before the
        # connector frees what vLLM had computed (source read 2026-11-23, not traced:
        # `vllm_multi_process_adapter.py`, `storage_manager.py`, `prefetch_controller.py`)
        # a chunk of the run that G2 holds past its own leading run counts toward the hit and is
        # not loaded (the controller read-locks every such key and takes it out of the load plan)
        # the lookup, from sets (contract 0.28): what each layer holds of the chunks past G2's hit;
        # the hit past it is the leading run of what any holds; G3 loads those of the run G2
        # lacks, and G4 those neither G2 nor G3 has (the lowest adapter that holds a key loads it)
        past = chunk_keys(sq, P.per, h2)
        s2 = c.holds(L("g2"), past, tag + "s2")
        held = [c.holds(L(t), past, tag + "s" + t[1]) for t, _, _ in ADAPTERS]
        h3 = c.let(tag + "h3", c.union(tag + "any", s2, *held).run(h2))
        loads = [c.minus(tag + "a" + t[1], s, s2, *held[:k]) for k, ((t, _, _), s) in enumerate(zip(ADAPTERS, held))]
        counts = [c.let(tag + "n" + t[1], a.below(h2 + h3)) for (t, _, _), a in zip(ADAPTERS, loads)]
        # the load is all or nothing (contract 0.27; `prefetch_controller.py`, `_reserve_load_buffers`,
        # read 2026-11-23): the server takes a G2 buffer for every chunk it would load, and when G2
        # has not the room nothing is loaded, the hit is G2's own, and the engine computes and
        # stores the rest again; G2's room is its planned one at the request's instant
        fits = c.let(tag + "fits", functools.reduce(lambda x, y: x + y, counts) <= G2_CHUNKS - c.let(tag + "u2", L("g2").used))
        hit = c.let(tag + "hit", h2 + when(fits, h3, 0))
        live = [c.let(tag + "l" + t[1], when(fits, cnt, 0)) for (t, _, _), cnt in zip(ADAPTERS, counts)]   # none loaded without room
        # the request waits for its lookup and its loads, which each adapter's workers carry (contract
        # 0.26; traced 2026-11-22: an adapter's four threads issue all its calls): worker q of an
        # adapter takes every `store_lanes`-th key from the q-th, behind what the lane already holds
        # two spans in turn: the loads are submitted only once every adapter's lookup has answered
        # (`prefetch_controller.py`, `_transition_to_load_phase`, read 2026-11-23, not traced), so a
        # slow adapter's lookup holds the other's loads; a run reports each span's wait by its name
        with c.group(tag + "lookup", measure="lookup"):
            # the lookup: every key past G2's hit statted in each adapter, whatever the other holds
            # (0.5.5's storage_manager.py), a key it lacks ENOENT
            for t, nsp, wk in ADAPTERS:
                tg = "q" + t[1]
                with c.loop(tag + tg, min_(P.store_lanes, n - h2)) as q:
                    with c.submit(wk, join=True):
                        with c.loop(tag + tg + "i", ceil_div(n - h2 - q, P.store_lanes)) as i:
                            with c.loop(tag + tg + "k", KVW) as r:           # a lookup a rank (E5)
                                c.stat(final(nsp, chunk_key(sq, h2 + q + i * P.store_lanes, P.per), r), expect=["ENOENT"])
        with c.group(tag + "load", measure="load", staging="store"):
            for (t, nsp, wk), arr, cnt in zip(ADAPTERS, loads, live):
                tg = "r" + t[1]
                with c.loop(tag + tg, min_(P.store_lanes, cnt)) as q:
                    with c.submit(wk, join=True):
                        with c.loop(tag + tg + "i", ceil_div(cnt - q, P.store_lanes)) as i:
                            with c.loop(tag + tg + "k", KVW) as r:
                                native_read(c, c.let(tag + tg + "f", final(nsp, chunk_key(sq, arr[q + i * P.store_lanes], P.per), r)))

        def post3():
            for (tt, _, _), ta, tc in zip(ADAPTERS, loads, live):
                c.touch(L(tt), chunk_keys(sq, P.per, chunks=ta, count=tc))
            taken = stores3(c, tag, sq, n, hit)
            return {**{tt + "_loads": tc for (tt, _, _), tc in zip(ADAPTERS, live)},
                    **{tt + "_stores": tk.len for (tt, _, _), tk in zip(ADAPTERS, taken)}}
        return hit, post3, fits, functools.reduce(lambda x, y: x + y, counts)

    def stores3(c, tag, sq, n, hit):
        """What a request stores past its hit: G2 every chunk it lacks, then each adapter those G2 newly
        took that it lacks, a `stat` of each first, the writes on the adapter's workers."""
        t2 = c.store(L("g2"), chunk_keys(sq, P.per, hit, n - hit), taken=tag + "t2")
        taken = []
        for tr, nsp, wk in ADAPTERS:
            with c.loop(tag + "c" + tr, t2.len) as j:                   # a store's check: each chunk statted first, on the adapter's workers
                with c.submit(wk):
                    with c.loop(tag + "c" + tr + "k", KVW) as r:
                        c.stat(final(nsp, chunk_key(sq, t2[j], P.per), r), expect=["ENOENT"])
            tk = c.store(L(tr), chunk_keys(sq, P.per, chunks=t2), taken=tag + "t" + tr)   # indices into t2; a chunk the adapter holds is left, never rewritten (traced)
            with c.loop(tag + "w" + tr, tk.len) as j:
                with c.submit(wk):
                    with c.loop(tag + "w" + tr + "k", KVW) as r:
                        native_write(c, tag + "wf" + tr, nsp, chunk_key(sq, t2[tk[j]], P.per), r)
            taken.append(tk)
        return taken


    def native_read(a, b, expect=None):
        """One chunk loaded by LMCache's `fs_native` adapter (the multi-process server, traced 2026-11-22);
        on a shared adapter its `open` may answer ENOENT, another server having unlinked it."""
        a.open(b, "RDONLY", expect=expect)
        a.read(b, RB)
        a.close(b)


    def native_write(a, tag, nsp, key, r):
        """A rank's file of a chunk stored by `fs_native`: written whole to `NAME.tmp`, renamed into place (traced 2026-11-22)."""
        t = a.let(tag, chunk_file(nsp, key, "tmp", rsrv(r), r))
        a.open(t, "WRONLY|CREAT|TRUNC", mode=0o644)
        a.write(t, RB)
        a.close(t)
        a.rename(t, final(nsp, key, r))

    def unlink_ranks(b, nsp, srv, tag):
        """An evicted chunk's rank files unlinked, each from its server's directory (`srv` of the member's index);
        the loop named `tag`, an adapter's own: a name is bound once in an abstract (V38)."""
        with b.loop(tag, KVW) as r:
            b.unlink(chunk_file(nsp, victim(), "data", srv(r), r))

    def unlink_shared(b, nsp, tag):
        """An evicted chunk's rank files unlinked from a shared adapter, where another server may have unlinked
        one first: the chunk stays counted and is taken again at the next pass when any rank's unlink answers
        ENOENT (LMCache 0.5.5, captured 2026-11-29), behind `unlink_retry` (`keep`, contract 0.34)."""
        with b.loop(tag, KVW) as r:
            with b.answer(lambda: b.unlink(chunk_file(nsp, victim(), "data", 0, r), expect=["ENOENT"]), errno="ENOENT", plan=False):
                with b.when(P.unlink_retry != 0):
                    b.keep()


    def sub_agents(bt, tl_all, tl, mpub, sess, cls, spl, join, pre):
        """A batch's members, each a lane: its start offset, first prompt, and chain. A member's pool
        is its own group; its first prompt is drawn from the main agent's first `mpub` (`tl`). Emitted
        twice, a synchronous batch's and an asynchronous one's, so its names begin with `pre` (V38)."""
        with bt.parallel(pre + "k", sess.bsize[bt.index], join=join) as sa:
            st = sa.let(pre + "st", sa.draw(pre + "stu", uniform(0, 1_000_000)))   # the main request's end + U(0, 1) s, in us
            sa.compute(st * 1000)
            hsp = sa.let(pre + "hsp", chance(sa, pre + "hsp_u", P.p_has_sp))
            spf = sa.let(pre + "spf", blocks(inv(sa, pre + "past", 'g.sub_past')))
            fo, fg = sess.ref("fo"), sess.ref("fg")
            rlen, rseq, rkeep = reused(sa, tl, pre + 'sf_', blocks(inv(sa, pre + "first", 'g.sub_first')), blocks(inv(sa, pre + "first_new", 'g.first_new')), pub=mpub)
            own = tl_all.group(sess.index * LANES + (bt.index + 1) * MEMBERS + sa.index)
            first = (sa.let(pre + "fl", when(hsp, spl + max_(1, spf), rlen)),
                     sa.let(pre + "fsq", when(hsp, cat(shared(1, spl), fresh(max_(1, spf))), rseq)),
                     sa.let(pre + "fkp", when(hsp, spl, rkeep)))
            nturns = sa.let(pre + "ns", max_(1, (inv(sa, pre + "turns", 'sub.turns', cls) + S // 2) // S))
            rate_s = sa.let(pre + "rate_s", inv(sa, pre + "rate_q", 'sub.rate', cls))
            with sa.loop(pre + "j", nturns) as j:
                ln2, out2, kp2, sq2 = chain(sa, own, j, 'sub', nturns, first, cls, dict(rate=rate_s, fo=fo), pre + "s_")
                gp2 = gap(sa, pre + "s_", 'sub', fg)
                dem2 = prefill_ns(sa, pre + "s_", ln2, kp2)
                step(sa, pre + "s_", 'sub', ln2, kp2, out2, gp2, sq2, dem2)
                demand(sa, ln2, kp2, out2, gp2, sq2)


    def node():
        """The actor `node`: a node's timeline and its sessions, in a function of its own so its names
        are no helper's (a name is bound once in a script, V38)."""
        with w.actor("node", count=NODES) as gpu:
            vllm = [cached("freed"), -cached("pos")]                       # vLLM's free queue: freed least recently first, a tail first
            lmc_order = [cached("touched"), -cached("pos")]                # LMCache's LRU, a batch inserted in reverse
            def lmc_rule(cap):                                             # every second, at 0.8 of the capacity, 20 % of the keys
                return lambda me: timed(1_000_000_000, me.used * 10 >= cap * 8, max_(1, me.entries * 2 // 10))
            LAYER["g2"] = cache("g2", lmc_order, capacity=G2_CHUNKS, evict=lmc_rule(G2_CHUNKS), count=SRV)
            LAYER["g3"] = cache("g3", lmc_order, capacity=G3_CHUNKS, evict=lmc_rule(G3_CHUNKS), count=SRV,
                            on_evict=(P.evict_lanes, lambda b: unlink_ranks(b, kv, lambda r: gsrv(member() + r * SPAN // KVW), "er")))
            workers = {"store": (P.store_lanes, P.g2_bytes)}
            if g4:                                                         # each adapter evicts by its own rule and has its own workers
                LAYER["g4"] = cache("g4", lmc_order, capacity=G4_CHUNKS, evict=lmc_rule(G4_CHUNKS), count=SRV,
                                on_evict=(P.evict_lanes, lambda b: unlink_shared(b, kv4, "er4")))
                workers["store4"] = (P.store_lanes, P.g2_bytes)
            LAYER["g1"] = cache("g1", vllm, capacity=G1_BLOCKS, full="wait", count=CPN)   # each engine's own blocks, declared last as it always was
            with gpu.loop("srv", SRV) as m:                     # each server's G3 directory, at the node's start, made when missing:
                gpu.mkdir(kvdir.object(srv=gsrv(m)), expect=["EEXIST"])   # a state at time zero holds it (brief item 59, stage 5)
            S9 = 1_000_000_000
            with gpu.timeline("tl", caches=list(LAYER.values()),
                              resources={"slots": (P.slots, CPN), "prefill": (1, CPN)},
                              # a chunk whose write has not landed stays pinned in LMCache's L1 (G2), so G2's bytes are
                              # what a run's unfinished stores may hold before one would have been dropped
                              workers=workers,
                              # the order of the lanes follows the run (contract 0.30, brief item 83 (i)): vLLM runs a
                              # request when its KV is loaded, so which tier holds a chunk when it is asked for follows
                              # the storage under test; the demand below never does
                              order="run",
                              # a session's draws keyed by its global id, not the node, so its demand is the same
                              # however many nodes and engines serve the sessions (contract 0.31)
                              keyed="lanes",
                              # a load point (stage 4, point (5)): W and M on the demand clock, the lanes from -H
                              window=dict(history=P.history_s * S9, warmup=P.warmup_s * S9, measured=P.measured_s * S9)) as tl_all:
                # this node's sessions (E4, copy-major as the user revised it 2026-12-01): copy c is on node c div CPN, and
                # serves the ARR sessions from c × ARR, so a node's are one range; ARR arrive over [-H, W + M], about
                # sessions_copy of them alive at W (stage 4, point (6))
                HWM = P.history_s + P.warmup_s + P.measured_s
                ARR = max_(1, (P.sessions_copy * HWM + P.life_s // 2) // P.life_s)
                with gpu.parallel("sess", min_(CPN, P.replicas - gpu_id * CPN) * ARR,
                                  start=gpu_id * CPN * ARR, step=1) as sess:
                    IX["eng"] = sess.index // ARR - gpu_id * CPN   # the session's copy, as an engine of this node
                    IX["srv"] = when(SPAN > 1, 0, IX["eng"] % P.servers_node)
                    sess.compute(sess.draw("arrive", uniform(0, HWM * 1000)) * 1_000_000)
                    cls = sess.let("cls", draw(P.cls))
                    # one of the class's sessions, its traits together (brief item 74, 2026-12-09; ~~`n_main`,
                    # `p_sub`, `n_batch`, `sp` drawn apart~~): main requests, sub-agents, batches, their shared
                    # prefix (a row's 0, a single sub-agent's, drawn from the class's `sp`), and its pace
                    srow = sess.let("srow", (P.so[cls] + sess.draw("srow_u", uniform(0, S)) * P.sn[cls] // S) * SW)
                    nm = sess.let("nm", max_(1, P.sv[srow]))
                    fo = sess.let("fo", P.sv[srow + 4])
                    fg = sess.let("fg", P.sv[srow + 5])
                    rate_m = sess.let("rate_m", inv(sess, "main_rate", 'main.rate', cls))
                    has_sub = sess.let("has_sub", P.sv[srow + 1] > 0)
                    spr = vinv(sess, "sp_len", 'sp', cls)
                    spl = sess.let("spl", when(has_sub, max_(1, when(P.sv[srow + 3] > 0, P.sv[srow + 3], (spr + S // 2) // S)), 0))
                    nb = sess.let("nb", when(has_sub, max_(1, P.sv[srow + 2]), 0))
                    f0 = sess.let("f0", max_(1, blocks(inv(sess, "first_main", 'g.first_main'))))
                    # a batch's draws, once a session: segment and fraction apart, so each is one draw
                    seg = list(range(NG - 1))
                    sess.array("sp_s", nb, "sp_s_i", draw(empirical(seg, widths)))
                    sess.array("sp_f", nb, "sp_f_i", draw(uniform(0, FR)))
                    sess.array("bz_s", nb, "bz_s_i", draw(empirical(seg, widths)))
                    sess.array("bz_f", nb, "bz_f_i", draw(uniform(0, FR)))
                    sess.array("bsy_u", nb, "bsy_u_i", draw(uniform(0, S)))
                    A = lambda n: ArrayRef(n)
                    sess.bspawn = sess.array("bspawn", nb, "bspawn_i", lambda bb: inv_at(A("sp_s")[bb], A("sp_f")[bb], 'g.spawn'))
                    sess.bsize = sess.array("bsize", nb, "bsize_i", lambda bb: max_(1, (inv_at(A("bz_s")[bb], A("bz_f")[bb], 'g.batch') + S // 2) // S))
                    # a batch synchronous by its size (2026-12-09; ~~one share, `p_sync`~~)
                    sess.bsync = sess.array("bsync", nb, "bsync_i", lambda bb: A("bsy_u")[bb] < P.p_sync_size[min_(A("bsize")[bb], 6) - 1])
                    # the main agent's shared prefix, its tools and system prompt, `mb` blocks the same in every
                    # session: a first prompt that long opens with it, a shorter one is a side call sharing
                    # nothing (2026-12-07: in the corpus 293 sessions of 393, ~~its first `mb` blocks shared~~)
                    long0 = sess.let("long0", f0 >= P.mb)
                    f0s = sess.let("f0s", when(long0, cat(shared(0, P.mb), fresh(f0 - P.mb)), fresh(f0)))
                    tl = tl_all.group(sess.index * LANES)                     # the main agent's own pool
                    with sess.loop("i", nm) as i:
                        ln, out, kept, sq = chain(sess, tl, i, 'main', nm, (f0, f0s, when(long0, P.mb, 0)), cls, dict(rate=rate_m, fo=fo), 'm_')
                        gp = gap(sess, 'm_', 'main', fg, ln, i)
                        dem = prefill_ns(sess, 'm_', ln, kept)

                        def batches():
                            mpub = sess.let("mpub", tl.published)             # what the main agent had sent when it spawned
                            # the batches spawned after main's request i: a synchronous one holds main until its members end
                            with sess.parallel("b", nb) as bt:
                                pos = bt.let("pos", min_(nm - 1, sess.bspawn[bt.index] * nm // S))
                                with bt.when((pos == i) & sess.bsync[bt.index]):
                                    sub_agents(bt, tl_all, tl, mpub, sess, cls, spl, True, "y")
                                with bt.when((pos == i) & ~sess.bsync[bt.index]):
                                    sub_agents(bt, tl_all, tl, mpub, sess, cls, spl, False, "n")
                        # the step that ends a turn: the human's think time follows it (`gap`)
                        step(sess, 'm_', 'main', ln, kept, out, gp, sq, dem, batches, turn=sess.ref("m_human"))
                        demand(sess, ln, kept, out, gp, sq)
                    sess.demand(cls=cls)                                      # the session's class, last for the same reason

    node()
    return w


shape("lmcache_local_disk_tiered",
      "A node's engines and their sessions on a timeline: slots, G1 (vLLM's pool), G2 and G3 (LMCache's), G3 the directory under test.", False)
shape("lmcache_local_disk_tiered_g4",
      "A node's engines and their sessions on a timeline: slots, G1 (vLLM's pool), G2, and two L2 adapters, G3 and G4, each a directory under test.", True)

if __name__ == "__main__":
    for wl in Workload._registry:
        wl.write()
