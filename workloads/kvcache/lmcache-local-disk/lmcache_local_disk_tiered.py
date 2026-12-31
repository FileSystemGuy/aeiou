"""ABSTRACTS.md §8: KV-cache serving, the cache hierarchy modelled (contract 0.20; brief items 71, 72,
75; DESIGN_REVIEW.md §3.99, the notes "Tier names", "Contract 0.19 proposed" and its addendum "Built",
"The run side of timelines").

One engine (vLLM with LMCache 0.5.5) serving agentic-coding sessions, each a timeline lane of its
main agent, its sub-agents, and their helpers, ~~from the session generator fitted to the AgentX
corpus (`kit/agentx.py sessions`, `kit/sessions.fit.json`)~~ since 2026-12-19 one of the AgentX
corpus's session trees taken whole, its events drawn (brief item 74; `kit/trees.py fit`,
`kit/trees.fit.json`; `generate` there is the reference this follows).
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
turn starts~~ ~~which of them and how long drawn by the band of the step's prompt (item 83 (e),
2026-12-05)~~ each wait drawn from its node's own distribution and called a human's by
`kit/gaps.py`'s classifier, which decides on the wait alone (2026-12-19); since 2026-12-21 a main
agent's waits in two modes, a human's at the tree's own `turns` and a tool's elsewhere, each from its
own distribution and held to its side of the classifier's boundary, so a session's turns are its tree's. A request's compute (P3): prefill of
the tokens it adds, a + b·n + c·n·(p + n/2) at their position p, and decode of its reply, `out ×
decode_ns`, the demand; prefill of its stored tokens that neither G1 nor LMCache found, past the
longest prefix found, the `recompute`, which follows the run; one prefill at a time an engine (its
`prefill` resource, 2026-12-04). Its time to first token is the measured
group `ttft` (and `ttft_main`, `ttft_sub`, or `ttft_helper` within it): the slot and G1's wait (`admit`), the lookup,
the loads, and the prefill with its wait for the engine; LMCache's touches and stores follow it, the decode after them. The
constants are interim (`compute_interim`), from a roofline until a capture calibrates them.
"""
import functools
import json
import math
import pathlib

from aeiou import (
    cache, cached, cat, ceil_div, chunk_key, chunk_keys, demand_now, fresh, gpu_id, max_, member, min_, normal,
    prefix, seq_len, shared, timed, uniform, victim, when, Workload,
)
from aeiou import table as lookup

HERE = pathlib.Path(__file__).resolve().parent
FIT = json.loads((HERE / "kit" / "trees.fit.json").read_text())
GAPS = json.loads((HERE / "kit" / "gaps.json").read_text())["bins"]
BL = FIT["block_tokens"]                        # the corpus's block of tokens
MS = 1000                                       # the fit's numbers have three decimals, held as thousandths
LANES, NODE = 1 << 32, 1 << 20                  # a lane's timeline group: the session, the agent's place in its tree, then a helper's
TURN = 1 << 3                                   # more than the helpers one request sets off
WHO = {"main": 0, "sub": 1, "helper": 2}
PLAIN, EXTEND, CUT, OVER = range(4)             # a step: a run of plain ones, `trees.py`'s `e`, `a`, and `s`
# a node's row. A main agent's BRANCH holds its first wait and reply, a sub-agent's or a helper's its branch's
REQUESTS, FIRST, KEPT, UNITS, PLACES, LEFT, GROWTH, WAIT, REPLY, HELPERS, HUMAN, TURNS, BRANCH = 0, 1, 2, 3, 4, 5, 6, 7, 11, 15, 16, 20, 21
WAIT0, REPLY0 = BRANCH, BRANCH + 2
CONTEXT, AT, DELAY, JOIN, TOGETHER, SIB = range(BRANCH, BRANCH + 6)   # SIB: `open`, its sibling's opening
ROW, STEP = BRANCH + 6, 4
OPENS = LANES - 1                               # a session's timeline group of its sub-agents' first prompts, past its agents' own
LOW, HIGH = 10_000, 14_000                      # the logs `exp_` takes, in thousandths: -LOW to HIGH
AGAIN = 200                                     # `trees.AGAIN`: the deviation of the log of what a tree gives once
MOST = {"wait": 12_000, "reply": 11_000}        # `trees.MOST`: the greatest log drawn


def _library():
    """The trees as flat tables (`kit/trees.fit.json`, every number kept; a lag, a count, a flag, and blocks
    as they are, the rest in thousandths): `trees`, three a tree, its main agent's row in `tree_nodes`, its
    sub-agents, which are the rows after it in the order they start, and their shared prefix; `tree_nodes`, ROW a
    node; `steps`, STEP an entry, a kind (plus 4 when its unit goes on), a lag (a plain run's length), a share
    (an `s`'s blocks), and new blocks; `pool`, the helper groups, a first row and a count each, the main
    agents' first; `pool_n`, how many of each."""
    trees, nodes, steps, pool, pool_n, turns = [], [], [], [], [], [0]
    m = lambda v: round(v * MS)                                          # noqa: E731

    def node(x, first, branch):
        units = first + x["units"]
        begin = len(steps) // STEP
        length = lambda us: sum(e if isinstance(e, int) else 1 for u in us for e in u)      # noqa: E731
        for u in units:
            for nth, e in enumerate(u, 1):
                more = 4 * (nth < len(u))
                k, lag, share, new = ("p", e, 0, 0) if isinstance(e, int) else e
                steps.extend(["peas".index(k) + more, lag, share if k == "s" else m(share), new])
        tat = len(turns) if x.get("turns") else 0   # a main agent's human waits' positions, then a 0 no position matches
        turns.extend(x["turns"] + [0] if x.get("turns") else [])
        row = [x["requests"], x["first"], x.get("kept", 0), begin, x["requests"] - 1 - length(units) + len(x["units"]), len(x["units"]),
               m(x["growth"] or 0), *map(m, x["wait"]), *map(m, x["reply"]), x.get("helpers", 0), *map(m, x.get("human", [0] * 4)), tat, *branch]
        assert len(row) == ROW
        nodes.extend(row)
    for t in FIT["trees"]:
        trees.extend([len(nodes) // ROW, len(t["subs"]), t["shared"]])
        top = t["main"]
        node(top, [top["second"]] if top["second"] else [], [m(top["wait0"]), -1, m(top["reply0"]), 0, 0, 0])
        at = [b["at"] for b in t["subs"]]
        assert at == sorted(at)
        for i, b in enumerate(t["subs"]):
            node(b, [], [b["context"], b["at"], m(b["delay"]), int(b["join"] is not None), at[i:].count(b["at"]), b["open"]])
    nodes.extend([0] * AT + [-1] + [0] * (ROW - AT - 1))                 # the last tree's sub-agents end here
    for c in ("main", "sub"):
        pool_n.append(len(FIT["helpers"][c]))
        for g in FIT["helpers"][c]:
            if len(g) >= TURN:
                raise ValueError(f"kit/trees.fit.json: a request sets off {len(g)} side calls, and the timeline group of a request holds at "
                                 f"most {TURN - 1}: fit a trace without that session (the calls' first prompts are of "
                                 f"{', '.join(str(h['first']) for h in g)} blocks)")
            pool.extend([len(nodes) // ROW, len(g)])
            for h in g:
                node(h, [], [0, -1, m(h["delay"]), int(h["join"]), 0, 0])
        if not FIT["helpers"][c]:                # a node that sets off none draws a group all the same: one of no helper
            pool_n[-1] = 1
            pool.extend([0, 0])
    return dict(trees=trees, tree_nodes=nodes, steps=steps, pool=pool, pool_n=pool_n, turns=turns)


LIB = _library()
# the classes' tables, main, sub, helper: where shape k of class c starts in `shapes`, and its values
SHAPES, SHAPE_AT, SHAPE_N = [], [], []
KINDS = ("wait", "reply", "growth", "human")
for _c in WHO:
    for _k in KINDS:
        SHAPE_AT.append(len(SHAPES))
        SHAPE_N.append(len(FIT["shapes"][_c][_k]))
        SHAPES.extend(round(x * MS) for x in FIT["shapes"][_c][_k])
OPEN = ("wait", "reply", "human")              # the kinds an opening is fitted for
OPENING = [round(x * MS) for c in WHO for k in OPEN for x in FIT["opening"][c][k]]
assert SHAPE_N[KINDS.index("wait")] == SHAPE_N[KINDS.index("human")], \
    "kit/trees.fit.json: a main agent's `wait` and `human` shapes differ in length: fit it again with this kit's trees.py"      # a wait draws one share of either
HUMAN_S = 10 ** 1.5                                                      # `trees.HUMAN_S`, which split the fit's waits
LOG_HUMAN = round(MS * math.log(HUMAN_S))                                # `trees.LOG_HUMAN`, in thousandths
# e to the power of x thousandths, times 10^6: a step of 0.1 and one of 0.001 in it, multiplied
EXP_TENTHS = [round(1e6 * math.exp(k / 10 - LOW / MS)) for k in range((LOW + HIGH) // 100)]
EXP_REST = [round(1e6 * math.exp(k / 1000)) for k in range(100)]
# `kit/gaps.py` calls a wait a human's from one half-decade on: the first such bin's lower edge
HUMAN_MS = min((round(MS * 10 ** (int(b) / 2)) for b, y in GAPS.items() if y == "human" and b != "None"), default=None)
if HUMAN_MS != round(MS * HUMAN_S):                                      # a turn would end where the fit's human waits do not begin
    raise ValueError(f"kit/gaps.json calls a wait a human's {'at no length' if HUMAN_MS is None else f'from {HUMAN_MS / MS:g} s'}, and "
                     f"kit/trees.fit.json's waits are split at {HUMAN_S:.3f} s: put the kit's gaps.json back, or set HUMAN_S to the new "
                     "boundary in kit/trees.py, fit the trees again, and set it in this script")


def shape(name, doc, g4):
    w = Workload(name, doc=doc)
    P = w.P
    # A case gives the values with no default (DESIGN_REVIEW.md §3.78): the model's (chunk_bytes), the
    # WG's tier sizes (g1_bytes, g2_bytes, g3_bytes; §3.99 note "Tier names"), and the load's (sessions,
    # warmup_s, measured_s, slots) and the accelerator × model compute constants. The session trees are the generator's defaults (kit/trees.py fit on the AgentX corpus).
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
    # the steady-state start (brief item 97 (b), decided 2026-12-26; DESIGN_REVIEW.md §3.100, "B measured"): of the
    # history, only the caches need walking, and only as long as they remember; the queues only at the end
    w.param("history_cache_s", 0, unit="count", doc="seconds: H_c, the history the caches are walked for: a request whose "
            "demand-clock start is before -H_c keeps its demand's time and does nothing else; 0 walks the whole history in "
            "full, as before [WG]")
    w.param("history_full_s", 0, unit="count", doc="seconds: h, the end of the history walked in full: a request in "
            "[-H_c, -h) does its caches' work alone (G1 held, G2 and each adapter's stores and their writes, the touches), "
            "with no slot, prefill queue, or recompute, and on G3 no lookup or load; from -h every request does "
            "everything; with history_cache_s 0 unused [WG]")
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
    w.param("trees", LIB["trees"], unit="count", doc="[load, fitted] the corpus's session trees, 3 each: its main agent's row in "
            "tree_nodes, its sub-agents (the rows after it), and their shared prefix in blocks")
    w.param("tree_nodes", LIB["tree_nodes"], doc="[load, fitted] the trees' nodes and the pool's helpers, a row of %d each: requests; the first "
            "prompt's blocks and those kept; its irregular steps' place in steps, the places they may take, and their units; a plain step's "
            "blocks; a wait's and a reply's log, mean, deviation, least, greatest; helper groups; a main agent's human waits as its waits, and "
            "where its turns start in turns; then a main agent's first wait and reply, or "
            "a branch's context, the request it follows, its delay, whether it is waited for, how many follow it with it, and the blocks "
            "its first prompt repeats past what it keeps of the sub-agent's before it; × 1000 "
            "but the counts" % ROW)
    w.param("steps", LIB["steps"], doc="[load, fitted] the irregular steps, 4 each: a kind (0 a run of plain steps, 1 an extension, 2 a cut, "
            "3 a start over; plus 4 when its unit goes on), how many requests back (or the run's length), the share kept × 1000 (or blocks), new blocks")
    w.param("pool", LIB["pool"], unit="count", doc="[load, fitted] the helper groups one request sets off, 2 each: the first one's row in tree_nodes, and how many")
    w.param("pool_n", LIB["pool_n"], unit="count", doc="[load, fitted] how many groups are a main agent's, the first in pool, and how many a sub-agent's")
    w.param("turns", LIB["turns"], unit="count", doc="[load, fitted] the positions of a main agent's human waits, each node's followed by a 0, "
            "where its row says")
    w.param("shapes", SHAPES, doc="[load, fitted] a class's standardized waits and replies, its plain steps over their mean, and a main agent's "
            "human waits apart, equal shares, × 1000")
    w.param("shape_at", SHAPE_AT, unit="count", doc="[load, fitted] where a class's table starts in shapes: wait, reply, growth, human; main, sub-agent, helper")
    w.param("shape_n", SHAPE_N, unit="count", doc="[load, fitted] how many values that table has")
    w.param("opening", OPENING, doc="[load, fitted] a class's mean log at a request's position against its node's, wait, reply, and human wait, × 1000")
    w.param("pos_edges", FIT["pos_edges"], unit="count", doc="[load, fitted] the positions, from 1, the opening is fitted by")
    # ~~the main agent's growth by tenth of its session~~ (2026-12-28, brief item 74): by its request's index
    w.param("growth_edges", FIT["growth_edges"], unit="count", doc="[load, fitted] the request indices, from 0, a main agent's growth's bands start at")
    w.param("growth_bands", [round(x * MS) for x in FIT["growth_bands"]], doc="[load, fitted] a main agent's growth in each band against its node's, × 1000")
    w.param("cap", FIT["longest"] * BL, unit="tokens", doc="[load, fitted] the longest prompt")
    w.param("mb", FIT["main_prefix"], unit="count", doc="[load, fitted] the main agent's shared prefix in blocks")
    w.param("exp_tenths", EXP_TENTHS, doc="e^x × 10^6 at each tenth from -10, an arithmetic table")
    w.param("exp_rest", EXP_REST, doc="e^x × 10^6 at each thousandth below a tenth, an arithmetic table")
    w.param("human_ms", HUMAN_MS, unit="count", doc="[load, fitted] milliseconds: a main agent's wait from here on is a human's (`kit/gaps.py`)")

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
    CM = {}                                           # the request's mode in the history (brief item 97 (b)): "cache", 1 for its caches' work alone
    LAYER = {}                                        # the timeline's caches by name, one a layer: g1, g2, g3, and g4 when it is on
    ADAPTERS = [("g3", kv, "store")]                # each L2 adapter: its cache, its namespace, its workers
    if g4:                                          # G4's directory a namespace of its own, so `--endpoint kv4=DIR` places it on the shared system
        G4_CHUNKS = P.g4_bytes * SPAN // P.chunk_bytes
        kv4 = w.namespace("kv4", pattern="kv4/{rank}@{key:016x}.{ext}", fields={"rank": int, "key": int, "ext": str}, size=RB,
                          seed=0x5eed_da86, state=True)
        ADAPTERS.append(("g4", kv4, "store4"))


    def at_(row, column):
        """A node's number, or with the column an expression."""
        return P.tree_nodes[row * ROW + column]

    def exp_(x):
        """e to the power of x thousandths, × 10^6."""
        y = max_(0, min_(LOW + HIGH - 1, x + LOW))
        return P.exp_tenths[y // 100] * P.exp_rest[y % 100] // 1_000_000

    def shaped(c, bind, who, k):
        """One of the class's shares of `k`, uniformly, in thousandths; `bind` its draw's name, and so its site
        (contract 0.40, brief item 91): named for its purpose, never by a count of the calls before it."""
        t = WHO[who] * len(KINDS) + KINDS.index(k)
        return P.shapes[P.shape_at[t] + c.draw(bind, uniform(0, SHAPE_N[t]))]

    def logged(c, bind, who, row, k, position, human=None):
        """A wait (seconds) or a reply (tokens) of a node's request at `position`, from 1, × 10^6 (`trees.generate`'s
        `value`): its node's mean and deviation by the class's shape, within half a deviation of the node's least and
        greatest, and the opening; a main agent's first of each its own. A main agent's wait is of the mode `human`
        says, the node's, the class's shape, and the opening of that mode, held to its side of the boundary."""
        col = WAIT if k == "wait" else REPLY
        if human is not None:
            col = when(human, HUMAN, WAIT)
        mean, sd, least, greatest = (at_(row, col + i) for i in range(4))
        band = c.let(bind + "_b", lookup(position, from_=P.pos_edges) - 1)
        npos = len(FIT["pos_edges"])
        opening = P.opening[(WHO[who] * len(OPEN) + OPEN.index(k)) * npos + band]
        z = shaped(c, bind + "_u", who, k)
        if human is not None:
            t = WHO[who] * len(KINDS) + KINDS.index("human")
            z = when(human, P.shapes[P.shape_at[t] + c.ref(bind + "_u")], z)
            opening = when(human, P.opening[(WHO[who] * len(OPEN) + OPEN.index("human")) * npos + band], opening)
        x = min_(greatest + sd // 2, max_(least - sd // 2, mean + sd * z // MS))
        x = min_(MOST[k], x + opening)
        if human is not None:
            x = when(human, max_(x, LOG_HUMAN), min_(x, LOG_HUMAN - 1))
        if who == "main":
            own = c.draw(bind + "_o", normal(0, AGAIN))
            x = when(position == (2 if k == "wait" else 1), at_(row, WAIT0 if k == "wait" else REPLY0) + opening + own, x)
        return exp_(c.let(bind + "_x", x))


    def chain(c, tl, i, who, row, n, first, start, tag):
        """A node's prompt at index i of its loop (`trees.generate`'s `placed` and `prompts`); `first` = (len, seq,
        kept) of prompt 0, `start` = (len, seq) of its class's shared prefix. Its irregular steps stand in their
        order, a unit's together, the units at random among the plain steps: at each free place the chance is the
        units left over the places left, so every choice of places is as likely as another. The walk is carried by
        `prev`: the next entry of `steps`, what is left of a run of plain steps and whether its unit goes on, and
        the units and places left. A step goes back to the agent's own prompt `lag` requests before, in the node's
        own group `tl`. Its names begin with `tag` (V38). Returns (len, out tokens, kept, seq), lengths in blocks,
        `kept` the prompt's leading blocks sent before, or of the shared prefix."""
        N = lambda x: tag + x                                           # noqa: E731
        prev = lambda var, init: c.ref(N(var)).prev(init)               # noqa: E731
        entry, rest, more = prev("entry", at_(row, UNITS)), prev("rest", 0), prev("more", 0)
        left, places = prev("left", at_(row, LEFT)), prev("places", at_(row, PLACES))
        free = c.let(N("free"), (i >= 1) & (rest == 0) & (more == 0))
        if who == "main":                       # its second request's own unit, at its place
            second = free & (i == 1)
            free = c.let(N("free2"), free & (i >= 2))
        opens = c.let(N("opens"), free & (c.draw(N("place_u"), uniform(0, max_(1, places))) < left))
        read = opens | ((i >= 1) & (rest == 0) & (more > 0))
        read = c.let(N("read"), read | second if who == "main" else read)
        code = c.let(N("code"), when(read, P.steps[entry * STEP], PLAIN))
        kind = c.let(N("kind"), code % 4)
        c.let(N("rest"), when(read & (kind == PLAIN), P.steps[entry * STEP + 1] - 1, max_(0, rest - 1)))
        c.let(N("more"), when(read, code // 4, when(i >= 1, more, 0)))
        c.let(N("left"), left - when(opens, 1, 0))
        c.let(N("places"), places - when(free, 1, 0))
        lag = c.let(N("lag"), when(kind == PLAIN, 1, P.steps[entry * STEP + 1]))
        share = c.let(N("share"), when(kind == PLAIN, 0, P.steps[entry * STEP + 2]))
        grown = at_(row, GROWTH) * shaped(c, N("grow_u"), who, "growth")
        if who == "main":
            grown = grown * P.growth_bands[lookup(i, from_=P.growth_edges) - 1] // MS
        new = c.let(N("add"), when(kind == PLAIN, (grown + MS * MS // 2) // (MS * MS), P.steps[entry * STEP + 3]))
        c.let(N("entry"), entry + when(read, 1, 0))
        back = c.let(N("back"), max_(0, i - lag))
        ql = c.let(N("ql"), when(i >= 1, tl.entry(back, "len"), 0))
        longest = P.cap // BL
        keep = when(kind == OVER, min_(share, start[0]), when(kind == CUT, min_(ql, (share * ql + MS // 2) // MS), min_(ql, longest - 1)))
        kept = c.let(N("kept"), when(i == 0, first[2], keep))
        add = max_(when((kind == CUT) & (kept > 0), 0, 1), new)
        ln = c.let(N("len"), when(i == 0, first[0], kept + when(kind == OVER, add, min_(add, longest - kept))))
        sq = c.let(N("seq"), when(i == 0, first[1], cat(prefix(when(kind == OVER, start[1], tl.entry(back, "seq")), kept), fresh(ln - kept))))
        with c.when(n > 1):                     # sent: what its later steps, and a main agent's sub-agents, go back to
            c.publish(tl, len=ln, seq=sq)
        out = c.let(N("out"), max_(1, logged(c, N("reply"), who, row, "reply", i + 1) // 1_000_000))
        return ln, out, kept, sq


    def gap(c, tag, who, row, n, i, human=False):
        """The wait after a node's request, in milliseconds (stage 4, point (2)), a tool's or a main agent's human's
        (~~drawn apart, by the band of the prompt~~ ~~one distribution a node, 2026-12-19~~ a main agent's in two
        modes, 2026-12-21: a human's where the next position is the one its cursor in `turns` stands at, which
        then moves on), by the position of the request that ends it; none after its last."""
        hum = None
        if human:
            cur = c.ref(tag + "tc").prev(at_(row, TURNS))
            hum = c.let(tag + "hw", P.turns[cur] == i + 2)
            c.let(tag + "tc", cur + when(hum, 1, 0))
        return c.let(tag + "gap", when(i + 1 < n, logged(c, tag + "wait", who, row, "wait", i + 2, hum) // 1000, 0))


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

    def pause(c, ns):
        """A wait of the demand, cut at W + M (GitHub issue 3, 2026-12-29): no step starts past it, so a think
        time of days would only hold the run open. A lane so cut stands at W + M, where `step` issues nothing."""
        c.compute(min_(ns, max_(0, WM - demand_now())))

    def step(c, tag, who, ln, kept, out, gp, sq, dem, then=None, turn=None):
        """One step (stage 4, points (3) to (5)), issued when its demand-clock start is before W + M:
        the request to its first token (`ttft`), LMCache's touches and stores, the decode, `then` (what the
        request sets off: helpers, and a main agent's sub-agents), and the gap after it. With `turn`, whether this
        step ends its turn, the request is a part of the measured group `turn` (contract 0.39): a human's turn,
        from its first request to its last one's first token, the decodes, sub-agents, and tools between in it,
        the think time after it not; one the cut at W + M leaves open is reported, not counted. Its
        key is 0: a turn's parts are one until the step that ends it, and the next turn begins anew.
        The group stands for the request's own group, one statement for one, so no draw moves."""
        with c.when(demand_now() < WM):
            # the steady-state start (brief item 97 (b)): before -H_c the demand's time alone; in [-H_c, -h) the caches'
            # work alone; with history_cache_s 0 both are off, and the history is walked whole
            on = P.history_cache_s > 0
            gone = c.let(tag + "gone", when(on & (demand_now() < -P.history_cache_s * 1_000_000_000), 1, 0))
            CM["cache"] = c.let(tag + "cache", when(on & (demand_now() < -P.history_full_s * 1_000_000_000), 1, 0))
            with c.when(gone == 1):
                c.compute(dem)
            with c.when(gone == 0):
                if turn is None:
                    chunk_ops(c, tag, who, sq, out, kept, dem)
                else:
                    with c.group(tag + "turn", measure="turn", key=0, close=turn):
                        chunk_ops(c, tag, who, sq, out, kept, dem)
            c.compute(out * P.decode_ns)
            with c.when(gone == 0):
                finish(c, sq)
            if then is not None:
                then()
            pause(c, gp * 1_000_000)


    def admit(c, tag, sq, out):  # the slot and G1
        """A slot, then the prompt and its reply's blocks held in G1, and the request's window of the
        local layers (2026-12-04: as vLLM's hybrid allocator gives a running request its window's
        blocks, its whole window of `g1_window_bytes`, most requests being longer than it; fresh blocks
        after the prompt's, so they change no hit); the blocks G1 already held."""
        with c.when(CM["cache"] == 0):
            c.acquire("slots", 1, "slot", index=IX["eng"])
        gs = c.let(tag + "gs", cat(sq, fresh(ceil_div(out, BL))))
        gw = c.let(tag + "gw", cat(gs, fresh(WIN_BLOCKS)))
        return c.lookup(LAYER["g1"][IX["eng"]], chunk_keys(gw, 1), tag + "gh", hold="kv")


    def finish(c, sq):
        c.touch(LAYER["g2"][IX["srv"]], chunk_keys(sq, P.per))           # LMCache touches every chunk at a request's end
        c.release("kv")
        with c.when(CM["cache"] == 0):
            c.release("slot")


    L = lambda t: LAYER[t][IX["srv"]]                                  # noqa: E731  a cache of the session's server

    def loaded(c, tag, hit, adapters):
        """The hit, to the first load that failed on any adapter (LMCache 0.5.5's `prefetch_controller.py`: the
        leading run that loaded); each adapter its digit, its keys, their answers, and how many it was asked."""
        for t, arr, ok, cnt in adapters:
            f = c.let(tag + "f" + t, ok.run(0))
            hit = min_(hit, when(f < cnt, arr[f], hit))
        return hit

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
            # a load's `open` answers too: a file an eviction unlinked since the lookup (GitHub issue 4: this server's
            # own on G3, another's too on G4) is gone
            with c.answered(tag + "r3", l3, "store", bind=tag + "ok3") as (j3, ok3):
                with c.loop(tag + "r3k", KVW) as r:
                    native_read(c, c.let(tag + "r3f", final(kv, chunk_key(sq, a3[j3], P.per), r)))
            with c.answered(tag + "r4", l4, "store4", bind=tag + "ok4") as (j4, ok4):
                with c.loop(tag + "r4k", KVW) as r:
                    native_read(c, c.let(tag + "r4f", final(kv4, chunk_key(sq, a4[j4], P.per), r)))
        hit = c.let(tag + "hit", when(fits, loaded(c, tag, h2 + h3, [("3", a3, ok3, l3), ("4", a4, ok4, l4)]), h2))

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
        `ttft`, and `ttft_main`, `ttft_sub`, or `ttft_helper` over the same: the slot and G1's wait, the lookup, the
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
                        with c.when(CM["cache"] == 0):
                            c.acquire("prefill", 1, "pf", index=IX["eng"])
                            c.compute(dem, recompute=P.prefill_b_ns * r + P.prefill_c_fs * r * (found + r // 2) // 1_000_000)
                            c.release("pf")
                        with c.when(CM["cache"] == 1):            # the caches' work alone: the demand's time, no queue
                            c.compute(dem)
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
        live = [c.let(tag + "l" + t[1], when(fits, cnt, 0)) for (t, _, _), cnt in zip(ADAPTERS, counts)]   # none loaded without room
        # the request waits for its lookup and its loads, which each adapter's workers carry (contract
        # 0.26; traced 2026-11-22: an adapter's four threads issue all its calls): worker q of an
        # adapter takes every `store_lanes`-th key from the q-th, behind what the lane already holds
        # two spans in turn: the loads are submitted only once every adapter's lookup has answered
        # (`prefetch_controller.py`, `_transition_to_load_phase`, read 2026-11-23, not traced), so a
        # slow adapter's lookup holds the other's loads; a run reports each span's wait by its name
        with c.group(tag + "lookup", measure="lookup"), c.when(CM["cache"] == 0):
            # the lookup: every key past G2's hit statted in each adapter, whatever the other holds
            # (0.5.5's storage_manager.py), a key it lacks ENOENT
            for t, nsp, wk in ADAPTERS:
                tg = "q" + t[1]
                with c.loop(tag + tg, min_(P.store_lanes, n - h2)) as q:
                    with c.submit(wk, join=True):
                        with c.loop(tag + tg + "i", ceil_div(n - h2 - q, P.store_lanes)) as i:
                            with c.loop(tag + tg + "k", KVW) as r:           # a lookup a rank (E5)
                                c.stat(final(nsp, chunk_key(sq, h2 + q + i * P.store_lanes, P.per), r), expect=["ENOENT"])
        # nothing holds a chunk in an adapter from the lookup to its load: `fs_native`'s eviction passes over no
        # locked key (0.5.5's `eviction_controller.py`, read 2026-12-29, not traced), so a load's `open` may find
        # its file gone, and the hit is the leading run that loaded (GitHub issue 4)
        asked = [c.let(tag + "o" + t[1], when(CM["cache"] == 0, cnt, 0)) for (t, _, _), cnt in zip(ADAPTERS, live)]
        oks = []
        with c.group(tag + "load", measure="load", staging="store"):
            for (t, nsp, wk), arr, cnt in zip(ADAPTERS, loads, asked):
                tg = "r" + t[1]
                with c.answered(tag + tg, cnt, wk, bind=tag + "ok" + t[1]) as (j, ok):
                    with c.loop(tag + tg + "k", KVW) as r:
                        native_read(c, c.let(tag + tg + "f", final(nsp, chunk_key(sq, arr[j], P.per), r)))
                oks.append(ok)
        hit = c.let(tag + "hit", when(fits, loaded(c, tag, h2 + h3, [(t[1], arr, ok, cnt) for (t, _, _), arr, ok, cnt in zip(ADAPTERS, loads, oks, asked)]), h2))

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
            with c.when(CM["cache"] == 0), c.loop(tag + "c" + tr, t2.len) as j:   # a store's check: each chunk statted first, on the adapter's workers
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


    def native_read(a, b):
        """One chunk loaded by LMCache's `fs_native` adapter (the multi-process server, traced 2026-11-22);
        its `open` may answer ENOENT, an eviction having unlinked it since its lookup: this server's own, or on
        a shared adapter another's."""
        a.open(b, "RDONLY", expect=["ENOENT"])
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


    def sent(c, tag, who, tl, row, i, first, start, then=None, human=False):
        """A node's request i, sent, the same statements for every class: its prompt and reply, its wait, its step,
        and its demand, stated last."""
        n = c.ref(tag + "n")
        ln, out, kept, sq = chain(c, tl, i, who, row, n, first, start, tag)
        gp = gap(c, tag, who, row, n, i, human)
        turn = None
        if human:                               # a turn ends at a human's wait, or with the session
            turn = c.let(tag + "human", gp >= P.human_ms) | (i == n - 1)
            most = c.ref(tag + "bl").prev(0)    # the longest prompt so far, the first of equals: its length and place
            c.let(tag + "bi", when(ln > most, i, c.ref(tag + "bi").prev(0)))
            c.let(tag + "bl", max_(most, ln))
        dem = prefill_ns(c, tag, ln, kept)
        step(c, tag, who, ln, kept, out, gp, sq, dem, then, turn)
        demand(c, ln, kept, out, gp, sq)


    def later(c, tag, row):
        """A branch's start: its delay after the end of the request it follows, drawn about the tree's."""
        pause(c, at_(row, DELAY) * exp_(c.draw(tag + "delay", normal(0, AGAIN))))     # ms × 10^6, ns


    def branches(c, tag, index, width, row, body):
        """`width` branches from `row` on, each a lane: those the next request does not wait for, then those it does.
        Whether it waits is the branch's own, and a `parallel`'s `join` is the document's, so the body is written
        twice, its names under `n` and `y` (V38)."""
        for pre, join in (("n", False), ("y", True)):
            with c.parallel(tag + pre + index, width, join=join) as b:
                t = tag + pre + ("_" if tag else index + "_")
                r = b.let(t + "row", row + b.index)
                with b.when(at_(r, JOIN) == int(join)):
                    body(b, t, r)


    def helpers(c, tag, who, row, i, agent, tl_all):
        """The helpers request `i` sets off (brief item 74): a node's count of groups of its class's pool, each after
        a request of its own but the last, placed as `chain` places units; a group's helpers start from
        nothing shared, each in a lane and a timeline group of its own."""
        left = c.ref(tag + "hleft").prev(at_(row, HELPERS))
        places = max_(1, c.ref(tag + "n") - 1) - i
        goes = c.let(tag + "hgo", (places > 0) & (c.draw(tag + "h_u", uniform(0, max_(1, places))) < left))
        c.let(tag + "hleft", left - when(goes, 1, 0))
        g = c.let(tag + "hg", (P.pool_n[0] if who == "sub" else 0) + c.draw(tag + "hg_u", uniform(0, P.pool_n[WHO[who]])))

        def helper(b, t, r):
            later(b, t, r)
            n = b.let(t + "n", at_(r, REQUESTS))
            ln = b.let(t + "fl", at_(r, FIRST))
            first = (ln, b.let(t + "fsq", fresh(ln)), 0)
            own = tl_all.group(agent + (i * TURN + (r - P.pool[2 * g])) + 1)
            with b.loop(t + "i", n) as j:
                sent(b, t, "helper", own, r, j, first, (0, shared(9, 0)))
        return lambda: branches(c, tag, "h", when(goes, P.pool[2 * g + 1], 0), P.pool[2 * g], helper)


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
                    # one of the corpus's sessions, its tree taken whole (brief item 74, 2026-12-19; ~~its class, then one
                    # of the class's rows and its batches~~): `row` its main agent's, the sub-agents' after it
                    tree = sess.draw("tree", uniform(0, len(FIT["trees"])))
                    row = sess.let("row", P.trees[tree * 3])
                    spl = sess.let("spl", P.trees[tree * 3 + 2])              # the sub-agents' shared prefix, in blocks
                    n = sess.let("m_n", at_(row, REQUESTS))
                    # the main agent's shared prefix, its tools and system prompt, `mb` blocks the same in every
                    # session; a first prompt that keeps none of it is a side call sharing nothing
                    f0, fk = sess.let("f0", at_(row, FIRST)), sess.let("fk", min_(at_(row, KEPT), P.mb))
                    f0s = sess.let("f0s", cat(shared(0, fk), fresh(f0 - fk)))
                    mine = sess.index * LANES
                    tl = tl_all.group(mine)                                     # the main agent's own prompts

                    tlo = tl_all.group(mine + OPENS)                            # its sub-agents' first prompts, by their number

                    def opens(first_row, count):
                        """The first prompts of the sub-agents request i sets off, built in the main agent's lane in
                        tree order and published in the session's group `OPENS` (brief item 74, 2026-12-28): one lane
                        publishes them, in its own order, so a sub-agent's prompt never follows the run. Each is cut
                        from the main agent's longest so far when it has its context, else from the sub-agents'
                        shared prefix; one with `open` takes the sub-agent's before it to its kept plus `open`."""
                        with sess.loop("so", count) as k:
                            r = sess.let("so_row", first_row + k)
                            ctx, kp = at_(r, CONTEXT), at_(r, KEPT)
                            ln = sess.let("so_fl", at_(r, FIRST))
                            has = sess.let("so_has", ctx > kp)
                            keep = sess.let("so_fkp", min_(ln, min_(max_(ctx, kp), when(has, sess.ref("m_bl"), spl))))
                            no = sess.let("so_no", r - row - 1)                 # its place among the session's sub-agents
                            to = sess.let("so_to", when(no > 0, min_(min_(keep + at_(r, SIB), tlo.entry(no - 1, "len")), ln), 0))
                            base = when(to > keep, tlo.entry(no - 1, "seq"), when(has, tl.entry(sess.ref("m_bi"), "seq"), shared(1, spl)))
                            cut = max_(to, keep)
                            sq = sess.let("so_fsq", cat(prefix(base, cut), fresh(ln - cut)))
                            sess.publish(tlo, len=ln, seq=sq, kept=keep)

                    def sub(b, t, r):
                        """A sub-agent: its first prompt as `opens` built it."""
                        later(b, t, r)
                        n2 = b.let(t + "n", at_(r, REQUESTS))
                        no = r - row - 1
                        ln = b.let(t + "fl", tlo.entry(no, "len"))
                        keep = b.let(t + "fkp", tlo.entry(no, "kept"))
                        sq = b.let(t + "fsq", tlo.entry(no, "seq"))
                        agent = mine + (r - row) * NODE
                        with b.loop(t + "i", n2) as j:
                            its = helpers(b, t, "sub", r, j, agent, tl_all)
                            sent(b, t, "sub", tl_all.group(agent), r, j, (ln, sq, keep), (spl, shared(1, spl)), its)

                    with sess.loop("i", n) as i:
                        sets = helpers(sess, "m_", "main", row, i, mine, tl_all)
                        # the sub-agents that follow this request: the next rows, as many as start with the first of them
                        nxt = sess.let("m_next", sess.ref("m_after").prev(row + 1))
                        subs = sess.let("m_subs", when(at_(nxt, AT) == i, at_(nxt, TOGETHER), 0))
                        sess.let("m_after", nxt + subs)

                        def then():
                            sets()
                            opens(nxt, subs)
                            branches(sess, "", "s", subs, nxt, sub)
                        sent(sess, "m_", "main", tl, row, i, (f0, f0s, fk), (P.mb, shared(0, P.mb)), then, human=True)
                    sess.demand(tree=tree)                                    # the session's tree, last for the same reason

    node()
    return w


shape("lmcache_local_disk_tiered",
      "A node's engines and their sessions on a timeline: slots, G1 (vLLM's pool), G2 and G3 (LMCache's), G3 the directory under test.", False)
shape("lmcache_local_disk_tiered_g4",
      "A node's engines and their sessions on a timeline: slots, G1 (vLLM's pool), G2, and two L2 adapters, G3 and G4, each a directory under test.", True)

if __name__ == "__main__":
    for wl in Workload._registry:
        wl.write()
