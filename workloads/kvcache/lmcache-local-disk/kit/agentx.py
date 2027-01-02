"""Parameters of the KV-cache abstracts from an agentic-coding trace corpus: SemiAnalysis's
InferenceX AgentX sessions (Claude Code through a proxy, published on HuggingFace as
`semianalysisai/cc-traces-weka-062126` and its 256k-context variant, Apache-2.0).

    curl -L -o traces.jsonl https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/resolve/main/traces.jsonl
    python agentx.py fit traces.jsonl --main-prefix 511 [--traces N] [--bins 20] [--turn-bins 100] [--set name=value]... [--doc TEXT] -o fitted.agentx.params.json
    python agentx.py fit traces.jsonl --main-prefix 511 --replay replay.log serve.log [--context TOKENS] [--set name=value]... -o fitted.PARAMS.json
    python agentx.py reference traces.jsonl [--traces N] [--context TOKENS] -o agentx.reference.json
    python agentx.py log serve.log -o agentx.lmcache.log
    python agentx.py holds traces.jsonl --main-prefix 511 --replay replay.log serve.log [--pool TOKENS] [--timeline engine|paced|serial|rounds] [--service C_IN C_OUT] [--chunk-bytes B] [-o FILE]
    python agentx.py sessions traces.jsonl --main-prefix 511 [--classes 8] [--points 24] [--half even|odd] [--gaps gaps.json] [--bands 50000,...] -o sessions.fit.json
    python agentx.py life traces.jsonl --params ACCELERATOR.params.json [--horizon H_PLUS_W_SECONDS]

One line of the file is one session: `requests` in time order, each with `t` (seconds), `in`
(prompt tokens, a count of 64-token KV blocks), `out` (generated tokens), `hash_ids` (the
prompt's blocks, in order; ids are local to the session), `think_time` (the client's delay
before the request), `api_time`, and a `model`; or a sub-agent group, whose `requests` are
the same, run beside the main agent while it waits.

What the corpus gives, and how the abstracts take it:

  A chain is built by continuity within one agent (the main agent, or a sub-agent group)
  and one model: a request joins the open chain whose last prompt it keeps the most of,
  past the session's sub-agents' shared prefix (their tools and system prompt ~~which every
  agent of the session begins with~~; the main agent's prompts begin with their own,
  2026-10-08: the abstract's two prefixes, never written by a run),
  and starts a chain when it keeps no more than that of any (a session's first request, a
  sub-agent, a side call of a few hundred tokens between an agent's turns, a restart after
  the context was replaced). A request extends its chain when its blocks begin with the
  chain's last prompt, and rewrites it when it keeps a shorter prefix.

  What a session "had stored" is of the request's own model: LMCache keys a chunk by its
  model, so another model's chunks are never a hit (2026-10-15; until then one store per
  session served every model, and 187 of the 393 sessions mix models). A replay serves
  one model, and its fit counts one store per session (`walk`).

  reuse      1, with no none arm: a slot is one agent and serves its own chain, and a
             conversation ends by its length. ~~Sub-agents are chains on other slots, and the
             parent's think time spans their run~~ (2026-11-06: they are the slot's side runs)
  turns      the requests of a main-agent chain, in equal shares: thousands of chains are one
             side call, and the sessions of hundreds of turns hold nearly all the prefix hits
  side       after each main-agent request, the requests of the longest chain of the side
             run before its next (the sub-agents' requests run while it waits, a run lasting
             about as long as its leading sub-agent: its longest chain holds two thirds of a
             run's requests at the median), as a mixture of none and the runs' shares
             (`lanes_of`, DESIGN_REVIEW.md §3.64 note of 2026-11-06)
  side_lanes per side run, the chains it serves in turn: the median distance, in the run's
             requests, between two requests of one chain (sub-agents beside one another)
  side_turns the requests in its run of each chain of a side run but its longest
  side_kind  the kinds of the chains that start in a side run, as `kind` of the main agent's
  trim       0 for a request that extends its chain; for one that keeps a shorter prefix,
             the tokens of the chain's last prompt and reply past the kept prefix, as a
             mixture with the rewrites' share
  turn_in    the tokens a continuing request adds beyond the previous reply: in − previous
             in − previous out, at least 0 ~~, and for a chain's first request in −
             sys_tokens~~ (2026-10-08: that is `first_in`).
             `out` counts tokens the model generated and did not keep (its thinking), so in
             a fifth of the turns the prompt grew by less than the reply and the clipped
             sample overstates growth; the doc of the fitted file says by how much
  first_in   a chain's first prompt past the prefix it opens with: in less its kind's
             prefix or what its session had stored of it (of its model), the longer, at least 0 (a first
             prompt is not a turn's growth; a chain of neither kind often opens with
             another sub-agent type's tools, which the session had stored)
  turn_out   the generated tokens
  think      the client's delay before a request, in nanoseconds
  sys_tokens the main agent's prefix, its tools and system prompt: `--main-prefix`, asked for
             where it is not given (`unstated`, 2027-01-01; 511 blocks for this corpus); ~~the
             length a main-agent prompt most often keeps when it cuts the previous one~~; ~~the
             prefix a sub-agent's first prompt shares with what its session already stored
             (the system prompt and the tool definitions), its median; every chain starts
             past it~~ (2026-10-08: that measure is the sub-agents' prefix, `sub_tokens`)
  sub_tokens the prefix a sub-agent's first prompt shares with what its session already
             stored of its model (its tools and system prompt, which are not the main agent's), its median
  kind       the main agent's chains' first prompts by the prefix they open with: the session's
             main-agent prefix (0), its sub-agents' (1), or neither (2: a tool set changed
             mid-session, or a session without sub-agents). From Anthropic's documentation:
             a prompt is its tools, then its system prompt, then its messages, and a
             sub-agent's tools and system prompt are its own (DESIGN_REVIEW.md §3.63)
  context    the corpus's cap on a prompt (the 990,016-token filter of the 062126 build;
             262,144 in the 256k variant), rounded up to the next chunk
  requests   the chains' requests, all of them; concurrency 1 (one slot), warm 0

  keep       is not in the corpus: what an engine holds is the engine's memory against its
             open sessions, and the proxy saw none. The abstract's default stands in a fit
             of the corpus. `--replay` fits what `replay_agentx.py` sent instead (its log:
             the requests, the first `sessions` of the file as as many slots) and takes
             keep from the server's, as `fit.py` does: per continuing request, the tokens
             the engine held of the chain's kept prefix past ~~the system prompt's whole
             chunks~~ its base (`bases`, 2026-11-06: its kind's prefix or what its session had
             stored when it began, the longer, as `first_in`'s), a prefix held whole being a
             lower bound. The engine can never hold
             the reply (its blocks are not the next prompt's), so the bound is the kept
             prompt, not the prompt and the reply the abstract's `prior` counts. And
             `sys_held` and `sub_held` the same way: of the requests whose engine held none
             of the conversation, the tokens of their prefix it held (a prefix the sessions
             share stays in the engine's own cache).

A fit with `--replay` records the engine it was fitted at as the file's provenance
(`fit.conditions`: the model, its context, the KV pool, LMCache's CPU tier, the slots, and the
replay's seconds per token), since the holds stand for that pool (DESIGN_REVIEW.md §3.64).
`log` reduces the server's log to what `fit --replay` and `holds` read; `holds` simulates
vLLM's prefix cache under the replay and compares its holds with the measured ones.

`reference` is the corpus's own chunk accounting, the thing a dry run at the fitted
parameters is compared with: per request, the whole 256-token chunks its prompt holds, how
many of them the session had stored before of its model (the prefix the store would hit), and how many
are new (stored now), with totals, means, and equal shares.
"""
import argparse, bisect, collections, datetime, json, math, pathlib, re, shlex, statistics, sys

from fit import conditions, kept, write
import gaps

BLOCK = 64                                            # tokens per hash id


WHOLE = ("its block ids hold over the whole trace, and of what its sessions share the kit keeps at most two prefixes: "
         "the main agents', which --main-prefix states, and their sub-agents' common one. Anything else they share would be each "
         "session's own. To take it so, write blocks \"session\" in a prompt trace's first line, or hash_id_scope \"local\" in each session of an "
         "AgentX corpus")


def own_ids(line, path):
    """The session on a line of the corpus at `path`, its block ids its own."""
    d = json.loads(line)
    if d.get("hash_id_scope") == "global":
        raise SystemExit("%s: %s" % (path, WHOLE))
    return d


def shares(values, n):
    v = sorted(values)
    n = min(n, len(v))
    cut = [round(i * len(v) / n) for i in range(n + 1)]
    return {"empirical": {"values": [round(sum(v[a:b]) / (b - a)) for a, b in zip(cut, cut[1:])], "weights": [1] * n}}


def common(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def flatten(requests, out, own=-1, counter=None):
    """Every model request of a session, main agent and sub-agents, in time order, each with
    the id of the sub-agent group it belongs to (−1 for the main agent; a group nested in a
    group is a group of its own)."""
    counter = counter if counter is not None else [0]
    for r in requests:
        if r.get("type") == "subagent":
            g = counter[0]
            counter[0] += 1
            flatten(r["requests"], out, g, counter)
        else:
            out.append((own, r))
    if own == -1:
        out.sort(key=lambda gr: gr[1]["t"])


def shared_prefix(flat, per, model=None, pooled=False):
    """The hash ids of a session's shared prefix (the system prompt and the tool definitions):
    the longest prefix a sub-agent group's first prompt found stored, by `walk`'s rule over
    all the session's requests; empty for a session without sub-agents. With `model`, of
    that model's sub-agents only (another model's tokens are other tokens), and found in that
    model's store only, as LMCache keys a chunk by its model (2026-10-15); `pooled`, or no
    `model`, one store for every model's requests, as one engine serving one model holds them
    (a replay's, `replay_agentx.py`)."""
    store, seen, best = set(), set(), []
    for g, r in flat:
        if model is not None and not pooled and r["model"] != model:
            continue
        h = r["hash_ids"]
        whole = h[:-1]
        ch = [tuple(whole[i:i + per]) for i in range(0, len(whole) - per + 1, per)]
        hit = 0
        for c in ch:
            if c in store:
                hit += 1
            else:
                break
        if g >= 0 and g not in seen and (model is None or r["model"] == model):
            seen.add(g)
            if hit * per > len(best):
                best = h[:hit * per]
        store.update(ch)
    return best


def cuts(flat, kept):
    """Adds to `kept`, a dict, the length each main-agent prompt of a session keeps of the previous one of its
    model when it cuts it, in blocks: the length's list gets this session's count of cuts that keep it."""
    last, here = {}, collections.Counter()
    for g, r in flat:
        if g >= 0:
            continue
        h, p = r["hash_ids"], last.get(r["model"])
        if p is not None and 0 < common(p, h) < len(p) - 1:
            here[common(p, h)] += 1
        last[r["model"]] = h
    for k, n in here.items():
        kept.setdefault(k, []).append(n)


LISTED = 5                                       # the lengths `unstated` lists


def likely(kept):
    """The lengths of `kept` as (blocks, cuts, sessions): the one the most sessions cut to, the one with the most cuts, the next of each in
    turn. By cuts alone one session's retries fill the list; by sessions alone the AgentX corpus's 511, 134 cuts in 2, are not on it."""
    rows = [(k, sum(v), len(v)) for k, v in kept.items()]
    by = (sorted(rows, key=lambda x: (-x[2], -x[1], x[0])), sorted(rows, key=lambda x: (-x[1], -x[2], x[0])))
    return list(dict.fromkeys(x for pair in zip(*by) for x in pair))


def command(argv=None):
    """This command as it was typed, `--main-prefix N` added; `argv`, a `main`'s own arguments in place of the process's."""
    words = list(sys.orig_argv) if argv is None else [sys.argv[0], *argv]
    at = words.index("--") if "--" in words else len(words)
    return shlex.join(words[:at] + ["--main-prefix", "N"] + words[at:])


def unstated(parser, flats, argv=None):
    """Where `--main-prefix` is not given: stops `parser`'s command, exit 2, asking for it, with the lengths the cuts of the sessions
    `flats` (`flatten`'s lists; None, a trace not there yet) make likely (2027-01-01, decided by the user; ~~`most_kept` chose one of
    them by a rule changed four times~~: a block's id is its session's own, so no trace tells a prompt all sessions share from a document
    of one size in each). Returns 0 where no session has a prompt of a main agent, the one case where no length changes anything."""
    kept, n, longest = {}, 0, 0
    for flat in flats or ():
        cuts(flat, kept)
        n, longest = n + 1, max(longest, longest_main(flat))
    if flats is not None and not longest:
        return 0
    say = ["--main-prefix BLOCKS is needed: how long is the system prompt, with its tool definitions, that all your sessions start with?",
           "",
           "Sessions that share it store it once, so its length changes how much is read and written. The trace cannot show it: block",
           "ids are numbered within each session, so a prompt that all share looks the same as a document of one size in each."]
    if kept:
        say += ["", "Likeliest lengths: what main agents kept when they cut a prompt short, in the most sessions or the most often (%d cuts, %d sessions in all)."
                % (sum(map(sum, kept.values())), n), "These are hints; the true length may be another.",
                "  %8s  %8s  %6s  %8s" % ("blocks", "tokens", "cuts", "sessions")]
        say += ["  %8d  %8d  %6d  %8d" % (k, k * BLOCK, c, m) for k, c, m in likely(kept)[:LISTED]]
    elif flats is not None:
        say += ["", "No main agent in this trace cut a prompt short, so it suggests no length."]
    say += ["", "To find it: count the tokens of the system prompt and the tool definitions, divide by %d (the kit counts in 64-token blocks), and drop" % BLOCK,
            "the remainder. If the sessions share none, give 0.", "", "Then run this, with the number in place of N:", "  " + command(argv)]
    parser.error("\n".join(say))


def prefix_said(blocks, longest, whose="given"):
    """A line on the main prefix taken, `whose` it is, and `longest`, the trace's longest main-agent prompt, which it may pass."""
    if not longest:
        return "main prefix %d blocks: no session has a main agent's prompt to begin with it" % blocks
    if blocks > longest:
        return "main prefix %d blocks, %s, is longer than every prompt (the longest %d): no session has it, each one's first prompt is its own" % (blocks, whose, longest)
    return "main prefix %d blocks, %s: %s" % (blocks, whose, "shared by every session with a prompt that long" if blocks else "each session's first prompt is its own")


def longest_main(flat):
    """The longest main-agent prompt of a session, in blocks."""
    return max((len(r["hash_ids"]) for g, r in flat if g < 0), default=0)


def sessions_of(path):
    """Each session of the corpus at `path`, flattened."""
    with open(path) as f:
        for line in f:
            flat = []
            flatten(own_ids(line, path)["requests"], flat)
            yield flat


def main_blocks(path, blocks):
    """The main prefix stated, `blocks`, said on stderr against the corpus at `path`."""
    print("agentx.py: " + prefix_said(blocks, max(map(longest_main, sessions_of(path)), default=0)), file=sys.stderr)
    return blocks


def count_of_blocks(s):
    """An option's value, a count of blocks."""
    if not s.isdecimal():
        raise argparse.ArgumentTypeError("%r is not a count of blocks, 0 or more" % s)
    return int(s)


def main_prefix(flat, blocks, model=None):
    """The hash ids of a session's main-agent prefix: the first `blocks` of its first main-agent
    prompt that long (a prompt is its tools, then its system prompt, then its messages); with
    `model`, of that model's prompts only."""
    for g, r in flat:
        if g < 0 and len(r["hash_ids"]) >= blocks > 0 and (model is None or r["model"] == model):
            return r["hash_ids"][:blocks]
    return []


def prefixes(flat, per, blocks, pooled=False):
    """A session's prefixes by (kind, model): 0 the main agent's, 1 its sub-agents' (`pooled` as
    `shared_prefix` says)."""
    models = {r["model"] for _, r in flat}
    return {(k, m): (main_prefix(flat, blocks, m) if k == 0 else shared_prefix(flat, per, m, pooled)) for k in (0, 1) for m in models}


def walk(path, traces, chunk_tokens, context, played=None, main=0):
    """Per request: its session and its index among the session's requests (`ti`, `fi`), its sub-agent group (`g`, −1 the main agent's), its chain, whether it starts one, in, out, the blocks it keeps of the chain's
    last prompt, think time, and its chunks stored and hit under a store that never evicts,
    one per session and model (LMCache keys a chunk by its model: another model's tokens are
    other tokens, 2026-10-15; until then one per session, and a request counted hits on
    another model's chunks); and the prefix of each sub-agent group's first prompt that the
    session had stored of its model.

    Chains as the module doc says. `in` is a count of 64-token blocks and the last block of
    a prompt is partial as often as not, so its hash differs once the prompt has grown: a
    request that keeps all but that block extends the chain, and the block is left out of
    the chunk accounting. With `played` (a set of (session, index) pairs, `replay_agentx.py`'s),
    only the requests a replay sent: the store and the chains are the server's, one store for
    the session's requests of every model (the replay serves one model). A chain's
    `kind` is the prefix its first prompt opens with: 0 the session's main-agent prefix (the
    first `main` blocks, `main_prefix`), 1 its sub-agents' (`shared_prefix`), 2 neither."""
    per = max(1, chunk_tokens // BLOCK)                # hash ids per chunk
    rows, shared = [], []
    nchain = 0
    with open(path) as f:
        for ti, line in enumerate(f):
            if ti >= traces:
                break
            stores = collections.defaultdict(set)     # the session's store per model (one under a replay)
            flat = []
            flatten(own_ids(line, path)["requests"], flat)
            sys_blocks = collections.Counter()         # per store, the session's shared prefix, in blocks: the longest a sub-agent's first prompt found stored
            lead = prefixes(flat, per, main, played is not None)
            kinds = {}                                 # chain -> its kind
            last = {}                                  # chain -> its last request; chains are keyed by (group, model) and continuity
            seen_group = set()
            for fi, (g, r) in enumerate(flat):
                if r["in"] > context or played is not None and (ti, fi) not in played:
                    continue
                h = r["hash_ids"]
                sk = None if played is not None else r["model"]
                store = stores[sk]
                whole = h[:-1]
                ch = [tuple(whole[i:i + per]) for i in range(0, len(whole) - per + 1, per)]
                hit = 0
                for c in ch:
                    if c in store:
                        hit += 1
                    else:
                        break
                if g >= 0 and g not in seen_group:    # a sub-agent group's first prompt: what of it the session had stored
                    seen_group.add(g)
                    if hit:                            # a group that found nothing has no prefix to measure
                        shared.append(hit * chunk_tokens)
                    sys_blocks[sk] = max(sys_blocks[sk], hit * per)
                # the agent's open chain of this model whose last prompt it keeps the most of, past the shared prefix
                best, kept = None, sys_blocks[sk]
                for c, prev in last.items():
                    if c[0] == (g, r["model"]):
                        k = common(prev["hash_ids"], h)
                        if k > kept:
                            best, kept = c, k
                if best is None:
                    best = ((g, r["model"]), nchain)
                    nchain += 1
                    prev, kept = None, 0
                    p = lead[(0 if g < 0 else 1, r["model"])]
                    kinds[best] = (0 if g < 0 else 1) if p and common(p, h) >= len(p) else 2
                else:
                    prev = last[best]
                    if kept >= len(prev["hash_ids"]) - 1:
                        kept = len(prev["hash_ids"])
                key = best
                rows.append(dict(ti=ti, fi=fi, g=g, chain=key[1], first=prev is None, kind=kinds[key], inp=r["in"], out=r["out"], kept=kept * BLOCK,
                                 prev_in=prev["in"] if prev else 0, prev_out=prev["out"] if prev else 0,
                                 think=r.get("think_time"), stored=len(ch) - hit, hit=hit))
                store.update(ch)
                last[key] = r
    return rows, shared


def replayed(log, server_log):
    """What `replay_agentx.py` sent: its sessions, and per request sent (session, index) ->
    (prompt tokens, the tokens the engine held of it when it was admitted). LMCache logs a
    lookup (`Reqid: ID, Total tokens T, Inference Engine computed tokens: H`) at every step a
    request waits for KV memory, H falling as the running requests evict its prefix, so a
    request's H is its last lookup before its first load or store (`[req_id=ID] Retrieved`,
    `Stored`). LMCache logs in schedule order and the replay in completion order: a request
    is matched by its prompt length, in order of first lookup among equals."""
    lines = open(log).read().splitlines()
    sessions = int(re.match(r"sessions (\d+)", lines[0])[1])
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    total, held, admitted = {}, {}, set()
    for l in open(server_log, errors="replace"):
        l = ansi.sub("", l)
        m = re.search(r"Reqid: (\S+), Total tokens (\d+), Inference Engine computed tokens: (\d+)", l)
        if m:
            total.setdefault(m[1], int(m[2]))
            if m[1] not in admitted:
                held[m[1]] = int(m[3])
            continue
        m = re.search(r"\[req_id=(\S+)\] (Retrieved|Stored)", l)
        if m:
            admitted.add(m[1])
    by_prompt = collections.defaultdict(collections.deque)
    for rid, t in total.items():                   # dicts keep first-lookup order
        by_prompt[t].append(held[rid])
    sent = {}
    for l in lines[1:]:
        m = re.match(r"req \d+ session (\d+) index (\d+) prompt (\d+)", l)
        if m:
            prompt = int(m[3])
            assert by_prompt[prompt], "the server's log has no request of %d prompt tokens: the two logs are not of one run" % prompt
            sent[(int(m[1]), int(m[2]))] = (prompt, by_prompt[prompt].popleft())
    assert not any(by_prompt.values()), "the server's log has requests the replay's does not"
    return sessions, sent

SENT = re.compile(r"req \d+ session (\d+) index (\d+) prompt (\d+) cached \S+ completion (\d+) ([\d.]+)s")
LOOKUP = re.compile(r"Reqid: (\S+), Total tokens (\d+), Inference Engine computed tokens: (\d+)")
ADMIT = re.compile(r"\[req_id=(\S+)\] (Retrieved|Stored)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def service(log):
    """A request's seconds in the replay as c_in × prompt tokens + c_out × reply tokens, least
    squares over the requests the replay's log has (the engine's speed at that load, queueing
    included)."""
    xs = [(int(m[3]), int(m[4]), float(m[5])) for m in map(SENT.match, open(log)) if m]
    sxx, syy, sxy = sum(p * p for p, _, _ in xs), sum(c * c for _, c, _ in xs), sum(p * c for p, c, _ in xs)
    bx, by = sum(p * t for p, _, t in xs), sum(c * t for _, c, t in xs)
    d = sxx * syy - sxy * sxy
    return (bx * syy - by * sxy) / d, (by * sxx - bx * sxy) / d


def trim(server_log, out):
    """The server's log as the kit keeps it: the lines that give the fit's conditions (vLLM's
    arguments and KV size, LMCache's configuration), and per request its first lookup, its
    last before its first load or store (what `replayed` takes), and that load or store
    (when the engine admitted it, what `holds` takes), ANSI codes removed."""
    lines = [ANSI.sub("", l).rstrip("\n") for l in open(server_log, errors="replace")]
    keep, first, last, admitted = set(), set(), {}, set()
    for i, l in enumerate(lines):
        if "non-default args" in l or "GPU KV cache size" in l or "Creating LMCacheEngine with config" in l:
            keep.add(i)
            continue
        m = LOOKUP.search(l)
        if m and m[1] not in admitted:
            if m[1] not in first:
                first.add(m[1])
                keep.add(i)
            last[m[1]] = i
            continue
        m = ADMIT.search(l)
        if m and m[1] not in admitted:
            admitted.add(m[1])
            keep.update((i, last[m[1]]) if m[1] in last else (i,))
    with open(out, "w") as f:
        f.writelines(lines[i] + "\n" for i in sorted(keep))


def stamp(line):
    m = re.search(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d{3})\]", line)
    return datetime.datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S").timestamp() + int(m[2]) / 1000


def engine_times(log, server_log):
    """Per request sent (session, index): when the engine first looked it up and when it
    admitted it (its first load or store), in seconds, matched as `replayed` matches."""
    first, admit, total = {}, {}, {}
    for l in open(server_log, errors="replace"):
        l = ANSI.sub("", l)
        m = LOOKUP.search(l)
        if m:
            first.setdefault(m[1], stamp(l))
            total.setdefault(m[1], int(m[2]))
            continue
        m = ADMIT.search(l)
        if m:
            admit.setdefault(m[1], stamp(l))
    by_prompt = collections.defaultdict(collections.deque)
    for rid in first:
        by_prompt[total[rid]].append(rid)
    times = {}
    for m in map(SENT.match, open(log)):
        if m:
            rid = by_prompt[int(m[3])].popleft()
            times[(int(m[1]), int(m[2]))] = (first[rid], admit.get(rid, first[rid]))
    return times


def simulate(events, blocks, replies, cap):
    """vLLM's prefix cache over the corpus's blocks, `cap` of them: a block in use is counted
    by the requests using it; a freed one joins the LRU queue, a request's freed tail first
    (`free_blocks(reversed(...))`, so its head is evicted last) and leaves it on a hit; a
    request takes its prompt's and its reply's blocks when admitted, evicting from the queue's
    head, and when the queue is empty the last admitted running request is preempted, its
    blocks freed (the FCFS scheduler's `running[-1]`). `events` are (time, 1 admitted or 0
    finished, request) in time order; returns per request the blocks of its prompt held when
    admitted, and the number of preemptions. A preempted request is not readmitted here."""
    ref, queue, running, held = collections.Counter(), collections.OrderedDict(), collections.OrderedDict(), {}
    preempted = 0
    serial = 0

    def free(mine):
        for b in reversed(mine):
            ref[b] -= 1
            if not ref[b]:
                del ref[b]
                queue[b] = True

    for _, admitted, k in events:
        if not admitted:
            free(running.pop(k))
            continue
        h = 0
        for b in blocks[k]:
            if b in queue or b in ref:
                h += 1
            else:
                break
        held[k] = h
        mine = list(dict.fromkeys(blocks[k])) + [("reply", serial + j) for j in range(-(-replies[k] // BLOCK))]
        serial += len(mine)
        for b in mine:                      # what it finds is held first (`touch`), so no preemption below frees it
            if b in queue or b in ref:
                queue.pop(b, None)
                ref[b] += 1
        fresh = [b for b in mine if b not in ref]
        need = len(ref) + len(queue) + len(fresh) - cap
        while need > 0:
            if queue:
                queue.popitem(last=False)
                need -= 1
                continue
            victims = [v for v, m in running.items() if m]
            if not victims:
                break
            free(running[victims[-1]])
            running[victims[-1]] = []
            preempted += 1
        for b in fresh:
            ref[b] += 1
        running[k] = mine
    return held, preempted


def holds(a):
    """Whether the engine's pool explains the holds a replay measured (`DESIGN_REVIEW.md`
    §3.64): `simulate` on the replay's requests, with the block keys `replay_agentx.py` made,
    at `--pool` tokens (the server's own by default), on a `--timeline`: the engine's (each request
    admitted when LMCache first loaded or stored for it, finished when its session's next
    arrived), or one an abstract could compute: `paced` (~~`--clockless`~~, each session back to
    back, a request taking c_in × prompt + c_out × reply seconds, `service`'s fit or `--service`),
    `serial` (one request at a time, the sessions in turn, as an abstract's slots take theirs), or
    `rounds` (each session's next request admitted together, then all finished). Then the storage
    LMCache would see (`lmcache_accesses`, in the replay's order) at the predicted holds and at the
    measured ones: chunk reads and writes, and the reuse distances of the reads after a write and
    after a read at `--chunk-bytes` a chunk (`DESIGN_REVIEW.md` §3.64, note of 2026-11-06)."""
    log, server_log = a.replay
    pool = a.pool or conditions(server_log, 0)["engine_pool_tokens"]
    nsess, sent = replayed(log, server_log)
    mb, per = main_blocks(a.corpus, a.main_prefix), max(1, a.chunk_tokens // BLOCK)
    keys = {}
    with open(a.corpus) as f:
        for ti, line in enumerate(f):
            if ti == nsess:
                break
            flat = []
            flatten(json.loads(line)["requests"], flat)
            at = {b: "sub %d" % p for p, b in enumerate(shared_prefix(flat, per))}
            at.update({b: "main %d" % p for p, b in enumerate(main_prefix(flat, mb))})
            for fi, (_, r) in enumerate(flat):
                keys[(ti, fi)] = [at.get(b, "%d %d" % (ti, b)) for b in r["hash_ids"]]
    reqs = {(int(m[1]), int(m[2])): (int(m[3]), int(m[4]), float(m[5])) for m in map(SENT.match, open(log)) if m}
    order = {s: sorted(i for ss, i in reqs if ss == s) for s in range(nsess)}
    events = []
    if a.timeline == "paced":
        c_in, c_out = a.service or service(log)
        for s, idx in order.items():
            t = 0.0
            for i in idx:
                p, c, _ = reqs[(s, i)]
                events += [(t, 1, (s, i)), (t + c_in * p + c_out * c, 0, (s, i))]
                t += c_in * p + c_out * c
    elif a.timeline in ("serial", "rounds"):
        n = max(map(len, order.values()), default=0)
        for j in range(n):
            now = [(s, idx[j]) for s, idx in sorted(order.items()) if j < len(idx)]
            if a.timeline == "serial":                 # one at a time
                for k in now:
                    events += [(len(events), 1, k), (len(events) + 1, 0, k)]
            else:                                      # the round admitted together, then finished
                events += [(2 * j, 1, k) for k in now] + [(2 * j + 1, 0, k) for k in now]
    else:
        times = engine_times(log, server_log)
        for s, idx in order.items():
            for j, i in enumerate(idx):
                arrived, admitted = times[(s, i)]
                done = times[(s, idx[j + 1])][0] if j + 1 < len(idx) else arrived + reqs[(s, i)][2]
                events += [(admitted, 1, (s, i)), (done, 0, (s, i))]
    events.sort(key=lambda e: (e[0], e[1]))         # at one time, finishes first
    held, preempted = simulate(events, keys, {k: v[1] for k, v in reqs.items()}, pool // BLOCK)
    rows = [(k, p, h, min(held[k] * BLOCK, p - 1)) for k, (p, h) in sorted(sent.items())]
    meas, pred = sum(r[2] for r in rows), sum(r[3] for r in rows)
    near = sum(1 for r in rows if abs(r[2] - r[3]) <= a.chunk_tokens)
    print("pool %d tokens, %s timeline: %d requests, %d preemptions; held tokens measured %d, predicted %d (%.2f); within a chunk %d (%.0f%%); "
          "nothing held (measured, predicted) %d, %d" % (pool, "the engine's" if a.timeline == "engine" else "the " + a.timeline, len(rows), preempted, meas, pred,
                                                        pred / max(1, meas), near, 100 * near / len(rows),
                                                        sum(1 for r in rows if r[2] < a.chunk_tokens), sum(1 for r in rows if r[3] < a.chunk_tokens)))
    chunks = {k: chunk_ids(keys[k], p, per, a.chunk_tokens) for k, (p, _) in sent.items()}
    sent_order = [(int(m[1]), int(m[2])) for m in map(SENT.match, open(log)) if m]
    gib = a.chunk_bytes / 2 ** 30
    q = lambda v, f: sorted(v)[int(f * (len(v) - 1))] * gib if v else 0
    for name, h in (("predicted", {k: p for k, _, _, p in rows}), ("measured", {k: m for k, _, m, _ in rows})):
        acc = lmcache_accesses(sent_order, chunks, h, a.chunk_tokens)
        raw, rar = stack_distances(acc)
        print("storage, %s holds: %d chunk reads, %d chunk writes; read after write p50 %.2f p90 %.2f GiB (n %d), "
              "read after read p50 %.2f p90 %.2f GiB (n %d)" % (name, sum(len(r) for r, _ in acc), sum(len(w) for _, w in acc),
                                                                 q(raw, .5), q(raw, .9), len(raw), q(rar, .5), q(rar, .9), len(rar)))
    if a.out:
        with open(a.out, "w") as f:
            f.writelines("%d %d %d %d %d\n" % (k[0], k[1], p, m, q) for k, p, m, q in rows)


def chunk_ids(keys, prompt, per, chunk_tokens):
    """A prompt's whole chunks as LMCache keys them: each by its whole prefix (a chained hash of
    the block keys), so two prompts share a chunk exactly when they share everything up to its end."""
    out, h = [], None
    for i in range(prompt // chunk_tokens):
        h = hash((h, tuple(keys[per * i:per * (i + 1)])))
        out.append(h)
    return out


def lmcache_accesses(order, chunks, held, chunk_tokens):
    """Per request in `order`: the chunks LMCache 0.5.5 reads and writes (`DESIGN_REVIEW.md` §3.63):
    one range loaded, from the chunk holding the engine's `held` tokens to the store's longest
    prefix hit, and the chunks past the hit stored (a chunk already stored is not written again)."""
    store, out = set(), []
    for k in order:
        ch = chunks[k]
        hit = 0
        while hit < len(ch) and ch[hit] in store:
            hit += 1
        first = held[k] // chunk_tokens
        out.append((ch[first:hit] if hit > first else [], ch[hit:]))
        store.update(ch[hit:])
    return out


def stack_distances(accesses):
    """The block reuse distance of `aeiou dry-run --metrics` over (reads, writes) per request, a
    request's reads before its writes: per read, the distinct chunks touched since that chunk's last
    access, itself included (Mattson's stack distance), as (after a write, after a read)."""
    ops = [(c, k) for rd, wr in accesses for c, k in [(c, "r") for c in rd] + [(c, "w") for c in wr]]
    tree, last, kind = [0] * (len(ops) + 1), {}, {}

    def add(i, v):
        i += 1
        while i < len(tree):
            tree[i] += v
            i += i & -i

    def upto(i):                                       # the sum over [0, i)
        t = 0
        while i > 0:
            t += tree[i]
            i -= i & -i
        return t

    raw, rar = [], []
    for t, (c, k) in enumerate(ops):
        if c in last:
            if k == "r":
                (raw if kind[c] == "w" else rar).append(upto(t) - upto(last[c]))
            add(last[c], -1)
        add(t, 1)
        last[c], kind[c] = t, k
    return raw, rar

def mixture_of(values, n):
    """A count that is mostly 0 (a side run follows one main-agent request in fifty): none with the
    zeros' weight, else `n` equal shares of the rest, so the rest is resolved however rare."""
    some = [v for v in values if v]
    if not some:
        return {"const": 0}
    w = round(len(some) / len(values), 4)
    return {"mixture": [{"weight": round(1 - w, 4), "dist": {"const": 0}}, {"weight": w, "dist": shares(some, n)}]}


def bases(rows, whole, chunk_tokens):
    """Per chain, where its own tokens begin: past its kind's prefix (`whole`, in tokens, by kind)
    or what its session had stored when it began, the longer, as `first_in`'s (`DESIGN_REVIEW.md`
    §3.64, note of 2026-11-06): of a chain of neither kind, the engine holding the other tools'
    prefix it opened with holds none of the chain's own."""
    return {r["chain"]: max(whole[r["kind"]], r["hit"] * chunk_tokens) for r in rows if r["first"]}


def lanes_of(rows):
    """The main agent's lane and the side runs between its requests (`DESIGN_REVIEW.md` §3.64,
    note of 2026-11-06), from `walk`'s rows in each session's order: after each request of the
    main agent (`g` −1), the requests of the longest chain of the side run before its next (`side`,
    0 none: a run lasts about as long as its leading sub-agent, the others being shorter); per
    side run, the chains it serves in turn (`side_lanes`: the median distance, in the run's
    requests, between two requests of one chain, rounded; 1 when no chain of the run goes on in
    it) and the requests in it of each of its other chains (`side_turns`); and per request, the
    session's other requests since its chain's previous one (`gap`, 0 for a chain's first)."""
    side, lanes, rest, gap = [], [], [], {}
    sessions = collections.defaultdict(list)
    for r in rows:
        sessions[r["ti"]].append(r)

    def close(run):
        if run is None:
            return
        n = collections.Counter(r["chain"] for r in run)
        lead = max(n, key=lambda c: (n[c], -min(i for i, r in enumerate(run) if r["chain"] == c)), default=None)
        side.append(n[lead] if run else 0)
        rest.extend(v for c, v in n.items() if c != lead)
        if run:
            seen, d = {}, []
            for i, r in enumerate(run):
                if r["chain"] in seen:
                    d.append(i - seen[r["chain"]])
                seen[r["chain"]] = i
            lanes.append(max(1, round(statistics.median(d))) if d else 1)

    for sess in sessions.values():
        run, last = None, {}
        for i, r in enumerate(sess):
            gap[(r["ti"], r["fi"])] = i - last[r["chain"]] - 1 if r["chain"] in last else 0
            last[r["chain"]] = i
            if r["g"] < 0:
                close(run)
                run = []
            elif run is not None:                  # a sub-agent's request before the session's first of the main agent follows none
                run.append(r)
        close(run)
    return side, lanes, rest, gap


def fit(a):
    sent = None
    if a.replay:
        a.traces, sent = replayed(*a.replay)
    mb = main_blocks(a.corpus, a.main_prefix)                     # over the whole corpus: a property of the application
    rows, shared = walk(a.corpus, a.traces, a.chunk_tokens, a.context, None if sent is None else set(sent), mb)
    sys_tokens = mb * BLOCK                        # the main agent's prefix
    sub_tokens = int(statistics.median(shared)) if shared else 0
    prefix = {0: sys_tokens, 1: sub_tokens, 2: 0}  # by kind
    whole = {k: v // a.chunk_tokens * a.chunk_tokens for k, v in prefix.items()}
    inn, first, out, think, growth, trim = [], [], [], [], [], []
    starts = 0
    for r in rows:
        out.append(r["out"])
        if r["think"] is not None:
            think.append(round(r["think"] * 1e9))
        if r["first"]:
            starts += 1
            first.append(max(0, r["inp"] - max(prefix[r["kind"]], r["hit"] * a.chunk_tokens)))   # past its prefix, or what its session had stored
        else:
            if r["kept"] >= r["prev_in"]:                                   # extends: grew by the kept reply and the new input
                inn.append(max(0, r["inp"] - r["prev_in"] - r["prev_out"]))
                growth.append((r["inp"] - r["prev_in"], r["prev_out"] + inn[-1]))
            else:                                                           # a rewrite: the chain is cut to the kept prefix, then grows by what the request added past it
                trim.append(r["prev_in"] + r["prev_out"] - r["kept"])
                inn.append(max(0, r["inp"] - r["kept"]))
                growth.append((r["inp"] - r["kept"], inn[-1]))
    if not rows:
        raise SystemExit("agentx.py: %s: no request to fit" % a.corpus)
    if not inn or not think:
        raise SystemExit("agentx.py: %s: no request goes on from another of its chain: there is no growth or think time to fit" % a.corpus)
    cont = n_cont = sum(1 for r in rows if not r["first"])
    rewrite = len(trim) / max(1, n_cont)
    n = len(rows)
    lengths = collections.Counter(r["chain"] for r in rows)
    side, lanes, rest, _ = lanes_of(rows)
    starts_in = {r["chain"]: r["g"] >= 0 for r in rows if r["first"]}   # a chain started in a side run, or on the main agent's lane
    side_kinds = collections.Counter(r["kind"] for r in rows if r["first"] and r["g"] >= 0)
    kinds = collections.Counter(r["kind"] for r in rows if r["first"] and r["g"] < 0)
    context = -(-a.context // a.chunk_tokens) * a.chunk_tokens
    sessions = sessions_read(a)
    params = {"concurrency": 1, "warm": 0, "requests": n, "chunk_tokens": a.chunk_tokens, "context": context,
              "sys_prompts": sessions,
              "sys_tokens": sys_tokens, "sys_tokens_min": sys_tokens, "sys_tokens_max": sys_tokens, "sys_local": True,
              "sub_prompts": sessions, "sub_tokens": sub_tokens, "sub_tokens_min": sub_tokens, "sub_tokens_max": sub_tokens,
              "kind": {"empirical": {"values": [0, 1, 2], "weights": [kinds[0], kinds[1], kinds[2]]}},
              "reuse": {"mixture": [{"weight": 0, "dist": None}, {"weight": 1, "dist": {"const": 1}}]},
              "turns": shares([v for c, v in lengths.items() if not starts_in[c]] or [1], a.turn_bins), "retain": n,
              "side": mixture_of(side, a.turn_bins), "side_lanes": shares(lanes or [1], a.bins),
              "side_kind": {"empirical": {"values": [0, 1, 2], "weights": [side_kinds[0], side_kinds[1], side_kinds[2]]}},
              "side_turns": shares(rest or [1], a.turn_bins),
              "turn_in": shares(inn, a.bins), "first_in": shares(first, a.bins), "turn_out": shares(out, a.bins), "think": shares(think, a.bins),
              "trim": {"mixture": [{"weight": round(1 - rewrite, 4), "dist": {"const": 0}}, {"weight": round(rewrite, 4), "dist": shares(trim, a.bins)}]}
              if trim else {"const": 0}}
    if sent is not None:                           # the replay's sessions are its slots, served back to back; keep is the engine's
        keep, pheld = [], {0: [], 1: []}
        base = bases(rows, whole, a.chunk_tokens)
        for r in rows:
            prompt, held = sent[(r["ti"], r["fi"])]
            if r["kind"] < 2 and held < whole[r["kind"]] + a.chunk_tokens:   # no whole chunk of the conversation held: what of its prefix the engine held
                pheld[r["kind"]].append(min(held, prefix[r["kind"]]))
            if not r["first"]:
                prompt, held = sent[(r["ti"], r["fi"])]
                avail = min(r["kept"], prompt)         # the engine can hold the kept prefix only: the reply's blocks are not the next prompt's
                got = min(held, avail)
                keep.append((max(0, got - base[r["chain"]]), got + a.block > avail))   # the engine counts whole blocks
        held_of = lambda v: shares(v, a.bins) if v else {"const": 0}
        params.update(concurrency=a.traces, requests=round(n / a.traces), keep=kept(keep, a.bins, context),
                      sys_held=held_of(pheld[0]), sub_held=held_of(pheld[1]),
                      sys_prompts=1, sub_prompts=1,       # the replay's sessions share both prefixes (replay_agentx.py)
                      think={"const": 0} if not a.time_scale else shares([t * a.time_scale for t in think], a.bins))
    for s in a.set:
        k, v = s.split("=", 1)
        params[k] = json.loads(v)
    over = sum(b for _, b in growth) / max(1, sum(g for g, _ in growth))
    doc = a.doc or ("Fitted by agentx.py to %s (%d sessions): %d requests in %d chains; %.1f%% of continuing requests cut their chain "
                    "(trim) and the chain grows by %.0f%% of the corpus's prompt growth (the reply counted whole where the model kept "
                    "less of it); sys_tokens the main agent's prefix (`--main-prefix`), sub_tokens the median prefix a "
                    "sub-agent's first prompt shares with its session, kind the chains' first prompts by the prefix they open with; keep not measured "
                    "(the proxy saw no engine)." % (
                        a.corpus.rsplit("/", 1)[-1], sessions, n, len({r["chain"] for r in rows}), 100 * rewrite, 100 * over))
    if sent is not None and not a.doc:
        doc = doc.replace("keep not measured (the proxy saw no engine).", "the requests replay_agentx.py sent (%d sessions as %d slots, %d "
                          "requests each, back to back), and keep from the server's log: of %d continuing requests the engine held the "
                          "whole kept prefix in %d." % (a.traces, a.traces, params["requests"], len(keep), sum(w for _, w in keep)))
    conds = None
    if sent is not None:                           # what the holds stand for: the engine, its pool, and its load (§3.64)
        conds = conditions(a.replay[1], a.traces, a.condition)
        c_in, c_out = service(a.replay[0])
        conds.setdefault("latency_s_per_prompt_token", float("%.3g" % c_in))
        conds.setdefault("latency_s_per_reply_token", float("%.3g" % c_out))
    write(a.out, a.abstract, doc, params, conds)
    print("requests %d, chains %d (one request: %d, longest %d), rewrites %.4f of continuations (trim mean %.0f), sys_tokens %d, tokens in %d "
          "(mean %.1f) out %d (mean %.1f), think mean %.1f s, chain growth / corpus growth %.3f" % (
              n, len(lengths), sum(1 for v in lengths.values() if v == 1), max(lengths.values()), rewrite, sum(trim) / max(1, len(trim)),
              sys_tokens, sum(inn), sum(inn) / n,
              sum(out), sum(out) / n, sum(think) / 1e9 / max(1, len(think)), over))


def sessions_read(a):
    """How many of the corpus's sessions `--traces` took: no more than it has."""
    with open(a.corpus) as f:
        return min(a.traces, sum(1 for _ in f))


def reference(a):
    rows, shared = walk(a.corpus, a.traces, a.chunk_tokens, a.context)
    n = len(rows)
    if not n:
        raise SystemExit("agentx.py: %s: no request to count" % a.corpus)
    stored, hit, inp = [r["stored"] for r in rows], [r["hit"] for r in rows], [r["inp"] for r in rows]
    ref = {"corpus": a.corpus.rsplit("/", 1)[-1], "traces": sessions_read(a),
           "chunk_tokens": a.chunk_tokens, "context": a.context, "requests": n, "chains": len({r["chain"] for r in rows}),
           "first": sum(1 for r in rows if r["first"]),
           "chunks_stored": {"total": sum(stored), "mean": round(sum(stored) / n, 2), "shares": shares(stored, a.bins)["empirical"]["values"]},
           "chunks_hit": {"total": sum(hit), "mean": round(sum(hit) / n, 2), "shares": shares(hit, a.bins)["empirical"]["values"]},
           "prompt_tokens": {"mean": round(sum(inp) / n), "shares": shares(inp, a.bins)["empirical"]["values"]},
           "out_tokens": {"total": sum(r["out"] for r in rows), "mean": round(sum(r["out"] for r in rows) / n, 1)},
           "subagent_shared_prefix_tokens": {"median": int(statistics.median(shared)) if shared else 0, "n": len(shared)}}
    with open(a.out, "w") as f:
        json.dump(ref, f, indent=1)
        f.write("\n")
    print("requests %d, chains %d, chunks stored %d (%.2f per request), hit %d (%.1f per request), prompt tokens mean %d" % (
        n, ref["chains"], sum(stored), sum(stored) / n, sum(hit), sum(hit) / n, sum(inp) / n))


def table(v, grid):
    """A quantile table of `v` on `grid` (ending at 1), read back by linear interpolation between its
    points. Its top point is not the largest value: the last segment's mean is its two points'
    midpoint, so the top is set to make that midpoint the mean of the values from the point below it
    up, never past the largest value (brief item 71's held-out rerun, 2026-12-04: with the largest
    value as its top, a sub-agent's tool time drawn from its table averaged 45 s against the
    corpus's 10.9 s, nearly all of it the top 0.1 %)."""
    s = sorted(v)
    if not s:
        return [0.0] * len(grid)
    out = [s[int(g * (len(s) - 1))] for g in grid]
    lo = int(grid[-2] * (len(s) - 1))
    top = s[lo:]
    out[-1] = min(s[-1], 2 * sum(top) / len(top) - out[-2])
    return [round(x, 3) for x in out]


def sessions(a):
    """`sessions`: the session generator's fit (brief item 71; DESIGN_REVIEW.md §3.99, the notes "The
    fifth generator held out" and "The sixth generator, in planned-time order"), the scratch's `gen5`
    fit, read by `lmcache_local_disk_tiered.py`. Sessions are put in `--classes` classes by mean
    prompt, equal shares of the requests; each class has quantile tables, on one grid of
    `--points` equal steps and the tail points .97 to .999, of its sessions' main-agent requests,
    sub-agent batches, step kinds (E extend the tip, O an older tip, F fresh, T trim, D a deep cut,
    M a cut to the main prefix, C a compaction; the main agent's C and M are its prefix breaks, `brk`,
    since 2026-12-08), kept shares, and new tokens; the corpus-wide tables
    are the first prompts, replies, service times, the main agent's gaps labelled a human's (think
    time) or a tool's by `gaps.py`'s classifier (`--gaps`, its table recorded as `gaps`) ~~and the
    steps a turn they make~~, in bands of the prompt before the gap (`--bands`; per band a human's
    table, a tool's, and the human's share, item 83 (e), 2026-12-05), a sub-agent's gaps (all a tool's), growth, batch sizes, spawn points, and
    synchrony (DESIGN_REVIEW.md §3.100, "Stage 4's points" (1) and (2): the long-gap state retired). A
    class's per-session draws (~~`n_main`, `n_batch`,~~ `sp`, `t2`, ~~`dfrom`~~) are its values, not a table
    (item 83 (e)); since 2026-12-09 a session's traits are drawn together, its row of the class's `sess`,
    `[n_main, has_sub, n_batch, sp, fo, fg]` (`fo` its replies' mean, `fg` its gaps' geometric mean, its
    pace, divided out of the reply and gap tables), with the main agent's opening by the position of its
    request (`pos_edges`, `prof_out`, `prof_gap`), and a batch synchronous by its size (`p_sync_size`). The main agent's prefix breaks (`brk`, brief item 74, 2026-12-08, replacing a
    compaction's threshold, `dfrom` and `p_nodeep`, and its `keepC` and `cutnewC`): every block past a
    break is new, a block's hash covering every token before it; by band of the prompt before
    (`--break-bands`), each kind's share of the main agent's requests from the third on, a cut (under
    0.7 of the prompt before), a re-send (0.7 to 1.1), or a grow (past 1.1), and as values each
    kind's depth (tokens kept), a cut's new tokens, a re-send's ratio, and a grow's size. The main
    agent's second prompt by the first's length (2026-12-09): after a side call its size, a class's `t2`;
    after a first as long as the shared prefix what it adds past all of it, `t2_ext` (~~`t2_new`~~). Blocks of 64 tokens (the corpus's
    `hash_ids`) in chunks of 256. `--half even|odd` fits on half the sessions (the held-out check)."""
    SUB = {"even": 0, "odd": 1}.get(a.half)
    K, POINTS = a.classes, a.points
    BL, CT = 64, 256
    MB = main_blocks(a.corpus, a.main_prefix)
    GT = json.loads(pathlib.Path(a.gaps).read_text())   # the gaps' classifier (gaps.py train)
    EDGES = [int(x) for x in a.bands.split(',')]
    BEDGES = [int(x) for x in a.break_bands.split(',')]
    BRK = dict(n=[0] * (len(BEDGES) + 1), cut=[0] * (len(BEDGES) + 1), resend=[0] * (len(BEDGES) + 1), grow=[0] * (len(BEDGES) + 1),
               depth_cut=[], depth_resend=[], depth_grow=[], cut_new=[], ratio=[], grow_to=[])
    BAND = {w: [[] for _ in range(len(EDGES) + 1)] for w in ('human', 'tool')}
    GRID = [i / POINTS for i in range(POINTS + 1)] + [.97, .99, .995, .999]; GRID = sorted(set(GRID))
    def tab(v):
        return table(v, GRID)

    def values(v):
        """A class's per-session draws as its values, one drawn uniformly (item 83 (e), 2026-12-05):
        a class of 16 to 92 sessions on the shared grid put its largest tenth in the table's last
        0.1 %, so the generator drew 14 % fewer main-agent requests than the corpus has; none, 0."""
        return {'values': sorted(float(x) for x in v) or [0.0]}
    sess = []
    GL = collections.defaultdict(list); GLK = collections.defaultdict(collections.Counter); PROF = collections.defaultdict(list)
    POS = collections.defaultdict(list)             # a main reply's or gap's position: the request's, the request after the gap's
    BANDP = {w: [[] for _ in range(len(EDGES) + 1)] for w in ('human', 'tool')}
    with open(a.corpus) as f:
        for ti, line in enumerate(f):
            if SUB is not None and ti % 2 != SUB: continue
            d = json.loads(line); fl = []; flatten(d['requests'], fl)
            if not fl: continue
            s = dict(ti=ti, n=len(fl), inn=[r['in'] for _, r in fl], steps=collections.defaultdict(collections.Counter), rate=collections.defaultdict(list), fresh=collections.defaultdict(list),
                     keepT=collections.defaultdict(list), keepD=collections.defaultdict(list), cutnew=collections.defaultdict(list), turns=collections.defaultdict(list), step2=collections.Counter(), t2=[], rw=collections.defaultdict(list), cutnewT=collections.defaultdict(list), small=0)
            rm = 0; store = set(); subseen = False; prof = []; sp0 = shared_prefix(fl, CT // BL); lastk = {}; tips = collections.defaultdict(list); grp = collections.defaultdict(list); deltas = collections.defaultdict(list); wr = 0; idx = collections.Counter()
            prev = {}
            for g, r in fl:
                who = 'main' if g < 0 else 'sub'; h = r['hash_ids']; T = tips[g]; grp[g].append(r); i = idx[g]; idx[g] += 1
                ch = chunk_ids(h, r['in'], CT // BL, CT); new = sum(1 for x in ch if x not in store)
                store.update(ch)
                rm = max(rm, r['in']) if who == 'main' else rm
                s.setdefault('outs', []).append((who, r['out'], i)); GL['api_' + who].append(r.get('api_time', 0.0))
                p = prev.get(g); c = common(p, h) if p is not None else 0
                wr += r['in'] // CT - min(c * BL // CT, r['in'] // CT); prev[g] = h
                if not T:
                    GL['first_' + who].append(r['in']) if who == 'main' else GL['sub_first'].append(r['in'])
                    if who == 'sub':
                        has = common(sp0, h) * BL >= 12800 if sp0 else False
                        GL['has_sp'].append(1 if has else 0)
                        if subseen and has: GL['sub_past'].append(new * CT)
                        if not has: GL['first_new'].append(new * CT)
                        subseen = True
                else:
                    best, bi = 0, -1
                    for j, q_ in enumerate(T):
                        cc = common(q_, h)
                        if cc >= best and cc > 0: best, bi = cc, j
                    if bi < 0:
                        k = 'F'
                        if not (who == 'main' and i == 1):  # the second prompt has its own tables (2026-12-07)
                            s['fresh'][who].append(r['in']); GL['fnew_' + who].append(new * CT)   # what it writes, in tokens, not a share of its size
                    else:
                        q_ = T[bi]; n = len(T) - 1 - bi
                        if best >= len(q_) - 1:
                            k = 'E' if n == 0 else 'O'
                            if n: GL['older'].append(n)
                            GL['ext_full'].append(1 if best == len(q_) else 0)
                            d_ = r['in'] - len(q_) * BL
                            deltas[g].append(d_)
                            if g < 0: prof.append((i, d_))
                        else:
                            kept = min(1.0, max(0, r['in'] - new * CT) / (len(q_) * BL))
                            if best <= .9 * len(q_) and who == 'main' and len(q_) * BL >= .5 * rm:  # a compaction: the session's large context cut
                                k = 'C'
                            elif abs(best - MB) <= 1: k = 'M'
                            elif best > .9 * len(q_): k = 'T'; s['keepT'][who].append(kept)
                            else: k = 'D'; s['keepD'][who].append(kept)
                        if k == 'T': s['cutnewT'][who].append(new * CT)
                        elif k in 'DM': s['cutnew'][who].append(new * CT)
                        T.pop(bi)
                    # the main agent's prefix break (2026-12-08): by band of the prompt before it, against which
                    # its size and depth (the blocks it keeps of it) are measured; none is a step kind
                    brk = who == 'main' and i >= 2 and k in ('C', 'M')
                    if who == 'main' and i >= 2:
                        bd = bisect.bisect_right(BEDGES, len(p) * BL); BRK['n'][bd] += 1
                        if brk:
                            ratio = len(h) / len(p); bk = 'cut' if ratio < 0.7 else 'resend' if ratio < 1.1 else 'grow'
                            BRK[bk][bd] += 1; BRK['depth_' + bk].append(c * BL)
                            if bk == 'cut': BRK['cut_new'].append((len(h) - c) * BL)
                            elif bk == 'resend': BRK['ratio'].append(ratio)
                            else: BRK['grow_to'].append(len(h) * BL)
                    if who == 'main' and i == 1:
                        # the second prompt by the first's length (2026-12-09): after a first as long as the
                        # shared prefix, what it adds past the whole first (82 of 82 keep it); after a side
                        # call, its size (the prefix, then new; ~~`t2_new`, what it wrote past the store and
                        # the prefix, one table for both~~, its writes 29 % too many)
                        f0 = grp[-1][0]['hash_ids']
                        if len(f0) >= MB: GL['t2_ext'].append(max(0, len(h) - common(f0, h)) * BL)
                        else: s['t2'].append(r['in'])
                        s['step2'][k] += 1
                    elif brk: pass
                    elif lastk.get(g) in ('Fs', 'Fb'): GLK[who + lastk[g]][k] += 1
                    else:
                        s['steps'][who][k] += 1
                        if who == 'main' and bi >= 0 and len(q_) * BL < .5 * rm: s['small'] += 1   # a tip a deep cut may take: a large one's is a compaction
                    lastk[g] = ('Fs' if max(len(x) * BL for x in T) > r['in'] else 'Fb') if k == 'F' else k
                T.append(h); del T[:-16]
            for g, v in deltas.items():
                who = 'main' if g < 0 else 'sub'
                if len(v) >= 3:
                    m = sum(v) / len(v); s['rate'][who].append(m); s['rw'][who] += [m] * len(v)
                    GL['z_' + who] += [x / m for x in v if m > 0]
            ms_ = s['steps']['main']; s['dshare'] = (ms_['D'] + ms_['M']) / max(1, sum(ms_.values()))
            s['wpr'] = wr / len(fl); s['mean'] = sum(s['inn']) / len(fl); s['main'] = sum(1 for g, _ in fl if g < 0) / len(fl)
            M = grp.get(-1, []); s['n_main'] = max(1, len(M))
            s['sub_turns'] = [len(v) for g, v in grp.items() if g >= 0]; s['n_sub'] = len(s['sub_turns'])
            s['sp'] = len(shared_prefix(fl, CT // BL))
            # the session's pace (2026-12-09): `fo`, its replies' mean, and `fg`, its gaps' geometric mean
            # (each at least 0.05 s, so a human's long pause sets no session's pace); the tables take what
            # is left once they are divided out (between sessions 14 % of the corpus's log-reply variance
            # and 15 % of its log-gap variance, 2 % and 6 % drawn apart)
            s['fo'] = max(1.0, sum(x for _, x, _ in s['outs']) / len(s['outs']))
            for w_, x, i_ in s['outs']:
                GL['out_' + w_].append(x / s['fo'])
                if w_ == 'main': POS['out'].append(i_ + 1)
            gall = [max(0.0, b['t'] - a['t'] - a.get('api_time', 0.0)) for v in grp.values() for a, b in zip(v, v[1:])]
            s['fg'] = math.exp(sum(math.log(max(0.05, x)) for x in gall) / len(gall)) if gall else 1.0
            for g, v in grp.items():
                who = 'main' if g < 0 else 'sub'
                gs_ = [max(0.0, b['t'] - a['t'] - a.get('api_time', 0.0)) for a, b in zip(v, v[1:])]
                GL['idle_' + who] += gs_
                if who == 'sub':                    # nobody types to a sub-agent: its gaps are its tools'
                    GL['tool_sub'] += [x / s['fg'] for x in gs_]
                    continue
                # the main agent's: each gap a human's (think time, a turn's end) or a tool's, by the
                # classifier on the gap alone (`gaps.py`), in the band of the prompt before it (item 83
                # (e), 2026-12-05: the corpus's gap grows with the context, 0.6 s at the median under
                # 50k tokens and 7.9 s over 400k, a human's 10 % to 24 %, which a turn's steps drawn
                # apart from the prompt missed)
                for j_, (a_, x_) in enumerate(zip(v, gs_)):
                    k_ = bisect.bisect_right(EDGES, a_['in'])
                    w_ = 'human' if gaps.classify(GT, x_) == 'human' else 'tool'
                    BAND[w_][k_].append(x_ / s['fg']); BANDP[w_][k_].append(j_ + 2)
            S = sorted((v[0]['t'], max(r['t'] + r.get('api_time', 0) for r in v), g) for g, v in grp.items() if g >= 0)
            i = 0; bs = []
            while i < len(S):
                j = i; e = S[i][1]
                while j + 1 < len(S) and S[j + 1][0] < e: j += 1; e = max(e, S[j][1])
                bs.append(j - i + 1); GL['batch'].append(j - i + 1)
                GL['sync'].append(1 if not any(S[i][0] + 1 < r['t'] < e for r in M) else 0)
                GL['spawn'].append(sum(1 for r in M if r['t'] < S[i][0]) / max(1, len(M)))
                i = j + 1
            for i_, d_ in prof: PROF[i_ * 10 // max(1, len(M))].append(d_)
            s['n_batch'] = len(bs); s['maxin'] = max(s['inn'])
            sess.append(s)
    if not sess:
        raise SystemExit("agentx.py: %s: no request to fit" % a.corpus)
    if not any(PROF.values()) or not sum(sum(v) for v in PROF.values()):
        raise SystemExit("agentx.py: %s: no request of a main agent extends a prompt before it: there is no growth to fit" % a.corpus)
    by = sorted(sess, key=lambda x: x['mean'])
    W = sum(x['n'] for x in sess); bins, cur, acc = [], [], 0
    for x in by:
        cur.append(x); acc += x['n']
        if acc >= W * (len(bins) + 1) / K and len(bins) < K - 1: bins.append(cur); cur = []
    if cur: bins.append(cur)                        # none is left when the last session filled a class: fewer classes than asked
    def mix(v):
        c = collections.Counter()
        for x in v: c.update(x)
        n = sum(c.values())
        return {k: round(c[k] / n, 5) for k in 'EOFTDM' if c[k]} if n else {'E': 1.0}
    rw_ = lambda xs, f: sum(x[f] * x['n'] for x in xs) / sum(x['n'] for x in xs)
    C = []
    for b in bins:
        def col(f, who): return [y for x in b for y in x[f][who]]
        # a session's traits drawn together, its row (2026-12-09; ~~`n_main`, `p_sub`, `n_batch`, `sp`
        # each drawn apart~~): `sp` is left a table of the class's sub-agents' shared prefixes, a row's 0
        # (a single sub-agent, nothing to share) drawn from it
        C.append(dict(weight=len(b), target=rw_(b, 'mean'), target_wpr=rw_(b, 'wpr'), target_main=rw_(b, 'main'),
            sess=[[x['n_main'], 1 if x['n_sub'] else 0, x['n_batch'], x['sp'], x['fo'], x['fg']] for x in b],
            sp=values([x['sp'] for x in b if x['n_sub'] and x['sp']]),
            t2=values([y for x in b for y in x['t2']]),
            main=dict(dshare=tab([x['dshare'] for x in b]), steps=mix([x['steps']['main'] for x in b]), rate=tab(col('rw', 'main')), fresh=tab(col('fresh', 'main')), keepT=tab(col('keepT', 'main')), keepD=tab(col('keepD', 'main')), cutnew=tab(col('cutnew', 'main')), cutnewT=tab(col('cutnewT', 'main')), p_D_small=sum(x['steps']['main']['D'] for x in b) / max(1, sum(x['small'] for x in b))),
            sub=dict(steps=mix([x['steps']['sub'] for x in b]), rate=tab(col('rw', 'sub')), fresh=tab(col('fresh', 'sub')), keepT=tab(col('keepT', 'sub')), keepD=tab(col('keepD', 'sub')), cutnew=tab(col('cutnew', 'sub')), cutnewT=tab(col('cutnewT', 'sub')), turns=tab([y for x in b for y in x['sub_turns']]))))
    for k in ('fnew_main', 'fnew_sub', 't2_ext'):
        GL[k]                                           # the generator reads them, empty or not
    # the main agent's opening by the position of its request (2026-12-09): a reply's mean against the
    # session's (arithmetic) and a gap's against the session's (geometric, the gap's position the request
    # after it), each divided out of its tables; in the corpus a session's first reply is 0.16 of its
    # mean and the gap before its second request 0.07 of its gaps', which drawn alike were near 1
    PE = [1, 2, 3, 6, 11, 21, 41, 81]
    pb = lambda k: bisect.bisect_right(PE, k) - 1            # noqa: E731
    def opening(v, pos, lg):
        f = (lambda x: math.log(max(0.05, x))) if lg else (lambda x: x)
        m = sum(map(f, v)) / max(1, len(v)); acc = collections.defaultdict(list)
        for x, p in zip(v, pos): acc[pb(p)].append(f(x))
        return [((math.exp(sum(acc[j]) / len(acc[j]) - m) if lg else sum(acc[j]) / len(acc[j]) / m) if acc[j] and (lg or m) else 1.0) for j in range(len(PE))]
    PO = opening(GL['out_main'], POS['out'], False)
    GL['out_main'] = [x / PO[pb(p)] for x, p in zip(GL['out_main'], POS['out'])]
    PG = opening([x for w in BAND for t in BAND[w] for x in t], [p for w in BANDP for t in BANDP[w] for p in t], True)
    for w in BAND:
        BAND[w] = [[x / PG[pb(p)] for x, p in zip(t, tp)] for t, tp in zip(BAND[w], BANDP[w])]
    print('the main agent\'s opening by position %s: reply %s, gap %s' % (PE, [round(x, 2) for x in PO], [round(x, 2) for x in PG]))
    G = {k: tab(v) for k, v in GL.items() if k not in ('ext_full', 'sync', 'has_sp')}
    G['pos_edges'], G['prof_out'], G['prof_gap'] = PE, PO, PG
    ov = sum(sum(v) for v in PROF.values()) / sum(len(v) for v in PROF.values()); G['prof'] = [round(sum(PROF[d]) / max(1, len(PROF[d])) / ov, 3) for d in range(10)]; G['p_has_sp'] = sum(GL['has_sp']) / max(1, len(GL['has_sp'])); print('growth profile', G['prof'], 'p_has_sp %.2f' % G['p_has_sp'])
    G['gaps'] = {k: GT[k] for k in ('bins', 'source', 'evaluated')}
    G['band_edges'] = EDGES
    G['think_band'] = [tab(x) for x in BAND['human']]
    G['tool_band'] = [tab(x) for x in BAND['tool']]
    G['p_human_band'] = [len(h) / max(1, len(h) + len(t)) for h, t in zip(BAND['human'], BAND['tool'])]
    print('a human\'s gap by band of the prompt before it', [round(x, 3) for x in G['p_human_band']])
    G['afterF'] = {w: {k: v / sum(c.values()) for k, v in c.items()} for w, c in GLK.items()}; print('after a fresh prompt', G['afterF'])
    nb_ = [max(1, x) for x in BRK['n']]
    G['brk'] = dict(edges=BEDGES, h_cut=[x / n for x, n in zip(BRK['cut'], nb_)], h_resend=[x / n for x, n in zip(BRK['resend'], nb_)],
                    h_grow=[x / n for x, n in zip(BRK['grow'], nb_)], depth_cut=values(BRK['depth_cut']), depth_resend=values(BRK['depth_resend']),
                    depth_grow=values(BRK['depth_grow']), cut_new=values(BRK['cut_new']), resend=values(BRK['ratio']), grow_to=values(BRK['grow_to']))
    print('prefix breaks a main request by band (cut, re-send, grow)', [[round(G['brk'][k][j], 4) for k in ('h_cut', 'h_resend', 'h_grow')] for j in range(len(nb_))])
    G['p_ext_full'] = sum(GL['ext_full']) / len(GL['ext_full']); BS = collections.defaultdict(list)
    for n_, y_ in zip(GL['batch'], GL['sync']): BS[min(n_, 6)].append(y_)
    # a batch synchronous by its size (2026-12-09; ~~one share, 0.77~~): in the corpus 0.87 of single sub-agents, 0.27 of six or more
    G['p_sync_size'] = [sum(BS[k]) / max(1, len(BS[k])) for k in range(1, 7)]; print('a batch synchronous by size', [round(x, 2) for x in G['p_sync_size']])
    G['cap'] = max(x['maxin'] for x in sess); G['mb'] = MB; G['grid'] = GRID
    with open(a.out, 'w') as f_:
        json.dump(dict(classes=C, glob=G), f_)
    def count(o): return 1 if not isinstance(o, (dict, list)) else sum(count(v) for v in (o.values() if isinstance(o, dict) else o))
    print('sessions %d in %d classes; generator numbers (without the shared grid): %d' % (len(sess), len(C), count(C) + count(G) - len(GRID)))


def life(a):
    """`life`: E[min(L, H + W)] of a session's length L on the demand clock, the divisor of a copy's
    arrivals (DESIGN_REVIEW.md §3.100, "Stage 4's points" (6): `sessions_copy × (H + W + M) ÷
    life_s` sessions a copy, about `sessions_copy` of them alive at W). L is the main agent's
    session as the corpus has it with its compute replaced by P3's: from its first request to the
    end of its last, each request's gap after the one before as measured (its tools', its human's,
    and its sub-agents' time) and its compute, prefill of the tokens it adds past what it keeps of
    the request before, a + b·n + c·n·(p + n/2) at their position p, and decode, `out × decode_ns`;
    the constants from `--params`, a parameter file's defaults (the accelerator fragment). The
    generator's sessions follow the fit of these, so this is interim, as the constants are.
    Writes nothing; prints `life_s` and the mean L."""
    v = json.loads(pathlib.Path(a.params).read_text())["params"]
    k = {n: v[n]["default"] for n in ("prefill_a_ns", "prefill_b_ns", "prefill_c_fs", "decode_ns")}
    horizon = a.horizon
    ls = []
    with open(a.corpus) as f:
        for line in f:
            m = [r for r in json.loads(line)["requests"] if r.get("type") != "subagent"]
            if not m:
                continue
            t, prev = 0.0, None
            for r in m:
                kept = common(prev["hash_ids"], r["hash_ids"]) * 64 if prev is not None else 0
                kept = min(kept, r["in"])
                n = r["in"] - kept
                ns = k["prefill_a_ns"] + k["prefill_b_ns"] * n + k["prefill_c_fs"] * n * (kept + n // 2) // 1_000_000 + r["out"] * k["decode_ns"]
                if prev is not None:
                    t += max(0.0, r["t"] - prev["t"] - prev.get("api_time", 0.0))
                t += ns / 1e9
                prev = r
            ls.append(t)
    e = sum(min(x, horizon) for x in ls) / len(ls)
    print("sessions %d: mean L %.0f s; E[min(L, %d s)] = life_s %d" % (len(ls), sum(ls) / len(ls), horizon, round(e)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fit", "reference", "holds", "log", "sessions", "life"])
    ap.add_argument("corpus")
    ap.add_argument("--abstract", default="lmcache_local_disk")
    ap.add_argument("--traces", type=int, default=10 ** 9, help="use the first N sessions")
    ap.add_argument("--main-prefix", type=count_of_blocks, metavar="BLOCKS",
                    help="fit, holds, sessions: required: the blocks of 64 tokens every session's first prompt shares, its system prompt and tool definitions, 0 for none "
                         "(511 for the AgentX corpus); without it the command stops and lists the likeliest")
    ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--turn-bins", type=int, default=100, help="shares of `turns`: the long sessions hold the prefix hits, so its tail needs resolving")
    ap.add_argument("--chunk-tokens", type=int, default=256)
    ap.add_argument("--context", type=int, default=990_016, help="requests with longer prompts are skipped (the corpus's own cap)")
    ap.add_argument("--replay", nargs=2, metavar=("LOG", "SERVER_LOG"),
                    help="fit: the requests replay_agentx.py sent (its log), and keep from the server's (LMCache's line per request)")
    ap.add_argument("--time-scale", type=float, default=0.0, help="--replay: the replay's own (0: think 0)")
    ap.add_argument("--block", type=int, default=16, help="--replay: tokens in a block of the engine's own cache")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--doc", default="")
    ap.add_argument("--condition", action="append", default=[], metavar="NAME=VALUE", help="fit --replay: a condition the server's log lacks")
    ap.add_argument("--pool", type=int, default=0, help="holds: the engine's KV pool in tokens (default: the server's)")
    ap.add_argument("--timeline", choices=["engine", "paced", "serial", "rounds"], default="engine",
                    help="holds: the engine's own; or sessions back to back at --service's cost; or one request at a time, the sessions in turn; or each session's next together")
    ap.add_argument("--service", type=float, nargs=2, metavar=("C_IN", "C_OUT"), help="holds --timeline paced: seconds per prompt and per reply token")
    ap.add_argument("--chunk-bytes", type=int, default=3145728, help="holds: a chunk's bytes, for the reuse distances (the replays' Qwen2.5-0.5B: 12 KiB a token)")
    ap.add_argument("--classes", type=int, default=8, help="sessions: classes of sessions, by mean prompt")
    ap.add_argument("--points", type=int, default=24, help="sessions: equal steps of the quantile grid (its tail points added)")
    ap.add_argument("--half", choices=["even", "odd"], help="sessions: fit on half the sessions")
    ap.add_argument("--bands", default="50000,100000,200000,400000",
                    help="sessions: the edges of the bands of the prompt before a main-agent gap, tokens")
    ap.add_argument("--break-bands", default="25000,50000,75000,100000,150000,200000,300000,400000,600000,800000",
                    help="sessions: the edges of the bands of the prompt before a main-agent prefix break, tokens")
    ap.add_argument("--gaps", default=str(pathlib.Path(__file__).resolve().parent / "gaps.json"),
                    help="sessions: the gaps' classifier, `gaps.py train`'s table (default: the kit's)")
    ap.add_argument("--params", help="life: a parameter file whose defaults give the compute constants (the accelerator fragment)")
    ap.add_argument("--horizon", type=int, default=1800, help="life: H + W, in seconds")
    ap.add_argument("-o", "--out", help="fit, reference: the file; holds: per request, session index prompt measured predicted")
    a = ap.parse_args()
    if a.what == "life":
        if not a.params:
            ap.error("life needs --params")
        return life(a)
    if a.what != "holds" and not a.out or a.what == "holds" and not a.replay:
        ap.error("fit, reference, log, and sessions need -o; holds needs --replay")
    if a.what == "log":                            # its one argument is the server's log
        return trim(a.corpus, a.out)
    if a.what != "reference" and a.main_prefix is None:
        a.main_prefix = unstated(ap, sessions_of(a.corpus))
    {"fit": fit, "reference": reference, "holds": holds, "sessions": sessions}[a.what](a)


if __name__ == "__main__":
    main()
