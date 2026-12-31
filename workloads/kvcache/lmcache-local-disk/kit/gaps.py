"""Which gaps between an agent's model requests are a human's and which a tool's: a classifier on the
gap alone, trained on a corpus that labels them, for one that does not (DESIGN_REVIEW.md §3.100, the
notes "Load points and the SLA, under debate", "Decided: the generator's timing is `062126`'s own,
classified", and "Stage 4's points"; brief item 83 (i)).

    curl -L -o cc-traces-0.jsonl https://huggingface.co/datasets/semianalysisai/cc-traces-0/resolve/main/data/train.jsonl
    python gaps.py train cc-traces-0.jsonl -o gaps.json

The labelled corpus is SemiAnalysis's `cc-traces-0` (Hugging Face, 2026-04-16, 228 Claude Code
sessions; no licence stated, no card or licence tag, checked 2026-12-22, so it is read, never
redistributed): each request carries its input's types and its reply's stop, so a request whose input
holds a `tool_result` follows a tool, and any other follows a human's input. Its sub-agents' requests
are in the session's one list; the main agent is the chain an agent with one request in flight and a
growing context makes, the one that starts first (`main_chain`), a heuristic that keeps a median 85 %
of a session's requests, so the labels are close, not exact.

The feature is the gap, from a request's end (`t` + `api_time`) to the next request's `t`, in
half-decade bins; the classifier is naive Bayes over that one feature, which is a label per bin
(`train`): the token counts were tried and dropped, since `062126` counts `in` differently and a
classifier that reads them does not transfer (the note "Each session's gaps scaled by its median
gap"). Its accuracy is measured on half the sessions with the other half trained (`evaluate`) and
recorded in the table; the table itself is trained on all of them.

What it writes: the bins' labels, the bins' counts of each label, the accuracy, and the source.
`agentx.py sessions --gaps gaps.json` reads it to label the gaps of `062126`'s main agent. The kit's own
`gaps.json` is also read by the abstract's script, which takes from it only where a human's waits begin:
`trees.py` splits its waits there by a constant of its own (HUMAN_S, 10^1.5 s) and does not read the table,
so `aeiou-build` refuses a table that puts the boundary elsewhere. Write a retrained one to another file,
or change HUMAN_S in `trees.py` and in the script and fit the trees again.
"""
import argparse
import collections
import json
import math
import random

SOURCE = "semianalysisai/cc-traces-0 (Hugging Face, 2026-04-16, no licence stated)"


def bin_of(gap):
    """A gap's half-decade bin: floor(2 log10 seconds); a gap of zero or less is bin None."""
    return None if gap <= 0 else math.floor(math.log10(gap) * 2)


def main_chain(reqs):
    """The main agent's requests of one session's list, in time order: a request joins the chain
    whose last request ended before it and whose prompt it does not shrink (by more than 2 %),
    the longest such; a human's text with no such chain joins the first chain when it can; any
    other starts a chain; the first chain is the main agent's."""
    out = []
    for r in sorted(reqs, key=lambda r: r["t"]):
        best = None
        for c in out:
            last = c[-1]
            if last["t"] + last["api_time"] <= r["t"] + 0.05 and last["in"] <= r["in"] * 1.02:
                if best is None or last["in"] > best[-1]["in"]:
                    best = c
        if best is None and out and r.get("input_types") == ["text"]:
            last = out[0][-1]
            if last["t"] + last["api_time"] <= r["t"] + 0.05:
                best = out[0]
        (best.append(r) if best is not None else out.append([r]))
    return out[0] if out else []


def gap(a, b):
    """The gap before request b, the one after a: from a's end to b's start."""
    return b["t"] - (a["t"] + a["api_time"])


def rows(path):
    """(session, label, gap) of every main-agent gap of a labelled corpus, the main agent being the
    chain of its session's most used model."""
    out = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            reqs = d.get("requests") or []
            if not reqs:
                continue
            model = collections.Counter(r.get("model") for r in reqs).most_common(1)[0][0]
            m = main_chain([r for r in reqs if r.get("model") == model])
            for a, b in zip(m, m[1:]):
                out.append((d.get("id"), "tool" if "tool_result" in (b.get("input_types") or []) else "human", gap(a, b)))
    return out


def train(rows_):
    """Naive Bayes on the gap's bin: each bin labelled by the larger of prior × the bin's smoothed
    likelihood under each label. Returns {"bins": {bin: label}, "counts": {bin: [human, tool]}}."""
    prior = collections.Counter(y for _, y, _ in rows_)
    if len(prior) < 2:
        raise ValueError("%d gaps, %s, to train on" % (len(rows_), "all " + "".join(prior) + "'s" if prior else "none"))
    cnt = collections.defaultdict(collections.Counter)
    for _, y, g in rows_:
        cnt[str(bin_of(g))][y] += 1
    k = len(cnt)
    score = lambda b, y: math.log(prior[y]) + math.log((cnt[b][y] + 1) / (prior[y] + k))   # noqa: E731
    bins = {b: max(("human", "tool"), key=lambda y: score(b, y)) for b in cnt}
    order = sorted(cnt, key=lambda b: -1e9 if b == "None" else int(b))
    return {"bins": {b: bins[b] for b in order}, "counts": {b: [cnt[b]["human"], cnt[b]["tool"]] for b in order}}


def classify(table, g):
    """A gap's label by the table: its bin's; a bin the training never saw takes the nearest bin's
    (a gap shorter than any seen is the shortest's, longer the longest's)."""
    bins = table["bins"]
    b = bin_of(g)
    if str(b) in bins:
        return bins[str(b)]
    if b is None:
        return "tool"
    seen = sorted(int(x) for x in bins if x != "None")
    return bins[str(min(seen, key=lambda x: (abs(x - b), -x)))]


def evaluate(rows_, seed=1):
    """Trained on half the sessions (a shuffle of their ids by `seed`), tested on the other half:
    the share right, the human inputs found, and the share right of those called human."""
    ids = sorted({s for s, _, _ in rows_}, key=str)
    random.Random(seed).shuffle(ids)
    half = set(ids[: len(ids) // 2])
    t = train([r for r in rows_ if r[0] in half])
    cm = collections.Counter((y, classify(t, g)) for s, y, g in rows_ if s not in half)
    hh, ht, th = cm[("human", "human")], cm[("human", "tool")], cm[("tool", "human")]
    n = sum(cm.values())
    return {"tested": n, "accuracy": round((hh + cm[("tool", "tool")]) / max(1, n), 4),
            "human_found": round(hh / max(1, hh + ht), 4), "human_right": round(hh / max(1, hh + th), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="the human/tool classifier of an agent's gaps")
    ap.add_argument("what", choices=["train"])
    ap.add_argument("corpus", help="a corpus whose requests carry `input_types` (cc-traces-0)")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    r = rows(a.corpus)
    try:
        table = train(r)
        table.update(source=SOURCE, gaps=len(r), human=sum(1 for _, y, _ in r if y == "human"), evaluated=evaluate(r))
    except ValueError as e:
        raise SystemExit("gaps.py: %s: %s: the whole corpus and each half of its sessions need a human's and a tool's" % (a.corpus, e)) from None
    with open(a.out, "w") as f:
        f.write("{\n" + ",\n".join(" %s: %s" % (json.dumps(k), json.dumps(v)) for k, v in table.items()) + "\n}\n")
    e = table["evaluated"]
    print("gaps %d, human %d; held out: %.1f%% right, human found %.1f%%, right when called human %.1f%%"
          % (len(r), table["human"], 100 * e["accuracy"], 100 * e["human_found"], 100 * e["human_right"]))


if __name__ == "__main__":
    main()
