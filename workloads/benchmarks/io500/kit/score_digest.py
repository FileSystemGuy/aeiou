"""Score an `aeiou-trace digest` document against the answer key of IO500's blind test (brief item
88, stage B, addition 1; `kit/digest_key.json`, written before the digest ran).

    score_digest.py DIGEST.json [--key KEY.json] [-o SCORE.json]

Each item of the key is `met` or `missed`, with what differed, or `judged`: left to a person,
who reads the document and records the verdict and its reason in the register. Prints a line an
item and the tally; with `-o`, writes them as JSON. Python's standard library only.

A `check` holds any of: `template` (a regular expression searched in each template's path; the
checks below are over every template it matches, summed), `fields` (the first matched
template's fields in order, each value given checked), `paths`, `write_sizes` and `read_sizes`
(the sizes seen, as the digest's quarter-octave buckets, and the largest exactly),
`offsets_only` and `offsets_include` (how the opens moved through their files), `bytes_written`
and `bytes_read`, `site_kind` (a site on a matched template is of that kind), `ops_include`
(op kinds in the trace's totals), `no_template` (no template matches), `no_truncation` (no
template truncates).
"""
import argparse
import json
import pathlib
import re
import sys

KEY = pathlib.Path(__file__).resolve().parent / "digest_key.json"
KNOWN = {"template", "fields", "paths", "write_sizes", "read_sizes", "offsets_only", "offsets_include", "bytes_written",
         "bytes_read", "ops_include", "site_kind", "no_template", "no_truncation"}


def lower(v):
    """The digest's size bucket (`metrics::LogHist::bucket` then `lower`): quarter-octaves."""
    if v < 4:
        return v
    e = v.bit_length() - 1
    return (4 + ((v >> (e - 2)) & 3)) << (e - 2)


def sizes(templates, which):
    hists = [t.get(which) or {} for t in templates]
    seen = sorted({b for h in hists for b, n in h.get("buckets", []) if n})
    return seen, max((h.get("max", 0) for h in hists), default=0)


def score_item(item, doc):
    """(`met` | `missed` | `judged`, what differed) for one item of the key."""
    c = item["check"]
    if c == "judged":
        return "judged", []
    unknown = sorted(set(c) - KNOWN)
    if unknown:
        raise ValueError(f"{item['id']}: unknown check `{unknown[0]}`")
    templates = doc.get("templates", [])
    misses = []
    if "template" in c:
        ts = [t for t in templates if re.search(c["template"], t["template"])]
        if not ts:
            return "missed", [f"no template matches `{c['template']}`"]
        for i, want in enumerate(c.get("fields", [])):
            have = ts[0]["fields"][i] if i < len(ts[0]["fields"]) else {}
            for k, v in want.items():
                if have.get(k) != v:
                    misses.append(f"field {i} {k}: {have.get(k)}, not {v}")
        if "paths" in c and sum(t["paths"] for t in ts) != c["paths"]:
            misses.append(f"paths: {sum(t['paths'] for t in ts)}, not {c['paths']}")
        for key, which, word in (("write_sizes", "write_size", "write"), ("read_sizes", "read_size", "read")):
            if key in c:
                seen, top = sizes(ts, which)
                if seen != sorted({lower(v) for v in c[key]}) or top != max(c[key]):
                    misses.append(f"{word} sizes in buckets {seen}, max {top}: not {c[key]}")
        offsets = {}
        for t in ts:
            for k, n in t.get("offsets", {}).items():
                offsets[k] = offsets.get(k, 0) + n
        if "offsets_only" in c and set(k for k, n in offsets.items() if n) != set(c["offsets_only"]):
            misses.append(f"offsets {offsets}: not only {c['offsets_only']}")
        if "offsets_include" in c and not set(c["offsets_include"]) <= set(k for k, n in offsets.items() if n):
            misses.append(f"offsets {offsets}: not all of {c['offsets_include']}")
        for k in ("bytes_written", "bytes_read"):
            if k in c and sum(t.get(k, 0) for t in ts) != c[k]:
                misses.append(f"{k} {sum(t.get(k, 0) for t in ts)}, not {c[k]}")
        if "site_kind" in c:
            ids = {t["id"] for t in ts} if all("id" in t for t in ts) else {templates.index(t) for t in ts}
            kinds = sorted(s["kind"] for s in doc.get("sites", []) if s.get("template") in ids)
            if c["site_kind"] not in kinds:
                misses.append(f"the sites of `{c['template']}` are {kinds}, not {c['site_kind']}")
    if "ops_include" in c:
        counts = doc.get("metrics", {}).get("total", {}).get("counts", {})
        absent = [k for k in c["ops_include"] if not counts.get(k)]
        if absent:
            misses.append(f"no {', '.join(absent)} among the trace's ops")
    if "no_template" in c:
        bad = [t["template"] for t in templates if re.search(c["no_template"], t["template"])]
        if bad:
            misses.append(f"templates match `{c['no_template']}`: {', '.join(bad)}")
    if c.get("no_truncation"):
        sp = lambda t: t.get("space", {})
        bad = [t["template"] for t in templates if sp(t).get("truncating_opens") or sp(t).get("ftruncate") or sp(t).get("truncate")]
        if bad:
            misses.append(f"truncation in {', '.join(bad)}")
    return ("missed" if misses else "met"), misses


def main(argv=None):
    ap = argparse.ArgumentParser(prog="score_digest.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("digest", type=pathlib.Path, help="the digest document (aeiou-trace digest -o)")
    ap.add_argument("--key", type=pathlib.Path, default=KEY, help="the answer key [default: digest_key.json beside this script]")
    ap.add_argument("-o", "--out", type=pathlib.Path, help="write the scores as JSON")
    a = ap.parse_args(argv)
    doc = json.loads(a.digest.read_text())
    key = json.loads(a.key.read_text())
    rows, tally = [], {"met": 0, "missed": 0, "judged": 0}
    for item in key["items"]:
        verdict, why = score_item(item, doc)
        tally[verdict] += 1
        rows.append({"id": item["id"], "verdict": verdict, "why": why, "truth": item["truth"]})
        print(f"{item['id']:<3} {verdict:<7} {item['truth']}" + "".join(f"\n      {w}" for w in why))
    print(f"{tally['met']} met, {tally['missed']} missed, {tally['judged']} judged of {len(rows)}")
    if a.out:
        a.out.write_text(json.dumps({"digest": str(a.digest), "key": str(a.key), "items": rows, "tally": tally}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
