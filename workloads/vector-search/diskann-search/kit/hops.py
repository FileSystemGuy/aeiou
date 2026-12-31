"""Read the beam search off an `strace` of a DiskANN search: per thread, `io_submit` batch
sizes; per query (a query starts at search.py's mark, or without marks at the submit that reads a
medoid's sector, which only an index without a node cache issues), rounds and
sector reads; how the sector reads spread over the file; and the submits of more than 32
requests (the node cache's breadth-first levels), which are only counted.

    python hops.py TRACE INDEX_DIR [--prefix ann] [--tail N] [--params DOC [--set name=value]...]

`--tail N` keeps only the last N queries of each thread (the queries after a warm-up).
`--params DOC` prints the `diskann_search` parameter file fitted to the trace instead, the index
as `diskann_build` names it; `--set` adds what no trace measures (`rerank`, a query's CPU).
"""
import argparse, collections, json, os, re, struct, sys
import numpy as np

SUBMIT = re.compile(r"^(\d+) +([\d.]+) io_submit\(\w+, (\d+), ")
OFF = re.compile(r"aio_nbytes=(\d+), aio_offset=(\d+)")
# A search round submits at most `beam` requests (4 traced) and the node cache's load blocks of 8;
# the breadth-first levels that find the cache's nodes submit a level at once, the medoids (one per
# build shard: 13 traced) and then their neighbours (hundreds). A submit of more than BULK is such a
# level. The count is the call's own (its second argument), never the printed array, which `strace`
# without `-v` cuts at 32 elements: the same submits are bulk with `-v` or without.
BULK = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace"); ap.add_argument("index")
    ap.add_argument("--prefix", default="ann")
    ap.add_argument("--tail", type=int, default=0)
    ap.add_argument("--params", metavar="DOC", help="print the abstract's parameter file, with this description")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="with --params, a value no trace measures (rerank, the CPU of a query), as JSON")
    a = ap.parse_args()
    disk = os.path.join(a.index, a.prefix + "_disk.index")
    with open(disk, "rb") as f:
        hdr = f.read(4096)
    npts, ndims, medoid, max_node_len, per_sector = struct.unpack_from("<QQQQQ", hdr, 8)
    # a build in one shard removes its medoids file, and the search starts at the header's
    of = os.path.join(a.index, a.prefix + "_disk.index_medoids.bin")
    one_shard = not os.path.exists(of)
    if one_shard and os.path.exists(os.path.join(a.index, a.prefix + "_disk.index_centroids.bin")):
        sys.exit(f"hops.py: {of} is missing, and the centroids file beside it is not: a build in one shard has neither, so copy the index's files again")
    med = [medoid] if one_shard else np.fromfile(of, dtype="uint32")[2:]
    # a node bigger than a sector starts one of its own: the header then says 0 nodes to a sector
    med_off = {(int(m) // per_sector if per_sector else int(m) * -(-max_node_len // 4096)) * 4096 + 4096 for m in med}
    sectors = os.path.getsize(disk) // 4096
    q = collections.defaultdict(list)                 # tid -> [[batch sizes of one query], ...]
    offs = collections.defaultdict(list)              # tid -> [[offsets], ...]
    sizes = collections.Counter()
    bulk = []
    marked, new, first_tid = False, False, None
    for line in open(a.trace, errors="replace"):
        m = SUBMIT.match(line)
        if not m:
            if "/aeiou-query-mark" in line:      # search.py without --batch marks every query
                if not marked:                   # what precedes the first mark is the load
                    load = [x for v in q.values() for x in v]
                    q.clear(); offs.clear()
                marked = new = True
            continue
        tid, n = int(m.group(1)), int(m.group(3))
        io = [(int(b), int(o)) for b, o in OFF.findall(line)]
        if n > BULK:                                  # a breadth-first level of the node cache's load
            if marked:                                # the load precedes the first mark
                sys.exit(f"hops.py: a query round of {n} requests (thread {tid}); a beam over {BULK} is not told from the node cache's load")
            bulk.append(n)
            continue
        sizes.update(b for b, _ in io)
        if (new if marked else n == 1 and io[0][1] in med_off) or not q[tid]:
            new = False
            first_tid = first_tid or tid
            q[tid].append([]); offs[tid].append([])
        q[tid][-1].append(n); offs[tid][-1].extend(o for _, o in io)
    if marked:
        loadinfo = {"submits": sum(len(x) for x in load), "requests": sum(sum(x) for x in load)}
    else:
        loadinfo = None
        # with no centroids file the loader reads the medoid once itself: a first query of one round is that read
        if one_shard and first_tid and q[first_tid][0] == [1] and offs[first_tid][0][0] in med_off:
            loadinfo = {"submits": 1, "requests": 1}
            for d in (q, offs):
                del d[first_tid][0]
                if not d[first_tid]:                      # the loader's thread, which searched nothing
                    del d[first_tid]
    if a.tail:
        q = {t: v[-a.tail:] for t, v in q.items()}; offs = {t: v[-a.tail:] for t, v in offs.items()}
    queries = [x for v in q.values() for x in v]
    rounds = collections.Counter(len(x) for x in queries)
    batch = collections.Counter(n for x in queries for n in x)
    first = collections.Counter(x[0] for x in queries)
    reads = np.array([sum(x) for x in queries])
    alloff = np.array([o for v in offs.values() for x in v for o in x]) // 4096
    cnt = np.sort(np.bincount(alloff, minlength=sectors))[::-1]
    top = max(1, sectors // 100)
    # with a node cache no query starts at a medoid; at a beam of 1 every one starts with one read, so where it lies tells
    cached = queries and (first.get(1, 0) < len(queries) or marked and any(o[0] not in med_off for v in offs.values() for o in v))
    second = [o // 4096 for t in q for b, x in zip(q[t], offs[t]) if len(b) > 1 for o in x[b[0]:b[0] + b[1]]]
    if a.params:
        k = 0 if cached else 2
        hops = collections.Counter(len(x) - k for x in queries)
        load = sum(bulk) + (loadinfo["requests"] if loadinfo else 0)
        # the index as diskann_build names it, whose sectors the abstract derives as DiskANN's layout does
        want = 1 + -(-npts // max(1, 4096 // max_node_len)) * -(-max_node_len // 4096)
        if sectors != want:
            sys.exit(f"hops.py: {a.prefix}_disk.index is {sectors} sectors where its header's {npts:,} points "
                     f"of {max_node_len} bytes take {want}")
        pq = os.path.getsize(os.path.join(a.index, a.prefix + "_pq_compressed.bin"))
        params = {
            "threads": len(q), "queries": len(queries) // len(q), "beam": max(batch),
            "hops": {"empirical": {"values": sorted(hops), "weights": [hops[h] for h in sorted(hops)]}},
            "entry": {"hotset": {"fraction": (len(med_off) - 0.5) / sectors, "weight": 1.0}},
            **({} if cached else {"near": {"hotset": {"fraction": (len(set(second)) - 0.5) / sectors, "weight": 1.0}}}),
            "node_cache": load if cached else 0,
            "n": npts, "dim": ndims, "degree": (max_node_len - ndims * 4 - 4) // 4, "pq_code": (pq - 8) // npts}
        for kv in a.set:
            k, v = kv.split("=", 1)
            params[k] = json.loads(v)
        print(json.dumps({"params_version": 2, "abstract": "diskann_search", "doc": a.params, "params": {k: {"default": v} for k, v in params.items()}}))
        return
    out = {
        "second_round": {"reads": len(second), "distinct_sectors": len(set(second))},
        "nodes": npts, "nodes_per_sector": per_sector, "sectors": sectors, "medoids": len(med),
        "bulk_submits": len(bulk), "bulk_requests": sum(bulk), "bulk_largest": max(bulk, default=0),
        "before_first_query": loadinfo,
        "threads": len(q), "queries": len(queries), "request_bytes": dict(sizes),
        "rounds_per_query": dict(sorted(rounds.items())), "batch_sizes": dict(sorted(batch.items())),
        "first_batch": dict(first), "reads_per_query": {"mean": round(float(reads.mean()), 1), "min": int(reads.min()),
                                                        "p50": int(np.median(reads)), "max": int(reads.max())},
        "sector_reads": int(len(alloff)), "distinct_sectors": int((cnt > 0).sum()),
        "share_of_reads_on_top_1pct_sectors": round(float(cnt[:top].sum() / cnt.sum()), 3),
        "share_of_reads_on_medoid_sectors": round(float(sum((alloff * 4096 == m).sum() for m in med_off) / len(alloff)), 4),
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
