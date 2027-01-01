"""The `faiss_ivf_ondisk` parameters of a real index: list count, the list-size distribution
and the popularity of lists over a query set (both fitted), and the read lengths
`read_index` issued on the index file, from an `strace` of the search; `--set` adds what no
trace measures (`distance`, the scan time of a query), or replaces a fitted value. The prefetch
threads are the abstract's to derive (min(prefetch_nthread, batch * nprobe)), so none is written.

    python params.py OUT QUERIES.fvecs TRACE DOC [--nprobe 64] [--queries 200] [--threads N] [--batch 1] [--set NAME=VALUE]...

`--nprobe`, `--queries`, `--threads`, and `--batch` are the ones the traced search.py was given, their defaults its own.
FAISS cuts a call's queries into min(threads, batch) slices; the abstract's `threads` are those slices, its `batch` the
queries of one, and its `calls` the queries over the call's (2026-12-30: until then the numbers went in as given).
"""
import argparse, json, os, re, sys
import numpy as np

from search import fvecs, ivf_of

READ = re.compile(r" read\(\d+<[^>]*/populated\.index>.*, (\d+)\) = \d+")


def whole(lines):
    """The lines of an `strace -f`, a call that another thread's cut in two (`<unfinished ...>`, `<... read resumed>`) one
    line again, joined by its pid where it ended (2026-12-30)."""
    begun = {}
    for line in lines:
        pid = line.split(" ", 1)[0]
        if line.endswith("<unfinished ...>\n"):
            begun[pid] = line[:-len("<unfinished ...>\n")]
        elif " resumed>" in line and pid in begun:
            yield begun.pop(pid) + line.split(" resumed>", 1)[1]
        else:
            yield line


def load(threads, batch, queries, given=()):
    """The abstract's load of search.py's: `threads` the slices FAISS cuts a call of `batch` queries into, `batch` the
    queries of one slice, `calls` the calls `queries` make. `given` are the names --set gives, not judged here."""
    batch = min(batch, queries)                       # search.py's last call, and here its only one, has what there is
    if threads < 1 and batch > 1 and not {"threads", "batch"} <= set(given):
        raise SystemExit("params.py: --threads is needed with --batch above 1: the OpenMP threads the traced search had (search.py's default "
                         "is every CPU of its host)")
    slices = max(1, min(threads, batch))
    if batch % slices and not {"threads", "batch"} <= set(given):
        raise SystemExit(f"params.py: FAISS cuts a call of {batch} queries into {slices} slices of unequal size, and the abstract's are equal: trace a "
                         "search whose --batch is a multiple of its --threads, or give both --set threads= and --set batch= (queries a slice)")
    if queries % batch:
        print(f"params.py: the last of the {-(-queries // batch)} calls has {queries % batch} queries and is counted as {batch}", file=sys.stderr)
    return {"threads": slices, "batch": batch // slices, "calls": -(-queries // batch)}


def params(a, size, probes, code_size, trace, index_bytes):
    """The parameter file from the lists' sizes in bytes (in list order), the lists the coarse
    quantizer probed per query, the index's on-disk lists, and the lines of the trace."""
    nlist = len(size)
    ln = np.log(size[size > 0])
    count = np.sort(np.bincount(probes.ravel(), minlength=nlist))[::-1].astype(float)
    rank = np.arange(1, nlist + 1)
    top = slice(0, nlist // 2)                       # the tail of rarely probed lists falls off faster than any Zipf
    if not count[top].all() and not any(kv.startswith("list_pop=") for kv in a.set):
        raise SystemExit(f"params.py: {np.count_nonzero(count)} of the {nlist} lists were probed by these {len(probes)} queries: the popularity "
                         "of the more probed half cannot be fitted; give more queries, or --set list_pop")
    s = -np.polyfit(np.log(rank[top]), np.log(np.maximum(count[top], 1)), 1)[0]
    s = round(float(s), 2)                           # 0 where every list is probed as often (nprobe the lists'): no Zipf, a uniform draw
    reads = [int(m.group(1)) for m in map(READ.search, whole(trace)) if m]
    values = {
        "threads": a.threads, "calls": a.calls, "batch": a.batch, "nprobe": a.nprobe,
        "lists": nlist, "code_size": code_size,
        "list_bytes": {"lognormal": {"median": round(float(np.exp(ln.mean()))), "sigma": max(0.01, round(float(ln.std()), 2)),   # above 0, as the abstract asks; lists of one size: min and max hold it
                                     "min": int(size.min()), "max": int(size.max())}},
        "list_pop": {"zipf": {"s": s}} if s > 0 else {"uniform": {"lo": 0, "hi": nlist}},
        "index_bytes": index_bytes, "index_reads": reads}
    for kv in a.set:
        k, v = kv.split("=", 1)
        values[k] = json.loads(v)
    return {"params_version": 2, "abstract": "faiss_ivf_ondisk", "doc": a.doc, "params": {k: {"default": v} for k, v in values.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("queries_file"); ap.add_argument("trace"); ap.add_argument("doc")
    ap.add_argument("--nprobe", type=int, default=64, help="search.py's: the lists probed a query [default: 64]")
    ap.add_argument("--queries", type=int, default=200, help="search.py's: the queries searched, at most the file's [default: 200]")
    ap.add_argument("--threads", type=int, default=0, help="search.py's: the OpenMP threads; needed with --batch above 1")
    ap.add_argument("--batch", type=int, default=1, help="search.py's: the queries of one search call, over all its threads [default: 1]")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="a value no trace measures (distance, the scan time of a query), as JSON")
    a = ap.parse_args()
    if min(a.nprobe, a.queries, a.batch) < 1:
        ap.error("--nprobe, --queries, and --batch are at least 1")
    import faiss                                     # here, so that `params` needs numpy alone (tests)

    xq = fvecs(a.queries_file)
    vars(a).update(load(a.threads, a.batch, min(a.queries, len(xq)), [kv.split("=", 1)[0] for kv in a.set]))
    with open(a.trace) as f:                         # before the chdir: a relative path is the caller's (until 2026-10-15 OUT's)
        trace = f.readlines()
    os.chdir(a.out)
    index = faiss.read_index("populated.index")
    ivf, xq = ivf_of(faiss, index, xq)
    od = faiss.downcast_InvertedLists(ivf.invlists)
    size = np.array([od.lists.at(i).size for i in range(od.nlist)]) * (od.code_size + 8)
    _, probes = ivf.quantizer.search(xq, a.nprobe)
    print(json.dumps(params(a, size, probes, od.code_size, trace, os.path.getsize("populated.index"))))


if __name__ == "__main__":
    main()
