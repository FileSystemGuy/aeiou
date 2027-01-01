"""The `diskann_build` parameters of a traced build: the base file's shape, the shard
count and the mean shard graph size from the merge's reads in the trace, the graph's degree
from the disk index's header, and the sizes of the files the build left. The compute
(`pq_train`, `partition_time`, `build_time`) is the build's on its hosts, which no trace
measures: `--set` gives it (a JSON value each).

    python params.py TRACE BASE.fbin INDEX_DIR DOC [--prefix ann] [--set name=value]...
"""
import argparse, collections, json, os, re, struct, sys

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


ap = argparse.ArgumentParser()
ap.add_argument("trace"); ap.add_argument("base"); ap.add_argument("index"); ap.add_argument("doc")
ap.add_argument("--prefix", default="ann")
ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
a = ap.parse_args()
with open(a.base, "rb") as f:
    n, dim = struct.unpack("<II", f.read(8))
if os.path.getsize(a.base) != 8 + n * dim * 4:       # a base of int8 or uint8 gave a negative degree and four times its reads
    sys.exit(f"params.py: {a.base} is {os.path.getsize(a.base):,} bytes where its header's {n:,} points of {dim} dimensions take "
             f"{8 + n * dim * 4:,} as fp32, the only type diskann_build models")
# of this prefix's build alone: a trace may hold another's (`my_ann` beside `ann`)
graph = re.compile(r" read\(\d+<[^>]*/" + re.escape(a.prefix) + r"_(?:mem\.index_tempFiles_)?subshard-(\d+)_mem\.index>.*\) = (\d+)")
merged = re.compile(r" writev\(\d+<[^>]*/" + re.escape(a.prefix) + r"_mem\.index>.*\) = (\d+)")
# written by a build with pq_disk_bytes alone; the trace tells, for a later build in the same directory leaves the file there
pivots = re.compile(r"[/\"]" + re.escape(a.prefix) + r"_disk\.index_pq_pivots\.bin")
rows = re.compile(r" writev?\(\d+<[^>]*/" + re.escape(a.prefix) + r"_(?:mem\.index_tempFiles_)?subshard-\d+\.bin>.*\) += (\d+)")
shard, index_bytes, disk_pq, row_writes = {}, 0, False, collections.Counter()
for line in whole(open(a.trace, errors="replace")):
    disk_pq = disk_pq or bool(pivots.search(line))
    m = graph.search(line)
    if m:
        shard[int(m.group(1))] = shard.get(int(m.group(1)), 0) + int(m.group(2))
    m = merged.search(line)
    if m:
        index_bytes += int(m.group(1))
    m = rows.search(line)
    if m:
        row_writes[int(m.group(1))] += 1
if not shard:
    sys.exit(f"params.py: the trace reads no shard graph of {a.prefix} (subshard-N_mem.index): "
             "diskann_build models a build that partitions its base (lower --build-gb)")
size = lambda name: os.path.getsize(os.path.join(a.index, a.prefix + name))
# the disk index's header is DiskANN's save_bin of u64s: points, dimensions, medoid, a node's bytes (its vector,
# its neighbour count, and `degree` neighbours, as the layout read it from the merged graph), ...
with open(os.path.join(a.index, a.prefix + "_disk.index"), "rb") as f:
    points, held, _, node = struct.unpack("<8x4Q", f.read(40))
if held != dim:                                      # the degree came out one too high for mips, and below zero for pq_disk_bytes
    sys.exit(f"params.py: {a.prefix}_disk.index holds vectors of {held} dimensions where the base's have {dim}: a build with the mips "
             "metric or with pq_disk_bytes, which diskann_build does not model (l2 with whole vectors is what it does)")
if disk_pq:                                          # codes as many as the dimensions pass the check above
    sys.exit(f"params.py: the trace names {a.prefix}_disk.index_pq_pivots.bin: a build with pq_disk_bytes, which diskann_build does not model "
             "(its disk index holds whole vectors)")
if node - dim * 4 - 4 < 4:                           # a directory built again since with pq_disk_bytes: its codes, not the vectors
    sys.exit(f"params.py: a node of {a.prefix}_disk.index is {node} bytes, no room for a vector of {dim} fp32 values and a neighbour: "
             "the index is not the one the trace built, or is one with pq_disk_bytes")
sectors = 1 + -(-points // max(1, 4096 // node)) * -(-node // 4096)
if size("_disk.index") // 4096 != sectors:
    sys.exit(f"params.py: {a.prefix}_disk.index is {size('_disk.index') // 4096} sectors where its header's "
             f"{points:,} points of {node} bytes take {sectors}")
params = {"dim": dim, "n": n, "shards": len(shard), "pq_code": (size("_pq_compressed.bin") - 8) // n,
    "degree": (node - dim * 4 - 4) // 4,
    "shard_index_bytes": sum(shard.values()) // len(shard), "index_bytes": index_bytes + 8,
    "sample_rows": (size("_sample_ids.bin") - 8) // 4}
# how the traced host's C++ library writes the shards' rows: whole rows that fill the stream's 8,191 bytes (libstdc++ from GCC 13 on,
# the abstract's default), or, before it, each row of 1,024 bytes or more by itself; any other row is written alike by both
row = dim * 4
filled, most = row * -(-8191 // row), max(row_writes, key=row_writes.get, default=None)
if 1024 <= row < 8191 and most == row:
    params["write_alone"] = 1024
    print(f"params.py: the trace writes each row of {row:,} bytes in a call of its own, as libstdc++ before GCC 13 does: write_alone is 1024", file=sys.stderr)
elif 1024 <= row < 8191 and most == filled:
    print(f"params.py: the trace writes rows of {row:,} bytes {filled // row} to a call, as libstdc++ from GCC 13 on does: write_alone keeps its default",
          file=sys.stderr)
elif most is None and 1024 <= row < 8191:
    print(f"params.py: warning: the trace writes no shard's rows (subshard-N.bin), so the plan writes those of {row:,} bytes {filled // row} to a call, "
          "as libstdc++ from GCC 13 on does (one before it: --set write_alone=1024)", file=sys.stderr)
elif most not in (None, filled):
    print(f"params.py: warning: the trace writes the shards' rows of {row:,} bytes mostly in calls of {most:,}, as neither libstdc++ that "
          f"diskann_build models does: the plan's are of {filled:,}", file=sys.stderr)
for kv in a.set:
    k, v = kv.split("=", 1)
    params[k] = json.loads(v)
print(json.dumps({"params_version": 2, "abstract": "diskann_build", "doc": a.doc, "params": {k: {"default": v} for k, v in params.items()}}))
