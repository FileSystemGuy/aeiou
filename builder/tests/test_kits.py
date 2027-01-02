"""The workloads' kit scripts (`workloads/**/kit/`): what they read off a trace, what they send a
server, and what they fit."""
from __future__ import annotations

import collections
import http.server
import importlib
import importlib.util
import io
import itertools
import json
import math
import os
import pathlib
import random
import re
import runpy
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request

import pytest

from aeiou.params import values_of

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
HOPS = ROOT / "workloads" / "vector-search" / "diskann-search" / "kit" / "hops.py"


def _iocb(off: int) -> str:
    return (f"{{aio_data=0, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</i/ann_disk.index>, "
            f"aio_buf=0x7f, aio_nbytes=4096, aio_offset={off}}}")


def _submit(t: float, sectors: list, whole: bool) -> str:
    """One `io_submit` line as `strace` prints it, cut at 32 requests unless `-v` (`whole`)."""
    shown = sectors if whole or len(sectors) <= 32 else sectors[:32]
    cut = "" if len(shown) == len(sectors) else ", ..."
    body = ", ".join(_iocb(s * 4096) for s in shown)
    return f"100 {t:.6f} io_submit(0x7f00, {len(sectors)}, [{body}{cut}]) = {len(sectors)} <0.000010>\n"


def _trace(whole: bool) -> str:
    """A cached search: the breadth-first load (the medoids' level, a level of 40, then blocks of 8),
    then three queries of beam-4 rounds, each after search.py's mark."""
    t, lines = 1.0, []

    def sub(sectors):
        nonlocal t
        t += 0.001
        lines.append(_submit(t, sectors, whole))
    sub([1, 2, 3])
    sub(list(range(10, 50)))
    sub(list(range(50, 58)))
    sub(list(range(58, 66)))
    for q, rounds in enumerate((3, 4, 2)):
        t += 0.001
        lines.append(f'100 {t:.6f} stat("/aeiou-query-mark", 0x7ffd) = -1 ENOENT (No such file or directory) <0.000005>\n')
        for r in range(rounds):
            sub([100 + 7 * q + r + k for k in range(4)])
    return "".join(lines)


@pytest.fixture
def index(tmp_path):
    d = tmp_path / "index"
    d.mkdir()
    hdr = bytearray(4096)
    struct.pack_into("<QQQQQ", hdr, 8, 1000, 128, 7, 772, 5)   # npts, ndims, medoid, max_node_len (degree 64), per_sector
    (d / "ann_disk.index").write_bytes(bytes(hdr) + bytes(4096 * 200))
    (d / "ann_disk.index_medoids.bin").write_bytes(struct.pack("<5I", 3, 1, 5, 10, 15))
    (d / "ann_pq_compressed.bin").write_bytes(bytes(8 + 1000 * 32))
    return d


def _hops(trace: pathlib.Path, index: pathlib.Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HOPS), str(trace), str(index), *args], capture_output=True, text=True)


def test_hops_reads_a_trace_with_and_without_v_alike(tmp_path, index):
    """The node cache's level of 40 is the load whether `strace` cut its array at 32 or printed
    it whole (`-v`, the documented capture): neither a query's rounds nor the load's count move."""
    pytest.importorskip("numpy")
    out = {}
    for whole in (False, True):
        trace = tmp_path / f"trace.{whole}.txt"
        trace.write_text(_trace(whole))
        assert ("..." in trace.read_text()) is not whole
        report = _hops(trace, index)
        params = _hops(trace, index, "--params", "test")
        assert report.returncode == 0 and params.returncode == 0, report.stderr + params.stderr
        out[whole] = (json.loads(report.stdout), json.loads(params.stdout))
    assert out[False] == out[True]
    report, params = out[True]
    assert (report["bulk_submits"], report["bulk_requests"], report["bulk_largest"]) == (1, 40, 40)
    assert report["before_first_query"] == {"submits": 3, "requests": 19}
    assert report["rounds_per_query"] == {"2": 1, "3": 1, "4": 1}
    assert values_of(params)["node_cache"] == 59
    assert values_of(params)["hops"]["empirical"] == {"values": [2, 3, 4], "weights": [1, 1, 1]}


def test_hops_refuses_a_query_round_over_the_bulk_size(tmp_path, index):
    """A round of more than 32 requests after the first mark is no load: refused, never counted."""
    pytest.importorskip("numpy")
    trace = tmp_path / "trace.txt"
    trace.write_text(_trace(True) + _submit(9.0, list(range(120, 160)), True))
    got = _hops(trace, index)
    assert got.returncode == 1 and "a query round of 40 requests" in got.stderr, got.stderr


def test_hops_without_marks_starts_a_query_at_a_medoid_read(tmp_path, index):
    """Without search.py's marks a query starts at a one-request submit of a medoid's sector (an index
    without a node cache); `--tail N` keeps each thread's last N queries; the parameters then count
    hops past the medoid's round and the first hop, whose sectors are the `near` hot set, and give
    the index as `diskann_build` names it (its points, dimensions, degree, PQ code), refusing a
    disk index whose header and size disagree; `--set` adds the CPU, which no trace measures."""
    pytest.importorskip("numpy")
    t, lines = 1.0, []
    for tid, rounds in ((100, [[2], range(10, 14), range(14, 18)]), (100, [[3], range(20, 24)]), (200, [[4], range(50, 54)]),
                        (100, [[2], [10, 11, 30, 31], [40, 41]])):
        for sectors in rounds:
            t += 0.001
            lines.append(_submit(t, list(sectors), True).replace("100 ", "%d " % tid, 1))
    lines.insert(1, _submit(0.5, list(range(60, 100)), False))                         # a bulk submit, only counted
    trace = tmp_path / "trace.txt"
    trace.write_text("".join(lines))
    r = _hops(trace, index)
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout)
    assert (rep["threads"], rep["queries"], rep["before_first_query"], rep["bulk_submits"], rep["bulk_requests"]) == (2, 4, None, 1, 40)
    assert rep["rounds_per_query"] == {"2": 2, "3": 2} and rep["first_batch"] == {"1": 4}
    assert rep["second_round"] == {"reads": 16, "distinct_sectors": 14}
    assert (rep["sector_reads"], rep["share_of_reads_on_medoid_sectors"]) == (26, round(4 / 26, 4))
    p = values_of(json.loads(_hops(trace, index, "--params", "doc").stdout))
    assert p["hops"]["empirical"] == {"values": [0, 1], "weights": [2, 2]} and p["node_cache"] == 0
    assert (p["threads"], p["queries"], p["beam"], p["n"], p["dim"], p["degree"], p["pq_code"]) == (2, 2, 4, 1000, 128, 64, 32)
    assert "nodes" not in p and "per_sector" not in p and "rerank" not in p
    assert p["entry"]["hotset"]["fraction"] == 2.5 / 201 and p["near"]["hotset"]["fraction"] == 13.5 / 201
    p = values_of(json.loads(_hops(trace, index, "--params", "doc", "--set", "rerank=500000").stdout))
    assert p["rerank"] == 500000
    (index / "ann_disk.index").write_bytes((index / "ann_disk.index").read_bytes() + bytes(4096))
    r = _hops(trace, index, "--params", "doc")
    assert r.returncode == 1 and r.stderr.strip() == ("hops.py: ann_disk.index is 202 sectors where its header's 1,000 points "
                                                      "of 772 bytes take 201"), r.stderr
    (index / "ann_disk.index").write_bytes((index / "ann_disk.index").read_bytes()[:-4096])
    rep = json.loads(_hops(trace, index, "--tail", "1").stdout)
    assert (rep["queries"], rep["rounds_per_query"]) == (2, {"2": 1, "3": 1})


def test_hops_reads_an_index_whose_nodes_take_several_sectors(tmp_path):
    """DiskANN's header says 0 nodes to a sector of such an index, 1,536 dimensions, say: the kit divided by it.
    A medoid's sector is then its node's first, `m * span + 1`."""
    pytest.importorskip("numpy")
    hdr = bytearray(4096)
    struct.pack_into("<QQQQQ", hdr, 8, 1000, 1536, 5, 1536 * 4 + 4 + 64 * 4, 0)
    (tmp_path / "ann_disk.index").write_bytes(bytes(hdr) + bytes(4096 * 2000))
    (tmp_path / "ann_disk.index_medoids.bin").write_bytes(struct.pack("<4I", 2, 1, 5, 9))
    (tmp_path / "ann_pq_compressed.bin").write_bytes(bytes(8 + 1000 * 32))
    rounds = [[11], [21, 41, 61], [81, 101], [19], [21, 121], [141]]                 # the medoids' at 5*2+1 and 9*2+1
    lines = [_submit(1 + i / 1000, r, True).replace("aio_nbytes=4096", "aio_nbytes=8192") for i, r in enumerate(rounds)]
    trace = tmp_path / "trace.txt"
    trace.write_text("".join(lines))
    r = _hops(trace, tmp_path)
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout)
    assert (rep["queries"], rep["rounds_per_query"], rep["request_bytes"]) == (2, {"3": 2}, {"8192": 10})
    assert rep["share_of_reads_on_medoid_sectors"] == 0.2
    p = values_of(json.loads(_hops(trace, tmp_path, "--params", "doc").stdout))
    assert (p["dim"], p["degree"], p["n"]) == (1536, 64, 1000) and p["hops"]["empirical"] == {"values": [1], "weights": [2]}
    assert p["entry"]["hotset"]["fraction"] == 1.5 / 2001 and p["near"]["hotset"]["fraction"] == 3.5 / 2001


def test_hops_reads_an_index_built_in_one_shard(tmp_path, index):
    """DiskANN removes the medoids file of such a build, and starts at the medoid its header names: node 7 here.
    Its loader reads that medoid once itself, on a thread that then searches or does not: no query."""
    pytest.importorskip("numpy")
    (index / "ann_disk.index_medoids.bin").unlink()
    trace = tmp_path / "trace.txt"
    queries = "".join(_submit(1 + i / 1000, r, True) for i, r in enumerate([[2], [10, 11], [20, 21], [2], [10, 12], [30, 31]]))
    load = _submit(0.5, [2], True)
    for text, loads in ((queries, None), (load + queries, 1), (load.replace("100 ", "99 ", 1) + queries, 1)):
        trace.write_text(text)
        r = _hops(trace, index)
        assert r.returncode == 0, r.stderr
        rep = json.loads(r.stdout)
        assert (rep["medoids"], rep["threads"], rep["queries"], rep["rounds_per_query"]) == (1, 1, 2, {"3": 2})
        assert rep["before_first_query"] == (loads and {"submits": 1, "requests": 1})
        p = values_of(json.loads(_hops(trace, index, "--params", "doc").stdout))
        assert p["entry"]["hotset"]["fraction"] == 0.5 / 201 and p["hops"]["empirical"] == {"values": [1], "weights": [2]}
        assert (p["threads"], p["queries"], p["node_cache"]) == (1, 2, 0)
    # a build in shards keeps both files: one without the other was lost
    (index / "ann_disk.index_centroids.bin").write_bytes(bytes(8))
    r = _hops(trace, index)
    assert r.returncode == 1 and "is missing, and the centroids file beside it is not" in r.stderr, r.stderr


def test_hops_counts_as_queries_what_follows_the_first_mark_and_nothing_before_it(tmp_path, index):
    """The node cache of an index built in one shard is found from one medoid, so its load holds two reads of that
    sector alone, the loader's and its first level: from the second on it was a query, of 1,033 reads in a real
    trace. And a search with marks and no load, an index in shards without a cache, lost its first query."""
    pytest.importorskip("numpy")
    mark = '100 1.0 stat("/aeiou-query-mark", 0x7ffd) = -1 ENOENT (No such file or directory) <0.000005>\n'
    queries = "".join(mark + "".join(_submit(2, s, True) for s in q) for q in ([[2], [10, 11], [20]], [[2], [10, 12]], [[2], [30, 31]]))
    trace = tmp_path / "trace.txt"
    trace.write_text(queries)
    rep = json.loads(_hops(trace, index).stdout)
    assert (rep["queries"], rep["before_first_query"], rep["sector_reads"]) == (3, {"submits": 0, "requests": 0}, 10)
    (index / "ann_disk.index_medoids.bin").unlink()
    load = [[2], [2], list(range(40, 72)), list(range(80, 120)), list(range(40, 48)), list(range(48, 56))]
    trace.write_text("".join(_submit(0.5, s, True) for s in load) + queries.replace(_submit(2, [2], True), ""))   # a cached medoid is not read
    rep = json.loads(_hops(trace, index).stdout)
    assert (rep["queries"], rep["before_first_query"], rep["bulk_requests"]) == (3, {"submits": 5, "requests": 50}, 40)
    assert (rep["rounds_per_query"], rep["reads_per_query"]["max"]) == ({"1": 2, "2": 1}, 3)
    p = values_of(json.loads(_hops(trace, index, "--params", "doc").stdout))
    assert (p["queries"], p["beam"], p["node_cache"]) == (3, 2, 90)
    # at a beam of 1 every query starts with one read, a medoid's only without a cache (node 7's sector is 2)
    beam1 = "".join(mark + "".join(_submit(2, [s], True) for s in q) for q in ([10, 11, 20], [12, 10], [2, 30, 31]))
    trace.write_text("".join(_submit(0.5, s, True) for s in load) + beam1)
    p = values_of(json.loads(_hops(trace, index, "--params", "doc").stdout))
    assert (p["beam"], p["node_cache"], "near" in p, p["hops"]["empirical"]["values"]) == (1, 90, False, [2, 3])
    trace.write_text(_submit(0.5, [2], True) + beam1.replace(_submit(2, [10], True) + _submit(2, [11], True), _submit(2, [2], True) + _submit(2, [11], True))
                     .replace(_submit(2, [12], True), _submit(2, [2], True)))
    p = values_of(json.loads(_hops(trace, index, "--params", "doc").stdout))
    assert (p["beam"], p["node_cache"], "near" in p, p["hops"]["empirical"]["values"]) == (1, 0, True, [0, 1])


def _split(line, k):
    """`line`, a call of a trace, as `strace -f` prints it when another thread's call comes between its start and its
    end: a read's buffer and length are known at its end, a write's at its start."""
    pid, t, call = line.split(" ", 2)
    name = call.split("(")[0]
    cut = call.index(">, ") + 3 if name.startswith("read") else call.rindex(") = ")
    return (f"{pid} {t} {call[:cut]} <unfinished ...>\n"
            f"{int(pid) + 1 + k} {t} read(9</elsewhere/x>,  <unfinished ...>\n"
            f"{pid} {t} <... {name} resumed>{call[cut:]}")


DISKANN_BUILD = ROOT / "workloads" / "vector-search" / "diskann-build" / "kit"


def test_diskann_build_params_from_a_trace_and_the_files_the_build_left(tmp_path):
    """`diskann-build/kit/params.py`: the base's shape from its header, the shard count and mean
    shard graph from the merge's reads, the merged graph from its writes (and its 8-byte
    header), the graph's degree from the disk index's header (a node's length less its vector
    and its count), and the sizes of the files the build left; a disk index whose header and
    size disagree is refused; `--set` adds the compute, which no trace measures."""
    base = tmp_path / "base.fbin"
    base.write_bytes(struct.pack("<II", 1000, 16) + bytes(1000 * 16 * 4))
    index = tmp_path / "index"
    index.mkdir()
    (index / "ann_pq_compressed.bin").write_bytes(bytes(8 + 1000 * 32))
    # DiskANN's header: save_bin of nine u64s (npts, ndims, medoid, max_node_len, nnodes_per_sector, ...), then
    # 1000 nodes of 16 dimensions at degree 8 (100 bytes), 40 to a sector, in 25 sectors after it
    disk = struct.pack("<ii9Q", 9, 1, 1000, 16, 0, 100, 40, 0, 0, 0, 4096 * 26)
    (index / "ann_disk.index").write_bytes(disk + bytes(4096 * 26 - len(disk)))
    (index / "ann_sample_ids.bin").write_bytes(bytes(8 + 4 * 77))
    trace = tmp_path / "trace.txt"
    trace.write_text("".join(
        [f'7 1.0 read(5</i/ann_subshard-{k}_mem.index>, "\\x00"..., {n}) = {n} <0.000010>\n' for k, n in ((0, 1000), (1, 600), (0, 500), (2, 100))]
        + ['7 1.1 writev(6</i/ann_mem.index>, [{iov_base="\\x00", iov_len=4096}], 1) = 4096 <0.000010>\n',
           '7 1.2 writev(6</i/ann_mem.index>, [{iov_base="\\x00", iov_len=100}], 1) = 100 <0.000010>\n',
           '7 1.3 read(5</i/ann_mem.index>, "", 8) = 8 <0.000010>\n']))
    r = _run(DISKANN_BUILD / "params.py", trace, base, index, "a doc")
    assert r.returncode == 0, r.stderr
    f = json.loads(r.stdout)
    assert (f["abstract"], f["doc"]) == ("diskann_build", "a doc")
    assert values_of(f) == {"dim": 16, "n": 1000, "shards": 3, "pq_code": 32, "degree": 8, "shard_index_bytes": 2200 // 3,
                           "index_bytes": 4204, "sample_rows": 77}
    # a call another thread's cut in two is one call, whichever half holds what is read of it (RC5)
    trace.write_text("".join(_split(x, k) for k, x in enumerate(trace.read_text().splitlines(keepends=True))))
    r = _run(DISKANN_BUILD / "params.py", trace, base, index, "a doc")
    assert r.returncode == 0 and json.loads(r.stdout) == f, r.stdout + r.stderr
    (index / "ann_disk.index").write_bytes(disk + bytes(4096 * 30 - len(disk)))
    r = _run(DISKANN_BUILD / "params.py", trace, base, index, "a doc")
    assert r.returncode == 1 and r.stderr.strip() == ("params.py: ann_disk.index is 30 sectors where its header's 1,000 points of "
                                                      "100 bytes take 26"), r.stderr
    # a build with mips writes 17 dimensions a node, one with pq_disk_bytes its codes: a wrong degree, 9 or below zero (RC8)
    (index / "ann_disk.index").write_bytes(disk[:16] + struct.pack("<Q", 17) + disk[24:32] + struct.pack("<Q", 104) + disk[40:] + bytes(4096 * 27 - len(disk)))
    r = _run(DISKANN_BUILD / "params.py", trace, base, index, "a doc")
    assert r.returncode == 1 and r.stdout == "" and "holds vectors of 17 dimensions where the base's have 16" in r.stderr, r.stdout + r.stderr
    # codes as many as the dimensions pass that check: a build that names their pivots is refused, and one over an earlier build's
    # directory, whose pivots DiskANN leaves there and never names, is not (diskannpy 0.7.0, both traced)
    (index / "ann_disk.index").write_bytes(disk + bytes(4096 * 26 - len(disk)))
    (index / "ann_disk.index_pq_pivots.bin").write_bytes(b"")
    r = _run(DISKANN_BUILD / "params.py", trace, base, index, "a doc")
    assert r.returncode == 0 and json.loads(r.stdout) == f, r.stdout + r.stderr
    plain = trace.read_text()
    trace.write_text('7 1.0 openat(AT_FDCWD</w>, "i/ann_disk.index_pq_pivots.bin", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 4</w/i/ann_disk.index_pq_pivots.bin> <0.000010>\n' + plain)
    r = _run(DISKANN_BUILD / "params.py", trace, base, index, "a doc")
    assert r.returncode == 1 and r.stdout == "" and "pq_disk_bytes" in r.stderr, r.stdout + r.stderr
    trace.write_text(plain)
    (index / "ann_disk.index").write_bytes(disk + bytes(4096 * 26 - len(disk)))
    r = _run(DISKANN_BUILD / "params.py", trace, base, index, "a doc", "--set", "pq_train=59000000000", "--set", "build_time=2")
    assert r.returncode == 0, r.stderr
    assert values_of(json.loads(r.stdout))["pq_train"] == 59000000000 and values_of(json.loads(r.stdout))["build_time"] == 2
    # a second build in the trace is not counted with this one, under DiskANN's own names and the short ones (RC8)
    trace.write_text(plain + plain.replace("/ann_", "/my_ann_") + plain.replace("/ann_", "/ann_2_"))
    r = _run(DISKANN_BUILD / "params.py", trace, base, index, "a doc")
    assert r.returncode == 0 and json.loads(r.stdout) == f, r.stdout + r.stderr
    trace.write_text(plain.replace("ann_subshard", "ann_mem.index_tempFiles_subshard"))
    r = _run(DISKANN_BUILD / "params.py", trace, base, index, "a doc")
    assert r.returncode == 0 and json.loads(r.stdout) == f, r.stdout + r.stderr
    trace.write_text(plain)
    # the directory built again with pq_disk_bytes since the trace: codes of 16 bytes for 64, a degree of -4
    (index / "ann_disk.index").write_bytes(disk[:32] + struct.pack("<Q", 52) + disk[40:] + bytes(4096 * 15 - len(disk)))
    r = _run(DISKANN_BUILD / "params.py", trace, base, index, "a doc")
    assert r.returncode == 1 and r.stdout == "" and "no room for a vector" in r.stderr, r.stdout + r.stderr
    (index / "ann_disk.index").write_bytes(disk + bytes(4096 * 26 - len(disk)))
    u8 = tmp_path / "base.u8bin"                            # a byte a value: the degree came out of a node four times too wide (RC7)
    u8.write_bytes(struct.pack("<II", 1000, 16) + bytes(1000 * 16))
    r = _run(DISKANN_BUILD / "params.py", trace, u8, index, "a doc")
    assert r.returncode == 1 and "is 16,008 bytes where its header's 1,000 points of 16 dimensions take 64,008 as fp32" in r.stderr, r.stdout + r.stderr
    trace.write_text("")
    r = _run(DISKANN_BUILD / "params.py", trace, base, index, "a doc")
    assert r.returncode == 1 and r.stderr.strip() == ("params.py: the trace reads no shard graph of ann (subshard-N_mem.index): "
                                                      "diskann_build models a build that partitions its base (lower --build-gb)"), r.stderr


@pytest.mark.parametrize("dim, calls, alone, said", [
    (384, [1544, 1536, 1536, 1536, 4], 1024, "writes each row of 1,536 bytes in a call of its own, as libstdc++ before GCC 13 does: write_alone is 1024"),
    (384, [9224, 9216, 9216, 3072, 4], None, "writes rows of 1,536 bytes 6 to a call, as libstdc++ from GCC 13 on does: write_alone keeps its default"),
    (1024, [4104, 4096, 4096, 4096, 4], 1024, "write_alone is 1024"), (1024, [8200, 8192, 8192, 4096, 4], None, "4,096 bytes 2 to a call"),
    (128, [8200, 8192, 8192, 512, 4], None, None), (3072, [12296, 12288, 12288, 4], None, None), (128, [], None, None),
    (384, [], None, "warning: the trace writes no shard's rows"),
    (384, [65536, 65536, 1024, 4], None, "warning: the trace writes the shards' rows of 1,536 bytes mostly in calls of 65,536"),
    (128, [4096, 4096, 512, 4], None, "warning: the trace writes the shards' rows of 512 bytes mostly in calls of 4,096")])
def test_diskann_build_params_take_the_library_s_write_of_rows_from_the_trace(tmp_path, dim, calls, alone, said):
    """libstdc++ before GCC 13 writes each row of 1,024 bytes or more by itself, a later one whole rows that fill its buffer: the
    trace tells from 256 dimensions on, and a fit of the older one planned half the writes at 1,536 (RC9). The calls are those of
    diskannpy 0.7.0's builds under both; the ids, the graph, and its copy of the rows, written beside them, are not the rows' file."""
    base, index, trace = tmp_path / "base.fbin", tmp_path / "index", tmp_path / "trace.txt"
    base.write_bytes(struct.pack("<II", 100, dim) + bytes(100 * dim * 4))
    index.mkdir()
    (index / "ann_pq_compressed.bin").write_bytes(bytes(8 + 100 * 16))
    (index / "ann_sample_ids.bin").write_bytes(bytes(8 + 4 * 7))
    node = dim * 4 + 4 + 8 * 4
    sectors = 1 + -(-100 // max(1, 4096 // node)) * -(-node // 4096)
    disk = struct.pack("<ii9Q", 9, 1, 100, dim, 0, node, 1, 0, 0, 0, 4096 * sectors)
    (index / "ann_disk.index").write_bytes(disk + bytes(4096 * sectors - len(disk)))
    others = "".join(f"7 1.0 writev(6</i/ann_mem.index_tempFiles_subshard-0{x}>, [], 2) = 777 <0.000010>\n" * 9 for x in ("_ids_uint32.bin", "_mem.index", "_mem.index.data"))
    trace.write_text(others + "".join(f"7 1.0 writev(5</i/ann_mem.index_tempFiles_subshard-{k}.bin>, [], 2) = {n} <0.000010>\n" for k in range(2) for n in calls)
                     + '7 1.1 read(5</i/ann_mem.index_tempFiles_subshard-0_mem.index>, "", 1000) = 1000 <0.000010>\n'
                     + "7 1.2 writev(6</i/ann_mem.index>, [], 1) = 4096 <0.000010>\n")
    r = _run(DISKANN_BUILD / "params.py", trace, base, index, "a doc")
    assert r.returncode == 0, r.stderr
    assert values_of(json.loads(r.stdout)).get("write_alone") == alone
    assert (said in r.stderr and r.stderr.count("\n") == 1) if said else r.stderr == "", r.stderr


def test_npy_corpus_writes_one_archive_per_sample_as_dlio_does(tmp_path):
    """`npy-per-sample/kit/mkcorpus.py`: `np.savez(x=<uint8 volume>, y)` per sample at
    train/{id div 10000:05}/sample_{id:09}.npz, the volume near the size asked for."""
    np = pytest.importorskip("numpy")
    r = _run(ROOT / "workloads/input-pipeline/map/npy-per-sample/kit/mkcorpus.py", tmp_path, 3, 2 << 20, 0)
    assert r.returncode == 0, r.stderr
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert files == ["train/00000/sample_%09d.npz" % i for i in range(3)]
    for f in files:
        z = np.load(tmp_path / f)
        assert sorted(z.files) == ["x", "y"] and z["x"].shape == (256, 256, 32) and z["x"].dtype == np.uint8 and list(z["y"]) == [0]


# --- the KV-cache kit (workloads/kvcache/lmcache-local-disk/kit) ---------------------------------

KV = ROOT / "workloads" / "kvcache" / "lmcache-local-disk" / "kit"


def _kit(monkeypatch, name, where=KV):
    monkeypatch.syspath_prepend(str(where))
    return importlib.import_module(name)


def _req(t, h, i, o, think=0.5, model="m"):
    return {"t": t, "hash_ids": h, "in": i, "out": o, "think_time": think, "model": model}


# Two AgentX-shaped sessions. Session 0: a main agent that extends its chain (all but the partial
# last block kept), a sub-agent group whose first prompt finds the session's [1, 2] stored and
# extends its own chain, and a main-agent request that cuts its chain to 4 blocks (a rewrite).
# Session 1: no sub-agents; a side call that keeps nothing (a chain of its own), a prompt over the
# context (skipped), and a request of another model (a chain of its own, opening with that
# model's main-agent prefix).
CORPUS = [
    [_req(0, [1, 2, 3, 4, 5], 300, 10), _req(1, [1, 2, 3, 4, 6, 7, 8], 420, 20),
     {"type": "subagent", "requests": [_req(2, [1, 2, 9, 10, 11], 300, 5), _req(3, [1, 2, 9, 10, 12, 13], 380, 6)]},
     _req(4, [1, 2, 3, 4, 20, 21], 350, 8)],
    [_req(0, [30, 31, 32], 150, 7, 1.0), _req(1, [40], 50, 3, None), _req(2, list(range(50, 130)), 5000, 9),
     _req(3, [30, 31, 32, 33], 200, 4, 2.0, "m2")],
]


@pytest.fixture
def corpus(tmp_path):
    p = tmp_path / "traces.jsonl"
    p.write_text("".join(json.dumps({"requests": s}) + "\n" for s in CORPUS))
    return p


def test_agentx_walk_builds_chains_by_continuity_and_counts_a_never_evicting_store(monkeypatch, corpus):
    """`agentx.walk` at 128-token chunks (two hash ids each): the main agent's prefix is the 4 blocks
    its cut keeps, given; a request extends the chain whose last prompt it keeps all but
    the last block of, rewrites it when it keeps less, and starts one when it keeps no more than
    the sub-agents' shared prefix; a chain's kind is the prefix its first prompt opens with."""
    ax = _kit(monkeypatch, "agentx")
    assert ax.main_blocks(corpus, 4) == 4
    flat = []
    ax.flatten(CORPUS[0], flat)
    assert [(g, r["t"]) for g, r in flat] == [(-1, 0), (-1, 1), (0, 2), (0, 3), (-1, 4)]
    assert ax.shared_prefix(flat, 2) == [1, 2] and ax.shared_prefix(flat, 2, "m2") == []
    assert ax.prefixes(flat, 2, 4) == {(0, "m"): [1, 2, 3, 4], (1, "m"): [1, 2]}
    rows, shared = ax.walk(corpus, 10 ** 9, 128, 4096, None, 4)
    got = [(r["ti"], r["fi"], r["chain"], r["first"], r["kind"], r["kept"], r["stored"], r["hit"]) for r in rows]
    assert got == [(0, 0, 0, True, 0, 0, 2, 0), (0, 1, 0, False, 0, 320, 1, 2),       # extends: all 5 blocks kept
                   (0, 2, 1, True, 1, 0, 1, 1), (0, 3, 1, False, 1, 320, 0, 2),
                   (0, 4, 0, False, 0, 256, 0, 2),                                     # a rewrite: 4 of 7 blocks
                   (1, 0, 2, True, 2, 0, 1, 0), (1, 1, 3, True, 2, 0, 0, 0),           # a side call: a chain of its own
                   (1, 3, 4, True, 0, 0, 1, 0)]       # fi 2 is over the context; m2's chunks are its own, never m's
    assert shared == [128]
    assert [r["g"] for r in rows] == [-1, -1, 0, 0, -1, -1, -1, -1]                     # the main agent's lane, or a sub-agent group's
    assert [r["think"] for r in rows] == [0.5] * 5 + [1.0, None, 2.0]
    assert [r["fi"] for r in ax.walk(corpus, 1, 128, 4096)[0]] == [0, 1, 2, 3, 4]       # --traces 1: session 0 only
    assert [(r["ti"], r["fi"]) for r in ax.walk(corpus, 10 ** 9, 128, 4096, {(0, 1), (1, 3)}, 4)[0]] == [(0, 1), (1, 3)]   # a replay's


def test_agentx_keys_chunks_by_model(monkeypatch, tmp_path):
    """LMCache keys a chunk by its model (2026-10-15): a request of model b never hits the chunks
    its session stored for model a, in the corpus's accounting (`walk`'s hits and stores) or in
    the sub-agents' shared prefix (`shared_prefix` with a model, `sub_tokens`). A replay serves one
    model, so its walk and `shared_prefix` without a model (`holds`, `replay_agentx.py`) keep one
    store per session."""
    ax = _kit(monkeypatch, "agentx")
    session = [_req(0, [1, 2, 3, 4, 5], 300, 10, model="a"),
               {"type": "subagent", "requests": [_req(1, [1, 2, 7, 8, 9], 300, 5, model="b")]},
               _req(2, [1, 2, 3, 4, 6], 300, 8, model="b")]
    p = tmp_path / "traces.jsonl"
    p.write_text(json.dumps({"requests": session}) + "\n")
    rows, shared = ax.walk(p, 10 ** 9, 128, 4096)
    assert [(r["stored"], r["hit"]) for r in rows] == [(2, 0), (2, 0), (1, 1)]       # b hits only its sub-agent's [1, 2]
    assert shared == []                                                              # the sub-agent found nothing of b's
    flat = []
    ax.flatten(session, flat)
    assert ax.shared_prefix(flat, 2, "b") == [] and ax.shared_prefix(flat, 2, "b", pooled=True) == [1, 2] == ax.shared_prefix(flat, 2)
    rows, shared = ax.walk(p, 10 ** 9, 128, 4096, {(0, 0), (0, 1), (0, 2)})          # a replay's: one engine, one model
    assert [(r["stored"], r["hit"]) for r in rows] == [(2, 0), (1, 1), (0, 2)] and shared == [128]
    out = tmp_path / "ref.json"
    r = _agentx("reference", p, "--chunk-tokens", 128, "--context", 4096, "--bins", 1, "-o", out)
    assert r.returncode == 0, r.stderr
    ref = json.loads(out.read_text())
    assert (ref["chunks_stored"]["total"], ref["chunks_hit"]["total"], ref["subagent_shared_prefix_tokens"]) == (5, 1, {"median": 0, "n": 0})


def test_agentx_holds_are_counted_past_a_chain_s_base(monkeypatch):
    """A chain's own tokens begin past its kind's prefix or what its session had stored when it began,
    the longer, as `first_in`'s do (DESIGN_REVIEW.md §3.64, note of 2026-11-06): a chain of neither kind
    that opened with another sub-agent type's stored tools is held from past them, not from 0."""
    ax = _kit(monkeypatch, "agentx")
    rows = [dict(chain=0, first=True, kind=0, hit=1), dict(chain=0, first=False, kind=0, hit=3),
            dict(chain=1, first=True, kind=2, hit=3), dict(chain=2, first=True, kind=1, hit=0)]
    assert ax.bases(rows, {0: 256, 1: 128, 2: 0}, 128) == {0: 256, 1: 384, 2: 128}


def test_agentx_lanes_of_finds_the_side_runs_between_the_main_agent_s_requests(monkeypatch):
    """`agentx.lanes_of`: after each main-agent request, the requests of the longest chain of the side run
    before its next (0 none); per side run, the chains it serves in turn (the median distance between two
    requests of one chain) and the requests of its other chains; per request, the session's other
    requests since its chain's previous (DESIGN_REVIEW.md §3.64, note of 2026-11-06). A sub-agent's
    request before the session's first main-agent one follows none."""
    ax = _kit(monkeypatch, "agentx")
    seq = [(-1, 0), (0, 1), (1, 2), (0, 1), (1, 2), (0, 1), (-1, 0), (-1, 0)]       # (group, chain): M, A, B, A, B, A, M, M
    rows = [dict(ti=0, fi=i, g=g, chain=c) for i, (g, c) in enumerate(seq)] + [dict(ti=1, fi=0, g=0, chain=3), dict(ti=1, fi=1, g=-1, chain=4)]
    side, lanes, rest, gap = ax.lanes_of(rows)
    assert side == [3, 0, 0, 0] and lanes == [2] and rest == [2]          # A leads the run, B is its other chain
    assert [gap[(0, i)] for i in range(8)] == [0, 0, 0, 1, 1, 1, 5, 0] and gap[(1, 0)] == gap[(1, 1)] == 0


def _agentx(*args):
    return subprocess.run([sys.executable, str(KV / "agentx.py"), *map(str, args)], capture_output=True, text=True)


def test_agentx_fit_of_the_corpus(tmp_path, corpus):
    """`agentx.py fit` without a replay: the shares are of the walk's rows (the module doc)."""
    out = tmp_path / "fit.json"
    r = _agentx("fit", corpus, "--main-prefix", 4, "--chunk-tokens", 128, "--context", 4000, "--bins", 2, "--turn-bins", 3,
                "--set", "chunk_bytes=1024", "-o", out)
    assert r.returncode == 0, r.stderr
    assert "requests 8, chains 5 (one request: 3, longest 3)" in r.stdout
    f = json.loads(out.read_text())
    assert (f["abstract"], "provenance" in f) == ("lmcache_local_disk", False)
    assert f["doc"].startswith("Fitted by agentx.py to traces.jsonl (2 sessions): 8 requests in 5 chains; 33.3% of continuing "
                               "requests cut their chain (trim) and the chain grows by 100% of the corpus's prompt growth")
    p = values_of(f)
    assert (p["requests"], p["context"], p["chunk_tokens"], p["sys_prompts"], p["sub_prompts"], p["chunk_bytes"]) == (8, 4096, 128, 2, 2, 1024)
    assert (p["sys_tokens"], p["sub_tokens"], p["concurrency"], p["retain"]) == (256, 128, 1, 8)
    # the main agent's lane (DESIGN_REVIEW.md §3.64, note of 2026-11-06): its chains' kinds and lengths, and after each of
    # its requests the sub-agents' requests before its next (fi 1 of session 0 is followed by fi 2 and 3)
    assert p["kind"]["empirical"]["weights"] == [2, 0, 2]
    assert p["turns"]["empirical"]["values"] == [1, 1, 3]                 # main-lane chain lengths 1, 1, 1, 3 in three shares
    # the side run's leading chain is 2 requests long, after one of the six main-agent requests: none, or the runs' lengths
    assert p["side"]["mixture"] == [{"weight": 0.8333, "dist": {"const": 0}}, {"weight": 0.1667, "dist": {"empirical": {"values": [2], "weights": [1]}}}]
    assert p["side_lanes"]["empirical"]["values"] == [1]                  # the one side run's chain is served alone
    assert p["side_kind"]["empirical"]["weights"] == [0, 1, 0]
    assert p["side_turns"]["empirical"]["values"] == [1]                  # no other chain: the default
    # extends: in - previous in - previous out (110, 75); the rewrite: in - kept (350 - 256)
    assert p["turn_in"]["empirical"]["values"] == [84, 110]
    # past the kind's prefix or what the session had stored, the longer: 300-256, 300-128, 150, 50, max(0, 200-256)
    assert p["first_in"]["empirical"]["values"] == [22, 124]
    assert p["turn_out"]["empirical"]["values"] == [4, 11]
    assert p["trim"]["mixture"] == [{"weight": 0.6667, "dist": {"const": 0}},
                                    {"weight": 0.3333, "dist": {"empirical": {"values": [184], "weights": [1]}}}]   # 420 + 20 - 256
    assert p["think"]["empirical"]["values"] == [500000000, 1166666667]   # None (no think time) left out
    assert p["reuse"]["mixture"][0]["weight"] == 0


def _session_corpus(tmp_path):
    """Four sessions for the session generator's fit: each a main agent extending its prompt, a
    long gap every third step, and a sub-agent group beside it."""
    sessions = []
    for si in range(4):                     # a main agent extending its prompt, a sub-agent group beside it
        base, t, main = list(range(1000 * si, 1000 * si + 8)), 0.0, []
        for i in range(8):
            main.append(_req(t, base + list(range(1000 * si + 100, 1000 * si + 100 + 2 * i)), 64 * (8 + 2 * i) + 10, 50 + i))
            main[-1]["api_time"] = 2.0
            t += 3.0 + (90.0 if i % 3 == 2 else 0.0)          # a long gap now and then
        sub = [_req(t0, base[:4] + list(range(1000 * si + 500, 1000 * si + 500 + j + 1)), 64 * (5 + j), 20)
               for j, t0 in enumerate((4.0, 70.0, 140.0, 141.0, 210.0, 280.0))]
        for q in sub:
            q["api_time"] = 0.0
        sessions.append(main[:2] + [{"type": "subagent", "requests": sub}] + main[2:])
    corpus = tmp_path / "sessions.jsonl"
    corpus.write_text("".join(json.dumps({"block_size": 64, "hash_id_scope": "local", "requests": s}) + "\n" for s in sessions))
    return corpus


def _common_trace(corpus):
    """`corpus` as the common prompt trace `heldout.py` reads (2026-12-19)."""
    out = corpus.with_name("trace.jsonl")
    r = subprocess.run([sys.executable, str(KV / "read_agentx.py"), str(corpus), "-o", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


def test_agentx_sessions_fits_the_session_generator(tmp_path):
    """`agentx.py sessions`: the session generator's fit (brief item 71, `gen5`), read by
    `lmcache_local_disk_tiered.py`: per class of sessions (by mean prompt, equal shares of the
    requests) quantile tables on one grid, and the corpus-wide tables, shares, and constants."""
    corpus = _session_corpus(tmp_path)
    out = tmp_path / "fit.json"
    r = _agentx("sessions", corpus, "--main-prefix", 0, "--classes", 2, "--points", 4, "--bands", 1000, "-o", out)
    assert r.returncode == 0, r.stderr
    f = json.loads(out.read_text())
    g, cl = f["glob"], f["classes"]
    assert g["grid"] == [0.0, 0.25, 0.5, 0.75, 0.97, 0.99, 0.995, 0.999, 1.0]
    assert len(cl) == 2 and sum(c["weight"] for c in cl) == 4                 # two sessions each
    assert all(len(c["main"]["rate"]) == len(g["grid"]) for c in cl)
    assert all(len(c[w]["steps"]) and abs(sum(c[w]["steps"].values()) - 1) < 1e-3 for c in cl for w in ("main", "sub"))
    assert g["mb"] == 0 and g["cap"] == 64 * 22 + 10                          # no main-agent cut; the longest prompt
    assert len(g["prof"]) == 10
    for k in ("p_has_sp", "p_ext_full"):
        assert 0 <= g[k] <= 1, k
    assert len(g["p_sync_size"]) == 6 and "p_sync" not in g                  # by batch size (2026-12-09)
    for k in ("first_main", "sub_first", "out_main", "api_main", "z_main", "batch", "spawn", "tool_sub", "t2_ext"):
        assert len(g[k]) == len(g["grid"]), k
    # a class's per-session draws are its sessions' rows, one drawn whole (2026-12-09, ~~its values a
    # table, each drawn apart~~, item 83 (e)): eight main requests a session, sub-agents, one batch,
    # a shared prefix of 4 blocks (`sp`, also the table a row's 0 is drawn from), the pace; no prefix
    # break (~~no compaction, `dfrom` 0~~: its threshold retired for `brk`, 2026-12-08)
    for c in cl:
        assert [x[:4] for x in c["sess"]] == [[8, 1, 1, 4], [8, 1, 1, 4]]
        assert not {"n_main", "n_batch", "p_sub", "dfrom"} & set(c) and c["sp"] == {"values": [4.0, 4.0]}
        assert c["t2"] == {"values": [0.0]}         # no shared prefix: every first prompt is long, its second `t2_ext`'s
        assert all(isinstance(c[w]["fresh"], list) for w in ("main", "sub"))   # the step's tables keep the grid
    assert all(set(g["brk"][k]) == {0.0} for k in ("h_cut", "h_resend", "h_grow")) and g["brk"]["cut_new"] == {"values": [0.0]}
    # the gaps labelled by the kit's classifier (gaps.json: 10^1.5 s and longer a human's), by the
    # band of the prompt before the gap (`--bands`, here 1000 tokens): the main agent's prompts are
    # 522 to 1418 tokens, its 1 s gaps a tool's and its 91 s gaps (after every third request) a
    # human's, each less its 2 s api_time; below 1000 tokens three tools' and a human's, from it two and one;
    # labelled by the gap as measured, each table holds it divided by its session's pace and the opening
    # (2026-12-09; ~~1 s and 91 s~~), a human's still 91 times a tool's at a position
    assert g["gaps"]["source"].startswith("semianalysisai/cc-traces-0")
    assert g["band_edges"] == [1000] and g["p_human_band"] == [0.25, pytest.approx(1 / 3)]
    assert all(min(h) > 10 * max(t) for h, t in zip(g["think_band"], g["tool_band"]))
    assert not {"think_main", "tool_main", "turn_steps"} & set(g)              # a turn's steps retired for the bands
    assert not any(k.startswith(("idle_l_", "idle_s_", "plong_", "lam_")) for k in g) and "n_edges" not in g
    assert "sessions" in r.stdout and "numbers" in r.stdout


def test_agentx_sessions_fits_each_session_s_pace_and_the_main_agent_s_opening(tmp_path):
    """`agentx.py sessions` draws a session's traits together (brief item 74, 2026-12-09): a class's
    `sess` holds each of its sessions' rows, `[n_main, has_sub, n_batch, sp, fo, fg]`, one drawn whole,
    so a session's length, sub-agents, and pace keep the corpus's joint law (the corpus's fast sessions
    reach the main agent's step 21 within the hour; drawn apart, too few did). Its pace: `fo`, the mean
    of its replies' tokens, and `fg`, the geometric mean of its gaps (each at least 0.05 s; a human's
    long pause would set an arithmetic mean), and the reply and gap tables are fitted to what is left
    once a session's own is divided out. The main agent's opening, by the position of its request
    (`pos_edges`): `prof_out`, a reply's mean against the session's (arithmetic), and `prof_gap`, the
    gap before the request's (geometric), divided out of the tables in turn. A batch is synchronous by
    its size, `p_sync_size`, 1 to 6 and more (in the corpus 0.87 of single sub-agents, 0.27 of six).
    Here two sessions, one twice as fast as the other: replies of 10 and 20 tokens and gaps of 1 and 2 s,
    the main agent's first reply a fifth of the rest, and the gap before its second request half the rest."""
    sessions = []
    for si, pace in enumerate((1, 2)):
        base, t, main = list(range(1000 * si, 1000 * si + 8)), 0.0, []
        for i in range(6):
            main.append(_req(t, base + list(range(1000 * si + 100, 1000 * si + 100 + 2 * i)), 64 * (8 + 2 * i), (2 if i == 0 else 10) * pace))
            main[-1]["api_time"] = 0.0
            t += (0.5 if i == 0 else 1.0) * pace
        sessions.append(main)
    corpus, out = tmp_path / "pace.jsonl", tmp_path / "fit.json"
    corpus.write_text("".join(json.dumps({"requests": x}) + "\n" for x in sessions))
    r = _agentx("sessions", corpus, "--main-prefix", 0, "--classes", 1, "--points", 4, "--bands", 1000000, "-o", out)
    assert r.returncode == 0, r.stderr
    f = json.loads(out.read_text())
    g, c = f["glob"], f["classes"][0]
    fo = [(2 + 5 * 10) * p / 6 for p in (1, 2)]
    fg = [math.exp((math.log(0.5) + 4 * math.log(1.0)) / 5) * p for p in (1, 2)]
    assert [x[:4] for x in c["sess"]] == [[6, 0, 0, 0], [6, 0, 0, 0]]
    assert [x[4] for x in c["sess"]] == pytest.approx(fo) and [x[5] for x in c["sess"]] == pytest.approx(fg)
    assert g["pos_edges"] == [1, 2, 3, 6, 11, 21, 41, 81]
    # what is left once the session's pace is divided out is the same for both: a reply 2/(52/6)
    # of the mean at the first request and 10/(52/6) after, so the opening's profile is a fifth
    po = g["prof_out"]
    assert po[0] == pytest.approx(12 / 52) and po[1:4] == pytest.approx([60 / 52] * 3)   # positions 1, 2, 3-5, 6-10
    assert po[4:] == [1.0] * 4                                                # no request there
    assert set(round(x, 6) for x in g["out_main"]) == {1.0}                   # both divided out
    pg = g["prof_gap"]                                                        # the gap before the second request, geometric
    assert pg[1] == pytest.approx(0.5 / math.exp(math.log(0.5) / 5)) and pg[2] == pytest.approx(1 / math.exp(math.log(0.5) / 5))
    assert pg[0] == 1.0 and all(x == 1.0 for x in pg[4:])
    assert set(round(x, 6) for x in g["tool_band"][0]) == {1.0}               # every gap a tool's, under the band's edge
    assert g["p_sync_size"] == [0.0] * 6                                      # no batch


def test_agentx_sessions_fits_the_second_prompt_by_the_first_s_length(tmp_path):
    """`agentx.py sessions` fits the main agent's second prompt by the first's length (brief item 74,
    2026-12-09): after a side call, a first prompt shorter than the shared prefix, the second's size,
    `t2` (it opens with the prefix, every session's tools and system prompt, and the rest is new); after
    a first prompt as long as the prefix, what the second adds past all of it, `t2_ext` (in the corpus 82
    of 82 such second prompts keep the whole first). `t2_new`, one table for both and the cause of a
    second prompt's writes 29 % too many, is gone. Here the prefix is 4 blocks (each session's cut keeps
    them): two sessions open with a side call and two with the prefix, extended by 3 blocks."""
    sessions = []
    for si in range(4):
        own = [5000 + 100 * si + j for j in range(12)]
        side = si < 2
        p1 = [900 + si] if side else [1, 2, 3, 4, 800 + si]
        p2 = [1, 2, 3, 4] + own[:4] if side else p1 + own[:3]
        p3 = p2 + own[4:8]
        p4 = [1, 2, 3, 4] + own[8:12]                        # a cut to the prefix: `main_blocks` finds 4
        sub = {"type": "subagent", "requests": [_req(3.0, [7000 + si, 7100 + si], 128, 5), _req(3.5, [7000 + si, 7100 + si, 7200 + si], 192, 5)]}
        sessions.append([_req(0.0, p1, 64 * len(p1), 5), _req(2.0, p2, 64 * len(p2), 5), sub, _req(4.0, p3, 64 * len(p3), 5),
                         _req(6.0, p4, 64 * 8, 5)])
    corpus, out = tmp_path / "side.jsonl", tmp_path / "fit.json"
    corpus.write_text("".join(json.dumps({"requests": x}) + "\n" for x in sessions))
    r = _agentx("sessions", corpus, "--main-prefix", 4, "--classes", 1, "--points", 4, "--bands", 1000, "-o", out)
    assert r.returncode == 0, r.stderr
    g = json.loads(out.read_text())["glob"]
    c = json.loads(out.read_text())["classes"][0]
    assert g["mb"] == 4 and "t2_new" not in g
    assert set(g["t2_ext"]) == {192.0}                                   # 3 blocks past the first's 5
    assert c["t2"] == {"values": [512.0, 512.0]}                          # the side calls' second prompts only
    # the second prompt is its own step, never a fresh prompt's, though after a side call it shares
    # nothing with the prompt before it (2026-12-07: 306 such in the corpus's 1,174 fresh main
    # prompts made a fresh prompt's new blocks a third too many); here the main agent has no other
    assert set(g["fnew_main"]) == {0.0} and set(c["main"]["fresh"]) == {0.0}


def test_agentx_sessions_fits_the_main_agent_s_prefix_breaks(tmp_path):
    """`agentx.py sessions`' `brk`, the main agent's prefix breaks (brief item 74, 2026-12-08): a
    prompt from the third on that the fit calls a compaction (C) or a cut to the shared prefix (M)
    breaks the prefix the prompt before it had, and every block past the break is new, whatever its
    text, a block's hash covering every token before it (in the corpus not one of the 863,992 blocks
    past its 427 breaks reuses an id). By the size of the prompt before it against the prompt before
    (`--break-bands`), a break is a cut (under 0.7 of it: a summary), a re-send (0.7 to 1.1: the
    context again after a change near its start), or a grow (past 1.1). The fit gives, by band of
    the prompt before, each kind's share of the main agent's requests from the third on, and as
    values each kind's depth (the tokens kept), a cut's new tokens, a re-send's ratio, and a grow's
    size; the main agent's step kinds hold no C or M, and the compaction's threshold tables
    (`dfrom`, `p_nodeep`, `keepC`, `cutnewC`) are gone. Here every session's main agent extends
    twice past the 4-block prefix, then re-sends (16 blocks to 16, kept 4), cuts (16 to 6), and
    grows (6 to 14), the last before 1000 tokens and the other two after."""
    sessions = []
    for si in range(4):
        own = iter(range(5000 + 1000 * si, 6000 + 1000 * si))
        nx = lambda n: [next(own) for _ in range(n)]          # noqa: E731
        pre = [1, 2, 3, 4]
        m1 = pre + nx(4)
        m2 = m1 + nx(4)
        m3 = m2 + nx(4)
        m4 = pre + nx(12)                                      # a re-send: 16 blocks again, its 12 past the prefix new
        m5 = pre + nx(2)                                       # a cut: a summary of 2 blocks
        m6 = pre + nx(10)                                      # a grow: 6 blocks to 14
        sub = {"type": "subagent", "requests": [_req(3.0, [7000 + si, 7100 + si], 128, 5), _req(3.5, [7000 + si, 7100 + si, 7200 + si], 192, 5)]}
        main = [_req(2.0 * j, h, 64 * len(h), 5) for j, h in enumerate(([900 + si], m1, m2, m3, m4, m5, m6))]
        sessions.append(main[:2] + [sub] + main[2:])
    corpus, out = tmp_path / "breaks.jsonl", tmp_path / "fit.json"
    corpus.write_text("".join(json.dumps({"requests": x}) + "\n" for x in sessions))
    r = _agentx("sessions", corpus, "--main-prefix", 4, "--classes", 1, "--points", 4, "--bands", 1000, "--break-bands", 1000, "-o", out)
    assert r.returncode == 0, r.stderr
    f = json.loads(out.read_text())
    g, c = f["glob"], f["classes"][0]
    assert g["mb"] == 4
    b = g["brk"]
    # the requests from the third: m2 (after 512 tokens), m3 (768), m6 (384) below 1000; m4 and m5 (1024) from it
    assert b["edges"] == [1000]
    assert b["h_cut"] == [0.0, 0.5] and b["h_resend"] == [0.0, 0.5] and b["h_grow"] == [pytest.approx(1 / 3), 0.0]
    for k in ("depth_cut", "depth_resend", "depth_grow"):
        assert b[k] == {"values": [256.0] * 4}, k               # each breaks past the prefix's 4 blocks
    assert b["cut_new"] == {"values": [128.0] * 4} and b["resend"] == {"values": [1.0] * 4} and b["grow_to"] == {"values": [896.0] * 4}
    assert not {"C", "M"} & set(c["main"]["steps"]) and not any({"C", "M"} & set(v) for k, v in g["afterF"].items() if k.startswith("main"))
    assert not {"dfrom", "p_nodeep", "n_compact"} & set(c) and not {"keepC", "cutnewC"} & set(c["main"])


def test_agentx_table_s_top_segment_keeps_the_mean_of_the_values_it_stands_for(monkeypatch):
    """A quantile table's last segment, from its last grid point below 1 to its top, is drawn by
    linear interpolation, so its mean is the two points' midpoint: the top point is set so that
    midpoint is the mean of the values above the point below it, never above the largest value
    (brief item 71's held-out rerun, 2026-12-04: the top drawn as the largest value made a
    sub-agent's tool time average 45 s where the corpus's is 10.9 s)."""
    ax = _kit(monkeypatch, "agentx")
    grid = [0.0, 0.5, 0.999, 1.0]
    v = [1.0] * 9990 + [10.0] * 10 + [100000.0]                # 10,001 values, one far out
    t = ax.table(v, grid)
    top = v[9990:]                                               # those at or past the .999 point
    assert t[:3] == [1.0, 1.0, 10.0]
    assert t[3] == round(2 * sum(top) / len(top) - 10.0, 3) and (t[2] + t[3]) / 2 == pytest.approx(sum(top) / len(top), abs=1e-3)
    assert ax.table([5.0] * 7, grid) == [5.0] * 4                # a tail bunched at its top keeps it
    assert ax.table([1.0, 2.0, 3.0], grid)[-1] == 3.0            # never past the largest value
    assert ax.table([], grid) == [0.0] * 4


@pytest.fixture
def session_fit(tmp_path):
    """The four sessions of `_session_corpus` and the generator's fit to them. They have no fresh
    prompt, so the fit has no step kinds after one; the generator, as the abstract, takes the
    corpus's four rows as given (the main agent's second prompt counts as a bigger fresh one), and
    the test gives them: an extension after each."""
    corpus, out = _session_corpus(tmp_path), tmp_path / "fit.json"
    r = _agentx("sessions", corpus, "--main-prefix", 0, "--classes", 2, "--points", 4, "--bands", 1000, "-o", out)
    assert r.returncode == 0, r.stderr
    f = json.loads(out.read_text())
    for after in ("mainFb", "mainFs", "subFb", "subFs"):
        f["glob"]["afterF"].setdefault(after, {"E": 1.0})
    out.write_text(json.dumps(f))
    return corpus, out


def test_heldout_generates_a_session_of_the_fit_in_planned_time_order(monkeypatch, session_fit):
    """`heldout.generate`, the Python reference generator (brief item 71, `gen6` with stage 4's
    timing): a session as `agentx.flatten` gives one, the main agent's first request at 0, every
    request in time order with a prompt of whole 64-token blocks, the same session at the same
    seed; a sub-agent's first prompt opening with the sub-agents' shared prefix as often as the fit
    says (the four sessions' never do, so a variant of their fit says always)."""
    ho = _kit(monkeypatch, "heldout")
    fit = json.loads(session_fit[1].read_text())
    shared = json.loads(json.dumps(fit))
    shared["glob"].update(p_has_sp=1.0, sub_past=[64.0] * len(fit["glob"]["grid"]))
    seen = collections.Counter()
    for seed in range(12):
        for f in (fit, shared):
            fl, sp, _ = ho.generate(f, seed)
            assert (fl, sp, _) == ho.generate(f, seed)
            assert fl[0][0] == -1 and fl[0][1]["t"] == 0.0
            assert [r["t"] for _, r in fl] == sorted(r["t"] for _, r in fl)
            assert all(r["in"] == 64 * len(r["hash_ids"]) and r["out"] >= 1 for _, r in fl)
            firsts = [next(r for g_, r in fl if g_ == g)["hash_ids"] for g in {g for g, _ in fl if g >= 0}]
            opens = sum(1 for h in firsts if sp and h[:len(sp)] == sp and len(h) == len(sp) + 1)
            seen[f is shared, "subs"] += len(firsts)
            seen[f is shared, "opens"] += opens
    assert seen[False, "subs"] and seen[False, "opens"] == 0
    assert seen[True, "subs"] and seen[True, "opens"] == seen[True, "subs"]
    assert ho.generate(fit, 1) != ho.generate(fit, 2)


def test_heldout_generates_the_main_conversation_after_the_shared_prefix(monkeypatch, session_fit):
    """`heldout.generate`'s main agent as the corpus starts it (brief item 74, 2026-12-07): a session's
    shared prefix (`pre`, returned) is `mb` blocks, its tools and system prompt, the same in every
    session; a first prompt that long starts with it, a shorter one is a side call sharing nothing (in
    the corpus 293 sessions of 393, none sharing a block with the prefix or the second prompt), and a
    second prompt after it is sized by `t2` alone (2026-12-09: no longer the larger of it and `t2_new`,
    which drew it too long), and one of `mb` blocks or more starts with the whole prefix, kept, and
    continues fresh (276 of 276), a shorter one is the prefix's start (17 of 17 write nothing); a second
    prompt after a long first is the whole first, kept, extended by `t2_ext` (82 of 82)."""
    ho = _kit(monkeypatch, "heldout")
    fit = json.loads(session_fit[1].read_text())
    ng = len(fit["glob"]["grid"])
    for first, t2, want in ((128.0, 640.0, 10), (128.0, 192.0, 3), (384.0, 640.0, 9)):   # 2 blocks and 6, the prefix 4
        f = json.loads(json.dumps(fit))
        f["glob"].update(mb=4, first_main=[first] * ng, t2_ext=[192.0] * ng)
        f["glob"].pop("t2_new", None)
        for c in f["classes"]:
            c["t2"] = {"values": [t2]}
        for seed in range(6):
            fl, sp, pre = ho.generate(f, seed)
            m = [r for g, r in fl if g < 0]
            h0, h1 = m[0]["hash_ids"], m[1]["hash_ids"]
            assert len(pre) == 4 and len(h1) == want
            if first < 256:
                assert len(h0) == 2 and m[0]["kept"] == 0 and not set(h0) & set(pre) and not set(h0) & set(h1)
                if want >= 4:
                    assert h1[:4] == pre and m[1]["kept"] == 4 and not set(h1[4:]) & set(pre)
                else:
                    assert h1 == pre[:want] and m[1]["kept"] == want      # within the prefix, nothing new
            else:
                assert len(h0) == 6 and h0[:4] == pre and m[0]["kept"] == 4
                assert h1[:6] == h0 and m[1]["kept"] == 6 and not set(h1[6:]) & set(h0)   # the first, then 3 new


def test_heldout_breaks_the_main_agent_s_prefix_as_the_fit_says(monkeypatch, session_fit):
    """`heldout.generate`'s main agent breaks its prefix as the fit's `brk` says (brief item 74,
    2026-12-08), in place of a compaction at a threshold drawn again after each: from the third prompt,
    by the band of the prompt before it, a cut, a re-send, or a grow, each with its share; the break
    keeps the depth drawn (never more than the prompt before) and every block past it is new; a cut
    adds its new tokens, a re-send is the prompt before's size times its ratio, a grow is its size;
    a prompt before at `cap` (the longest prompt, a full window) is cut when nothing else breaks it.
    Each is the step kind C, and the main agent never has an M."""
    ho = _kit(monkeypatch, "heldout")
    fit = json.loads(session_fit[1].read_text())

    def variant(h, edges=(), cap=1 << 30):
        f = json.loads(json.dumps(fit))
        z = [0.0] * (len(edges) + 1)
        f["glob"]["brk"] = dict(edges=list(edges), h_cut=z, h_resend=z, h_grow=z, depth_cut={"values": [128.0]},
                                depth_resend={"values": [192.0]}, depth_grow={"values": [64.0]}, cut_new={"values": [256.0]},
                                resend={"values": [1.5]}, grow_to={"values": [1280.0]})
        f["glob"]["brk"].update(h)
        f["glob"]["cap"] = cap
        return f
    size = {"cut": lambda k, n: k + 4, "resend": lambda k, n: max(k + 1, int(n * 1.5)), "grow": lambda k, n: max(k + 1, 20)}
    depth = {"cut": 2, "resend": 3, "grow": 1}
    for kind in ("cut", "resend", "grow"):
        f = variant({"h_" + kind: [1.0]})
        for seed in range(6):
            m = [r for g, r in ho.generate(f, seed)[0] if g < 0]
            for j in range(2, len(m)):                        # from the third prompt each a break of the one before
                h0, h1 = m[j - 1]["hash_ids"], m[j]["hash_ids"]
                kept = min(depth[kind], len(h0))
                assert m[j]["kind"] == "C" and m[j]["kept"] == kept and h1[:kept] == h0[:kept], (kind, seed, j)
                assert len(h1) == size[kind](kept, len(h0)), (kind, seed, j)
                assert not set(h1[kept:]) & {b for r in m[:j] for b in r["hash_ids"]}   # every block past it new
    # by the band of the prompt before: a re-send only after one of 1000 tokens or more
    f = variant({"h_resend": [0.0, 1.0]}, edges=[1000])
    seen = collections.Counter()
    for seed in range(6):
        m = [r for g, r in ho.generate(f, seed)[0] if g < 0]
        for j in range(2, len(m)):
            seen[m[j]["kind"] == "C"] += 1
            assert (m[j]["kind"] == "C") == (len(m[j - 1]["hash_ids"]) * 64 >= 1000), (seed, j)
    assert seen[True] and seen[False]
    # none: no C or M; at the cap (10 blocks), a cut
    for cap in (1 << 30, 640):
        for seed in range(6):
            m = [r for g, r in ho.generate(variant({}, cap=cap), seed)[0] if g < 0]
            assert all(r["kind"] != "M" for r in m)
            for j in range(2, len(m)):
                atcap = len(m[j - 1]["hash_ids"]) * 64 >= cap
                assert (m[j]["kind"] == "C") == atcap and (not atcap or len(m[j]["hash_ids"]) == min(2, len(m[j - 1]["hash_ids"])) + 4)


def test_heldout_generates_each_agent_s_prompts_from_its_own_pool_with_what_it_kept(monkeypatch, session_fit):
    """`heldout.generate` as the KV abstract draws since 2026-11-29 (brief item 74, 2026-12-07): a
    fresh prompt's start is from its own agent's prompts, a sub-agent's first from the main agent's
    as they stood when it was spawned, never a lane's running beside it; each request reports its
    step's kind and `kept`, its leading blocks stored before as the abstract counts them (the main
    agent's shared prefix for its first prompt, which the four sessions' fit has none of, the
    sub-agents' shared prefix, or an earlier prompt's), and `after`, what it waits for as the
    abstract's lanes do (its lane's previous request; a sub-agent's first, the request that spawned
    it; a main request after a synchronous batch, also each member's last)."""
    ho = _kit(monkeypatch, "heldout")
    fit = json.loads(session_fit[1].read_text())
    fresh = json.loads(json.dumps(fit))             # a variant of the four sessions' fit: half its steps fresh, its batches synchronous
    ng = len(fit["glob"]["grid"])
    fresh["glob"].update(cap=1 << 30, mb=2, p_sync_size=[1.0] * 6, fnew_main=[128.0] * ng, fnew_sub=[128.0] * ng)
    fresh["glob"]["afterF"] = {k: {"F": 0.5, "E": 0.5} for k in fresh["glob"]["afterF"]}
    z = [0.0] * len(fit["glob"]["brk"]["h_cut"])
    fresh["glob"]["brk"].update(h_cut=z, h_resend=[0.2] * len(z), h_grow=z, depth_resend={"values": [128.0]})   # a re-send now and then
    for c in fresh["classes"]:
        for agent in ("main", "sub"):
            c[agent].update(steps={"F": 0.5, "E": 0.5}, fresh=[640.0] * ng)
    kinds = collections.Counter()
    for seed, f in itertools.product(range(12), (fit, fresh)):
        fl, sp, _ = ho.generate(f, seed)
        sent = collections.defaultdict(list)            # a group's prompts so far
        group = {r["id"]: g for g, r in fl}
        last = {}                                       # a group's last request's id
        for g, r in fl:
            h, kept = r["hash_ids"], r["kept"]
            assert 0 <= kept <= len(h)
            # what it waits for: its lane's previous request, or for a sub-agent's first the main
            # agent's request that spawned it, U(0, 1) s after its end; a main request also a
            # synchronous batch's members' last requests
            after = dict(r["after"])
            assert all(j < r["id"] and d >= 0 for j, d in r["after"])
            if g not in last:
                assert after == {} if g < 0 else (len(after) == 1 and all(group[j] < 0 and d < 1 for j, d in after.items()))
            else:
                assert last[g] in after and all(group[j] >= 0 for j in after if j != last[g])
                assert g < 0 or len(after) == 1
                kinds["sync"] += len(after) > 1
            last[g] = r["id"]
            if not sent[g]:
                assert r["kind"] == ""
                if g < 0:
                    assert kept == (f["glob"]["mb"] if len(h) >= f["glob"]["mb"] else 0)
                elif kept:                  # the main agent's pool: its prompts but its first
                    assert (sp and h[:kept] == sp) or any(q[:kept] == h[:kept] for q in sent[-1][1:])
            elif kept:
                assert any(q[:kept] == h[:kept] for q in sent[g]), (g, r["kind"])
            kinds[g < 0, r["kind"], kept > 0] += 1
            sent[g].append(h)
    assert fit["glob"]["mb"] == 0 and kinds[True, "", False] == kinds[True, "", True] == 12
    assert kinds[True, "2", True] and kinds[True, "C", True]
    assert all(kinds[w, k, True] for w in (True, False) for k in "EF") and kinds["sync"]


def test_heldout_replay_counts_the_chunk_reads_and_writes_in_the_window(monkeypatch, session_fit):
    """`heldout.replay` (brief item 71's check, `sim5h.py`'s tree order): the corpus's sessions, a
    half's, or the generator's, on an engine's slots, steady or on the morning ramp; per pool, the
    chunk reads and writes in the counted window. A store writes a chunk once, whatever the engine
    holds, so the writes are every pool's; an engine holding nothing reads the most."""
    ho = _kit(monkeypatch, "heldout")
    corpus = ho.Corpus(str(_common_trace(session_fit[0])), 0)
    assert len(corpus.off) == 4 and corpus.session(0)[0][0][0] == -1
    fit = json.loads(session_fit[1].read_text())
    for kw in (dict(), dict(half="odd"), dict(fit=fit), dict(fit=fit, ramp=3)):
        row = ho.replay(corpus, 1, streams=4, slots=2, pools=(-1, 512, 4096), **kw)
        assert row == ho.replay(corpus, 1, streams=4, slots=2, pools=(-1, 512, 4096), **kw)
        assert row["window"] == (5400.0 if kw.get("ramp") else 7200.0) and row["measured"] > 0
        assert 0 < row["util"] <= 1 and row["req_per_s"] == row["measured"] / row["window"]
        none, small, big = row["pools"]
        assert none["pool"] == -1 and none["preempted"] == 0
        assert none["writes"] == small["writes"] == big["writes"] > 0
        assert none["reads"] >= small["reads"] >= big["reads"]
    assert ho.replay(corpus, 1, 4, 2, (-1,)) != ho.replay(corpus, 2, 4, 2, (-1,))


def _heldout(*args):
    return subprocess.run([sys.executable, str(KV / "heldout.py"), *map(str, args)], capture_output=True, text=True)


def test_heldout_check_judges_each_half_s_fit_on_the_other_half(tmp_path, session_fit):
    """`heldout.py replay`, one row; `check`, the rerun's grid (each half's fit on each half's
    table, steady and on the ramp, and the whole fit on the whole table) summarized; `summary` of
    the rows, the generator against the table as a ratio with its standard error."""
    corpus, fit = _common_trace(session_fit[0]), session_fit[1]
    r = _heldout("replay", corpus, "--half", "even", "--main-prefix", 0, "--seed", 1, "--streams", 4, "--slots", 2, "--pools", "none,512")
    assert r.returncode == 0, r.stderr
    row = json.loads(r.stdout)
    assert row["form"] == "table.even" and [p["pool"] for p in row["pools"]] == [-1, 512]
    r = _heldout("replay", corpus, "--fit", fit, "--seed", 1, "--streams", 4, "--slots", 2, "--ramp", 3)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["form"] == "gen.fit.json" and json.loads(r.stdout)["K"] == 3
    assert json.loads(_heldout("replay", corpus, "--whole", "--main-prefix", 0, "--seed", 1, "--streams", 2, "--slots", 1).stdout)["form"] == "table.all"
    out = tmp_path / "rows.jsonl"
    r = _heldout("check", corpus, "--even", fit, "--odd", fit, "--whole", fit, "--seeds", 2, "--whole-seeds", 2,
                 "--streams", 4, "--slots", 2, "--jobs", 2, "-o", out)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 2 * 2 * 2 * 2 + 2 * 2 * 2
    assert {x["form"] for x in rows} == {"gen.even", "gen.odd", "gen.all", "table.even", "table.odd", "table.all"}
    lines = r.stdout.splitlines()
    assert lines[0].startswith("case") and len(lines) == 1 + 3 * 5          # K0 6M and 12M, K3 6M; four half cases and the whole
    assert any("fit even on odd  held" in x for x in lines) and any("fit all  on all  whole" in x for x in lines)
    assert all(" 2  2 | " in x for x in lines[1:])
    assert _heldout("summary", out).stdout == r.stdout
    one = tmp_path / "one.jsonl"
    one.write_text("\n".join(json.dumps(x) for x in rows if x["seed"] == 1) + "\n")
    assert "+-" in _heldout("summary", one).stdout                         # one seed: no standard error, 0
    r = _heldout("replay", corpus, "--seed", 1)
    assert r.returncode == 2 and "one of the arguments --fit --half --whole is required" in r.stderr


def test_heldout_replay_and_check_take_the_main_prefix_given(tmp_path, session_fit):
    """`--main-prefix`, and the line that says it: with each session's first 8 blocks every session's, the corpus's own sessions write fewer chunks."""
    corpus, fit, got = _common_trace(session_fit[0]), session_fit[1], {}
    for n in (0, 8):
        r = _heldout("replay", corpus, "--whole", "--seed", 1, "--streams", 4, "--slots", 2, "--main-prefix", n)
        assert r.returncode == 0 and r.stderr.startswith(f"heldout.py: main prefix {n} blocks, given"), r.stderr
        c = _heldout("check", corpus, "--even", fit, "--odd", fit, "--whole", fit, "--seeds", 1, "--whole-seeds", 1, "--streams", 4, "--slots", 2,
                     "--jobs", 2, "--main-prefix", n, "-o", tmp_path / "rows.jsonl")
        assert c.returncode == 0 and c.stderr.startswith(f"heldout.py: main prefix {n} blocks, given"), c.stderr
        table = next(x for x in map(json.loads, (tmp_path / "rows.jsonl").read_text().splitlines()) if x["form"] == "table.all" and x["K"] == 0)
        got[n] = [x["pools"][0]["writes"] for x in (json.loads(r.stdout), table)]
    assert got[8][0] < got[0][0] and got[8][1] < got[0][1], got


def test_heldout_draws_a_step_after_a_fresh_prompt_that_the_fit_never_saw_one_follow(monkeypatch, session_fit):
    """A fit of few sessions may hold a fresh prompt and no step after one of its size: `check` and `replay` stopped in the middle
    with KeyError: 'subFb' (RC10). The step is an extension, as `agentx.py sessions` gives a class of no steps."""
    ho = _kit(monkeypatch, "heldout")
    D = json.loads(session_fit[1].read_text())
    for c in D["classes"]:
        c["main"]["steps"] = c["sub"]["steps"] = {"F": 0.5, "E": 0.5}
    D["glob"]["afterF"] = {w + f: {"E": 1.0} for w in ("main", "sub") for f in ("Fb", "Fs")}
    want = [ho.generate(D, s) for s in range(20)]                         # the four rows there
    for gone in ("mainFb", "mainFs", "subFb", "subFs"):
        del D["glob"]["afterF"][gone]
        assert [ho.generate(D, s) for s in range(20)] == want, gone


def test_heldout_draws_a_session_s_row_and_its_pace_together(monkeypatch, session_fit):
    """`heldout.generate` draws one of its class's session rows (brief item 74, 2026-12-09) and takes
    from it together the main agent's requests, whether it has sub-agents, its batches, their shared
    prefix (a row's 0, a single sub-agent's, drawn from the class's `sp`), and its pace: a reply is
    `fo` × the main agent's opening at its position (`prof_out`) × the table's, a gap `fg` × the
    opening of the request after it (`prof_gap`) × the table's, a sub-agent's `fg` × its tool's. A
    batch is synchronous by its size (`p_sync_size`)."""
    ho = _kit(monkeypatch, "heldout")
    f = json.loads(session_fit[1].read_text())
    n = len(f["glob"]["grid"])
    for c in f["classes"]:
        c.update(sess=[[5, 1, 1, 0, 2.0, 3.0]], sp={"values": [3.0]})
    f["glob"].update(out_main=[10.0] * n, out_sub=[4.0] * n, tool_band=[[2.0] * n, [2.0] * n], p_human_band=[0.0, 0.0], tool_sub=[1.0] * n,
                     prof_out=[0.5] + [1.0] * 7, prof_gap=[1.0, 0.1] + [1.0] * 6, batch=[1.0] * n, spawn=[0.5] * n,
                     p_sync_size=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for seed in range(5):
        fl, sp, pre = ho.generate(f, seed)
        m = [r for g, r in fl if g == -1]
        assert len(m) == 5 and len(sp) == 3
        assert [r["out"] for r in m] == [10, 20, 20, 20, 20]
        subs = [r for g, r in fl if g >= 0]
        assert subs and {r["out"] for r in subs} == {8}
        for a, b in zip(m, m[1:]):
            if a is m[2]:                                    # the synchronous batch after the third request holds main
                continue
            assert round(b["t"] - a["t"] - a["api_time"], 6) == (0.6 if a is m[0] else 6.0)
        s = [r for r in subs]
        for a, b in zip(s, s[1:]):
            if b["after"][0][0] == a["id"]:
                assert round(b["t"] - a["t"] - a["api_time"], 6) == 3.0


def test_heldout_generates_the_main_agent_s_gap_by_the_band_of_its_prompt(monkeypatch, session_fit):
    """`heldout.generate` draws the main agent's gap after a prompt from the tables of the prompt's
    band, a human's with its band's share (item 83 (e)); with no sub-agent to wait for, the gap is
    exactly the one drawn (the four sessions' fit draws main prompts of 512 to 1408 tokens, ~~128 to
    576~~ before their compaction at a threshold of 0 was retired, 2026-12-08; an edge at 800 splits them). A class's session rows are drawn uniformly: here one session in
    four of 3 main requests, the rest 9, none with sub-agents, at the tables' pace (`fo`, `fg` 1, no opening)."""
    ho = _kit(monkeypatch, "heldout")
    f = json.loads(session_fit[1].read_text())
    n = len(f["glob"]["grid"])
    for c in f["classes"]:
        c.update(sess=[[3, 0, 0, 0, 1.0, 1.0]] + [[9, 0, 0, 0, 1.0, 1.0]] * 3)
    f["glob"].update(band_edges=[800], p_human_band=[0.0, 1.0], tool_band=[[2.0] * n, [3.0] * n], think_band=[[50.0] * n, [70.0] * n],
                     prof_out=[1.0] * 8, prof_gap=[1.0] * 8)
    seen, nm = set(), collections.Counter()
    for seed in range(20):
        fl, sp, pre = ho.generate(f, seed)
        assert (fl, sp, pre) == ho.generate(f, seed)
        m = [r for g, r in fl if g == -1]
        for a, b in zip(m, m[1:]):
            gap = round(b["t"] - a["t"] - a["api_time"], 6)
            assert gap == (2.0 if a["in"] < 800 else 70.0), (a["in"], gap)
            seen.add(a["in"] < 800)
        nm[len(m)] += 1
    assert seen == {True, False}
    assert set(nm) == {3, 9} and 2 <= nm[3] <= 9                              # 20 sessions, a quarter of 3


def test_heldout_lmcache_s_tiers_load_all_or_nothing_and_store_what_g2_took(monkeypatch):
    """`heldout.Lmc`, LMCache 0.5.5's multi-process server as the KV abstract states it: G2's leading
    run, then the run past it that G2 or G3 holds, each chunk of it G2 lacks loaded from G3 when G2
    has the room for every one and none when it has not; a store puts the chunks past the hit G2
    lacks in G2 while it has room, and those G2 took in G3 when G3 lacks them; every second, at 0.8
    of its capacity, a cache drops a fifth of its keys (at least one), least recently touched first,
    a batch's tail first."""
    ho = _kit(monkeypatch, "heldout")
    lm = ho.Lmc(4, 100)
    assert lm.lookup([1, 2, 3, 4, 5, 6]) == (0, 0, 0)                     # (hit, loaded, wanted)
    assert lm.store([1, 2, 3, 4, 5, 6], 0, 0.0) == (4, 4)                 # (G2 took, G3 took): G2 full at 4
    lm.tick(1.0)                                                           # 4 >= 0.8 x 4: one key, the batch's tail
    assert list(lm.g2) == [1, 2, 3] and list(lm.g3) == [1, 2, 3, 4]
    assert lm.lookup([1, 2, 3, 4, 5, 6]) == (4, 1, 1)                     # 4 from G3, G2's one free place
    assert lm.store([1, 2, 3, 4, 5, 6], 4, 1.5) == (1, 1)                 # 5 taken, 6 no room
    lm.touch([9, 1], 2.0)                                                  # only what G2 holds is touched
    lm.tick(2.0)                                                           # 1 touched since: the oldest batch's tail goes, 3
    assert set(lm.g2) == {1, 2, 5} and 9 not in lm.g2
    tight = ho.Lmc(2, 100)
    tight.store([1, 2], 0, 0.0)
    tight.tick(1.0)
    tight.store([9], 0, 1.0)
    assert tight.lookup([1, 2]) == (1, 0, 1)                               # no room for the one it wants: none loaded
    assert ho.Lmc(4, 0).store([1, 2], 0, 0.0) == (2, 0)


def test_heldout_point_counts_a_load_point_s_tiers_in_the_judged_window(monkeypatch, session_fit, tmp_path):
    """`heldout.point`: the generator's sessions on one engine at a load point as the KV abstract
    states it (sessions arriving over [0, W + M], a slot and G1 before the lookup, one prefill at a
    time, the decode, LMCache's tiers), the counts of the requests whose demand-clock start is in
    [W, W + M). The demand never follows the tiers: the judged requests are the same whatever their
    sizes. A G2 that never fills loads nothing from G3; a G3 of nothing stores nothing; with a G1 of 40
    blocks, what G1 lost is recomputed, the more the less LMCache holds."""
    ho = _kit(monkeypatch, "heldout")
    fit = json.loads(session_fit[1].read_text())
    base = dict(sessions_copy=4, life_s=300, warmup_s=300, measured_s=600, slots=4, prefill_a_ns=1_000_000,
                prefill_b_ns=1000, prefill_c_fs=0, decode_ns=1_000_000, g1_bytes=40 * 64 * 4, g1_token_bytes=4,
                g1_window_bytes=0, chunk_bytes=1, g2_bytes=1 << 20, g3_bytes=1 << 20)
    rows = {}
    for name, kw in (("big", {}), ("small", dict(g2_bytes=1)), ("none", dict(g2_bytes=1, g3_bytes=0))):
        rows[name] = ho.point(fit, 1, **{**base, **kw})
        assert rows[name] == ho.point(fit, 1, **{**base, **kw})
    big, small, none = rows["big"], rows["small"], rows["none"]
    assert big["requests"] > 0 and big["requests"] == small["requests"] == none["requests"]
    assert big["sessions"] == round(4 * 900 / 300) and big["window"] == [300, 900]
    assert big["g3_loads"] == 0 and big["g3_stores"] > 0 and big["g2_no_room"] == 0
    assert none["g3_stores"] == none["g3_loads"] == 0
    assert 0 < big["recompute_tokens"] < small["recompute_tokens"] < none["recompute_tokens"]
    assert small["g3_loads"] > 0 and small["g2_no_room"] > 0
    assert ho.point(fit, 2, **base) != big
    pf = tmp_path / "case.params.json"
    pf.write_text(json.dumps({"params_version": 2, "abstract": "x", "params": {k: {"default": v} for k, v in base.items()}}))
    r = _heldout("point", "--fit", session_fit[1], "--params", pf, "--seed", 1)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {**big, "seed": 1}
    r = _heldout("point", "--fit", session_fit[1], "--seed", 1)
    assert r.returncode == 2 and "--params" in r.stderr


def test_heldout_point_walks_a_history_before_time_zero(monkeypatch, session_fit):
    """`heldout.point` with H (brief item 97 (b), 2026-12-27): as the KV abstract, ARR = sessions_copy × (H + W + M)
    ÷ life_s sessions arrive over [-H, W + M], every request of the history walked in full (the reference the
    steady-state start is judged against, not that start's cache-only stretch), and the window and each judged
    request's time on the demand clock, [W, W + M). So a history H before a warm-up W is a warm-up H + W with no
    history, its clock H later: the same counts, the window and the times moved by H."""
    ho = _kit(monkeypatch, "heldout")
    fit = json.loads(session_fit[1].read_text())
    base = dict(sessions_copy=4, life_s=300, warmup_s=300, measured_s=600, slots=4, prefill_a_ns=1_000_000,
                prefill_b_ns=1000, prefill_c_fs=0, decode_ns=1_000_000, g1_bytes=40 * 64 * 4, g1_token_bytes=4,
                g1_window_bytes=0, chunk_bytes=1, g2_bytes=8, g3_bytes=1 << 20)
    cold = ho.point(fit, 1, detail=True, **base)
    warm = ho.point(fit, 1, detail=True, **dict(base, history_s=1800))       # the same rate, over a span three times as long
    assert warm["window"] == cold["window"] == [300, 900]
    assert warm["sessions"] == 3 * cold["sessions"] == 36 and warm["requests"] > 0
    assert all(300 <= x[5] < 900 for x in warm["per"]) and len(warm["per"]) == warm["requests"]
    long = ho.point(fit, 1, detail=True, **dict(base, warmup_s=2100))
    assert long["window"] == [2100, 2700] and long["sessions"] == warm["sessions"]
    assert {**long, "window": None, "per": None} == {**warm, "window": None, "per": None}
    assert [x[:5] + [x[5] - 1800] for x in long["per"]] == warm["per"]
    assert warm != cold


def test_heldout_lanes_reads_a_corpus_session_as_the_abstract_s_lanes(monkeypatch):
    """`heldout.lanes` (brief item 74, step 3): a corpus session in the abstract's terms. The corpus
    records each request's agent but not what it waited for, so the waits are inferred as the fit
    infers batches: a request waits on its agent's previous one (the gap its delay); a sub-agent's
    first on the main agent's request last started before it; the main agent's first request after a
    synchronous batch (no main request inside it) also on each member's last. `kept` is the longest
    prefix its own agent sent before, a sub-agent's first from the main agent's prompts but its first
    or the sub-agents' shared prefix, the main agent's first its shared prefix."""
    ho = _kit(monkeypatch, "heldout")
    fl = []
    ho.agentx.flatten([dict(r, api_time=0.5) if "type" not in r else r for r in CORPUS[0]], fl)
    clamped = ho.lanes(fl, [], [1, 2])
    q = [r for _, r in fl]
    assert [r["id"] for r in q] == list(range(5)) and [g for g, _ in fl] == [-1, -1, 0, 0, -1]
    assert [r["kept"] for r in q] == [2, 4, 2, 4, 4]
    assert q[0]["after"] == []
    assert q[1]["after"] == [(0, 0.5)]                   # main: its previous request's end (0.5) to 1
    assert q[2]["after"] == [(1, 0.5)]                   # the sub-agent's first: main's request at 1, ended 1.5
    assert q[3]["after"] == [(2, 1.0)]                   # the sub-agent's own previous (ended 2, api 0)
    assert sorted(q[4]["after"]) == [(1, 2.5), (3, 1.0)] # main after the synchronous batch: its own, the member's last
    assert clamped == 0
    fl2 = [(-1, dict(t=0.0, api_time=5.0, hash_ids=[1], **{"in": 64})), (-1, dict(t=1.0, api_time=1.0, hash_ids=[1, 2], **{"in": 128}))]
    assert ho.lanes(fl2, [], []) == 1 and fl2[1][1]["after"] == [(0, 0.0)]   # an overlap clamped at 0, and counted
    # a short first main prompt (a side call) shares nothing; the second starts with the shared prefix,
    # stored before by other sessions, so it is kept (2026-12-07: counted against its own prompts alone,
    # it was new)
    fl3 = [(-1, dict(t=0.0, hash_ids=[9], **{"in": 64})), (-1, dict(t=1.0, hash_ids=[1, 2, 3], **{"in": 192})),
           (-1, dict(t=2.0, hash_ids=[1, 2, 7], **{"in": 192}))]
    ho.lanes(fl3, [], [1, 2])
    assert [r["kept"] for _, r in fl3] == [0, 2, 2]


def test_heldout_point_replays_the_corpus_s_sessions_at_a_load_point(monkeypatch, session_fit, tmp_path):
    """`heldout.point` over the corpus's own sessions (brief item 74, step 3): drawn with replacement,
    read by `lanes`, on the engine the generator's are; with `detail`, each judged request's session,
    G3 loads, prompt and new chunks, G3 stores, and lookup time, which sum to the counts."""
    ho = _kit(monkeypatch, "heldout")
    base = dict(sessions_copy=4, life_s=300, warmup_s=300, measured_s=600, slots=4, prefill_a_ns=1_000_000,
                prefill_b_ns=1000, prefill_c_fs=0, decode_ns=1_000_000, g1_bytes=40 * 64 * 4, g1_token_bytes=4,
                g1_window_bytes=0, chunk_bytes=1, g2_bytes=8, g3_bytes=1 << 20)
    c = ho.Corpus(str(_common_trace(session_fit[0])), 0)
    fit = json.loads(session_fit[1].read_text())
    for row in (ho.point(None, 1, corpus=c, detail=True, **base), ho.point(fit, 1, detail=True, **base)):
        assert row["requests"] > 0 and len(row["per"]) == row["requests"]
        assert sum(x[1] for x in row["per"]) == row["g3_loads"] and sum(x[4] for x in row["per"]) == row["g3_stores"]
        assert sum(x[2] for x in row["per"]) == row["prompt_chunks"] and sum(x[3] for x in row["per"]) == row["new_chunks"]
        assert all(300 <= x[5] for x in row["per"])
    assert ho.point(None, 1, corpus=c, **base) == {k: v for k, v in ho.point(None, 1, corpus=c, detail=True, **base).items()
                                                  if k not in ("per", "prompt_chunks", "new_chunks")}
    pf = tmp_path / "case.params.json"
    pf.write_text(json.dumps({"params_version": 2, "abstract": "x", "params": {k: {"default": v} for k, v in base.items()}}))
    r = _heldout("point", "--trace", _common_trace(session_fit[0]), "--main-prefix", 0, "--params", pf, "--seed", 1, "--detail")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["form"] == "point.corpus"
    r = _heldout("point", "--trace", _common_trace(session_fit[0]), "--fit", session_fit[1], "--params", pf, "--seed", 1)
    assert r.returncode == 2 and "not allowed with" in r.stderr


def test_heldout_statistics_measure_distances_memory_and_tails(monkeypatch):
    """The tolerance file's statistics (brief item 74, folded in 2026-12-05), in plain Python: the
    Wasserstein distance and the two-sample KS statistic and its p-value; the Hurst exponent by
    aggregated variance and by Haar wavelets (about 0.5 for independent counts, near 1 for a
    persistent series); the tail index of a power law by Clauset, Shalizi, and Newman's method,
    against the lognormal by Vuong's test; a bootstrap interval of a ratio over sessions."""
    ho = _kit(monkeypatch, "heldout")
    assert ho.w1([0, 1, 2], [1, 2, 3]) == pytest.approx(1.0) and ho.w1([5, 5], [5, 5]) == 0
    assert ho.ks([1, 2, 3], [1, 2, 3])[0] == 0 and ho.ks([1, 2, 3], [7, 8, 9])[0] == 1
    rng = random.Random(1)
    a, b = [rng.gauss(0, 1) for _ in range(2000)], [rng.gauss(0, 1) for _ in range(2000)]
    assert ho.ks(a, b)[1] > 0.01 and ho.ks(a, [x + 0.5 for x in b])[1] < 1e-6
    iid = [[rng.expovariate(1.0) for _ in range(2048)] for _ in range(4)]
    for est in (ho.hurst_av, ho.hurst_wavelet):
        assert abs(est(iid) - 0.5) < 0.1
    walk = []
    for row in iid:
        x, w = 0.0, []
        for v in row:
            x = 0.99 * x + v - 1.0
            w.append(x)
        walk.append(w)
    assert ho.hurst_av(walk) > 0.8 and ho.hurst_wavelet(walk) > 0.8
    pareto = [rng.paretovariate(1.5) for _ in range(3000)]
    t = ho.tail_index(pareto)
    assert abs(t["alpha"] - 2.5) < 0.15 and t["xmin"] < 2 and t["n_tail"] > 1000 and t["lognormal_r"] > -5
    logn = [rng.lognormvariate(0, 1) for _ in range(3000)]
    assert ho.tail_index(logn)["n_tail"] < 3000
    lo, hi = ho.boot_ratio([(1, 10), (2, 10), (3, 10)] * 20, 200, random.Random(2))
    assert lo < 0.2 < hi


def _point_rows(form, loads, stores, seeds=8, n=40):
    """Rows as `point --detail` writes them: n sessions a seed, a request each, at t 300 + its index."""
    rows = []
    for s in range(1, seeds + 1):
        rng = random.Random("%s%d" % (form, s))
        per = [[i, loads + rng.randint(-1, 1), 10, 5, stores + rng.randint(-1, 1), 300 + i] for i in range(n)]
        rows.append(dict(form=form, seed=s, window=[300, 900], requests=n, recompute_tokens=0, g2_no_room=0,
                         g3_loads=sum(x[1] for x in per), g3_stores=sum(x[4] for x in per),
                         prompt_chunks=10 * n, new_chunks=5 * n, per=per))
    return rows


def test_heldout_judge_bootstraps_the_number_it_judges(monkeypatch):
    """A count that names no demand is judged by its mean a seed, and its interval was of the mean a session (RC5): two
    sides equal a seed, one's sessions twice as many and half the size, read +0 % with an interval of -50 % to -50 %."""
    ho = _kit(monkeypatch, "heldout")
    side = lambda sessions, loads: [dict(form="x", seed=s, window=[300, 900], g3_loads=sessions * loads, prompt_chunks=10 * sessions,
                                         per=[[i, loads, 10, 5, 1, 300 + i] for i in range(sessions)]) for s in range(1, 9)]
    tol = {"aeiou_point_tolerances": 1, "case": "x", "claim": "c", "limit": "l", "seeds": 8,
           "links": [{"name": "a on b", "a": "a", "b": "b", "counts": {"g3_loads": {"band": {"sd": 2}}}}]}
    c = ho.judge(tol, dict(a=side(40, 10), b=side(20, 20)), boots=50)["links"][0]["counts"]["g3_loads"]
    assert c["rel"] == 0 and c["boot"] == pytest.approx([0, 0])
    tol["links"][0]["counts"]["g3_loads"]["per"] = "prompt_chunks"           # by a demand: the ratio of the sums, as before
    c = ho.judge(tol, dict(a=side(40, 10), b=side(20, 20)), boots=50)["links"][0]["counts"]["g3_loads"]
    assert c["rel"] == -0.5 and c["boot"] == pytest.approx([-0.5, -0.5])


def test_heldout_judge_of_a_reference_that_loads_nothing(monkeypatch, tmp_path):
    """A reference with no load from G3 divided by zero (RC8): only a side that has none either is ok, whatever the band,
    and the verdict says so in words; where some of the reference's draws have none there is no interval."""
    ho = _kit(monkeypatch, "heldout")
    rows = lambda per_seed: [dict(form="x", seed=s, window=[300, 900], g3_loads=sum(v), prompt_chunks=10 * len(v), new_chunks=5 * len(v),
                                  g3_stores=len(v), per=[[i, x, 10, 5, 1, 300 + i] for i, x in enumerate(v)]) for s, v in enumerate(per_seed, 1)]
    none, one = rows([[0] * 5] * 8), rows([[0] * 5] * 7 + [[0] * 4 + [1]])
    for band in ({"sd": 2}, {"pct": 7}):
        for per in ({}, {"per": "prompt_chunks"}):
            tol = {"aeiou_point_tolerances": 1, "case": "x", "claim": "c", "limit": "l", "seeds": 8,
                   "links": [{"name": "a on b", "a": "a", "b": "b", "counts": {"g3_loads": dict(per, band=band)},
                              "per_request": {"loads": {"w1_rel": 0.1, "ks_d": 0.5}}}]}
            v = ho.judge(tol, dict(a=none, b=none), boots=20)
            lk, text = v["links"][0], ho.report(v)
            assert v["ok"] and lk["counts"]["g3_loads"]["boot"] is None and lk["per_request"]["loads"]["w1_rel"] == 0
            assert text.count("b loads nothing from G3, and a loads nothing: ok") == 2 and "nan" not in text
            v = ho.judge(tol, dict(a=one, b=none), boots=20)
            lk, text = v["links"][0], ho.report(v)
            assert not v["ok"] and not lk["counts"]["g3_loads"]["ok"] and not lk["per_request"]["loads"]["ok"]
            assert text.count("b loads nothing from G3, and a does: OUTSIDE") == 2 and "nan" not in text
            c = ho.judge(tol, dict(a=one, b=one), boots=20)["links"][0]["counts"]["g3_loads"]      # a reference that seldom loads
            assert c["ok"] and c["boot"] is None and "a draw of the reference has none" in c["note"]
    f = {}
    for n, rs in (("a", none), ("b", none), ("t", None)):
        f[n] = tmp_path / n
        f[n].write_text(json.dumps(tol) if rs is None else "".join(json.dumps(r) + "\n" for r in rs))
    r = _heldout("judge", f["t"], "--side", "a=%s" % f["a"], "--side", "b=%s" % f["b"], "--boots", 20, "-o", tmp_path / "v")
    assert r.returncode == 0 and "loads nothing from G3" in r.stdout, r.stderr
    f["a"].write_text("".join(json.dumps(r) + "\n" for r in one))
    r = _heldout("judge", f["t"], "--side", "a=%s" % f["a"], "--side", "b=%s" % f["b"], "--boots", 20, "-o", tmp_path / "v")
    assert r.returncode == 1 and "a on b (a against b): OUTSIDE" in r.stdout, r.stderr


def test_heldout_judge_holds_each_link_to_its_bands(monkeypatch, tmp_path):
    """`heldout.judge` (brief item 74, step 3): the tolerance file's links, each side's rows at its
    seeds; a count judged by its mean per seed, by the demand it names, against two standard
    deviations of the reference's or a percentage; each request's loads by the Wasserstein distance
    relative to the reference's mean and the KS statistic; the rest reported. A run's rows come from
    `abstract-row`, the dry run's counts and its instances."""
    ho = _kit(monkeypatch, "heldout")
    tol = {"aeiou_point_tolerances": 1, "case": "x", "claim": "c", "limit": "l", "seeds": 8,
           "links": [{"name": "a on b", "a": "abstract", "b": "generator",
                      "counts": {"g3_loads": {"per": "prompt_chunks", "band": {"sd": 2}},
                                 "g3_stores": {"per": "new_chunks", "band": {"pct": 7}}},
                      "per_request": {"loads": {"w1_rel": 0.1, "ks_d": 0.2}}}]}
    good = {"abstract": _point_rows("a", 10, 4), "generator": _point_rows("g", 10, 4)}
    v = ho.judge(tol, good, boots=50)
    assert v["ok"] and v["links"][0]["counts"]["g3_stores"]["ok"] and v["links"][0]["per_request"]["loads"]["ok"]
    assert set(v["hurst"]) == {"abstract", "generator"}
    bad = dict(good, abstract=_point_rows("a", 10, 5))
    v = ho.judge(tol, bad, boots=50)
    assert not v["ok"] and not v["links"][0]["counts"]["g3_stores"]["ok"] and v["links"][0]["counts"]["g3_loads"]["ok"]
    with pytest.raises(ValueError, match="seeds"):
        ho.judge(tol, dict(good, generator=good["generator"][:3]))
    # seeds are counted, not rows (RC5); sides that hold the same sessions a seed must hold the same seeds
    with pytest.raises(ValueError, match="side abstract holds seed 3 more than once"):
        ho.judge(tol, dict(good, abstract=[good["abstract"][2]] * 8))
    form = lambda rows, f, first=0: [dict(r, form=f, seed=r["seed"] + first) for r in rows]
    same = {"abstract": form(good["abstract"], "abstract"), "generator": form(good["generator"], "point.match")}
    assert ho.judge(tol, same, boots=50)["ok"]
    with pytest.raises(ValueError, match="a on b: .* seeds"):
        ho.judge(tol, dict(same, generator=form(good["generator"], "point.match", 1)))
    assert ho.judge(tol, dict(same, generator=form(good["generator"], "point", 1)), boots=50)["ok"]      # sessions of their own, any seeds
    with pytest.raises(ValueError, match="a on b: .* window"):
        ho.judge(tol, dict(good, generator=[dict(r, window=[300, 1500]) for r in good["generator"]]))
    # a dry run's rows: its counts in the judged window and its instances
    dry = tmp_path / "dry.out"
    dry.write_text("".join("count %s: 99 from time zero, %d in the judged window, as planned\n" % kv
                           for kv in (("g2_no_room", 0), ("g3_loads", 7), ("g3_stores", 3), ("recompute_tokens", 64), ("requests", 2))))
    inst = tmp_path / "inst.jsonl"
    vals = lambda p, ln, kp, l3: {**{x + y: None for x in ("m_", "ys_", "ns_", "ys_n_") for y in ("len", "kept", "l3")},
                                  p + "len": ln, p + "kept": kp, p + "l3": l3}
    inst.write_text("".join(json.dumps(d) + "\n" for d in (
        {"measure": "admit", "indices": {"sess": 0}, "start_ns": 0, "values": vals("m_", 8, 4, 0)},
        {"measure": "ttft", "indices": {"sess": 0}, "start_ns": 400 * 10**9, "values": vals("m_", 8, 4, 5)},
        {"measure": "ttft", "indices": {"sess": 3, "b": 0}, "start_ns": 500 * 10**9, "values": {
            **vals("ys_n_", 12, 0, 2), "m_len": 99, "m_kept": 9, "m_l3": 9, "ys_len": 88, "ys_kept": 8, "ys_l3": 8}})))    # a helper's lane, in its agents' scopes
    row = ho.abstract_row(str(dry), str(inst), seed=1, per=4, window=[300, 900])
    assert row["requests"] == 2 and row["g3_loads"] == 7 and row["g3_stores"] == 3 and row["prompt_chunks"] == 5
    assert row["per"] == [[0, 5, 2, 1.0, None, 400.0], [3, 2, 3, 3.0, None, 500.0]]
    tf, rows = tmp_path / "t.json", {}
    tf.write_text(json.dumps(tol))
    for side, rs in good.items():
        rows[side] = tmp_path / (side + ".jsonl")
        rows[side].write_text("".join(json.dumps(r) + "\n" for r in rs))
    r = _heldout("judge", tf, "--side", "abstract=%s" % rows["abstract"], "--side", "generator=%s" % rows["generator"], "--boots", 20)
    assert r.returncode == 0, r.stderr
    assert "a on b" in r.stdout and "ok" in r.stdout
    rows["abstract"].write_text((json.dumps(good["abstract"][0]) + "\n") * 8)          # refused in a line, not as a verdict (1)
    r = _heldout("judge", tf, "--side", "abstract=%s" % rows["abstract"], "--side", "generator=%s" % rows["generator"], "--boots", 20)
    assert r.returncode == 2 and "seed 1 more than once" in r.stderr and "Traceback" not in r.stderr, r.stderr
    r = _heldout("abstract-row", "--dry", dry, "--instances", inst, "--seed", 1, "--window", "300,900")
    assert r.returncode == 0 and json.loads(r.stdout)["g3_loads"] == 7


def test_agentx_life_is_the_mean_session_length_within_the_horizon(tmp_path, corpus):
    """`agentx.py life`: E[min(L, H + W)], a main agent's session from its first request to its last's
    end, the gaps as measured and P3's compute in place of `api_time` (stage 4, point (6))."""
    params = tmp_path / "acc.params.json"
    params.write_text(json.dumps({"params_version": 2, "abstract": "x", "params": {
        "prefill_a_ns": {"default": 1_000_000_000}, "prefill_b_ns": {"default": 0}, "prefill_c_fs": {"default": 0}, "decode_ns": {"default": 0}}}))
    r = _agentx("life", corpus, "--params", params, "--horizon", 4)
    assert r.returncode == 0, r.stderr
    # session 0's main agent: 3 requests (1 s each), gaps 1 - 0, 4 - 1 (think 0.5 each, no api_time): 3 + 4 = 7 s;
    # session 1's: 4 requests, gaps 1 + 1 + 1: 4 + 3 = 7 s; min(7, 4) = 4 for both
    assert "sessions 2: mean L 7 s; E[min(L, 4 s)] = life_s 4" in r.stdout, r.stdout
    assert "life needs --params" in _agentx("life", corpus).stderr


def test_gaps_classifier_learns_the_boundary_of_a_labelled_corpus(tmp_path, monkeypatch):
    """`gaps.py`: naive Bayes on a gap's half-decade bin, trained on a corpus whose requests say what
    their input holds (`cc-traces-0`'s `input_types`), the main agent its sessions' first chain; its
    held-out accuracy recorded with its table."""
    gp = _kit(monkeypatch, "gaps")
    assert gp.bin_of(0) is None and gp.bin_of(1) == 0 and gp.bin_of(3.2) == 1 and gp.bin_of(0.5) == -1
    sessions = []
    for si in range(8):                 # tools answer in 2 s, a human in 200 s; a side model's request is not the main agent's
        t, reqs = 0.0, []
        for i in range(12):
            human = i % 4 == 0
            reqs.append({"t": t, "in": 1000 + 100 * i, "out": 10, "api_time": 1.0, "model": "m",
                         "input_types": ["text"] if human else ["tool_result"]})
            t += 1.0 + (200.0 if (i + 1) % 4 == 0 else 2.0)
        reqs.append({"t": 5.0, "in": 50, "out": 1, "api_time": 0.5, "model": "side", "input_types": ["text"]})
        sessions.append({"id": "s%d" % si, "requests": reqs})
    corpus = tmp_path / "cc0.jsonl"
    corpus.write_text("".join(json.dumps(s) + "\n" for s in sessions))
    out = tmp_path / "gaps.json"
    gp.main(["train", str(corpus), "-o", str(out)])
    t = json.loads(out.read_text())
    assert t["bins"] == {"0": "tool", "4": "human"} and t["gaps"] == 88 and t["human"] == 16
    assert t["evaluated"] == {"tested": 44, "accuracy": 1.0, "human_found": 1.0, "human_right": 1.0}
    assert [gp.classify(t, g) for g in (0, 0.01, 2.0, 50.0, 200.0, 1e6)] == ["tool", "tool", "tool", "human", "human", "human"]
    # a sub-agent's request in the same list joins no main chain when it ran beside it
    assert len(gp.main_chain([{"t": 0, "in": 10, "api_time": 5}, {"t": 1, "in": 5, "api_time": 1}, {"t": 6, "in": 11, "api_time": 1}])) == 2


def test_agentx_reference_is_the_corpus_chunk_accounting(tmp_path, corpus):
    out = tmp_path / "ref.json"
    r = _agentx("reference", corpus, "--chunk-tokens", 128, "--context", 4096, "--bins", 2, "-o", out)
    assert r.returncode == 0, r.stderr
    ref = json.loads(out.read_text())
    assert (ref["corpus"], ref["traces"], ref["requests"], ref["chains"], ref["first"]) == ("traces.jsonl", 2, 8, 5, 5)
    assert ref["chunks_stored"] == {"total": 6, "mean": 0.75, "shares": [0, 1]}
    assert ref["chunks_hit"] == {"total": 7, "mean": 0.88, "shares": [0, 2]}
    assert ref["out_tokens"] == {"total": 63, "mean": 7.9}
    assert ref["subagent_shared_prefix_tokens"] == {"median": 128, "n": 1}
    assert "requests 8, chains 5, chunks stored 6 (0.75 per request), hit 7" in r.stdout


def test_agentx_records_the_sessions_it_read_when_asked_for_more(tmp_path, corpus):
    """`--traces 100` of a corpus of two was recorded as 100 sessions, and `sys_prompts` was 100 (RC5)."""
    out = tmp_path / "o.json"
    small = ("--traces", 100, "--chunk-tokens", 128, "--context", 4096, "--bins", 2, "-o", out)
    assert _agentx("reference", corpus, *small).returncode == 0
    assert json.loads(out.read_text())["traces"] == 2
    assert _agentx("fit", corpus, "--main-prefix", 4, *small).returncode == 0
    f = json.loads(out.read_text())
    assert values_of(f)["sys_prompts"] == values_of(f)["sub_prompts"] == 2 and "(2 sessions)" in f["doc"]
    assert _agentx("reference", corpus, "--traces", 1, "--chunk-tokens", 128, "-o", out).returncode == 0
    assert json.loads(out.read_text())["traces"] == 1


def _small_corpus(tmp_path, *sessions):
    """A corpus of sessions given as their requests' (seconds, blocks): each a main agent's one prompt that grows."""
    p = tmp_path / "small.jsonl"
    p.write_text("".join(json.dumps({"block_size": 64, "hash_id_scope": "local", "requests": [
        {"t": t, "in": 64 * n, "out": 5, "api_time": 0.5, "think_time": 1.0, "model": "m", "type": "n", "hash_ids": list(range(n))} for t, n in s]}) + "\n"
        for s in sessions))
    return p


def test_agentx_fits_a_small_corpus_and_says_what_one_too_small_lacks(tmp_path):
    """A corpus no chain of which is cut, one of fewer sessions than classes, or whose last session holds the last class's
    share alone: each divided by zero (RC5). What cannot be fitted is said in a line."""
    out = tmp_path / "o.json"
    grows = ((0, 10), (5, 20), (10, 30), (20, 40))
    corpus = _small_corpus(tmp_path, grows, grows, (), grows)
    r = _agentx("fit", corpus, "--main-prefix", 0, "-o", out)
    assert r.returncode == 0, r.stderr
    assert values_of(json.loads(out.read_text()))["trim"] == {"const": 0}
    r = _agentx("sessions", corpus, "--main-prefix", 0, "-o", out)                    # eight classes asked, three sessions with a request
    assert r.returncode == 0 and "sessions 3 in 3 classes" in r.stdout, r.stdout + r.stderr
    assert [c["weight"] for c in json.loads(out.read_text())["classes"]] == [1, 1, 1]
    r = _agentx("sessions", _small_corpus(tmp_path, grows, grows, [(i, 50 + i) for i in range(40)]), "--main-prefix", 0, "--classes", 3, "-o", out)
    assert r.returncode == 0 and [c["weight"] for c in json.loads(out.read_text())["classes"]] == [3], r.stderr
    out.unlink()
    for what, sessions, said in (("fit", [((0, 10),)], "no request goes on from another of its chain"), ("fit", [()], "no request"),
                                 ("reference", [()], "no request"), ("sessions", [()], "no request"),
                                 ("sessions", [((0, 10),)], "no request of a main agent extends a prompt")):
        r = _agentx(what, _small_corpus(tmp_path, *sessions), "--main-prefix", 0, "-o", out)
        assert r.returncode == 1 and r.stderr.startswith("agentx.py: ") and said in r.stderr and not out.exists(), (what, sessions, r.stderr)


def test_gaps_says_what_a_corpus_too_small_to_train_on_lacks(tmp_path, monkeypatch, capsys):
    """One session left the held-out half's training empty, and gaps of one label had no logarithm (RC5: tracebacks)."""
    gp = _kit(monkeypatch, "gaps")
    req = lambda t, n, kind: {"t": t, "in": n, "out": 1, "api_time": 1.0, "model": "m", "input_types": [kind]}
    both = [req(0, 10, "text"), req(3, 20, "tool_result"), req(300, 30, "text")]
    corpus = tmp_path / "c.jsonl"
    for sessions in ([both], [both[:2]] * 4, [both[:1]] * 4, [both, both[:2]]):
        corpus.write_text("".join(json.dumps({"id": i, "requests": s}) + "\n" for i, s in enumerate(sessions)))
        with pytest.raises(SystemExit, match="gaps.py: .* a human's and a tool's"):
            gp.main(["train", str(corpus), "-o", str(tmp_path / "g.json")])
        assert not (tmp_path / "g.json").exists()


def test_agentx_needs_its_outputs():
    for args in (("fit", "x"), ("reference", "x"), ("log", "x"), ("sessions", "x"), ("holds", "x")):
        r = _agentx(*args)
        assert r.returncode == 2 and "fit, reference, log, and sessions need -o; holds needs --replay" in r.stderr, args


# The replay of CORPUS as replay_agentx.py would send it (fi 2 of session 1 over the context): per
# request (session, index, prompt tokens = 64 x blocks, completion, the engine's lookups (seconds,
# tokens held), when it admitted it). Seconds in the replay's log are 1/640 s per prompt token and
# 0.01 s per reply token. Two prompts of 320 and two of 384 tokens: matched in first-lookup order.
REPLAY = [(0, 0, 320, 10, [(0.0, 0)], 0.1), (1, 0, 192, 7, [(0.5, 0)], 0.6), (0, 1, 448, 20, [(1.0, 320)], 1.2),
          (1, 1, 64, 3, [(1.5, 0)], 1.6), (0, 2, 320, 5, [(2.0, 256), (2.05, 128)], 2.1),   # waited: held fell to 128
          (1, 3, 256, 4, [(2.5, 128)], 2.6), (0, 3, 384, 6, [(3.0, 256)], 3.1), (0, 4, 384, 8, [(4.0, 128)], 4.1)]


def _stamp(t):
    return "[2026-10-08 13:40:%02d,%03d]" % (int(t), round(t * 1000) % 1000)


def _replay_logs(d):
    """The replay's log and the server's (vLLM's conditions, LMCache's lookups and stores, noise)."""
    replay = ["sessions 2 context 4096 (server 4096) vocab 151643 prefixes (main, sub) 256,128 0,0"]
    events = []
    for n, (s, i, p, c, looks, admit) in enumerate(REPLAY):
        replay.append("req %d session %d index %d prompt %d cached None completion %d %.2fs" % (n, s, i, p, c, p / 640 + c * 0.01))
        for t, h in looks:
            events.append((t, "(EngineCore pid=7) %s LMCache INFO: Reqid: cmpl-%d-%d, Total tokens %d, Inference Engine computed "
                              "tokens: %d, LMCache hit tokens: 0, need to load: 0" % (_stamp(t), s, i, p, h)))
        events.append((admit, "(EngineCore pid=7) %s LMCache INFO: [req_id=cmpl-%d-%d] %s %d out of total %d tokens." % (
            _stamp(admit), s, i, "Retrieved" if looks[-1][1] else "Stored", p, p)))
    events.append((1.3, "(EngineCore pid=7) %s LMCache INFO: \x1b[33mReqid: cmpl-0-1, Total tokens 448, Inference Engine computed "
                        "tokens: 0\x1b[0m" % _stamp(1.3)))                               # after its admission: not a hold
    events.append((1.4, "(EngineCore pid=7) INFO 10-08 13:40:01 [metrics.py:1] Avg prompt throughput: 1.0 tokens/s"))
    head = ["(APIServer pid=6) INFO 10-08 13:39:00 [api_utils.py:286] non-default args: {'model': 'Qwen/Qwen2.5-0.5B-Instruct', "
            "'max_model_len': 4096, 'kv_cache_memory_bytes': 1048576}",
            "(EngineCore pid=7) INFO 10-08 13:39:30 [kv_cache_utils.py:1] GPU KV cache size: 1,024 tokens, Maximum concurrency 1.00x",
            "(EngineCore pid=7) [2026-10-08 13:39:31,000] LMCache INFO: Creating LMCacheEngine with config: {'chunk_size': 256, "
            "'local_cpu': False, 'max_local_cpu_size': 2.0}"]
    (d / "replay.log").write_text("\n".join(replay) + "\n")
    (d / "serve.log").write_text("\n".join(head + [l for _, l in sorted(events, key=lambda e: e[0])]) + "\n")
    return d / "replay.log", d / "serve.log"


def test_agentx_replayed_takes_each_request_s_last_lookup_before_its_admission(monkeypatch, tmp_path):
    ax = _kit(monkeypatch, "agentx")
    log, serve = _replay_logs(tmp_path)
    sessions, sent = ax.replayed(log, serve)
    assert sessions == 2
    assert sent == {(s, i): (p, looks[-1][1]) for s, i, p, _, looks, _ in REPLAY}
    c_in, c_out = ax.service(log)
    assert (round(c_in, 7), round(c_out, 7)) == (round(1 / 640, 7), 0.01)
    times = ax.engine_times(log, serve)
    assert times[(0, 2)][1] - times[(0, 2)][0] == pytest.approx(0.1) and times[(1, 3)][0] - times[(0, 0)][0] == pytest.approx(2.5)
    other = tmp_path / "other.log"
    other.write_text(log.read_text().replace("prompt 64 ", "prompt 65 "))
    with pytest.raises(AssertionError, match="no request of 65 prompt tokens"):
        ax.replayed(other, serve)
    other.write_text("\n".join(log.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(AssertionError, match="requests the replay's does not"):
        ax.replayed(other, serve)


def test_agentx_fit_of_a_replay_takes_keep_from_the_engine_and_records_its_conditions(tmp_path, corpus):
    """`agentx.py fit --replay`: the rows are the requests the replay sent, keep is what the engine
    held of each continuing request's kept prefix past its prefix's whole chunks (a prefix held
    whole a lower bound), and the file's provenance is the engine the holds stand for (§3.64).
    `agentx.py log` keeps what the fit reads: the fit of the trimmed log is the same file."""
    log, serve = _replay_logs(tmp_path)
    trimmed = tmp_path / "lmcache.log"
    r = _agentx("log", serve, "-o", trimmed)
    assert r.returncode == 0, r.stderr
    kept = trimmed.read_text().splitlines()
    assert len(kept) == 3 + 2 * len(REPLAY) + 1 and "\x1b" not in trimmed.read_text()       # conditions; first, last lookup, admission
    assert not any("throughput" in l or "Total tokens 448, Inference Engine computed tokens: 0" in l for l in kept)
    outs = []
    for server in (serve, trimmed):
        out = tmp_path / f"fit.{server.name}.json"
        r = _agentx("fit", corpus, "--main-prefix", 4, "--replay", log, server, "--chunk-tokens", 128, "--context", 4096, "--bins", 2,
                    "--condition", "gpu=\"test\"", "-o", out)
        assert r.returncode == 0, r.stderr
        outs.append(json.loads(out.read_text()))
    assert outs[0] == outs[1]
    f = outs[0]
    p = values_of(f)
    assert (p["concurrency"], p["requests"], p["sys_prompts"], p["sub_prompts"], p["think"]) == (2, 4, 1, 1, {"const": 0})
    # continuing: (64 held past 256, held whole), (256 - 128, not whole), (128 held of 256 kept, under the 256 prefix: 0)
    # continuing: (64 held past 256, held whole), (256 - 128, not whole), (128 held of 256 kept, under the 256 prefix: 0)
    assert p["keep"]["empirical"]["values"] == [43, 128]
    assert p["sys_held"]["empirical"]["values"] == [64, 192] and p["sub_held"]["empirical"]["values"] == [128]   # [0, 256, 128, 128], [128]
    assert f["doc"].endswith("the requests replay_agentx.py sent (2 sessions as 2 slots, 4 requests each, back to back), and keep "
                             "from the server's log: of 3 continuing requests the engine held the whole kept prefix in 1.")
    assert f["provenance"]["conditions"] == {"model": "Qwen/Qwen2.5-0.5B-Instruct", "max_model_len": 4096, "kv_cache_memory_bytes": 1048576,
                                             "engine_pool_tokens": 1024, "cpu_tier_bytes": 0, "slots_per_engine": 2, "gpu": "test",
                                             "latency_s_per_prompt_token": 0.00156, "latency_s_per_reply_token": 0.01}
    out = tmp_path / "scaled.json"
    r = _agentx("fit", corpus, "--main-prefix", 4, "--replay", log, serve, "--chunk-tokens", 128, "--context", 4096, "--bins", 2, "--time-scale", 2,
                "--doc", "mine", "-o", out)
    assert r.returncode == 0, r.stderr
    f = json.loads(out.read_text())
    assert f["doc"] == "mine" and values_of(f)["think"]["empirical"]["values"] == [1000000000, 2333333333]


def test_agentx_holds_simulates_the_engine_s_prefix_cache_under_the_replay(tmp_path, corpus):
    """`agentx.py holds`: vLLM's prefix cache over the replay's requests, on the engine's timeline or
    one an abstract could compute (`--timeline`), at the server's pool or `--pool`; per request, the
    held tokens measured and predicted; and the storage LMCache would see at either holds."""
    log, serve = _replay_logs(tmp_path)
    with corpus.open("a") as f:                                  # a session the replay did not play
        f.write(json.dumps({"requests": [_req(0, [1, 2, 3, 4], 256, 1)]}) + "\n")
    got = {}
    for name, extra in (("engine", ()), ("paced", ("--timeline", "paced")), ("service", ("--timeline", "paced", "--service", "0.001", "0.01")),
                        ("serial", ("--timeline", "serial")), ("rounds", ("--timeline", "rounds")), ("small", ("--pool", "256"))):
        out = tmp_path / f"{name}.txt"
        r = _agentx("holds", corpus, "--main-prefix", 4, "--replay", log, serve, "--chunk-tokens", 128, "--chunk-bytes", 1 << 30, *extra, "-o", out)
        assert r.returncode == 0, r.stderr
        got[name] = (r.stdout, [tuple(map(int, l.split())) for l in out.read_text().splitlines()])
    stdout, rows = got["engine"]
    assert stdout.startswith("pool 1024 tokens, the engine's timeline: 8 requests, 0 preemptions;")
    assert [r[:4] for r in rows] == sorted((s, i, p, looks[-1][1]) for s, i, p, _, looks, _ in REPLAY)
    pred = {(s, i): q for s, i, _, _, q in rows}
    # 16 blocks of 64 tokens, the reply's blocks counted with the prompt's: s0i4 and s1i3 find part of
    # their stored prefix evicted (until 2026-11-12 `simulate` let the pool pass 16 blocks by the hits it
    # took out of the free queue, and both found it whole); the replay serves one model, so session 1's
    # last request finds the other model's [30, 31] still held
    assert pred == {(0, 0): 0, (0, 1): 256, (0, 2): 128, (0, 3): 256, (0, 4): 128, (1, 0): 0, (1, 1): 0, (1, 3): 128}
    for name in ("serial", "rounds"):                                # the same evictions one request at a time or in rounds
        assert got[name][0].startswith(f"pool 1024 tokens, the {name} timeline: 8 requests, 0 preemptions;") and got[name][1] == rows
    for name in ("paced", "service"):                                # paced, the requests interleave otherwise: neither evicted
        assert got[name][0].startswith("pool 1024 tokens, the paced timeline: 8 requests, 0 preemptions;")
        assert {(s, i): q for s, i, _, _, q in got[name][1]} == {**pred, (0, 4): 256, (1, 3): 192}
    # the storage at either holds: the writes are the store's alone; a chunk is 1 GiB here, so distances are in chunks
    store = [l for l in stdout.splitlines() if l.startswith("storage, ")]
    assert len(store) == 2 and store[0].startswith("storage, predicted holds: ") and store[1].startswith("storage, measured holds: ")
    writes = {re.search(r"(\d+) chunk writes", l)[1] for l in store}
    assert len(writes) == 1
    # 4 blocks: every admission preempts the running request of the other session (5 times), and only
    # s0i2 and s0i4 find two blocks of their predecessor's freed head still queued
    stdout, small = got["small"]
    assert stdout.startswith("pool 256 tokens, the engine's timeline: 8 requests, 5 preemptions; held tokens measured 960, predicted 256 ")
    assert {(s, i): q for s, i, _, _, q in small if q} == {(0, 2): 128, (0, 4): 128}
    # at 4 blocks one request at a time preempts nothing, the sessions' requests run together do
    for timeline, preempts in (("serial", 0), ("rounds", 3)):
        r = _agentx("holds", corpus, "--main-prefix", 4, "--replay", log, serve, "--chunk-tokens", 128, "--pool", 256, "--timeline", timeline)
        assert r.returncode == 0 and r.stdout.startswith(f"pool 256 tokens, the {timeline} timeline: 8 requests, {preempts} preemptions;"), r.stdout
    # the option is followed: at 3 blocks session 1's [30, 31, 32] is session 0's [1, 2, 3], and its first request finds them held
    held = []
    for n in (4, 3):
        r = _agentx("holds", corpus, "--main-prefix", n, "--replay", log, serve, "--chunk-tokens", 128, "-o", tmp_path / "n.txt")
        assert r.returncode == 0 and f"main prefix {n} blocks, given" in r.stderr, r.stderr
        held.append({tuple(map(int, l.split()[:2])): int(l.split()[4]) for l in (tmp_path / "n.txt").read_text().splitlines()}[1, 0])
    assert held[0] == 0 < held[1]
    r = _agentx("holds", corpus, "--replay", log, serve, "--timeline", "clockless")
    assert r.returncode == 2 and "invalid choice: 'clockless'" in r.stderr


def test_agentx_lmcache_loads_from_the_engine_s_hold_to_the_store_s_hit_and_stores_the_rest(monkeypatch):
    """`agentx.lmcache_accesses`, LMCache 0.5.5's rule (DESIGN_REVIEW.md §3.63): a request loads one range,
    from the chunk holding what the engine kept to its store's longest prefix hit, and stores the chunks
    past the hit; `agentx.stack_distances`, the trace's block reuse distance: per read, the distinct
    chunks touched since that chunk's last access, itself included, by what that access was."""
    ax = _kit(monkeypatch, "agentx")
    chunks = {"a": ["c1", "c2"], "b": ["c1", "c2", "c3"], "c": ["c1", "x"]}
    acc = ax.lmcache_accesses(["a", "b", "c"], chunks, {"a": 0, "b": 256, "c": 0}, 256)
    assert acc == [([], ["c1", "c2"]), (["c2"], ["c3"]), (["c1"], ["x"])]
    raw, rar = ax.stack_distances([([], ["a", "b"]), (["a"], []), (["a"], ["c"])])
    assert (raw, rar) == ([2], [1])


def test_serve_sh_starts_vllm_with_lmcache_s_connector(tmp_path):
    """`kit/serve.sh` (a `vllm` on the path that prints what it was given): the model and port, the
    context, the KV pool when KV_BYTES is set, LMCache's connector, VLLM_ARGS as separate flags,
    and LMCache's configuration beside the script unless LMCACHE_CONFIG_FILE names one."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    vllm = bin_ / "vllm"
    vllm.write_text('#!/bin/sh\necho "LMCACHE_CONFIG_FILE=$LMCACHE_CONFIG_FILE VLLM_USE_FLASHINFER_SAMPLER=$VLLM_USE_FLASHINFER_SAMPLER"\n'
                    'for a in "$@"; do echo "$a"; done\n')
    vllm.chmod(0o755)
    connector = '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'

    def serve(*args, **env):
        e = {k: v for k, v in os.environ.items() if k not in ("KV_BYTES", "MAX_MODEL_LEN", "VLLM_ARGS", "LMCACHE_CONFIG_FILE")}
        r = subprocess.run(["sh", str(KV / "serve.sh"), *args], capture_output=True, text=True, env={**e, "PATH": f"{bin_}:{e['PATH']}", **env})
        assert r.returncode == 0, r.stderr
        return r.stdout.splitlines()
    assert serve() == [f"LMCACHE_CONFIG_FILE={KV}/lmcache.yaml VLLM_USE_FLASHINFER_SAMPLER=0", "serve", "Qwen/Qwen2.5-0.5B-Instruct",
                       "--port", "8000", "--max-model-len", "4096", "--gpu-memory-utilization", "0.7", "--kv-transfer-config", connector]
    got = serve("m/x", "9000", KV_BYTES="2147483648", MAX_MODEL_LEN="131072", VLLM_ARGS='--hf-overrides {"a":1} --seed 3',
                LMCACHE_CONFIG_FILE="/c.yaml")
    assert got == ["LMCACHE_CONFIG_FILE=/c.yaml VLLM_USE_FLASHINFER_SAMPLER=0", "serve", "m/x", "--port", "9000", "--max-model-len", "131072",
                   "--gpu-memory-utilization", "0.7", "--kv-cache-memory-bytes", "2147483648", "--kv-transfer-config", connector,
                   "--hf-overrides", '{"a":1}', "--seed", "3"]


# --- the load generators, against a stand-in for vLLM's OpenAI-compatible server ------------------

class _Engine(http.server.BaseHTTPRequestHandler):
    """vLLM's endpoints as the kit uses them: a token is a word (or an id of a prompt given as ids),
    a message costs its words and 3, the generation prompt 1; a reply is `max_tokens` words; a
    request whose prompt and reply exceed the context is refused with 400, as vLLM refuses it."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        srv = self.server
        with srv.lock:
            srv.seen.append((self.path, body))
            srv.served += 1
            serial = srv.served

        def count(b):
            if "messages" in b:
                return sum(len(m["content"].split()) + 3 for m in b["messages"]) + bool(b.get("add_generation_prompt", True))
            return len(b["prompt"]) if isinstance(b["prompt"], list) else len(b["prompt"].split())
        if self.path == "/tokenize":
            out = {"count": count(body), "max_model_len": srv.limit}
        else:
            n, want = count(body), body["max_tokens"]
            if n + want > srv.limit or srv.refuse(body):
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error": "maximum context length"}')
                return
            text = " ".join("r%d" % serial for _ in range(want))
            out = {"choices": [{"message": {"content": text}, "text": text}],
                   "usage": {"prompt_tokens": n, "completion_tokens": want, "prompt_tokens_details": None}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def engine():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Engine)
    srv.seen, srv.served, srv.lock, srv.limit, srv.refuse = [], 0, threading.Lock(), 4096, lambda body: False
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    srv.url = "http://127.0.0.1:%d" % srv.server_address[1]
    yield srv
    srv.shutdown()
    srv.server_close()


def _run(script, *args, **kw):
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True, timeout=120, **kw)


SENT_LINE = re.compile(r"req (\d+) session (\d+) index (\d+) prompt (\d+) cached None completion (\d+) [\d.]+s$")


def test_replay_agentx_sends_each_session_s_share_with_the_corpus_s_prefix_structure(monkeypatch, engine, corpus):
    """`replay_agentx.py`: each session plays its own share of `--requests`, the first of its requests
    in time order, a request over the context counting against it; a block's tokens are a function of
    the session and its id, or of its place in a prefix the sessions share; `max_tokens` the corpus's
    `out`. What it sends is what `agentx.py fit --replay` reads."""
    ax = _kit(monkeypatch, "agentx")
    rx = _kit(monkeypatch, "replay_agentx")
    r = _run(KV / "replay_agentx.py", corpus, "--url", engine.url, "--sessions", 2, "--requests", 9, "--main-prefix", 4, "--vocab", 5000,
             "--chunk-tokens", 128, "--time-scale", 0.001)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == "sessions 2 context 131072 (server 4096) vocab 5000 prefixes (main, sub) 256,0 256,0"   # [1, 2] is the main prefix's
    sent = sorted(tuple(map(int, m.groups())) for m in map(SENT_LINE.match, lines[1:]))
    assert len(sent) == len(lines) - 1
    # shares of 9 over 2 sessions: 5 and 4; session 1's index 2 is over the server's context
    assert sent == [(0, 0, 0, 320, 10), (1, 0, 1, 448, 20), (2, 0, 2, 320, 5), (3, 0, 3, 384, 6), (4, 0, 4, 384, 8),
                    (5, 1, 0, 192, 7), (6, 1, 1, 64, 3), (8, 1, 3, 256, 4)]
    prompts = [b["prompt"] for p, b in engine.seen if p == "/v1/completions"]
    assert len(prompts) == 8 and all(1000 <= t < 5000 for p in prompts for t in p)
    by_len = {}
    for p in prompts:
        by_len.setdefault(len(p), []).append(p)
    main = [t for p in range(4) for t in rx.tokens_of("main %d" % p, 5000)]
    assert by_len[448][0][:256] == main and sorted(p[:256] == main for p in by_len[384]) == [False, True]   # the main agent's, a sub-agent's
    assert all(p[:128] == main[:128] for p in by_len[320] + by_len[384])
    assert by_len[256][0][:192] == [t for b in (30, 31, 32) for t in rx.tokens_of("1 %d" % b, 5000)]
    assert rx.tokens_of("main 0", 5000) == rx.tokens_of("main 0", 5000) != rx.tokens_of("0 1", 5000)
    assert ax.BLOCK == 64


def test_replay_agentx_skips_a_prompt_whose_blocks_exceed_the_context(engine, tmp_path):
    """A corpus prompt of `in` tokens is sent as its blocks, 64 tokens each, up to 63 more than `in`:
    one whose blocks leave no room for a reply is skipped like one over the context (vLLM refuses
    it), and the session goes on."""
    p = tmp_path / "traces.jsonl"
    p.write_text(json.dumps({"requests": [_req(0, [1, 2], 100, 5), _req(1, list(range(1, 65)), 4090, 5),
                                          _req(2, [1, 2, 3], 150, 5)]}) + "\n" + json.dumps({"requests": [_req(0, [7], 10, 1)]}) + "\n")
    r = _run(KV / "replay_agentx.py", p, "--url", engine.url, "--sessions", 1, "--requests", 3, "--main-prefix", 3)      # the first session only
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stderr
    assert [m.group(3) for m in map(SENT_LINE.match, r.stdout.splitlines()[1:])] == ["0", "2"]


def test_replay_agentx_fails_when_the_server_fails_a_request(engine, corpus):
    """A session whose request the server fails stops; the others finish, and the replay exits
    with an error naming it, since its log is short of that session's share."""
    engine.refuse = lambda body: len(body["prompt"]) == 448             # session 0's second request
    r = _run(KV / "replay_agentx.py", corpus, "--url", engine.url, "--sessions", 2, "--requests", 9, "--main-prefix", 4)
    assert r.returncode == 1 and r.stderr.splitlines()[1:] == ["replay_agentx.py: session 0: request 1: HTTP Error 400: Bad Request"], r.stderr
    assert sorted(m.group(2, 3) for m in map(SENT_LINE.match, r.stdout.splitlines()[1:])) == [("0", "0"), ("1", "0"), ("1", "1"), ("1", "3")]
    r = _run(KV / "replay_agentx.py", corpus, "--url", engine.url, "--skip", 1)
    assert r.returncode == 2 and "unrecognized arguments: --skip 1" in r.stderr


def _said(who, n):
    return {"from": who, "value": " ".join(["w"] * n)}


# ShareGPT's shape: a long conversation in parts that overlap by one message (a), one that starts
# with the model (b) and one of odd length (d), both unused; one whose second turn no longer fits
# a context of 200 (e), one whose first turn never fits (f), and single turns.
SHAREGPT = ([{"id": "a_0", "conversations": [_said("human", 5), _said("gpt", 5), _said("human", 6)]},
             {"id": "a_2", "conversations": [_said("human", 6), _said("gpt", 7)]},
             {"id": "b_0", "conversations": [_said("gpt", 3), _said("human", 3)]},
             {"id": "c_0", "conversations": [_said("human", 4), _said("gpt", 4)]},
             {"id": "d_0", "conversations": [_said("human", 2), _said("gpt", 2), _said("human", 2)]},
             {"id": "e_0", "conversations": [_said("human", 60), _said("gpt", 60), _said("human", 60), _said("gpt", 60)]},
             {"id": "f_0", "conversations": [_said("human", 250), _said("gpt", 5)]}]
            + [{"id": f"{x}_0", "conversations": [_said("human", 3), _said("gpt", 3)]} for x in "ghijk"])

REQ_LINE = re.compile(r"req (\d+) conv (\d+) turn (\d+) ago (\S+) prompt (\d+) cached None completion (\d+) [\d.]+s$")


def test_replay_leaves_out_a_conversation_with_a_part_missing(monkeypatch, tmp_path):
    """Parts at 0 (four messages) and 6 were joined over the hole between them, and one part at 2 alone was taken for a
    whole conversation (RC5)."""
    rp = _kit(monkeypatch, "replay")
    turns = lambda k, n: [_said(("human", "gpt")[i % 2], i + 1) for i in range(k, k + n)]
    data = tmp_path / "s.json"
    data.write_text(json.dumps([{"id": "hole_0", "conversations": turns(0, 4)}, {"id": "hole_6", "conversations": turns(6, 4)},
                                {"id": "late_2", "conversations": turns(2, 2)},
                                {"id": "whole_3", "conversations": turns(3, 3)}, {"id": "whole_0", "conversations": turns(0, 4)}]))
    assert [[len(x.split()) for t in c for x in t] for c in rp.conversations(data)] == [[1, 2, 3, 4, 5, 6]]


def test_replay_serves_open_conversations_in_turn_and_fit_takes_its_log(monkeypatch, engine, tmp_path):
    """`replay.py`: ShareGPT's parts joined, `--active` conversations served in turn (each returns
    `--active` requests after its last turn), one that ends or no longer fits replaced in its
    place, one whose first turn never fits passed over; `--save` and `--replay` put one run's
    replies into another's history. `fit.py` reads its log and LMCache's line per request."""
    rp = _kit(monkeypatch, "replay")
    data = tmp_path / "sharegpt.json"
    data.write_text(json.dumps(SHAREGPT))
    convs = rp.conversations(data)
    assert [len(c) for c in convs] == [2, 1, 2, 1, 1, 1, 1, 1, 1]                       # a, c, e, f, g..k
    assert convs[0] == [(" ".join(["w"] * 5),) * 2, (" ".join(["w"] * 6), " ".join(["w"] * 7))]
    engine.limit = 200
    saved = tmp_path / "replies.json"
    args = ("--url", engine.url, "--requests", 7, "--active", 2, "--system-words", 20, "--max-reply", 50, "--seed", 3)
    r = _run(KV / "replay.py", data, *args, "--save", saved)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == "conversations 9 context 200 system prompts [32, 32]"
    reqs = [m.groups() for m in map(REQ_LINE.match, lines[1:]) if m]
    events = [l for l in lines[1:] if not REQ_LINE.match(l)]
    assert len(reqs) == 7 and all(re.fullmatch(r"conv \d+ (ended|cut) after \d+ turns", l) for l in events)
    assert all(ago in ("-", "2") for _, _, _, ago, _, _ in reqs)
    turns = {}
    for n, conv, turn, ago, prompt, completion in reqs:
        assert int(turn) == turns.get(conv, -1) + 1 and (ago == "-") == (turn == "0")
        turns[conv] = int(turn)
        assert int(prompt) + int(completion) <= 200
    assert any(l.endswith("ended after 1 turns") for l in events)
    assert any("cut after 1 turns" in l for l in events), r.stdout                     # e's second turn: 212 + 50 > 200
    replies = json.loads(saved.read_text())
    assert sorted(replies) == sorted("%s %s" % (c, t) for _, c, t, *_ in reqs)
    # LMCache's line per request, the engine holding a returning conversation's last prompt and reply
    last, engine_log = {}, []
    for n, conv, turn, ago, prompt, completion in reqs:
        engine_log.append("LMCache INFO: Reqid: %s, Total tokens %s, Inference Engine computed tokens: %d" % (n, prompt, last.get(conv, 0)))
        last[conv] = int(prompt) + int(completion)
    (tmp_path / "replay.log").write_text(r.stdout + "a line of neither kind\n")
    (tmp_path / "lmcache.log").write_text("\n".join(engine_log) + "\n")
    out = tmp_path / "fit.json"
    f = _run(KV / "fit.py", tmp_path / "replay.log", tmp_path / "lmcache.log", "--chunk-tokens", 16, "--bins", 2, "-o", out)
    assert f.returncode == 0, f.stderr
    p = values_of(json.loads(out.read_text()))
    began, before = 0, ""                                # conversations begun where one had ended (not cut)
    for l in lines[1:]:
        m = REQ_LINE.match(l)
        if not m:
            before += l
            continue
        began += m[4] == "-" and "ended" in before and "cut" not in before
        before = ""
    assert 0 < began
    assert (p["requests"], p["context"], p["sys_tokens"], p["sys_prompts"]) == (7, 200, 32, 2)
    assert p["reuse"]["mixture"] == [{"weight": round(began / 5, 4), "dist": None}, {"weight": round(1 - began / 5, 4), "dist": {"const": 2}}]
    first_in = sorted(int(prompt) - 32 for _, _, t, _, prompt, _ in reqs if t == "0")
    assert min(p["turn_in"]["empirical"]["values"]) <= first_in[0]
    # a second run sent the first one's replies: its histories hold them byte for byte
    engine.seen.clear()
    r2 = _run(KV / "replay.py", data, *args, "--replay", saved)
    assert r2.returncode == 0, r2.stderr
    held = {m["content"] for p, b in engine.seen if p == "/v1/chat/completions" for m in b["messages"] if m["role"] == "assistant"}
    assert held and held <= set(replies.values())


def test_chat_sends_seeded_conversations_round_robin(engine, tmp_path):
    """`chat.py`: `--conversations` conversations of `--turns` turns, each from one of the shared system
    prompts, text from the seed; `--replay` puts a saved run's replies into the history."""
    saved = tmp_path / "replies.json"
    args = ("--url", engine.url, "--conversations", 3, "--turns", 2, "--system-words", 5, "--turn-words", 4, "--max-tokens", 3)
    r = _run(KV / "chat.py", *args, "--save", saved)
    assert r.returncode == 0, r.stderr
    got = [re.fullmatch(r"conv (\d) turn (\d) prompt (\d+) cached None completion 3 [\d.]+s", l).groups() for l in r.stdout.splitlines()]
    # a system prompt of 14 words and a turn of 8 (and 3 tokens each, 1 for the reply's start); the reply 3 more
    assert got == [("0", "0", "29"), ("1", "0", "29"), ("2", "0", "29"), ("0", "1", "46"), ("1", "1", "46"), ("2", "1", "46")]
    first = [b["messages"] for p, b in engine.seen]
    replies = json.loads(saved.read_text())
    assert sorted(replies) == ["0 0", "0 1", "1 0", "1 1", "2 0", "2 1"]
    assert first[0][0]["content"] == first[2][0]["content"] != first[1][0]["content"]   # two system prompts, by conversation
    engine.seen.clear()
    r = _run(KV / "chat.py", *args, "--replay", saved, "--concurrency", 2)
    assert r.returncode == 0, r.stderr
    assert [l.split(" prompt")[0] for l in r.stdout.splitlines()] == ["conv %s turn %s" % g[:2] for g in got]   # printed in order
    second = [b["messages"] for p, b in engine.seen]
    assert sorted(m["content"] for ms in second for m in ms if m["role"] == "user") == sorted(m["content"] for ms in first for m in ms if m["role"] == "user")
    assert {m["content"] for ms in second for m in ms if m["role"] == "assistant"} == {replies[k] for k in ("0 0", "1 0", "2 0")}


def test_chat_and_replay_refuse_replies_saved_by_a_shorter_run(engine, tmp_path):
    """`--replay` sends a second server the first one's requests byte for byte: a turn the saved run never reached was
    given this server's own reply instead, with nothing said (RC5)."""
    saved, data = tmp_path / "replies.json", tmp_path / "sharegpt.json"
    data.write_text(json.dumps(SHAREGPT))
    args = ("--url", engine.url, "--conversations", 2, "--system-words", 5, "--turn-words", 4, "--max-tokens", 3)
    assert _run(KV / "chat.py", *args, "--turns", 2, "--save", saved).returncode == 0
    assert _run(KV / "chat.py", *args, "--turns", 3, "--replay", saved).returncode == 0       # the last turn's reply enters no history
    engine.seen.clear()
    r = _run(KV / "chat.py", *args, "--turns", 4, "--replay", saved)
    assert r.returncode == 1 and r.stderr.strip() == f"chat.py: {saved}: no reply for conversation 0 turn 2: it was saved by a shorter run", r.stderr
    assert not engine.seen
    args = (data, "--url", engine.url, "--active", 2, "--system-words", 20, "--max-reply", 50)
    assert _run(KV / "replay.py", *args, "--requests", 3, "--save", saved).returncode == 0
    r = _run(KV / "replay.py", *args, "--requests", 7, "--replay", saved)
    assert r.returncode == 1 and re.fullmatch(rf"replay.py: {saved}: no reply for conversation \d turn \d: it was saved by a shorter run\n", r.stderr), r.stderr


def test_replay_says_when_the_dataset_has_no_more_conversations(engine, tmp_path):
    data = tmp_path / "sharegpt.json"
    data.write_text(json.dumps(SHAREGPT))                       # nine conversations of eleven turns
    for more in (("--requests", 40, "--active", 2), ("--requests", 40, "--active", 10)):
        r = _run(KV / "replay.py", data, "--url", engine.url, "--system-words", 20, "--max-reply", 50, *more)
        assert r.returncode == 1 and r.stderr.startswith("replay.py: the dataset's 9 conversations are used up") and "Traceback" not in r.stderr, r.stderr


# --- kits of applications not installed here: their own logic, apart from the library ------------

FAISS = ROOT / "workloads" / "vector-search" / "faiss-ivf-ondisk" / "kit"


def _load(monkeypatch, path, name):
    """A kit module by its path (several kits have a `params.py` or a `search.py`), its directory first
    on the path for its own imports."""
    monkeypatch.syspath_prepend(str(path.parent))
    monkeypatch.delitem(sys.modules, "search", raising=False)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_faiss_params_fit_list_sizes_popularity_and_the_index_reads(monkeypatch, tmp_path):
    """`faiss-ivf-ondisk/kit/params.py`: list bytes log-normal over the non-empty lists (median the
    geometric mean), list popularity a Zipf fitted to the more probed half of the lists, and the
    lengths `read_index` asked for on the index file; `--set` adds what no trace measures (the
    scan's `distance`); the prefetch threads are the abstract's to derive, never written."""
    np = pytest.importorskip("numpy")
    import argparse
    fp = _load(monkeypatch, FAISS / "params.py", "faiss_params")
    size = np.array([1000, 4000, 1000, 4000, 2000, 2000, 0, 2000])
    hits = [144, 36, 16, 9, 5, 3, 1, 0]                       # 144 / rank^2 over the top half
    probes = np.array([l for l, n in enumerate(hits) for _ in range(n)]).reshape(-1, 1)
    trace = ['9 1.0 read(5</mnt/nfs/out/populated.index>, "IwPQ"..., 8192) = 8192 <0.000010>\n',
             '9 1.1 read(5</mnt/nfs/out/populated.index>, ""..., 516096) = 400000 <0.000010>\n',    # the length asked for
             '9 1.2 read(6</mnt/nfs/out/merged_index.ivfdata>, ""..., 4096) = 4096 <0.000010>\n']
    a = argparse.Namespace(doc="d", threads=1, calls=20, batch=2, nprobe=64, set=["distance=400000", 'list_pop={"zipf": {"s": 0.5}}'])
    f = fp.params(a, size, probes, 32, trace, 680212)
    p = values_of(f)
    assert (f["abstract"], f["doc"], p["lists"], p["code_size"], p["index_bytes"], p["distance"]) == ("faiss_ivf_ondisk", "d", 8, 32, 680212, 400000)
    assert "prefetch" not in p and "prefetch_nthread" not in p
    assert p["list_bytes"] == {"lognormal": {"median": 2000, "sigma": 0.52, "min": 0, "max": 4000}}
    assert p["list_pop"] == {"zipf": {"s": 0.5}} and p["index_reads"] == [8192, 516096]    # a value --set replaces the fitted one
    assert values_of(fp.params(argparse.Namespace(doc="d", threads=1, calls=20, batch=1, nprobe=16, set=[]), size, probes, 32, [], 1))["list_pop"] == {"zipf": {"s": 2.0}}
    split = [x for k, line in enumerate(trace) for x in _split(line, k).splitlines(keepends=True)]     # each cut by another thread's call
    assert values_of(fp.params(a, size, probes, 32, split, 680212))["index_reads"] == [8192, 516096]
    # a list of the more probed half never probed has no logarithm: NaN was written as the exponent (RC5)
    with pytest.raises(SystemExit, match="3 of the 8 lists were probed .* more queries"):
        fp.params(argparse.Namespace(doc="d", threads=1, calls=20, batch=1, nprobe=16, set=[]), size, np.array([[0], [1], [2]]), 32, trace, 1)
    assert values_of(fp.params(a, size, np.array([[0], [1], [2]]), 32, trace, 1))["list_pop"] == {"zipf": {"s": 0.5}}      # given: nothing to fit
    v = np.array([[3, 0, 0, 0], [3, 0, 0, 0]], dtype="int32")
    v[:, 1:] = np.array([[1.5, 2, 3], [4, 5, 6.25]], dtype="float32").view("int32")
    v.tofile(tmp_path / "q.fvecs")
    assert fp.fvecs(tmp_path / "q.fvecs").tolist() == [[1.5, 2, 3], [4, 5, 6.25]]


def test_faiss_faults_reads_the_nfs_mount_s_counters_and_the_resident_pages(monkeypatch, tmp_path):
    """`faiss-ivf-ondisk/kit/faults.py`: the READ ops and server bytes read of the longest NFS mount
    holding the file, from mountstats; the file's resident pages from `mincore`."""
    pytest.importorskip("numpy")
    ft = _load(monkeypatch, FAISS / "faults.py", "faiss_faults")
    stats = tmp_path / "mountstats"
    stats.write_text("device sysfs mounted on /sys with fstype sysfs\n"
                     "device srv:/export mounted on /mnt with fstype nfs4 statvers=1.1\n\tbytes:\t1 2 3 4 500 6 7 8\n\tREAD:\t10 10 0 1 2\n"
                     "device srv:/export/sub mounted on /mnt/nfs with fstype nfs statvers=1.1\n\tbytes:\t1 2 3 4 900 6 7 8\n\tREAD:\t20 20 0 1 2\n"
                     "device srv:/other mounted on /mnt/nfsx with fstype nfs4 statvers=1.1\n\tbytes:\t1 2 3 4 111 6 7 8\n\tREAD:\t99 1 0 1 2\n"
                     "device /dev/sda1 mounted on /mnt/nfs/local with fstype ext4\n")
    assert ft.nfs_reads("/mnt/nfs/out/merged_index.ivfdata", stats) == (20, 900)
    assert ft.nfs_reads("/mnt/other/merged_index.ivfdata", stats) == (10, 500)
    assert ft.nfs_reads("/mnt/nfs/local/x", stats) == (20, 900)          # the ext4 mount has no counters: its NFS parent's
    assert ft.nfs_reads("/home/x", stats) is None
    f = tmp_path / "lists"
    f.write_bytes(b"\1" * (2 * ft.PAGE + 1))
    f.read_bytes()
    got = ft.resident(f)
    assert got.dtype == bool and len(got) == 3 and got.all()
    ft.drop(f)                                                          # fsync and DONTNEED: no error, the file intact
    assert len(ft.resident(f)) == 3 and f.read_bytes() == b"\1" * (2 * ft.PAGE + 1)


def test_dcp_load_params_from_a_checkpoint_s_metadata(monkeypatch):
    """`dcp-load/kit/params.py`: rank 0's items in file order, each its chunk's bytes, and the order
    `dcp.load` reads them in (by name: layer10 before layer2)."""
    import collections
    dp = _load(monkeypatch, ROOT / "workloads/checkpointing/dcp-load/kit/params.py", "dcp_params")
    Index = collections.namedtuple("MetadataIndex", "fqn offset")
    Storage = collections.namedtuple("StorageInfo", "relative_path offset length")
    Chunk = collections.namedtuple("ChunkStorageMetadata", "offsets sizes")
    f32 = collections.namedtuple("Props", "dtype")(collections.namedtuple("DType", "itemsize")(4))
    Tensor = collections.namedtuple("TensorStorageMetadata", "properties chunks")
    m = collections.namedtuple("Metadata", "storage_data state_dict_metadata")(
        {Index("layer0.weight", (0,)): Storage("__0_0.distcp", 0, 40), Index("layer0.weight", (8,)): Storage("__1_0.distcp", 0, 40),
         Index("layer10.weight", (0,)): Storage("__0_0.distcp", 100, 24), Index("layer2.weight", (0,)): Storage("__0_0.distcp", 50, 16)},
        {"layer0.weight": Tensor(f32, [Chunk((8,), (8,)), Chunk((0,), (8,))]), "layer10.weight": Tensor(f32, [Chunk((0,), (4,))]),
         "layer2.weight": Tensor(f32, [Chunk((0,), (2,))])})
    assert dp.params(m, 777, 200, "d") == {"params_version": 2, "abstract": "dcp_load", "doc": "d", "params": {k: {"default": v} for k, v in {
        "items": 3, "item_bytes": [32, 8, 16], "item_off": [0, 50, 100], "read_order": [0, 2, 1], "shard_readers": 1, "meta_bytes": 777, "restore_step": 200}.items()}}
    assert dp.elsewhere(m) is None                                 # layer0's other half is the other rank's to read
    # an item that is no tensor has no offset and no chunk: kept by its length in the file (RC7)
    m.storage_data[Index("epoch", None)] = Storage("__0_0.distcp", 124, 1261)
    m.storage_data[Index("note", None)] = Storage("__0_0.distcp", 1385, 4269)
    p = values_of(dp.params(m, 777, 200, "d"))
    assert (p["items"], p["item_bytes"], p["item_off"], p["read_order"]) == (5, [32, 8, 16, 0, 2688], [0, 50, 100, 124, 1385], [3, 0, 2, 1, 4])
    assert all(abs(704 + n + 873 - n % 64 - length) < 64 for n, length in ((2688, 4269),))
    # state every rank holds, saved once, in another rank's file: every rank reads it there (RC7)
    m.state_dict_metadata["step"] = Tensor(f32, [Chunk((), ())])
    m.storage_data[Index("step", ())] = Storage("__1_0.distcp", 40, 1000)
    m.storage_data[Index("lr", None)] = Storage("__1_0.distcp", 1040, 390)
    said = dp.elsewhere(m)
    assert said.startswith("2 of the 7 items a rank reads, 19.9 % of its bytes,") and "or state of that rank's alone" in said
    assert values_of(dp.params(m, 777, 200, "d")) == p
    # a tensor sharded and replicated (HSDP; a norm under tensor parallelism): rank 0's part, at offset zero, in its replica's file (RC8)
    m.state_dict_metadata["norm"] = Tensor(f32, [Chunk((0,), (8,)), Chunk((8,), (8,))])
    m.storage_data[Index("norm", (0,))] = Storage("__2_0.distcp", 0, 1000)
    m.storage_data[Index("norm", (8,))] = Storage("__1_0.distcp", 1430, 1000)
    assert dp.elsewhere(m).startswith("3 of the 8 items ")
    # a writer of two threads gives each rank two files; the abstract's ranks read one, and half was left out without a word (RC7)
    m.storage_data[Index("layer2.bias", (0,))] = Storage("__1_1.distcp", 0, 40)
    assert values_of(dp.params(m, 777, 200, "d")) == p             # another rank's is not rank 0's to read
    m.storage_data[Index("layer1.weight", (0,))] = Storage("__0_1.distcp", 0, 40)
    with pytest.raises(SystemExit, match="rank 0 saved __0_1.distcp beside __0_0.distcp"):
        dp.params(m, 777, 200, "d")


def test_dcp_load_params_reads_a_nested_state_dict_in_its_own_order(monkeypatch):
    """`dcp.load` sorts the state dict's top-level keys alone and takes what each holds as it stands (torch's
    `flatten_state_dict`): the `.metadata`'s `planner_data` has the paths, in that order (RC8)."""
    import collections
    dp = _load(monkeypatch, ROOT / "workloads/checkpointing/dcp-load/kit/params.py", "dcp_order")
    Index = collections.namedtuple("MetadataIndex", "fqn offset")
    Storage = collections.namedtuple("StorageInfo", "relative_path offset length")
    Metadata = collections.namedtuple("Metadata", "storage_data state_dict_metadata planner_data")

    def order(paths, planner=dict):
        names = {".".join(map(str, p)): p for p in paths}
        m = Metadata({Index(n, None): Storage("__0_0.distcp", 2000 * i, 1700) for i, n in enumerate(names)}, {}, planner and planner(names))
        return [list(names)[i] for i in values_of(dp.params(m, 1, 1, "d"))["read_order"]]
    # saved as {"optim": [...], "model": {...}, "epoch": 3, "b.10": ..., "b.2": ...}
    nested = [("optim", i) for i in range(11)] + [("model", "layers.2.w"), ("model", "layers.10.w"), ("model", "embed"), ("epoch",), ("b.10",), ("b.2",)]
    want = ["b.10", "b.2", "epoch", "model.layers.2.w", "model.layers.10.w", "model.embed"] + [f"optim.{i}" for i in range(11)]
    assert order(nested) == want
    assert order(nested, None) == sorted(want)                     # no planner_data: a planner that flattens nothing, whose keys are all top-level
    flat = [("layer2.w",), ("layer10.w",), ("layer1.w",)]
    assert order(flat) == order(flat, None) == ["layer1.w", "layer10.w", "layer2.w"]


def test_dcp_load_params_says_the_bytes_under_each_key_of_a_checkpoint_of_several(monkeypatch):
    """`dcp.load({"model": ...})` of a trainer's checkpoint reads the model alone, and the parameters are a load of all:
    said, with what each key holds, where a key less would be another load (RC9)."""
    import collections
    dp = _load(monkeypatch, ROOT / "workloads/checkpointing/dcp-load/kit/params.py", "dcp_keys")
    Index = collections.namedtuple("MetadataIndex", "fqn offset")
    Storage = collections.namedtuple("StorageInfo", "relative_path offset length")
    Metadata = collections.namedtuple("Metadata", "storage_data state_dict_metadata planner_data")

    def said(items, planner=True):
        names = {".".join(map(str, p)): p for p, _ in items}
        return dp.keys(Metadata({Index(n, None): Storage("__0_0.distcp", 0, size) for n, (_, size) in zip(names, items)}
                                | {Index("model.w", (4,)): Storage("__1_0.distcp", 0, 10**9)}, {}, names if planner else None))
    trainer = [(("model", "w"), 40_000), (("model", "b"), 2_000), (("optim", "state", "w", "exp_avg"), 80_000), (("optim", "param_groups", 0), 500), (("step",), 400)]
    assert "load every key of rank 0's file (optim 80,500 bytes, model 42,000 bytes, step 400 bytes):" in said(trainer)
    # torch's tutorial saves one key, "app", with both under it
    assert "(app.optim 80,500 bytes, app.model 42,000 bytes, app.step 400 bytes)" in said([(("app", *p), n) for p, n in trainer])
    assert "k0 9,000 bytes, k1 9,000 bytes, k2 9,000 bytes, k3 9,000 bytes, k4 9,000 bytes, and 3 more of 27,000 bytes)" in said([((f"k{i}", "w"), 9_000) for i in range(8)])
    for quiet in ([((f"layer{i}.w",), 5_000) for i in range(300)],                  # a model's own state dict: every tensor a key
                  [(("model", f"layer{i}.w"), 5_000) for i in range(300)],          # the same under one key
                  [(("model", "w"), 400_000), (("step",), 400), (("epoch",), 400)],  # a counter or two beside it: under a hundredth
                  [(("w",), 5_000)], [(("model", "w"), 5_000)], []):
        assert said(quiet) is None
    assert said(trainer, planner=False) is None                                     # a planner that flattens nothing: names alone


def test_dcp_load_params_prints_what_it_says_on_stderr_and_its_parameters_alone_on_stdout(monkeypatch, tmp_path, capsys):
    """The sentences of `elsewhere` and `keys` reach the user, and the JSON that is redirected to a file holds none of them."""
    import types
    dp = _load(monkeypatch, ROOT / "workloads/checkpointing/dcp-load/kit/params.py", "dcp_main")
    for name in ("torch", "torch.distributed", "torch.distributed.checkpoint"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    (tmp_path / ".metadata").write_bytes(b"m")
    monkeypatch.setattr(dp.pickle, "load", lambda f: "the metadata")
    monkeypatch.setattr(dp, "params", lambda m, size, step, doc: {"of": [m, size, step, doc]})
    monkeypatch.setattr(dp, "elsewhere", lambda m: f"elsewhere of {m}")
    monkeypatch.setattr(dp, "keys", lambda m: f"keys of {m}")
    monkeypatch.setattr(sys, "argv", ["params.py", str(tmp_path), "100", "x"])
    dp.main()
    said = capsys.readouterr()
    assert said.err == "params.py: elsewhere of the metadata\nparams.py: keys of the metadata\n"
    assert json.loads(said.out) == {"of": ["the metadata", 1, 100, "x"]}


# --- kit scripts run whole against the stand-ins of builder/tests/standins/ (test fakes) ---------
# Each test runs the script as its README does, the stand-ins first on its path, and checks what it
# asked of the library against the kit's README and the committed case it was traced for.

STANDINS = pathlib.Path(__file__).resolve().parent / "standins"
WL = ROOT / "workloads"


def _standin_run(tmp_path, script, *args, env=None, cwd=None):
    """`python SCRIPT ARGS` with the stand-ins on its path: the process and the calls it made."""
    log = tmp_path / "standin.log"
    log.unlink(missing_ok=True)
    path = os.pathsep.join(p for p in (str(STANDINS), os.environ.get("PYTHONPATH")) if p)
    e = dict(os.environ, PYTHONPATH=path, AEIOU_STANDIN_LOG=str(log), **(env or {}))
    r = subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True, timeout=300, env=e, cwd=cwd)
    return r, [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _case(path):
    return json.loads((WL / path / "params.json").read_text())


def _calls(calls, name):
    return [c for c in calls if c["call"] == name]


def _by_rank(calls):
    """The calls of each rank process, by the rank its `init_process_group` named."""
    rank = {c["pid"]: c["rank"] for c in _calls(calls, "init_process_group")}
    out = {}
    for c in calls:
        if c["pid"] in rank:
            out.setdefault(rank[c["pid"]], []).append(c)
    return out


def _numels(mib):
    """The kit's full-tensor element counts for sizes in MiB (fp32, even)."""
    return [int(m * (1 << 20)) // 4 // 2 * 2 for m in mib]


def test_dcp_save_kit_saves_each_rank_s_half_of_the_case_s_items_at_its_steps(tmp_path):
    """`dcp-save/kit/save.py ROOT 2 2` (its README): two gloo ranks on one rendezvous, each item
    a DTensor sharded on dimension 0, saved at the case's checkpoint steps, each rank's share of an
    item the case's `item_bytes`; `--torch-save` writes the same full tensors in one archive."""
    case = values_of(_case("checkpointing/dcp-save/cases/toy-6-items"))
    out = tmp_path / "out"
    r, calls = _standin_run(tmp_path, WL / "checkpointing/dcp-save/kit/save.py", out, 2, 2)
    assert r.returncode == 0, r.stderr
    ranks = _by_rank(calls)
    assert sorted(ranks) == [0, 1]
    steps = [os.path.join(out, "ckpt", f"step_{s:06}") for s in range(case["ckpt_every"], case["steps"] + 1, case["ckpt_every"])]
    for cs in ranks.values():
        assert cs[0]["call"] == "init_process_group" and cs[-1]["call"] == "destroy_process_group"
        assert (cs[0]["backend"], cs[0]["world_size"], cs[0]["master"]) == ("gloo", 2, ["127.0.0.1", "29511"])
        assert [(c["device_type"], c["mesh_shape"]) for c in _calls(cs, "init_device_mesh")] == [("cpu", [2])]
        assert {tuple(c["placements"]) for c in _calls(cs, "distribute_tensor")} == {("Shard(0)",)}
        saves = _calls(cs, "dcp.save")
        assert [c["checkpoint_id"] for c in saves] == steps
        for s in saves:
            assert list(s["items"]) == [f"layer{i}.weight" for i in range(case["items"])]
            assert [n * 4 for n in s["items"].values()] == case["item_bytes"]
    r, calls = _standin_run(tmp_path, WL / "checkpointing/dcp-save/kit/save.py", "--torch-save", tmp_path / "ts")
    assert r.returncode == 0, r.stderr
    (save,) = _calls(calls, "save")
    assert save["path"] == os.path.join(tmp_path / "ts", "ckpt", "rank0.pt") and (tmp_path / "ts" / "ckpt").is_dir()
    assert [n * 4 // 2 for n in save["items"].values()] == case["item_bytes"]


@pytest.mark.parametrize("case, mib", [
    ("small-last-6-items", "32,64,32,16,1,0.004"),
    ("mixed-9-items", "32,1,64,0.004,0.004,1,32,0.004,16"),
    ("name-order-17-items", "32,0.5,0.5,0.5,0.5,0.5,0.5,0.004,0.004,0.004,0.75,0.75,0.75,0.75,1.9,1.9,16"),
])
def test_dcp_load_kit_loads_each_rank_s_shard_of_the_case_s_checkpoint(tmp_path, case, mib):
    """`dcp-load/kit/load.py [--save] ROOT 2 STEP ITEMS` (its README): `--save` saves random
    tensors (seed 1) and a load restores into zeros in place, from `ckpt/step_STEP`; each rank's
    share of item `i` is the case's `item_bytes[i]`, and the step its `restore_step`."""
    p = values_of(_case(f"checkpointing/dcp-load/cases/{case}"))
    out, step = tmp_path / "out", p["restore_step"]
    path = os.path.join(out, "ckpt", f"step_{step:06}")
    for mode in (["--save"], []):
        r, calls = _standin_run(tmp_path, WL / "checkpointing/dcp-load/kit/load.py", *mode, out, 2, step, mib)
        assert r.returncode == 0, r.stderr
        ranks = _by_rank(calls)
        assert sorted(ranks) == [0, 1]
        for cs in ranks.values():
            assert (cs[0]["backend"], cs[0]["world_size"], cs[0]["master"]) == ("gloo", 2, ["127.0.0.1", "29512"])
            assert cs[-1]["call"] == "destroy_process_group"
            made = _calls(cs, "rand" if mode else "zeros")
            assert [c["n"] for c in made] == _numels(float(m) for m in mib.split(",")) and not _calls(cs, "zeros" if mode else "rand")
            if mode:
                assert _calls(cs, "Generator.manual_seed")[0]["seed"] == 1 and all(c["generator"] for c in made)
            (io,) = _calls(cs, "dcp.save" if mode else "dcp.load")
            assert io["checkpoint_id"] == path
            assert [n * 4 for n in io["items"].values()] == p["item_bytes"]


_DCP_METADATA = """
import pickle, sys, torch
from torch.distributed.checkpoint.metadata import *
f32 = TensorProperties(torch.float32)
m = Metadata({"layer0.weight": TensorStorageMetadata(f32, [ChunkStorageMetadata((0,), (6,)), ChunkStorageMetadata((6,), (6,))]),
              "layer1.weight": TensorStorageMetadata(f32, [ChunkStorageMetadata((0,), (2,)), ChunkStorageMetadata((2,), (2,))])},
             {MetadataIndex("layer0.weight", (0,)): StorageInfo("__0_0.distcp", 0, 30),
              MetadataIndex("layer0.weight", (6,)): StorageInfo("__1_0.distcp", 0, 30),
              MetadataIndex("layer1.weight", (0,)): StorageInfo("__0_0.distcp", 30, 14),
              MetadataIndex("layer1.weight", (2,)): StorageInfo("__1_0.distcp", 30, 14)})
with open(sys.argv[1], "wb") as f:
    pickle.dump(m, f)
"""


def test_dcp_load_params_reads_the_metadata_in_the_checkpoint_it_is_given(tmp_path):
    """`dcp-load/kit/params.py CKPT STEP DOC` (its README): the `.metadata` pickle in CKPT, a path
    relative to the caller, its size the `meta_bytes`, rank 0's items the items."""
    ckpt = tmp_path / "ckpt" / "step_000200"
    ckpt.mkdir(parents=True)
    script = tmp_path / "mkmeta.py"
    script.write_text(_DCP_METADATA)
    r, _ = _standin_run(tmp_path, script, ckpt / ".metadata")
    assert r.returncode == 0, r.stderr
    r, _ = _standin_run(tmp_path, WL / "checkpointing/dcp-load/kit/params.py", "ckpt/step_000200", 200, "a doc", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {"params_version": 2, "abstract": "dcp_load", "doc": "a doc", "params": {k: {"default": v} for k, v in {
        "items": 2, "item_bytes": [24, 8], "item_off": [0, 30], "read_order": [0, 1], "shard_readers": 1,
        "meta_bytes": (ckpt / ".metadata").stat().st_size, "restore_step": 200}.items()}} and r.stderr == ""
    # rank 0's second file is refused by name, and not called another rank's first (RC7)
    script.write_text(_DCP_METADATA.replace("__1_0.distcp", "__0_1.distcp"))
    assert _standin_run(tmp_path, script, ckpt / ".metadata")[0].returncode == 0
    r, _ = _standin_run(tmp_path, WL / "checkpointing/dcp-load/kit/params.py", "ckpt/step_000200", 200, "a doc", cwd=tmp_path)
    assert (r.returncode, r.stdout) == (1, "") and r.stderr.startswith("params.py: rank 0 saved __0_1.distcp beside __0_0.distcp"), r.stderr


def test_safetensors_kit_saves_the_case_s_model_and_loads_it(tmp_path):
    """`safetensors-load/kit/mkmodel.py DIR` (its README): a seeded random GPT-2 whose tensor
    table is the case's (12 tensors a layer and 4 more; the embedding vocab x width fp32, the
    positions table positions x width), in 100MB shards unless told; `loadmodel.py` loads the
    directory last on its line and copies every parameter only with `--touch`."""
    case = values_of(_case("model-loading/safetensors-load/cases/gpt2-random"))
    r, calls = _standin_run(tmp_path, WL / "model-loading/safetensors-load/kit/mkmodel.py", tmp_path / "model")
    assert r.returncode == 0, r.stderr
    assert [c["call"] for c in calls] == ["manual_seed", "save_pretrained"] and calls[0]["seed"] == 1
    save = calls[1]
    cfg = save["config"]
    assert (save["path"], save["max_shard_size"]) == (str(tmp_path / "model"), "100MB")
    assert 12 * cfg["n_layer"] + 4 == len(case["shard"]) and cfg["n_embd"] % cfg["n_head"] == 0
    assert case["bytes"][0] == cfg["vocab_size"] * cfg["n_embd"] * 4 and cfg["n_positions"] * cfg["n_embd"] * 4 in case["bytes"]
    r, calls = _standin_run(tmp_path, WL / "model-loading/safetensors-load/kit/mkmodel.py", tmp_path / "model", "50MB")
    assert r.returncode == 0 and calls[1]["max_shard_size"] == "50MB", r.stderr
    for flag, out in (("--touch", "8\n"), ("--notouch", "")):
        r, calls = _standin_run(tmp_path, WL / "model-loading/safetensors-load/kit/loadmodel.py", flag, tmp_path / "model")
        assert (r.returncode, r.stdout) == (0, out), r.stderr
        assert [(c["call"], c["path"]) for c in calls] == [("from_pretrained", str(tmp_path / "model"))]


def test_safetensors_touch_copies_every_tensor_of_every_shard_in_file_order(tmp_path):
    """`safetensors-load/kit/touch.py DIR`: the shards in name order, each opened for torch, its
    tensors taken by their data offsets (the order of the case's `off` within a shard), never the
    header's key order; `ONE=1` first sets one thread."""
    case = values_of(_case("model-loading/safetensors-load/cases/gpt2-random"))
    for s in set(case["shard"]):
        offs = [o for o, k in zip(case["off"], case["shard"]) if k == s]
        assert offs == sorted(offs)
    d = tmp_path / "model"
    d.mkdir()
    for name, keys in (("model-00002-of-00002", ["z", "a"]), ("model-00001-of-00002", ["b", "c", "a"])):
        h = {"__metadata__": {"format": "pt"}}
        for k in reversed(keys):                         # the header lists them against file order
            i = keys.index(k)
            h[k] = {"dtype": "F32", "shape": [2], "data_offsets": [8 * i, 8 * i + 8]}
        b = json.dumps(h).encode()
        (d / f"{name}.safetensors").write_bytes(struct.pack("<Q", len(b)) + b + bytes(8 * len(keys)))
    (d / "config.json").write_text("{}")
    for env, threads in (({"ONE": "1"}, [("set_num_threads", 1)]), ({}, [])):
        r, calls = _standin_run(tmp_path, WL / "model-loading/safetensors-load/kit/touch.py", d, env=env)
        assert r.returncode == 0, r.stderr
        assert [(c["call"], c["n"]) for c in calls[:len(threads)]] == threads
        got = [(c["call"], os.path.basename(c["path"]), c.get("name", c.get("framework"))) for c in calls[len(threads):]]
        assert got == [("safe_open", "model-00001-of-00002.safetensors", "pt")] + [
            ("get_tensor", "model-00001-of-00002.safetensors", k) for k in ("b", "c", "a")] + [
            ("safe_open", "model-00002-of-00002.safetensors", "pt")] + [("get_tensor", "model-00002-of-00002.safetensors", k) for k in ("z", "a")]


def test_imagefolder_kit_writes_the_corpus_and_trains_over_it_as_the_case_says(tmp_path):
    """`file-per-sample/kit/mkcorpus.py ROOT N` (its README): JPEGs at quality 75 at
    train/{id div 1300:05}/img_{id:09}.jpg, sized from the encoder's bytes per pixel to near
    lognormal(110 KiB, 0.45); `train.py ROOT/train 16 2 2`: ImageFolder with the README's
    transforms, a seeded shuffling DataLoader with the case's batch and workers, dropping the
    last batch, so the steps are the case's samples // batch x epochs."""
    np = pytest.importorskip("numpy")
    case = values_of(_case("input-pipeline/map/file-per-sample/cases/imagefolder-jpeg"))
    n = 40
    r, calls = _standin_run(tmp_path, WL / "input-pipeline/map/file-per-sample/kit/mkcorpus.py", tmp_path / "c", n)
    assert r.returncode == 0, r.stderr
    assert {(c["format"], c["quality"]) for c in calls} == {("JPEG", 75)} and len(calls) == n + 1
    files = sorted(p.relative_to(tmp_path / "c").as_posix() for p in (tmp_path / "c").rglob("*") if p.is_file())
    assert files == [f"train/00000/img_{i:09}.jpg" for i in range(n)]
    ln = np.log([(tmp_path / "c" / f).stat().st_size for f in files])
    assert abs(ln.mean() - np.log(110 * 1024)) < 0.25 and 0.3 < ln.std() < 0.6, (np.exp(ln.mean()), ln.std())
    assert r.stdout.startswith("bytes per pixel ")
    r, calls = _standin_run(tmp_path, WL / "input-pipeline/map/file-per-sample/kit/train.py", tmp_path / "c/train", case["batch"],
                            case["workers"], 2)
    assert r.returncode == 0, r.stderr
    assert r.stdout == f"files {n} steps {n // case['batch'] * 2}\n" and case["steps"] == case["samples"] // case["batch"] * 2
    assert [c["call"] for c in calls] == ["manual_seed", "ImageFolder", "DataLoader"] and calls[0]["seed"] == 1
    assert (calls[1]["root"], calls[1]["classes"]) == (str(tmp_path / "c/train"), 1)
    assert calls[1]["transform"] == ["RandomResizedCrop(224,)", "RandomHorizontalFlip()", "ToTensor()"]
    dl = calls[2]
    assert (dl["batch_size"], dl["num_workers"], dl["shuffle"], dl["drop_last"], dl["samples"]) == (case["batch"], case["workers"], True, True, n)


@pytest.mark.parametrize("case", ["npy-8mib", "npy-140mib"])
def test_npy_kit_trains_over_the_corpus_as_the_case_says(tmp_path, case):
    """`npy-per-sample/kit/train.py ROOT/train BATCH 2 2 x|xy` (its README) over what
    `mkcorpus.py` wrote: every archive in the class directories, `np.load` of each in a seeded
    shuffling DataLoader with the case's batch and workers, dropping the last batch, so the steps
    are the case's samples // batch x epochs."""
    pytest.importorskip("numpy")
    p = values_of(_case(f"input-pipeline/map/npy-per-sample/cases/{case}"))
    n = 2 * p["batch"] + 1
    r = _run(WL / "input-pipeline/map/npy-per-sample/kit/mkcorpus.py", tmp_path / "c", n, 1 << 20, 0)
    assert r.returncode == 0, r.stderr
    assert p["steps"] == p["samples"] // p["batch"] * 2
    for members in ("x", "xy"):
        r, calls = _standin_run(tmp_path, WL / "input-pipeline/map/npy-per-sample/kit/train.py", tmp_path / "c/train", p["batch"],
                                p["workers"], 2, members)
        assert r.returncode == 0, r.stderr
        assert r.stdout == f"files {n} steps {n // p['batch'] * 2}\n"
        assert [c["call"] for c in calls] == ["manual_seed", "DataLoader"] and calls[0]["seed"] == 1
        dl = calls[1]
        assert (dl["batch_size"], dl["num_workers"], dl["shuffle"], dl["drop_last"], dl["samples"]) == (p["batch"], p["workers"], True, True, n)


def _fvecs(path, rows):
    """An .fvecs file of float32 rows (each row its dimension, then the floats)."""
    import numpy as np
    rows = np.asarray(rows, dtype="float32")
    a = np.empty((len(rows), rows.shape[1] + 1), dtype="int32")
    a[:, 0] = rows.shape[1]
    a[:, 1:] = rows.view("int32")
    a.tofile(path)


def test_faiss_kit_builds_searches_fits_and_faults_the_case_s_index(tmp_path):
    """`faiss-ivf-ondisk/kit/` as its README runs it, OUT relative to the caller: `mkindex.py`
    builds the case's `IVF1024,PQ32` index (trained on sift_learn, sift_base added in four
    contiguous id ranges, merged on disk into OUT/merged_index.ivfdata by an absolute name, so the
    search, run from OUT, finds it); `search.py --queries 20 --threads 1` makes the case's 20 calls
    of one query at nprobe 64; `params.py` records those parameters and the trace's reads of the
    index file; `faults.py` probes as the search did."""
    np = pytest.importorskip("numpy")
    case = values_of(_case("vector-search/faiss-ivf-ondisk/cases/sift1m-ivf1024-pq32"))
    rng = np.random.default_rng(1)
    (tmp_path / "sift").mkdir()
    _fvecs(tmp_path / "sift/sift_learn.fvecs", rng.random((50, 128)))
    _fvecs(tmp_path / "sift/sift_base.fvecs", rng.random((101, 128)))
    _fvecs(tmp_path / "sift/sift_query.fvecs", rng.random((400, 128)))        # enough to probe half of the lists (RC5)
    kit = WL / "vector-search/faiss-ivf-ondisk/kit"
    r, calls = _standin_run(tmp_path, kit / "mkindex.py", "sift", "out", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    (fac,) = _calls(calls, "index_factory")
    assert (fac["d"], fac["description"]) == (128, f"IVF{case['lists']},PQ{case['code_size']}")
    assert [c["shape"] for c in _calls(calls, "Index.train")] == [[50, 128]]
    assert [c["ids"] for c in _calls(calls, "Index.add_with_ids")] == [[0, 24], [25, 49], [50, 74], [75, 100]]
    (merge,) = _calls(calls, "merge_ondisk")
    assert merge["ivfdata"] == str(tmp_path / "out" / "merged_index.ivfdata")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["merged_index.ivfdata", "populated.index"]
    assert r.stderr == f"101 vectors, {case['lists']} lists, code_size {case['code_size']}\n"

    for batch, sizes in ((1, [1] * 20), (3, [3] * 6 + [2])):
        r, calls = _standin_run(tmp_path, kit / "search.py", "out", "sift/sift_query.fvecs", "--queries", case["calls"] * case["batch"],
                                "--threads", case["threads"], "--batch", batch, cwd=tmp_path)
        assert r.returncode == 0, r.stderr
        assert [c["n"] for c in _calls(calls, "omp_set_num_threads")] == [case["threads"]]
        assert [(c["path"], c["cwd"]) for c in _calls(calls, "read_index")] == [("populated.index", str(tmp_path / "out"))]
        s = _calls(calls, "Index.search")
        assert [c["n"] for c in s] == sizes and {(c["k"], c["nprobe"]) for c in s} == {(10, case["nprobe"])}

    (tmp_path / "trace.txt").write_text(
        f'9 1.0 read(5<{tmp_path}/out/populated.index>, "IwPQ"..., 8192) = 8192 <0.000010>\n'
        f'9 1.1 read(5<{tmp_path}/out/populated.index>, ""..., 516096) = 400 <0.000010>\n')
    r, calls = _standin_run(tmp_path, kit / "params.py", "out", "sift/sift_query.fvecs", "trace.txt", "a doc", "--queries", 20, "--threads", 1,
                            "--set", f"distance={case['distance']}", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    f = json.loads(r.stdout)
    p = values_of(f)
    assert (f["abstract"], f["doc"], set(p)) == ("faiss_ivf_ondisk", "a doc", set(case))
    same = ("threads", "calls", "batch", "nprobe", "lists", "code_size", "distance")
    assert {k: p[k] for k in same} == {k: case[k] for k in same}
    assert p["index_bytes"] == (tmp_path / "out/populated.index").stat().st_size and p["index_reads"] == [8192, 516096]
    assert (p["list_bytes"]["lognormal"]["min"], p["list_bytes"]["lognormal"]["max"]) == (0, case["code_size"] + 8)
    assert [(c["n"], c["k"]) for c in _calls(calls, "quantizer.search")] == [(400, case["nprobe"])]

    # search.py's own options of a call cut into slices: the reads planned are the lists the search probes (RC7)
    def fit(*args):
        r, _ = _standin_run(tmp_path, kit / "params.py", "out", "sift/sift_query.fvecs", "trace.txt", "a doc", *args, cwd=tmp_path)
        return r, {k: v for k, v in values_of(json.loads(r.stdout)).items() if k in ("threads", "batch", "calls")} if r.returncode == 0 else {}
    assert fit("--queries", 320, "--batch", 16, "--threads", 4)[1] == {"threads": 4, "batch": 4, "calls": 20}
    assert fit("--threads", 8)[1] == {"threads": 1, "batch": 1, "calls": 200}        # a call of one query is one slice
    r, got = fit("--queries", 1000, "--batch", 16, "--threads", 16)                  # the file has 400
    assert got == {"threads": 16, "batch": 1, "calls": 25} and r.stderr == ""
    r, got = fit("--queries", 40, "--batch", 16, "--threads", 4)
    assert got["calls"] == 3 and "the last of the 3 calls has 8 queries and is counted as 16" in r.stderr
    for args, why in ((("--batch", 20, "--threads", 8), "20 queries into 8 slices of unequal size"), (("--batch", 16), "--threads is needed with --batch above 1")):
        r, _ = fit(*args)
        assert r.returncode == 1 and why in r.stderr, r.stderr
    assert fit("--queries", 40, "--batch", 20, "--threads", 8, "--set", "threads=5", "--set", "batch=4")[1] == {"threads": 5, "batch": 4, "calls": 2}
    # one of the two by --set was taken for both, the threads' multiple again; both are the caller's
    r, _ = fit("--queries", 40, "--batch", 8, "--set", "threads=4")
    assert r.returncode == 1 and "--threads is needed with --batch above 1" in r.stderr, r.stdout
    assert fit("--queries", 40, "--batch", 8, "--set", "threads=4", "--set", "batch=2")[1] == {"threads": 4, "batch": 2, "calls": 5}
    # a call has no more queries than there are: 1,000 were counted for 40, and equal slices of 40 refused
    r, got = fit("--queries", 40, "--threads", 2, "--batch", 1000)
    assert got == {"threads": 2, "batch": 20, "calls": 1} and r.stderr == ""
    assert fit("--queries", 40, "--threads", 8, "--batch", 1001)[1] == {"threads": 8, "batch": 5, "calls": 1}

    r, calls = _standin_run(tmp_path, kit / "faults.py", "out", "sift/sift_query.fvecs", "--queries", 1, "--threads", 1, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == f"probes 64, distinct lists 64 of 1024, their bytes {64 * (case['code_size'] + 8)}"
    assert re.fullmatch(r"pages: resident before \d+, of the probed lists 1, resident after \d+, probed and not resident \d+, "
                        r"resident and not probed \d+", lines[1]) and len(lines) in (2, 3)
    assert [(c["n"], c["k"], c["nprobe"]) for c in _calls(calls, "Index.search")] == [(1, 10, 64)]
    assert [c["n"] for c in _calls(calls, "omp_set_num_threads")] == [1]


def test_faiss_kit_takes_an_index_behind_a_transform(tmp_path):
    """The kit run whole on an `OPQ…,IVF…,PQ…` index, whose IVF fields are behind the transform: nprobe reaches the
    search, and params.py and faults.py probe with the queries transformed (RC7)."""
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(1)
    (tmp_path / "sift").mkdir()
    for name, n in (("learn", 50), ("base", 101), ("query", 40)):
        _fvecs(tmp_path / f"sift/sift_{name}.fvecs", rng.random((n, 8)))
    (tmp_path / "trace.txt").write_text("")
    kit = WL / "vector-search/faiss-ivf-ondisk/kit"
    r, _ = _standin_run(tmp_path, kit / "mkindex.py", "sift", "out", "--factory", "OPQ4,IVF16,PQ4", cwd=tmp_path)
    assert r.returncode == 0 and r.stderr == "101 vectors, 16 lists, code_size 4\n", r.stderr
    r, calls = _standin_run(tmp_path, kit / "search.py", "out", "sift/sift_query.fvecs", "--queries", 3, "--nprobe", 5, cwd=tmp_path)
    assert r.returncode == 0 and [c["nprobe"] for c in _calls(calls, "Index.search")] == [5] * 3, r.stderr
    for script, args, n in (("params.py", ["trace.txt", "d"], 40), ("faults.py", ["--queries", 2], 2)):
        r, calls = _standin_run(tmp_path, kit / script, "out", "sift/sift_query.fvecs", *args, "--nprobe", 5, cwd=tmp_path)
        assert r.returncode == 0, r.stderr
        assert [c["n"] for c in _calls(calls, "VectorTransform.apply")] == [n] == [c["n"] for c in _calls(calls, "quantizer.search")]


def test_diskann_build_kit_converts_the_base_and_builds_as_the_case_says(tmp_path):
    """`diskann-build/kit/build.py` as its README runs it: `--fbin` writes the fvecs rows as an
    .fbin; a build of the base into INDEX_DIR (made) asks for the case's graph degree, build list
    and build memory, l2, fp32, a thread per CPU unless told."""
    np = pytest.importorskip("numpy")
    doc = _case("vector-search/diskann-build/cases/sift1m-13-shards")["doc"]
    rows = np.arange(40, dtype="float32").reshape(10, 4) / 8
    _fvecs(tmp_path / "base.fvecs", rows)
    build = WL / "vector-search/diskann-build/kit/build.py"
    r, calls = _standin_run(tmp_path, build, "--fbin", tmp_path / "base.fvecs", tmp_path / "base.fbin")
    assert r.returncode == 0, r.stderr
    assert [(c["call"], c["shape"], c["dtype"]) for c in calls] == [("vectors_to_file", [10, 4], "float32")]
    b = (tmp_path / "base.fbin").read_bytes()
    assert struct.unpack("<II", b[:8]) == (10, 4) and np.frombuffer(b[8:], dtype="float32").reshape(10, 4).tolist() == rows.tolist()
    for extra, threads in (([], os.cpu_count()), (["--threads", "20"], 20)):
        r, calls = _standin_run(tmp_path, build, tmp_path / "base.fbin", tmp_path / "index", *extra)
        assert r.returncode == 0, r.stderr
        (c,) = calls
        assert (tmp_path / "index").is_dir() and c["call"] == "build_disk_index"
        assert (c["data"], c["index_directory"], c["distance_metric"], c["num_threads"]) == (
            str(tmp_path / "base.fbin"), str(tmp_path / "index"), "l2", threads)
        assert f"degree {c['graph_degree']}," in doc and f"build list {c['complexity']}," in doc
        assert f"(build memory {c['build_memory_maximum']} GB)" in doc
        assert c["search_memory_maximum"] == 0.03 and "float32" in c["vector_dtype"]


@pytest.fixture
def standins_imported(monkeypatch, tmp_path):
    """The stand-ins importable in this process for one test (their log in `tmp_path`), and gone
    from `sys.modules` after it."""
    before = set(sys.modules)
    monkeypatch.syspath_prepend(str(STANDINS))
    monkeypatch.setenv("AEIOU_STANDIN_LOG", str(tmp_path / "standin.log"))
    yield tmp_path / "standin.log"
    for name in set(sys.modules) - before:
        del sys.modules[name]


def test_diskann_search_kit_marks_every_query_and_searches_as_the_case_says(monkeypatch, tmp_path, standins_imported):
    """`diskann-search/kit/search.py` as its README runs it (in this process, `os.stat` watched):
    the case's beam 4 and search list 100, the node cache and its mechanism passed through, and
    without `--batch` a `stat` of hops.py's mark before every query; `--batch` is one call over the
    threads and no mark."""
    import runpy
    np = pytest.importorskip("numpy")
    import standin
    case = _case("vector-search/diskann-search/cases/sift1m-cache")
    assert "search list 100, beam 4," in case["doc"] and values_of(case)["beam"] == 4
    q = tmp_path / "query.fbin"
    q.write_bytes(struct.pack("<II", 5, 4) + np.arange(20, dtype="float32").tobytes())
    stat = os.stat

    def watched(path, *a, **kw):
        if path == "/aeiou-query-mark":
            standin.record("stat", path=path)
        return stat(path, *a, **kw)
    monkeypatch.setattr(os, "stat", watched)
    script = str(WL / "vector-search/diskann-search/kit/search.py")
    for extra in (["--cache", "10000", "--cache-mechanism", "2"], ["--batch"]):
        standins_imported.unlink(missing_ok=True)
        monkeypatch.setattr(sys, "argv", [script, str(tmp_path / "index"), str(q), "--queries", "3", "--threads", "2", *extra])
        runpy.run_path(script, run_name="__main__")
        calls = [json.loads(line) for line in standins_imported.read_text().splitlines()]
        assert [c["call"] for c in calls[:2]] == ["vectors_from_file", "StaticDiskIndex"]
        ix = calls[1]
        assert (ix["index_directory"], ix["num_threads"], ix["distance_metric"], ix["dimensions"]) == (str(tmp_path / "index"), 2, "l2", 4)
        assert "float32" in ix["vector_dtype"]
        if extra[0] == "--batch":
            assert (ix["num_nodes_to_cache"], ix["cache_mechanism"]) == (0, 0)
            assert [(c["call"], c["shape"], c["k"], c["complexity"], c["threads"], c["beam"]) for c in calls[2:]] == [
                ("batch_search", [3, 4], 10, 100, 2, 4)]
        else:
            assert (ix["num_nodes_to_cache"], ix["cache_mechanism"]) == (10000, 2)
            assert [c["call"] for c in calls[2:]] == ["stat", "search"] * 3
            assert {(c["dim"], c["k"], c["complexity"], c["beam"]) for c in calls[3::2]} == {(4, 10, 100, 4)}


def _preq(t, h, api=0.5, model="m"):
    return {"t": t, "hash_ids": h, "api_time": api, "model": model}


# One session for `prefix_source.py`: sub-agent groups A (0), B (1), C (2) with D (3) nested in it,
# and E (4); the main agent sends during A, B, and E.
PREFIX_SESSION = [
    _preq(0, [1, 2, 3]), _preq(1, [1, 2, 3, 4]),
    {"type": "subagent", "requests": [_preq(2, [1, 2, 3, 9], 1), _preq(2.5, [1, 2, 3, 9, 10])]},
    {"type": "subagent", "requests": [_preq(2.6, [1, 2, 3, 9, 77], 0.2)]},
    _preq(2.7, [1, 2, 3, 4, 9], 0.1), _preq(2.9, [1, 2, 3, 9, 10, 5], 0.1),
    {"type": "subagent", "requests": [
        _preq(5, [1, 2, 3, 9, 77, 11], 0.1),
        {"type": "subagent", "requests": [_preq(5.5, [1, 2, 3, 9, 77, 11, 12], 0.1)]},
        _preq(5.7, [1, 2, 3, 9, 77, 11, 12, 13], 0.1)]},
    _preq(6, [1, 2, 3], 0.1, "m2"),
    {"type": "subagent", "requests": [_preq(7, [1, 2, 3, 4, 9, 8], 1), _preq(7.5, [60, 61, 62], 0.1)]},
    _preq(7.2, [60, 61], 0.1),
]


def test_prefix_source_credits_a_shared_prefix_to_own_ancestor_finished_and_concurrent_in_layers(monkeypatch, tmp_path):
    """`prefix_source.py`: a request's blocks walked down the prefix tree of the earlier requests of
    its session and model, what it shares credited to its own agent, then what an ancestor adds
    (sent before this branch was spawned), then a branch that had finished, then one running beside
    it; an ancestor's request sent after the spawn is concurrent; another model shares nothing."""
    ps = _kit(monkeypatch, "prefix_source")
    p = tmp_path / "traces.jsonl"
    p.write_text(json.dumps({"requests": PREFIX_SESSION}) + "\n" + json.dumps({"requests": [_preq(0, [1, 2])]}) + "\n")
    rows, T = ps.measure(p, 1)
    assert [(r.group, r.t, r.own, r.ancestor, r.finished, r.concurrent) for r in rows] == [
        (-1, 0, 0, 0, 0, 0), (-1, 1, 3, 0, 0, 0),
        (0, 2, 0, 3, 0, 0),            # A opens with what the main agent sent before it was spawned
        (0, 2.5, 4, 0, 0, 0),
        (1, 2.6, 0, 3, 0, 1),          # B: one block more from A, still running
        (-1, 2.7, 4, 0, 0, 0),
        (-1, 2.9, 3, 0, 1, 1),         # the main agent: B had finished, A had not
        (2, 5, 0, 4, 1, 0),            # C: the main agent's, then one block of B's, finished before C began
        (3, 5.5, 0, 6, 0, 0),          # D, nested in C: C is its ancestor
        (2, 5.7, 6, 0, 0, 1),          # C again: its nested group ran beside it
        (-1, 6, 0, 0, 0, 0),           # another model
        (4, 7, 0, 5, 0, 0),
        (-1, 7.2, 0, 0, 0, 0),
        (4, 7.5, 0, 0, 0, 2)]          # E: what the main agent sent after spawning it
    assert [r.first for r in rows if r.group >= 0] == [True, False, True, True, True, False, True, False]
    assert (T["sessions"], T["sessions_with_subagents"], T["groups"], T["top_groups"], T["top_groups_main_sent_during"]) == (1, 1, 5, 4, 3)
    assert (T["main", "requests"], T["main", "blocks"], T["main", "own"], T["main", "req_nothing_shared"]) == (6, 23, 10, 3)
    assert (T["sub", "ancestor"], T["sub", "finished"], T["sub", "concurrent"], T["sub", "req_concurrent"], T["sub", "req_concurrent_only"]) == (21, 1, 4, 3, 1)
    assert ps.measure(p)[1]["sessions"] == 2
    # an enclosing agent that sent the prefix's start before the spawn and the whole after it is both: what it had sent
    # is the ancestor's, and only the rest a concurrent branch's (RC4: the whole was the concurrent one's)
    both = [_preq(0, [1, 2, 3]), {"type": "subagent", "requests": [_preq(1, [7]), _preq(3, [1, 2, 3, 4, 5, 6])]}, _preq(2, [1, 2, 3, 4, 5])]
    q = tmp_path / "both.jsonl"
    q.write_text(json.dumps({"requests": both}) + "\n")
    r = ps.measure(q)[0][-1]
    assert (r.own, r.ancestor, r.finished, r.concurrent) == (0, 3, 0, 2)
    out = _run(KV / "prefix_source.py", p)
    assert out.returncode == 0, out.stderr
    assert "('sub', 'concurrent') 4" in out.stdout and "sessions 2" in out.stdout
    assert "sub first-of-group n 1 blocks added 1 " in out.stdout and "sub later n 2 blocks added 3 " in out.stdout
    assert "main later n 1 blocks added 1 " in out.stdout
    assert _run(KV / "prefix_source.py").returncode == 2


def test_read_delay_sleeps_once_before_the_first_read_of_a_file_under_a_root(tmp_path):
    """kit/read_delay.c: one sleep a file opened under a root, before its first read; none
    for a file elsewhere, for a second read, or with no delay set; the count logged at exit."""
    so = tmp_path / "read_delay.so"
    subprocess.run(["cc", "-O2", "-Wall", "-Werror", "-shared", "-fPIC", "-o", str(so), str(KV / "read_delay.c")], check=True)
    root, other = tmp_path / "g3", tmp_path / "g3x"       # a root is a directory, not a prefix of a name
    for d in (root, other):
        d.mkdir()
        (d / "a").write_bytes(b"chunk")
    code = ("import os, sys, time\n"
            "for p in sys.argv[1:]:\n"
            "    t = time.monotonic(); fd = os.open(p, os.O_RDONLY); a = os.read(fd, 2); m = time.monotonic()\n"
            "    b = os.read(fd, 9); os.close(fd); print(a + b, round(m - t, 3), round(time.monotonic() - m, 3))\n")

    def run(ms, *paths):
        env = {**os.environ, "LD_PRELOAD": str(so), "READ_DELAY_ROOTS": f"/nowhere:{root}", "READ_DELAY_LOG": str(tmp_path / "log")}
        if ms is not None:
            env["READ_DELAY_MS"] = str(ms)
        out = subprocess.run([sys.executable, "-c", code, *map(str, paths)], capture_output=True, text=True, env=env)
        assert out.returncode == 0, out.stderr
        return [(l.split()[0], float(l.split()[1]), float(l.split()[2])) for l in out.stdout.splitlines()]

    (d1, first, second), (d2, f2, _), (d3, f3, _) = run(200, root / "a", root / "a", other / "a")
    assert d1 == d2 == d3 == "b'chunk'"
    assert first >= 0.2 and f2 >= 0.2 and second < 0.1 and f3 < 0.1
    assert re.fullmatch(r"pid \d+ files 2 slept_ns 400000000\n", (tmp_path / "log").read_text())
    assert all(f < 0.1 for _, f, _ in run(None, root / "a") + run(0, root / "a"))
    assert (tmp_path / "log").read_text().count("\n") == 1      # nothing delayed, nothing logged
    # a root given with a slash at its end is the same root, and a delay that met no file says so (RC5: neither did)
    root = f"{root}//"
    ((_, first, _),) = run(200, tmp_path / "g3" / "a")
    assert first >= 0.2
    run(200, other / "a")
    root = "/"
    ((_, first, _),) = run(200, other / "a")
    assert first >= 0.2
    logged = [int(x.split()[3]) for x in (tmp_path / "log").read_text().splitlines()[1:]]
    assert logged[:2] == [1, 0] and logged[2] >= 1, logged
    root = tmp_path / "g3"
    # a file written and closed unread leaves no delay to what next has its descriptor, a pipe or a socket (RC4)
    code = ("import os, sys, time\n"
            "fd = os.open(sys.argv[1], os.O_WRONLY); os.write(fd, b'x'); os.close(fd)\n"
            "r, w = os.pipe(); assert r == fd; os.write(w, b'y')\n"
            "t = time.monotonic(); os.read(r, 1); print('pipe', round(time.monotonic() - t, 3), 0)\n")
    ((_, piped, _),) = run(200, root / "a")
    assert piped < 0.1


def test_two_servers_merge_joins_the_servers_calls_on_their_directories_into_one_timeline(monkeypatch, tmp_path):
    """`two_servers.py merge`: the calls of two traced LMCache servers on the directories under test,
    in time order, each file a short key by first appearance and each directory by its name, strace's
    split lines (`<unfinished ...>`, `resumed`) joined at the time the call began, the scenario's
    steps between them, and the counts by directory, step, server, call, and outcome."""
    ts = _kit(monkeypatch, "two_servers")
    k1, k2 = "m@0x01@0@" + "a" * 8, "m@0x01@0@" + "b" * 8
    (tmp_path / "cap-a").mkdir(), (tmp_path / "cap-b").mkdir()
    (tmp_path / "cap-a" / "trace.txt").write_text(
        f'7 10.100000 stat("/x/d4/{k1}.data",  <unfinished ...>\n'
        '8 10.150000 mmap(NULL, 8192) = 0x7 <0.000001>\n'
        '7 10.200000 <... stat resumed>0x7ffd) = -1 ENOENT (No such file or directory) <0.1>\n'
        f'7 10.300000 openat(AT_FDCWD, "/x/d4/{k1}.tmp", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 5</x/d4/{k1}.tmp> <0.1>\n'
        f'7 10.400000 write(5</x/d4/{k1}.tmp>, ""..., 4096) = 4096 <0.1>\n'
        f'7 10.450000 close(5</x/d4/{k1}.tmp>) = 0 <0.1>\n'
        f'7 10.500000 rename("/x/d4/{k1}.tmp", "/x/d4/{k1}.data") = 0 <0.1>\n'
        f'7 13.000000 unlink("/x/d4/{k1}.data") = 0 <0.1>\n')
    (tmp_path / "cap-b" / "trace.txt").write_text(
        f'9 12.000000 stat("/x/d3b/{k2}.data", 0x7) = -1 ENOENT (No such file or directory) <0.1>\n'
        f'9 12.100000 stat("/x/d4/{k1}.data", {{st_mode=S_IFREG|0644, st_size=4096, ...}}) = 0 <0.1>\n'
        f'9 12.200000 openat(AT_FDCWD, "/x/d4/{k1}.data", O_RDONLY) = 6</x/d4/{k1}.data> <0.1>\n'
        f'9 12.300000 read(6</x/d4/{k1}.data>, ""..., 4096) = 4096 <0.1>\n'
        f'9 14.000000 unlink("/x/d4/{k1}.data") = -1 ENOENT (No such file or directory) <0.1>\n')
    (tmp_path / "scenario.log").write_text("10.000 STEP 1 P1 to A\n10.050 store P1 -> 8000 prompt 9 cached None 0.1s\n11.500 STEP 2 P1 to B\n")
    counts = ts.merge(tmp_path, ["d4", "d3b"])
    assert (tmp_path / "merged.txt").read_text().splitlines() == [
        "10.000 ---- 1 P1 to A",
        "10.100 A stat       d4/k00 = ENOENT",
        "10.300 A openat     d4/k00.tmp O_WRONLY|O_CREAT|O_TRUNC = 5",
        "10.400 A write      d4/k00.tmp = 4096",
        "10.500 A rename     d4/k00.tmp d4/k00 = 0",
        "11.500 ---- 2 P1 to B",
        "12.000 B stat       d3b/k01 = ENOENT",
        "12.100 B stat       d4/k00 = 0",
        "12.200 B openat     d4/k00 O_RDONLY = 6",
        "12.300 B read       d4/k00 = 4096",
        "13.000 A unlink     d4/k00 = 0",
        "14.000 B unlink     d4/k00 = ENOENT"]
    assert counts[("d4", "1", "A", "stat", "ENOENT")] == 1 and counts[("d4", "2", "B", "openat:r", "ok")] == 1
    assert counts[("d4", "2", "B", "unlink", "ENOENT")] == 1 and counts[("d3b", "2", "B", "stat", "ENOENT")] == 1
    assert sum(counts.values()) == 10


def test_two_servers_merge_reads_the_padded_ids_of_a_container(monkeypatch, tmp_path):
    """strace pads a process id to five columns, so a container's small ids stand before several spaces: every call was
    passed over, and the merge ended well with none (RC8). A trace none of whose lines is a call is refused, and so is a
    merge that finds no call on the directories named."""
    ts = _kit(monkeypatch, "two_servers")
    for d in ("cap-a", "cap-b"):
        (tmp_path / d).mkdir()
    (tmp_path / "scenario.log").write_text("10.000 STEP 1 P1 to A\n")
    calls = ['{} 10.100000 stat("/x/d4/k.data",  <unfinished ...>', '{} 10.150000 stat("/x/d4/j.data", 0x7) = 0 <0.1>',
             '{} 10.200000 <... stat resumed>0x7ffd) = -1 ENOENT (No such file or directory) <0.1>']
    out = []
    for ids in ("12345 12346 12345", "15    16    15   "):
        ids = [ids[i:i + 6].rstrip() + " " * (6 - len(ids[i:i + 6].rstrip())) for i in (0, 6, 12)]
        (tmp_path / "cap-a" / "trace.txt").write_text("".join(c.format(i[:-1]) + "\n" for c, i in zip(calls, ids)))
        (tmp_path / "cap-b" / "trace.txt").write_text("")                   # a server that made no call
        out.append((ts.merge(tmp_path, ["d4"]), (tmp_path / "merged.txt").read_text()))
    assert out[0] == out[1] and out[0][0] == {("d4", "1", "A", "stat", "ENOENT"): 1, ("d4", "1", "A", "stat", "ok"): 1}
    (tmp_path / "merged.txt").unlink()
    with pytest.raises(SystemExit, match="no call on a directory named d5"):
        ts.merge(tmp_path, ["d5"])
    (tmp_path / "cap-b" / "trace.txt").write_text('10:00:01 stat("/x/d4/k.data", 0x7) = 0\n')     # strace -t, no -f
    with pytest.raises(SystemExit, match="cap-b/trace.txt: no line of it is a call"):
        ts.merge(tmp_path, ["d4"])
    assert not (tmp_path / "merged.txt").exists()


def _two_servers_fake(monkeypatch, ts):
    """`two_servers`'s engines faked: each request answered with its usage, every sleep at once, the clock fixed;
    returns the list each request appends to, (engine's port, prompt's tag, the prompt's words)."""
    sent = []

    class Answer(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def urlopen(req, timeout):
        body = json.loads(req.data)
        assert req.full_url.endswith("/v1/completions") and timeout == 600 and body["max_tokens"] == 1
        sent.append((req.full_url.split(":")[2][:4], body["prompt"]))
        return Answer(json.dumps({"usage": {"prompt_tokens": 2450, "prompt_tokens_details": {"cached_tokens": 2304}}}).encode())
    monkeypatch.setattr(ts.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(ts.time, "sleep", lambda s: None)
    monkeypatch.setattr(ts.time, "time", lambda: 100.0)
    return sent


def test_two_servers_scenarios_send_each_step_s_prompts_to_its_engines(monkeypatch, capsys):
    """`two_servers.py scenario 1|2`: each step's line, then its prompts sent to the engine it names (8000 A,
    8001 B), a prompt the same for a tag in every run, `both` to the two engines at once, the fillers by
    their own tags; each answer printed with its note, its prompt tokens, and those cached."""
    ts = _kit(monkeypatch, "two_servers")
    assert ts.prompt("P1") == ts.prompt("P1") != ts.prompt("P2") and len(ts.prompt("P1").split()) == 500
    tags = {ts.prompt(t): t for t in ["P1", "P2"] + ["F%s%d" % (w, i) for w in "AB" for i in range(12)]}
    for run, steps, fills in ((1, 8, {"8000": 8, "8001": 10}), (2, 8, {"8001": 10, "8000": 12})):
        sent = _two_servers_fake(monkeypatch, ts)
        ts.scenario(run)
        out = capsys.readouterr().out.splitlines()
        assert [l.split(" ", 2)[2] for l in out if " STEP " in l][-1] == "end"
        assert sum(" STEP " in l for l in out) == steps + 1
        got = [(port, tags[p]) for port, p in sent]
        assert got[:1] == [("8000", "P1")] and sorted(got[1:3]) == [("8000", "P2"), ("8001", "P2")] and got[3] == ("8001", "P1")
        for port, n in fills.items():
            assert [t for q, t in got if q == port and t.startswith("F")] == ["F%s%d" % ("A" if port == "8000" else "B", i) for i in range(n)]
        assert got[-1] == (("8000", "P1") if run == 1 else ("8000", "P2"))
        assert "100.000 store P1 -> 8000 prompt 2450 cached 2304 0.00s" in out
        assert sum(" both P2 -> " in l for l in out) == 2 and sum(" fill " in l for l in out) == sum(fills.values())


def test_two_servers_scenario_ends_when_one_of_two_requests_at_once_fails(monkeypatch, capsys):
    """The two engines asked at once are asked by threads, whose failure ended the thread alone: the scenario went on, a
    step short, and exited 0 (RC5)."""
    ts = _kit(monkeypatch, "two_servers")
    sent = _two_servers_fake(monkeypatch, ts)
    answers = ts.urllib.request.urlopen

    def urlopen(req, timeout):
        if req.full_url.startswith(ts.B):
            raise OSError("connection refused")
        return answers(req, timeout)
    monkeypatch.setattr(ts.urllib.request, "urlopen", urlopen)
    with pytest.raises(SystemExit, match="two_servers.py: P2 to http://localhost:8001: connection refused"):
        ts.scenario(1)
    assert len(sent) == 2 and "STEP 3" not in capsys.readouterr().out


def test_two_servers_command_line_runs_a_scenario_or_a_merge_or_says_its_usage(monkeypatch, tmp_path, capsys):
    """`two_servers.py`: `scenario 1|2` runs that scenario, `merge DIR NAME...` prints its counts a line each,
    and anything else exits with its usage."""
    ts = _kit(monkeypatch, "two_servers")
    path = str(KV / "two_servers.py")
    sent = _two_servers_fake(monkeypatch, ts)
    monkeypatch.setattr(urllib.request, "urlopen", ts.urllib.request.urlopen)
    monkeypatch.setattr(time, "sleep", ts.time.sleep)
    monkeypatch.setattr(time, "time", ts.time.time)
    monkeypatch.setattr(sys, "argv", [path, "scenario", "2"])
    runpy.run_path(path, run_name="__main__")
    assert len(sent) == 1 + 2 + 1 + 10 + 1 + 12 + 1 + 1
    capsys.readouterr()
    for d in ("cap-a", "cap-b"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "trace.txt").write_text(f'7 10.1 stat("/x/d4/{d}.data", 0x7) = -1 ENOENT (No such file or directory) <0.1>\n')
    (tmp_path / "scenario.log").write_text("10.000 STEP 1 P1 to A\n")
    monkeypatch.setattr(sys, "argv", [path, "merge", str(tmp_path), "d4"])
    runpy.run_path(path, run_name="__main__")
    assert capsys.readouterr().out.splitlines() == ["d4 1 A stat ENOENT 1", "d4 1 B stat ENOENT 1"]
    for argv in ([path], [path, "scenario", "3"], [path, "merge", str(tmp_path)]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit, match="usage: two_servers.py scenario 1[|]2 [|] merge DIR NAME"):
            runpy.run_path(path, run_name="__main__")


# --- cc_timing.py: an agentic coding tool's own transcripts, timings only ------------------------

def _cc(t, typ, **kw):
    """One transcript line: its type and an ISO timestamp t seconds past a fixed instant."""
    d = {"type": typ, "timestamp": "2026-12-03T10:%02d:%06.3fZ" % divmod(t, 60), "isSidechain": False}
    d.update(kw)
    return json.dumps(d)


def _asst(t, mid, stop, tools=(), text="SECRET-BETA"):
    blocks = [{"type": "text", "text": text}] + [{"type": "tool_use", "id": i, "name": n, "input": {"command": "SECRET-CMD"}} for i, n in tools]
    return _cc(t, "assistant", message={"id": mid, "role": "assistant", "stop_reason": stop, "content": blocks})


def _result(t, uid, source="config"):
    return _cc(t, "user", message={"role": "user", "content": [{"type": "tool_result", "tool_use_id": uid, "content": "SECRET-GAMMA"}]},
               permissionDecision={"decision": "accept", "source": source})


def _human(t, source="typed", origin="human"):
    return _cc(t, "user", message={"role": "user", "content": "SECRET-ALPHA"}, promptSource=source, turnOrigin=origin)


CC_SESSION = [
    _human(0), _asst(2, "m1", "tool_use", [("u1", "Bash")]), _result(2.5, "u1"),
    _asst(4, "m2", "tool_use", [("u2", "mcp__home-secret__thing")]), _result(5, "u2"),
    _asst(6, "m3", "tool_use", [("u3", "AskUserQuestion")]), _result(36, "u3"),
    _asst(40, "m4", "end_turn"), _cc(40, "system", subtype="turn_duration", durationMs=40000),
    _human(140), _asst(145, "m5", "end_turn"),
    _human(150, "system", "task_notification"), _asst(155, "m6", "end_turn"),
    _human(156, "queued"), _asst(160, "m7", "end_turn"),
    json.dumps({"type": "assistant", "timestamp": "2026-12-03T10:00:01.000Z", "isSidechain": True,
                "message": {"id": "s1", "stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "u9", "name": "Read"}]}}),
    "not json",
]


def test_cc_timing_separates_think_time_tool_time_and_steps_of_a_human_turn(monkeypatch, tmp_path):
    """`cc_timing.measure`: think time only after an answer (`end_turn`) to a typed input, never to one
    queued while the agent worked; tool time per tool, an MCP server's tools as `mcp`, a question the
    agent asks the human apart as human time inside a turn; model requests per human turn, a turn
    the tool's own notification starts ending the human's; sub-agents' lines and bad lines skipped."""
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "a.jsonl").write_text("\n".join(CC_SESSION) + "\n")
    cc = _kit(monkeypatch, "cc_timing")
    m = cc.measure(cc.transcripts([tmp_path]))
    assert m["sessions"] == 1 and m["human_inputs"] == 3 and m["queued"] == 1
    assert m["think_s"] == [100.0]
    assert m["tool_s_by_tool"] == {"Bash": [0.5], "mcp": [1.0]}
    assert m["human_in_turn_s"] == [30.0]
    assert m["steps_per_turn"] == [4, 1, 1]
    assert m["turn_s"] == [40.0]
    assert sorted(m["request_s"]) == [1.0, 1.5, 2.0, 4.0, 4.0, 5.0, 5.0]


def test_cc_timing_gives_one_think_time_an_answer(monkeypatch, tmp_path):
    """A second input typed before any reply to the first (it was taken back, or stopped) is no think time after the
    answer both follow: it was counted from that answer again (RC5)."""
    (tmp_path / "a.jsonl").write_text("\n".join([_human(0), _asst(10, "m1", "end_turn"), _human(30), _human(100), _asst(110, "m2", "end_turn"), _human(115)]) + "\n")
    cc = _kit(monkeypatch, "cc_timing")
    m = cc.measure(cc.transcripts([tmp_path]))
    assert m["think_s"] == [20.0, 5.0] and m["human_inputs"] == 4


def test_cc_timing_counts_a_turn_over_a_compaction(monkeypatch, tmp_path):
    """A compaction's summary is no input: where it repeats the `turnOrigin` of the turn it stands in, it ended the turn and
    the requests after it were counted nowhere (RC8). With an origin or without, a turn has the same requests."""
    cc = _kit(monkeypatch, "cc_timing")
    summary = lambda t, **kw: _cc(t, "user", message={"role": "user", "content": "SECRET"}, isCompactSummary=True, **kw)
    got = []
    for name, extra in (("none", []), ("plain", [summary(5)]), ("human", [summary(5, turnOrigin="human")]), ("peer", [summary(5, turnOrigin="peer")])):
        p = tmp_path / (name + ".jsonl")
        p.write_text("\n".join([_human(0), _asst(2, "m1", "tool_use", [("u1", "Bash")]), _result(4, "u1"), *extra,
                                _asst(8, "m2", "tool_use", [("u2", "Bash")]), _result(9, "u2"), _asst(10, "m3", "end_turn"),
                                *([summary(12, turnOrigin="human")] if extra else []), _human(30), _asst(31, "m4", "end_turn"),
                                _human(40, "system", "task_notification"), _asst(41, "m5", "tool_use"), *([summary(42, turnOrigin="task_notification")] if extra else []),
                                _asst(43, "m6", "end_turn")]) + "\n")
        m = cc.measure([p])
        got.append((m["steps_per_turn"], m["think_s"], m["human_inputs"]))
    assert got == [([3, 1], [20.0], 2)] * 4


def test_cc_timing_writes_aggregates_and_nothing_of_what_was_said(tmp_path):
    """The command's file holds counts, quantiles, and log-spaced histograms: no text, command, or
    MCP server's name from the transcripts."""
    (tmp_path / "a.jsonl").write_text("\n".join(CC_SESSION) + "\n")
    out = tmp_path / "cc.timing.json"
    r = subprocess.run([sys.executable, str(KV / "cc_timing.py"), str(tmp_path), "-o", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = out.read_text() + r.stdout + r.stderr
    assert "SECRET" not in text and "home-secret" not in text
    d = json.loads(out.read_text())
    assert d["cc_timing"] == 1 and d["sessions"] == 1 and d["human_inputs"] == 3
    assert d["think_s"]["n"] == 1 and d["think_s"]["quantiles"]["0.5"] == 100.0
    assert d["tool_s"]["n"] == 2 and set(d["tool_s_by_tool"]) == {"Bash", "mcp"}
    assert sum(d["tool_s"]["log_hist"].values()) == 2
    assert d["steps_per_turn"]["quantiles"]["1.0"] == 4


def test_cc_timing_counts_the_sessions_and_not_the_sub_agents_files(monkeypatch, tmp_path):
    """A sub-agent's transcript of its own also holds lines with a time and no `isSidechain` (`api-request`), and was counted a
    session (RC10). One is a file with a message of a main agent's, wherever a tool's version puts a sub-agent's."""
    side = [json.dumps(dict(json.loads(x), isSidechain=True)) for x in CC_SESSION[:-1]]
    bare = lambda typ: json.dumps({"type": typ, "timestamp": "2026-12-03T10:00:03.000Z"})
    for name, lines in (("s.jsonl", [bare("api-request"), *CC_SESSION]),           # its sub-agents' lines within it, and a resumed session's all in it
                        ("s/subagents/agent-1.jsonl", [*side, bare("api-request"), bare("api-request-shape")]),
                        ("agent-2.jsonl", side), ("empty.jsonl", []), ("none.jsonl", [bare("queue-operation")]),
                        ("compacted.jsonl", [_cc(1, "user", message={"content": "SECRET"}, isCompactSummary=True), _asst(3, "c1", "end_turn")])):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("".join(x + "\n" for x in lines))
    cc = _kit(monkeypatch, "cc_timing")
    m = cc.measure(cc.transcripts([tmp_path]))
    assert m["sessions"] == 2 and m["human_inputs"] == 3, m


def test_cc_timing_refuses_a_path_that_is_not_there(tmp_path):
    r = subprocess.run([sys.executable, str(KV / "cc_timing.py"), str(tmp_path / "none"), "-o", str(tmp_path / "o.json")],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "no such file or directory" in r.stderr


# --- the IO500 kit (workloads/benchmarks/io500/kit) ------------------------------------------------

IO500_KIT = ROOT / "workloads" / "benchmarks" / "io500" / "kit" / "io500_counts.py"

# the lines of IO500's result files the helper reads, as IOR e4e4578 and mdtest e4e4578 print them
# (ior.c 1932, ior-output.c; mdtest.c 2668's "%d tasks, %llu files" at its start, the configured
# count, and 1478's CSV row "all,ITEMS", the count the phase ran)
IOR_EASY_WRITE = """IOR-4.1.0+dev: MPI Coordinated Test of Parallel I/O
access              : file-per-process
tasks               : 4
xfersize            : 2 MiB
blocksize           : 32 MiB
stonewalling pairs accessed min: 11 max: 16 -- min data: 0.0 GiB mean data: 0.0 GiB time: 1.0s
write     2989.19    1507.90    0.002653    32768      2048.00    0.000148   0.042443   0.000211   0.042821   0
"""
IOR_HARD_WRITE = """access              : single-shared-file
segments            : 100000
tasks               : 4
xfersize            : 47008 bytes
blocksize           : 47008 bytes
stonewalling pairs accessed min: 990 max: 1000 -- min data: 0.0 GiB mean data: 0.0 GiB time: 1.0s
"""


def _csv(items):
    return "rank,items,rate-File creation,time-File creation\nall,%d,2.0e+05,1.9e-02\n0,,8.8e+04,1.1e-02\n" % items


def _results(d, files):
    d.mkdir()
    for name, text in files.items():
        (d / name).write_text(text)
    return d


def _counts(tmp_path, res, *extra):
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(IO500_KIT), str(res), "-o", str(out), *extra], capture_output=True, text=True)
    return r, out


def test_io500_counts_writes_each_phases_parameters_from_its_result_files(tmp_path):
    """Every rank goes on to the largest count any reached (F5, stonewalling's wear-out): IOR's
    `max`, and mdtest's count from a later phase, its files over its tasks."""
    res = _results(tmp_path / "results", {
        "ior-easy-write.txt": IOR_EASY_WRITE, "ior-hard-write.txt": IOR_HARD_WRITE,
        "mdtest-easy-write.txt": "4 tasks, 400000 files\n", "mdtest-easy-write.csv": _csv(950),
        "mdtest-easy-stat.txt": "4 tasks, 400000 files\n", "mdtest-easy-stat.csv": _csv(950),
        "mdtest-hard-write.txt": "4 tasks, 4000 files\n", "mdtest-hard-write.csv": _csv(1000)})
    r, out = _counts(tmp_path, res)
    assert r.returncode == 0, r.stderr
    p = {f.name: json.loads(f.read_text()) for f in out.iterdir()}
    assert sorted(p) == ["ior_easy.params.json", "ior_hard.params.json", "mdtest_easy.params.json", "mdtest_hard.params.json"]
    assert values_of(p["ior_easy.params.json"]) == {"transfers": 16, "xfer": 2 << 20}
    assert values_of(p["ior_hard.params.json"]) == {"segments": 1000}
    assert values_of(p["mdtest_easy.params.json"]) == {"items": 950}
    assert values_of(p["mdtest_hard.params.json"]) == {"items": 1000}
    assert all(v["params_version"] == 2 and str(res) in v["doc"] for v in p.values())
    assert p["mdtest_easy.params.json"]["abstract"] == "mdtest_easy"
    assert "--replicas 4" in r.stdout


def test_io500_counts_takes_ior_easys_transfer_size_exactly(tmp_path):
    """IOR prints a size above 1 MiB and no multiple of it to two decimals (utilities.c HumanReadable): the size is its
    command line's `-t`, and without that line a rounded one is refused, never made of the rounded number."""
    command = "Command line        : ./ior --dataPacketType=timestamp -g -k -e -o /d/ior-easy/ior_file_easy -t %s -b 9920000m -F -w -a POSIX\n"

    def xfer(name, command, printed):
        res = _results(tmp_path / name, {"ior-easy-write.txt": command + IOR_EASY_WRITE.replace(": 2 MiB", f": {printed}")})
        r, out = _counts(tmp_path, res)
        return values_of(json.loads((out / "ior_easy.params.json").read_text()))["xfer"] if r.returncode == 0 else r.stderr

    assert xfer("k", command % "2500k", "2.44 MiB") == 2500 << 10
    assert xfer("b", command % "1100000", "1.05 MiB") == 1100000
    assert xfer("m", command % "2M", "2 MiB") == 2 << 20
    assert xfer("none", "", "1 MiB") == 1 << 20
    assert "xfersize 2.44 MiB is rounded" in xfer("rounded", "", "2.44 MiB")
    assert "-t 2m" in xfer("other", command % "2m", "4 MiB")                    # not the size the run says it had


def test_io500_counts_takes_mdtests_count_from_a_later_phase_before_the_write(tmp_path):
    """The stat, read, and delete phases run the count the write left in the status file, whatever
    their `-n`; the write's CSV is read only when none of them ran."""
    res = _results(tmp_path / "results", {"mdtest-hard-write.txt": "4 tasks, 4000 files\n", "mdtest-hard-write.csv": _csv(1000),
                                          "mdtest-hard-delete.txt": "4 tasks, 4000 files\n", "mdtest-hard-delete.csv": _csv(500)})
    r, out = _counts(tmp_path, res)
    assert r.returncode == 0, r.stderr
    assert values_of(json.loads((out / "mdtest_hard.params.json").read_text())) == {"items": 500}


# md-workbench's first lines (md-workbench.c's "Args:" and "Nodemap:", a character a rank): IO500
# passes the counts it set, never stonewalled (-t=0.0), and one signature to its three phases
MDW = ('Args: ./md-workbench "--dataPacketType=timestamp" "--process-reports" "-a" "POSIX" "-o=./datafiles/mdworkbench" '
       '"-t=0.000000" "-O=1" "--run-info-file=./results/mdworkbench.status" "-D=10" "-G=430036689" "-P=%d" "-I=%d" "%s"\n'
       'Nodemap: 1111\nMD-Workbench total objects: 16000 workingset size: 14.881 MiB\n')


def test_io500_counts_writes_md_workbenchs_counts_and_signature(tmp_path):
    """G15: `-P` and `-I` are IO500's (from mdtest-easy-write's rate unless its configuration gives
    them), `-G` the signature its timestamp words carry; a later phase's are read first."""
    res = _results(tmp_path / "results", {"mdworkbench-create.txt": MDW % (100, 100, "-1"),
                                          "mdworkbench-bench.txt": MDW % (120, 90, "-2")})
    r, out = _counts(tmp_path, res)
    assert r.returncode == 0, r.stderr
    p = json.loads((out / "md_workbench.params.json").read_text())
    assert p["abstract"] == "md_workbench"
    assert values_of(p) == {"precreate": 120, "per_round": 90, "signature": 430036689}
    assert "--replicas 4" in r.stdout
    res = _results(tmp_path / "bad", {"mdworkbench-create.txt": "Nodemap: 11\n"})
    r, _ = _counts(tmp_path, res)
    assert r.returncode == 1 and "mdworkbench-create.txt: no 'Args:' line" in r.stderr
    res = _results(tmp_path / "two", {"mdworkbench-create.txt": MDW % (1, 1, "-1"), "mdtest-easy-write.txt": "8 tasks, 8 files\n",
                                      "mdtest-easy-write.csv": _csv(1)})
    r, _ = _counts(tmp_path, res)
    assert r.returncode == 1 and "4 and 8 ranks" in r.stderr


def test_io500_counts_refuses_more_md_workbench_items_a_round_than_objects_precreated(tmp_path, monkeypatch, capsys):
    """An item past `precreate` is one another rank creates in the same round, with no order between them: md-workbench
    warns and counts errors, aeiou's run stops at the first object not there. Refused here and, before any arm, by the
    contest's extended mode; equal counts, IO500's own, pass."""
    res = _results(tmp_path / "results", {"mdworkbench-create.txt": MDW % (3, 5, "-1")})
    r, _ = _counts(tmp_path, res)
    assert r.returncode == 1 and "5 items a set a round (-I) of 3 precreated (-P)" in r.stderr, r.stderr
    config = f"[global]\ndatadir = {tmp_path / 'data'}\n[mdworkbench]\nprecreatePerSet = 3\nfilesPerProc = %d\n"
    rc, ran = _contest_main(tmp_path, monkeypatch, config % 5, "--mode", "extended")
    assert (rc, ran) == (1, []) and "[mdworkbench] filesPerProc = 5: the aeiou arm" in capsys.readouterr().err
    c = _contest()
    (tmp_path / "x.ini").write_text(config % 3)
    assert c.unfollowed(c.read_ini(tmp_path / "x.ini"), True, 2) == []


def test_io500_counts_gives_each_find_that_ran_the_counts_of_the_writes_before_it(tmp_path):
    """A find walks the tree the writes left: find-easy mdtest-easy's, find-hard mdtest-hard's,
    find all four phases'. Its parameters are those counts, written when its result file is there
    (pfind's CSV); a find whose tree's write did not run is refused."""
    find_csv = "runtime: 0.02 rate: 369021.9\nrank, errors, unknown, found, total\n0, 0, 0, 7, 3971\n"
    writes = {"ior-easy-write.txt": IOR_EASY_WRITE, "ior-hard-write.txt": IOR_HARD_WRITE,
              "mdtest-easy-write.txt": "4 tasks, 4000 files\n", "mdtest-easy-write.csv": _csv(950),
              "mdtest-hard-write.txt": "4 tasks, 4000 files\n", "mdtest-hard-write.csv": _csv(900)}
    res = _results(tmp_path / "all", {**writes, "find-easy.csv": find_csv, "find.csv": find_csv, "find-hard.csv": find_csv})
    r, out = _counts(tmp_path, res)
    assert r.returncode == 0, r.stderr
    p = {f.name: json.loads(f.read_text()) for f in out.iterdir()}
    assert values_of(p["find_easy.params.json"]) == {"easy_items": 950}
    assert values_of(p["find_hard.params.json"]) == {"hard_items": 900}
    assert values_of(p["find.params.json"]) == {"transfers": 16, "xfer": 2 << 20, "segments": 1000,
                                                "easy_items": 950, "hard_items": 900}
    assert p["find.params.json"]["abstract"] == "find"
    res = _results(tmp_path / "no-find", writes)
    r, out = _counts(tmp_path, res)
    assert r.returncode == 0 and "find" not in r.stdout
    res = _results(tmp_path / "half", {"mdtest-easy-write.txt": "4 tasks, 4000 files\n", "mdtest-easy-write.csv": _csv(1),
                                       "find.csv": find_csv})
    r, _ = _counts(tmp_path, res)
    assert r.returncode == 1 and "find.csv: find ran, but not ior-easy, ior-hard, mdtest-hard" in r.stderr


# ior-rnd4K-easy-read's result file (IOR e4e4578, IO500's -t=4096 -b=4096 -s=-1 with wear-out)
IOR_RND4K_READ = """access              : file-per-process
tasks               : 4
xfersize            : 4096 bytes
blocksize           : 4096 bytes
stonewalling pairs accessed min: 3125 max: 6191 -- min data: 0.0 GiB mean data: 0.0 GiB time: 1.0s
"""


def test_io500_counts_gives_the_rnd4k_read_ior_easys_counts_and_its_reads(tmp_path):
    """ior-rnd4K-easy-read reads ior-easy's files (G11): its abstract `ior_easy_rnd4k` takes
    ior-easy's transfers and transfer size and, as `reads`, its own `max` (every rank goes on to it,
    stonewalling's wear-out); a read whose files' write did not run is refused."""
    res = _results(tmp_path / "r", {"ior-easy-write.txt": IOR_EASY_WRITE, "ior-rnd4K-easy-read.txt": IOR_RND4K_READ})
    r, out = _counts(tmp_path, res)
    assert r.returncode == 0, r.stderr
    p = json.loads((out / "ior_easy_rnd4k.params.json").read_text())
    assert p["abstract"] == "ior_easy_rnd4k"
    assert values_of(p) == {"transfers": 16, "xfer": 2 << 20, "reads": 6191}
    res = _results(tmp_path / "alone", {"ior-hard-write.txt": IOR_HARD_WRITE, "ior-rnd4K-easy-read.txt": IOR_RND4K_READ})
    r, _ = _counts(tmp_path, res)
    assert r.returncode == 1 and "ior-rnd4K-easy-read.txt: it ran, but not ior-easy, whose files it reads" in r.stderr
    res = _results(tmp_path / "eight", {"ior-easy-write.txt": IOR_EASY_WRITE,
                                        "ior-rnd4K-easy-read.txt": IOR_RND4K_READ.replace(": 4\n", ": 8\n")})
    r, _ = _counts(tmp_path, res)
    assert r.returncode == 1 and "4 and 8 ranks" in r.stderr


def test_io500_counts_refuses_ranks_that_disagree_and_a_write_with_no_count(tmp_path):
    res = _results(tmp_path / "a", {"ior-easy-write.txt": IOR_EASY_WRITE, "ior-hard-write.txt": IOR_HARD_WRITE.replace("tasks               : 4", "tasks               : 8")})
    r, _ = _counts(tmp_path, res)
    assert r.returncode == 1 and "4 and 8 ranks" in r.stderr
    res = _results(tmp_path / "b", {"ior-hard-write.txt": "tasks               : 4\n"})
    r, _ = _counts(tmp_path, res)
    assert r.returncode == 1 and "ior-hard-write.txt: no 'stonewalling pairs accessed' line" in r.stderr
    res = _results(tmp_path / "d", {"mdtest-easy-write.txt": "4 tasks, 4000 files\n", "mdtest-easy-write.csv": "rank,items\n"})
    r, _ = _counts(tmp_path, res)
    assert r.returncode == 1 and "mdtest-easy-write.csv: no 'all,ITEMS' line" in r.stderr
    res = _results(tmp_path / "c", {"result.txt": ""})
    r, _ = _counts(tmp_path, res)
    assert r.returncode == 1 and "no ior-easy, ior-hard, mdtest-easy, mdtest-hard, or mdworkbench result" in r.stderr
    r, _ = _counts(tmp_path, tmp_path / "none")
    assert r.returncode == 2 and "no such directory" in r.stderr


# --- IO500's suite: each phase its mechanism's (D7) ------------------------------------------------

IO500 = ROOT / "workloads" / "benchmarks" / "io500"
RUNNER_BIN = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).resolve()
# toy counts, two hosts' ranks (`--ranks 2`) so that IOR's -C -Q shifts and mdtest's -N move a rank
SUITE_VALUES = {"transfers": 3, "segments": 5, "easy_items": 12, "hard_items": 11, "precreate": 4, "per_round": 3,
                "reads": 7}
# the phase, the mechanism's abstract that owns it, and the names of its parameters from the suite's
SUITE_OWNERS = {
    "setup": ("ior-hard/ior_hard", {"segments": "segments"}),
    "ior-easy-write": ("ior-easy/ior_easy", {"transfers": "transfers"}),
    "ior-easy-read": ("ior-easy/ior_easy", {"transfers": "transfers"}),
    "ior-hard-write": ("ior-hard/ior_hard", {"segments": "segments"}),
    "ior-hard-read": ("ior-hard/ior_hard", {"segments": "segments"}),
    "mdtest-easy-write": ("mdtest-easy/mdtest_easy", {"items": "easy_items"}),
    "mdtest-easy-stat": ("mdtest-easy/mdtest_easy", {"items": "easy_items"}),
    "mdtest-easy-delete": ("mdtest-easy/mdtest_easy", {"items": "easy_items"}),
    "mdtest-hard-write": ("mdtest-hard/mdtest_hard", {"items": "hard_items"}),
    "mdtest-hard-stat": ("mdtest-hard/mdtest_hard", {"items": "hard_items"}),
    "mdtest-hard-read": ("mdtest-hard/mdtest_hard", {"items": "hard_items"}),
    "mdtest-hard-delete": ("mdtest-hard/mdtest_hard", {"items": "hard_items"}),
    "find": ("find/find", {k: k for k in ("transfers", "segments", "easy_items", "hard_items")}),
    "cleanup": ("find/find", {k: k for k in ("transfers", "segments", "easy_items", "hard_items")}),
    "ior-rnd4K-easy-read": ("ior-easy/ior_easy_rnd4k", {"transfers": "transfers", "reads": "reads"}),
}
SUITE_EXTENDED_OWNERS = {
    "mdworkbench-create": ("md-workbench/md_workbench", {"precreate": "precreate", "per_round": "per_round"}),
    "mdworkbench-bench": ("md-workbench/md_workbench", {"precreate": "precreate", "per_round": "per_round"}),
    "mdworkbench-delete": ("md-workbench/md_workbench", {"precreate": "precreate", "per_round": "per_round"}),
    "find-easy": ("find/find_easy", {"easy_items": "easy_items"}),
    "find-hard": ("find/find_hard", {"hard_items": "hard_items"}),
}
STREAM_LINE = re.compile(r"^rank#(\d+) \[[^\]]*\] (?:([\w-]+): )?(.+)$")


def _streams(ast, values, replicas=4):
    """{(instance, phase or None): [op, ...]} of `aeiou dry-run --gpu` over every instance, the loop
    indices left out."""
    got = collections.defaultdict(list)
    args = [a for k, v in values.items() for a in ("--param", f"{k}={v}")]
    for g in range(replicas):
        r = subprocess.run([str(RUNNER_BIN), "dry-run", "--replicas", str(replicas), "--ranks", "2", str(ast), *args,
                            "--gpu", str(g)], capture_output=True, text=True, check=True)
        for line in r.stdout.splitlines():
            m = STREAM_LINE.match(line)
            if m:
                got[(int(m.group(1)), m.group(2))].append(m.group(3))
    return got


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
@pytest.mark.parametrize("extended", [False, True])
def test_io500_suites_phases_are_their_mechanisms(extended):
    """D7: each phase of `suite` (and `suite_extended`) issues, on every instance and in order, the
    ops its mechanism's abstract issues in it at the same counts. The suite's own: the timestamp
    file (F19), created by rank 0 in its phase and opened and stated before `find` and stated
    before `find-hard`; in the extended mode, `find`'s walk of md-workbench's sets."""
    name = "suite_extended" if extended else "suite"
    owners = {**SUITE_OWNERS, **(SUITE_EXTENDED_OWNERS if extended else {})}
    values = {k: v for k, v in SUITE_VALUES.items()
              if extended or k not in ("precreate", "per_round")}
    suite = _streams(IO500 / "suite" / f"{name}.ast.json", values)
    assert {p for _, p in suite} == set(owners) | {"timestamp", None}
    ts = "results/timestampfile"
    for g in range(4):
        assert suite.get((g, "timestamp"), []) == ([f"open {ts} flags=WRONLY|CREAT|TRUNC mode=0664", f"close {ts}"] if g == 0 else [])
    mechanisms = {}
    for (g, phase) in itertools.product(range(4), owners):
        ops = suite.get((g, phase), [])
        if phase in ("find", "find-hard"):
            mine = [o for o in ops if ts in o]
            want = ([f"open {ts} flags=RDONLY", f"close {ts}"] if phase == "find" else []) + [f"stat {ts}"]
            assert mine == (want if g == 0 else []), (g, phase, mine)
            ops = [o for o in ops if ts not in o]
        if phase == "find" and extended:
            walked = [o for o in ops if o.split()[1].startswith("mdworkbench")]
            assert walked, "the extended find walks md-workbench's sets"
            ops = [o for o in ops if not o.split()[1].startswith("mdworkbench")]
        owner, names = owners[phase]
        if owner not in mechanisms:
            mechanisms[owner] = _streams(IO500 / f"{owner}.ast.json", {k: values[v] for k, v in names.items()})
        assert ops == mechanisms[owner].get((g, phase), []), (g, phase)
        assert ops or phase in ("setup", "cleanup", "timestamp") or g, (g, phase)
    # outside every phase: IOR's checks for an old file, ior-easy's every rank's, ior-hard's rank 0's, and
    # the rnd4K read's stat of the file it reads
    rest = collections.Counter(o for (g, p), ops in suite.items() if p is None for o in ops)
    want = collections.Counter()
    for owner, names in (("ior-easy/ior_easy_rnd4k", {"transfers": "transfers", "reads": "reads"}),
                         ("ior-hard/ior_hard", {"segments": "segments"})):
        theirs = _streams(IO500 / f"{owner}.ast.json", {k: values[v] for k, v in names.items()})
        want.update(o for (g, p), ops in theirs.items() if p is None for o in ops)
    assert rest == want


# --- IO500's contest package (workloads/benchmarks/io500/kit/contest.py, stage A6) -----------------

CONTEST = IO500 / "kit" / "contest.py"


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
def test_vector_search_reads_what_an_unequal_split_leaves():
    """FAISS's prefetch threads take a slice's batch × nprobe lists among them, and DiskANN's node cache its last
    submit's rest: every list and node is read once, whether or not the threads or the batch divide them."""
    vs = WL / "vector-search"

    def reads(mechanism, ast, case, **over):
        r = subprocess.run([str(RUNNER_BIN), "dry-run", "--replicas", "1", str(vs / mechanism / ast), "--params-file",
                            str(vs / mechanism / "cases" / case / "params.json"), *(x for k, v in over.items() for x in ("--param", f"{k}={v}"))],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return int(re.search(r"\bread=(\d+)", r.stdout).group(1))

    faiss = [reads("faiss-ivf-ondisk", "faiss_ivf_ondisk.ast.json", "sift1m-ivf1024-pq32", batch=1, nprobe=n, calls=1, threads=1)
             for n in (32, 48, 7)]
    assert [n - faiss[0] for n in faiss] == [0, 2 * 16, 2 * (7 - 32)]       # a list's ids and its codes, a read each
    disk = [reads("diskann-search", "diskann_search.ast.json", "sift1m-cache", node_cache=n, queries=1) for n in (8, 13, 5)]
    assert [n - disk[0] for n in disk] == [0, 5, -3]


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
@pytest.mark.parametrize("dim, span", [(128, 1), (1536, 2), (3072, 4)])
@pytest.mark.parametrize("cache", [0, 2000])
def test_diskann_search_reads_a_node_whole(tmp_path, dim, span, cache):
    """A node of 1,536 dimensions takes two sectors, and DiskANN reads both in one request: half of it was read, from
    its second sector as often as from its first."""
    d = WL / "vector-search" / "diskann-search"
    r = subprocess.run([str(RUNNER_BIN), "dry-run", "--replicas", "1", str(d / "diskann_search.ast.json"), "--params-file",
                        str(d / "cases" / "sift1m-nocache" / "params.json"), "--param", f"dim={dim}", "--param", "queries=20", "--param", f"node_cache={cache}",
                        "--emit-trace", str(tmp_path / "t.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    got = [(o["offset"], o["len"]) for o in map(json.loads, (tmp_path / "t.json").read_text().splitlines()[1:]) if o["op"] == "read" and o["fd"] == 2]
    size, node = (1 + 1000000 // (5 if span == 1 else 1) * span) * 4096, span * 4096
    assert len(got) > 1000 and {n for _, n in got} == {node}
    assert all(at == 0 or (at - 4096) % node == 0 for at, _ in got) and max(at for at, _ in got) + node <= size


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
def test_safetensors_load_reads_every_byte_whether_or_not_tp_divides_it(tmp_path):
    """The ranks of a degree that does not divide a split tensor read all of it between them, shares a byte
    apart at most: a table made at one degree and run at another lost it in silence. An even split is as it was."""
    ast = WL / "model-loading" / "safetensors-load" / "safetensors_load.ast.json"
    # a column tensor of 100 bytes, a row one of 4 rows of 30, a replicated one of 7
    table = {"shards": 1, "shard_bytes": 4096, "hdr_len": [64], "configs": 1, "config_bytes": 1, "shard": [0, 0, 0], "off": [72, 172, 292],
             "bytes": [100, 120, 7], "split": ["column", "row", "full"], "rows": [1, 4, 1], "row_bytes": [100, 30, 7]}
    for tp in (1, 2, 8, 12):
        p = tmp_path / f"{tp}.params.json"
        p.write_text(json.dumps({"params_version": 2, "abstract": "safetensors_load", "params": {k: {"default": v} for k, v in {**table, "tp": tp}.items()}}))
        seen = collections.Counter()
        for g in range(tp):
            r = subprocess.run([str(RUNNER_BIN), "dry-run", str(ast), "--params-file", str(p), "--replicas", "1", "--gpu", str(g)],
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            for off, n in re.findall(r"\bread\b.*?model-00000.*?off=(\d+) len=(\d+)", r.stdout):
                seen.update(range(int(off), int(off) + int(n)))
        assert {b: seen[b] for b in range(72, 299)} == {b: 1 if b < 292 else tp for b in range(72, 299)}, tp


SHARED_FS = {"concurrency": 1, "warm": 0, "requests": 1, "chunk_bytes": 262144, "keep": {"const": 0}, "retain": 100, "context": 100000,
             "reuse": {"const": 1}, "turn_in": {"const": 300}, "turn_out": {"const": 1}, "sys_prompts": 1,
             "sys_tokens": 1024, "sys_pop": {"zipf": {"s": 1.1}}, "prefill_per_token": 1000, "decode_per_token": 0, "prefill_step": 8192}


def _dry(ast, tmp_path, values, *opts):
    """The text of a dry run of `ast` (a path under workloads/) with these values."""
    p = tmp_path / "values.params.json"
    p.write_text(json.dumps({"params_version": 2, "abstract": ast.rsplit("/", 1)[1][:-len(".ast.json")], "params": {k: {"default": v} for k, v in values.items()}}))
    return subprocess.run([str(RUNNER_BIN), "dry-run", str(WL / ast), "--params-file", str(p), "--replicas", "1", *opts], capture_output=True, text=True)


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
def test_a_shared_prefix_has_every_whole_chunk_of_its_tokens_in_the_store(tmp_path):
    """A chunk file is the chunk and a header, and a prefix was sized without the headers: one of 1,024 tokens had
    three chunks of 256 where it has four, and one of 256 none. A partial last chunk is looked up by neither."""
    for ast in ("lmcache_shared_fs", "lmcache_shared_fs_reader"):
        for tokens, want in ((255, 0), (256, 1), (1024, 4), (1025, 4), (2560, 10)):
            r = _dry(f"kvcache/lmcache-shared-fs/{ast}.ast.json", tmp_path,
                     {**SHARED_FS, "sys_tokens": tokens, "sys_tokens_min": tokens, "sys_tokens_max": tokens}, "--gpu", "0")
            assert r.returncode == 0, r.stderr
            assert len(re.findall(r"\bstat \S*kv/sys/0000/blk_", r.stdout)) == want, (ast, tokens)


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
def test_the_prefill_is_the_prompts_whatever_the_step(tmp_path):
    """The compute of a prompt's prefill is its tokens', cut into steps: a step that is no multiple of a chunk was
    charged whole for the whole chunks it stores, up to twice the prompt, and one below a chunk divided by zero."""
    seen = {}
    for step in (8192, 512, 511, 300, 100):
        r = _dry("kvcache/lmcache-shared-fs/lmcache_shared_fs.ast.json", tmp_path,
                 {**SHARED_FS, "turn_in": {"const": 49 * 256}, "sys_tokens_max": 1, "prefill_step": step, "prefill_per_token": 1_000_000})
        assert r.returncode == 0, (step, r.stderr)
        seen[step] = re.search(r"\bcompute (\S+ \S+)", r.stdout).group(1)
    assert set(seen.values()) == {"12.544 s"}, seen


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
def test_dcp_load_steps_back_through_each_item_s_end_under_a_4096_byte_buffer(tmp_path):
    """The reads and seeks on the shard file are those of `torch.distributed.checkpoint.load` (torch 2.13, traced
    2026-12-30 on ext4), items just above the buffer among them: a fill of 4096 at an item's last 4096 bytes ends at its
    end, and each later step of the zip reader is a fill of its own, which the abstract had for the file's last item
    alone (60 reads for 89). A larger buffer plans what it did."""
    a = ([4096] * 3 + [1 << 20] * 2 + [16 << 20] + [32 << 20] * 2 + [64 << 20], [6, 3, 8, 0, 1, 4, 7, 2, 5])
    b = ([3000, 8000, 60000, 64000, 200000, 300000, 1040000, 1047000, 1048000, 4 << 20, 8 << 20, 16 << 20], [9, 10, 4, 7, 8, 6, 5, 3, 2, 1, 0, 11])
    c = ([16, 100, 2304, 2600, 2800, 3000, 3392, 3400, 3600, 4096, 4096, 4200, 5000, 6000, 6500, 7000, 7488, 7500, 8192, 9000, 12000],
         [3, 4, 14, 15, 16, 17, 18, 19, 20, 1, 0, 2, 5, 10, 6, 7, 8, 9, 11, 12, 13])
    for (sizes, order), want in ((a, {4096: (89, 338), 8192: (45, 296), 1 << 20: (44, 293)}), (b, {4096: (140, 477), 8192: (73, 409), 1 << 20: (37, 365)}),
                                 (c, {4096: (149, 723), 8192: (53, 633), 1 << 20: (12, 563)})):
        off = [0]
        for n in sizes:
            off.append(off[-1] + 704 + n + 873 - n % 64)
        for buf, (reads, seeks) in want.items():
            r = _dry("checkpointing/dcp-load/dcp_load.ast.json", tmp_path, {"items": len(sizes), "item_bytes": sizes, "item_off": off[:-1], "read_order": order,
                     "shard_readers": 1, "meta_bytes": 1000, "restore_step": 1, "buf": buf}, "--gpu", "0")
            assert r.returncode == 0, r.stderr
            ops = re.findall(r"\b(read|lseek) \S*distcp", r.stdout)
            assert (ops.count("read"), ops.count("lseek")) == (reads, seeks), (sizes[0], buf)


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
def test_diskann_build_reads_a_base_no_longer_than_a_block_in_one_read(tmp_path):
    """DiskANN's block reader caches the smaller of 64 MiB and its file: every pass over a base of 51 0 is one read of
    all of it and three seeks (diskannpy 0.7.0, traced 2026-12-31), where the abstract went row by row through the
    stream, two million seeks a build. A base of more than a block is read as it was."""
    values = {"dim": 64, "shards": 7, "pq_code": 16, "degree": 32, "shard_index_bytes": 5_000_000, "index_bytes": 20_000_000,
              "sample_rows": 20_000, "pq_train": 0, "partition_time": 0, "build_time": 0}
    block = 64 << 20
    for n, whole in ((200_000, True), (block // 256 - 1, True), (block // 256, False), (300_000, False)):
        r = _dry("vector-search/diskann-build/diskann_build.ast.json", tmp_path, {**values, "n": n}, "--emit-trace", str(tmp_path / "plan.jsonl"))
        assert r.returncode == 0, r.stderr
        passes, now = [], {}
        for line in (tmp_path / "plan.jsonl").read_text().splitlines():
            d = json.loads(line)
            if d.get("op") == "open" and d["path"].endswith("base.fbin"):
                now[d["fd"]] = []
                passes.append(now[d["fd"]])
            elif d.get("op") == "close":
                now.pop(d["fd"], None)
            elif d.get("fd") in now:
                now[d["fd"]].append(d["op"])
        assert len(passes) == 7 + 7 and (passes == [["lseek"] * 3 + ["read"]] * 14) is whole, n
        assert whole or sorted(map(len, passes))[0] == 7, n        # a load: a block, the rest, and five seeks


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
@pytest.mark.parametrize("dim, alone, write, read", [
    (128, None, 8192, 8191), (200, None, 8800, 8191), (384, None, 9216, 8191), (768, None, 9216, 8191), (1024, None, 8192, 8191), (1536, None, 12288, 8191),
    (3072, None, 12288, 12288), (128, 1024, 8192, 8191), (200, 1024, 8800, 8191), (256, 1024, 1024, 8191), (1536, 1024, 6144, 8191), (3072, 1024, 12288, 12288)])
def test_diskann_build_writes_the_rows_in_whole_rows(tmp_path, dim, alone, write, read):
    """DiskANN gives its streams a row at a time, and a stream of an 8,191-byte buffer hands on whole rows: the calls of six real
    builds (diskannpy 0.7.0, 2026-12-31; 128 the committed capture's too), where the abstract wrote 8 KiB whatever the row
    (RC9: 1.5 times the writes at 1,536 dimensions, and 1.5 times the reads of rows at 3,072, each longer than the buffer).
    Under a libstdc++ of before GCC 13, `write_alone` 1024, a row of 1,024 bytes or more goes by itself."""
    values = {"dim": dim, "n": 12_000, "shards": 3, "pq_code": 16, "degree": 32, "shard_index_bytes": 800_000, "index_bytes": 2_000_000,
              "sample_rows": 600, "pq_train": 0, "partition_time": 0, "build_time": 0, "cache": 1 << 20}
    values |= {"write_alone": alone} if alone else {}
    r = _dry("vector-search/diskann-build/diskann_build.ast.json", tmp_path, values, "--emit-trace", str(tmp_path / "plan.jsonl"))
    assert r.returncode == 0, r.stderr
    calls, now = {}, {}
    for line in (tmp_path / "plan.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d.get("op") == "open":
            now[d["fd"]] = d["path"].rsplit("/", 1)[1]
        elif d.get("op") in ("read", "write", "lseek"):
            calls.setdefault((now[d["fd"]], d["op"]), []).append(d.get("len"))

    def cut(total, by):
        return [by] * (total // by) + [total % by] * (total % by > 0)
    rows = 8_000 * dim * 4 + 8
    for k in range(3):
        assert calls[f"tmp_subshard-{k}_rows", "write"] == calls[f"tmp_subshard-{k}_graph.data", "write"] == cut(rows, write)
        assert len(calls[f"tmp_subshard-{k}_rows", "read"]) == -(-rows // read)
        assert calls[f"tmp_subshard-{k}_ids", "write"] == cut(8_000 * 4 + 8, 8192)       # four bytes at a time
        assert calls[f"tmp_subshard-{k}_graph", "write"] == cut(800_000, 8192)
    assert calls["sample_data.bin", "write"] == cut(600 * dim * 4 + 8, write)
    # the base's last partial block, the five block passes': by the stream, or a row a call
    base = 12_000 * dim * 4 + 8
    tail = -(-(base % (1 << 20)) // read)
    assert len(calls["base.fbin", "read"]) == 5 * (2 * (base >> 20) + tail) + 5 * 2
    assert calls["base.fbin", "read"][:2 * (base >> 20) + tail] == [8191, (1 << 20) - 8191] * (base >> 20) + [read] * tail


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
def test_faiss_lists_longer_than_256_kib_are_read_whole_in_a_slot_that_holds_them(tmp_path):
    """The slot was 256 KiB whatever the index, so an index of longer lists was made and read cut to it."""
    values = {"threads": 1, "calls": 3, "batch": 1, "nprobe": 2, "list_pop": {"zipf": {"s": 0.2}}, "distance": 0, "lists": 8,
              "list_bytes": {"const": 300_000}, "code_size": 32, "index_bytes": 8192, "index_reads": [8192]}
    ast = "vector-search/faiss-ivf-ondisk/faiss_ivf_ondisk.ast.json"
    for slot, each in ((None, 262_144), (524_288, 300_000)):
        r = _dry(ast, tmp_path, {**values, **({"slot_bytes": slot} if slot else {})}, "--gpu", "0")
        assert r.returncode == 0, r.stderr
        lists = [int(n) for n in re.findall(r"\bread \S*ivfdata.*? len=(\d+)", r.stdout)]
        assert len(lists) == 12 and sum(lists) == 6 * each, (slot, lists)


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
def test_npy_per_sample_reads_an_archive_once_under_any_buffer(tmp_path):
    """The buffer fills of an archive are its size over the buffer's, and NumPy asks its position once a chunk: a
    buffer above NumPy's 256 KiB chunk and no multiple of it was filled a chunk a time, the last ten of 384 KiB
    past the end of an 8 MiB file."""
    kib, size = 1024, 8 << 20
    for buf in (4 * kib, 96 * kib, 192 * kib, 256 * kib, 384 * kib, 1024 * kib, 1536 * kib, 16384 * kib):
        r = _dry("input-pipeline/map/npy-per-sample/npy_per_sample.ast.json", tmp_path,
                 {"batch": 1, "workers": 1, "prefetch": 1, "steps": 1, "step_time": 0, "samples": 1, "sample_mean": size, "sample_sd": 0,
                  "walk": False, "xfer": buf, "hdr_read": buf}, "--gpu", "0")
        assert r.returncode == 0, r.stderr
        calls = re.findall(r"\b(read|lseek) \S*sample_\S*(.*)", r.stdout)
        start = max(i for i, (op, rest) in enumerate(calls) if op == "lseek" and "off=0 " in rest + " " and "whence=0" in rest)
        reads = [tuple(int(x) for x in re.search(r"off=(\d+) len=\d+.*-> (\d+)", rest).groups()) for op, rest in calls[start:] if op == "read"]
        end = 0
        for off, n in reads:
            assert off == end and n > 0, (buf, off, n, end)
            end += n
        assert end == size and sum(op == "lseek" for op, _ in calls[start + 1:]) == 32 + 4, buf
        if buf > 256 * kib:
            assert len(reads) == -(-size // buf), buf


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
def test_safetensors_load_refuses_a_table_that_would_lose_a_tensor(tmp_path):
    """A tensor of a shard the model has not was never read, nor one past a `shard` column cut short, and a split
    misspelled was read whole: each ended as any other load, of other bytes."""
    table = {"shards": 2, "shard_bytes": 4096, "hdr_len": [64, 64], "configs": 1, "config_bytes": 1, "tp": 2, "shard": [0, 0, 1], "off": [72, 172, 72],
             "bytes": [100, 120, 7], "split": ["column", "row", "full"], "rows": [1, 4, 1], "row_bytes": [100, 30, 7]}
    for over, want in (({}, None), ({"shard": [0, 0, 2]}, "file 2 outside dataset `model`"), ({"shard": [0, 0]}, "index 2 outside parameter array `shard` of 2"),
                       ({"bytes": [100, 120]}, "index 2 outside parameter array `bytes` of 2"),
                       ({"split": ["Column", "row", "full"]}, "outside parameter array `split`")):
        r = _dry("model-loading/safetensors-load/safetensors_load.ast.json", tmp_path, {**table, **over})
        assert (r.returncode, want is None or want in r.stderr) == (0 if want is None else 1, True), (over, r.returncode, r.stderr)


def _contest():
    spec = importlib.util.spec_from_file_location("contest", CONTEST)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# a real IO500 81c4196 run's summary (the toy capture of 2026-12-16, extended mode)
SUMMARY = """IO500 version io500-sc26_v4-1-g81c419667a62 (extended)
[RESULT]       ior-easy-write        1.169897 GiB/s : time 0.113 seconds [INVALID]
[RESULT]    mdtest-easy-write       12.421660 kIOPS : time 1.364 seconds [INVALID]
[      ]   mdworkbench-create        8.116784 kIOPS : time 0.502 seconds
[      ]            timestamp        0.000000 kIOPS : time 0.000 seconds
[RESULT]            find-easy      184.063548 kIOPS : time 0.039 seconds
[RESULT]       ior-hard-write        0.387323 GiB/s : time 0.455 seconds [INVALID]
[RESULT]    mdtest-hard-write        6.331840 kIOPS : time 1.669 seconds [INVALID]
[RESULT]                 find      308.875982 kIOPS : time 0.052 seconds
[RESULT]            find-hard      418.965039 kIOPS : time 0.022 seconds
[RESULT]    mdworkbench-bench       13.351512 kIOPS : time 2.412 seconds
[RESULT]        ior-easy-read       13.244278 GiB/s : time 0.012 seconds
[RESULT]     mdtest-easy-stat       27.628505 kIOPS : time 1.155 seconds
[RESULT]        ior-hard-read        0.723801 GiB/s : time 0.244 seconds
[RESULT]     mdtest-hard-stat       27.327438 kIOPS : time 1.163 seconds
[      ]   mdworkbench-delete       35.815564 kIOPS : time 0.118 seconds
[RESULT]   mdtest-easy-delete       33.980342 kIOPS : time 1.154 seconds
[RESULT]     mdtest-hard-read        8.676149 kIOPS : time 1.469 seconds
[RESULT]   mdtest-hard-delete       38.116696 kIOPS : time 1.139 seconds
[      ]  ior-rnd4K-easy-read        0.000000 GiB/s : time 0.000 seconds
[SCORE ] Bandwidth 1.443667 GiB/s : IOPS 25.957627 kiops : TOTAL 6.121615 [INVALID]
[SCOREX] Bandwidth 1.443667 GiB/s : IOPS 37.597872 kiops : TOTAL 7.367416 [INVALID]
"""


def test_contest_scores_io500s_phases_with_io500s_formula():
    """The formula over IO500's own phase scores gives IO500's own SCORE and SCOREX lines
    (main.c calc_score): the same groups, the optional phases only in the extended mode."""
    c = _contest()
    phases, printed = c.parse_summary(SUMMARY)
    assert "timestamp" not in phases and "ior-rnd4K-easy-read" not in phases     # a phase not run: 0 and 0
    assert phases["find"] == (308.875982, "kIOPS", 0.052)
    for mode in ("standard", "extended"):
        got = c.formula(phases, mode == "extended")
        for k in ("bw", "md", "total"):
            assert got[k] == pytest.approx(printed[mode][k], rel=1e-6), (mode, k)
    assert c.formula({}, False) == {"bw": 0.0, "md": 0.0, "total": 0.0}


def test_contest_scores_aeious_phases_as_io500_scores_them():
    """IOR's bytes over its open-to-close time in GiB/s; mdtest's items, pfind's entries, and
    md-workbench's operations (create: sets and objects; bench: four an object; delete: objects
    and sets) over their time, in kIOPS (md-workbench.c 262-300)."""
    c = _contest()
    e = {"ewrite_bytes": 4 * 2**30, "ewrite_start": 1e9, "ewrite_end": 3e9,
         "mewrite_items": 4000, "mewrite_start": 0, "mewrite_end": 2e9,
         "fwfind_entries": 8000, "fwfind_ns": 4e9,
         "wmwcreate_items": 4000, "wmwcreate_ns": 1e9, "wmwbench1_items": 1000, "wmwbench1_ns": 2e9,
         "wmwdelete_items": 4000, "wmwdelete_ns": 1e9, "hread_bytes": 1, "hread_start": 5, "hread_end": 5}
    s = c.aeiou_scores(e, ranks=4, extended=True)
    assert s["ior-easy-write"] == (2.0, "GiB/s", 2.0)
    assert s["mdtest-easy-write"] == (2.0, "kIOPS", 2.0)
    assert s["find"] == (2.0, "kIOPS", 4.0)
    assert s["mdworkbench-create"] == (4.04, "kIOPS", 1.0)
    assert s["mdworkbench-bench"] == (2.0, "kIOPS", 2.0)
    assert s["mdworkbench-delete"][0] == pytest.approx(4.04)
    assert s["ior-hard-read"][0] == 0.0                         # no time: no rate, never a division by zero
    assert "mdworkbench-bench" not in c.aeiou_scores(e, ranks=4, extended=False)
    report = {"result": {"results": {"emit.a": 1.0, "emit.a.raw": 2.0, "other": 3.0}}}
    assert c.emits(report) == {"a": 1.0} and c.emits({}) == {}


def test_contest_derives_each_io500_arms_configuration(tmp_path):
    """The engineer's configuration, its result directory OUT's; the unverified arm at the counts,
    the stonewall past reach, and the random reads off."""
    c = _contest()
    ini = tmp_path / "io500.ini"
    ini.write_text("[global]\ndatadir = /data/io500 # where\ndrop-caches = TRUE\ndrop-caches-cmd = sudo -n drop\n"
                   "[debug]\nstonewall-time = 300\n[ior-easy]\ntransferSize = 2m\nblockSize = 9920000m\n")
    base = c.read_ini(ini)
    assert c.datadir_of(base) == "/data/io500" and c.truthy(base["global"]["drop-caches"]) and not c.truthy("FALSE")
    plain = c.io500_config(base, tmp_path / "res")
    assert plain["global"]["resultdir"] == str(tmp_path / "res") and plain["debug"]["stonewall-time"] == "300"
    assert plain["global"]["timestamp-resultdir"] == "FALSE" and plain["ior-easy"]["blockSize"] == "9920000m"
    counts = {"transfers": 16, "xfer": 2 << 20, "segments": 1000, "easy_items": 10, "hard_items": 11, "reads": 5,
              "precreate": 3, "per_round": 2}
    u = c.io500_config(base, tmp_path / "res", counts=counts)
    assert u["debug"]["stonewall-time"] == str(c.UNREACHED) and u["ior-easy"]["blockSize"] == str(32 << 20)
    assert (u["ior-hard"]["segmentCount"], u["mdtest-easy"]["n"], u["mdtest-hard"]["n"]) == ("1000", "10", "11")
    assert (u["mdworkbench"]["precreatePerSet"], u["mdworkbench"]["filesPerProc"]) == ("3", "2")
    assert u["ior-rnd4K-easy-read"]["run"] == "FALSE"
    text = c.ini_text(u)
    assert "[debug]\nstonewall-time = 1000000\n" in text
    p = c.suite_params(counts, extended=False, drop=True)
    assert p["abstract"] == "suite" and values_of(p) == {"transfers": 16, "xfer": 2 << 20, "segments": 1000, "easy_items": 10,
                                                         "hard_items": 11, "reads": 5, "drop_caches": 1}
    assert values_of(c.suite_params(counts, extended=True, drop=False))["precreate"] == 3


def test_contest_launches_every_host_without_a_prompt(tmp_path):
    """IO500's arms under the launcher, a rank slot a host; aeiou's a process a host, rank 0 on the
    first, every other under ssh in batch mode."""
    c = _contest()
    a = type("A", (), {"mpirun": "mpirun", "mpi_args": "--bind-to none", "aeiou": "/opt/aeiou/bin/aeiou", "ranks_per_host": 8,
                       "coordinator_port": 7744})()
    assert c.mpirun(a, ["n1", "n2"], 8, ["io500", "x.ini"]) == ["mpirun", "-np", "16", "--host", "n1:8,n2:8", "--bind-to", "none",
                                                                "io500", "x.ini"]
    one = c.aeiou_commands(a, ["localhost"], "s.ast.json", "p.json", "/data", "/out/run", [])
    # IO500's result directory apart from the data directory, as IO500 keeps its resultdir (G31)
    assert one == [["/opt/aeiou/bin/aeiou", "run", "s.ast.json", "--params-file", "p.json", "--replicas", "8", "--root", "/data",
                    "--endpoint", "io500_results=/data.results", "--results", "/out/run", "--no-drop-caches"]]
    two = c.aeiou_commands(a, ["localhost", "n2"], "s.ast.json", "p.json", "/data dir", "/out/run", ["--hook", "drop_caches=sudo -n x"])
    assert two[0][-6:] == ["--ranks", "2", "--rank", "0", "--coordinator", "localhost:7744"]
    assert two[1][:3] == ["ssh", "-o", "BatchMode=yes"] and two[1][-2] == "n2" and "'/data dir'" in two[1][-1] and "'drop_caches=sudo -n x'" in two[1][-1]
    assert {"ConnectTimeout=20", "ServerAliveInterval=30"} < set(two[1])
    assert two[1][-1].endswith("--rank 1 --coordinator localhost:7744")
    cpu = c.cpu_seconds("localhost")
    assert cpu["user"] > 0 and cpu["system"] >= 0


def test_contest_checks_before_anything_runs(tmp_path, monkeypatch):
    """Every problem at once: a host ssh cannot reach, a binary missing, a data directory not empty,
    OUT inside it; on several hosts, a directory each host does not see."""
    c = _contest()
    data = tmp_path / "data"
    (data / "left").mkdir(parents=True)
    a = type("A", (), {"aeiou": str(tmp_path / "no-aeiou"), "io500": tmp_path})()
    real = subprocess.run

    def fake(argv, **kw):
        if argv[0] == "ssh":
            return subprocess.CompletedProcess(argv, 255, "", "Permission denied (publickey)")
        return real(argv, **kw)

    monkeypatch.setattr(c.subprocess, "run", fake)
    with pytest.raises(c.Refused) as e:
        c.preflight(a, ["localhost", "far"], data, data / "out")
    msg = str(e.value)
    assert "far: ssh in batch mode failed: Permission denied" in msg and "no-aeiou: not there" in msg
    assert "the data directory is not empty" in msg and "inside the data directory" in msg
    # several hosts, each check passing but the shared directories: one host sees no marker
    (data / "left").rmdir()
    for name in ("aeiou", "io500"):
        (tmp_path / name).write_text("#!/bin/sh\n")
        (tmp_path / name).chmod(0o755)
    a.aeiou = str(tmp_path / "aeiou")

    def ssh_ok(argv, **kw):
        if argv[0] == "ssh":
            return subprocess.CompletedProcess(argv, 1 if "test -e" in argv[-1] else 0, "", "")
        return real(argv, **kw)

    monkeypatch.setattr(c.subprocess, "run", ssh_ok)
    out = _apart_from(tmp_path)
    try:
        with pytest.raises(c.Refused) as e:
            c.preflight(a, ["localhost", "far"], data, out)
        assert "far: " in str(e.value) and "is not the same directory" in str(e.value)
        assert not list(data.glob(".aeiou-contest-*"))            # the marker removed
        c.preflight(a, ["localhost"], data, out)                   # one host: nothing shared to check
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _apart_from(tmp_path):
    """A directory on another file system than tmp_path's: /dev/shm's tmpfs."""
    shm = pathlib.Path("/dev/shm")
    assert os.stat(shm).st_dev != os.stat(tmp_path).st_dev, "the test needs /dev/shm apart from tmp_path"
    return shm / f"aeiou-contest-out-{os.getpid()}"


def test_contest_refuses_its_directory_on_the_data_s_file_system(tmp_path):
    """OUT on the file system of the data directory is refused before round 1, as aeiou's results
    check would refuse it at its gate: a hard link from OUT into the data directory's nearest
    existing ancestor is made; one apart (EXDEV) passes, and no probe is left behind."""
    c = _contest()
    tool = tmp_path / "tool"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    (tmp_path / "io500").write_text("#!/bin/sh\n")
    (tmp_path / "io500").chmod(0o755)
    a = type("A", (), {"aeiou": str(tool), "io500": tmp_path})()
    data = tmp_path / "not" / "made" / "data"
    with pytest.raises(c.Refused) as e:
        c.preflight(a, ["localhost"], data, tmp_path / "out")
    msg = str(e.value)
    assert "on the data directory's file system" in msg and "a link from it into" in msg, msg
    assert not list(tmp_path.rglob(".aeiou-contest-probe-*"))
    out = _apart_from(tmp_path)
    try:
        c.preflight(a, ["localhost"], data, out)
        assert not list(out.glob(".aeiou-contest-probe-*")) and not data.exists()
    finally:
        shutil.rmtree(out, ignore_errors=True)


def values_of(params):
    return {k: v["default"] for k, v in params["params"].items()}


def _fake_io500(root):
    """An IO500 tree whose verifying lines are there once, and a make that 'builds' it."""
    for rel, line in _contest().VERIFY.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"static void x(void){{\n  {line}\n}}\n")
    make = root.parent / "make.sh"
    make.write_text("#!/bin/sh\ncp \"$FAKE_IO500\" io500 && chmod +x io500\n")
    make.chmod(0o755)
    return make


def test_contest_builds_io500_without_its_verification_once(tmp_path, monkeypatch):
    c = _contest()
    src = tmp_path / "io500"
    make = _fake_io500(src)
    (tmp_path / "bin").write_text("#!/bin/sh\n")
    monkeypatch.setenv("FAKE_IO500", str(tmp_path / "bin"))
    exe = c.patch_io500(src, tmp_path / "nv", str(make))
    assert exe == tmp_path / "nv" / "io500" and exe.is_file()
    for rel, line in c.VERIFY.items():
        assert line not in (tmp_path / "nv" / rel).read_text() and line in (src / rel).read_text()
    exe.write_text("kept")
    assert c.patch_io500(src, tmp_path / "nv", str(make)).read_text() == "kept"     # the same sources: not rebuilt
    p = src / "src/phase_ior_easy_read.c"
    p.write_text(p.read_text() + p.read_text())
    with pytest.raises(c.Refused, match="found 2 times, not once"):
        c.patch_io500(src, tmp_path / "nv", str(make))
    p.write_text(p.read_text()[: len(p.read_text()) // 2] + "/* changed */\n")
    with pytest.raises(c.Refused, match="building the unverified IO500"):
        c.patch_io500(src, tmp_path / "nv2", "false")


def test_contest_s_output_inside_the_io500_directory_is_not_copied_into_itself(tmp_path, monkeypatch):
    c = _contest()
    src = tmp_path / "io500"
    make = _fake_io500(src)
    (tmp_path / "bin").write_text("#!/bin/sh\n")
    (tmp_path / "link").symlink_to(src)
    monkeypatch.setenv("FAKE_IO500", str(tmp_path / "bin"))
    out = tmp_path / "link" / "contest"
    out.mkdir()
    exe = c.patch_io500(src, out / "io500-unverified", str(make))
    assert exe.is_file() and (src / "contest/io500-unverified/src").is_dir()
    assert not (src / "contest/io500-unverified/contest/io500-unverified").exists()


# A fake IO500: writes the result files IO500 would (each phase's score, the counts helper's lines), its
# data directory made and removed. A fake launcher drops its own arguments and runs the rest.
FAKE_IO500 = r'''#!/usr/bin/env python3
import configparser, pathlib, sys
c = configparser.ConfigParser(interpolation=None, strict=False); c.optionxform = str; c.read(sys.argv[1])
res = pathlib.Path(c["global"]["resultdir"]); res.mkdir(parents=True, exist_ok=True)
data = pathlib.Path(c["global"]["datadir"]); data.mkdir(parents=True, exist_ok=True)
(data / "x").write_text(""); (data / "x").unlink()
w = lambda n, t: (res / n).write_text(t)
w("ior-easy-write.txt", "tasks               : RANKS\nxfersize            : 4096 bytes\nstonewalling pairs accessed min: 2 max: 2 --\n")
w("ior-hard-write.txt", "tasks               : RANKS\nstonewalling pairs accessed min: 3 max: 3 --\n")
for p, n in (("mdtest-easy", 2), ("mdtest-hard", 2)):
    w(f"{p}-write.txt", "RANKS tasks, 4 files\n"); w(f"{p}-write.csv", f"rank,items\nall,{n},1.0\n")
w("find.csv", "runtime: 1 rate: 1\n")
w("ior-rnd4K-easy-read.txt", "tasks               : RANKS\nstonewalling pairs accessed min: 2 max: 2 --\n")
lines = ["[RESULT] %s %f %s : time 1.0 seconds" % (p, 1.5, "GiB/s" if p.startswith("ior") else "kIOPS")
         for p in ("ior-easy-write", "mdtest-easy-write", "ior-hard-write", "mdtest-hard-write", "find", "ior-easy-read",
                   "mdtest-easy-stat", "ior-hard-read", "mdtest-hard-stat", "mdtest-easy-delete", "mdtest-hard-read",
                   "mdtest-hard-delete", "ior-rnd4K-easy-read")]
w("result_summary.txt", "\n".join(lines) + "\n[SCORE ] Bandwidth 1.5 GiB/s : IOPS 1.5 kiops : TOTAL 1.5\n")
data.rmdir()
'''
# It starts IO500 once, whose files say how many ranks it had, and the contest's own probe once a rank.
FAKE_MPIRUN = """#!/bin/sh
n=$2
shift 4
if [ "$1" = sh ]; then
    while [ "$n" -gt 0 ]; do "$@"; n=$((n - 1)); done
else
    exec "$@"
fi
"""


RANKS_OF = {"localhost": 2, "localhost,127.0.0.1": 4}


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
@pytest.mark.parametrize("hosts", RANKS_OF)
def test_contest_runs_every_arm_and_reports_them(tmp_path, monkeypatch, capsys, hosts):
    """A whole contest on this host, and on two of its names (RC4: aeiou's arm stopped at ior-hard's
    read-back on any two hosts): IO500 (a fake writing its result files), the unverified IO500
    (the fake rebuilt), and `aeiou run` of `suite` at the fake's counts; two rounds, the
    second in a rotated order; every phase's spread, the formulas, and the client's CPU."""
    c = _contest()
    src = tmp_path / "io500"
    make = _fake_io500(src)
    fake = tmp_path / "fake_io500"
    io500 = FAKE_IO500.replace("RANKS", str(RANKS_OF[hosts]))
    fake.write_text(io500)
    fake.chmod(0o755)
    (src / "io500").write_text(io500)
    (src / "io500").chmod(0o755)
    monkeypatch.setenv("FAKE_IO500", str(fake))
    launcher = tmp_path / "mpirun"
    launcher.write_text(FAKE_MPIRUN)
    launcher.chmod(0o755)
    # the data apart from the results' storage, which aeiou requires: tmpfs where there is one
    shm = pathlib.Path("/dev/shm")
    data = (shm if shm.is_dir() and os.access(shm, os.W_OK) else tmp_path) / f"aeiou-contest-{os.getpid()}"
    ini = tmp_path / "io500.ini"
    ini.write_text(f"[global]\ndatadir = {data}\n")
    out = tmp_path / "out"
    try:
        rc = c.main(["--io500", str(src), "--config", str(ini), "--aeiou", str(RUNNER_BIN), "--ranks-per-host", "2",
                     "--rounds", "2", "--hosts", hosts, "--coordinator-port", str(_free_port()), "--mpirun", str(launcher),
                     "--make", str(make), "-o", str(out)])
        assert rc == 0, "\n".join(p.read_text()[-600:] for p in out.glob("round-*/aeiou/rank-*.log"))
        got = json.loads((out / "contest.json").read_text())
        assert got["meta"]["counts"] == {"transfers": 2, "xfer": 4096, "segments": 3, "easy_items": 2, "hard_items": 2, "reads": 2}
        assert [list(r) for r in got["rounds"]] == [["io500", "io500-unverified", "aeiou"], ["io500-unverified", "aeiou", "io500"]]
        assert got["meta"]["ranks"] == RANKS_OF[hosts]
        s = got["summary"]
        assert s["io500"]["phases"]["find"]["score"]["median"] == 1.5 and s["io500"]["formula"]["median"] == pytest.approx(1.5)
        assert set(s["aeiou"]["phases"]) >= {"ior-easy-write", "mdtest-hard-delete", "find", "ior-rnd4K-easy-read"}
        assert s["aeiou"]["formula"]["median"] > 0 and s["aeiou"]["cpu_s"]["n"] == 2
        aeiou = got["rounds"][0]["aeiou"]
        assert aeiou["fingerprint"] and aeiou["phase_cpu_s"]["ior-easy-write"] >= 0
        cfg = c.read_ini(out / "round-1" / "io500-unverified" / "config.ini")
        assert cfg["ior-easy"]["blockSize"] == "8192" and cfg["ior-rnd4K-easy-read"]["run"] == "FALSE"
        md = (out / "contest.md").read_text()
        assert "| ior-easy-write | GiB/s | 1.5 [1.5, 1.5] |" in md and "| formula |" in md and "client CPU" in md
        assert not data.exists() or not any(data.iterdir())
        # a second contest in the same directory took the first's report for its own arm's, whichever of the two a
        # glob gave first (RC4 review): refused before any arm, the build of the unverified IO500 kept
        (out / "contest.json").unlink()
        capsys.readouterr()
        assert c.main(["--io500", str(src), "--config", str(ini), "--aeiou", str(RUNNER_BIN), "--ranks-per-host", "2",
                       "--rounds", "1", "--mpirun", str(launcher), "--make", str(make), "-o", str(out)]) == 1
        said = capsys.readouterr()
        assert "holds an earlier contest (round-1, round-2)" in said.err and "round 1:" not in said.out, said
        assert not pathlib.Path(f"{data}.results").exists()  # IO500's result directory, apart, removed after (G31)
        # an arm that fails stops the contest with its log named
        launcher.write_text("#!/bin/sh\nexit 3\n")
        assert c.main(["--io500", str(src), "--config", str(ini), "--aeiou", str(RUNNER_BIN), "--ranks-per-host", "2",
                       "--rounds", "1", "--arms", "io500", "--mpirun", str(launcher), "-o", str(tmp_path / "o2")]) == 1
    finally:
        shutil.rmtree(data, ignore_errors=True)
        shutil.rmtree(f"{data}.results", ignore_errors=True)


def _io500_arm(tmp_path, c, io500, launcher=FAKE_MPIRUN, ranks=4, arm="io500"):
    """`run_arm` of an IO500 arm on this host: `io500` a script (its configuration $1), under `launcher`."""
    for name, text in (("io500", io500), ("mpirun", launcher)):
        (tmp_path / name).write_text(text)
        (tmp_path / name).chmod(0o755)
    a = type("A", (), {"mpirun": str(tmp_path / "mpirun"), "mpi_args": "", "ranks_per_host": ranks, "workdir": tmp_path})()
    (tmp_path / "x.ini").write_text(f"[global]\ndatadir = {tmp_path / 'data'}\n")
    return c.run_arm(a, arm, ["localhost"], tmp_path / "r", c.read_ini(tmp_path / "x.ini"), False, COUNTS if arm != "io500" else None,
                     tmp_path / "data", {arm: tmp_path / "io500"})


@pytest.mark.parametrize("arm", ["io500", "io500-unverified"])
def test_contest_refuses_an_io500_that_ran_on_other_ranks_than_asked(tmp_path, arm):
    """An `mpirun` of another MPI than IO500's starts every rank as a job of one: its files say `tasks : 1`. The contest
    compared that with aeiou on all the ranks (RC5): either IO500 arm is refused, whichever file says it."""
    c = _contest()
    say = "#!/bin/sh\nr=$(dirname $1)/results; mkdir -p $r; : > $r/result_summary.txt\n"
    for name, line in (("ior-easy-write.txt", "tasks               : %d"), ("mdtest-hard-write.txt", "%d tasks, 4 files"),
                       ("result.txt", "procs           = %d")):
        said = say + f"echo '{line % 1}' > $r/{name}\n"
        with pytest.raises(c.Refused, match=rf"{arm}: IO500 ran on 1 rank\(s\), not the 4 asked .*{name}"):
            _io500_arm(tmp_path, c, said, arm=arm)
        shutil.rmtree(tmp_path / "r")
    assert _io500_arm(tmp_path, c, say + "echo 'tasks               : 4' > $r/ior-easy-write.txt\n", arm=arm)["phases"] == {}


def test_contest_stops_io500_as_soon_as_it_says_its_ranks(tmp_path):
    """IO500 writes the ranks it has at its start (result.txt's `procs`): wrong, it is stopped there, not hours later."""
    c = _contest()
    c.POLL_S = 0.05
    said = "#!/bin/sh\necho $$ > $(dirname $1)/pid; r=$(dirname $1)/results; mkdir -p $r; printf '[run]\\nprocs           = 1\\n' > $r/result.txt\nexec sleep 300\n"
    t = time.monotonic()
    with pytest.raises(c.Refused, match="ran on 1 rank"):
        _io500_arm(tmp_path, c, said)
    assert time.monotonic() - t < 100
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "r" / "pid").read_text()), 0)


def test_contest_checks_that_the_launcher_starts_every_rank(tmp_path):
    """Before any arm, a program that says one word under the launcher, as the arms are started: `--mpi-args "-np 1"`
    or a host short of slots is known in a second."""
    c = _contest()
    a = type("A", (), {"mpirun": str(tmp_path / "mpirun"), "mpi_args": "", "ranks_per_host": 2})()
    (tmp_path / "mpirun").write_text(FAKE_MPIRUN)
    (tmp_path / "mpirun").chmod(0o755)
    assert c.launches(a, ["localhost"]) is None
    (tmp_path / "mpirun").write_text("#!/bin/sh\nshift 4\nexec \"$@\"\n")
    assert "started 1 process(es), not 2" in c.launches(a, ["localhost"])
    (tmp_path / "mpirun").write_text("#!/bin/sh\necho not enough slots >&2\nexit 1\n")
    assert "not enough slots" in c.launches(a, ["localhost"])
    a.mpirun = str(tmp_path / "none")
    assert "none" in c.launches(a, ["localhost"])


def test_contest_takes_its_paths_relative_to_where_it_is_called(tmp_path, monkeypatch):
    """The arms run in IO500's directory, so a relative --aeiou, --suite, --make, or --mpirun is made absolute first; a
    bare name stays one, found on PATH."""
    c = _contest()
    (tmp_path / "x.ini").write_text("[global]\ndatadir = /data\n")
    seen = []
    monkeypatch.setattr(c, "preflight", lambda a, hosts, data, out, problems: (seen.append(a), (_ for _ in ()).throw(c.Refused("stop"))))
    monkeypatch.chdir(tmp_path)
    base = ["--io500", "io500", "--config", "x.ini", "--ranks-per-host", "1", "-o", "out"]
    assert c.main(base + ["--aeiou", "bin/aeiou", "--suite", "suite", "--make", "./mk", "--mpirun", "mpi/mpirun"]) == 1
    a = seen[0]
    assert (a.aeiou, a.suite, a.make, a.mpirun) == (str(tmp_path / "bin/aeiou"), tmp_path / "suite", str(tmp_path / "mk"),
                                                    str(tmp_path / "mpi/mpirun"))
    c.main(base + ["--aeiou", "/opt/aeiou"])
    assert (seen[1].aeiou, seen[1].make, seen[1].mpirun) == ("/opt/aeiou", "make", "mpirun")


def test_contest_runs_io500_first_in_round_1_however_the_arms_are_given(tmp_path, monkeypatch):
    """IO500's first round sizes the others, so --arms aeiou,io500 runs io500 first, then rotates."""
    c = _contest()
    (tmp_path / "x.ini").write_text("[global]\ndatadir = /data\n")
    ran = []

    def arm(args, name, hosts, rdir, cfg, extended, counts, datadir, binaries):
        ran.append((name, counts))
        return {"phases": {}, "formula": {}, "cpu_s": {"h": {"user": 1.0, "system": 1.0}}, "wall_s": 1.0}

    monkeypatch.setattr(c, "preflight", lambda *a: None)
    monkeypatch.setattr(c, "launches", lambda *a: None)
    monkeypatch.setattr(c, "run_arm", arm)
    monkeypatch.setattr(c.io500_counts, "counts", lambda d: ({"suite": {"n": 1}}, None))
    assert c.main(["--io500", str(tmp_path), "--config", str(tmp_path / "x.ini"), "--aeiou", "/x", "--ranks-per-host", "1",
                   "-o", str(tmp_path / "out"), "--arms", "aeiou,io500", "--rounds", "2"]) == 0
    assert ran == [("io500", None), ("aeiou", {"n": 1}), ("aeiou", {"n": 1}), ("io500", {"n": 1})]


def test_contest_drops_caches_by_io500s_own_command_when_the_configuration_names_none(tmp_path):
    """phase_opt.c 12 (81c4196): `drop-caches-cmd` has a default, which IO500 runs, so aeiou's hook runs it too."""
    c = _contest()
    ini = tmp_path / "x.ini"
    ini.write_text("[global]\ndrop-caches = TRUE\n")
    assert c.drop_hook(c.read_ini(ini)) == ["--hook", 'drop_caches=sudo -n bash -c "echo 3 > /proc/sys/vm/drop_caches"']
    ini.write_text("[global]\ndrop-caches = TRUE\ndrop-caches-cmd = /sbin/drop\n")
    assert c.drop_hook(c.read_ini(ini)) == ["--hook", "drop_caches=/sbin/drop"]
    ini.write_text("[global]\n")
    assert c.drop_hook(c.read_ini(ini)) == []


def test_contest_reads_the_configuration_as_io500s_parser_does(tmp_path):
    """ini-parse.c (81c4196): section and option names in any case, an empty value the default, the last of two, an
    indented line an option of its own, never the value above's; a line IO500 stops at is refused with its number."""
    c = _contest()
    ini = tmp_path / "x.ini"

    def read(text):
        ini.write_text(text)
        return c.read_ini(ini)

    default = ["--hook", 'drop_caches=sudo -n bash -c "echo 3 > /proc/sys/vm/drop_caches"']
    for text in ("[global]\nDataDir = /mnt/sut/d\nDrop-Caches = TRUE\n", "[Global]\ndatadir = /mnt/sut/d\ndrop-caches = 1\n",
                 "[ GLOBAL ] # all\n  datadir = /mnt/sut/d ; where\n  drop-caches = true\n",
                 "[global]\ndatadir = /elsewhere\ndrop-caches = TRUE\ndrop-caches-cmd =\nDATADIR = /mnt/sut/d\r\ndatadir =\n"):
        cfg = read(text)
        assert (c.datadir_of(cfg), c.drop_hook(cfg)) == ("/mnt/sut/d", default), text
    assert c.datadir_of(read("[global]\ndatadir =\n")) == "./datafiles"
    # what a derived configuration sets replaces the engineer's, however it was spelled
    cfg = read("[IOR-easy]\nBLOCKSIZE = 9920000m\n[IOR-RND4K-easy-read]\nRun = TRUE\n")
    text = c.ini_text(c.io500_config(cfg, "/res", counts={"transfers": 2, "xfer": 4096, "segments": 1, "easy_items": 1, "hard_items": 1}))
    assert text.lower().count("blocksize") == 1 and "blocksize = 8192" in text.lower() and "run = TRUE" not in text
    for text, line in (("[global]\n\nwhat is this\n", 3), ("datadir = /x\n", 1), ("[global]\ndatadir = /x#y\n", 2)):
        with pytest.raises((c.Refused, c.io500_counts.Refused), match=f"x.ini:{line}: "):
            read(text)
    assert c.main(["--io500", "x", "--config", str(tmp_path / "none.ini"), "--aeiou", "x", "--ranks-per-host", "1",
                   "-o", str(tmp_path / "o")]) == 1


def _contest_main(tmp_path, monkeypatch, config, *extra, results=None):
    """`main` on a configuration with no arm really run: (exit code, the arms started, with their counts). The checks of
    hosts and directories pass; each IO500 arm leaves `results`, IO500's result files by name."""
    c = _contest()
    ini = tmp_path / "x.ini"
    ini.write_text(config)
    ran = []

    def arm(args, name, hosts, rdir, cfg, extended, counts, datadir, binaries):
        ran.append((name, counts))
        (rdir / "results").mkdir(parents=True, exist_ok=True)
        for f, text in (results or {}).items():
            (rdir / "results" / f).write_text(text)
        return {"phases": {}, "formula": {}, "cpu_s": {"h": {"user": 1.0, "system": 1.0}}, "wall_s": 1.0}

    (tmp_path / "io500").write_text("#!/bin/sh\n")
    (tmp_path / "io500").chmod(0o755)
    monkeypatch.setattr(c, "same_file_system", lambda out, datadir: None)
    monkeypatch.setattr(c, "launches", lambda *a: None)
    monkeypatch.setattr(c, "run_arm", arm)
    monkeypatch.setattr(c, "patch_io500", lambda *a: tmp_path / "io500")
    rc = c.main(["--io500", str(tmp_path), "--config", str(ini), "--aeiou", str(tmp_path / "io500"), "--ranks-per-host", "2",
                 "--rounds", "1", "-o", str(tmp_path / "out"), *extra])
    return rc, ran


# a standard run's result files the counts are read from, two ranks
RESULTS = {"ior-easy-write.txt": "tasks               : 2\nxfersize            : 4096 bytes\nstonewalling pairs accessed min: 2 max: 2 --\n",
           "ior-hard-write.txt": "tasks               : 2\nstonewalling pairs accessed min: 3 max: 3 --\n",
           "mdtest-easy-write.txt": "2 tasks, 4 files\n", "mdtest-easy-write.csv": _csv(4),
           "mdtest-hard-write.txt": "2 tasks, 4 files\n", "mdtest-hard-write.csv": _csv(5), "find.csv": "runtime: 1 rate: 1\n",
           "ior-rnd4K-easy-read.txt": "tasks               : 2\nstonewalling pairs accessed min: 6 max: 6 --\n"}
COUNTS = {"transfers": 2, "xfer": 4096, "segments": 3, "easy_items": 4, "hard_items": 5, "reads": 6}


# settings of an IO500 configuration `suite` does not model, each by its source line in IO500 81c4196
UNFOLLOWED = """[global]
api = MPIIO
io-buffers-on-gpu = TRUE
dataPacketType = random
[ior-easy]
API = POSIX --posix.odirect
filePerProc = FALSE
uniqueDir = TRUE
[ior-hard-read]
collective = TRUE
[mdtest-hard]
files-per-dir = many
[find]
nproc = 1
pfind-parallelize-single-dir-access-using-hashing = TRUE
"""


def test_contest_refuses_the_settings_aeious_arm_cannot_follow_before_any_arm(tmp_path, monkeypatch, capsys):
    """With the aeiou arm in the contest, a setting that changes IO500's work and not the suite's is refused, every one
    named at once and no arm started; without it nothing is refused, and the values the suite models pass."""
    data = f"datadir = {tmp_path / 'data'}\n"
    config = UNFOLLOWED.replace("[global]\n", "[global]\n" + data)
    rc, ran = _contest_main(tmp_path, monkeypatch, config)
    err = capsys.readouterr().err
    assert (rc, ran) == (1, [])
    for setting in ("[global] api = MPIIO", "[global] io-buffers-on-gpu = TRUE", "[global] dataPacketType = random",
                    "[ior-easy] API = POSIX --posix.odirect", "[ior-easy] filePerProc = FALSE", "[ior-easy] uniqueDir = TRUE",
                    "[ior-hard-read] collective = TRUE", "[mdtest-hard] files-per-dir = many", "[find] nproc = 1",
                    "[find] pfind-parallelize-single-dir-access-using-hashing = TRUE"):
        assert f"{setting}: the aeiou arm" in err, (setting, err)
    assert "--arms" in err
    rc, ran = _contest_main(tmp_path, monkeypatch, config, "--arms", "io500", results=RESULTS)
    assert (rc, ran) == (0, [("io500", None)]), capsys.readouterr().err
    # md-workbench's and find-hard's settings bind in the mode that runs them
    extended = f"[global]\n{data}[mdworkbench]\nwaitingTime = 0.5\n[find-hard]\nnproc = 1\n"
    c = _contest()
    (tmp_path / "x.ini").write_text(extended)
    cfg = c.read_ini(tmp_path / "x.ini")
    assert c.unfollowed(cfg, False, 2) == []
    assert [x.split(": ")[0] for x in c.unfollowed(cfg, True, 2)] == ["[mdworkbench] waitingTime = 0.5", "[find-hard] nproc = 1"]
    # what the suite does is what these say
    (tmp_path / "x.ini").write_text("[global]\napi = posix\ndataPacketType = timestamp\nio-buffers-on-gpu = FALSE\n[ior-easy]\nAPI = POSIX\n"
                                    "filePerProc = true\nuniqueDir = 0\ntransferSize = 1m\n[ior-hard]\ncollective = FALSE\n"
                                    "[mdtest-hard]\nfiles-per-dir = 0\nn = 5\n[mdworkbench]\nwaitingTime = 0.0\n"
                                    "[find]\nnproc = 2\npfind-steal-next = TRUE\npfind-queue-length = 5\n")
    assert c.unfollowed(c.read_ini(tmp_path / "x.ini"), True, 2) == []


def test_contest_refuses_what_an_aeiou_arm_left_beside_the_data_before_any_arm(tmp_path, monkeypatch, capsys):
    """aeiou's results namespace, DATADIR.results, must start empty, and an aeiou arm that failed leaves it full: the
    next contest ran its IO500 arms and was refused at aeiou's gate (RC5). Without the aeiou arm nobody uses it."""
    config = f"[global]\ndatadir = {tmp_path / 'data'}\n"
    left = tmp_path / "data.results"
    left.mkdir()
    (left / "timestampfile").write_text("kept")
    rc, ran = _contest_main(tmp_path, monkeypatch, config, results=RESULTS)
    err = capsys.readouterr().err
    assert (rc, ran) == (1, []) and f"{left}: not empty (timestampfile)" in err, err
    assert (left / "timestampfile").read_text() == "kept"
    rc, ran = _contest_main(tmp_path, monkeypatch, config, "--arms", "io500", results=RESULTS)
    assert (rc, len(ran)) == (0, 1), capsys.readouterr().err


def test_contest_refuses_a_data_directory_whose_results_would_be_on_another_file_system(tmp_path, monkeypatch, capsys):
    """DATADIR.results is on the parent's file system, not the storage under test, when DATADIR is a mount point or a link
    to one: the timestamp file went to the client's disk, or aeiou refused its arm after IO500's (RC5)."""
    there = _apart_from(tmp_path)
    there.mkdir()
    (tmp_path / "data").symlink_to(there)
    try:
        config = f"[global]\ndatadir = {tmp_path / 'data'}\n"
        rc, ran = _contest_main(tmp_path, monkeypatch, config, results=RESULTS)
        err = capsys.readouterr().err
        assert (rc, ran) == (1, []) and f"{tmp_path / 'data.results'}: on another file system than {tmp_path / 'data'}" in err, err
        rc, ran = _contest_main(tmp_path, monkeypatch, config, "--arms", "io500", results=RESULTS)
        assert (rc, len(ran)) == (0, 1), capsys.readouterr().err
        shutil.rmtree(tmp_path / "out")
        # a directory below it has its results beside it
        rc, ran = _contest_main(tmp_path, monkeypatch, f"[global]\ndatadir = {tmp_path / 'data' / 'io500'}\n", results=RESULTS)
        assert (rc, len(ran)) == (0, 3), capsys.readouterr().err
    finally:
        shutil.rmtree(there)


def test_contest_tries_what_aeious_arm_needs_before_any_arm(tmp_path, monkeypatch, capsys):
    """Its hook's command, its suite, and its coordinator's port: each stopped the aeiou arm after IO500's had run."""
    data = f"[global]\ndatadir = {tmp_path / 'data'}\n"
    drop = data + "drop-caches = TRUE\ndrop-caches-cmd = echo no sudo here >&2 && exit 3\n"
    (tmp_path / "none").mkdir()
    with socket.socket() as s:
        s.bind(("", 0))
        s.listen()
        port = str(s.getsockname()[1])
        rc, ran = _contest_main(tmp_path, monkeypatch, drop, "--suite", str(tmp_path / "none"), "--hosts", "localhost,127.0.0.1",
                                "--coordinator-port", port)
    err = capsys.readouterr().err
    assert (rc, ran) == (1, []), err
    assert "echo no sudo here" in err and "exited 3: no sudo here" in err and "none/suite.ast.json: not there" in err, err
    assert f"--coordinator-port {port}: " in err, err
    # one host has no coordinator, and IO500's arms need none of it
    with socket.socket() as s:
        s.bind(("", 0))
        s.listen()
        rc, ran = _contest_main(tmp_path, monkeypatch, data, "--hosts", "localhost", "--coordinator-port", str(s.getsockname()[1]), results=RESULTS)
    assert (rc, len(ran)) == (0, 3), capsys.readouterr().err
    shutil.rmtree(tmp_path / "out")
    rc, ran = _contest_main(tmp_path, monkeypatch, drop, "--suite", str(tmp_path / "none"), "--arms", "io500", results=RESULTS)
    assert (rc, len(ran)) == (0, 1), capsys.readouterr().err


def test_contest_removes_the_results_directory_only_when_it_made_it(tmp_path):
    c = _contest()
    data, results = tmp_path / "data", tmp_path / "data.results"
    data.mkdir()
    for made in (True, False):
        results.mkdir(exist_ok=True)
        (results / "timestampfile").write_text("")
        c.leftovers(data, made)
        assert results.is_dir() is not made and not (results / "timestampfile").exists()


def test_contest_refuses_a_phase_switched_off_before_any_arm(tmp_path, monkeypatch, capsys):
    """The suite runs every phase of its mode, so with the aeiou arm `run = FALSE` on one, or a find by an external
    script (which leaves no find.csv), is refused before IO500's arm runs; a phase of the other mode may be off."""
    data = f"[global]\ndatadir = {tmp_path / 'data'}\n"
    rc, ran = _contest_main(tmp_path, monkeypatch, data + "[find]\nrun = FALSE\n[ior-easy]\nrun = 0\n[mdtest-hard-read]\nrun = false\n")
    err = capsys.readouterr().err
    assert (rc, ran) == (1, [])
    for s in ("[find] run = FALSE", "[ior-easy] run = 0", "[mdtest-hard-read] run = false"):
        assert f"{s}: the aeiou arm cannot follow it: the suite runs every phase" in err, err
    rc, ran = _contest_main(tmp_path, monkeypatch, data + "[find]\nexternal-script = /opt/find.sh\n")
    assert (rc, ran) == (1, []) and "[find] external-script = /opt/find.sh: the aeiou arm" in capsys.readouterr().err
    rc, ran = _contest_main(tmp_path, monkeypatch, data + "[find-easy]\nrun = FALSE\n[mdworkbench]\nrun = FALSE\n", results=RESULTS)
    assert rc == 0 and ran == [("io500", None), ("io500-unverified", COUNTS), ("aeiou", COUNTS)], capsys.readouterr().err


def test_contest_without_aeious_arm_takes_the_counts_of_the_phases_that_ran(tmp_path, monkeypatch, capsys):
    """IO500's two arms alone do the same work whatever is off: the unverified arm is set at the counts there are."""
    config = f"[global]\ndatadir = {tmp_path / 'data'}\n[find]\nrun = FALSE\n[ior-easy]\nrun = FALSE\n"
    some = {k: v for k, v in RESULTS.items() if not k.startswith(("ior-easy", "ior-rnd4K", "find"))}
    left = {"segments": 3, "easy_items": 4, "hard_items": 5}
    for results in (some, {**some, "find.csv": RESULTS["find.csv"]}):       # find may walk what the other writes left
        rc, ran = _contest_main(tmp_path, monkeypatch, config, "--arms", "io500,io500-unverified", results=results)
        assert (rc, ran) == (0, [("io500", None), ("io500-unverified", left)]), capsys.readouterr().err
        shutil.rmtree(tmp_path / "out")
    c = _contest()
    u = c.io500_config(c.read_ini(tmp_path / "x.ini"), "/res", counts=left)
    assert u["ior-hard"]["segmentCount"] == "3" and "blockSize" not in u["ior-easy"] and u["ior-easy"]["run"] == "FALSE"


def test_contest_names_the_phases_that_left_no_counts(tmp_path, monkeypatch, capsys):
    """An IO500 arm that ran without one of its phases (whatever the reason) stops the contest with the phases named."""
    some = {k: v for k, v in RESULTS.items() if not k.startswith(("ior-rnd4K", "find"))}
    rc, ran = _contest_main(tmp_path, monkeypatch, f"[global]\ndatadir = {tmp_path / 'data'}\n", results=some)
    err = capsys.readouterr().err
    assert rc == 1 and [x[0] for x in ran] == ["io500"] and "no result file of find, ior-rnd4K-easy-read" in err, err


def test_contest_keeps_the_finished_rounds_when_a_later_one_fails(tmp_path, monkeypatch, capsys):
    """contest.json was written after the last round alone: an arm failing in round 3 lost two rounds' hours (RC5)."""
    c = _contest()
    (tmp_path / "x.ini").write_text(f"[global]\ndatadir = {tmp_path / 'data'}\n")
    ran, stop = [], c.Refused("aeiou: exited [1]")

    def arm(args, name, hosts, rdir, *rest):
        ran.append((rdir.parent.name, name))
        if len(ran) == fails:
            (tmp_path / "data").mkdir()
            (tmp_path / "data" / "left").write_text("")
            raise stop
        return {"phases": {"find": (float(len(ran)), "kIOPS", 1.0)}, "formula": {}, "cpu_s": {"h": {"user": 1.0, "system": 1.0}}, "wall_s": 1.0}

    monkeypatch.setattr(c, "preflight", lambda *a: None)
    monkeypatch.setattr(c, "launches", lambda *a: None)
    monkeypatch.setattr(c, "run_arm", arm)
    monkeypatch.setattr(c.io500_counts, "writes", lambda d: ({}, None))
    monkeypatch.setattr(c, "patch_io500", lambda *a: None)

    def main(out):
        ran.clear()
        return c.main(["--io500", str(tmp_path), "--config", str(tmp_path / "x.ini"), "--aeiou", "/x", "--ranks-per-host", "1",
                       "-o", str(tmp_path / out), "--arms", "io500,io500-unverified", "--rounds", "3"]), capsys.readouterr()

    fails = 6
    rc, said = main("two")
    got = json.loads((tmp_path / "two" / "contest.json").read_text())
    assert rc == 1 and len(got["rounds"]) == 2 and (got["meta"]["rounds"], got["meta"]["rounds_asked"]) == (2, 3)
    assert got["summary"]["io500"]["phases"]["find"]["score"] == {"min": 1.0, "median": 2.5, "max": 4.0, "n": 2}
    assert "2 of the 3 round(s) asked" in (tmp_path / "two" / "contest.md").read_text()
    assert "aeiou: exited [1]" in said.err and "round 3, io500" in said.err and "rounds 1 to 2 stand" in said.err, said.err
    assert f"{tmp_path / 'data'}: holds what the arm left (left)" in said.err, said.err
    shutil.rmtree(tmp_path / "data")
    fails, stop = 2, OSError(28, "No space left on device", "r")
    rc, said = main("none")
    assert rc == 1 and not (tmp_path / "none" / "contest.json").exists() and "no round was finished" in said.err, said.err
    assert "No space left on device" in said.err
    fails = 0
    assert main("all")[0] == 0 and "3 round(s), each arm" in (tmp_path / "all" / "contest.md").read_text()


def test_contest_names_an_arm_that_left_no_summary_or_a_host_it_lost(tmp_path, monkeypatch):
    """Each was a traceback: IO500 exiting 0 with no result_summary.txt, and a host gone when its CPU is read."""
    c = _contest()
    with pytest.raises(c.Refused, match="io500: exited 0 and left no .*result_summary.txt"):
        _io500_arm(tmp_path, c, "#!/bin/sh\n")
    monkeypatch.setattr(c, "on", lambda host, argv: ["sh", "-c", "echo gone >&2; exit 255"])
    with pytest.raises(c.Refused, match="n2: its CPU time cannot be read: gone"):
        c.cpu_seconds("n2")


def test_contest_stopped_as_it_starts_a_program_ends_it(tmp_path):
    """A signal that came once a program was started and before its Popen was in hand left that program running (RC8: once in
    the full checks, on a busy machine): here it comes at the end of Popen's own constructor."""
    src = tmp_path / "io500"
    _fake_io500(src)
    for p, text in ((src / "io500", "#!/bin/sh\n"), (tmp_path / "mpirun", FAKE_MPIRUN), (tmp_path / "make", "#!/bin/sh\nexec sleep 300\n")):
        p.write_text(text)
        p.chmod(0o755)
    (tmp_path / "x.ini").write_text(f"[global]\ndatadir = {tmp_path / 'data'}\n")
    out = _apart_from(tmp_path)
    driver = tmp_path / "driver.py"
    driver.write_text(f"""import os, runpy, signal, subprocess, sys
class Popen(subprocess.Popen):
    def __init__(self, argv, *a, **k):
        super().__init__(argv, *a, **k)
        if argv == [{str(tmp_path / "make")!r}]:
            open({str(tmp_path / "pid")!r}, "w").write(str(self.pid))
            os.kill(os.getpid(), signal.SIGTERM)
subprocess.Popen = Popen
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
""")
    r = subprocess.run([sys.executable, str(driver), str(CONTEST), "--io500", str(src), "--config", str(tmp_path / "x.ini"), "--aeiou", "/bin/true",
                        "--ranks-per-host", "1", "--hosts", "localhost,127.0.0.1", "--mpirun", str(tmp_path / "mpirun"), "--make", str(tmp_path / "make"),
                        "--arms", "io500,io500-unverified", "-o", str(out)], capture_output=True, text=True, timeout=120)
    shutil.rmtree(out, ignore_errors=True)
    pid = int((tmp_path / "pid").read_text())
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pid = None
    assert pid is None, f"still running after the contest: {r.stderr}"
    assert r.returncode == 128 + signal.SIGTERM and "stopped by SIGTERM" in r.stderr, r.stderr


@pytest.mark.parametrize("sig", ["SIGTERM", "SIGHUP", "SIGINT"])
@pytest.mark.parametrize("at", ["io500", "aeiou", "make"])
def test_contest_stopped_by_a_signal_ends_what_it_started(tmp_path, sig, at):
    """TERM, HUP, or INT to contest.py left its mpirun and its aeious running on the storage, and INT was a traceback
    (RC5): each is ended first, with TERM, which aeiou answers by writing its report; one that will not end is killed."""
    sig = getattr(signal, sig)
    src = tmp_path / "io500"
    _fake_io500(src)
    hold = f"trap 'echo ended >> {tmp_path}/ended; exit 1' TERM; echo $$ >> {tmp_path}/pids; while :; do sleep 0.05; done"
    held = lambda name, first="": f"#!/bin/sh\n{first}{hold if name == at else ''}\n"
    say = ("r=$(dirname $1)/results; mkdir -p $r\n" +
           "".join(f"printf '%s' '{t}' > $r/{n}\n" for n, t in {**RESULTS, "result_summary.txt": ""}.items()))
    for p, text in ((src / "io500", held("io500", say)), (tmp_path / "mpirun", FAKE_MPIRUN), (tmp_path / "aeiou", held("aeiou", '[ "$1" = --version ] && exit\n')),
                    (tmp_path / "make", held("make", "touch io500; "))):
        p.write_text(text)
        p.chmod(0o755)
    (tmp_path / "x.ini").write_text(f"[global]\ndatadir = {tmp_path / 'data'}\n")
    out = _apart_from(tmp_path)
    p = None
    try:
        # two local names, so two aeious; a rank each, RESULTS' two
        p = subprocess.Popen([sys.executable, str(CONTEST), "--io500", str(src), "--config", str(tmp_path / "x.ini"), "--aeiou", str(tmp_path / "aeiou"),
                              "--ranks-per-host", "1", "--hosts", "localhost,127.0.0.1", "--coordinator-port", str(_free_port()), "--mpirun",
                              str(tmp_path / "mpirun"), "--make", str(tmp_path / "make"), "--arms", "io500,io500-unverified,aeiou" if at == "make" else "io500,aeiou",
                              "-o", str(out)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                             preexec_fn=lambda: [signal.signal(s, signal.SIG_DFL) for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)])
        n = 2 if at == "aeiou" else 1
        pids = tmp_path / "pids"
        until = time.monotonic() + 60
        while not (pids.exists() and len(pids.read_text().split()) == n) and p.poll() is None and time.monotonic() < until:
            time.sleep(0.02)
        p.send_signal(sig)
        try:
            said = p.communicate(timeout=60)[1]
        finally:
            left = []
            for pid in map(int, pids.read_text().split() if pids.exists() else ()):
                try:
                    os.kill(pid, signal.SIGKILL)
                    left.append(pid)
                except ProcessLookupError:
                    pass
        assert not left, f"still running after the contest: {left}"
        assert p.returncode == 128 + sig, said
        assert f"stopped by {sig.name}" in said and "Traceback" not in said, said
        assert (at == "make") is not ("no round was finished" in said), said
        assert (tmp_path / "ended").read_text().split() == ["ended"] * n
    finally:
        if p and p.poll() is None:
            p.kill()
        shutil.rmtree(out, ignore_errors=True)


def test_contest_leaves_a_signal_its_caller_ignores(tmp_path, monkeypatch):
    """Under `nohup` SIGHUP is ignored, and stays so: the terminal's end must not stop the contest."""
    seen, was = [], signal.getsignal(signal.SIGHUP)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        c = _contest()
        monkeypatch.setattr(c, "read_ini", lambda p: seen.extend(signal.getsignal(s) for s in (signal.SIGHUP, signal.SIGTERM)) or 1 / 0)
        with pytest.raises(ZeroDivisionError):
            c.main(["--io500", "x", "--config", "x", "--aeiou", "x", "--ranks-per-host", "1", "-o", str(tmp_path / "o")])
        assert seen == [signal.SIG_IGN, c.stop_on] and signal.getsignal(signal.SIGTERM) is not c.stop_on
    finally:
        signal.signal(signal.SIGHUP, was)


def test_contest_kills_what_will_not_end(tmp_path):
    c = _contest()
    c.STOP_S = 0.2
    p = c.start(["sh", "-c", "trap '' TERM; echo on; while :; do sleep 0.05; done"], None, subprocess.PIPE)
    assert p.stdout.readline() == b"on\n"
    c.end([p])
    assert p.returncode == -signal.SIGKILL
    p.stdout.close()


def test_contest_refuses_arms_it_does_not_know_and_a_contest_without_io500(capsys):
    c = _contest()
    for arms in ("aeiou,mpi", "aeiou"):
        with pytest.raises(SystemExit) as e:
            c.main(["--io500", "x", "--config", "x", "--aeiou", "x", "--ranks-per-host", "1", "-o", "x", "--arms", arms])
        assert e.value.code == 2
    assert "the arms are io500, io500-unverified, aeiou" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        c.main(["--io500", "x", "--config", "x", "--aeiou", "x", "--ranks-per-host", "0", "-o", "x"])


# --- the blind digest test's scorer (workloads/benchmarks/io500/kit/score_digest.py, stage B) -------

def _scorer():
    spec = importlib.util.spec_from_file_location("score_digest", IO500 / "kit" / "score_digest.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _hist(*values):
    """A size histogram as the digest writes it: quarter-octave buckets by lower bound, the max exact."""
    lower = _scorer().lower
    return {"buckets": [[lower(v), 1] for v in values], "n": len(values), "max": max(values) if values else 0}


def _template(path, *, fields=(), paths=1, write=(), read=(), offsets=None, bw=0, br=0, truncs=0):
    return {"template": path, "fields": [dict(name=chr(97 + i), **f) for i, f in enumerate(fields)], "paths": paths,
            "write_size": _hist(*write) if write else {"buckets": [], "n": 0, "max": 0},
            "read_size": _hist(*read) if read else {"buckets": [], "n": 0, "max": 0},
            "offsets": offsets or {}, "bytes_written": bw, "bytes_read": br,
            "space": {"truncating_opens": truncs, "ftruncate": 0, "truncate": 0, "fallocate": {}}}


def test_the_digest_scorer_checks_each_item_against_the_document():
    """Each check kind of the answer key, met and missed, over a document of the digest's shape;
    a judged item is left to a person, and an unknown check kind is refused."""
    s = _scorer()
    doc = {"templates": [
        _template("ior-easy/ior_file_easy.{a:08}", fields=[{"values": 4, "min": 0, "max": 3}], paths=4, write=[2097152],
                  read=[4096, 2097152], offsets={"sequential": 8, "positioned": 4}, bw=1, br=1),
        _template("ior-hard/file", write=[47008], read=[47008, 4096], offsets={"positioned": 7, "whole": 1}),
        _template("mdtest-easy/test-dir.{a}-{b}/mdtest_tree.{c}.{d}/file.mdtest.{e}.{f}", paths=4000),
        _template("results/timestampfile", truncs=1)],
        "sites": [{"template": 0, "kind": "bulk_write"}],
        "metrics": {"total": {"counts": {"open": 1, "readdir": 3}}}}
    item = lambda check: {"id": "X", "truth": "t", "source": "s", "check": check}
    got = lambda check: s.score_item(item(check), doc)
    assert got({"template": "ior-easy/ior_file_easy\\.\\{\\w:08\\}", "fields": [{"values": 4, "min": 0, "max": 3}], "paths": 4}) == ("met", [])
    assert got({"template": "ior-easy/ior_file_easy", "fields": [{"values": 5}]})[0] == "missed"
    assert got({"template": "ior-easy/ior_file_easy", "paths": 3})[1] == ["paths: 4, not 3"]
    assert got({"template": "nowhere/"}) == ("missed", ["no template matches `nowhere/`"])
    assert got({"template": "ior-easy/ior_file_easy", "write_sizes": [2097152], "read_sizes": [4096, 2097152]})[0] == "met"
    assert got({"template": "ior-hard/file", "read_sizes": [47008]})[1] == ["read sizes in buckets [4096, 40960], max 47008: not [47008]"]
    assert got({"template": "ior-hard/file", "write_sizes": [47000]})[1] == ["write sizes in buckets [40960], max 47008: not [47000]"]
    assert [s.lower(v) for v in (0, 3, 4, 5, 8, 47008, 2097152, 3901)] == [0, 3, 4, 5, 8, 40960, 2097152, 3584]
    assert got({"template": "ior-hard/file", "offsets_only": ["positioned"]})[1] == ["offsets {'positioned': 7, 'whole': 1}: not only ['positioned']"]
    assert got({"template": "ior-easy/ior_file_easy", "offsets_include": ["sequential", "positioned"]})[0] == "met"
    assert got({"template": "ior-easy/ior_file_easy", "offsets_include": ["whole"]})[0] == "missed"
    assert got({"template": "mdtest-easy/.*file\\.mdtest", "bytes_written": 0, "bytes_read": 0})[0] == "met"
    assert got({"template": "ior-easy/", "bytes_written": 0})[1] == ["bytes_written 1, not 0"]
    assert got({"ops_include": ["readdir"]})[0] == "met" and got({"ops_include": ["rmdir"]})[0] == "missed"
    assert got({"template": "ior-easy/", "site_kind": "bulk_write"})[0] == "met"
    assert got({"template": "ior-hard/", "site_kind": "bulk_write"})[1] == ["the sites of `ior-hard/` are [], not bulk_write"]
    assert got({"no_template": "^results/"})[1] == ["templates match `^results/`: results/timestampfile"]
    assert got({"no_template": "^nothing/"})[0] == "met"
    assert got({"no_truncation": True})[1] == ["truncation in results/timestampfile"]
    assert got("judged") == ("judged", [])
    with pytest.raises(ValueError, match="unknown check `oops`"):
        got({"oops": 1})


def test_the_digest_scorer_reports_every_item_and_the_committed_key_is_scorable(tmp_path, capsys):
    """The command scores a document against a key and prints a line an item and the tally; the
    key committed in the kit uses only the checks the scorer knows."""
    s = _scorer()
    key = json.loads((IO500 / "kit" / "digest_key.json").read_text())
    known = {"template", "fields", "paths", "write_sizes", "read_sizes", "offsets_only", "offsets_include", "bytes_written",
             "bytes_read", "ops_include", "site_kind", "no_template", "no_truncation"}
    for it in key["items"]:
        assert it["check"] == "judged" or set(it["check"]) <= known, it["id"]
    doc = {"templates": [_template("ior-hard/file", write=[47008], read=[47008], offsets={"positioned": 8})], "sites": [],
           "metrics": {"total": {"counts": {}}}}
    (tmp_path / "d.json").write_text(json.dumps(doc))
    small = {"aeiou_digest_key": 1, "items": [it for it in key["items"] if it["id"] in ("S3", "O1", "T1", "L1")]}
    (tmp_path / "k.json").write_text(json.dumps(small))
    rc = s.main([str(tmp_path / "d.json"), "--key", str(tmp_path / "k.json"), "-o", str(tmp_path / "score.json")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "T1  missed" in out and "S3  met" in out and "L1  judged" in out
    assert "2 met, 1 missed, 1 judged of 4" in out
    got = json.loads((tmp_path / "score.json").read_text())
    assert [r["id"] for r in got["items"]] == ["T1", "S3", "O1", "L1"] and got["tally"] == {"met": 2, "missed": 1, "judged": 1}
    assert s.main([str(tmp_path / "d.json")]) == 0                     # the kit's key by default


def test_the_committed_keys_offset_items_are_in_the_digests_words():
    """O2 and O3 as the digest says what IO500 does (stage B, 2026-12-17): a pass from offset 0 to
    the end is `whole`, not `sequential` (`digest.rs` `class`), and mdtest-hard's offsets are its
    items', not its directories' (opened with no offset)."""
    s = _scorer()
    key = {it["id"]: it for it in json.loads((IO500 / "kit" / "digest_key.json").read_text())["items"]}
    doc = {"templates": [
        _template("ior-easy/ior_file_easy.{a:08}", offsets={"whole": 8, "positioned": 4}),
        _template("mdtest-hard", offsets={"none": 1}),
        _template("mdtest-hard/test-dir.{a}-{b}", offsets={"none": 1}),
        _template("mdtest-hard/test-dir.{a}-{b}/mdtest_tree.{c}/file.mdtest.{d}.{e}", offsets={"whole": 8000}),
    ], "sites": [], "metrics": {"total": {"counts": {}}}}
    assert s.score_item(key["O2"], doc) == ("met", [])
    assert s.score_item(key["O3"], doc) == ("met", [])
    doc["templates"][0]["offsets"] = {"sequential": 8, "positioned": 4}   # a pass not from 0 is not IO500's
    assert s.score_item(key["O2"], doc)[0] == "missed"


# the bytes each read of a JPEG got, `Image.open(f).convert("RGB")` over `open(path, "rb")` (Pillow 12.3, traced 2026-12-31): {(buffer, file size): reads}
PILLOW_READS = {
    (4096, 1888): [1888, 0], (4096, 25976): [4096, 21880, 0], (4096, 354256): [4096, 61440] + [65536] * 4 + [26576, 0],
    (8192, 354256): [8192, 57344] + [65536] * 4 + [26576, 0], (32768, 354256): [32768, 32768] + [65536] * 4 + [26576, 0],
    (49152, 354256): [49152] * 7 + [10192, 0], (65536, 354256): [65536] * 5 + [26576, 0], (131072, 354256): [131072] * 2 + [92112, 0], (1 << 20, 354256): [354256, 0]}


def _pillow_reads(buf, size):
    """The rule those reads follow: a fill, the rest of the decoder's 64 KiB and then 64 KiB at a time past a buffer that divides it, else fills."""
    asks = [buf, 65536 - buf] if buf < 65536 and 65536 % buf == 0 else []
    got, pos = [], 0
    while True:
        ask = asks.pop(0) if asks else 65536 if buf < 65536 and 65536 % buf == 0 else buf
        got.append(min(ask, size - pos))
        pos += got[-1]
        if got[-1] == 0:
            return got


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
@pytest.mark.parametrize("buf", [4096, 8192, 32768, 49152, 65536, 131072, 1 << 20])
def test_file_per_sample_reads_a_jpeg_as_pillow_does_under_a_small_buffer(tmp_path, buf):
    """Pillow's decoder asks for 64 KiB at a time, which a smaller BufferedReader (`st_blksize` 4096: ext4, XFS, tmpfs)
    passes to the file whole; the abstract planned a read a buffer, 88 for the 8 of a 354,256-byte file (RC8). 131072 is what `open` buffers on them from Python 3.14."""
    for (b, size), got in PILLOW_READS.items():
        assert _pillow_reads(b, size) == got, (b, size)
    for median in (4096, 112640):
        r = _dry("input-pipeline/map/file-per-sample/file_per_sample.ast.json", tmp_path,
                 {"samples": 64, "batch": 8, "steps": 8, "workers": 1, "prefetch": 1, "step_time": 0, "sample_median": median, "walk": False, "hdr_read": buf}, "--gpu", "0")
        assert r.returncode == 0, r.stderr
        files = {}
        for name, got in re.findall(r"\bread (\S+\.jpg) .*-> (\d+)$", r.stdout, re.M):
            files.setdefault(name, []).append(int(got))
        assert len(files) == 64
        for name, got in files.items():
            assert got == _pillow_reads(buf, sum(got)), (name, median)


@pytest.mark.skipif(not RUNNER_BIN.exists(), reason="runner binary not built")
def test_faiss_params_of_an_exhaustive_search_are_ones_the_abstract_takes(monkeypatch, tmp_path):
    """Every list probed by every query (nprobe the lists', recall's baseline) has no slope: `zipf` of s -0.0 was written, which the
    abstract refuses, and a `lognormal` of sigma 0 where the lists are of one size (RC11). A uniform draw over the lists, and the least sigma."""
    np = pytest.importorskip("numpy")
    import argparse
    fp = _load(monkeypatch, FAISS / "params.py", "faiss_params")
    f = fp.params(argparse.Namespace(doc="d", threads=1, calls=20, batch=1, nprobe=8, set=["distance=1"]), np.array([2000] * 8),
                  np.array([range(8)] * 20), 32, ['9 1.0 read(5</o/populated.index>, ""..., 8192) = 8192 <0.000010>\n'], 8192)
    assert values_of(f)["list_pop"] == {"uniform": {"lo": 0, "hi": 8}} and values_of(f)["list_bytes"] == {"lognormal": {"median": 2000, "sigma": 0.01, "min": 2000, "max": 2000}}
    (tmp_path / "p.json").write_text(json.dumps(f))
    ast = FAISS.parent / "faiss_ivf_ondisk.ast.json"
    from aeiou import params as P
    assert P.check(json.loads(ast.read_text()), f) == []
    r = subprocess.run([str(RUNNER_BIN), "dry-run", str(ast), "--params-file", str(tmp_path / "p.json"), "--replicas", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
