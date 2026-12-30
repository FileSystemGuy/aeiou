"""`aeiou-trace`: the metrics of an `strace` against their definitions (`runner/REFERENCE.md`
§10) on hand-written traces, the ports of the runner's histogram and stack distance, the
comparison's distances, and, when `strace` and the runner binary are there, the trace of
`aeiou run` against the same abstract's `aeiou dry-run --metrics-json`: everything that
does not depend on the order must be equal."""
import importlib.util
import json, re
import os
import pathlib
import random
import shutil
import subprocess
import sys
import tempfile

import pytest

from aeiou.params import values_of

HERE = pathlib.Path(__file__).resolve().parent
BUILDER = HERE.parent
ROOT = BUILDER.parent
sys.path.insert(0, str(BUILDER))

import aeiou  # noqa: E402
from aeiou import catalog, trace  # noqa: E402
from aeiou.nodes import BuildError  # noqa: E402
from aeiou.trace import LogHist  # noqa: E402

RUNNER = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou"))
TRACE_BIN = pathlib.Path(os.environ.get("AEIOU_TRACE") or RUNNER.with_name("aeiou-trace"))
WORKLOADS = ROOT / "workloads"

# every test here reads its traces through the runner's aeiou-trace, the Rust port of what was
# this package's parser (DESIGN_REVIEW.md §3.89); these tests are its acceptance tests
pytestmark = pytest.mark.skipif(not TRACE_BIN.exists(), reason="needs the runner binary aeiou-trace")


def tool(args, stdin=None):
    """`aeiou-trace` with `args`."""
    return subprocess.run([str(TRACE_BIN), *map(str, args)], input=stdin, capture_output=True, text=True)


def cli(args):
    """`aeiou-trace` with `args`, its output where `capsys` reads it; the exit status."""
    r = tool(args)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode


def _text(lines):
    return "".join(line if line.endswith("\n") else line + "\n" for line in lines)


def metrics_of(lines, roots, block=None, exclude=(), cwd=None, instance_roots=(), chain_gap_us=None):
    """`aeiou-trace metrics` of a trace given as lines, its document without `trace`; a refusal
    (nothing under the roots) as a `BuildError` in the binary's words."""
    args = ["metrics", "-", *[x for r in roots for x in ("--root", r)], *[x for g in exclude for x in ("--exclude", g)]]
    args += ["--cwd", cwd] if cwd else []
    args += ["--metrics-block", block] if block else []
    args += [x for p in instance_roots for x in ("--instance-root", p)]
    args += ["--chain-gap-us", chain_gap_us] if chain_gap_us is not None else []
    r = tool(args, stdin=_text(lines))
    if r.returncode:
        raise BuildError(r.stderr.strip())
    d = json.loads(r.stdout)
    d.pop("trace")
    return d


def compare(a, b):
    """The rows of `aeiou-trace compare --json` of two documents' numbers (`total`s, or two actor
    templates'): `(metric, a, b, distance)`; a refusal as a `BuildError` in the binary's words."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="aeiou-compare-") as d:
        pa, pb = pathlib.Path(d, "a.json"), pathlib.Path(d, "b.json")
        pa.write_text(json.dumps({"aeiou_metrics": 2, "total": a}))
        pb.write_text(json.dumps({"aeiou_metrics": 2, "total": b}))
        r = tool(["compare", pa, pb, "--json"])
    if r.returncode:
        raise BuildError(r.stderr.strip().removeprefix("aeiou-trace compare: "))
    return [(x["metric"], x["a"], x["b"], x["distance"]) for x in json.loads(r.stdout)["rows"]]


# The notes of a trace that prints its calls' bytes or an execve's lists, as these fixtures
# do as strace does by default (brief item 62, DESIGN_REVIEW.md §3.97; runner/aeiou/tests hold
# them): set aside where a test is about the other notes.
SECRET_NOTES = ("buffer_contents_printed", "execve_arguments_printed", "trace_may_hold_secrets")


def other_notes(notes):
    return {k: v for k, v in notes.items() if k not in SECRET_NOTES}


def metrics_of_export(lines):
    """The metrics of an exported trace file given as lines."""
    return metrics_of(lines, [])


def write_export(path, header, events):
    """An exported trace written as `aeiou-trace export` writes it; its sha256."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "wb") as out:
        for doc in (header, *events):
            line = (json.dumps(doc, separators=(",", ":")) + "\n").encode()
            h.update(line)
            out.write(line)
    return h.hexdigest()


def ast_path(name):
    """The committed AST `name`, wherever its mechanism lives under workloads/ (DESIGN_REVIEW.md §3.66)."""
    return next(WORKLOADS.rglob(f"{name}.ast.json"))


def case_dir(name, case):
    """A case of the mechanism whose AST is `name`: its parameter set and its captures."""
    return ast_path(name).parent / "cases" / case


# the captures of the slot-model abstract `lmcache_local_disk`'s cases, kept as the KV kit's evidence since it
# was retired (2026-11-14, DESIGN_REVIEW.md §3.99, the addendum "The slot model retired"): <case>/<capture>/, and
# each case's fit as <case>/fitted.json, a capture's as its fitted.json
KIT_CAPTURES = WORKLOADS / "kvcache" / "lmcache-local-disk" / "kit" / "captures"


# the dry run's block metrics, which the captures taken before 2026-10-22 (aeiou_metrics 1, 4 KiB
# blocks) are compared on: they have no extents (DESIGN_REVIEW.md §3.79)
V1_BLOCKS = ["--metrics-block", "4096"]


def total(text, **kw):
    kw.setdefault("roots", ["/d"])
    return metrics_of(text.strip().splitlines(), **kw)


def test_loghist_is_the_runners():
    for v in [0, 1, 2, 3, 4, 5, 7, 8, 4096, 4097, 5000, 6143, 6144, 1 << 40, (1 << 64) - 1]:
        lo = LogHist.lower(v)
        assert lo <= v and (v < 4 or (v - lo) <= 0.25 * lo), v
    assert LogHist.lower(4096) == 4096 and LogHist.lower(6144) == 6144 and LogHist.lower(5000) == 4096
    h = LogHist()
    for v in range(1, 101):
        h.add(v * 4096)
    assert h.max == 100 * 4096


# DESIGN_REVIEW.md §3.79, as `tests/metrics.rs`'s `extents_by_hand`: a 1 MiB file read in four
# fills, its first fill alone, then all of it again
BY_HAND = "\n".join(
    [f'1 openat(AT_FDCWD, "/d/f", O_RDONLY) = 3</d/f>'] + [f'1 read(3</d/f>, ""..., 262144) = 262144'] * 4 + ['1 close(3</d/f>) = 0']
    + [f'1 openat(AT_FDCWD, "/d/f", O_RDONLY) = 3</d/f>', '1 read(3</d/f>, ""..., 262144) = 262144', '1 close(3</d/f>) = 0']
    + [f'1 openat(AT_FDCWD, "/d/f", O_RDONLY) = 3</d/f>'] + [f'1 read(3</d/f>, ""..., 262144) = 262144'] * 4 + ['1 close(3</d/f>) = 0'])


def test_extents_by_hand():
    k, m = 1 << 10, 1 << 20
    d = total(BY_HAND)
    assert (d["aeiou_metrics"], d["block"]) == (2, None)
    t = d["total"]
    assert "reuse_distance_bytes" not in t and "popularity_blocks" not in t
    r = t["reuse_extents"]
    assert r["first_touch"] == {"read": m, "write": 0}
    assert r["read_after_read"]["n"] == m + 256 * k and r["read_after_read"]["buckets"] == [[256 * k, 256 * k], [m, m]]
    assert (r["whole"], r["partial"]) == (m, 256 * k)
    p = t["popularity_bytes"]
    assert p["counts"] == [[3, 256 * k], [2, 768 * k]] and (p["distinct"], p["accesses"], p["max"]) == (m, 3 * 256 * k + 2 * 768 * k, 3)
    b = total(BY_HAND, block=4096)
    assert b["block"] == 4096 and b["total"]["popularity_blocks"]["counts"] == [[3, 64], [2, 192]]
    assert b["total"]["reuse_extents"] == r


SEQUENTIAL = """
100 1700000001.000000 openat(AT_FDCWD</cwd>, "/d/a", O_RDONLY|O_CLOEXEC) = 3</d/a> <0.000010>
100 1700000001.000100 fstat(3</d/a>, {st_mode=S_IFREG|0644, st_size=10000, ...}) = 0 <0.000010>
100 1700000001.000200 read(3</d/a>, "x"..., 4096) = 4096 <0.000010>
100 1700000001.000300 read(3</d/a>,  <unfinished ...>
101 1700000001.000350 openat(AT_FDCWD</cwd>, "/etc/hosts", O_RDONLY) = 4</etc/hosts> <0.000010>
101 1700000001.000360 read(4</etc/hosts>, "y"..., 4096) = 100 <0.000010>
100 1700000001.000400 <... read resumed>"x"..., 4096) = 4096 <0.000100>
100 1700000001.000500 read(3</d/a>, "x"..., 4096) = 1808 <0.000010>
100 1700000001.000600 read(3</d/a>, "", 4096) = 0 <0.000010>
100 1700000001.000700 lseek(3</d/a>, 0, SEEK_SET) = 0 <0.000010>
100 1700000001.000800 read(3</d/a>, "x"..., 100) = 100 <0.000010>
100 1700000001.000900 pread64(3</d/a>, "x"..., 200, 8192) = 200 <0.000010>
100 1700000001.001000 close(3</d/a>) = 0 <0.000010>
100 1700000001.001100 stat("/d/missing", 0x7ffc) = -1 ENOENT (No such file or directory) <0.000010>
100 1700000001.001200 +++ exited with 0 +++
"""


def test_positions_runs_and_reuse():
    d = total(SEQUENTIAL)
    t = d["total"]
    assert d["aeiou_metrics"] == 2 and d["source"] == "strace" and d["order"] == "completion"
    # only /d counts; the failed stat is an op, as an expected error is in the abstract
    assert t["counts"] == {"close": 1, "fstat": 1, "lseek": 1, "open": 1, "read": 6, "stat": 1}
    assert t["ops"] == 11 and t["bytes_read"] == 4096 + 4096 + 1808 + 100 + 200
    # request sizes are what was asked for, the EOF read included
    assert t["request_size"]["read"]["buckets"] == [[96, 1], [192, 1], [4096, 4]]
    # runs: 0..10000 in three ops, then the re-read at 0, then the pread at 8192
    assert sorted(map(tuple, t["run_length"]["read"]["bytes"]["buckets"])) == [(96, 1), (192, 1), (8192, 1)]
    assert t["run_length"]["read"]["ops"]["buckets"] == [[1, 2], [3, 1]]
    assert t["run_length"]["read"]["multi_op_bytes"] == 10000
    # extents: 10,000 bytes first; the 100 at 0 again after the two fills since (5,904 bytes)
    # plus their own, the 200 at 8192 after those 100 plus their own; both re-read part of
    # the first pass, which is left with 9,700 bytes
    r = t["reuse_extents"]
    assert r["first_touch"] == {"read": 10000, "write": 0}
    assert r["read_after_read"]["buckets"] == [[LogHist.lower(300), 200], [LogHist.lower(6004), 100]]
    assert (r["whole"], r["partial"]) == (0, 300)
    assert t["popularity_bytes"]["counts"] == [[2, 300], [1, 9700]] and t["popularity_objects"]["counts"] == [[6, 1]]
    # blocks 0, 1, 2 first; block 0 again after three distinct blocks, block 2 after two
    b = total(SEQUENTIAL, block=4096)["total"]
    assert b["reuse_distance_bytes"]["first_touch"] == {"read": 3, "write": 0}
    assert b["reuse_distance_bytes"]["read_after_read"]["buckets"] == [[2 * 4096, 1], [3 * 4096, 1]]
    assert b["popularity_blocks"]["counts"] == [[2, 2], [1, 1]]
    # tid 101 appears with no clone in the trace: noted, and harmless here
    assert other_notes(d["notes"]) == {"threads_without_clone": 1}


THREADS = """
200 1700000002.000000 openat(AT_FDCWD</d>, "w", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3</d/w> <0.000010>
200 1700000002.000100 clone3({flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD, child_tid=0x7f, stack=0x7f, stack_size=0x1000}, 88 <unfinished ...>
201 2.000200 write(3</d/w>, "a"..., 4096) = 4096 <0.000010>
200 1700000002.000300 <... clone3 resumed> => {parent_tid=[201]}, 88) = 201 <0.000200>
200 1700000002.000400 write(3</d/w>, "b"..., 4096) = 4096 <0.000010>
201 2.000500 write(3</d/w>, "c"..., 4096) = 4096 <0.000010>
200 1700000002.000600 dup(3</d/w>) = 4</d/w> <0.000010>
200 1700000002.000700 write(4</d/w>, "d"..., 4096) = 4096 <0.000010>
200 1700000002.000800 fsync(4</d/w>) = 0 <0.000010>
200 1700000002.000900 pread64(3</d/w>, "a"..., 4096, 0) = 4096 <0.000010>
200 1700000002.001000 mkdir("sub", 0755) = 0 <0.000010>
200 1700000002.001100 chdir("/d/sub") = 0 <0.000010>
200 1700000002.001200 unlinkat(AT_FDCWD</d/sub>, "../w", 0) = 0 <0.000010>
200 1700000002.001300 openat(AT_FDCWD</d/sub>, "/d", O_RDONLY|O_DIRECTORY) = 5</d> <0.000010>
200 1700000002.001400 getdents64(5</d>, 0x55 /* 3 entries */, 32768) = 80 <0.000010>
200 1700000002.001500 getdents64(5</d>, 0x55 /* 0 entries */, 32768) = 0 <0.000010>
200 1700000002.001600 close(5</d>) = 0 <0.000010>
"""


def test_threads_share_positions_and_contexts_own_runs():
    d = total(THREADS, cwd="/d")
    t = d["total"]
    assert t["counts"] == {"close": 1, "fsync": 1, "mkdir": 1, "open": 2, "read": 1, "readdir": 1, "unlink": 1, "write": 4}
    assert t["bytes_written"] == 4 * 4096 and d["contexts"] == 2
    # one shared position: the four writes are 16 KiB first touched
    r = t["reuse_extents"]
    assert r["first_touch"] == {"read": 0, "write": 4 * 4096}
    # the read of the first 4 KiB comes 12 KiB after its write, plus its own; it re-reads all of
    # thread 201's first run
    assert r["read_after_write"]["buckets"] == [[4 * 4096, 4096]] and (r["whole"], r["partial"]) == (4096, 0)
    # a run belongs to the thread that issues it: 201 wrote 0 and 2 (two runs), 200 wrote 1 and 3
    assert t["run_length"]["write"]["ops"]["buckets"] == [[1, 4]]


AIO = """
300 1700000003.000000 openat(AT_FDCWD</d>, "idx", O_RDONLY|O_DIRECT) = 3</d/idx> <0.000010>
300 1700000003.000100 io_submit(0x7f00, 2, [{aio_data=0x1, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</d/idx>, aio_buf=0x7f, aio_nbytes=4096, aio_offset=0}, {aio_data=0x2, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</d/idx>, aio_buf=0x7f, aio_nbytes=4096, aio_offset=40960}]) = 2 <0.000010>
300 1700000003.000200 io_getevents(0x7f00, 2, 2, [{data=0x2, obj=0x7f10, res=4096, res2=0}, {data=0x1, obj=0x7f20, res=4096, res2=0}], NULL) = 2 <0.000050>
300 1700000003.000300 io_submit(0x7f00, 2, [{aio_data=0x1, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</d/idx>, aio_buf=0x7f, aio_nbytes=4096, aio_offset=8192}, {aio_data=0x2, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</d/idx>, aio_buf=0x7f, aio_nbytes=4096, aio_offset=0}]) = 2 <0.000010>
300 1700000003.000400 io_getevents(0x7f00, 2, 2, [{data=0x1, obj=0x7f10, res=4096, res2=0}, {data=0x2, obj=0x7f20, res=100, res2=0}], NULL) = 2 <0.000050>
300 1700000003.010000 io_submit(0x7f00, 1, [{aio_data=0x1, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</d/idx>, aio_buf=0x7f, aio_nbytes=4096, aio_offset=4096}]) = 1 <0.000010>
300 1700000003.010100 io_submit(0x7f00, 1, [{aio_data=0x9, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</d/idx>, aio_buf=0x7f, aio_nbytes=4096, aio_offset=4096}]) = 1 <0.000010>
"""


def test_io_submit_is_fan_out_and_chains_need_a_gap():
    d = total(AIO)
    t = d["total"]
    assert t["fan_out"] == {"1": 2, "2": 2} and t["depth"] == {}
    assert "depth_not_computed" in d["notes"]
    # results come from io_getevents (the short one too); the two never reaped are taken as complete
    assert t["counts"]["read"] == 6 and t["bytes_read"] == 3 * 4096 + 100 + 2 * 4096
    assert d["notes"]["aio_results_assumed_complete"] == 2
    # 9.6 ms between the second round's end and the third submit: a 1 ms gap cuts there
    assert total(AIO, chain_gap_us=1000)["total"]["depth"] == {"2": 2}
    assert total(AIO, chain_gap_us=50_000)["total"]["depth"] == {"4": 1}


def test_an_aio_context_no_io_submit_names_is_noted():
    # strace classes no AIO call in `%desc`: a trace taken with `-e trace=%file,%desc,…` and
    # `io_setup` but not `io_submit` shows the context made and none of its requests
    setup = '300 1700000002.900000 io_setup(64, [0x7f00]) = 0 <0.000100>\n'
    lost = setup + "\n".join(l for l in AIO.strip().splitlines() if "io_submit" not in l and "io_getevents" not in l)
    d = total(lost)
    assert d["total"]["counts"] == {"open": 1}
    assert d["notes"] == {"aio_contexts_without_io_submit": 1}
    header, _ = trace.export_of(lost.strip().splitlines(), "/d")
    assert header["notes"]["aio_contexts_without_io_submit"] == 1
    # the context used: no note; one made outside every instance: none either
    assert "aio_contexts_without_io_submit" not in total(setup + AIO)["notes"]
    with pytest.raises(BuildError, match="no call under --root /d"):
        total(lost, instance_roots=[999])


FORKED = """
400 1700000004.000000 clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|CLONE_CHILD_SETTID|SIGCHLD, child_tidptr=0x7f) = 401 <0.000100>
400 1700000004.000100 clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|CLONE_CHILD_SETTID|SIGCHLD, child_tidptr=0x7f) = 402 <0.000100>
401 1700000004.000200 openat(AT_FDCWD</d>, "a", O_RDONLY) = 3</d/a> <0.000010>
402 1700000004.000300 openat(AT_FDCWD</d>, "a", O_RDONLY) = 3</d/a> <0.000010>
401 1700000004.000400 read(3</d/a>, "x"..., 4096) = 4096 <0.000010>
402 1700000004.000500 read(3</d/a>, "x"..., 4096) = 4096 <0.000010>
401 1700000004.000600 read(3</d/a>, "x"..., 4096) = 4096 <0.000010>
400 1700000004.000700 openat(AT_FDCWD</d>, "a", O_RDONLY) = 3</d/a> <0.000010>
"""


def test_instances_are_process_trees():
    one = total(FORKED)["total"]
    # one instance: 402's read of the first 4 KiB re-reads 401's, part of 401's run
    r = one["reuse_extents"]
    assert r["first_touch"]["read"] == 2 * 4096 and r["read_after_read"]["n"] == 4096 and (r["whole"], r["partial"]) == (0, 4096)
    d = total(FORKED, instance_roots=[401, 402])
    two = d["total"]
    # two instances: no reuse within either; the sharing shows as popularity; the parent is outside
    assert d["instances"] == 2 and two["counts"] == {"open": 2, "read": 3}
    assert two["reuse_extents"]["first_touch"]["read"] == 3 * 4096 and two["reuse_extents"]["read_after_read"]["n"] == 0
    assert two["popularity_bytes"]["counts"] == [[2, 4096], [1, 4096]]
    assert d["notes"]["calls_outside_instances"] == 1


def test_exclude_and_other_roots():
    lines = ["1 openat(AT_FDCWD, \"/d/.aeiou-dataset.json\", O_RDONLY) = 3</d/.aeiou-dataset.json>", "1 read(3</d/.aeiou-dataset.json>, \"\"..., 100) = 100"]
    for i in range(400):
        lines.append(f'1 pread64(4</d/big>, ""..., 4096, {4096 * (i % 100)}) = 4096')
    d = metrics_of(lines, ["/d"], exclude=[".aeiou*"])
    assert d["total"]["counts"] == {"read": 400} and d["notes"] == {"descriptors_without_open": 1}
    # four passes over 400 KiB, each a run that re-reads the one before whole
    r = d["total"]["reuse_extents"]
    assert r["first_touch"]["read"] == 100 * 4096 and r["read_after_read"]["buckets"] == [[LogHist.lower(100 * 4096), 300 * 4096]]
    assert (r["whole"], r["partial"]) == (300 * 4096, 0)
    with pytest.raises(BuildError, match="no call under --root /elsewhere"):
        metrics_of(lines, ["/elsewhere"])


def test_compare_distances(tmp_path, capsys):
    a = total(SEQUENTIAL)
    same = compare(a["total"], a["total"])
    assert same and all(r[3] in (0.0, None) for r in same)
    b = total(SEQUENTIAL.replace("4096) = 4096", "8192) = 4096"))
    rows = {r[0]: r for r in compare(a["total"], b["total"])}
    # two of six requests moved from the 4096 bucket to the 8192 one
    assert rows["request size, read (p50 / p90 / p99)"][3] == pytest.approx(2 / 6)
    assert rows["mix: reads / data ops"][3] == 0.0
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a))
    pb.write_text(json.dumps(b))
    assert cli(["compare", str(pa), str(pb)]) == 0
    assert cli(["compare", str(pa), str(pb), "--max-distance", "0.1", "--only", "request size"]) == 1
    assert "largest distance 0.333" in capsys.readouterr().out


def test_compare_takes_the_sections_both_documents_have(tmp_path, capsys):
    """Extent rows where both documents have extents, block rows where both have blocks
    (a capture taken before 2026-10-22 has only those), and a pair with neither refused
    (DESIGN_REVIEW.md §3.79)."""
    ext, blk = total(BY_HAND), total(BY_HAND, block=4096)
    old = {**blk, "aeiou_metrics": 1, "total": {k: v for k, v in blk["total"].items() if k not in ("reuse_extents", "popularity_bytes")}}
    names = lambda a, b: [r[0] for r in compare(a["total"], b["total"])]
    both = names(ext, blk)
    assert "extent reuse: partial re-reads / bytes read again" in both and "popularity, bytes: accesses to the top 1 %" in both
    assert "extent reuse distance, read after read (p50 / p90 / p99)" in both
    assert not any(n.startswith(("reuse", "popularity, blocks")) for n in both)
    legacy = names(old, blk)
    assert "reuse: read after read / block reads" in legacy and not any(n.startswith("extent") or n.startswith("popularity, bytes") for n in legacy)
    with pytest.raises(BuildError, match="no locality metrics in common"):
        compare(old["total"], ext["total"])
    # two block sizes are refused where only the blocks are in common
    pa, pb, pc = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.json"
    pa.write_text(json.dumps(old))
    pb.write_text(json.dumps(total(BY_HAND, block=8192)))
    pc.write_text(json.dumps({**total(BY_HAND, block=8192), "block": 8192}))
    assert cli(["compare", str(pa), str(pb)]) == 1
    assert "block sizes differ (4096 and 8192)" in capsys.readouterr().err
    assert cli(["compare", str(pb), str(pc)]) == 0


def _strace_works():
    if not shutil.which("strace"):
        return False
    return subprocess.run(["strace", "-f", "-o", os.devnull, "true"], capture_output=True).returncode == 0


needs_run = pytest.mark.skipif(not RUNNER.exists() or not _strace_works(), reason="needs the runner binary and a working strace")


# the LMCache abstracts' defaults until 2026-10-23, required since (their unsettled cases chat-64-slots): the
# values a test does not give, before its own (the runner's last `--param` of a name wins)
LMCACHE_OLD = ["context=8192", "prefill_per_token=40000", "decode_per_token=12000000", "prefill_step=8192", "retain=5000",
               'turn_in={"empirical": {"values": [1, 4, 6, 7, 9, 10, 11, 13, 15, 17, 19, 22, 26, 31, 39, 50, 68, 107, 214, 944], "weights": %s}}' % ([1] * 20),
               'turn_out={"empirical": {"values": [12, 34, 62, 92, 119, 148, 175, 201, 225, 248, 271, 294, 317, 342, 370, 407, 454, 519, 615, 785], "weights": %s}}' % ([1] * 20),
               'sys_pop={"zipf": {"s": 1.1}}']

# diskann_search's defaults until 2026-10-23, required since (no case holds them): the values a test does
# not give, before its own; `n` 24,995 is the 5,000 sectors the old `nodes=5000` gave
DISKANN_SEARCH_OLD = ["dim=128", "degree=64", "pq_code=32", "beam=4", "node_cache=0", "rerank=500000",
                      'hops={"empirical": {"values": [24, 25, 26, 27, 28, 29, 30], "weights": [1, 135, 536, 269, 47, 9, 2]}}',
                      'entry={"hotset": {"fraction": 2e-7, "weight": 1.0}}', 'near={"hotset": {"fraction": 1e-5, "weight": 1.0}}']


@needs_run
@pytest.mark.parametrize(
    "name, seed, params",
    [
        ("file_per_sample", 7, ["samples=600", "batch=4", "workers=2", "prefetch=2", "steps=12", "step_time=105000000", "sample_median=112640"]),
        ("lmcache_shared_fs", 5, LMCACHE_OLD + ["sys_prompts=3", "sys_tokens=6", "chunk_bytes=262144", "concurrency=3", "warm=4", "requests=8",
                              'reuse={"mixture": [{"weight": 0.3, "dist": null}, {"weight": 0.7, "dist": {"const": 2}}]}',
                              'keep={"empirical": {"values": [0, 50, 100], "weights": [1, 1, 1]}}']),
        ("diskann_search", 9, DISKANN_SEARCH_OLD + ["n=24995", "threads=2", "queries=6"]),
    ],
)
def test_trace_of_the_runner_matches_its_dry_run(tmp_path, name, seed, params):
    ast = ast_path(name)
    root = tmp_path / "root"
    root.mkdir()
    common = [str(ast), "--replicas", "1", *[x for p in params for x in ("--param", p)]]
    run = lambda *a: subprocess.run([*map(str, a)], capture_output=True, text=True)
    r = run(RUNNER, "datagen", *common, "--root", root)
    assert r.returncode == 0, r.stderr
    dry = tmp_path / "dry.json"
    # the run reads st_blksize from the storage (hdr_read and inv_read in file_per_sample): the dry run is told it
    r = run(RUNNER, "dry-run", *common, "--seed", seed, "--metrics-json", dry, "--st-blksize", os.stat(root).st_blksize)
    assert r.returncode == 0, r.stderr
    st = tmp_path / "strace.txt"
    r = run("strace", "-f", "-ttt", "-T", "-yy", "-e", "trace=%file,%desc,%process,io_setup,io_submit,io_getevents,io_destroy", "-o", st, RUNNER, "run", *common, "--seed", seed, "--root", root, "--time-scale", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    out = tmp_path / "trace.json"
    assert cli(["metrics", str(st), "--root", str(root), "--exclude", "*.aeiou-*", "-o", str(out)]) == 0
    t, d = json.loads(out.read_text())["total"], json.loads(dry.read_text())
    assert d["source"] == "dry-run"
    d = d["total"]
    # the op multiset of the data path, and everything that is a sum over it
    for kind in ("read", "write"):
        assert t["counts"].get(kind, 0) == d["counts"].get(kind, 0), kind
    assert (t["bytes_read"], t["bytes_written"]) == (d["bytes_read"], d["bytes_written"])
    assert t["request_size"] == d["request_size"]
    for unit in ("popularity_bytes", "popularity_objects"):
        assert t[unit]["counts"] == [list(c) for c in d[unit]["counts"]], unit
    first = lambda m: sum(m["reuse_extents"]["first_touch"].values())
    assert first(t) == first(d)
    # runs belong to a context: a thread there, a sub-actor here, the same ops either way. A pool
    # thread runs sub-actor k of every fork in turn (runner/REFERENCE.md §4), so when a fork's last
    # read and the next fork's first are adjacent in one file and no other thread's call lands
    # between them (timing: 1 in 3 to 1 in 40 under CPU contention, 2026-10-07), the strace sees
    # one run where the dry run sees two. The ops and bytes in runs are the same either way.
    for kind, rd in d["run_length"].items():
        rt = t["run_length"][kind]
        total = lambda h: round(h["n"] * h["mean"])
        assert (total(rt["ops"]), total(rt["bytes"])) == (total(rd["ops"]), total(rd["bytes"])), kind
        assert 0 <= rd["ops"]["n"] - rt["ops"]["n"] <= 2, (kind, rt, rd)
    # what a block's previous access was depends on the order (the real one against the
    # round-robin): the shares are close, not equal. The distance histograms are not bounded
    # here: on these configurations a kind has a few dozen samples, and on a host with two
    # cores the real interleaving of three sub-actors put one of them at 0.6 (CI, 2026-10-01).
    rows = [r for r in compare(t, d) if r[0].startswith("extent reuse:")]
    assert rows and all(r[3] is None or r[3] <= 0.5 for r in rows), rows

    # the `trace` node (DESIGN_REVIEW.md §3.58): the strace exported as a trace file, an
    # abstract that is that one node, and the runner's dry run of it in line order must
    # compute the strace's own metrics; then the trace runs against the same corpus with
    # the fingerprint of its dry run. Under libaio the strace's metrics count an io_submit
    # member when it is reaped and the file counts it at submission, so the reuse-distance
    # histograms of that pair differ by the reordering within a round, and so, now and then,
    # does a run (two adjacent sector reads); all else is equal.
    exported = tmp_path / "exported.jsonl"
    r = tool(["export", st, "--root", root, "--exclude", "*.aeiou-*", "-o", exported])
    assert r.returncode == 0, r.stderr
    sha = next(line.split()[1] for line in r.stdout.splitlines() if line.startswith("sha256 "))
    node_ast = tmp_path / "node.ast.json"
    node_ast.write_text(json.dumps({"ast": "0.36", "name": f"trace_{name}", "doc": "the exported trace", "params": {}, "datasets": {},
                                    "actors": {"app": {"count": 1, "body": [{"trace": {"file": exported.name, "sha256": sha}}]}}}))
    node_dry = tmp_path / "node.dry.json"
    r = run(RUNNER, "dry-run", node_ast, "--replicas", "1", "--metrics-json", node_dry)
    assert r.returncode == 0, r.stderr
    nd = json.loads(node_dry.read_text())["total"]
    assert cli(["metrics", str(exported), "-o", str(tmp_path / "ex.json")]) == 0
    ex = json.loads((tmp_path / "ex.json").read_text())["total"]
    assert nd == ex, "the runner's walk of the file and the Python reader's disagree"
    strip = lambda m: {k: v for k, v in m.items() if k not in ("reuse_extents", "run_length")} if name == "diskann_search" else m
    assert strip(t) == strip(nd), "the trace node's dry run is not the strace's metrics"
    fp = next(line.split()[1] for line in r.stdout.splitlines() if line.startswith("fingerprint "))
    # one thread per lane under sync; one task per lane on an event loop, a group's members
    # in flight together, under io_uring and libaio: the same run either way
    for backend in ("sync", "io_uring", "libaio"):
        r = run(RUNNER, "run", node_ast, "--replicas", "1", "--root", root, "--time-scale", "0", "--clean-namespaces", "--posix", backend)
        assert r.returncode == 0, backend + "\n" + r.stdout + r.stderr
        assert f"fingerprint {fp}" in r.stdout, backend + "\n" + r.stdout
        assert "never CLOSED" in r.stdout


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_small_file_abstract_matches_the_trace_of_the_real_loader(tmp_path):
    """`workloads/input-pipeline/map/file-per-sample`: DataLoader + ImageFolder on NFS, traced 2026-10-01.
    The abstract at the fitted parameters has the application's op mix exactly but for the
    one listing of the dataset root; the corpus of real JPEGs is near the abstract's size
    distribution, not equal to it, and the order differs."""
    case = case_dir("file_per_sample", "imagefolder-jpeg")
    dry = tmp_path / "dry.json"
    r = subprocess.run([str(RUNNER), "dry-run", str(ast_path("file_per_sample")), "--replicas", "1",
                        "--params-file", str(case / "params.json"), "--metrics-json", str(dry), *V1_BLOCKS], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t, d = json.loads((case / "captures/2026-10-01/trace.metrics.json").read_text())["total"], json.loads(dry.read_text())["total"]
    root_listing = {"open": 1, "fstat": 1, "readdir": 1, "close": 1}
    assert {k: v - root_listing.get(k, 0) for k, v in t["counts"].items()} == d["counts"]
    assert t["request_size"]["read"]["buckets"] == d["request_size"]["read"]["buckets"]
    rows = compare(t, d)
    assert max(r[3] for r in rows if r[3] is not None) <= 0.06, rows

    assert tool(["compare", tmp_path / "absent.json", dry]).stderr.startswith("aeiou-trace compare: ")


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
@pytest.mark.parametrize("which, reuse", [("140MiB", 0.3), ("8MiB", 0.07)])
def test_large_sample_abstract_matches_the_trace_of_np_load(tmp_path, which, reuse):
    """`workloads/input-pipeline/map/npy-per-sample`: `np.load(...)["x"]` on NFS, traced 2026-10-01.
    The abstract draws its sizes, the corpus has its own, so the counts are near, not equal
    (they are exact per file: `ABSTRACTS.md` §2). Sixteen files say little about the reuse
    distance; 256 say more."""
    case = case_dir("npy_per_sample", f"npy-{which.lower()}")
    dry = tmp_path / "dry.json"
    r = subprocess.run([str(RUNNER), "dry-run", str(ast_path("npy_per_sample")), "--replicas", "1",
                        "--params-file", str(case / "params.json"), "--metrics-json", str(dry), *V1_BLOCKS], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t, d = json.loads((case / "captures/2026-10-01/trace.metrics.json").read_text())["total"], json.loads(dry.read_text())["total"]
    listing = {"open": 1, "fstat": 1, "readdir": 1, "close": 1}       # glob lists the root too; the abstract lists the sample directories (one here)
    for k, v in t["counts"].items():
        v -= listing.get(k, 0)
        assert abs(v - d["counts"].get(k, 0)) <= 0.01 * v, k
    for name, _, _, dist in compare(t, d):
        if dist is not None:
            assert dist <= (reuse if name.startswith("reuse distance") else 0.01), name


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_checkpoint_write_abstract_matches_the_trace_of_dcp_save(tmp_path):
    """`workloads/checkpointing/dcp-save`: `torch.distributed.checkpoint.save` on two ranks,
    traced 2026-10-01. Every call on the shard files and `.metadata` is in the abstract; the
    path checks around `mkdir` that it cannot express are listed here (`ABSTRACTS.md` §3)."""
    case = case_dir("dcp_save", "toy-6-items")
    dry = tmp_path / "dry.json"
    r = subprocess.run([str(RUNNER), "dry-run", str(ast_path("dcp_save")), "--replicas", "2",
                        "--params-file", str(case / "params.json"), "--metrics-json", str(dry), *V1_BLOCKS], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t, d = json.loads((case / "captures/2026-10-01/trace.metrics.json").read_text())["total"], json.loads(dry.read_text())["total"]
    not_modeled = {
        "mkdir": 2,   # once in the job: the step directory's parent is absent (ENOENT), then made
        "stat": 8,    # per rank and checkpoint the parent (4); the rank that lost the mkdir, the directory (2); the root, first time (2)
    }
    assert {k: v - not_modeled.get(k, 0) for k, v in t["counts"].items()} == d["counts"]
    assert t["bytes_written"] == d["bytes_written"]
    assert t["request_size"]["write"]["buckets"] == d["request_size"]["write"]["buckets"]
    assert max(r[3] for r in compare(t, d) if r[3] is not None) <= 0.05


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
@pytest.mark.parametrize("which, bytes_off", [("mixed-9-items", 0), ("small-last-6-items", 88), ("name-order-17-items", 0)])
def test_checkpoint_restore_abstract_matches_the_trace_of_dcp_load(tmp_path, which, bytes_off):
    """`workloads/checkpointing/dcp-load`: `torch.distributed.checkpoint.load` on two ranks, traced
    2026-10-01. Every call on the shard files and `.metadata` is in the abstract, with its
    count; the check of the checkpoint's parent directory is not (`ABSTRACTS.md` §4). A small
    last item has its zip records 44 bytes nearer its ends than `rec2` and `tail_back` say,
    which is 88 bytes over two ranks. `name-order` has 17 items, read in the sorted order of
    their names across runs of small ones longer than the buffer: the buffer chain."""
    case = case_dir("dcp_load", which)
    dry = tmp_path / "dry.json"
    r = subprocess.run([str(RUNNER), "dry-run", str(ast_path("dcp_load")), "--replicas", "2",
                        "--params-file", str(case / "params.json"), "--metrics-json", str(dry), *V1_BLOCKS], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t, d = json.loads((case / "captures/2026-10-01/trace.metrics.json").read_text())["total"], json.loads(dry.read_text())["total"]
    not_modeled = {"stat": 2}   # per rank, the parent of the checkpoint directory (and an `access`, which the trace metrics do not count)
    assert {k: v - not_modeled.get(k, 0) for k, v in t["counts"].items() if v != not_modeled.get(k)} == d["counts"]
    assert d["bytes_read"] - t["bytes_read"] == bytes_off
    assert t["request_size"]["read"]["buckets"] == d["request_size"]["read"]["buckets"]
    assert max(r[3] for r in compare(t, d) if r[3] is not None) <= 0.05


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_model_load_abstract_matches_the_trace_of_from_pretrained(tmp_path):
    """`workloads/model-loading/safetensors-load`: `from_pretrained` on five safetensors shards, traced
    2026-10-01. The library maps the shards and issues no `read` on them, so the trace has the
    calls around the mappings and the small JSON files, and nothing of the tensor bytes
    (`ABSTRACTS.md` §4)."""
    case = case_dir("safetensors_load", "gpt2-random")
    dry = tmp_path / "dry.json"
    r = subprocess.run([str(RUNNER), "dry-run", str(ast_path("safetensors_load")), "--replicas", "1",
                        "--params-file", str(case / "params.json"), "--metrics-json", str(dry)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t, d = json.loads((case / "captures/2026-10-01/trace.metrics.json").read_text())["total"]["counts"], json.loads(dry.read_text())["total"]["counts"]
    for op in ("open", "close", "fstat", "ioctl", "lseek", "fadvise"):
        assert t[op] == d[op], op
    assert d["read"] - t["read"] == 2 * 5 + 76   # through the mappings, unseen by strace: 8 bytes and the header per shard, 76 tensors
    assert t["stat"] - d["stat"] == 25           # not modeled: directories (the model's 12 times, the two above each shard), a second stat of two JSON files, the probe for an unsharded model.safetensors


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_ivf_abstract_matches_the_trace_of_faiss_search(tmp_path):
    """`workloads/vector-search/faiss-ivf-ondisk`: `faiss.read_index` and 20 searches over
    `OnDiskInvertedLists`, traced 2026-10-01. FAISS maps the lists file and issues no call on
    it, so the trace has the index file's reads and the two opens, and nothing of the lists
    (`ABSTRACTS.md` §6)."""
    case = case_dir("faiss_ivf_ondisk", "sift1m-ivf1024-pq32")
    dry = tmp_path / "dry.json"
    r = subprocess.run([str(RUNNER), "dry-run", str(ast_path("faiss_ivf_ondisk")), "--replicas", "1",
                        "--params-file", str(case / "params.json"), "--metrics-json", str(dry)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t, d = json.loads((case / "captures/2026-10-01/trace.metrics.json").read_text())["total"]["counts"], json.loads(dry.read_text())["total"]["counts"]
    assert {k: v for k, v in d.items() if k != "read"} == {k: v for k, v in t.items() if k != "read"}
    assert d["read"] - t["read"] == 20 * 64 * 2   # through the mapping, unseen by strace: ids and codes of 64 lists per query


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
@pytest.mark.parametrize("which, reads_off", [("nocache", 0.02), ("cache", 0.04)])
def test_diskann_search_abstract_matches_the_trace(tmp_path, which, reads_off):
    """`workloads/vector-search/diskann-search`: 1,000 queries through DiskANN's `PQFlashIndex`,
    traced 2026-10-02 without a node cache and with 10,000 nodes cached. The abstract issues
    full rounds of `beam` reads where the search skips nodes it already holds, so it reads a
    little more; the load's small files (pivots, medoids, centroids, metadata) are not
    modeled (`ABSTRACTS.md` §5)."""
    case = case_dir("diskann_search", f"sift1m-{which}")
    dry = tmp_path / "dry.json"
    r = subprocess.run([str(RUNNER), "dry-run", str(ast_path("diskann_search")), "--replicas", "1",
                        "--params-file", str(case / "params.json"), "--metrics-json", str(dry), *V1_BLOCKS], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t, d = json.loads((case / "captures/2026-10-02/trace.metrics.json").read_text())["total"], json.loads(dry.read_text())["total"]
    tc, dc = t["counts"], d["counts"]
    assert 0 <= (dc["read"] - tc["read"]) / tc["read"] <= reads_off
    small = {"open": 8, "close": 9, "lseek": 28, "stat": 9, "fstat": 3, "ioctl": 1}   # the unmodeled small files
    assert {k: tc[k] - dc.get(k, 0) for k in small} == small
    share = lambda m: m["fan_out"]["4"] / sum(m["fan_out"].values())
    assert share(t) > 0.85 and share(d) > 0.85
    rows = {r[0]: r[3] for r in compare(t, d)}
    assert rows["request size, read (p50 / p90 / p99)"] <= 0.001
    assert rows["popularity, blocks: accesses to the top 1 %"] <= 0.01
    assert rows["reuse: first touches / block reads"] <= 0.06


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_diskann_build_abstract_matches_the_trace(tmp_path):
    """`workloads/vector-search/diskann-build`: `build_disk_index` on SIFT1M in 13 shards, traced
    2026-10-02. The data path agrees to a part in a thousand; the shards are modeled at one
    size and the files' small headers and probes are not modeled (`ABSTRACTS.md` §7)."""
    case = case_dir("diskann_build", "sift1m-13-shards")
    dry = tmp_path / "dry.json"
    r = subprocess.run([str(RUNNER), "dry-run", str(ast_path("diskann_build")), "--replicas", "1",
                        "--params-file", str(case / "params.json"), "--metrics-json", str(dry), *V1_BLOCKS], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t, d = json.loads((case / "captures/2026-10-02/trace.metrics.json").read_text())["total"], json.loads(dry.read_text())["total"]
    for k in ("read", "write", "lseek"):
        assert abs(t["counts"][k] - d["counts"][k]) / t["counts"][k] < 0.001, k
    for k in ("bytes_read", "bytes_written"):
        assert abs(t[k] - d[k]) / t[k] < 0.001, k
    rows = {r[0]: r[3] for r in compare(t, d)}
    for k in ("request size, read (p50 / p90 / p99)", "request size, write (p50 / p90 / p99)",
              "run length, read: bytes in multi-op runs", "reuse: read after write / block reads"):
        assert rows[k] <= 0.01, (k, rows[k])
    # 13 unlinks of files already gone and one of a file this abstract does not write
    assert t["counts"]["unlink"] - d["counts"]["unlink"] == 14


def test_kv_cache_fitted_parameters_are_what_fit_py_takes_from_the_logs(tmp_path):
    """The ShareGPT case's `params.json` is `fit.py` on its capture's two logs: the load's, and
    LMCache's line per request from the server's. `keep` is a product-limit estimate: a
    conversation the engine held whole is a lower bound on what it would have kept. Each capture
    of 2026-11-05, under either source, gives the values of 2026-10-02's."""
    case, kit = KIT_CAPTURES / "sharegpt-chat", KIT_CAPTURES.parent
    have = json.loads((case / "fitted.json").read_text())
    # the model's on its GPU, which the replay does not measure, and the system prompts' popularity,
    # which two prompts do not fit: the values the abstract's defaults held until 2026-10-23, not fitted
    unfitted = ["prefill_per_token=40000", "decode_per_token=12000000", "prefill_step=8192", 'sys_pop={"zipf": {"s": 1.1}}']
    for c in ("2026-11-05", "2026-11-05-strace"):
        cap, out = case / c, tmp_path / f"{c}.json"
        r = subprocess.run([sys.executable, str(kit / "fit.py"), str(cap / "replay.log"), str(cap / "lmcache.log"), "--set", "chunk_bytes=3145728",
                            *[x for s in unfitted for x in ("--set", s)], "--doc", have["doc"], *[x for k, v in have["provenance"]["conditions"].items() if k != "slots_per_engine"
                                                    for x in ("--condition", f"{k}={json.dumps(v)}")], "-o", str(out)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert json.loads(out.read_text()) == have, c
    p = values_of(have)
    assert p["reuse"]["mixture"][1]["dist"] == {"const": 8} and p["requests"] == 300 and p["context"] == 4096
    keep = p["keep"]["empirical"]["values"]
    assert keep == sorted(keep) and keep[-1] == p["context"] and keep.count(208) == 13      # 208: the system prompt's tokens past its whole chunk, all the engine kept
    spec = importlib.util.spec_from_file_location("kv_fit", kit / "fit.py")
    fit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit)
    # uncensored: the sample's own equal shares; a censored observation moves its weight to the larger ones
    assert fit.kept([(10, False), (20, False), (30, False), (40, False)], 4, 99)["empirical"]["values"] == [10, 20, 30, 40]
    assert fit.kept([(10, False), (20, True), (30, False), (40, True)], 4, 100)["empirical"]["values"] == [10, 30, 65, 100]


def test_agentx_replay_logs_give_each_request_what_the_engine_held_when_admitted(monkeypatch):
    """`workloads/kvcache/lmcache-local-disk`: the AgentX replay through vLLM and LMCache (2026-10-07,
    run again 2026-10-08 with each session's own tokens and both prefixes shared, DESIGN_REVIEW.md
    §3.63, and 2026-11-05 under each source with each session's share fixed): 8 sessions at 128k
    context, 2 GiB of engine KV. LMCache logs a lookup
    at every step a request waits for KV memory, the held prefix falling as the running requests
    evict it; a request's is its last lookup before its first load or store. The kit's LMCache
    log keeps those two lines per request (and the first lookup, and the lines of the fit's conditions). The capture's `fitted.json` is `agentx.py fit
    --replay` on these logs and the corpus (not committed; the kit's README has the command)."""
    monkeypatch.syspath_prepend(str(KIT_CAPTURES.parent))
    agentx = importlib.import_module("agentx")
    for c in ("replay-2gib-pool", "replay-2gib-pool-strace"):              # the eBPF source and strace, the same replay
        cap = KIT_CAPTURES / "agentx" / c
        sessions, sent = agentx.replayed(cap / "replay.log", cap / "lmcache.log")
        assert sessions == 8 and len(sent) == 233
        assert sum(1 for _, held in sent.values() if held == 0) == 48       # the engine held nothing, not even a shared prefix
        p = values_of(json.loads((cap / "fitted.json").read_text()))
        assert (p["concurrency"], p["requests"], p["context"], p["sys_local"], p["sys_prompts"], p["sub_prompts"]) == (8, 29, 131072, False, 1, 1)
        # the main agent's chains opening with its prefix, a sub-agent's, neither (side runs' chains apart, §3.64 note of 2026-11-06)
        assert p["kind"]["empirical"]["weights"] == [8, 0, 8] and p["side_kind"]["empirical"]["weights"] == [0, 7, 19]
        assert p["keep"]["empirical"]["values"].count(0) == 7               # of 20 shares: nothing held past the chain's base


def test_agentx_replay_fits_record_the_engine_they_were_fitted_at(monkeypatch):
    """What an engine holds is its KV pool against its load (DESIGN_REVIEW.md §3.64): a fit of
    `keep`, `sys_held`, and `sub_held` records the pool, the model, the CPU tier (0, LMCache's
    `local_cpu` off), the slots one engine serves, and the replay's seconds per token, as its
    provenance; `agentx.py log` keeps the lines of the server's log they come from. The same
    replay at 2 GiB and at 6 GiB of engine KV (3x the tokens), each under the eBPF source and
    strace (2026-11-05): the larger pool held more of every conversation, so fewer requests
    found nothing held."""
    monkeypatch.syspath_prepend(str(KIT_CAPTURES.parent))
    agentx = importlib.import_module("agentx")
    fit = importlib.import_module("fit")
    for which, pool, n, nothing in (("replay-2gib-pool", 174752, 233, 48), ("replay-2gib-pool-strace", 174752, 233, 48),
                                    ("replay-6gib-pool", 524288, 233, 26), ("replay-6gib-pool-strace", 524288, 233, 26)):
        cap = KIT_CAPTURES / "agentx" / which
        sessions, sent = agentx.replayed(cap / "replay.log", cap / "lmcache.log")
        assert sessions == 8 and len(sent) == n and sum(1 for _, held in sent.values() if held == 0) == nothing
        c = fit.conditions(cap / "lmcache.log", sessions)
        c_in, c_out = agentx.service(cap / "replay.log")
        c.update(latency_s_per_prompt_token=float("%.3g" % c_in), latency_s_per_reply_token=float("%.3g" % c_out))
        assert json.loads((cap / "fitted.json").read_text())["provenance"]["conditions"] == c
        assert (c["engine_pool_tokens"], c["cpu_tier_bytes"], c["model"]) == (pool, 0, "Qwen/Qwen2.5-0.5B-Instruct")


def test_agentx_hold_simulation_evicts_a_freed_tail_first_and_preempts_the_last_admitted(monkeypatch):
    """`agentx.simulate`, vLLM's prefix cache as `agentx.py holds` runs it (DESIGN_REVIEW.md §3.64):
    a request's blocks freed tail first, so its head is evicted last; with nothing free to
    evict, the last admitted running request is preempted and its blocks freed."""
    monkeypatch.syspath_prepend(str(KIT_CAPTURES.parent))
    agentx = importlib.import_module("agentx")
    blocks = {"a": ["a1", "a2"], "b": ["b1", "b2", "b3"], "c": ["a1", "a2"]}
    held, preempted = agentx.simulate([(0, 1, "a"), (1, 0, "a"), (2, 1, "b"), (3, 0, "b"), (4, 1, "c")], blocks, dict.fromkeys(blocks, 0), 4)
    assert (held, preempted) == ({"a": 0, "b": 0, "c": 1}, 0)            # b evicted a2, a's tail; a1 stayed
    blocks = {"x": ["x1", "x2", "x3"], "y": ["y1", "y2"], "z": ["x1", "x2"]}
    held, preempted = agentx.simulate([(0, 1, "x"), (1, 1, "y"), (2, 0, "y"), (3, 1, "z")], blocks, dict.fromkeys(blocks, 0), 4)
    assert (held, preempted) == ({"x": 0, "y": 0, "z": 2}, 1)            # y preempted x, whose tail x3 went first


def test_agentx_hold_simulation_never_passes_the_pool(monkeypatch):
    """A request's hits taken out of the free queue still count toward the pool: `simulate` took
    them out before it counted the room it needed, so the pool held one block more for each
    (found 2026-11-12 holding the runner's GPU tier to it, DESIGN_REVIEW.md §3.99, the note
    "Tiers as general pieces"). Four blocks: `b` finds a1 and a2 free and adds two, so a3 and a4
    are evicted, and `c` finds none of a3."""
    monkeypatch.syspath_prepend(str(KIT_CAPTURES.parent))
    agentx = importlib.import_module("agentx")
    blocks = {"a": ["a1", "a2", "a3", "a4"], "b": ["a1", "a2", "b1", "b2"], "c": ["a3"]}
    held, preempted = agentx.simulate([(0, 1, "a"), (1, 0, "a"), (2, 1, "b"), (3, 0, "b"), (4, 1, "c")], blocks, dict.fromkeys(blocks, 0), 4)
    assert (held, preempted) == ({"a": 0, "b": 2, "c": 0}, 0)


def test_agentx_hold_simulation_keeps_what_the_admitted_request_found(monkeypatch):
    """A request's hits are held (vLLM's `touch`) before room is made for the rest, so a request preempted for it
    does not free the block both use. `simulate` counted the room first (RC5): preempting x freed a1, which was then
    evicted and held at once, and w, whose blocks were needed, stayed."""
    monkeypatch.syspath_prepend(str(KIT_CAPTURES.parent))
    agentx = importlib.import_module("agentx")
    blocks = {"w": ["b1", "b2"], "x": ["a1"], "y": ["a1", "a2"]}
    held, preempted = agentx.simulate([(0, 1, "w"), (1, 1, "x"), (2, 1, "y")], blocks, dict.fromkeys(blocks, 0), 3)
    assert (held, preempted) == ({"w": 0, "x": 0, "y": 1}, 2)


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_kv_tiered_issues_storage_ops_on_g3_alone(tmp_path):
    """`lmcache_local_disk_tiered` (2026-11-13, DESIGN_REVIEW.md §3.99 note "The tiered abstract
    committed"): G1 (vLLM's pool) and G2 (LMCache's host DRAM) are tiers of the plan with no
    namespace and no eviction body, so their hits, stores, drops, and evictions shape the counts and
    issue nothing; every op on a path is on G3's `kv` namespace: its hits read, what it takes
    written, its victims unlinked, each victim a file it wrote. Small tiers so that G2 drops, G3
    evicts, and G1 (just above the longest context) loses chunks to G3's reads.

    Since 2026-11-23 (brief item 70) its calls and its rules are those of LMCache's multi-process
    server with one `fs_native` adapter, the `_g4` abstract's with G4 left out: a store is
    `NAME.tmp` opened `O_WRONLY|O_CREAT|O_TRUNC` with mode 0644, one write, a close, and a rename
    to `NAME.data`, never of a chunk G3 holds; a load open, one read, close; a `stat` of every
    key looked up and before every store; the adapter's four workers carrying all of them but
    the unlinks; the lookup and the load two spans in turn; no `direct` parameter, the adapter's
    own `O_DIRECT` option not traced. The in-process connector's calls it had before (Python's
    `open` with its `fstat`, `ioctl`, `lseek`; the `O_DIRECT` path) are in `kit/captures/`."""
    case = case_dir("lmcache_local_disk_tiered", "agentx-tiered")
    out = tmp_path / "trace.jsonl"
    r = subprocess.run([str(RUNNER), "dry-run", str(ast_path("lmcache_local_disk_tiered")), "--replicas", "1", "--seed", "1",
                        "--params-file", str(case / "params.json"), "--param", "sessions_copy=6", "--param", "slots=6",
                        "--param", "chunk_bytes=4096", "--param", "g1_bytes=16384000", "--param", "g2_bytes=1228800",
                        "--param", "g3_bytes=12288000", "--emit-trace", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    recs = [json.loads(line) for line in out.read_text().splitlines()[1:]]
    ops, paths, written, unlinked = {}, set(), set(), set()
    for o in recs:
        ops[o["op"]] = ops.get(o["op"], 0) + 1
        if "path" in o:
            paths.add(o["path"].split("/")[0])
            if o["op"] == "rename":
                written.add(o["to"])
            elif o["op"] == "unlink":
                unlinked.add(o["path"])
    assert paths == {"kv"}
    assert set(ops) == {"mkdir", "stat", "open", "read", "write", "close", "rename", "unlink"} and ops["mkdir"] == 1   # the server's G3 directory (item 84)
    assert ops["read"] > 0 and ops["write"] > 0 and ops["unlink"] > 0
    assert ops["open"] == ops["close"] == ops["read"] + ops["write"] and ops["rename"] == ops["write"]
    assert unlinked <= written
    opens = [o for o in recs if o["op"] == "open"]
    stores = [o for o in opens if "WRONLY" in o["flags"]]
    assert all(o["flags"] == ["WRONLY", "CREAT", "TRUNC"] and o["mode"] == 0o644 and o["path"].endswith(".tmp") for o in stores)
    assert all(o["flags"] == ["RDONLY"] and o["path"].endswith(".data") for o in opens if "WRONLY" not in o["flags"])
    assert sorted((o["path"], o["to"]) for o in recs if o["op"] == "rename") == sorted((o["path"], o["path"][:-4] + ".data") for o in stores)
    # a chunk G3 holds is never written again: a file is renamed into place once between unlinks
    live = set()
    for o in recs:
        if o["op"] == "rename":
            assert o["to"] not in live, o
            live.add(o["to"])
        elif o["op"] == "unlink":
            live.discard(o["path"])
    # every file written was statted, and more keys are statted than written (the lookups)
    statted = {o["path"] for o in recs if o["op"] == "stat"}
    assert written <= statted and ops["stat"] > 2 * ops["write"]
    # the adapter's four workers carry the stats, loads, and stores; the unlinks are on other lanes
    workers = {o["lane"] for o in recs if o["op"] in ("stat", "open", "rename")}
    assert len(workers) == 4 and not workers & {o["lane"] for o in recs if o["op"] == "unlink"}
    ast = json.loads(ast_path("lmcache_local_disk_tiered").read_text())
    assert "direct" not in ast["params"] and ast["ast"] == "0.43"       # 0.43 its bands and classes tables (G33), 0.30 since the timeline follows the run (2026-11-29), 0.31 a node's (item 84), 0.35 its groups (item 87), 0.37 a load point (item 83 (i)'s stage 4), 0.38 its tiers a state (stage 5), 0.39 its turns and counts, 0.40 its sites by binding (item 91)
    # a cache a layer (contract 0.29): no `probe`, no tier; G2's own run is a `holds` and its `run`
    assert not list(walk(ast, "probe")) and '"tier' not in json.dumps(ast["actors"])
    assert [c["name"] for t in walk(ast, "timeline") for c in t["caches"]] == ["g2", "g3", "g1"]
    held = list(walk(ast, "holds"))
    assert held and [h["cache"] for h in held] == ["g2", "g2", "g3"] * (len(held) // 3)
    # a request's time to first token (brief item 83 (i)'s stage 4): `ttft`, and `ttft_main` or
    # `ttft_sub` over the same, of the slot and G1's wait, the lookup, the loads, and the prefill
    spans = [g["measure"] for g in walk(ast, "group") if "measure" in g]
    # contract 0.39: the main agent's request a part of its turn, key 0, closed by the turn's last step
    turns = [g for g in walk(ast, "group") if g.get("measure") == "turn"]
    assert len(turns) == 1 and turns[0]["key"] == 0 and "close" in turns[0], turns
    spans = [m for m in spans if m != "turn"]
    paths = [spans[i:i + 6] for i in range(0, len(spans), 6)]
    assert paths and len(spans) == 6 * len(paths) and [p[1] for p in paths] == ["ttft_main"] + ["ttft_helper"] * 2 + (["ttft_sub"] + ["ttft_helper"] * 2) * 2, spans
    assert all(p[0] == "ttft" and p[2:] == ["admit", "lookup", "load", "prefill"] for p in paths), spans
    assert not [s for s in walk(ast, "store") if s.get("present") == "renew"]


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
@pytest.mark.parametrize("name, case, extra", [("lmcache_local_disk_tiered", "agentx-tiered", []),
                                               ("lmcache_local_disk_tiered_g4", "agentx-tiered-g4", ["--param", "g4_bytes=1228800000"])])
def test_kv_history_starts_at_a_steady_state_with_its_caches_warm(name, case, extra):
    """The steady-state start (brief item 97 (b), decided 2026-12-26; DESIGN_REVIEW.md §3.100, "B measured"): of
    the history H, a request whose demand-clock start is before -H_c (`history_cache_s`) keeps its demand's time and
    does nothing else; one in [-H_c, -h) (`history_full_s`, h) does its caches' work alone, no slot, prefill queue, or
    recompute, on G3 no lookup or load (G4's stay, their answers binding what follows, planned and never issued);
    from -h everything. The demand never moves, so the same requests are judged; with `history_cache_s` 0 the history
    is walked whole, as before, whatever h is."""
    c = case_dir(name, case)
    base = [str(RUNNER), "dry-run", str(ast_path(name)), "--replicas", "1", "--seed", "1", "--params-file", str(c / "params.json"),
            "--param", "sessions_copy=6", "--param", "slots=6", "--param", "chunk_bytes=4096", "--param", "g1_bytes=16384000",
            "--param", "g2_bytes=1228800", "--param", "g3_bytes=12288000", "--param", "history_s=1200", *extra]

    def run(**kw):
        r = subprocess.run(base + [a for k, v in kw.items() for a in ("--param", f"{k}={v}")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        out = r.stdout.splitlines()
        line = lambda head: next(x for x in out if x.startswith(head))                          # noqa: E731
        hist = re.search(r"read ([0-9.]+) (\w+)\s+written ([0-9.]+) (\w+)", line("history:"))
        size = lambda v, u: float(v) * {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}[u]   # noqa: E731
        return dict(demand=line("demand "), requests=line("count requests:"), fingerprint=line("fingerprint "),
                    read=size(*hist.group(1, 2)), written=size(*hist.group(3, 4)),
                    floor=[x for x in out if x.startswith("group ttft:")])
    whole = run()
    assert whole["read"] > 0 and whole["written"] > 0
    assert run(history_full_s=600) == whole                     # H_c 0: the whole history walked, h inert
    warm = run(history_cache_s=1200)                            # every request of the history its caches' work alone
    assert (warm["demand"], warm["requests"]) == (whole["demand"], whole["requests"])
    g3 = name == "lmcache_local_disk_tiered"
    assert warm["written"] > 0 and (warm["read"] == 0) == g3
    part = run(history_cache_s=1200, history_full_s=300)        # the last 300 s in full
    assert (part["demand"], part["requests"]) == (whole["demand"], whole["requests"])
    assert not g3 or warm["read"] < part["read"] <= whole["read"]
    late = run(history_cache_s=300)                             # before -300 s nothing but the demand's time
    assert (late["demand"], late["requests"]) == (whole["demand"], whole["requests"])
    assert 0 < late["written"] < warm["written"]


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_kv_tiered_g4_reads_each_chunk_from_a_tier_that_holds_it(tmp_path):
    """`lmcache_local_disk_tiered_g4` (2026-11-22, brief item 78, contract 0.25): LMCache's two L2
    adapters, G3 on `kv` and G4 on `kv4`. Every chunk G2 newly takes is written to each adapter
    that lacks it; G3, small here, evicts and unlinks, G4 never does, so G4 serves
    what G3 dropped; and in planned order no chunk is read from a tier before its file there was
    written or after it was unlinked, which is what the probe over both tiers decides."""
    case = case_dir("lmcache_local_disk_tiered_g4", "agentx-tiered-g4")
    out = tmp_path / "trace.jsonl"
    r = subprocess.run([str(RUNNER), "dry-run", str(ast_path("lmcache_local_disk_tiered_g4")), "--replicas", "1",
                        "--seed", "2",     # of seeds 1 to 4 the first whose small load reads G4 (2026-12-19)
                        "--params-file", str(case / "params.json"), "--param", "sessions_copy=6", "--param", "slots=6",
                        "--param", "chunk_bytes=4096", "--param", "g1_bytes=16384000", "--param", "g2_bytes=1228800",
                        "--param", "g3_bytes=12288000", "--param", "g4_bytes=1228800000", "--emit-trace", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    events = []
    for n, line in enumerate(out.read_text().splitlines()[1:]):
        o = json.loads(line)
        if o["op"] == "rename":                     # a chunk is there once its temporary file is renamed into place
            events.append((o["t"], n, "write", o["to"]))
        elif o["op"] == "unlink" or o["op"] == "open" and "WRONLY" not in o["flags"]:
            events.append((o["t"], n, "unlink" if o["op"] == "unlink" else "read", o["path"]))
    count, there = {}, set()
    for _, _, kind, path in sorted(events):
        ns = path.split("/")[0]
        count[ns, kind] = count.get((ns, kind), 0) + 1
        if kind == "write":
            assert path not in there, f"{path} written again while its tier holds it"
            there.add(path)
        else:
            assert path in there, f"{kind} of {path}, not there at its planned time"
            if kind == "unlink":
                there.remove(path)
    assert {ns for ns, _ in count} == {"kv", "kv4"}, count
    # G4 holds every chunk G3 does here, so what G4 is sent G3 is sent; G3 alone is sent again a
    # chunk it dropped that a load too large for G2 left the engine to compute and store
    assert count["kv", "write"] >= count["kv4", "write"] > 0
    assert count["kv", "read"] > 0 and count["kv4", "read"] > 0 and count["kv", "unlink"] > 0 and ("kv4", "unlink") not in count, count
    # a load is all or nothing (contract 0.27, the source read 2026-11-23): the server takes a G2
    # buffer for every chunk it would load or loads none, so no request loads more chunks than
    # G2 holds, here 300; a request's loads are planned at one instant
    at = {}
    for t, _, kind, _ in events:
        if kind == "read":
            at[t] = at.get(t, 0) + 1
    assert max(at.values()) <= 1228800 // 4096, max(at.values())


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_kv_tiered_g4_calls_on_a_chunk_file_are_the_native_adapters(tmp_path):
    """`lmcache_local_disk_tiered_g4`'s calls on a chunk file are those of LMCache 0.5.5's
    multi-process server with two `fs_native` adapters, traced 2026-11-22 under the AgentX replay
    (brief item 74; `kit/captures/agentx-mp/`): a store opens `NAME.tmp` with
    `O_WRONLY|O_CREAT|O_TRUNC` and mode 0644, writes the chunk in one call, closes, and renames it
    to `NAME.data`; a load is `open(O_RDONLY)`, one read, close; an eviction one unlink; none of
    Python's `fstat`, `ioctl`, `lseek` after an open, no `O_CLOEXEC`, and no `O_DIRECT` path, which
    was not traced. The adapters' stats (since 2026-11-23): a lookup stats every key past G2's hit
    in each adapter, whatever the other holds, and a store stats each chunk G2 newly took in each
    adapter first, so the two namespaces get the same stats, key for key, each of a `NAME.data`
    that may be absent, and every file written was statted in its tier. An adapter's four
    workers carry its stats, loads, and stores (contract 0.26: the lookup and the loads are
    bodies the request's spans `lookup` and `load` wait for, the loads submitted only when the
    lookup has answered), each adapter's its own; its unlinks are on
    eviction lanes of their own."""
    case = case_dir("lmcache_local_disk_tiered_g4", "agentx-tiered-g4")
    out = tmp_path / "trace.jsonl"
    r = subprocess.run([str(RUNNER), "dry-run", str(ast_path("lmcache_local_disk_tiered_g4")), "--replicas", "1", "--seed", "1",
                        "--params-file", str(case / "params.json"), "--param", "sessions_copy=6", "--param", "slots=6",
                        "--param", "chunk_bytes=4096", "--param", "g1_bytes=16384000", "--param", "g2_bytes=1228800",
                        "--param", "g3_bytes=12288000", "--param", "g4_bytes=1228800000", "--emit-trace", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    ops = [json.loads(line) for line in out.read_text().splitlines()[1:]]
    kinds = {o["op"] for o in ops}
    assert kinds == {"mkdir", "stat", "open", "write", "read", "close", "rename", "unlink"}, kinds
    assert [o["path"] for o in ops if o["op"] == "mkdir"] == ["kv/0"]     # G3's directory of its server (item 84)
    stats = {"kv": {}, "kv4": {}}
    for o in ops:
        if o["op"] == "stat":
            ns, name = o["path"].split("/")[0], o["path"].rsplit("/", 1)[1]
            assert name.endswith(".data"), o
            stats[ns][name] = stats[ns].get(name, 0) + 1
    assert stats["kv"] == stats["kv4"] and stats["kv"]
    written = {}
    for o in ops:
        if o["op"] == "rename":
            written[o["to"]] = written.get(o["to"], 0) + 1
    assert all(stats[path.split("/")[0]][path.rsplit("/", 1)[1]] >= n for path, n in written.items())
    assert sum(stats["kv"].values()) > 2 * sum(o["op"] == "rename" and o["to"].startswith("kv/") for o in ops)
    opens = [o for o in ops if o["op"] == "open"]
    stores = [o for o in opens if "WRONLY" in o["flags"]]
    loads = [o for o in opens if "WRONLY" not in o["flags"]]
    assert stores and loads
    assert all(o["flags"] == ["WRONLY", "CREAT", "TRUNC"] and o["mode"] == 0o644 and o["path"].endswith(".tmp") for o in stores)
    assert all(o["flags"] == ["RDONLY"] and o["path"].endswith(".data") for o in loads)
    renames = [o for o in ops if o["op"] == "rename"]
    assert sorted((o["path"], o["to"]) for o in renames) == sorted((o["path"], o["path"][:-4] + ".data") for o in stores)
    assert all(o["path"].endswith(".data") for o in ops if o["op"] == "unlink")
    assert all(o["len"] == 4096 for o in ops if o["op"] in ("read", "write"))
    assert sum(o["op"] == "write" for o in ops) == len(stores) and sum(o["op"] == "read" for o in ops) == len(loads)
    lanes = {"kv": set(), "kv4": set()}
    fds = {}
    for o in ops:
        if o["op"] in ("stat", "open", "rename"):
            ns = o["path"].split("/")[0]
            lanes[ns].add(o["lane"])
            if o["op"] == "open":
                fds[o["lane"], o["fd"]] = ns
        elif o["op"] in ("read", "write", "close"):
            assert o["lane"] in lanes[fds[o["lane"], o["fd"]]]
    assert len(lanes["kv"]) == len(lanes["kv4"]) == 4 and not lanes["kv"] & lanes["kv4"], lanes
    assert not {o["lane"] for o in ops if o["op"] == "unlink"} & (lanes["kv"] | lanes["kv4"])
    ast = json.loads(ast_path("lmcache_local_disk_tiered_g4").read_text())
    assert "direct" not in ast["params"] and ast["ast"] == "0.43"       # 0.43 its bands and classes tables (G33), 0.30 since the timeline follows the run (2026-11-29), 0.31 a node's (item 84), 0.34 its answers, 0.35 its groups, 0.37 a load point, 0.38 a state, 0.39 its turns and counts, 0.40 its sites by binding

    def nodes(x, kind):
        if isinstance(x, dict):
            if kind in x and isinstance(x[kind], dict) and "file" in x[kind]:
                yield x[kind]
            for v in x.values():
                yield from nodes(v, kind)
        elif isinstance(x, list):
            for v in x:
                yield from nodes(v, kind)
    found = list(nodes(ast, "stat"))
    assert found and all(st["expect"] == ["ENOENT"] for st in found), found      # a key the adapter lacks
    # what is loaded (since 2026-11-23, the source read: the connector's lookup is the whole prompt
    # and the server never learns the GPU's hit before it loads): every chunk of the run past G2's
    # hit that some adapter holds, so the lookup's probe is the one that says which adapter serves
    # each, and no second probe starts at the chunk the GPU held; a chunk of the run G2 holds past
    # its own leading run counts toward the hit and is not loaded, so G2 is the probe's first tier
    # since contract 0.28 the lookup is written from sets, its rules the abstract's own lines: what
    # each of G2, G3, and G4 holds of the chunks past G2's hit, the hit the leading run of their
    # union, G3 loading what G2 lacks and G4 what neither has; no probe over several tiers
    # a cache a layer since 0.29: no `probe` and no tier; G2's own run a `holds` and its `run`
    assert not list(walk(ast, "probe")) and '"tier' not in json.dumps(ast["actors"])
    assert [c["name"] for t in walk(ast, "timeline") for c in t["caches"]] == ["g2", "g3", "g4", "g1"]
    held = list(walk(ast, "holds"))
    # since contract 0.34 (item 84's stage 2) a path's G4 holds are ~~three~~ two since stage 4 of item
    # 83 (i) (one store path, the hit bound at the top): the lookup's plan (`b4`) and a store's plan of
    # which keys G4 lacks (`yk4`), the storage answering in a run
    assert held and [h["cache"] for h in held] == ["g2", "g2", "g3", "g4", "g4"] * (len(held) // 5), [h["cache"] for h in held]
    past = [h for h in held if "from" in h["keys"]]
    assert len(past) == 3 * len(held) // 5 and all(
        h["keys"]["from"]["min"][0]["run"]["array"].endswith("_h2") and h["keys"]["from"]["min"][0]["run"]["from"] == 0 for h in past), past[0]
    sets = list(walk(ast, "set"))
    assert [(x["op"], len(x["of"])) for x in sets[:3]] == [("union", 3), ("minus", 2), ("minus", 3)], sets[:3]
    assert '"run"' in json.dumps(ast) and '"below"' in json.dumps(ast)
    assert "_first" not in json.dumps(ast)
    # and the load is decided by G2's fill, read before the span (an expression since contract 0.29)
    fills = [l for l in walk(ast, "let") if l["name"].endswith("_u2")]
    assert fills and all(l["value"]["used"]["cache"] == "g2" and "index" in l["value"]["used"] for l in fills)   # the session's server's G2 (item 84)
    # the loads are submitted only once every adapter's lookup has answered (the server's load
    # phase, its source read 2026-11-23): two spans in turn, `lookup` holding every stat a span
    # waits for and `load` every read, the second reached only when the first has ended
    spans = [g for g in walk(ast, "group") if g.get("measure") in ("lookup", "load")]
    assert spans and [s["measure"] for s in spans] == ["lookup", "load"] * (len(spans) // 2), [s["measure"] for s in spans]
    for s in spans:
        held = {k for k in ("stat", "read") if list(walk(s["body"], k))}
        assert held == ({"stat"} if s["measure"] == "lookup" else {"read"}), (s["measure"], held)
        assert s.get("staging") == (None if s["measure"] == "lookup" else "store")
        assert all(sub.get("join") for sub in walk(s["body"], "submit"))
    # the storage's answers (contract 0.34, V39): the lookup's G4 stats and the load's G4 opens are
    # `answered`, binding the keys found where the span stands; a store's stat an `answer` whose
    # ENOENT writes that rank's file; an eviction's unlink an `answer` whose ENOENT keeps the victim
    for s in spans:
        bound = [a["bind"] for a in walk(s["body"], "answered")]
        # a load's `open` answers on G3 too since 2026-12-29: this server's own eviction may have unlinked it (GitHub issue 4)
        assert [b.rsplit("_", 1)[1] for b in bound] == (["s4"] if s["measure"] == "lookup" else ["ok3", "ok4"]), (s["measure"], bound)
    answers = list(walk(ast, "answer"))
    stores = [a for a in answers if "stat" in a["op"]]
    assert stores and all(a["match"] == {"errno": ["ENOENT"]} and list(walk(a["then"], "write")) for a in stores)
    g4 = next(c for t in walk(ast, "timeline") for c in t["caches"] if c["name"] == "g4")
    unlinks = list(walk(g4["on_evict"]["body"], "answer"))
    assert len(unlinks) == 1 and "unlink" in unlinks[0]["op"] and list(walk(unlinks[0]["then"], "keep")) == [{}]
    assert ast["params"]["unlink_retry"]["default"] == 1


# the KV abstracts' lanes by the prefix of their names (brief item 74, 2026-12-19): the main agent's, a sub-agent's
# joined or not, and a helper's, of either, joined or not
KV_SUBS = ("ys_", "ns_")
KV_HELPERS = tuple(p + h for p in ("m_",) + KV_SUBS for h in ("y_", "n_"))
KV_LANES = ("m_",) + KV_SUBS + KV_HELPERS


def test_kv_tiered_builds_a_prompt_from_its_own_agent_s_prompts():
    """A prompt is never built from a lane running beside it (2026-11-29, DESIGN_REVIEW.md §3.100,
    the note "The generator's pool narrowed to the agent's own prompts"): every node of a session's tree
    publishes its prompts to a timeline group of its own and goes back to them alone, by its step's lag
    (brief item 74, 2026-12-19); a sub-agent's first prompt is cut from the main agent's longest (`m_bi`),
    an index the main agent's lane holds, never a count taken at the sub-agent's time. Since 2026-12-28 the main
    agent's lane builds its sub-agents' first prompts (`so_fsq`, from `m_bi` or the sibling's before it) and publishes
    them, in tree order, to its session's group `OPENS`, one past its agents' own, which a sub-agent reads by its
    number: that group too has one lane publishing it."""
    for name in ("lmcache_local_disk_tiered", "lmcache_local_disk_tiered_g4"):
        ast = json.loads(ast_path(name).read_text())
        groups = [json.dumps(n.get("group")) for n in walk(ast, "publish")]
        opens = json.dumps({"add": [{"mul": [{"index": "sess"}, 1 << 32]}, (1 << 32) - 1]})
        assert len(groups) == len(set(groups)) == len(KV_LANES) + 1 and opens in groups, name
        assert not any('"published"' in json.dumps(l["value"]) for l in walk(ast, "let")), name
        main = json.dumps({"mul": [{"index": "sess"}, 1 << 32]})
        entries = {}
        for l in walk(ast, "let"):
            for e in walk(l["value"], "entry"):
                entries.setdefault(l["name"], set()).add(json.dumps(e["group"]))
        assert {n for n, g in entries.items() if main in g} <= {"m_ql", "m_seq", "m_len", "so_fsq"}, entries
        assert {n for n, g in entries.items() if opens in g} == {"so_to", "so_fsq"} | {k + x for k in KV_SUBS for x in ("fl", "fkp", "fsq")}, entries
        assert '"ref": "m_bi"' in json.dumps(next(l["value"] for l in walk(ast, "let") if l["name"] == "so_fsq"))


def test_kv_tiered_follows_the_run_and_states_its_demand():
    """Brief item 83 (i), stage 4 (2026-11-29, DESIGN_REVIEW.md §3.100, the note "The planner fed
    by the run"): both KV abstracts' timeline is of run order, so they carry contract 0.30, and
    every prompt an agent sends is stated as demand, the main agent's, a sub-agent's, and a
    helper's (each of the last two written twice, joined or not): its length, its stored prefix, its reply, the gap after it, and the key of its
    last whole chunk, which names its blocks; a session states its tree."""
    for name in ("lmcache_local_disk_tiered", "lmcache_local_disk_tiered_g4"):
        ast = json.loads(ast_path(name).read_text())
        assert ast["ast"] == "0.43", name     # 0.43: its bands and classes tables (G33); 0.40: its sites by binding (item 91); 0.34: G4's answers (item 84's stage 2); 0.35: a request's chunk ops a group (item 87); 0.37: a load point (item 83 (i)'s stage 4); 0.38: its tiers a state (stage 5); 0.39: its turns and counts
        tls = list(walk(ast, "timeline"))
        assert [t.get("order") for t in tls if "body" in t] == ["run"], name
        demands = [d["values"] for d in walk(ast, "demand")]
        # since stage 4 of brief item 83 (i): the prompt's stored prefix (`kept`) and the gap after it
        # (a tool's or a human's), P3's compute in place of the corpus's `api` time
        assert sorted(sorted(d) for d in demands) == [["gap", "kept", "last", "len", "out"]] * len(KV_LANES) + [["tree"]], name
        turn = next(d for d in demands if "len" in d)
        assert turn["len"] in [{"ref": k + "len"} for k in KV_LANES], turn
        assert "chunk_key" in json.dumps(turn["last"])


def test_kv_tiered_takes_a_session_tree_whole():
    """Brief item 74 (2026-12-19, DESIGN_REVIEW.md §3.100, "Item 74: a session drawn as a tree of the corpus,
    approved"), in both KV abstracts as in `kit/trees.py generate`: a session draws one tree (`tree`), and its nodes,
    the main agent, its sub-agents, and the helpers of either, are rows of one table (`tree_nodes`) read by the same
    statements. The library holds `kit/trees.fit.json` number for number. The tables of sessions drawn apart are gone.
    Since 2026-12-21 (the two modes, steps (A) and (B)) a row holds a main agent's human waits apart, and where its
    turns start in `turns`, before the branch columns. Since 2026-12-28 a branch's row ends with `open`, the blocks its
    first prompt repeats of its sibling's, and a main agent grows by its request's band (`growth_edges`,
    `growth_bands`), not by the tenth of its session."""
    fit = json.loads((ast_path("lmcache_local_disk_tiered").parent / "kit" / "trees.fit.json").read_text())
    for name in ("lmcache_local_disk_tiered", "lmcache_local_disk_tiered_g4"):
        ast = json.loads(ast_path(name).read_text())
        P = {k: v.get("default") for k, v in ast["params"].items()}
        assert not {"tab", "vals", "sv", "bv", "cls", "p_sync_size", "prof", "p_human"} & set(P), name
        lets = {l["name"]: json.dumps(l["value"]) for l in walk(ast, "let")}
        for k in KV_LANES:
            assert {k + x for x in ("n", "kind", "kept", "len", "seq", "out")} <= set(lets), (name, k)
        rows = [P["tree_nodes"][i:i + 27] for i in range(0, len(P["tree_nodes"]), 27)]
        assert "tenths" not in P and P["growth_edges"] == fit["growth_edges"]
        assert P["growth_bands"] == [round(1000 * x) for x in fit["growth_bands"]]
        steps = [P["steps"][i:i + 4] for i in range(0, len(P["steps"]), 4)]
        assert len(P["trees"]) == 3 * len(fit["trees"])
        milli = lambda v: [round(x * 1000) for x in v]                                                   # noqa: E731

        def units(at, n):
            """The units of a node's steps from entry `at`, `n` of them, as the fit writes them."""
            out = []
            while len(out) < n:
                u, more = [], 1
                while more:
                    k, lag, share, new = steps[at]
                    more, k, at = k // 4, k % 4, at + 1
                    u.append(lag if k == 0 else ["?eas"[k], lag, share if k == 3 else share / 1000, new])
                out.append(u)
            return out

        def same(row, x, main):
            second = [x["second"]] if main and x["second"] else []
            assert row[:3] == [x["requests"], x["first"], x["kept"] if "kept" in x else 0]
            assert row[5] == len(x["units"]) and units(row[3], len(second + x["units"])) == second + x["units"]
            size = lambda u: sum(s if isinstance(s, int) else 1 for s in u)                              # noqa: E731
            assert row[4] == x["requests"] - 1 - sum(map(size, second + x["units"])) + len(x["units"])
            assert row[6] == round(1000 * (x["growth"] or 0)) and row[7:11] == milli(x["wait"]) and row[11:15] == milli(x["reply"])
            assert row[15] == x.get("helpers", 0) and row[16:20] == milli(x.get("human", [0] * 4))
            if x.get("turns"):                                            # its turns' positions, then a 0
                assert P["turns"][row[20]:row[20] + len(x["turns"]) + 1] == x["turns"] + [0]
            else:
                assert row[20] == 0
        for t, (first, subs, shared) in zip(fit["trees"], zip(*[iter(P["trees"])] * 3)):
            assert (subs, shared) == (len(t["subs"]), t["shared"])
            same(rows[first], t["main"], True)
            assert rows[first][21:27] == [round(1000 * t["main"]["wait0"]), -1, round(1000 * t["main"]["reply0"]), 0, 0, 0]
            for i, b in enumerate(t["subs"], 1):
                r = rows[first + i]
                same(r, b, False)
                assert r[21:25] == [b["context"], b["at"], round(1000 * b["delay"]), int(b["join"] is not None)]
                assert i == 1 or rows[first + i - 1][22] <= r[22]         # in the order the main agent starts them
                assert r[25] == sum(c["at"] == b["at"] for c in t["subs"][i - 1:]) and r[26] == b["open"]
            assert rows[first + subs + 1][22] == -1                       # the next row is no sub-agent's
        at = 0
        for c, n in zip(("main", "sub"), P["pool_n"]):
            assert n == len(fit["helpers"][c])
            for g in fit["helpers"][c]:
                first, count = P["pool"][2 * at:2 * at + 2]
                at, r = at + 1, rows[first:first + count]
                assert count == len(g) and [x[23:27] for x in r] == [[round(1000 * h["delay"]), int(h["join"]), 0, 0] for h in g]
                for x, h in zip(r, g):
                    same(x, h, False)
        assert len(P["pool"]) == 2 * at


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_kv_tiered_issues_a_tree_s_requests_as_the_tree_has_them(tmp_path):
    """Brief item 74 (2026-12-19): with one tree for all of them, every session has its counts whatever the seed:
    each node's requests and its steps of each kind, the groups of helpers its requests set off, the request
    each sub-agent follows, and a branch that is waited for done before its agent's next request. What is drawn
    differs by the seed. The trees are two of the corpus's: 164, whose five sub-agents nobody waits for, and 149,
    whose thirteen are all waited for, with 108 helper groups."""
    kit = ast_path("lmcache_local_disk_tiered").parent / "kit"
    fit = json.loads((kit / "trees.fit.json").read_text())
    table = json.loads(ast_path("lmcache_local_disk_tiered").read_text())["params"]["trees"]["default"]
    base = json.loads((case_dir("lmcache_local_disk_tiered", "agentx-tiered") / "params.json").read_text())
    runs = {}
    for t in (149, 164):
        base["params"].update({k: {"default": v} for k, v in dict(
            trees=table[3 * t:3 * t + 3] * (len(table) // 3), warmup_s=0, measured_s=4 * 10**7, life_s=4 * 10**7, sessions_copy=1,
            slots=1000, chunk_bytes=4096, g1_bytes=10**12, g2_bytes=10**12, g3_bytes=10**12).items()})
        pf = tmp_path / f"p{t}.json"
        pf.write_text(json.dumps(base))
        for seed in (1, 2):
            args = [str(RUNNER), "dry-run", str(ast_path("lmcache_local_disk_tiered")), "--replicas", "1", "--seed", str(seed),
                    "--params-file", str(pf), "--instances", str(tmp_path / f"i{t}.{seed}")]
            for k in KV_LANES:
                args += ["--instance-let", k + "len", "--instance-let", k + "kind"]
            runs[t, seed] = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    size = lambda units: [s for u in units for e in u for s in ([["e", 1]] * e if isinstance(e, int) else [e])]      # noqa: E731
    lengths = {}
    for (t, seed), proc in runs.items():
        assert proc.communicate()[1] is not None and proc.returncode == 0
        tree, lanes = fit["trees"][t], {}
        for line in (tmp_path / f"i{t}.{seed}").read_text().splitlines():
            r = json.loads(line)
            if r["measure"] == "ttft":
                # a lane's own names have the longest prefix of those it sees
                k = max((n[:-3] for n, v in r["values"].items() if n.endswith("len") and v is not None), key=len)
                at = r["indices"]
                agent = next((at[x] + 1 for x in ("ys", "ns") if x in at), 0)
                own = at["i"] if k == "m_" else at[k + "i"]
                i = at[k[:-2] + "i"] if k in KV_HELPERS and agent else at["i"]
                lanes.setdefault((k, at["i"] if agent else None, agent, i if k != "m_" else None, at.get(k[:-1] + "h")), []).append(
                    (own, r["values"][k + "kind"], r["start_ns"], r["values"][k + "len"]))
        for v in lanes.values():
            v.sort()
            assert [x[0] for x in v] == list(range(len(v)))
        kinds = lambda v: sorted("eeas"[x[1]] for x in v[1:])                                                        # noqa: E731
        asked = lambda x, second=[]: sorted([s[0] for s in size(([second] if second else []) + x["units"])]          # noqa: E731
                                            + ["e"] * (x["requests"] - 1 - len(size(([second] if second else []) + x["units"]))))
        main, = (v for (k, *_), v in lanes.items() if k == "m_")
        assert len(main) == tree["main"]["requests"] and kinds(main) == asked(tree["main"], tree["main"]["second"])
        subs = {key: v for key, v in lanes.items() if key[0] in KV_SUBS}
        want = sorted((b["at"], b["join"] is not None, b["requests"], asked(b)) for b in tree["subs"])
        assert sorted((key[1], key[0] == "ys_", len(v), kinds(v)) for key, v in subs.items()) == want
        # a request sets off one group at most, so the requests that did are the groups
        helped = {(key[0][:-2], *key[1:4]) for key in lanes if key[0] in KV_HELPERS}
        assert len(helped) == tree["main"]["helpers"] + sum(b["helpers"] for b in tree["subs"])
        for key, v in subs.items():
            assert v[0][2] >= main[key[1]][2]
            if key[0] == "ys_":                  # waited for
                assert v[-1][2] < main[key[1] + 1][2]
        lengths[t, seed] = sorted(x[3] for v in lanes.values() for x in v)
    assert lengths[149, 1] != lengths[149, 2] and lengths[164, 1] != lengths[164, 2]


def test_kv_tiered_names_a_human_s_wait_by_the_kit_s_classifier():
    """Brief item 74 (2026-12-19): a node's waits are one distribution, so the label the measured group `turn`
    needs is the one `kit/gaps.py` gives the wait drawn, which is a threshold: every bin from it on is a human's."""
    bins = json.loads((ast_path("lmcache_local_disk_tiered").parent / "kit" / "gaps.json").read_text())["bins"]
    human = [int(b) for b, y in bins.items() if y == "human"]
    assert all(int(b) < min(human) for b, y in bins.items() if y == "tool" and b != "None")
    for name in ("lmcache_local_disk_tiered", "lmcache_local_disk_tiered_g4"):
        ast = json.loads(ast_path(name).read_text())
        assert ast["params"]["human_ms"]["default"] == round(1000 * 10 ** (min(human) / 2))
        assert next(l["value"] for l in walk(ast, "let") if l["name"] == "m_human") == {"ge": [{"ref": "m_gap"}, {"param": "human_ms"}]}


def walk(x, kind):
    """Every node of `kind` under `x`, a document's JSON."""
    if isinstance(x, dict):
        if isinstance(x.get(kind), dict):
            yield x[kind]
        for v in x.values():
            yield from walk(v, kind)
    elif isinstance(x, list):
        for v in x:
            yield from walk(v, kind)


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_kv_shared_abstracts_match_the_traces_of_the_fs_backend(tmp_path):
    """`workloads/kvcache/lmcache-shared-fs`: vLLM with LMCache's `fs://` backend, the 300 requests of
    the row above sent to an engine on an empty store and then to a restarted engine on the
    filled one, traced 2026-10-02 and again 2026-11-05 under each source (the same counts). A chunk file is a 28-byte header and the chunk, read as one
    buffer and the rest; the writer renames every file into place and the reader writes
    nothing. The writer stores and loads what the local-disk engine did, chunk for chunk; the
    abstract's counts at seed 1 are ~~the low end of its seeds (`ABSTRACTS.md` §8)~~ one sample of
    its seeds, drawn anew when contract 0.40 named its draws by their bindings (2026-12-04)."""
    case = case_dir("lmcache_shared_fs", "sharegpt-chat")
    got = {}
    for who, ast, params in (("writer", "lmcache_shared_fs", "writer.params.json"), ("reader", "lmcache_shared_fs_reader", "reader.params.json")):
        dry = tmp_path / f"{who}.json"
        r = subprocess.run([str(RUNNER), "dry-run", str(ast_path(ast)), "--replicas", "1", "--seed", "1",
                            "--params-file", str(case / params), "--metrics-json", str(dry)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        traced = [json.loads((case / f"captures/{c}/{who}.trace.metrics.json").read_text())["total"] for c in ("2026-11-05", "2026-11-05-strace")]
        assert traced[0]["counts"] == traced[1]["counts"]                 # the eBPF source and strace, the same load
        t, d = traced[0], json.loads(dry.read_text())["total"]
        got[who] = (t["counts"], d["counts"])
        for c in (t["counts"], d["counts"]):              # Python's open around every file; a load is two reads
            assert c["open"] == c["fstat"] == c["ioctl"] == c["lseek"] == c["close"]
        assert set(t["counts"]) - set(d["counts"]) == {"mkdir"}          # of the store's directory, once at start
        assert [b[0] for b in t["request_size"]["read"]["buckets"]] == [b[0] for b in d["request_size"]["read"]["buckets"]] == [1048576, 2097152]
    (tw, dw), (tr, dr) = got["writer"], got["reader"]
    assert (tw["rename"], dw["rename"]) == (370, 387) and "rename" not in tr and "rename" not in dr
    assert (tw["write"], dw["write"]) == (2 * 370, 2 * 387) and "write" not in tr and "write" not in dr
    assert (tw["open"] - tw["rename"], dw["open"] - dw["rename"]) == (755, 699)      # chunks loaded by the writer
    assert (tr["open"], dr["open"]) == (1124, 1018)                                   # and by the reader
    assert (tw["read"], tr["read"]) == (2 * 755, 2 * 1124) and (dw["read"], dr["read"]) == (2 * 699, 2 * 1018)
    assert (tw["stat"], dw["stat"]) == (1418, 1464)       # 1,193 hits and a miss in most requests
    assert (tr["stat"], dr["stat"]) == (1564, 1622)       # every chunk of every prompt, and the directory once in the trace
    # the same parameter values in both files: the reader is run with the writer's; and they are the local-disk
    # mechanism's ShareGPT case (the same requests, and the engine held the same of each) with the header; the
    # buffer is the store's st_blksize (contract 0.12), its fallback 1 MiB in a dry run, the traced NFS mount's
    pw, pr = (values_of(json.loads((case / f).read_text())) for f in ("writer.params.json", "reader.params.json"))
    assert pw == pr
    assert pw == {**values_of(json.loads((KIT_CAPTURES / "sharegpt-chat" / "fitted.json").read_text())), "meta_bytes": 28}



# Every traced pair under the default tolerances (`DESIGN_REVIEW.md` §3.55): the trace's
# metrics, the abstract, the fitted parameters, `--replicas`, and the verdict. A pair's
# tolerance file, beside its trace document, names the rows the trace cannot show and
# records, with the reason, the rows that are outside.
# every trace of a capture with the verdict `compare --judge` gives on it, from the captures' capture.toml
# (DESIGN_REVIEW.md §3.66; aeiou-catalog checks that every trace has one): (capture, trace document's stem, AST,
# parameter file, GPUs, verdict)
CAPTURE_PAIRS = catalog.capture_pairs(WORKLOADS)


def test_every_trace_of_a_capture_is_a_pair():
    have = {(p.parent, p.name[: -len(".metrics.json")]) for p in WORKLOADS.rglob("captures/*/*.metrics.json")}
    assert have == {(c, t) for c, t, *_ in CAPTURE_PAIRS}


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
@pytest.mark.parametrize("capture, which, ast, params, gpus, verdict", CAPTURE_PAIRS,
                         ids=[f"{c.parents[3].name}/{str(c).split('/cases/')[1]}:{t}" for c, t, *_ in CAPTURE_PAIRS])
def test_capture_pair_against_the_tolerances(tmp_path, capsys, capture, which, ast, params, gpus, verdict):
    """`aeiou-trace compare --judge` on a committed trace and its abstract at the fitted
    parameters, with the abstract at three other seeds as its own spread. The verdict is
    the recorded one, every row outside has its reason in the pair's file, and the file
    has no entry that matches nothing."""
    # the trace's own unit: the KV captures measure in chunks, every access being one whole chunk (the
    # shares and distances are those at 4 KiB, the counts 768 times fewer, and so the work); none in a
    # capture taken since the block metrics became optional (2026-10-22), whose extent metrics are all
    block = json.loads((capture / f"{which}.metrics.json").read_text())["block"]
    by_block = ["--metrics-block", str(block)] if block is not None else []
    docs = [tmp_path / f"dry.{seed}.json" for seed in (1, 2, 3, 4)]
    runs = [subprocess.Popen([str(RUNNER), "dry-run", *catalog.runner_args(ast_path(ast), ast, params), "--replicas", str(gpus), "--seed", str(seed),
                              "--metrics-json", str(doc), *by_block],
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            for seed, doc in zip((1, 2, 3, 4), docs)]               # the seeds at once: a dry run's metrics take one core
    for p in runs:
        _, err = p.communicate()
        assert p.returncode == 0, err
    spec = capture / f"{which}.tolerances.json"
    args = ["compare", str(capture / f"{which}.metrics.json"), str(docs[0]), *[x for d in docs[1:] for x in ("--self", str(d))]]
    rc = cli(args + (["--tolerances", str(spec)] if spec.exists() else ["--judge"]))
    out = capsys.readouterr().out.splitlines()
    assert out[-1].startswith(verdict + ": "), out[-1]
    assert rc == (0 if verdict == "accepted" else 1)
    assert not [l for l in out if l.startswith("note: ")], out
    assert not [l for l in out if l.endswith("OUTSIDE")], out          # an outside row without a recorded reason
    assert (verdict == "not accepted") == any(" OUTSIDE (" in l for l in out)


# ---------------------------------------------------------------- export: the runner's trace file

WORKERS = """
100 1700000001.000000 openat(AT_FDCWD</cwd>, "/d/shared", O_RDONLY|O_CLOEXEC) = 3</d/shared> <0.000010>
100 1700000001.000100 clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|CLONE_CHILD_SETTID|SIGCHLD, child_tidptr=0x7f) = 200 <0.000050>
100 1700000001.000200 read(3</d/shared>, "x"..., 4096) = 4096 <0.000010>
200 1700000001.000300 read(3</d/shared>, "x"..., 4096) = 4096 <0.000010>
200 1700000001.000400 openat(AT_FDCWD</cwd>, "/d/own", O_RDONLY) = 4</d/own> <0.000010>
200 1700000001.000500 read(4</d/own>, "x"..., 100) = 100 <0.000010>
200 1700000001.000600 read(4</d/own>, "x"..., 100) = 100 <0.000010>
200 1700000001.000700 close(4</d/own>) = 0 <0.000010>
200 1700000001.000800 close(3</d/shared>) = 0 <0.000010>
200 1700000001.000900 +++ exited with 0 +++
100 1700000001.001000 pread64(3</d/shared>, "x"..., 50, 8192) = 50 <0.000010>
100 1700000001.001100 openat(AT_FDCWD</cwd>, "/d/out/new", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 4</d/out/new> <0.000010>
100 1700000001.001200 write(4</d/out/new>, "y"..., 1000) = 1000 <0.000010>
100 1700000001.001300 rename("/d/out/new", "/d/out/final") = 0 <0.000010>
100 1700000001.001400 close(4</d/out/final>) = 0 <0.000010>
100 1700000001.001500 close(3</d/shared>) = 0 <0.000010>
100 1700000001.001600 +++ exited with 0 +++
"""


def _export(text, root="/d"):
    return trace.export_of(text.strip().splitlines(), root)


def test_export_lines_are_the_calls_relative_to_the_root():
    h, ev = _export(SEQUENTIAL)
    assert h["aeiou_trace"] == 1 and h["root"] == "/d" and h["lanes"] == 1 and h["lines"] == 11 and h["opens"] == 1 and h["creates"] == []
    ops = [(e["op"], e.get("path"), e.get("fd"), e.get("offset"), e.get("len"), e.get("ret")) for e in ev]
    assert ops[0] == ("open", "a", 0, None, None, None) and ev[0]["flags"] == ["RDONLY", "CLOEXEC"]
    # sequential reads stay sequential (one lane: no shared position); the pread keeps its offset
    assert ops[2:6] == [("read", None, 0, None, 4096, 4096), ("read", None, 0, None, 4096, 4096), ("read", None, 0, None, 4096, 1808), ("read", None, 0, None, 4096, None)]
    assert ops[6] == ("lseek", None, 0, 0, None, None) and ev[6]["whence"] == "SET"
    assert ops[8] == ("read", None, 0, 8192, 200, 200)
    assert ops[10] == ("stat", "missing", None, None, None, "ENOENT")
    # time from the first exported call, the call's duration beside it
    assert ev[0]["t"] == 0 and ev[3]["dur"] == 100136 and ev[10]["t"] == 1100063
    # a lane outside the root (tid 101) is not a lane


def test_export_resolves_shared_positions_and_lists_creates():
    h, ev = _export(WORKERS)
    assert h["lanes"] == 2 and h["creates"] == ["out/new", "out/final"]
    assert h["notes"]["shared_positions_resolved"] == 2
    reads = [(e["lane"], e["fd"], e.get("offset"), e["len"]) for e in ev if e["op"] == "read"]
    # the inherited description's reads are positioned at what each actually read; the
    # child's own file keeps its sequential reads
    assert reads == [(0, 0, 0, 4096), (1, 0, 4096, 4096), (1, 1, None, 100), (1, 1, None, 100), (0, 0, 8192, 50)]
    closes = [(e["lane"], e["fd"]) for e in ev if e["op"] == "close"]
    assert closes == [(1, 1), (1, 0), (0, 2), (0, 0)]
    w = next(e for e in ev if e["op"] == "write")
    assert (w["fd"], w["len"], w["ret"]) == (2, 1000, 1000)
    r = next(e for e in ev if e["op"] == "rename")
    assert (r["path"], r["to"]) == ("out/new", "out/final")


# a thread's close begins, the kernel frees the descriptor, and another thread's open takes it
# and is printed whole before the close resumes (seen 1 in 40 under CPU contention, 2026-10-07)
REUSED_FD = """
300 1700000003.000000 openat(AT_FDCWD</d>, "/d/a", O_RDONLY|O_CLOEXEC) = 3</d/a> <0.000010>
300 1700000003.000100 clone3({flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD, child_tid=0x7f, stack=0x7f, stack_size=0x1000}, 88) = 301 <0.000050>
300 1700000003.000200 read(3</d/a>, "a"..., 4096) = 4096 <0.000010>
300 1700000003.000300 close(3</d/a> <unfinished ...>
301 1700000003.000400 openat(AT_FDCWD</d>, "/d/b", O_RDONLY|O_CLOEXEC) = 3</d/b> <0.000010>
300 1700000003.000500 <... close resumed>) = 0 <0.000200>
301 1700000003.000600 read(3</d/b>, "b"..., 4096) = 4096 <0.000010>
301 1700000003.000700 close(3</d/b>) = 0 <0.000010>
"""


def test_a_descriptor_reused_while_its_close_resumes_closes_the_first_file():
    h, ev = _export(REUSED_FD)
    closes = [e for e in ev if e["op"] == "close"]
    opens = {e["fd"]: e["path"] for e in ev if e["op"] == "open"}
    assert [opens[e["fd"]] for e in closes] == ["a", "b"]
    assert metrics_of(REUSED_FD.strip().splitlines(), ["/d"])["total"]["counts"]["close"] == 2


# a thread's open starts first and returns last: its line is written after the other thread's
# calls, and the time of a line is its call's start (seen as a negative `t` under load, R70);
# a call outside the root that starts earlier still is not an exported call
STARTED_FIRST = """
400 1700000004.000000 openat(AT_FDCWD</d>, "/elsewhere/x", O_RDONLY) = 5</elsewhere/x> <0.000010>
401 1700000004.000050 openat(AT_FDCWD</d>, "/d/b", O_RDONLY <unfinished ...>
400 1700000004.000100 openat(AT_FDCWD</d>, "/d/a", O_RDONLY) = 3</d/a> <0.000010>
400 1700000004.000300 read(3</d/a>, "a"..., 4096) = 4096 <0.000050>
401 1700000004.000400 <... openat resumed>) = 4</d/b> <0.000350>
"""


def test_export_time_is_from_the_earliest_start_of_an_exported_call():
    h, ev = _export(STARTED_FIRST)
    assert [(e["lane"], e["op"], e.get("path")) for e in ev] == [(0, "open", "a"), (0, "read", None), (1, "open", "b")]
    assert min(e["t"] for e in ev) == 0 and ev[2]["t"] == 0
    # (to the precision of a float of epoch seconds, a quarter of a microsecond)
    assert abs(ev[0]["t"] - 50000) < 500 and abs(ev[1]["t"] - 250000) < 500 and abs(ev[2]["dur"] - 350000) < 500


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_the_runner_loads_an_export_whose_first_line_did_not_start_first(tmp_path):
    h, ev = _export(STARTED_FIRST)
    out = tmp_path / "app.jsonl"
    sha = write_export(str(out), h, ev)
    node_ast = tmp_path / "node.ast.json"
    node_ast.write_text(json.dumps({"ast": "0.36", "name": "trace_started_first", "doc": "a call that returned last started first", "params": {}, "datasets": {},
                                    "actors": {"app": {"count": 1, "body": [{"trace": {"file": out.name, "sha256": sha}}]}}}))
    r = subprocess.run([str(RUNNER), "dry-run", str(node_ast), "--replicas", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("text", [SEQUENTIAL, WORKERS, REUSED_FD, STARTED_FIRST])
def test_exported_file_measures_as_the_strace(tmp_path, text):
    h, ev = _export(text)
    out = tmp_path / "t.jsonl"
    sha = write_export(str(out), h, ev)
    assert len(sha) == 64
    a = metrics_of(text.strip().splitlines(), ["/d"])
    b = metrics_of_export(out.read_text().splitlines())
    assert b["source"] == "trace" and b["contexts"] == h["lanes"]
    assert a["total"] == b["total"]
    # and through the command line, which sniffs the header
    m = tmp_path / "m.json"
    assert cli(["metrics", str(out), "-o", str(m)]) == 0
    assert json.loads(m.read_text())["total"] == a["total"]


# strace prints a descriptor's `-yy` path as it prints a quoted string, without the quotes:
# non-ASCII bytes and `<`, `>` (so that the annotation's end is found) in octal, a backslash
# doubled; the names of one file in a path argument and in an annotation are one name
ESCAPED = r'''
500 1700000005.000000 newfstatat(AT_FDCWD</r/\303\251t\303\251>, "caf\303\251", {st_mode=S_IFREG|0644, st_size=8192, ...}, 0) = 0 <0.000010>
500 1700000005.000100 openat(AT_FDCWD</r/\303\251t\303\251>, "caf\303\251", O_RDONLY) = 3</r/\303\251t\303\251/caf\303\251> <0.000010>
500 1700000005.000200 read(3</r/\303\251t\303\251/caf\303\251>, "x"..., 4096) = 4096 <0.000010>
500 1700000005.000300 close(3</r/\303\251t\303\251/caf\303\251>) = 0 <0.000010>
500 1700000005.000400 openat(AT_FDCWD</r/\303\251t\303\251>, "c<d>e", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 3</r/\303\251t\303\251/c\74d\76e> <0.000010>
500 1700000005.000500 write(3</r/\303\251t\303\251/c\74d\76e>, "x"..., 4096) = 4096 <0.000010>
500 1700000005.000600 close(3</r/\303\251t\303\251/c\74d\76e>) = 0 <0.000010>
500 1700000005.000700 openat(AT_FDCWD</r/\303\251t\303\251>, "x\\y", O_RDONLY|O_DIRECT) = 3</r/\303\251t\303\251/x\\y> <0.000010>
500 1700000005.000800 io_submit(0x7f00, 1, [{aio_data=0x1, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</r/\303\251t\303\251/x\\y>, aio_buf=0x7f, aio_nbytes=4096, aio_offset=4096}]) = 1 <0.000010>
500 1700000005.000900 io_getevents(0x7f00, 1, 1, [{data=0x1, obj=0x7f10, res=4096, res2=0}], NULL) = 1 <0.000050>
500 1700000005.001000 close(3</r/\303\251t\303\251/x\\y>) = 0 <0.000010>
500 1700000005.001100 openat(AT_FDCWD</r/\303\251t\303\251>, "a b", O_RDONLY) = 3</r/\303\251t\303\251/a b> <0.000010>
500 1700000005.001200 read(3</r/\303\251t\303\251/a b>, "x"..., 4096) = 4096 <0.000010>
500 1700000005.001300 close(3</r/\303\251t\303\251/a b>) = 0 <0.000010>
500 1700000005.001400 openat(AT_FDCWD</r/\303\251t\303\251>, "n,m", O_RDONLY) = 3</r/\303\251t\303\251/n,m> <0.000010>
500 1700000005.001500 read(3</r/\303\251t\303\251/n,m>, "x"..., 4096) = 4096 <0.000010>
500 1700000005.001600 close(3</r/\303\251t\303\251/n,m>) = 0 <0.000010>
500 1700000005.001700 openat(AT_FDCWD</r/\303\251t\303\251>, "caf\303\251", O_RDONLY) = 3</r/\303\251t\303\251/caf\303\251> <0.000010>
500 1700000005.001800 read(3</r/\303\251t\303\251/caf\303\251>, "x"..., 4096) = 4096 <0.000010>
500 1700000005.001900 close(3</r/\303\251t\303\251/caf\303\251>) = 0 <0.000010>
'''


def test_metrics_and_export_give_an_escaped_file_one_name():
    lines = ESCAPED.strip().splitlines()
    # the root itself has escaped characters: it matches only once the annotations are unescaped
    d = metrics_of(lines, ["/r/été"])
    assert d["total"]["counts"] == {"open": 6, "close": 6, "read": 5, "write": 1, "stat": 1}
    pop = d["total"]["popularity_objects"]
    assert pop["distinct"] == 5 and pop["counts"] == [[2, 1], [1, 4]]   # café twice, the rest once
    header, events = trace.export_of(lines, "/r/été")
    assert header["creates"] == ["c<d>e"] and header["opens"] == 6 and other_notes(header["notes"]) == {}
    paths = [e["path"] for e in events if "path" in e]
    assert paths == ["café", "café", "c<d>e", "x\\y", "a b", "n,m", "café"]


# a thread opens and reads, the main thread closes and reopens the path (taking the same
# descriptor), the thread reads again: one table, so the close is the thread's open's and the
# second read is on the new open. The thread is made by legacy `clone` (glibc < 2.34, as
# glibc 2.31 prints it under strace -f, flags the second argument) or by `clone3`.
SHARED_TABLE = """
100 1700000006.000000 {clone} = 101 <0.000050>
101 1700000006.000100 openat(AT_FDCWD</d>, "/d/x", O_RDONLY) = 3</d/x> <0.000010>
101 1700000006.000200 read(3</d/x>, "..."..., 4096) = 4096 <0.000010>
100 1700000006.000300 close(3</d/x>) = 0 <0.000010>
100 1700000006.000400 openat(AT_FDCWD</d>, "/d/x", O_RDONLY) = 3</d/x> <0.000010>
101 1700000006.000500 read(3</d/x>, "..."..., 4096) = 4096 <0.000010>
"""
LEGACY_CLONE = ("clone(child_stack=0x7f5c3a1fdfb0, flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD|CLONE_SYSVSEM"
                "|CLONE_SETTLS|CLONE_PARENT_SETTID|CLONE_CHILD_CLEARTID, parent_tid=[101], tls=0x7f5c3a1fe700, child_tidptr=0x7f5c3a1fe9d0)")
CLONE3 = "clone3({flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD|CLONE_SYSVSEM|CLONE_SETTLS|CLONE_PARENT_SETTID|CLONE_CHILD_CLEARTID, child_tid=0x7f5c3a1fe9d0, parent_tid=0x7f5c3a1fe9d0, exit_signal=0, stack=0x7f5c399fd000, stack_size=0x7fff00, tls=0x7f5c3a1fe6c0} => {parent_tid=[101]}, 88)"


def _shared_table(clone, unfinished=False):
    text = SHARED_TABLE.format(clone=clone)
    if unfinished:   # the thread's first call comes before its clone returns: the `_adopt` path
        lines = text.strip().splitlines()
        lines[0] = f"100 1700000006.000000 {clone} <unfinished ...>"
        lines.insert(2, "100 1700000006.000150 <... " + clone.split("(")[0] + " resumed>) = 101 <0.000200>")
        text = "\n".join(lines)
    lines = text.strip().splitlines()
    return metrics_of(lines, ["/d"]), trace.export_of(lines, "/d")


@pytest.mark.parametrize("unfinished", [False, True])
def test_a_legacy_clone_shares_the_descriptor_table_as_clone3_does(unfinished):
    m3, (h3, ev3) = _shared_table(CLONE3, unfinished)
    m, (h, ev) = _shared_table(LEGACY_CLONE, unfinished)
    assert m == m3 and h == h3 and ev == ev3
    ops = [(e["lane"], e["op"], e["fd"], e.get("offset")) for e in ev]
    assert ops == [(0, "open", 0, None), (0, "read", 0, 0), (1, "close", 0, None), (1, "open", 1, None), (0, "read", 1, 0)]
    # a fork copies the table: the thread's descriptor 3 stays its first open
    mf, (hf, evf) = _shared_table("clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|CLONE_CHILD_SETTID|SIGCHLD, child_tidptr=0x7f)", unfinished)
    assert [(e["lane"], e["op"], e["fd"]) for e in evf][-1] == (0, "read", 0)


# four opens of one log with O_APPEND, the first truncating it, 4 KiB written through each:
# the file the trace made is 16 KiB, so each write starts where the last one ended
APPENDS = "\n".join(
    f'300 1700000007.{4 * i:04d}00 openat(AT_FDCWD</d>, "/d/log", O_WRONLY|O_CREAT|O_APPEND{"|O_TRUNC" if i == 0 else ""}|O_CLOEXEC, 0644) = 3</d/log> <0.000010>\n'
    f'300 1700000007.{4 * i + 1:04d}00 write(3</d/log>, "x"..., 4096) = 4096 <0.000010>\n'
    f'300 1700000007.{4 * i + 2:04d}00 close(3</d/log>) = 0 <0.000010>'
    for i in range(4))


def test_an_append_to_a_file_the_trace_made_starts_at_its_end():
    lines = APPENDS.strip().splitlines()
    d = metrics_of(lines, ["/d"])
    t = d["total"]
    assert other_notes(d["notes"]) == {}
    assert t["reuse_extents"]["first_touch"] == {"read": 0, "write": 4 * 4096}
    assert t["popularity_bytes"]["counts"] == [[1, 4 * 4096]]
    header, events = trace.export_of(lines, "/d")
    assert [e["offset"] for e in events if e["op"] == "write"] == [0, 4096, 8192, 12288]
    assert other_notes(header["notes"]) == {"append_positions_resolved": 4}
    # the exported file measures as the strace does
    assert metrics_of_export([json.dumps(header)] + [json.dumps(e) for e in events])["total"] == t


def test_an_append_whose_base_the_trace_cannot_know_is_noted():
    # no truncation, no creation the trace saw; then a rename and an unlink end what is known
    known = APPENDS.replace("|O_TRUNC", "")
    d = metrics_of(known.strip().splitlines(), ["/d"])
    assert other_notes(d["notes"]) == {"append_to_unknown_size": 4}
    lines = (APPENDS + '\n300 1700000008.000000 truncate("/d/log", 100) = 0 <0.000010>'
             '\n300 1700000008.000100 rename("/d/log", "/d/old") = 0 <0.000010>'
             '\n300 1700000008.000200 openat(AT_FDCWD</d>, "/d/old", O_WRONLY|O_APPEND) = 4</d/old> <0.000010>'
             '\n300 1700000008.000300 write(4</d/old>, "x"..., 10) = 10 <0.000010>'
             '\n300 1700000008.000400 unlink("/d/old") = 0 <0.000010>'
             '\n300 1700000008.000500 openat(AT_FDCWD</d>, "/d/old", O_WRONLY|O_CREAT|O_APPEND, 0644) = 5</d/old> <0.000010>'
             '\n300 1700000008.000600 write(5</d/old>, "x"..., 10) = 10 <0.000010>').strip().splitlines()
    header, events = trace.export_of(lines, "/d")
    assert [e.get("offset") for e in events if e["op"] == "write"] == [0, 4096, 8192, 12288, 100, None]
    assert other_notes(metrics_of(lines, ["/d"])["notes"]) == {"append_to_unknown_size": 1}


# strace prints the first 32 elements of an array unless given `-v`: a 40-request
# io_submit, its 40 results, and a 40-iovec preadv, as a trace taken without it shows them
_CB = "{{aio_data={d:#x}, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</d/idx>, aio_buf=0x7f, aio_nbytes=4096, aio_offset={o}}}"
_EV = "{{data={d:#x}, obj=0x7f10, res=4096, res2=0}}"
_IOV = '{iov_base="\\0\\0"..., iov_len=4096}'


def _cut(elems, n=32):
    return "[" + ", ".join(elems[:n]) + (", ...]" if len(elems) > n else "]")


def _arrays(n):
    cbs = [_CB.format(d=i + 1, o=i * 4096) for i in range(40)]
    evs = [_EV.format(d=i + 1) for i in range(40)]
    return f"""
300 1700000003.000000 openat(AT_FDCWD</d>, "idx", O_RDONLY) = 3</d/idx> <0.000010>
300 1700000003.000100 io_submit(0x7f00, 40, {_cut(cbs, n)}) = 40 <0.000010>
300 1700000003.000200 io_getevents(0x7f00, 40, 40, {_cut(evs, n)}, NULL) = 40 <0.000050>
300 1700000003.000300 preadv(3</d/idx>, {_cut([_IOV] * 40, n)}, 40, 0) = 163840 <0.000050>
"""


def test_arrays_strace_cut_at_32_elements_are_noted():
    whole = total(_arrays(40))
    assert whole["total"]["fan_out"] == {"40": 1}
    assert not any("truncated" in k for k in whole["notes"])
    cut = total(_arrays(32))
    # the 8 requests past the 32nd are not in the trace: what and where they read is
    # unknown, so they are not counted, and the notes say how many and to trace with -v
    assert cut["total"]["fan_out"] == {"32": 1}
    assert cut["notes"]["aio_requests_truncated"] == 8
    assert cut["notes"]["aio_events_truncated"] == 8
    assert cut["notes"]["iov_arrays_truncated"] == 1
    assert "strace -v" in cut["notes"]["arrays_truncated"]
    header, _ = trace.export_of(_arrays(32).strip().splitlines(), "/d")
    assert header["notes"]["aio_requests_truncated"] == 8


def test_a_cut_iovec_list_takes_the_bytes_the_call_moved():
    # 32 of 40 iovecs shown sum to 131072; the call moved 163840, the whole list's length
    one = lambda n: "\n".join(l for l in _arrays(n).strip().splitlines() if "io_" not in l)
    whole, cut = total(one(40))["total"], total(one(32))["total"]
    assert cut["bytes_read"] == whole["bytes_read"] == 163840
    assert cut["request_size"] == whole["request_size"] and cut["request_size"]["read"]["max"] == 163840
# the command line (RC1 review): a file the tool cannot open is a one-line error naming it,
# exit 1, never a traceback; two rules for `compare` are a usage error, exit 2, before any
# work; `-` is UTF-8 whatever the locale, and a message the console cannot spell is escaped
def _trace_tool(*args, env=None, stdin=None):
    return subprocess.run([str(TRACE_BIN), *map(str, args)], capture_output=True, cwd=BUILDER, env=os.environ if env is None else env, input=stdin)


UNICODE_TRACE = """
100 1700000001.000000 openat(AT_FDCWD</cwd>, "/d/\u00e9", O_RDONLY|O_CLOEXEC) = 3</d/\u00e9> <0.000010>
100 1700000001.000100 read(3</d/\u00e9>, "x"..., 4096) = 4096 <0.000010>
100 1700000001.000200 close(3</d/\u00e9>) = 0 <0.000010>
""".lstrip().encode("utf-8")


def test_a_file_the_tool_cannot_open_is_an_error_naming_it(tmp_path):
    st = tmp_path / "st.txt"
    st.write_bytes(UNICODE_TRACE)
    absent, nodir = tmp_path / "absent", tmp_path / "no" / "x.json"
    for args, path in ((["metrics", absent, "--root", "/d"], absent), (["export", absent, "--root", "/d", "-o", tmp_path / "x.jsonl"], absent),
                       (["metrics", st, "--root", "/d", "-o", nodir], nodir), (["export", st, "--root", "/d", "-o", nodir], nodir)):
        r = _trace_tool(*args)
        assert (r.returncode, r.stderr.decode()) == (1, f"aeiou-trace {args[0]}: {path}: No such file or directory (os error 2)\n"), r.stderr


def test_max_distance_with_a_judging_rule_is_a_usage_error(tmp_path):
    tol = tmp_path / "tol.json"
    for rule, said in ((["--judge"], "--judge"), (["--tolerances", tol], "--tolerances (which implies --judge)"), (["--self", tol], "--self (which implies --judge)")):
        r = _trace_tool("compare", tmp_path / "a.json", tmp_path / "b.json", "--max-distance", "0.1", *rule)
        err = r.stderr.decode()
        assert r.returncode == 2 and r.stdout == b"", err
        assert err.startswith(f"aeiou-trace compare: --max-distance cannot be used with {said}: they are two rules; give one\n\nUsage: aeiou-trace compare "), err
        assert err.endswith("For more information, try 'aeiou-trace compare --help'.\n"), err


def test_stdin_is_utf8_and_the_console_escapes_what_it_cannot_spell(tmp_path):
    # LC_ALL=C without UTF-8 mode: stdin decodes as ASCII (a path's é two lone surrogates in
    # the export, a different sha256); PYTHONIOENCODING=ascii is a console with no escape for
    # the -o path aeiou-trace prints after the work
    base = {k: v for k, v in os.environ.items() if not k.startswith("LC_") and k not in ("LANG", "PYTHONIOENCODING", "PYTHONUTF8")}
    out = {}
    for locale, mode in (("C.UTF-8", "1"), ("C", "0")):
        o = tmp_path / f"{locale}.jsonl"
        r = _trace_tool("export", "-", "--root", "/d", "-o", o, env={**base, "LC_ALL": locale, "PYTHONUTF8": mode}, stdin=UNICODE_TRACE)
        assert r.returncode == 0, r.stderr
        out[locale] = o.read_bytes()
    assert out["C"] == out["C.UTF-8"]
    assert [e.get("path") for e in map(json.loads, out["C"].splitlines())][1] == "\u00e9"
    st, o = tmp_path / "st.txt", tmp_path / "\u00e9.jsonl"
    st.write_bytes(UNICODE_TRACE)
    # the binary writes its messages in UTF-8 whatever the console's encoding (the Python tool
    # escaped what an ASCII console could not spell)
    r = _trace_tool("export", st, "--root", "/d", "-o", o, env={**base, "PYTHONIOENCODING": "ascii"})
    assert r.returncode == 0 and "\u00e9.jsonl\n".encode() in r.stdout, r.stderr


# the exporter's paths (RC1 review): every path is what the runner accepts (`trace.rs`,
# `check_path`): relative, non-empty, no `..`, and `.` (the root) only where the call leaves
# the root as it is; a call that changes the root itself is left out with a counted note.
# Paths and roots are normalized as Linux resolves them: `//d` is `/d`, and `/` is a root.
ROOT_PATHS = """
100 1700000001.000000 mkdir("{r}", 0755) = -1 EEXIST (File exists) <0.000010>
100 1700000001.000100 openat(AT_FDCWD</cwd>, "{r}", O_RDONLY|O_CREAT, 0644) = -1 EISDIR (Is a directory) <0.000010>
100 1700000001.000200 stat("{r}/", {{st_mode=S_IFDIR}}) = 0 <0.000010>
100 1700000001.000300 openat(AT_FDCWD</cwd>, "{r}/../{b}/./a//b", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3 <0.000010>
100 1700000001.000400 write(3, "y"..., 100) = 100 <0.000010>
100 1700000001.000500 close(3) = 0 <0.000010>
100 1700000001.000600 rename("{r}/a/b", "{r}/c") = 0 <0.000010>
100 1700000001.000700 chdir("{r}") = 0 <0.000010>
100 1700000001.000800 stat("../{b}/c", {{st_mode=S_IFREG}}) = 0 <0.000010>
100 1700000001.000900 stat("/{r}/c", {{st_mode=S_IFREG}}) = 0 <0.000010>
100 1700000001.001000 rmdir("{r}") = -1 ENOTEMPTY (Directory not empty) <0.000010>
"""


def _runner_accepts(e) -> bool:
    """`check_path` of `runner/aeiou/src/trace.rs` for one exported line."""
    keep = e["op"] == "stat" or (e["op"] == "open" and "CREAT" not in e["flags"] and "TRUNC" not in e["flags"])
    for p in (e[k] for k in ("path", "to") if k in e):
        parts = [c for c in p.split("/") if c not in ("", ".")]
        if not p or p.startswith("/") or ".." in parts or (not parts and not keep):
            return False
    return True


@pytest.mark.parametrize("root,spelled", [("/d", "/d"), ("/d/", "/d"), ("//d", "//d"), ("/d", "//d"), ("/d/sub/..", "/d")])
def test_every_exported_path_is_one_the_runner_accepts(root, spelled):
    b = spelled.rstrip("/").rsplit("/", 1)[1]
    h, ev = _export(ROOT_PATHS.format(r=spelled, b=b), root)
    assert h["root"] == "/d"
    assert all(_runner_accepts(e) for e in ev), ev
    assert [(e["op"], e.get("path"), e.get("to")) for e in ev if "path" in e] == [
        ("stat", ".", None), ("open", "a/b", None), ("rename", "a/b", "c"), ("stat", "c", None), ("stat", "c", None)]
    assert h["creates"] == ["a/b", "c"]
    n = h["notes"]
    assert n["calls_not_exported"] == 3 and n["not_exported:mkdir:the root itself"] == n["not_exported:rmdir:the root itself"] == 1
    assert n["not_exported:open:creates or truncates the root"] == 1


def test_the_root_slash_is_every_path_and_double_slash_is_slash():
    for root in ("/", "//"):
        h, ev = _export('100 1700000001.000000 stat("//", {st_mode=S_IFDIR}) = 0 <0.000010>\n'
                        '100 1700000001.000100 stat("/x", {st_mode=S_IFREG}) = 0 <0.000010>\n', root)
        assert h["root"] == "/" and [e["path"] for e in ev] == [".", "x"], (root, ev)
    assert metrics_of(['100 1700000001.000000 stat("/x", {st_mode=S_IFREG}) = 0 <0.000010>'], ["/"])["total"]["ops"] == 1


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_the_runner_loads_an_export_that_mkdirs_its_root(tmp_path):
    h, ev = _export(ROOT_PATHS.format(r="/d", b="d"))
    out = tmp_path / "app.jsonl"
    sha = write_export(str(out), h, ev)
    node_ast = tmp_path / "node.ast.json"
    node_ast.write_text(json.dumps({"ast": "0.36", "name": "trace_root", "doc": "calls on the root itself", "params": {}, "datasets": {},
                                    "actors": {"app": {"count": 1, "body": [{"trace": {"file": out.name, "sha256": sha}}]}}}))
    r = subprocess.run([str(RUNNER), "dry-run", str(node_ast), "--replicas", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# a short write and the retry of its rest, between them a failed one (RC1 review): a
# write contributes what the call returned, as a read does, to the bytes, the blocks touched,
# the runs, and the position a sequential call leaves; a failed one contributes nothing. The
# file the trace leaves is 8192 bytes, and the read of it ends at its end.
SHORT_WRITE = """
700 1700000007.000000 openat(AT_FDCWD</d>, "/d/out", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3</d/out> <0.000010>
700 1700000007.000100 write(3</d/out>, "y"..., 8192) = 5000 <0.000010>
700 1700000007.000200 write(3</d/out>, "y"..., 3192) = -1 ENOSPC (No space left on device) <0.000010>
700 1700000007.000300 write(3</d/out>, "y"..., 3192) = 3192 <0.000010>
700 1700000007.000400 close(3</d/out>) = 0 <0.000010>
700 1700000007.000500 openat(AT_FDCWD</d>, "/d/out", O_RDONLY) = 3</d/out> <0.000010>
700 1700000007.000600 read(3</d/out>, "y"..., 8192) = 8192 <0.000010>
700 1700000007.000700 close(3</d/out>) = 0 <0.000010>
"""


def _short_write_export(tmp_path):
    h, ev = _export(SHORT_WRITE)
    out = tmp_path / "app.jsonl"
    sha = write_export(str(out), h, ev)
    return h, ev, out, sha


def test_a_short_or_failed_write_moves_what_it_returned(tmp_path):
    h, ev, out, _ = _short_write_export(tmp_path)
    writes = [(e.get("offset"), e["len"], e.get("ret")) for e in ev if e["op"] == "write"]
    assert writes == [(None, 8192, 5000), (None, 3192, "ENOSPC"), (None, 3192, 3192)]
    a = metrics_of(SHORT_WRITE.strip().splitlines(), ["/d"])["total"]
    assert a["bytes_written"] == 8192 and a["bytes_read"] == 8192
    # one run of the two writes that moved bytes, 0..5000 and 5000..8192
    assert a["run_length"]["write"]["bytes"]["max"] == 8192 and a["run_length"]["write"]["ops"]["max"] == 2
    assert metrics_of_export(out.read_text().splitlines())["total"] == a


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_the_trace_nodes_dry_run_moves_what_a_short_write_returned(tmp_path):
    _, _, out, sha = _short_write_export(tmp_path)
    node_ast = tmp_path / "node.ast.json"
    node_ast.write_text(json.dumps({"ast": "0.36", "name": "trace_short_write", "doc": "a short and a failed write", "params": {}, "datasets": {},
                                    "actors": {"app": {"count": 1, "body": [{"trace": {"file": out.name, "sha256": sha}}]}}}))
    dry = tmp_path / "node.dry.json"
    r = subprocess.run([str(RUNNER), "dry-run", str(node_ast), "--replicas", "1", "--metrics-json", str(dry)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    nd = json.loads(dry.read_text())["total"]
    assert nd == metrics_of_export(out.read_text().splitlines())["total"]
    assert nd["bytes_written"] == 8192


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_the_trace_nodes_run_leaves_the_file_a_short_write_left(tmp_path):
    """The run issues each write at its length and checks it so, but a sequential one leaves
    the position the traced call left: the file is the application's 8192 bytes under every
    backend, the sync one's `write(2)` at the file position included."""
    _, _, out, sha = _short_write_export(tmp_path)
    node_ast = tmp_path / "node.ast.json"
    node_ast.write_text(json.dumps({"ast": "0.36", "name": "trace_short_write", "doc": "a short and a failed write", "params": {}, "datasets": {},
                                    "actors": {"app": {"count": 1, "body": [{"trace": {"file": out.name, "sha256": sha}}]}}}))
    for backend in ("sync", "io_uring", "libaio"):
        root = tmp_path / ("root-" + backend)
        root.mkdir()
        r = subprocess.run([str(RUNNER), "run", str(node_ast), "--replicas", "1", "--root", str(root), "--time-scale", "0", "--posix", backend], capture_output=True, text=True)
        assert r.returncode == 0, backend + "\n" + r.stdout + r.stderr
        assert (root / "out").stat().st_size == 8192, backend


def test_an_exported_trace_is_read_as_the_runner_reads_it(tmp_path):
    """`aeiou-trace metrics` read an exported trace file, which the runner's `trace` node reads
    too, with plain `json.loads` (RC1 review, R21): a line with a lone surrogate (`\\ud800`)
    or a repeated key passed, and a line that is not JSON ended in a traceback. Since the port
    (DESIGN_REVIEW.md §3.89) it reads each line with the runner's own parser (`trace::Line`), so
    it refuses what the runner refuses in the runner's words, naming the file and the line."""
    head = '{"aeiou_trace": 1, "root": "/x", "lanes": 1, "lines": 1}\n'
    for i, (line, said) in enumerate([
        ('{"lane": 0, "op": "stat", "path": "a\\ud800"}', "line 2: unexpected end of hex escape at line 1 column 43"),
        ('{"lane": 0, "op": "stat", "path": "a", "path": "b"}', "line 2: duplicate field `path` at line 1 column 51"),
        ('{"lane": 0, "op"', "line 2: EOF while parsing an object at line 1 column 16"),
        ('[1]', "line 2: not a JSON object"),
    ]):
        f = tmp_path / f"t{i}.jsonl"
        f.write_text(head + line + "\n", encoding="utf-8")
        r = _trace_tool("metrics", f)
        assert (r.returncode, r.stderr.decode()) == (1, f"aeiou-trace metrics: {f}: {said}\n"), r.stderr


def test_a_trace_with_no_counted_call_fails_and_exports_nothing(tmp_path, capsys):
    """aeiou-trace(1) EXIT STATUS (RC1 review, R51): a trace with no counted call is status 1,
    with what was read and what parsed (a `--root` that matches none of its paths, or an input
    that is no strace); `export` then writes no file, a `trace` node of which would run nothing."""
    st, junk = tmp_path / "t.st", tmp_path / "junk.txt"
    st.write_text(SEQUENTIAL.strip() + "\n")
    junk.write_text("hello\nworld\n")
    assert cli(["metrics", str(st), "--root", "/elsewhere"]) == 1
    err = capsys.readouterr().err
    assert err == (f"aeiou-trace metrics: {st}: no call under --root /elsewhere (15 line(s) read, 13 parsed as strace calls): "
                   "check --root against the paths the trace shows\n"), err
    assert cli(["metrics", str(junk), "--root", "/d"]) == 1
    err = capsys.readouterr().err
    assert f"{junk}: no call under --root /d (2 line(s) read, 0 parsed as strace calls): not an strace" in err, err
    out = tmp_path / "x.jsonl"
    assert cli(["export", str(st), "--root", "/elsewhere", "-o", str(out)]) == 1
    assert f"{out} not written" in capsys.readouterr().err and not out.exists()
    # a trace file with no call in it (an export made before this rule) is refused as well
    empty = tmp_path / "empty.jsonl"
    empty.write_text(json.dumps({"aeiou_trace": 1, "source": "strace", "root": "/d", "lanes": 0, "lines": 0, "opens": 0, "creates": [], "notes": {}}) + "\n")
    assert cli(["metrics", str(empty)]) == 1
    assert capsys.readouterr().err == f"aeiou-trace metrics: {empty}: a trace file with no call in it\n"
    # and a root that matches is still status 0
    assert cli(["metrics", str(st), "--root", "/d", "-o", str(tmp_path / "m.json")]) == 0


def test_compare_describes_the_metrics_of_an_exported_trace(tmp_path, capsys):
    """(RC1 review, R52) the metrics of a trace file were described as a dry-run's, `trace of
    None seed None gpus None`."""
    st, exported, m = tmp_path / "t.st", tmp_path / "t.jsonl", tmp_path / "m.json"
    st.write_text(SEQUENTIAL.strip() + "\n")
    assert cli(["export", str(st), "--root", "/d", "-o", str(exported)]) == 0
    assert cli(["metrics", str(exported), "-o", str(m)]) == 0
    capsys.readouterr()
    assert cli(["compare", str(m), str(m)]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"A: {m}: trace file {exported} of /d (order: completion; 1 instance(s), 1 lane(s))\n"), out
    assert "None" not in out


@pytest.mark.parametrize("flag,value", [("--max-distance", "nan"), ("--max-distance", "inf"), ("--max-distance", "-1"),
                                        ("--chain-gap-us", "-1"), ("--chain-gap-us", "nan")])
def test_a_bound_that_is_not_a_finite_non_negative_number_is_a_usage_error(tmp_path, capsys, flag, value):
    """(RC1 review, R62) `--max-distance nan` passed every row, and a negative bound was taken."""
    st = tmp_path / "t.st"
    st.write_text(SEQUENTIAL.strip() + "\n")
    cmd, metavar = ("compare", "X") if flag == "--max-distance" else ("metrics", "US")
    args = [str(st), str(st)] if cmd == "compare" else [str(st), "--root", "/d"]
    # the binary's parser, in its own words (runner/REFERENCE.md §15)
    assert cli([cmd, *args, f"{flag}={value}"]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"aeiou-trace {cmd}: invalid value '{value}' for '{flag} <{metavar}>': not a finite number at least 0\n\nUsage: aeiou-trace {cmd} "), err
    assert cli(["compare", str(st), str(st), "--max-distance=0"]) == 1   # 0 is a bound (the strace is no metrics document)
    assert capsys.readouterr().err.startswith(f"aeiou-trace compare: {st}: ")


def test_the_binary_is_found_as_the_tests_say_and_export_takes_its_options(monkeypatch, tmp_path):
    """`trace.binary`: `$AEIOU_TRACE`, else beside `$AEIOU_RUNNER`, else the `PATH`, else the
    checkout's release build, else a refusal naming the variable; `export_of` passes `--exclude`
    and `--cwd` through."""
    real = trace.binary()
    monkeypatch.setenv("AEIOU_TRACE", "/x/aeiou-trace")
    assert trace.binary() == "/x/aeiou-trace"
    monkeypatch.delenv("AEIOU_TRACE")
    (tmp_path / "aeiou-trace").write_text("")
    monkeypatch.setenv("AEIOU_RUNNER", str(tmp_path / "aeiou"))
    assert trace.binary() == str(tmp_path / "aeiou-trace")
    monkeypatch.delenv("AEIOU_RUNNER")
    monkeypatch.setattr(trace.shutil, "which", lambda name: "/on/the/path/" + name)
    assert trace.binary() == "/on/the/path/aeiou-trace"
    monkeypatch.setattr(trace.shutil, "which", lambda name: None)
    monkeypatch.setattr(trace, "__file__", str(tmp_path / "a" / "b" / "trace.py"))
    with pytest.raises(BuildError, match="AEIOU_TRACE"):
        trace.binary()
    monkeypatch.setenv("AEIOU_TRACE", real)
    lines = ['100 1700000001.000000 openat(AT_FDCWD</d>, "skip/x", O_RDONLY) = 3</d/skip/x> <0.000010>',
             '100 1700000001.000100 read(3</d/skip/x>, "x"..., 10) = 10 <0.000010>',
             '100 1700000001.000200 openat(AT_FDCWD, "keep", O_RDONLY) = 4 <0.000010>',
             '100 1700000001.000300 read(4, "x"..., 10) = 10 <0.000010>']
    _, events = trace.export_of(lines, "/d", exclude=["skip/*"], cwd="/d")
    assert [e.get("path") for e in events if e["op"] == "open"] == ["keep"]


def test_aeiou_trace_has_a_version_as_every_tool_does():
    """(RC1 review, R63) `-V, --version`, the last row of the help, as in every tool of the suite."""
    r = _trace_tool("--version")
    assert (r.returncode, r.stdout.decode()) == (0, f"aeiou-trace {aeiou.__version__}\n"), r.stderr
    assert _trace_tool("-V").stdout == r.stdout
    lines = _trace_tool("--help").stdout.decode().rstrip().splitlines()
    assert lines[-2].startswith("  -h, --help") and lines[-1].startswith("  -V, --version") and lines[-1].endswith("Print version")


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_kv_tiered_nodes_follow_the_replicas(tmp_path):
    """Brief items 84 and 85 (DESIGN_REVIEW.md §3.100, the notes "Item 84's contract: designed and
    approved" and "Item 85: replicas, designed and approved", E4 and E5, with the user's
    per-copy sessions and copy-major affinity of 2026-12-01): an instance of the actor is a
    node; the copies are the replicas, `max(1, gpus_node div (tp × pp))` a node, contiguous,
    the nodes as many as they fill; copy c serves sessions c × sessions_copy to its next
    sessions_copy − 1, keyed by their global ids, so the demand is the same however the
    copies are spread over nodes and servers; a node's timeline holds its engines (G1, slots)
    and its servers (G2, G3 a directory made at its start, the books of G4). A chunk is a file
    a KV rank, `tp × pp` of them (`pp` alone under `mla`), each `chunk_bytes / world`, named by
    its rank; an engine larger than a node is one instance whose ranks' files are on the
    servers of the nodes it spans."""
    for name in ("lmcache_local_disk_tiered", "lmcache_local_disk_tiered_g4"):
        ast = json.loads(ast_path(name).read_text())
        assert ast["ast"] == "0.43" and list(ast["actors"]) == ["node"]
        assert {"sessions_copy", "gpus_node", "servers_node", "mla"} <= set(ast["params"])
        assert not {"sessions", "nodes", "copies_node"} & set(ast["params"])
        tl = next(walk(ast, "timeline"))
        assert tl["keyed"] == "lanes"
        case = case_dir(name, "agentx-tiered-g4" if name.endswith("g4") else "agentx-tiered")
        base = json.loads((case / "params.json").read_text())

        def dry(replicas, gpus_node, servers=1, tp=1, pp=1, mla=0, trace=None):
            doc = json.loads(json.dumps(base))
            doc["params"].update({"tp": {"default": tp}, "pp": {"default": pp}})
            pf = tmp_path / f"p-{name}-{replicas}-{gpus_node}-{servers}-{tp}-{pp}-{mla}.json"
            pf.write_text(json.dumps(doc))
            args = [str(RUNNER), "dry-run", str(ast_path(name)), "--replicas", str(replicas), "--seed", "1",
                    "--params-file", str(pf), "--param", "sessions_copy=1", "--param", "slots=4",
                    "--param", "chunk_bytes=4096", "--param", "g1_bytes=16384000", "--param", "g2_bytes=1228800",
                    "--param", "g3_bytes=12288000", "--param", f"gpus_node={gpus_node}",
                    "--param", f"servers_node={servers}", "--param", f"mla={mla}"]
            if name.endswith("g4"):
                args += ["--param", "g4_bytes=12288000"]
            if trace:
                args += ["--emit-trace", str(trace)]
            return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        def demand(proc):
            out, err = proc.communicate()
            assert proc.returncode == 0, err
            return next(l for l in out.splitlines() if l.startswith("demand "))

        def ops(trace):
            return [json.loads(line) for line in trace.read_text().splitlines()[1:]]

        # every dry run at once: each a session a copy, the corpus's sessions long to plan
        out, e5, mla, span = (tmp_path / f"{name}-{k}.jsonl" for k in ("e4", "e5", "mla", "span"))
        runs = [dry(4, 1), dry(4, 2, 2, trace=out), dry(4, 8), dry(2, 1),
                dry(1, 2, tp=2, trace=e5), dry(1, 2, tp=2, mla=1, trace=mla), dry(1, 2, tp=2, pp=2, trace=span)]
        four, two_by_two, short, two, *_ = [demand(p) for p in runs]
        # E4: the demand of four copies the same on four nodes, two nodes of two copies on two
        # servers each, and one short node of eight places
        assert four == two_by_two == short != two
        recs = ops(out)
        assert sorted(o["path"] for o in recs if o["op"] == "mkdir") == ["kv/0", "kv/1", "kv/2", "kv/3"]
        g3 = {o["path"] for o in recs if o.get("path", "").startswith("kv/") and o["op"] != "mkdir"}
        assert {p.split("/")[1] for p in g3} == {"0", "1", "2", "3"} and all(p.count("/") == 2 for p in g3)
        if name.endswith("g4"):
            assert all(o["path"].count("/") == 1 for o in recs if o.get("path", "").startswith("kv4/"))

        # E5: TP 2 on a node of two, a file a rank, half a chunk each, named by the rank
        recs = ops(e5)
        names = [o["path"].split("/")[-1] for o in recs if o["op"] == "open" and o.get("path", "").startswith("kv")]
        ranks = [n.split("@")[0] for n in names]
        assert set(ranks) == {"0", "1"} and ranks.count("0") == ranks.count("1")
        assert {o["len"] for o in recs if o["op"] in ("write", "read")} == {2048}
        # under MLA only PP splits: one file a chunk, the whole chunk
        recs = ops(mla)
        assert {o["path"].split("/")[-1].split("@")[0] for o in recs if o["op"] == "open" and o.get("path", "").startswith("kv")} == {"0"}
        assert {o["len"] for o in recs if o["op"] in ("write", "read")} == {4096}
        # an engine of four GPUs on nodes of two: one instance, a server on each node it spans,
        # ranks 0 and 1 on the first, 2 and 3 on the second
        recs = ops(span)
        assert sorted(o["path"] for o in recs if o["op"] == "mkdir") == ["kv/0", "kv/1"]
        where = {(p.split("/")[1], p.split("/")[2].split("@")[0]) for o in recs if o["op"] == "open"
                 for p in [o.get("path", "")] if p.startswith("kv/")}
        assert where == {("0", "0"), ("0", "1"), ("1", "2"), ("1", "3")}
        assert {o["len"] for o in recs if o["op"] in ("write", "read")} == {1024}


def test_the_scout_case_checks_vllms_startup_at_resolve():
    """Brief item 85, E6 (2026-12-01): the Llama-4-Scout case, an engine of TP 8 a node of eight
    ~~H100s~~ B200s (since 2026-12-04, the H100 case retired), its chunk a file a KV rank of 6 MiB,
    G1 counted as vLLM's hybrid allocator keeps it (every token of the global layers, ~~a window of
    the local ones a slot~~ a running request's window of the local ones), and vLLM's startup
    check a constraint of the case judged at resolve: a G1 that cannot hold one request of
    max_model_len is refused before anything is planned."""
    lock = json.loads((case_dir("lmcache_local_disk_tiered", "agentx-scout-b200") / "case.lock.json").read_text())
    run, = lock["runs"]
    assert run["params"]["tp"] == {"default": 8} and run["params"]["gpus_node"] == {"default": 8}
    assert run["params"]["chunk_bytes"]["default"] // 8 == 6 * 1024 * 1024
    assert [c["names"] for c in lock["constraints"]] == [
        ["param.g1_bytes", "param.g1_token_bytes", "param.g1_window_bytes", "param.max_model_len"], ["param.cap", "param.max_model_len"],
        ["result.group.ttft.p99_c95_s"], ["result.group.ttft.late_p99_s"]]
    # the load point's SLA and, invalid past it, the host's lateness budget (brief item 83 (i), stage 4)
    assert [c.get("invalid", False) for c in lock["constraints"]] == [False, False, False, True]
    r = subprocess.run([str(RUNNER), "dry-run", "--case", "agentx-scout-b200", "--replicas", "1", "--seed", "1",
                        "--param", "g1_bytes=50000000000"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "constraint(s) not met at resolve, an invalid run, refused before any I/O: param.max_model_len * param.g1_token_bytes" in r.stderr
    assert "\nfingerprint " not in r.stdout


@pytest.mark.skipif(not RUNNER.exists(), reason="needs the runner binary")
def test_the_shipped_scout_case_runs_end_to_end(tmp_path):
    """GitHub issues 1 to 4 (2026-12-16) and the seed of a state (found 2026-12-29): `QUICKSTART.md`'s
    three commands on the shipped case at seed 1, its window 10 s and its chunks 64 bytes a rank,
    the tiers in proportion and G3 small enough to evict: the plan, the state, the run and its gate, and
    the reset. No lane outlives W + M by more than the steps in flight: a think time that
    would pass the window ends with it."""
    shm = pathlib.Path("/dev/shm")
    results = tempfile.mkdtemp(prefix="aeiou-scout-", dir=shm if shm.is_dir() else None)     # off the storage under test
    try:
        root = tmp_path / "root"
        root.mkdir()
        chunk = 512                                                     # 64 bytes a KV rank, 48 MiB a chunk in the case
        case = ["--case", "agentx-scout-b200", "--replicas", "1", "--seed", "1", "--param", "warmup_s=5", "--param", "measured_s=5",
                "--param", "sessions_copy=40", "--param", "life_s=10", "--param", "decode_ns=500000", "--param", f"chunk_bytes={chunk}",
                "--param", f"g2_bytes={chunk * 400}", "--param", f"g3_bytes={chunk * 1200}"]

        def aeiou(cmd, *extra):
            return subprocess.run([str(RUNNER), cmd, *case, *extra], capture_output=True, text=True, cwd=ROOT, timeout=300)
        dry = aeiou("dry-run")
        assert dry.returncode == 0, dry.stderr
        ends = float(re.search(r"^timeline: the last lane ends ([0-9.]+) s after time zero", dry.stdout, re.M)[1])
        assert 10 <= ends < 40, dry.stdout                             # the last requests' decodes, not their think times
        demand = re.search(r"^demand ([0-9a-f]{16})", dry.stdout, re.M)[1]
        r = aeiou("datagen", "--root", str(root))
        assert r.returncode == 0, r.stderr
        r = aeiou("run", "--root", str(root), "--expect-demand", demand, "--no-drop-caches", "--results", f"{results}/scout")
        assert r.returncode in (0, 3), r.stdout[-3000:] + r.stderr       # 3: valid, and past the SLA on this host
        report, = pathlib.Path(results).glob("scout-*/report.json")
        assert json.loads(report.read_text())["result"], report.read_text()[:2000]
        kinds = dict(k.split("=") for k in re.search(r"by kind: (.*)", r.stdout)[1].split())
        # which tier holds a chunk follows the run, so ten seconds on a quick host may load none from G3
        assert int(kinds["mkdir"]) == 1 and int(kinds["write"]) > 0 and int(kinds["unlink"]) > 0, kinds
        assert int(kinds["open"]) == int(kinds["write"]) + int(kinds.get("read", 0)), kinds
        assert (root / "kv" / "0").is_dir()
        r = aeiou("datagen", "--root", str(root))                       # the reset, from the run's order log
        assert r.returncode == 0, r.stderr
        assert not (root / "kv" / "0").exists(), "this case's history leaves nothing"
    finally:
        shutil.rmtree(results)


def test_the_kv_abstracts_chunk_ops_are_a_group_at_the_same_place_in_both():
    """Brief item 87: a request's calls on its chunks are one `group` in the caller's body (contract
    0.35), so the G3 path and the G4 path, which write different statements, leave every draw
    after them where it was, and the two abstracts' sessions and demand the same: each group stands
    at the same path in both, and no padding stands in for statements the G4 path lacks (eight
    `let`s did from 2026-12-02's stage 2 until the group)."""
    def groups(x, path=()):
        if isinstance(x, dict):
            # a `publish`'s `group` is an expression; a measured group (contract 0.36) is its lane's measurement, not the chunk ops
            if isinstance(x.get("group"), dict) and "body" in x["group"] and "measure" not in x["group"]:
                yield x["group"]["name"], path
            for k, v in x.items():
                yield from groups(v, path + (k,))
        elif isinstance(x, list):
            for i, v in enumerate(x):
                yield from groups(v, path + (i,))
    found = {}
    for name in ("lmcache_local_disk_tiered", "lmcache_local_disk_tiered_g4"):
        ast = json.loads(ast_path(name).read_text())
        found[name] = dict(groups(ast))
        assert not [w for w in walk(ast, "let") if re.search(r"pad\d+$", str(w.get("name")))], name
    assert found["lmcache_local_disk_tiered"] == found["lmcache_local_disk_tiered_g4"]
    assert set(found["lmcache_local_disk_tiered"]) == {k + "chunk" for k in KV_LANES}     # the main agent's, and a sub-agent's and a helper's in each arm
