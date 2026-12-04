"""No I/O of aeiou's own during the measured run (DESIGN_REVIEW.md §3.78 point 16, a rule):
nothing the runner writes for its own records (the report, the step times, the counters)
touches a file system between the gate and the end of the run; they are held in memory and
written after it. Checked under `strace -f -y`: between the run's first and last op on a file of
its dataset (the manifest checks come before the gate), every path a call names, and every file
a write goes to, is under the root, a pseudo file system (`/proc`, `/sys`, `/dev`), a pipe, or a
socket."""
import os
import pathlib
import re
import shutil
import subprocess

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUNNER = pathlib.Path(os.environ.get("AEIOU_RUNNER", ROOT / "runner" / "target" / "release" / "aeiou")).resolve()
AST = next((ROOT / "workloads").rglob("file_per_sample.ast.json"))
PARAMS = AST.parent / "params" / "smoke.params.json"


def _strace_works():
    if not shutil.which("strace"):
        return False
    return subprocess.run(["strace", "-f", "-o", os.devnull, "true"], capture_output=True).returncode == 0


needs_run = pytest.mark.skipif(not RUNNER.exists() or not _strace_works(), reason="needs the runner binary and a working strace")

PATH = re.compile(r'"(/[^"]*)"|<(/[^>]*)>')
CWD = re.compile(r"AT_FDCWD<[^>]*>")
PSEUDO = ("/proc/", "/sys/", "/dev/")


@needs_run
def test_a_run_touches_no_file_system_of_its_own_between_the_gate_and_the_end(tmp_path, results):
    root = (tmp_path / "root").resolve()
    shape = [str(AST), "--params-file", str(PARAMS), "--param", "samples=200"]
    subprocess.run([str(RUNNER), "datagen", *shape, "--root", str(root)], check=True, capture_output=True)
    trace = tmp_path / "run.strace"
    r = subprocess.run(["strace", "-f", "-y", "-qq", "-e", "trace=%file,write,pwrite64,writev,pwritev,pwritev2,ftruncate,fsync,fdatasync",
                        "-o", str(trace), str(RUNNER), "run", *shape, "--param", "steps=12", "--replicas", "2", "--root", str(root),
                        "--time-scale", "0.01", "--results", str(results.prefix)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = trace.read_text().splitlines()
    # the run's ops are its actors' threads; the main thread's stat of the first file before the
    # gate (hdr_read's st_blksize, runner/REFERENCE.md) is the gate's, not the run's
    main = lines[0].split()[0]
    on_data = [i for i, line in enumerate(lines) if f"{root}/train/" in line and "/.aeiou" not in line and line.split()[0] != main]
    assert len(on_data) > 100, "the run's own ops are in the trace"
    probe = [i for i, line in enumerate(lines) if line.split()[0] == main and "statx(" in line and f"{root}/train/00000/img_000000000.jpg" in line]
    assert probe and probe[0] < on_data[0], "st_blksize is read before the run"
    first, last = on_data[0], on_data[-1]
    own = []
    for line in lines[first:last + 1]:
        for m in PATH.finditer(CWD.sub("AT_FDCWD", line)):
            p = m.group(1) or m.group(2)
            # the run's directory is under /dev/shm (the `results` fixture), which is no pseudo file
            pseudo = p.startswith(PSEUDO) and not p.startswith("/dev/shm/")
            if not (p == str(root) or p.startswith(str(root) + "/") or pseudo):
                own.append(line)
                break
    assert not own, "calls on files of aeiou's own during the run:\n" + "\n".join(own[:20])
    # and the run's directory is made and its text begun before the gate, its report written
    # after the end, from memory
    run = str(results.runs()[-1])
    writes = [i for i, line in enumerate(lines) if run in line]
    report = [i for i, line in enumerate(lines) if run + "/report.json" in line]
    assert writes and min(writes) < first, "the run's directory is made before the gate"
    assert report and min(report) > last, "the report is written after the end"
