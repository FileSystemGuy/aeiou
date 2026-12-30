"""`dev.sh` (the checkout's developer script, POSIX sh; DESIGN_REVIEW.md §3.83) without building
anything: its help, the usage frame for a missing or wrong command, job, or tool (exit 2), the
refusal to start without uv or cargo, naming how to install each (exit 1, before anything runs),
and a pinned download refused when its SHA-256 is not the pin's, with nothing left in the cache.
The jobs themselves are what CI runs, through `./dev.sh check JOB`."""
import os
import pathlib
import shutil
import stat
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
DEV = ROOT / "dev.sh"
USAGE = "Usage: dev.sh <COMMAND> [ARGS]..."
POINTER = "For more information, try 'dev.sh --help'."
# what the script needs of the system, and nothing of uv's or cargo's (a distribution may put
# rustup's cargo in /usr/bin, so the PATH is these alone)
UTILITIES = ["sh", "dirname", "sed", "cat", "grep", "cut", "uname", "mkdir", "rm", "mv", "chmod", "tar", "gzip",
             "sha256sum", "head", "find", "sort", "mktemp", "diff", "ln", "ls"]


def system(tmp_path):
    d = tmp_path / "system-bin"
    if not d.exists():
        d.mkdir()
        for u in UTILITIES:
            (d / u).symlink_to(shutil.which(u, path="/usr/bin:/bin"))
    return str(d)


def dev(*args, path=None, cache=None, cwd=None, tmp_path=None):
    env = {"PATH": path or system(tmp_path), "HOME": os.environ.get("HOME", "/tmp")}
    if cache is not None:
        env["AEIOU_DEV_CACHE"] = str(cache)
    return subprocess.run([str(DEV), *args], capture_output=True, text=True, env=env, cwd=cwd or ROOT)


def frame(message):
    return f"dev.sh: {message}\n\n{USAGE}\n\n{POINTER}\n"


def fake(tmp_path, name, body):
    d = tmp_path / "fake-bin"
    d.mkdir(exist_ok=True)
    p = d / name
    p.write_text("#!/bin/sh\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return d


def test_help_names_every_command_and_job(tmp_path):
    r = dev("--help", tmp_path=tmp_path)
    assert r.returncode == 0, r.stderr
    for word in ["setup", "check", "cov", "fetch", "abstracts", "runner", "object", "integration", "all",
                 "minio", "nextest", "llvm-cov", "bpf-linker", "zstd", "AEIOU_DEV_CACHE", USAGE]:
        assert word in r.stdout, word
    assert dev("-h", tmp_path=tmp_path).stdout == r.stdout


def test_no_command_is_the_suite_s_usage_frame(tmp_path):
    r = dev(tmp_path=tmp_path)
    assert (r.returncode, r.stdout) == (2, "")
    assert r.stderr == frame("the following required arguments were not provided:\n"
                             "  <COMMAND>  one of setup, check, cov, fetch")


def test_a_wrong_command_job_or_tool_is_a_usage_error(tmp_path):
    r = dev("bogus", tmp_path=tmp_path)
    assert (r.returncode, r.stderr) == (2, frame("unrecognized subcommand 'bogus'"))
    r = dev("check", "runner", "bogus", tmp_path=tmp_path)
    assert (r.returncode, r.stderr) == (2, frame("invalid value 'bogus' for '[JOB]...'\n"
                                                 "  [possible values: abstracts, runner, object, integration, all]"))
    r = dev("fetch", tmp_path=tmp_path)
    assert (r.returncode, r.stderr) == (2, frame("the following required arguments were not provided:\n"
                                                 "  <TOOL>  one of minio, nextest, llvm-cov, bpf-linker"))
    r = dev("fetch", "pandoc", tmp_path=tmp_path)
    assert (r.returncode, r.stderr) == (2, frame("invalid value 'pandoc' for '<TOOL>'\n"
                                                 "  [possible values: minio, nextest, llvm-cov, bpf-linker]"))
    r = dev("setup", "extra", tmp_path=tmp_path)
    assert (r.returncode, r.stderr) == (2, frame("unexpected argument 'extra' found"))
    r = dev("--foo", tmp_path=tmp_path)
    assert (r.returncode, r.stderr) == (2, frame("unexpected argument '--foo' found"))


def test_without_uv_or_cargo_nothing_runs_and_both_installers_are_named(tmp_path):
    # each job needs what its steps run: abstracts no Rust, runner no Python (CI sets up no uv there)
    for args, rust, python in ((["setup"], 1, 1), (["check"], 1, 1), (["check", "abstracts"], 0, 1),
                               (["check", "runner"], 1, 0), (["check", "object"], 1, 1),
                               (["check", "integration"], 1, 1), (["check", "abstracts", "runner"], 1, 1), (["cov"], 1, 1)):
        r = dev(*args, cache=tmp_path / "cache", tmp_path=tmp_path)
        assert r.returncode == 1, (args, r.stderr)
        assert r.stdout == ""
        assert ("https://rustup.rs" in r.stderr) == bool(rust), args
        assert ("https://docs.astral.sh/uv/getting-started/installation/" in r.stderr) == bool(python), args
        # wherever the runner is built, zstd unpacks the pinned bpf-linker (the capture's BPF object)
        assert ("zstd    your distribution's package (it unpacks the pinned bpf-linker)" in r.stderr) == bool(rust), args
    assert not (tmp_path / "cache").exists()


def test_a_download_whose_hash_is_not_the_pin_s_is_refused_and_not_kept(tmp_path):
    bad = fake(tmp_path, "curl", 'while [ $# -gt 1 ]; do [ "$1" = -o ] && out=$2; shift; done; echo not-minio > "$out"\n')
    cache = tmp_path / "cache"
    r = dev("fetch", "minio", path=f"{bad}:{system(tmp_path)}", cache=cache)
    assert r.returncode == 1 and r.stdout == ""
    assert "dev.sh: minio: the download's SHA-256 is not the pin's" in r.stderr
    assert not any(cache.rglob("*minio*")), list(cache.rglob("*"))
    # a corrupt file already in the cache is not trusted: it is fetched again, and refused again
    arch = os.uname().machine
    (cache / arch).mkdir(parents=True, exist_ok=True)
    (cache / arch / "minio").write_text("stale")
    r = dev("fetch", "minio", path=f"{bad}:{system(tmp_path)}", cache=cache)
    assert r.returncode == 1 and "SHA-256 is not the pin's" in r.stderr
    assert not (cache / arch / "minio").exists()


def test_a_failed_download_is_reported_as_one(tmp_path):
    down = fake(tmp_path, "curl", "echo 'curl: (6) Could not resolve host' >&2; exit 6\n")
    r = dev("fetch", "nextest", path=f"{down}:{system(tmp_path)}", cache=tmp_path / "cache")
    assert r.returncode == 1
    assert "dev.sh: nextest: the download failed" in r.stderr and "Could not resolve host" in r.stderr
    assert not any((tmp_path / "cache").rglob("*nextest*"))


def test_each_architecture_fetches_its_own_download_into_its_own_cache(tmp_path):
    # a cache on a home directory both kinds of host mount: one host's file never stands for the other's
    log = tmp_path / "urls"
    curl = f'while [ $# -gt 1 ]; do [ "$1" = -o ] && out=$2; shift; done; echo "$1" >> {log}; echo x > "$out"\n'
    fake(tmp_path, "curl", curl)
    cache = tmp_path / "cache"
    for arch, file in (("aarch64", "minio.linux-arm64."), ("x86_64", "minio.linux-amd64.")):
        d = fake(tmp_path, "uname", f"echo {arch}\n")
        (cache / arch).mkdir(parents=True, exist_ok=True)
        (cache / arch / "minio").write_text("stale")
        r = dev("fetch", "minio", path=f"{d}:{system(tmp_path)}", cache=cache)
        assert r.returncode == 1 and "SHA-256 is not the pin's" in r.stderr, r.stderr
        assert file in log.read_text().splitlines()[-1], log.read_text()
        assert not (cache / arch / "minio").exists()


def test_an_architecture_with_no_pinned_download_is_refused(tmp_path):
    d = fake(tmp_path, "uname", "echo riscv64\n")
    r = dev("fetch", "minio", path=f"{d}:{system(tmp_path)}", cache=tmp_path / "cache")
    assert (r.returncode, r.stdout) == (1, "")
    assert r.stderr == "dev.sh: minio: no download is pinned for riscv64, only x86_64 and aarch64\n"
    assert not (tmp_path / "cache").exists()


def test_a_download_that_does_not_unpack_stops_the_job(tmp_path):
    """Inside `x=$(fetch TOOL) || exit 1` the shell's `set -e` is off, so each step of `fetch` says its own
    failure: a job that went on would take whatever tool of that name PATH holds, not the pin."""
    fake(tmp_path, "curl", 'while [ $# -gt 1 ]; do [ "$1" = -o ] && out=$2; shift; done; echo not-a-tarball > "$out"\n')
    fake(tmp_path, "sha256sum", "exit 0\n")
    for tool in ("rustup", "zstd", "bpf-linker"):
        fake(tmp_path, tool, "exit 0\n")
    ran = tmp_path / "ran"
    d = fake(tmp_path, "cargo", f"echo cargo >> {ran}\n")
    r = dev("check", "runner", path=f"{d}:{system(tmp_path)}", cache=tmp_path / "cache")
    assert r.returncode == 1, r.stderr
    assert "dev.sh: bpf-linker: the download does not unpack" in r.stderr, r.stderr
    assert not ran.exists()


def test_the_abstracts_job_fails_when_it_finds_no_parameter_file(tmp_path):
    """The loop over the parameter files passes over none of them; a `find` that fails or finds nothing is not
    a check that passed."""
    root = tmp_path / "checkout"
    (root / "builder" / ".venv" / "bin").mkdir(parents=True)
    (root / "workloads").mkdir()
    shutil.copy(DEV, root / "dev.sh")
    for tool in ("python", "pytest", "aeiou-build", "aeiou-params"):
        shutil.copy(fake(tmp_path, "ok", "exit 0\n") / "ok", root / "builder" / ".venv" / "bin" / tool)
    d = fake(tmp_path, "uv", "exit 0\n")

    def check():
        return subprocess.run([str(root / "dev.sh"), "check", "abstracts"], capture_output=True, text=True,
                              env={"PATH": f"{d}:{system(tmp_path)}", "HOME": str(tmp_path)})
    r = check()
    assert r.returncode == 1 and "dev.sh: no parameter file under workloads/" in r.stderr, (r.returncode, r.stderr)
    (root / "workloads" / "a.params.json").write_text("{}")
    r = check()
    assert r.returncode == 0, r.stderr


def test_the_abstracts_job_tests_no_build_the_checkout_already_has(tmp_path):
    """The job builds no runner, so what needs one is left out: an old build under `runner/target` was found by the
    tests and tested in its place."""
    root = tmp_path / "checkout"
    (root / "builder" / ".venv" / "bin").mkdir(parents=True)
    old = root / "runner" / "target" / "release" / "aeiou"
    old.parent.mkdir(parents=True)
    old.write_text("")
    (root / "workloads").mkdir()
    (root / "workloads" / "a.params.json").write_text("{}")
    shutil.copy(DEV, root / "dev.sh")
    for tool in ("python", "aeiou-build", "aeiou-params"):
        shutil.copy(fake(tmp_path, "ok", "exit 0\n") / "ok", root / "builder" / ".venv" / "bin" / tool)
    seen = tmp_path / "seen"
    shutil.copy(fake(tmp_path, "pytest", f'echo "$AEIOU_RUNNER" > {seen}\n') / "pytest", root / "builder" / ".venv" / "bin" / "pytest")
    r = subprocess.run([str(root / "dev.sh"), "check", "abstracts"], capture_output=True, text=True,
                       env={"PATH": f"{fake(tmp_path, 'uv', 'exit 0' + chr(10))}:{system(tmp_path)}", "HOME": str(tmp_path)})
    assert r.returncode == 0, r.stderr
    named = seen.read_text().strip()
    assert named and not pathlib.Path(named).exists(), named


def test_cov_adds_what_was_measured_late_and_says_when_it_cannot(tmp_path):
    """pytest-cov combines what its processes measured; a process that outlives it leaves a file more, which
    is added to the session's (without `--append` it replaced them), and a failure to add it is one."""
    text = DEV.read_text(encoding="utf-8")
    line = next(ln.strip() for ln in text.splitlines() if "/coverage\" combine" in ln)
    calls = tmp_path / "calls"
    d = fake(tmp_path, "coverage", f'echo "$*" >> {calls}; exit 3\n')
    out = tmp_path / "out"
    out.mkdir()

    def run():
        return subprocess.run(["sh", "-euc", line + "\necho went-on"], capture_output=True, text=True,
                              env={"PATH": system(tmp_path), "PY": str(d), "out": str(out)})
    assert run().stdout == "went-on\n" and not calls.exists()       # nothing left over: nothing to add
    (out / ".coverage.host.1.x").write_text("")
    r = run()
    assert r.returncode == 3 and "went-on" not in r.stdout
    assert "--append" in calls.read_text()
