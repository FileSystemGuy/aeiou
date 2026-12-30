"""The release workflow's smoke test fails when a tool it runs fails. No workflow can be run here,
so the step's own shell is taken out of `release.yml` and run as GitHub runs it (`bash -e`, or, where
the workflow says `shell: bash`, `bash --noprofile --norc -eo pipefail`) over a tarball of stand-ins, each of
which can be told to fail. Until 2026-12-29 a tool's failure at the head of a pipeline was lost, and the
check that the object engine is in the binary, a `!` command, could not fail at all."""
import os
import pathlib
import re
import subprocess
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
RELEASE = ROOT / ".github" / "workflows" / "release.yml"
REFUSAL = "built without the object engine"


def shell(text):
    said = re.search(r"^defaults:\n  run:\n(?:    #.*\n)*    shell: (\S+)$", text, re.M)
    return ["bash", "--noprofile", "--norc", "-eo", "pipefail"] if said and said[1] == "bash" else ["bash", "-e"]


def steps(text):
    """{name: script} of every `run: |` block of a workflow."""
    out = {}
    for m in re.finditer(r"^( +)- name: (.+)\n((?:\1  .*\n|\n)+)", text, re.M):
        block = re.search(r"^ +run: \|\n((?: {10}.*\n|\n)+)", m[3], re.M)
        if block:
            out[m[2]] = textwrap.dedent(block[1])
    return out


# name in the tarball or on PATH -> the words of an invocation (a shell pattern over "$*") and what it prints
TOOLS = {
    "bin/aeiou": [("--version", "aeiou 0"), ("datagen*", "dataset train: 2 header(s) from bin/aeiou-header"),
                  ("check*", "ok"), ("dry-run*", "fingerprint 0")],
    "bin/aeiou-trace": [("--version", "aeiou-trace 0"),
                        ("capture*", "aeiou-trace capture:   requests              ok      /x/lib/libaeiou_capture.so preloaded")],
    "bin/aeiou-header": [("--version", "aeiou-header 0")],
    "path/file": [("*", "a: x86-64\nb: x86-64\nc: x86-64\nd: x86-64")],
    "path/man": [("*", "NAME")],
    "path/uv": [("venv*", "made"), ("pip*requirements*", "ok"), ("pip*--no-deps*", "ok")],
    "venv/aeiou-build": [("--help", "help"), ("--hermetic*", "wrote")],
    "venv/aeiou-params": [("defaults*", "{}"), ("check*", "ok")],
    "venv/aeiou-catalog": [("describe*", "prose")],
    "venv/python": [("*contest.py --help", "help")],
}
CALLS = [(tool, words) for tool, says in TOOLS.items() for words, _ in says]


def smoke(tmp_path, fail=None, lines=1, tail=""):
    """The smoke step over stand-ins: `fail` one (tool, words) to exit 1 after printing what it always
    prints, `lines` how many times each prints it, `tail` what `bin/aeiou` carries at its end."""
    checkout, d = tmp_path / "checkout", tmp_path / "checkout" / "aeiou-0-x86_64-linux"
    for sub in ("bin", "wheel", "workloads/benchmarks/io500/suite", "share/man/man1"):
        (d / sub).mkdir(parents=True)
    (d / "wheel" / "python-version").write_text("3\n")
    (d / "workloads/benchmarks/io500/suite/suite.ast.json").write_text("{}\n")
    path, venv = tmp_path / "path", tmp_path / "venv"
    path.mkdir()
    venv.mkdir()
    where = {"bin": d / "bin", "path": path, "venv": venv}
    for tool, says in TOOLS.items():
        body = "#!/bin/bash\ncase \"$*\" in\n"
        for words, text in says:
            pattern = "*".join(f'"{w}"' if w else "" for w in words.split("*"))
            body += f"{pattern})\n"
            if tool == "path/uv" and words == "venv*":
                body += f"mkdir -p .venv && ln -s {venv} .venv/bin\n"
            said = "\n".join([text] * (1 if tool == "path/file" else lines))     # `file`'s lines are counted
            body += f"cat <<'X' || exit 9\n{said}\nX\n"
            body += f"exit {int((tool, words) == fail)};;\n"
        if tool.startswith("venv/"):     # what the wheel lacks it would find in a checkout it is run under
            body = body.replace("\n", f"\ncase \"$PWD/\" in {checkout}/*) echo \"$0: run under the checkout\" >&2; exit 7;; esac\n", 1)
        body += "esac\necho \"no stand-in for $0 $*\" >&2\nexit 8\n" + (tail if tool == "bin/aeiou" else "")
        p = where[tool.split("/")[0]] / tool.split("/")[1]
        p.write_text(body)
        p.chmod(0o755)
    subprocess.run(["tar", "czf", d.name + ".tar.gz", d.name], cwd=checkout, check=True)
    text = RELEASE.read_text(encoding="utf-8")
    script = tmp_path / "step.sh"
    script.write_text(steps(text)["Smoke-test the tarball"].replace("${{ matrix.arch }}", "x86_64"))
    (tmp_path / "tmp").mkdir()
    env = dict(os.environ, DIST=d.name, PATH=f"{path}:/usr/bin:/bin", TMPDIR=str(tmp_path / "tmp"))
    return subprocess.run([*shell(text), str(script)], cwd=checkout, env=env, capture_output=True, text=True, timeout=60)


def test_the_smoke_test_passes_over_tools_that_work(tmp_path):
    r = smoke(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("call", CALLS, ids=lambda c: f"{c[0]} {c[1]}")
def test_the_smoke_test_fails_when_a_tool_does(tmp_path, call):
    r = smoke(tmp_path, fail=call)
    if call == ("bin/aeiou-trace", "capture*"):
        # its status is every check's of the image (strace, the clock); the step judges the library's alone
        assert r.returncode == 0 and "exit 1" in r.stdout + r.stderr, r.stdout + r.stderr
    else:
        assert r.returncode != 0, r.stdout + r.stderr


def test_the_smoke_test_fails_on_a_binary_without_the_object_engine(tmp_path):
    r = smoke(tmp_path, tail=f"# {REFUSAL}\n")
    assert r.returncode != 0, r.stdout + r.stderr


def test_a_long_output_is_not_a_failure(tmp_path):
    """Under pipefail a reader that stops early (`head`, `grep -q`) fails the tool writing to it."""
    r = smoke(tmp_path, lines=20000)
    assert r.returncode == 0, r.stdout[-500:] + r.stderr[-500:]


def test_no_workflow_loses_a_failure_in_its_shell():
    for p in sorted(RELEASE.parent.glob("*.yml")):
        text = p.read_text(encoding="utf-8")
        for name, script in steps(text).items():
            lines = [ln.strip() for ln in script.splitlines() if not ln.strip().startswith("#")]
            # `set -e` never ends a script for a command `!` inverts, nor for one before the last of an `&&` list
            assert not [ln for ln in lines if ln.startswith("! ")], (p.name, name)
            if any(re.search(r"[^|]\|[^|]", ln) for ln in lines):
                assert "pipefail" in shell(text), (p.name, name)


def test_quickstart_s_table_names_all_the_tarball_holds():
    """Every directory and binary the assemble step makes has its row in QUICKSTART.md's table."""
    script = steps(RELEASE.read_text(encoding="utf-8"))["Assemble the tarball"]
    table = (ROOT / "QUICKSTART.md").read_text(encoding="utf-8").split("## What is in the tarball", 1)[1].split("\n## ", 1)[0]
    dirs = set(re.findall(r'"\$d/([a-z]+)', script))
    assert {"bin", "lib", "share", "man", "wheel"} <= dirs, dirs
    held = dirs | {pathlib.PurePath(f).name for f in re.findall(r"runner/target/release/(\S+)", script)}
    assert not [h for h in sorted(held) if not re.search(rf"`(?:[a-z]+/)?{re.escape(h)}[/`]", table)], (held, table)


def shipped():
    """The files under `workloads/` the assemble step puts in the tarball: its own `git ls-files | grep`."""
    line = next(ln for ln in steps(RELEASE.read_text(encoding="utf-8"))["Assemble the tarball"].splitlines() if ln.startswith("git ls-files workloads"))
    r = subprocess.run(["bash", "-c", line.split(" | tar ")[0]], cwd=ROOT, capture_output=True, text=True, check=True)
    return set(r.stdout.split())


def test_a_shipped_page_s_links_are_shipped():
    files = shipped()
    held = files | {str(d) for f in files for d in pathlib.PurePath(f).parents}
    assert "workloads/kvcache/lmcache-local-disk/README.md" in files
    lost = []
    for page in sorted(f for f in files if f.endswith(".md")):
        for link in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", (ROOT / page).read_text(encoding="utf-8")):
            if "://" not in link and os.path.normpath(os.path.join(os.path.dirname(page), link)) not in held:
                lost.append((page, link))
    assert not lost


def test_a_shipped_kit_s_files_are_shipped():
    """What a kit's shipped script names beside itself (score_digest.py's answer key) is shipped with it."""
    files = shipped()
    kits = sorted(f for f in files if "/kit/" in f and f.endswith((".py", ".sh")))
    assert "workloads/benchmarks/io500/kit/score_digest.py" in kits
    lost = []
    for script in kits:
        text = (ROOT / script).read_text(encoding="utf-8")
        beside = subprocess.run(["git", "ls-files", os.path.dirname(script)], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        lost += [(script, f) for f in beside if os.path.dirname(f) == os.path.dirname(script) and f not in files and re.search(rf"(?<![\w.]){re.escape(os.path.basename(f))}(?!\w)", text)]
    assert not lost


def test_every_cargo_build_keeps_the_lock():
    """`--locked`: a Cargo.lock that does not fit its manifest is refused, not rewritten, in the release as in dev.sh."""
    seen = 0
    for p in [*sorted(RELEASE.parent.glob("*.yml")), ROOT / "dev.sh"]:
        code = "\n".join(ln.split(" #")[0] for ln in p.read_text(encoding="utf-8").splitlines() if not ln.strip().startswith("#"))
        for cmd in re.findall(r"\bcargo (?:build|test|run)\b[^\n&|;)]*", code):
            seen += 1
            assert "--locked" in cmd, (p.name, cmd)
    assert seen >= 5, seen
