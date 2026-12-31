"""`aeiou-launch` (`runner/aeiou-launch`, POSIX sh) with a shim for ssh that prints what it was
asked to run: the hosts from the command line and from `-f FILE`, pdsh-style bracket ranges
(`n[1-4]`, `n[01-10]` zero-padded, `n[1,3-4]-ib`), the rank flags appended to `aeiou run` and
`aeiou datagen` alike (and put after `capture` in `aeiou-trace capture`), the quoting of the remote command, the exit status, and the usage frame;
then Ctrl-C (and SIGTERM) forwarded to every rank over the session's stdin, and each rank's lines
kept whole in a file."""
import os
import pathlib
import re
import shutil
import signal
import stat
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
LAUNCH = ROOT / "runner" / "aeiou-launch"
# the watcher in front of every remote command, as the script has it: a line INT or TERM on the
# session's stdin is that signal for the command
WATCH = "exec sh -c '" + re.search(r"^watch='(.*)'$", LAUNCH.read_text(), re.M).group(1) + "' aeiou-launch"

def shim(tmp_path, body='echo "$@"\n'):
    p = tmp_path / "rsh"
    p.write_text("#!/bin/sh\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return p


def launch(tmp_path, *args, body='echo "$@"\n'):
    env = {**os.environ, "AEIOU_RSH": str(shim(tmp_path, body))}
    r = subprocess.run([str(LAUNCH), *args], capture_output=True, text=True, env=env)
    lines = r.stdout.splitlines()
    if body == 'echo "$@"\n':
        assert all(WATCH in line for line in lines), lines
        lines = [line.replace(WATCH, "") for line in lines]
    return r.returncode, sorted(lines), r.stderr


def test_hosts_ranges_hostfile_and_the_appended_flags(tmp_path):
    hosts = tmp_path / "hosts"
    hosts.write_text("# the file's hosts\nf[01-02] g\n\n")
    code, lines, err = launch(tmp_path, "-p", "9", "n[1-2]", "m[1,3-4]-ib", "-f", str(hosts), "--", "aeiou", "datagen", "x.ast.json", "--root", "/mnt/a b")
    assert code == 0, err
    expect = ["n1", "n2", "m1-ib", "m3-ib", "m4-ib", "f01", "f02", "g"]
    assert lines == sorted(
        f"[{i} {h}] {h}  'aeiou' 'datagen' 'x.ast.json' '--root' '/mnt/a b' --ranks 8 --rank {i} --coordinator n1:9" for i, h in enumerate(expect)
    )


def test_every_bracket_range_of_a_name_is_expanded(tmp_path):
    """RC2: only the first was, and `n[1-2][3-4]` was launched on hosts named `n1[3-4]` and `n2[3-4]`."""
    code, lines, err = launch(tmp_path, "n[1-2][3-4]", "r[09-10]n[1,3]-ib", "--", "aeiou", "run", "x")
    assert code == 0, err
    expect = ["n13", "n14", "n23", "n24", "r09n1-ib", "r09n3-ib", "r10n1-ib", "r10n3-ib"]
    assert lines == sorted(f"[{i} {h}] {h}  'aeiou' 'run' 'x' --ranks 8 --rank {i} --coordinator n13:7311" for i, h in enumerate(expect))


def test_a_host_file_s_ranges_are_never_file_names(tmp_path):
    """`n[1-2]` in a host file is a bracket range even where a file `n1` exists: the launcher reads
    the file's words without pathname expansion (it took the range for a glob and launched on `n1`
    alone, 2026-10-15); `*` is a bad range, not the directory's files. The last line needs no newline."""
    (tmp_path / "n1").write_text("")
    hosts = tmp_path / "hosts"
    hosts.write_text("n[1-2]   # two\nm[3]")
    env = {**os.environ, "AEIOU_RSH": str(shim(tmp_path))}
    r = subprocess.run([str(LAUNCH), "-f", str(hosts), "--", "aeiou", "run", "x"], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    got = sorted(line.replace(WATCH, "") for line in r.stdout.splitlines())
    assert got == [f"[{i}] {h}  'aeiou' 'run' 'x' --ranks 3 --rank {i} --coordinator n1:7311".replace(f"[{i}]", f"[{i} {h}]")
                   for i, h in enumerate(["n1", "n2", "m3"])]
    hosts.write_text("n[*]\n")
    r = subprocess.run([str(LAUNCH), "-f", str(hosts), "--", "aeiou", "run", "x"], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 2 and "bad bracket range '*' in host 'n[*]'" in r.stderr, r.stderr


def test_a_login_in_a_host_s_name_is_ssh_s_alone(tmp_path):
    """RC4 review: `user@host`, as ssh takes it, went into the coordinator's address too, which no resolver knows."""
    code, lines, err = launch(tmp_path, "me@n[1-2]", "you@n3", "--", "aeiou", "run")
    assert code == 0, err
    assert [l.split("]")[0] for l in lines] == ["[0 me@n1", "[1 me@n2", "[2 you@n3"]
    assert all("--coordinator n1:7311" in l for l in lines), lines


def test_a_host_file_with_crlf_line_ends(tmp_path):
    """RC4 review: each name kept its carriage return, and the failure to resolve it looked right on a terminal."""
    f = tmp_path / "hosts"
    f.write_bytes(b"n1 n2\r\nn3\r\n\r\n# a comment\r\nn4\r")
    code, lines, err = launch(tmp_path, "-f", str(f), "--", "aeiou", "run")
    assert code == 0, err
    assert [l.split("]")[0] for l in lines] == ["[0 n1", "[1 n2", "[2 n3", "[3 n4"]


def test_help(tmp_path):
    r = subprocess.run([str(LAUNCH), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stderr == ""
    assert "\nUsage: aeiou-launch [OPTIONS] [HOSTS]... -- aeiou run|datagen|aeiou-datagen|aeiou-trace capture <ARGS>...\n" in r.stdout
    assert re.findall(r"^  (-\S+)", r.stdout, re.M) == ["-p", "-f", "-h,"]
    assert subprocess.run([str(LAUNCH), "-h"], capture_output=True, text=True).stdout == r.stdout


def test_run_and_the_default_port(tmp_path):
    code, lines, err = launch(tmp_path, "a", "b", "--", "aeiou", "run", "x.ast.json", "--replicas", "8")
    assert code == 0, err
    assert lines == [
        "[0 a] a  'aeiou' 'run' 'x.ast.json' '--replicas' '8' --ranks 2 --rank 0 --coordinator a:7311",
        "[1 b] b  'aeiou' 'run' 'x.ast.json' '--replicas' '8' --ranks 2 --rank 1 --coordinator a:7311",
    ]


def test_a_capture_s_flags_go_before_its_command(tmp_path):
    """`aeiou-trace capture ... -- COMMAND` (DESIGN_REVIEW.md §3.96): the three flags go right after
    `capture`, before the traced command's `--`, which would take them as its own; a path to the
    binary is the binary."""
    code, lines, err = launch(tmp_path, "a", "b", "--", "/opt/aeiou/aeiou-trace", "capture", "-o", "/l/c-%h", "--root", "/d", "--", "python", "x.py", "--rank", "9")
    assert code == 0, err
    assert lines == [
        f"[{i} {h}] {h}  '/opt/aeiou/aeiou-trace' 'capture' --ranks 2 --rank {i} --coordinator a:7311 '-o' '/l/c-%h' '--root' '/d' '--' 'python' 'x.py' '--rank' '9'"
        for i, h in enumerate("ab")
    ]


def test_a_failing_rank_fails_the_launch(tmp_path):
    code, lines, err = launch(tmp_path, "a", "b", "--", "aeiou", "run", "x", body='case $1 in b) echo "$1 fails"; exit 4;; esac\necho "$1 ok"\n')
    assert code == 1
    assert lines == ["[0 a] a ok", "[1 b] b fails"]
    assert "aeiou-launch: rank 1 (b) exited with status 4" in err


def test_a_run_that_did_not_pass_keeps_its_status(tmp_path):
    """Status 3, a valid run of a lock that did not pass a constraint (rank 0's verdict,
    contract 0.11), is the launch's when no rank failed otherwise, so a driver tells it from an
    error; beside a failure the failure wins."""
    code, _, err = launch(tmp_path, "a", "b", "--", "aeiou", "run", "x", body='case $1 in a) exit 3;; esac\n')
    assert code == 3 and "aeiou-launch: rank 0 (a): the run did not pass (status 3)" in err
    code, _, err = launch(tmp_path, "a", "b", "--", "aeiou", "run", "x", body='case $1 in a) exit 3;; b) exit 1;; esac\n')
    assert code == 1 and "rank 1 (b) exited with status 1" in err


def test_usage_errors_are_the_frame(tmp_path):
    def frame(*args):
        r = subprocess.run([str(LAUNCH), *args], capture_output=True, text=True)
        assert r.returncode == 2, r.stderr
        assert "\nUsage: aeiou-launch [OPTIONS] [HOSTS]... -- aeiou run|datagen|aeiou-datagen|aeiou-trace capture <ARGS>...\n" in r.stderr
        assert r.stderr.rstrip().endswith("For more information, try 'aeiou-launch --help'.")
        return r.stderr.split("\n\n", 1)[0]

    assert frame() == ("aeiou-launch: the following required arguments were not provided:\n"
                       "  [HOSTS]...  the hosts (on the command line or in -f FILE), one rank each; the first is rank 0 and the coordinator\n"
                       "  <ARGS>...   after --: the `aeiou run`, `aeiou datagen`, `aeiou-datagen`, or `aeiou-trace capture` command line every host runs")
    assert frame("a", "--").startswith("aeiou-launch: the following required arguments were not provided:\n  <ARGS>...")
    assert frame("n[a-b]", "--", "aeiou", "run", "x") == "aeiou-launch: bad bracket range 'a-b' in host 'n[a-b]': want N or LO-HI, digits only"
    assert frame("n[4-1]", "--", "aeiou", "run", "x") == "aeiou-launch: bad bracket range '4-1' in host 'n[4-1]': 4 is above 1"
    assert frame("-f", str(tmp_path / "none"), "--", "aeiou", "run", "x").startswith("aeiou-launch: cannot read the host file")
    assert frame("-p") == "aeiou-launch: a value is required for '-p <PORT>' but none was supplied"
    assert frame("a", "-f") == "aeiou-launch: a value is required for '-f <FILE>' but none was supplied"
    assert frame("n[]", "--", "aeiou", "run", "x") == "aeiou-launch: empty bracket range in host 'n[]'"
    assert frame("n[1,,2]", "--", "aeiou", "run", "x") == "aeiou-launch: bad bracket range '' in host 'n[1,,2]': want N or LO-HI, digits only"
    assert frame("n[1-2][3-x]", "--", "aeiou", "run", "x") == "aeiou-launch: bad bracket range '3-x' in host 'n[1-2][3-x]': want N or LO-HI, digits only"
    for bad in ("n[1-2", "n1-2]", "n[1-2][3"):
        assert frame(bad, "--", "aeiou", "run", "x") == f"aeiou-launch: unbalanced bracket in host '{bad}'"
    for bad in ("abc", "", "0", "65536", "-1", "7311x", "99999999999999999999"):
        assert frame("-p", bad, "n1", "--", "aeiou", "run", "x") == f"aeiou-launch: invalid value '{bad}' for '-p <PORT>': want a port, 1 to 65535"
    assert frame("n[1-2-3]", "--", "aeiou", "run", "x") == "aeiou-launch: bad bracket range '1-2-3' in host 'n[1-2-3]': want N or LO-HI, digits only"
    assert frame("h1", "aeiou", "run", "x", "--root", "/r") == "aeiou-launch: unexpected argument '--root' found: 'aeiou' was taken for a host; the command goes after `--`"
    assert frame("--bogus", "a", "--", "aeiou", "run", "x") == "aeiou-launch: unexpected argument '--bogus' found"


def ssh_shim(tmp_path):
    """`sshd_shim` with the client ssh is beside it: a process in the launcher's group that passes the
    remote command's status back and dies of the signals it was not started ignoring."""
    p = tmp_path / "ssh"
    p.write_text(f"#!{sys.executable}\n"
                 "import subprocess, sys\n"
                 f"sys.exit(subprocess.run([{str(sshd_shim(tmp_path))!r}, *sys.argv[1:]]).returncode)\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return p


def sshd_shim(tmp_path):
    """ssh's stand-in: the remote command in a session of its own, out of the launcher's process
    group, with SIGINT and SIGTERM at their defaults as sshd leaves them, and stdin passed on."""
    p = tmp_path / "rsh"
    p.write_text(f"#!{sys.executable}\n"
                 "import os, signal, sys\n"
                 "os.setsid()\n"
                 "signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
                 "signal.signal(signal.SIGTERM, signal.SIG_DFL)\n"
                 "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
                 "os.execvp('sh', ['sh', '-c', sys.argv[2]])\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return p


@pytest.mark.parametrize("sig,code,sent", [(signal.SIGINT, 130, "INT"), (signal.SIGTERM, 143, "TERM"),
                                           (signal.SIGHUP, 129, "TERM"), (signal.SIGQUIT, 131, "TERM")])
def test_ctrl_c_stops_every_rank(tmp_path, sig, code, sent):
    # Ctrl-C reaches the launcher's process group and nothing else: a command run over ssh
    # without a tty gets no signal, so the launcher forwards it, waits, cleans up, and exits; a
    # terminal that closes (HUP) and ^\\ (QUIT) reach the ranks as TERM (RC5: they went on running)
    rank = tmp_path / "rank"
    rank.write_text("#!/bin/sh\n"
                    "trap 'echo stopped by INT; exit 130' INT\n"
                    "trap 'echo stopped by TERM; exit 143' TERM\n"
                    f": > {tmp_path}/started.$4; i=0\n"
                    "while [ $i -lt 300 ]; do sleep 0.1; i=$((i+1)); done\n"
                    "echo finished\n")
    rank.chmod(rank.stat().st_mode | stat.S_IXUSR)
    tmpdir = tmp_path / "tmpdir"
    tmpdir.mkdir()
    out = tmp_path / "out"
    env = {**os.environ, "AEIOU_RSH": str(ssh_shim(tmp_path)), "TMPDIR": str(tmpdir)}
    with open(out, "w") as f:
        p = subprocess.Popen([str(LAUNCH), "a", "b", "--", str(rank)], stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            deadline = time.time() + 20
            while len(list(tmp_path.glob("started.*"))) < 2:
                assert time.time() < deadline, out.read_text()
                time.sleep(0.05)
            os.killpg(p.pid, sig)
            assert p.wait(timeout=20) == code, out.read_text()
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
    name = signal.Signals(sig).name
    text = out.read_text()
    assert f"aeiou-launch: {name}: stopping every rank" in text
    for r, h in ((0, "a"), (1, "b")):
        assert f"[{r} {h}] stopped by {sent}" in text, text
        assert f"aeiou-launch: rank {r} ({h}) exited with status {130 if sent == 'INT' else 143}" in text
    assert "finished" not in text
    assert list(tmpdir.iterdir()) == []


@pytest.mark.parametrize("sig,code", [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
def test_ctrl_c_with_a_rank_already_gone_says_nothing_of_it(tmp_path, sig, code):
    """The holder of a rank whose ssh has ended (its host unreachable) writes the signal to a FIFO
    nobody reads: the shell's own word on that is not the user's (RC3: `echo: I/O error`)."""
    rsh = tmp_path / "rsh"
    rsh.write_text("#!/bin/sh\n"
                   f"[ $1 = b ] && {{ : > {tmp_path}/gone; echo no route to b; exit 255; }}\n"
                   "trap 'exit 130' INT\n"
                   f": > {tmp_path}/started\n"
                   "read -r s; echo told $s\n")
    rsh.chmod(rsh.stat().st_mode | stat.S_IXUSR)
    p = subprocess.Popen([str(LAUNCH), "a", "b", "--", "x"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, "AEIOU_RSH": str(rsh)}, start_new_session=True)
    try:
        deadline = time.time() + 20
        while not ((tmp_path / "started").exists() and (tmp_path / "gone").exists()):
            assert time.time() < deadline
            time.sleep(0.05)
        time.sleep(0.5)                                       # b's end of its FIFO is closed
        os.killpg(p.pid, sig)
        out = p.communicate(timeout=20)[0]
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
    assert p.returncode == code and f"[0 a] told {signal.Signals(sig).name[3:]}" in out, out
    assert "aeiou-launch: rank 1 (b) exited with status 255" in out and "echo" not in out, out


def test_ctrl_c_before_every_rank_started(tmp_path):
    """Ctrl-C while rank 0 has its second to come up: rank 0 is stopped, the later ranks are never
    started and are reported so, and the exit status is still Ctrl-C's."""
    rank = tmp_path / "rank"
    rank.write_text("#!/bin/sh\n"
                    "trap 'echo stopped by INT; exit 130' INT\n"
                    f": > {tmp_path}/started.$4; i=0\n"
                    "while [ $i -lt 300 ]; do sleep 0.1; i=$((i+1)); done\n")
    rank.chmod(rank.stat().st_mode | stat.S_IXUSR)
    out = tmp_path / "out"
    env = {**os.environ, "AEIOU_RSH": str(sshd_shim(tmp_path))}
    with open(out, "w") as f:
        p = subprocess.Popen([str(LAUNCH), "a", "b", "c", "--", str(rank)], stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            deadline = time.time() + 20
            while not (tmp_path / "started.0").exists():
                assert time.time() < deadline, out.read_text()
                time.sleep(0.01)
            os.killpg(p.pid, signal.SIGINT)                   # within the second rank 0 is given
            assert p.wait(timeout=20) == 130, out.read_text()
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
    text = out.read_text()
    assert [p.name for p in tmp_path.glob("started.*")] == ["started.0"], text
    assert "[0 a] stopped by INT" in text and "aeiou-launch: rank 0 (a) exited with status 130" in text
    assert "aeiou-launch: rank 1 (b) was not started" in text and "aeiou-launch: rank 2 (c) was not started" in text


def test_lines_stay_whole_in_a_file(tmp_path):
    # two ranks writing at once, the launcher's output a file: every line whole, with its own prefix
    body = "line of the rank that wrote it, long enough to fill a filter's block in a few dozen lines"
    script = f'i=0; while [ $i -lt 2000 ]; do [ $((i % 50)) = 0 ] && sleep 0.05; echo "$i {body}"; i=$((i+1)); done'
    out = tmp_path / "out"
    env = {**os.environ, "AEIOU_RSH": str(shim(tmp_path, 'sh -c "$2"\n'))}
    with open(out, "w") as f:
        r = subprocess.run([str(LAUNCH), "a", "b", "--", "sh", "-c", script], stdout=f, env=env)
    assert r.returncode == 0
    lines = out.read_text().splitlines()
    bad = [line for line in lines if not re.fullmatch(rf"\[(0 a|1 b)\] \d+ {body}", line)]
    assert bad == [] and len(lines) == 4000, (len(lines), bad[:4])


def test_nothing_the_launcher_leaves_behind_holds_its_output(tmp_path):
    """A rank's holder waits on a `sleep 60`; one started as the holder was told to end outlives it, and
    held the launcher's stderr: a `2>&1 | tee` or a captured run waited up to a minute more (RC5)."""
    rsh = shim(tmp_path, f": > {tmp_path}/started\nread -r s\n")
    p = subprocess.Popen([str(LAUNCH), "a", "--", "x"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env={**os.environ, "AEIOU_RSH": str(rsh)}, start_new_session=True)
    try:
        said = os.fstat(p.stdout.fileno()).st_ino
        deadline, sleeps = time.time() + 20, []
        while not sleeps:
            assert time.time() < deadline
            time.sleep(0.05)
            for d in pathlib.Path("/proc").glob("[0-9]*"):
                try:
                    if os.getsid(int(d.name)) == p.pid and (d / "cmdline").read_bytes() == b"sleep\x0060\0":
                        sleeps.append([os.stat(f).st_ino for f in (d / "fd").iterdir()])
                except OSError:
                    continue                                   # it ended as it was looked at
        assert all(said not in fds for fds in sleeps), sleeps
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        p.communicate(timeout=20)


SUDO = f"""#!{sys.executable}
# `sudo -n COMMAND` as sudo relays signals: none that a process of its own (the command's) group sent
import os, signal, subprocess, sys
if sys.argv[2] == "kill":
    os.execv("/bin/kill", sys.argv[2:])
signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGINT, signal.SIGTERM, signal.SIGCHLD])
child = subprocess.Popen(sys.argv[2:], preexec_fn=lambda: signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGINT, signal.SIGTERM, signal.SIGCHLD]))
while child.poll() is None:
    s = signal.sigwaitinfo([signal.SIGINT, signal.SIGTERM, signal.SIGCHLD])
    if s.si_signo == signal.SIGCHLD:
        continue
    try:
        own = os.getpgid(s.si_pid) == os.getpgrp()
    except ProcessLookupError:
        own = False
    if not own:
        child.send_signal(s.si_signo)
sys.exit(child.returncode)
"""


def a_host(tmp_path, sh="/bin/sh", without=(), user_may_not_kill=False):
    """A remote host's PATH: `sh`, the sudo above, and what the watcher and the tests' commands call."""
    d = tmp_path / "bin"
    d.mkdir()
    for t in ("setsid", "sleep", "kill"):
        if t not in without:
            (d / t).symlink_to(shutil.which(t))
    files = {"sudo": SUDO}
    if user_may_not_kill:                                     # a process of root's, as sudo is
        files["sh"] = f'#!/bin/sh\nshift; s=$1; shift; exec {sh} -c "kill() {{ return 1; }}; $s" "$@"\n'
    else:
        (d / "sh").symlink_to(sh)
    for name, text in files.items():
        (d / name).write_text(text)
        (d / name).chmod(0o755)
    return str(d)


def marked(mark):
    """The processes whose environment has `mark`, and what each is."""
    found = {}
    for d in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            if mark.encode() in (d / "environ").read_bytes() and (d / "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z":
                found[int(d.name)] = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except OSError:
            continue
    return found


def until(what, seconds=20):
    deadline = time.time() + seconds
    while not what():
        assert time.time() < deadline
        time.sleep(0.02)


RANK = "trap 'echo by INT; exit 130' INT; trap 'echo by TERM; exit 143' TERM; echo up; i=0; while [ $i -lt 300 ]; do sleep 0.1; i=$((i+1)); done"
BASH = shutil.which("bash")


@pytest.mark.parametrize("host,sudo", [
    ({}, False), ({}, True), ({"user_may_not_kill": True}, True),
    ({"without": ["setsid"]}, False), ({"without": ["setsid"], "sh": BASH}, False), ({"without": ["setsid"], "sh": BASH}, True),
], ids=["plain", "sudo", "sudo-is-root-s", "no-setsid", "no-setsid-bash", "no-setsid-bash-sudo"])
@pytest.mark.parametrize("end", ["INT", "TERM", "itself", "fails", "ssh gone"])
def test_the_remote_command_is_signalled_and_leaves_nothing(tmp_path, host, sudo, end):
    """RC6: a command under `sudo -n` never got the signal, sudo passing on none that its own process
    group sent, where the watcher was; nor may a user signal a sudo, which is root's. And whatever
    ends a session, the watcher goes with it."""
    script = {"itself": "echo up; exit 0", "fails": "echo up; exit 7"}.get(end, RANK)
    code, lines, err = launch(tmp_path, "a", "--", *(["sudo", "-n"] if sudo else []), "sh", "-c", script, body='printf "%s\\n" "$2"\n')
    remote = lines[0].split("] ", 1)[1]
    mark = f"AEIOU_TEST={tmp_path}"
    p = subprocess.Popen(["/bin/sh", "-c", remote], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True,
                         env={"PATH": a_host(tmp_path, **host), "AEIOU_TEST": str(tmp_path)})
    try:
        assert p.stdout.readline() == "up\n"
        if end in ("INT", "TERM"):
            p.stdin.write(end + "\n")
            p.stdin.flush()
            assert p.stdout.readline() == f"by {end}\n"
            assert p.wait(timeout=20) == {"INT": 130, "TERM": 143}[end]
        elif end == "ssh gone":
            watcher = lambda: [c for c in marked(mark).values() if "while read" in c]
            assert watcher()
            p.stdin.close()
            until(lambda: not watcher())
            assert p.poll() is None                                              # no signal: the command goes on
            for pid in marked(mark):
                os.kill(pid, signal.SIGKILL)
        else:
            assert p.wait(timeout=20) == {"itself": 0, "fails": 7}[end]
        if not p.stdin.closed:
            p.stdin.close()                                                      # as sshd does then
        until(lambda: not marked(mark))
    finally:
        for pid in marked(mark):
            os.kill(pid, signal.SIGKILL)


def test_ctrl_c_stops_ranks_under_sudo(tmp_path):
    """The same through the launcher, the way QUICKSTART starts a run that drops the caches."""
    path = a_host(tmp_path)
    env = {**os.environ, "AEIOU_RSH": str(ssh_shim(tmp_path)), "PATH": f"{path}:{os.environ['PATH']}"}
    out = tmp_path / "out"
    with open(out, "w") as f:
        p = subprocess.Popen([str(LAUNCH), "a", "b", "--", "sudo", "-n", "sh", "-c", RANK], stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            until(lambda: out.read_text().count("] up") == 2)
            p.send_signal(signal.SIGINT)
            assert p.wait(timeout=15) == 130, out.read_text()
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
    assert all(f"[{r} {h}] by INT" in out.read_text() for r, h in ((0, "a"), (1, "b"))), out.read_text()


@pytest.mark.parametrize("sig,code", [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
def test_a_rank_that_never_ends_is_named_and_a_third_signal_ends_the_launch(tmp_path, sig, code):
    """RC6: a host that hung, or was gone, held the launcher until its ssh gave up, no signal ended it, and
    nothing said which rank was out."""
    rsh = shim(tmp_path, "case $1 in b) echo up; exec sleep 1000;; esac\necho done\n")
    tmpdir = tmp_path / "tmpdir"
    tmpdir.mkdir()
    mark = f"AEIOU_TEST={tmp_path}"
    out = tmp_path / "out"
    with open(out, "w") as f:
        p = subprocess.Popen([str(LAUNCH), "a", "b", "c", "--", "x"], stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                             env={**os.environ, "AEIOU_RSH": str(rsh), "TMPDIR": str(tmpdir), "AEIOU_TEST": str(tmp_path)})
    try:
        until(lambda: "aeiou-launch: rank 0 (a) has ended; still waiting for rank 1 (b)\n" in out.read_text(), 30)
        os.killpg(p.pid, sig)
        until(lambda: "stopping every rank" in out.read_text())
        time.sleep(1)
        assert p.poll() is None, out.read_text()
        os.killpg(p.pid, sig)
        until(lambda: "still waiting for rank 1 (b); the next signal ends" in out.read_text())
        assert p.poll() is None, out.read_text()
        os.killpg(p.pid, sig)
        assert p.wait(timeout=10) == code, out.read_text()
        assert "ended without rank 1 (b): look there" in out.read_text()
        assert list(tmpdir.iterdir()) == []
        until(lambda: not marked(mark), 5)
    finally:
        for pid in marked(mark):
            os.kill(pid, signal.SIGKILL)
    assert not [l for l in out.read_text().splitlines() if not re.match(r"aeiou-launch: |\[\d [abc]\] ", l)], out.read_text()


def test_nothing_is_left_here_after_a_launch(tmp_path):
    """The holders and the timer end with it, and a launch whose ranks end together says nothing of waiting."""
    env = {**os.environ, "AEIOU_RSH": str(shim(tmp_path)), "AEIOU_TEST": str(tmp_path)}
    r = subprocess.run([str(LAUNCH), "a", "b", "--", "x"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and r.stderr == ""
    until(lambda: not marked(f"AEIOU_TEST={tmp_path}"), 5)
