"""`runner/aeiou/tests/aeiou_grant_ebpf.py`, the grant a developer installs so that the eBPF tests
need no password: it gives two capabilities to one staged copy of aeiou-trace and refuses
everything else. Run here unprivileged, its euid check faked and `setcap` a stand-in that says
which file it was handed: here `os.setxattr`, recorded."""
import importlib.util
import os
import pathlib
import secrets
import shutil
import struct

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
GRANT = ROOT / "runner" / "aeiou" / "tests" / "aeiou_grant_ebpf.py"


@pytest.fixture
def grant(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("aeiou_grant_ebpf", GRANT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    said = []
    monkeypatch.setattr(m.os, "setxattr", lambda fd, name, value: said.append((os.readlink(f"/proc/self/fd/{fd}"), name, value)))
    monkeypatch.setattr(m.os, "geteuid", lambda: 0)
    monkeypatch.setenv("SUDO_UID", str(os.getuid()))
    staged = pathlib.Path(f"/tmp/aeiou-capture-ebpf-bin-{secrets.token_hex(8)}")
    staged.mkdir(mode=0o755)
    exe = staged / f"aeiou-trace.{os.getpid()}"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)

    def run(*argv):
        monkeypatch.setattr(m.sys, "argv", ["aeiou-grant-ebpf", *argv])
        with pytest.raises(SystemExit) as e:
            m.main()
        return e.value.code

    yield m, run, exe, said
    shutil.rmtree(staged, ignore_errors=True)


def test_the_staged_copy_is_granted_through_the_file_it_opened(grant):
    m, run, exe, said = grant
    assert run(str(exe)) == 0
    assert said == [(str(exe), "security.capability", m.CAPABILITY)]
    # the bytes `setcap cap_bpf,cap_perfmon+ep` writes: v2, effective, permitted 38 and 39 alone
    magic, perm_lo, inh_lo, perm_hi, inh_hi = struct.unpack("<5I", m.CAPABILITY)
    assert (magic, perm_lo, inh_lo, inh_hi) == (0x02000001, 0, 0, 0)
    assert [b + 32 for b in range(32) if perm_hi >> b & 1] == [38, 39]


def test_anything_else_is_refused(grant, tmp_path, monkeypatch, capsys):
    m, run, exe, said = grant
    assert run() == 2 and run(str(exe), "cap_sys_admin+ep") == 2
    assert run("/usr/bin/python3") == 2
    assert run(str(exe.parent / ".." / "x" / exe.name)) == 2
    assert run(str(exe.parent / "aeiou-trace.1 cap_sys_admin+ep /usr/bin/python3")) == 2
    assert run(str(exe.parent / "aeiou-trace.99")) == 2                     # not there
    link = exe.parent / "aeiou-trace.7"
    link.symlink_to("/usr/bin/python3")
    assert run(str(link)) == 2                                               # a link, never followed
    hard = exe.parent / "aeiou-trace.8"
    os.link(exe, hard)
    assert run(str(hard)) == 2                                               # two links
    hard.unlink()
    for mode in (0o775, 0o757, 0o4755):                                      # others may write it; set-id
        exe.chmod(mode)
        assert run(str(exe)) == 2
    exe.chmod(0o755)
    (exe.parent / "aeiou-trace.9").mkdir()
    assert run(str(exe.parent / "aeiou-trace.9")) == 2                       # not a regular file
    exe.parent.chmod(0o777)
    assert run(str(exe)) == 2                                                # a folder others can write
    exe.parent.chmod(0o755)
    monkeypatch.setenv("SUDO_UID", "0")
    assert run(str(exe)) == 2                                                # for root's own copy: no
    monkeypatch.setenv("SUDO_UID", str(os.getuid() + 1))
    assert run(str(exe)) == 2                                                # another user's copy
    monkeypatch.delenv("SUDO_UID")
    assert run(str(exe)) == 2                                                # not under sudo
    assert not said                                                          # nothing granted
    err = capsys.readouterr().err
    for why in ("usage:", "not a copy of aeiou-trace", "a link, or not there", "not a regular file of the user's alone",
                "others can write it", "run it under sudo"):
        assert why in err, why


def test_a_staged_folder_that_is_a_link_is_refused(grant, tmp_path):
    m, run, exe, said = grant
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "aeiou-trace.1").write_text("")
    folder = pathlib.Path(f"/tmp/aeiou-capture-ebpf-bin-{secrets.token_hex(8)}")
    folder.symlink_to(elsewhere)
    try:
        assert run(str(folder / "aeiou-trace.1")) == 2
    finally:
        folder.unlink()
    assert not said
